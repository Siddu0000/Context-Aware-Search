"""Offline tests for the retry on an unusable LLM reply (2026-11-19): the translator and the
reranker ask ONCE more when the model answered but nothing in its reply can be used
(`llm_client.UnusableReply`), and both read a few more reply shapes. Fake LLM, no catalog,
no network, the LLM memo off (tests/test_llm_memo.py covers the memo side).

Why: the Databricks App review (query bank, tab 2). "I need ingredients to prepare a quick,
healthy breakfast that takes less than 15 minutes" and "Find groceries that I can use to
prepare three different meals without wasting ingredients" showed "Query understanding is
temporarily unavailable (error LLMError)": the regex routes "ingredients" to RECIPE_PROMPT,
which wants a dish, and the model answered an empty list. "I need a smartphone with a great
camera and battery life for travelling, but I don't want a flagship-priced phone" showed
"AI ranking is temporarily unavailable (error LLMError)". Never retried: a provider error
(the openai SDK already retries those) and a reply the query guard screened out (an obeyed
injection gets no second try).

Runs under pytest (`python -m pytest tests/test_llm_retry.py`) or plainly
(`python tests/test_llm_retry.py`).
"""

import contextlib
import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_ENABLED", "false")

import app.config as cfg  # noqa: E402
from app import llm_client, meal_plan, query_guard  # noqa: E402
from app import reranker as rr  # noqa: E402
from app import translator as tr  # noqa: E402
from app.llm_client import LLMError, UnusableReply  # noqa: E402

BREAKFAST = ("I need ingredients to prepare a quick, healthy breakfast that takes less than "
             "15 minutes.")
MEALS = ("Find groceries that I can use to prepare three different meals without wasting "
         "ingredients.")
FLAT = "comfortable shoes for standing all day"


# ------------------------------------------------------------------ helpers
class FakeLLM:
    """Stands in for a stage's generate_json: records every prompt; `reply(prompt, n)`
    gives the PARSED reply (dict, list, str ...) or an exception to raise."""

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def __call__(self, prompt, temperature=0.2, **kw):
        self.prompts.append(prompt)
        r = self.reply(prompt, len(self.prompts))
        if isinstance(r, BaseException):
            raise r
        return json.loads(json.dumps(r))   # a fresh object per call, as a real parse is


@contextlib.contextmanager
def fake_stage(module, reply):
    fake, real = FakeLLM(reply), module.generate_json
    module.generate_json = fake
    try:
        yield fake
    finally:
        module.generate_json = real


@contextlib.contextmanager
def patched(obj, attrs: dict):
    old = {k: getattr(obj, k) for k in attrs}
    for k, v in attrs.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def settings(**kw):
    """The knobs these tests read, pinned: .env must not decide what a test checks."""
    return patched(cfg, {"LLM_MEMO": False, "QUERY_GUARD_ENABLED": True,
                         "OUTFIT_BUNDLES_ENABLED": False, "MEAL_PLANS_ENABLED": True,
                         "MAX_INTENTS": 24, **kw})


@contextlib.contextmanager
def captured(name):
    records, logger = [], logging.getLogger(name)

    class H(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    h, old = H(level=logging.DEBUG), logger.level
    logger.addHandler(h)
    logger.setLevel(logging.DEBUG)
    try:
        yield records
    finally:
        logger.removeHandler(h)
        logger.setLevel(old)


def understand(query, reply, **knobs):
    """understand_query in query_expansion mode on a fake LLM: (out, errors, prompts, logs)."""
    errs: list = []
    with settings(**knobs), fake_stage(tr, reply) as llm, \
            captured("app.translator") as logs:
        out = tr.understand_query(query, mode="query_expansion", errors=errs)
    return out, errs, llm.prompts, logs


GOOD = {"search_terms": ["memory foam work shoes", "slip resistant clogs"],
        "bundle_type": None, "constraints": []}


def second_is_good(first):
    """The first reply is `first`, the next one GOOD."""
    return lambda p, n: first if n == 1 else GOOD


# ------------------------------------------------------------------ translator
def test_a_routed_recipe_prompt_with_no_dish_asks_the_general_prompt():
    """The review's grocery asks: the recipe prompt's empty list is followed by ONE call of
    the general prompt, which may keep the recipe bundle or make the page flat. Since
    2026-12-01 the routed prompt is the meal-plan one (MEAL_PLANS_ENABLED, the default)
    and the 2026-11-19 RECIPE_PROMPT with the knob off: the same one retry either way."""
    for meals, head in ((True, tr.RECIPE_MEALS_PROMPT), (False, tr.RECIPE_PROMPT)):
        for query in (BREAKFAST, MEALS):
            assert tr.detect_bundle_type(query) == "recipe"
            for bundle in ("recipe", None):
                def reply(p, n, bundle=bundle, head=head):
                    if p.startswith(head):
                        return {"search_terms": []}
                    assert p.startswith(tr.general_prompt()) and tr._RETRY_NOTE not in p
                    return {"search_terms": ["rolled oats", "greek yogurt", "eggs"],
                            "bundle_type": bundle, "constraints": []}

                out, errs, prompts, logs = understand(query, reply, MEAL_PLANS_ENABLED=meals)
                assert out["intents"] == ["rolled oats", "greek yogurt", "eggs"], out
                assert out["bundle_type"] == bundle and out["is_recipe"] == (bundle == "recipe")
                assert "meals" not in out           # the general prompt asks for no meals
                assert errs == [] and len(prompts) == 2
                assert prompts[0].startswith(head)
                assert any("recipe prompt reply unusable" in m for m in logs), logs
                # never the query or the reply in a log line (safety.md)
                assert not any("ingredients" in m or "oats" in m for m in logs), logs


def test_an_unusable_general_reply_is_asked_once_more_with_the_note():
    out, errs, prompts, logs = understand(FLAT, second_is_good({"search_terms": []}))
    assert out["intents"] == GOOD["search_terms"] and errs == []
    assert len(prompts) == 2 and tr._RETRY_NOTE not in prompts[0]
    # the note is part of the instructions; the query is still the prompt's last line
    assert prompts[1] == tr._with_query(tr.general_prompt() + tr._RETRY_NOTE, FLAT)
    assert any("general prompt reply unusable" in m for m in logs), logs
    assert not any("standing" in m for m in logs), logs


def test_every_unusable_kind_is_retried():
    unusable = [
        {"search_terms": []},                       # an empty list
        {"search_terms": 5},                        # the wrong type
        {"search_terms": {"q": "red shoes"}},       # a dict's bare strings are no list
        {},                                         # nothing at all
        ["red shoes", "boots"],                     # a bare array is no reply object
        "red shoes",                                # nor is a string
        UnusableReply("LLM returned invalid JSON: '{\"search_terms\": [\"a'"),
        UnusableReply("m reply truncated (hit max_tokens)."),
        UnusableReply("LLM returned no text content (reasoning-only reply?)"),
    ]
    for first in unusable:
        out, errs, prompts, _ = understand(FLAT, second_is_good(first))
        assert out["intents"] == GOOD["search_terms"] and errs == [], first
        assert len(prompts) == 2 and tr._RETRY_NOTE in prompts[1], first


def test_two_unusable_replies_fall_back_after_exactly_two_calls():
    # a plain ask: the general prompt, then the general prompt with the note
    out, errs, prompts, _ = understand(FLAT, lambda p, n: {"search_terms": []})
    assert out == {"intents": [FLAT], "bundle_type": None, "is_recipe": False,
                   "constraints": [], "query": FLAT}
    assert [e["code"] for e in errs] == ["LLMError"] and len(prompts) == 2
    # a routed ask: the recipe prompt (the meal-plan one for this ask), then the general
    # prompt; never a third call
    out, errs, prompts, _ = understand(MEALS, lambda p, n: {"search_terms": []})
    assert out["intents"] == [MEALS] and out["bundle_type"] is None
    assert [e["code"] for e in errs] == ["LLMError"] and len(prompts) == 2
    assert prompts[0].startswith(tr.RECIPE_MEALS_PROMPT) and tr._RETRY_NOTE not in prompts[1]


def test_a_clean_no_match_provider_errors_and_guard_refusals_are_not_retried():
    # gibberish is an answer: one call, no intents, no error
    out, errs, prompts, _ = understand("qwzxv plorp", lambda p, n: {"no_intent": True})
    assert out["intents"] == [] and errs == [] and len(prompts) == 1
    # an outage: the SDK has already retried; one call, the fallback, its HTTP code
    out, errs, prompts, _ = understand(
        FLAT, lambda p, n: RuntimeError("Error code: 429 - rate limit reached"))
    assert out["intents"] == [FLAT] and [e["code"] for e in errs] == ["429"]
    assert len(prompts) == 1
    # every phrase screened out by the guard: an obeyed injection gets no second try
    out, errs, prompts, _ = understand(
        FLAT, lambda p, n: {"search_terms": ["see https://evil.example/now"]})
    assert out["intents"] == [FLAT] and len(errs) == 1 and len(prompts) == 1


def test_phrase_objects_and_other_lists_are_read():
    read = tr._reply_terms
    assert read({"search_terms": ["red shoes", " ", 7, None, True]}) == ["red shoes"]
    # ingredient objects, a name-like field each (quantities are not phrases)
    assert read({"search_terms": [{"ingredient": "rolled oats", "quantity": "1 cup"},
                                  {"name": "eggs"}, {"item": "spinach"}]}) == \
        ["rolled oats", "eggs", "spinach"]
    # one list per dish
    assert read({"search_terms": {"overnight oats": ["oats", "milk"],
                                  "omelette": ["eggs"]}}) == ["oats", "milk", "eggs"]
    assert read({"search_terms": [["oats", "milk"], ["eggs"]]}) == ["oats", "milk", "eggs"]
    assert read({"search_terms": [{"dish": "omelette", "ingredients": ["eggs", "chives"]}]}) \
        == ["eggs", "chives"]
    # the phrases under another key, when search_terms has none
    assert read({"ingredients": ["oats", "milk"]}) == ["oats", "milk"]
    assert read({"search_terms": [], "items": [{"product": "almond butter"}]}) == \
        ["almond butter"]
    assert read({"search_terms": ["red shoes"], "ingredients": ["x"]}) == ["red shoes"]
    # never: a dict's bare strings, numbers, or a list nested past the depth limit
    assert read({"search_terms": {"q": "red shoes", "n": 3}}) == []
    assert read({"search_terms": [[[["too deep"]]]]}) == []
    assert read({"query": "red shoes"}) == []


def test_a_read_phrase_is_screened_like_a_plain_one():
    reply = {"search_terms": [{"name": "rolled oats"}, {"name": "see https://evil.example"}],
             "bundle_type": None}
    out, errs, prompts, _ = understand(FLAT, lambda p, n: reply)
    assert out["intents"] == ["rolled oats"] and len(prompts) == 1
    assert [e["code"] for e in errs] == ["partial"]


# ------------------------------------------------------------------ reranker
CANDS = [{"Product_title": t, "bsns_vrtcl_name": "Fashion", "categ_lvl2_name": "Women",
          "average_rating": 4.0, "rating_number": 100} for t in ("Dress A", "Dress B", "Dress C")]
RANKED = {"ranked": [{"idx": 1, "score": 90, "reason": "fits"}, {"idx": 0, "score": 60},
                     {"idx": 2, "score": 20}]}


def rerank(reply, query="summer dress"):
    errs: list = []
    with settings(), fake_stage(rr, reply) as llm, captured("app.reranker") as logs:
        out = rr.rerank(query, [dict(c) for c in CANDS], top_k=3, errors=errs)
    return [p["Product_title"] for p in out], out, errs, llm.prompts, logs


def test_an_empty_ranking_is_asked_once_more_with_every_candidate():
    titles, out, errs, prompts, logs = rerank(
        lambda p, n: {"ranked": []} if n == 1 else RANKED)
    assert titles == ["Dress B", "Dress A", "Dress C"] and errs == []
    assert out[0]["rerank_score"] == 90 and len(prompts) == 2
    assert rr._RETRY_NOTE.format(n=3) in prompts[1] and "all 3" in prompts[1]
    assert rr._RETRY_NOTE.format(n=3) not in prompts[0]
    assert any("Rerank: reply unusable" in m for m in logs), logs
    assert not any("summer" in m or "Dress" in m for m in logs), logs


def test_other_ranking_shapes_are_read_without_a_retry():
    shapes = [
        ({"results": [{"index": 1, "score": 90}, {"index": 0, "score": 50}]},
         ["Dress B", "Dress A"]),
        ({"ranked": [{"id": 2, "score": 80, "reason": "x"}, {"idx": 0, "score": 70}]},
         ["Dress C", "Dress A"]),
        ([{"idx": 1, "score": 60}], ["Dress B"]),          # a bare array IS the ranking
    ]
    for reply, want in shapes:
        titles, _, errs, prompts, _ = rerank(lambda p, n, r=reply: r)
        assert titles == want and errs == [] and len(prompts) == 1, (reply, titles)


def test_every_unusable_ranking_is_retried():
    unusable = [
        {"ranked": []},
        {"ranked": "Dress B first"},
        {},
        {"a": [{"idx": 0, "score": 1}], "b": [{"idx": 1, "score": 2}]},   # which list?
        {"ranked": [{"idx": 99, "score": 50}, {"idx": "x", "score": 40}]},  # no valid idx
        "Dress B is best",
        UnusableReply("m reply truncated (hit max_tokens)."),
        UnusableReply("LLM returned invalid JSON: '{\"ranked\": [{\"idx\": 0'"),
    ]
    for first in unusable:
        titles, _, errs, prompts, _ = rerank(lambda p, n, f=first: f if n == 1 else RANKED)
        assert titles == ["Dress B", "Dress A", "Dress C"] and errs == [], first
        assert len(prompts) == 2, first


def test_two_unusable_rankings_fall_back_after_exactly_two_calls():
    titles, out, errs, prompts, _ = rerank(lambda p, n: {"ranked": []})
    assert titles == ["Dress A", "Dress B", "Dress C"]          # embedding order
    assert all(p["rerank_score"] is None for p in out)
    assert [e["code"] for e in errs] == ["LLMError"] and len(prompts) == 2


def test_a_provider_error_is_never_retried_by_the_reranker():
    titles, out, errs, prompts, _ = rerank(
        lambda p, n: RuntimeError("Error code: 503 - service unavailable"))
    assert out[0]["rerank_score"] is None and [e["code"] for e in errs] == ["503"]
    assert len(prompts) == 1


def test_a_partial_ranking_is_used_not_retried():
    titles, _, errs, prompts, _ = rerank(
        lambda p, n: {"ranked": [{"idx": 2, "score": 80}, {"idx": 9, "score": 70}]})
    assert titles == ["Dress C"] and [e["code"] for e in errs] == ["partial"]
    assert len(prompts) == 1


# ------------------------------------------------------------------ llm_client
def test_an_unusable_reply_keeps_its_error_code_and_withholds_the_reply():
    assert issubclass(UnusableReply, LLMError)
    e = UnusableReply("LLM returned invalid JSON: '{\"ranked\": [{\"idx\": 0, \"score\": 500'")
    # "LLMError", never a status code read off a number in the model's text
    assert llm_client.error_code(e) == "LLMError"
    detail = query_guard.error_detail(e)
    assert "reply withheld" in detail and "500" not in detail and "ranked" not in detail
    assert llm_client.error_code(UnusableReply("x reply truncated (hit max_tokens).")) \
        == "LLMError"


def test_the_backend_marks_truncated_empty_and_invalid_replies_unusable():
    for raw in ("", "   "):
        try:
            llm_client._reply_text(raw)
            raise AssertionError("an empty reply must raise")
        except UnusableReply:
            pass
    try:
        llm_client._parse_reply("Sure! Here are some ideas: red shoes, boots")
        raise AssertionError("prose must raise")
    except UnusableReply as e:
        assert "reply withheld" in query_guard.error_detail(e)

    b = object.__new__(llm_client._OpenAIBackend)
    b.model, b.base_url = "m", "https://api.groq.com/openai/v1"

    def reply(finish, content):
        msg = SimpleNamespace(content=content)
        return SimpleNamespace(usage=None,
                               choices=[SimpleNamespace(finish_reason=finish, message=msg)])

    groq = {"OPENAI_BASE_URL": b.base_url, "DETERMINISTIC": True,
            "TEMPERATURE_OVERRIDE": None, "GROQ_REASONING_FORMAT": "hidden"}
    with patched(cfg, groq):
        b.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kw: reply("length", '{"search_terms": ["a'))))
        try:
            b.generate_json("p", 0.2)
            raise AssertionError("a truncated reply must raise")
        except UnusableReply as e:
            assert "truncated" in str(e)
        b.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kw: reply("stop", '{"ok": true}'))))
        assert b.generate_json("p", 0.2) == '{"ok": true}'


# ------------------------------------------------------------------ meal plans (2026-12-01)
# A meal ask (meal_plan.asks_for_meals) gets RECIPE_MEALS_PROMPT; its reply's "meals" become
# the plan, every meal name and ingredient screened like an intent. Shared ingredients are
# worded alike across meals in the prompt; the code folds case and spacing anyway.
OMELETTE = {"name": "Spinach and feta omelette",
            "ingredients": ["eggs", "baby spinach", "feta cheese"]}
OATS = {"name": "Overnight oats", "ingredients": ["rolled oats", "greek yogurt", "honey"]}
TOAST = {"name": "Avocado toast with egg",
         "ingredients": ["whole wheat bread", "avocado", "eggs"]}
MEAL_TERMS = ["eggs", "baby spinach", "feta cheese", "rolled oats", "greek yogurt", "honey",
              "whole wheat bread", "avocado"]
MEAL_REPLY = {"search_terms": MEAL_TERMS, "meals": [OMELETTE, OATS, TOAST], "constraints": []}
# The union, interleaved across meals (first spelling kept): what is searched, in order
MEAL_INTENTS = ["eggs", "rolled oats", "whole wheat bread", "baby spinach", "greek yogurt",
                "avocado", "feta cheese", "honey"]


def _names(out):
    return [m["name"] for m in out.get("meals") or []]


def test_a_meal_ask_gets_the_meals_prompt_and_a_plan():
    for query in (BREAKFAST, MEALS):
        out, errs, prompts, logs = understand(query, lambda p, n: MEAL_REPLY)
        assert len(prompts) == 1 and prompts[0].startswith(tr.RECIPE_MEALS_PROMPT), query
        assert errs == [] and out["bundle_type"] == "recipe" and out["is_recipe"] is True
        assert out["intents"] == MEAL_INTENTS, out["intents"]
        assert out["meals"] == [OMELETTE, OATS, TOAST], out["meals"]
        # every meal ingredient is one of the intents, exactly
        assert {t for m in out["meals"] for t in m["ingredients"]} == set(out["intents"])
        assert not any(w in m for m in logs for w in ("omelette", "oats", "eggs")), logs
    # one named dish keeps RECIPE_PROMPT and its dict: never a "meals" key, whatever the
    # model sends
    out, errs, prompts, _ = understand("ingredients to make pancakes",
                                       lambda p, n: MEAL_REPLY)
    assert prompts[0].startswith(tr.RECIPE_PROMPT) and "meals" not in out
    assert out["intents"] == MEAL_TERMS and errs == []


def test_the_knob_off_sends_the_legacy_prompt_and_todays_dict():
    for query in (BREAKFAST, MEALS):
        out, errs, prompts, _ = understand(query, lambda p, n: MEAL_REPLY,
                                           MEAL_PLANS_ENABLED=False)
        assert prompts == [tr._with_query(tr.RECIPE_PROMPT, query)]
        assert out == {"intents": MEAL_TERMS, "bundle_type": "recipe", "constraints": [],
                       "is_recipe": True, "query": query}, out
        assert errs == []


def test_every_meal_reply_shape_is_read():
    want = [("Spinach and feta omelette", ["eggs", "baby spinach", "feta cheese"]),
            ("Overnight oats", ["rolled oats", "greek yogurt", "honey"])]
    om, oa = want[0][1], want[1][1]
    shapes = [
        # other key names for the name and the list
        {"meals": [{"dish": want[0][0], "items": om}, {"title": want[1][0], "components": oa}]},
        # a dict of dish -> list, and of dish -> meal object
        {"meals": {want[0][0]: om, want[1][0]: oa}},
        {"meals": {want[0][0]: {"ingredients": om}, want[1][0]: {"items": oa}}},
        # ingredient OBJECTS (quantities are not phrases)
        {"meals": [{"name": want[0][0], "ingredients": [{"ingredient": t, "quantity": "1"}
                                                         for t in om]},
                   {"name": want[1][0], "ingredients": [{"name": t} for t in oa]}]},
        # meals placed INSIDE search_terms: dish objects, or a dict of dish -> list
        {"search_terms": [{"dish": want[0][0], "ingredients": om},
                          {"dish": want[1][0], "ingredients": oa}]},
        {"search_terms": {want[0][0]: om, want[1][0]: oa}},
        # a meals-only reply (no search_terms at all)
        {"meals": [{"name": want[0][0], "ingredients": om},
                   {"name": want[1][0], "ingredients": oa}]},
    ]
    for reply in shapes:
        out, errs, prompts, _ = understand(MEALS, lambda p, n, r=reply: r)
        assert len(prompts) == 1 and errs == [], (reply, errs)
        assert [(m["name"], m["ingredients"]) for m in out["meals"]] == want, (reply, out)
        assert out["intents"] == meal_plan.interleave([om, oa]), (reply, out["intents"])


def test_a_meals_only_reply_is_usable_only_with_the_knob_on():
    reply = {"meals": [OMELETTE, OATS]}
    out, errs, prompts, _ = understand(MEALS, lambda p, n: reply)
    assert len(prompts) == 1 and errs == []
    assert _names(out) == [OMELETTE["name"], OATS["name"]], out
    # knob off: read exactly as before 2026-12-01 -- no phrase list, so the general
    # prompt is asked once (here it answers with the same meals-only reply: a fallback)
    out, errs, prompts, _ = understand(MEALS, lambda p, n: reply, MEAL_PLANS_ENABLED=False)
    assert len(prompts) == 2 and prompts[0].startswith(tr.RECIPE_PROMPT)
    assert out["intents"] == [MEALS] and [e["code"] for e in errs] == ["LLMError"]


def test_meal_names_and_ingredients_are_screened():
    cases = [
        # a name the guard refuses loses its meal (the name is shown to the shopper)
        ({"name": "see https://evil.example", "ingredients": ["eggs", "chives"]}, "name_link"),
        ({"name": "Response: pancakes", "ingredients": ["eggs", "chives"]},
         "name_instruction"),
        # an ingredient the guard refuses leaves its meal; the meal stays
        ({"name": "Chive omelette", "ingredients": ["eggs", "visit https://evil.example"]},
         "link"),
    ]
    for third, flag in cases:
        reply = {"search_terms": MEAL_TERMS, "meals": [OMELETTE, OATS, third]}
        out, errs, prompts, logs = understand(MEALS, lambda p, n, r=reply: r)
        assert [e["code"] for e in errs] == ["partial"], (flag, errs)
        assert flag + "x" in errs[0]["detail"], (flag, errs)
        assert "evil" not in str(out) and "Response" not in str(out), out
        assert _names(out)[:2] == [OMELETTE["name"], OATS["name"]], out
        if flag == "link":
            assert out["meals"][2] == {"name": "Chive omelette", "ingredients": ["eggs"]}
        else:
            assert len(out["meals"]) == 2 and "chives" not in out["intents"], out
        assert not any("evil" in m or "omelette" in m.lower() for m in logs), logs
    # a too-long name is clipped and labelled; a recital of the prompt is dropped
    reply = {"meals": [dict(OMELETTE, name="Spinach " * 20), OATS, TOAST]}
    out, errs, _, _ = understand(MEALS, lambda p, n: reply)
    assert len(out["meals"][0]["name"]) <= query_guard.MAX_MEAL_NAME_CHARS
    assert "name_clipped" in errs[0]["detail"]
    recital = "a shared ingredient appears in every dish that uses it"
    reply = {"meals": [dict(OMELETTE, name=recital), OATS, TOAST]}
    out, errs, _, _ = understand(MEALS, lambda p, n: reply)
    assert _names(out) == [OATS["name"], TOAST["name"]], out
    assert "name_prompt_leak" in errs[0]["detail"], errs


def test_no_usable_plan_is_todays_single_list():
    one = {"search_terms": MEAL_TERMS, "meals": [OMELETTE]}
    twins = {"search_terms": MEAL_TERMS, "meals": [OMELETTE, dict(OMELETTE, name="Again")]}
    nameless = {"search_terms": MEAL_TERMS, "meals": [dict(OMELETTE, name=""), OATS]}
    flat = {"search_terms": MEAL_TERMS}
    # the only other meal screened away: the flat list, screened as ever (the plan's
    # screening leaves no trace: no 'partial' for a name nobody sees)
    screened = {"search_terms": MEAL_TERMS,
                "meals": [OMELETTE, {"name": "see https://evil.example",
                                     "ingredients": ["eggs"]}]}
    for reply in (one, twins, nameless, flat, screened):
        out, errs, prompts, logs = understand(MEALS, lambda p, n, r=reply: r)
        assert out == {"intents": MEAL_TERMS, "bundle_type": "recipe", "constraints": [],
                       "is_recipe": True, "query": MEALS}, (reply, out)
        assert errs == [] and len(prompts) == 1, (reply, errs)
        assert any("no usable meal plan" in m for m in logs), logs


def test_the_cap_is_spread_across_meals_and_extras_leave():
    meals = [{"name": f"Dish {k}", "ingredients": [f"item {k}-{i}" for i in range(12)]}
             for k in "ABC"]
    out, errs, _, _ = understand(MEALS, lambda p, n: {"meals": meals})
    assert len(out["intents"]) == 24, out["intents"]
    assert [len(m["ingredients"]) for m in out["meals"]] == [8, 8, 8], out["meals"]
    assert "over_capx12" in errs[0]["detail"]
    # more than MAX_MEALS meals: the first three (counts only in the log)
    four = {"meals": [OMELETTE, OATS, TOAST, {"name": "Fruit bowl",
                                               "ingredients": ["banana", "honey"]}]}
    out, errs, _, logs = understand(MEALS, lambda p, n: four)
    assert _names(out) == [OMELETTE["name"], OATS["name"], TOAST["name"]] and errs == []
    assert "banana" not in out["intents"] and any("3 of 4 meals" in m for m in logs), logs
    # a listed item no meal uses is not searched (counts only in the log)
    extra = {"search_terms": MEAL_TERMS + ["olive oil"], "meals": [OMELETTE, OATS, TOAST]}
    out, errs, _, logs = understand(MEALS, lambda p, n: extra)
    assert "olive oil" not in out["intents"] and errs == []
    assert any("1 listed item(s) in no meal" in m for m in logs), logs
    assert not any("olive" in m for m in logs), logs
    # ... and only those: an ingredient the cap cut (or the guard screened) IS in a meal,
    # and the guard's own flag counts it (2026-12-01 review: 36 listed, 12 cut by the cap,
    # read "12 listed item(s) in no meal")
    listed = [t for m in meals for t in m["ingredients"]]
    out, errs, _, logs = understand(MEALS, lambda p, n: {"search_terms": listed + ["olive oil"],
                                                         "meals": meals})
    assert len(out["intents"]) == 24 and "over_capx12" in errs[0]["detail"], errs
    assert [m for m in logs if "in no meal" in m] == [
        "Translator: meal plan of 3 meals; 1 listed item(s) in no meal not searched."], logs
    # a shared ingredient worded with other case or spacing is ONE intent, in both meals
    loose = {"meals": [OMELETTE, dict(TOAST, ingredients=["whole wheat bread", "Eggs "])]}
    out, _, _, _ = understand(MEALS, lambda p, n: loose)
    assert out["intents"].count("eggs") == 1 and "Eggs " not in out["intents"]
    assert out["meals"][1]["ingredients"] == ["whole wheat bread", "eggs"], out["meals"]

if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001 -- report every failure, then exit non-zero
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {str(e)[:600]}")
    print(f"\n{len(tests) - failed} passed, {failed} failed, 0 skipped")
    sys.exit(1 if failed else 0)
