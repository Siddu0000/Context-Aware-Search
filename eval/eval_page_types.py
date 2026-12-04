"""App-path page-type eval: what page 1 of /search SHOWS, by product type and context.

run_eval scores the reranker's own list and never runs app/main.py, so it cannot see
the ordering main.py applies around the reranker -- gender balancing, the rerank
window, the display order, slot order, sponsored boosts. That is where the demo
complaint lived ("cloths for a beach wedding in summer" served shoes, earrings and
bags, sometimes first; "cozy desk setup ideas" served cables and SSDs). This calls
app.main.search in-process the way /chat and /unified_search do -- page 1, 12 cards,
rerank on, sponsored on, no cross-sell -- and scores the page a shopper would see:

  flat page -> share of the top 4 / top 12 whose type is not the expected one, the
               first mismatch position, context fit (title words that betray the
               setting: 'bridal' or 'wool' at a beach wedding), vertical share,
               served-page P@4 / P@12 when an entry has relevance criteria
  bundle    -> routing (bundle_type), components that look right or wrong in the
               intents and in the slot primaries; for an outfit also garment slots
               before the first non-garment slot and a mixed-gender flag (outfit
               bundles exist only with OUTFIT_BUNDLES_ENABLED=true; off, the default
               since 2026-10-15, the outfit rows are flat apparel pages, and with it
               on they accept an outfit too: expected_bundles)

The queries live in data/page_type_queries.json; each entry documents itself in
`_context`. Keys: query, group, types (expected FASHION_TYPES, or null = not scored),
bundle (expected bundle_type, or a list of acceptable ones), vertical_in /
vertical_not, context_none_of / context_any_of (title terms, word-bounded, case-
insensitive, a space also matches a hyphen, a trailing s/es plural allowed),
component_bad / component_good (word-bounded regexes), gender (women|men: share of
the opposite gender served), relevance (eval.run_eval.build_relevance_set criteria),
core (2026-10-27: a device family of app/device_role.FAMILIES -- the share of the top 4 /
top 12 that IS that device, by device_role.is_core on catalog_taxonomy's columns, derived
from the title when a row lacks them, so a pre-change worktree is scored the same way).

Since 2026-12-01 (the pre-call review check: data/review_queries.json, scored against its
pass bars by eval/score_review_queries.py) every run also fetches PAGE 2 the way the UI
does (follow_up=True, so from page_cache with 0 LLM calls: p2_llm_calls must be 0) and
records, with no LLM call: context_fit_top24 / items_bad_top24 / vertical_top24 (the same
rulers on pages 1+2: "top24" = the cards of pages 1 and 2 as served, every card of a page 1
served whole -- a meal plan -- included), core_top24 (core_top12's share over pages 1+2, a
`core` row's flat page: the device must hold page 2 too), judged_top12 / judged_top24
(share of cards the reranker scored), dup_exact_top24 (cards repeating an earlier card's
title or image),
head_repeat_top12 / head_repeat_key (the most page-1 cards of one product family,
head_key), device_gate / topped_up (the device ask's gate, from app.main's "Device-role
ranking:" line), excluded_rows (from its "Exclusions:" line), total_results, n_meals /
meals_shared / meals_empty (the meals feature's `meal_plan`; blank without the field),
meal_plans (MEAL_PLANS_ENABLED), images_top24 (https image URLs, for the pre-call check's
eyeball strip) and titles_top24.

It ALSO runs on the pre-change code (a HEAD worktree with only this file, its JSON
and app/product_type.py copied in): rows without `product_type` are typed here with
classify_title, and cfg.TYPE_AWARE_RANKING is touched only when it exists (absent,
every mode collapses to one arm labelled 'head').

--mode both runs the knob OFF then ON for each query and repeat. Everything an LLM
does is outside the knob, so the ON arm replays the OFF arm's translation, and any
rerank call it makes with the same window (catalog_index in order) and the same
constraints -- errors included, so a fallback degrades both arms alike. A different
window or constraint list (the ON arm can add a product_type line) is a real call.
The two arms then differ by ordering policy, not by LLM sampling. The `memo` column
names what an arm replayed; its latency columns are left blank for those stages.

Every run starts from an EMPTY page_cache: its key ignores repeats (and, before the
change, the knob), so repeat 2 would otherwise serve repeat 1's pool.

Cost: 2 LLM calls per query run (translate + rerank); in `both` the second arm adds
only the rerank calls it cannot replay. 48 queries x 3 repeats ~ 290-430 calls.

Usage:
    python -m eval.eval_page_types                          # --mode both, 1 repeat
    python -m eval.eval_page_types --mode off --repeats 3
    python -m eval.eval_page_types --relevance data/eval_queries_context.json
    python -m eval.eval_page_types --mode on --repeats 2 --queries data/review_queries.json
                                   # the pre-call check's run: eval/score_review_queries.py
    python -m eval.eval_page_types --selftest               # offline: fakes, no LLM
On Databricks: databricks/10_page_eval.py.
"""

import argparse
import contextlib
import copy
import csv
import inspect
import json
import logging
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Optional

import app.config as cfg
from app import page_cache
from app.llm_client import active_model, seed_sent, track_usage
from app.product_type import (
    FASHION_TYPES,
    TYPE_COLUMN,
    classify_title,
    is_fashion,
    requested_types,
    slot_type,
)
from eval.metrics_ir import precision_at_k

PAGE_SIZE = 12
HEAD_K = 4                      # what is above the fold on the demo grid
QUERIES_JSON = cfg.DATA_DIR / "page_type_queries.json"
MODES = ("on", "off", "both")
_ABSENT = object()

COLUMNS = [
    "arm", "knob", "outfit_bundles", "row_text_case", "search_text", "rejects_after_tail",
    "variant_collapse",
    "device_role_ranking", "meal_plans", "prompts_sha", "repeat", "group", "query",
    "requested",
    "bundle_expected", "bundle_type", "bundle_ok", "no_match", "n_results", "types_page",
    "mismatch_top4", "mismatch_top12", "first_mismatch", "unknown_top12",
    "context_fit_top4", "context_fit_top12", "vertical_top4", "vertical_top12",
    "wrong_gender_top4", "wrong_gender_top12", "P@4", "P@12",
    "core_top4", "core_top12", "first_core", "match_weak",
    "garment_slots_first", "first_non_garment_slot", "mixed_gender", "slot_intent_types",
    "intents_bad", "intents_good", "items_bad", "items_good",
    # 2026-12-01, the pre-call review check (eval/score_review_queries.py): pages 1+2 and
    # what app.main logged for page 1, all 0 LLM (_review_columns)
    "total_results", "p2_llm_calls", "context_fit_top24", "items_bad_top24",
    "vertical_top24", "core_top24", "judged_top12", "judged_top24", "dup_exact_top24",
    "head_repeat_top12",
    "head_repeat_key", "device_gate", "topped_up", "excluded_rows", "n_meals",
    "meals_shared", "meals_empty",
    "n_sponsored", "rerank_succeeded", "intents", "constraints",
    "fell_back", "partial", "memo", "llm_memo", "memo_hits",
    "llm_calls", "tokens_total", "ms_translate", "ms_retrieve", "ms_rerank", "ms_total",
    "images_top24", "titles_top24",
]


# ------------------------------------------------------------------ query specs
@dataclass
class QuerySpec:
    query: str
    group: str = ""
    types: Optional[frozenset] = None
    bundles: tuple = (None,)
    vertical_in: frozenset = frozenset()
    vertical_not: frozenset = frozenset()
    none_re: Optional[re.Pattern] = None
    any_re: Optional[re.Pattern] = None
    bad_re: Optional[re.Pattern] = None
    good_re: Optional[re.Pattern] = None
    gender: Optional[str] = None
    relevance: Optional[dict] = None
    core: Optional[str] = None
    raw: dict = field(default_factory=dict)


_KEYS = {"query", "_context", "group", "types", "bundle", "vertical_in", "vertical_not",
         "context_none_of", "context_any_of", "component_bad", "component_good", "gender",
         "relevance", "core"}
# app/device_role.FAMILIES (owner call D2, 2026-10-27), spelled out so a spec is validated
# in a worktree from before the module existed too
_DEVICE_FAMILIES = ("watch", "laptop", "headphones", "phone", "tablet", "camera", "speaker")
_BUNDLES = (None, "recipe", "outfit", "setup")


def _terms_re(terms) -> Optional[re.Pattern]:
    """One word-bounded alternation: 'gown' must not match 'nightgown', 'coat' not
    'raincoat'; 'cover up' also matches 'Cover-Up', and 'gown' matches 'gowns'."""
    if not terms:
        return None
    alts = sorted({re.escape(t.strip().casefold()).replace(r"\ ", r"[\s-]+")
                   for t in terms if t.strip()}, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(alts) + r")(?:e?s)?\b", re.IGNORECASE)


def prepare(entry: dict) -> QuerySpec:
    """A validated spec: a typo in a key, type, bundle or regex fails HERE, before
    any LLM spend, not as a silently unscored row an hour into a run."""
    unknown = set(entry) - _KEYS
    if unknown or not str(entry.get("query") or "").strip():
        raise ValueError(f"bad entry {entry.get('query')!r}: unknown keys {sorted(unknown)}")
    types = entry.get("types")
    if types is not None and (not types or set(types) - set(FASHION_TYPES)):
        raise ValueError(f"{entry['query']!r}: types must be a non-empty subset of "
                         f"{FASHION_TYPES}, got {types!r}")
    bundle = entry.get("bundle")
    bundles = tuple(bundle) if isinstance(bundle, list) else (bundle,)
    if set(bundles) - set(_BUNDLES):
        raise ValueError(f"{entry['query']!r}: bundle must be among {_BUNDLES}")
    gender = entry.get("gender")
    if gender not in (None, "women", "men"):
        raise ValueError(f"{entry['query']!r}: gender must be women or men")
    core = entry.get("core")
    if core is not None and core not in _DEVICE_FAMILIES:
        raise ValueError(f"{entry['query']!r}: core must be one of {_DEVICE_FAMILIES}")
    regex = {k: re.compile(entry[k], re.IGNORECASE) if entry.get(k) else None
             for k in ("component_bad", "component_good")}
    return QuerySpec(
        query=entry["query"],
        group=entry.get("group", ""),
        types=frozenset(types) if types else None,
        bundles=bundles,
        vertical_in=frozenset(v.casefold() for v in entry.get("vertical_in") or ()),
        vertical_not=frozenset(v.casefold() for v in entry.get("vertical_not") or ()),
        none_re=_terms_re(entry.get("context_none_of")),
        any_re=_terms_re(entry.get("context_any_of")),
        bad_re=regex["component_bad"],
        good_re=regex["component_good"],
        gender=gender,
        relevance=entry.get("relevance"),
        core=core,
        raw=entry,
    )


def load_queries(path=None) -> list:
    """Specs from a page-type JSON or an eval-set JSON (query + relevance); a relative
    path is resolved against the repo root, as for EVAL_QUERIES_JSON."""
    path = cfg.eval_queries_path(str(path)) if path else QUERIES_JSON
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)
    return [prepare(e) for e in entries]


def _specs(queries=None, relevance=None) -> list:
    """--queries alone, --relevance alone (that set's queries, scored by P@k), or both:
    the --queries list, with criteria matched from --relevance by query text."""
    if relevance and not queries:
        return load_queries(relevance)
    specs = load_queries(queries)
    if relevance:
        criteria = {s.query: s.relevance for s in load_queries(relevance)}
        for s in specs:
            s.relevance = s.relevance or criteria.get(s.query)
    return specs


# ------------------------------------------------------------------ row rulers
# The SAME rulers before and after the change: main.py's own _product_gender changes
# with it (C1), and HEAD rows carry no product_type.
_WOMEN_RE = re.compile(r"\b(women|women's|womens|woman|ladies|lady|girls?)\b")
_MEN_RE = re.compile(r"\b(men|men's|mens|man|boys?|gentlemen)\b")


def row_type(row: dict) -> Optional[str]:
    """The row's product type: its own product_type when annotated, else the title's
    (Fashion only), else None. Lowercase rows (the local shape until 2026-10-15) and
    Title-case rows type the same (classify_title and is_fashion are case-insensitive)."""
    value = row.get(TYPE_COLUMN)
    if isinstance(value, str) and value:
        return value
    if is_fashion(row.get("bsns_vrtcl_name")):
        return classify_title(row.get("Product_title"))[0]
    return None


def type_label(row: dict) -> str:
    """A row's type for the page sequence; a non-Fashion row shows its vertical."""
    return row_type(row) or (str(row.get("bsns_vrtcl_name") or "?").casefold() or "?")


def row_gender(row: dict) -> str:
    """'women' | 'men' | 'neutral': the gender field when it is a non-empty string,
    else word-bounded category then title words, on Fashion rows only (local rows
    carry '' and Databricks rows None/NaN for a missing gender; 'replacement',
    'ramen', 'cowgirl' never gender a row)."""
    value = row.get("gender")
    if isinstance(value, str) and value.strip():
        value = value.strip().casefold()
        return value if value in ("women", "men") else "neutral"
    if not is_fashion(row.get("bsns_vrtcl_name")):
        return "neutral"
    for key in ("categ_lvl2_name", "Product_title"):
        text = str(row.get(key) or "").casefold().replace("’", "'")
        if _WOMEN_RE.search(text):
            return "women"
        if _MEN_RE.search(text):
            return "men"
    return "neutral"


def _vertical(row: dict) -> str:
    return str(row.get("bsns_vrtcl_name") or "").strip().casefold()


def _share(flags) -> Optional[float]:
    flags = list(flags)
    return round(sum(flags) / len(flags), 3) if flags else None


def _top(flags) -> tuple:
    """(share in the top 4, share in the top 12)."""
    flags = list(flags)
    return _share(flags[:HEAD_K]), _share(flags[:PAGE_SIZE])


_TAXONOMY_COLUMNS = ("watch_kind", "item_category", "item_role")


def core_flags(results: list, family: str) -> Optional[list]:
    """[the row IS a `family` device] for a page, by app/device_role.is_core (2026-10-27).
    A row without catalog_taxonomy's load-time columns (a pre-change worktree's rows)
    gets them derived from its vertical and title first, so before and after are scored
    by the same ruler. None when the code has no device_role / catalog_taxonomy."""
    try:
        import pandas as pd

        from app import catalog_taxonomy, device_role
    except ImportError:
        return None
    rows = [dict(r) for r in results]
    missing = [i for i, r in enumerate(rows) if not all(c in r for c in _TAXONOMY_COLUMNS)]
    if missing:
        frame = pd.DataFrame([{"bsns_vrtcl_name": rows[i].get("bsns_vrtcl_name"),
                               "Product_title": rows[i].get("Product_title")} for i in missing])
        catalog_taxonomy.annotate_catalog(frame)
        for i, derived in zip(missing, frame.to_dict(orient="records")):
            for column in _TAXONOMY_COLUMNS:
                rows[i].setdefault(column, derived[column])
    return [device_role.is_core(r, family) for r in rows]


def expected_bundles(spec: QuerySpec) -> tuple:
    """The bundle_types a row accepts under the CURRENT outfit knob.

    The JSON records the default (OUTFIT_BUNDLES_ENABLED=false), where an outfit-worded
    clothing row is a flat page. With the knob on, the same query routes to 'outfit' by
    regex (app/translator.detect_bundle_type, which reads the knob at call time), so
    'outfit' is accepted too: else the documented revert arm scored every outfit row
    bundle_ok=False and listed it as misrouted (Oct 15 review). The JSON's own value
    stays accepted (a translator failure is flat with either knob value). Code without
    the knob (a HEAD worktree) keeps the JSON's: its outfit route is what is measured."""
    if not getattr(cfg, "OUTFIT_BUNDLES_ENABLED", False) or "outfit" in spec.bundles:
        return spec.bundles
    from app.translator import detect_bundle_type   # lazy: only with the knob present
    if detect_bundle_type(spec.query) == "outfit":
        return spec.bundles + ("outfit",)
    return spec.bundles


def _fit_flags(spec: QuerySpec, titles) -> list:
    """[the title fits the context]: none of context_none_of, one of context_any_of."""
    return [(spec.none_re is None or not spec.none_re.search(t))
            and (spec.any_re is None or bool(spec.any_re.search(t))) for t in titles]


def _vertical_flags(spec: QuerySpec, results) -> list:
    """[the row's vertical is one of vertical_in and none of vertical_not]."""
    return [(not spec.vertical_in or _vertical(r) in spec.vertical_in)
            and _vertical(r) not in spec.vertical_not for r in results]


def page_metrics(spec: QuerySpec, payload: dict, relevant=None) -> dict:
    """Score one served page. Flat-page type metrics only for a flat page with
    expected types; outfit metrics only for an outfit; the rest wherever their spec
    keys are set. None = not scored (blank in the CSV)."""
    results = list(payload.get("results") or [])[:PAGE_SIZE]
    titles = [str(r.get("Product_title") or "") for r in results]
    bundle = payload.get("bundle_type") or None
    intents = [str(i) for i in payload.get("interpreted_as") or []]
    m = {
        "bundle_type": bundle or "",
        "bundle_ok": bundle in expected_bundles(spec),
        "no_match": bool(payload.get("no_match")),
        "n_results": len(results),
        "types_page": ",".join(type_label(r) for r in results),
        "n_sponsored": sum(bool(r.get("is_sponsored")) for r in results),
        "rerank_succeeded": payload.get("rerank_succeeded"),
        "intents": " | ".join(intents),
        "constraints": json.dumps(payload.get("constraints") or [], ensure_ascii=False,
                                  sort_keys=True),
    }
    if not bundle and spec.types:
        miss = [row_type(r) not in spec.types for r in results]
        m["mismatch_top4"], m["mismatch_top12"] = _top(miss)
        # 0 = no mismatch on the page
        m["first_mismatch"] = miss.index(True) + 1 if True in miss else 0
        m["unknown_top12"] = _share(row_type(r) == "unknown" for r in results)
    if spec.none_re or spec.any_re:
        m["context_fit_top4"], m["context_fit_top12"] = _top(_fit_flags(spec, titles))
    if spec.vertical_in or spec.vertical_not:
        m["vertical_top4"], m["vertical_top12"] = _top(_vertical_flags(spec, results))
    if spec.gender:
        wrong = "men" if spec.gender == "women" else "women"
        m["wrong_gender_top4"], m["wrong_gender_top12"] = _top(
            row_gender(r) == wrong for r in results)
    if relevant:
        m["P@4"] = round(precision_at_k(titles, relevant, HEAD_K), 3)
        m["P@12"] = round(precision_at_k(titles, relevant, PAGE_SIZE), 3)
    if spec.core and not bundle:
        flags = core_flags(results, spec.core)
        if flags is not None:
            m["core_top4"], m["core_top12"] = _top(flags)
            # 0 = no core row on the page
            m["first_core"] = flags.index(True) + 1 if True in flags else 0
    quality = payload.get("match_quality")
    if isinstance(quality, dict) and "weak" in quality:
        m["match_weak"] = bool(quality["weak"])
    if bundle == "outfit":
        kinds = [row_type(r) for r in results]
        lead = next((i for i, k in enumerate(kinds) if k != "apparel"), len(kinds))
        m["garment_slots_first"] = lead
        m["first_non_garment_slot"] = lead + 1 if lead < len(kinds) else 0
        genders = {row_gender(r) for r in results}
        m["mixed_gender"] = "women" in genders and "men" in genders
    if bundle:
        m["slot_intent_types"] = ",".join(
            slot_type(r.get("source_intent") or "") for r in results)
    for name, rx in (("bad", spec.bad_re), ("good", spec.good_re)):
        if rx is not None:
            m[f"intents_{name}"] = sum(bool(rx.search(i)) for i in intents)
            m[f"items_{name}"] = sum(bool(rx.search(t)) for t in titles)
    return m


def error_labels(errors) -> tuple:
    """(fell_back, partial): a 'partial' still used the LLM's output (cached by main,
    not degraded in run_eval); anything else means a stage fell back."""
    errors = errors or []
    fell = [str(e.get("stage")) for e in errors if e.get("code") != "partial"]
    part = [f"{e.get('stage')}:partial" for e in errors if e.get("code") == "partial"]
    return ";".join(fell), ";".join(part)


# ------------------------------------------------------------------ pages 1+2 (2026-12-01)
# The pre-call review check (eval/score_review_queries.py over data/review_queries.json;
# the Nov 26 review: "all these checks you should be doing before we come to the call").
# All 0 LLM: page 2 is fetched as the UI fetches it (follow_up=True: from page_cache, or a
# fallen-back page's degraded store), the rest reads the two pages and the INFO lines
# app.main logged for page 1 (counts and fixed flags only: safety.md).
TITLE_SEP = " || "
TITLE_CHARS = 80
# The product-family ruler (2026-12-01): over 20 pages built without an LLM (11 BM25
# pages, 9 raw retrieval heads) one family took <= 3 of 12 cards everywhere but the two
# Nov 26 complaint pages (E6 keyword 6, G5 keyword 7), hence the bars' max 3
_HEAD_CUT_RE = re.compile(r"\s[|]\s|\s-\s|,|\bwith\b|\bbundle\b|\bfor\b")
_HEAD_DROP = frozenset({"all", "new", "the", "latest", "brand", "2022", "2023", "release"})
# Who a garment is for is no product family: "ROMWE Women's Floral Wrap Dress" and "ROMWE
# Women's Solid Midi Dress" are two ROMWE dresses, not one family (the key read 'romwe
# women s' for 223 catalog dresses before this was dropped)
_HEAD_PEOPLE_RE = re.compile(r"\b(?:womens|women|woman|mens|men|ladies|girls?|boys?|kids?|"
                             r"juniors?|unisex|toddlers?)(?:['’]s)?\b")
_HEAD_TOKENS = 3
# An image URL the eyeball strip may show: https, no quote, space, angle bracket, pipe or
# control character (the rule of ui_common.safe_img; anything else is written as '')
_SAFE_IMG_RE = re.compile(r"https://[^\s\"'<>|\\\x00-\x1f\x7f]+")
# app/main.py _log_device_decision / _without_excluded, read by device_gate and
# excluded_rows (tests/test_score_review_queries.py pins them against main.py's own lines)
_GATE_ACTED_RE = re.compile(r"Device-role ranking: device ask acted \(path=(\w+), "
                            r"core_pool=(\d+), topped_up=(\d+), core_window=(\d+)\)")
_GATE_DROPPED_RE = re.compile(r"Device-role ranking: device ask dropped \((\w+), "
                              r"core_pool=(\d+), read_in=(\d+)\)")
_EXCL_DROPPED_RE = re.compile(r"Exclusions: (\d+) of (\d+) pool rows dropped")
_EXCL_ALL_RE = re.compile(r"Exclusions: every one of (\d+) pool rows matched")


def head_key(title) -> str:
    """A title's product family: case-folded, parentheticals dropped, cut at ' | ', ' - ',
    ',', 'with', 'bundle' or 'for', filler words dropped ('new', 'latest', '2023'...) and
    who it is for ("Women's", "Men's", "Girls", ...), then the first 3 alphanumeric
    tokens: 'Echo Dot (4th Gen) | Smart speaker with Alexa' and 'Echo Dot (3rd Gen)
    Charcoal Bundle' are both 'echo dot'."""
    text = re.sub(r"\([^)]*\)", " ", str(title or "").casefold())
    text = _HEAD_CUT_RE.split(text)[0]
    text = _HEAD_PEOPLE_RE.sub(" ", text)
    tokens = [w for w in re.findall(r"[a-z0-9]+", text) if w not in _HEAD_DROP]
    return " ".join(tokens[:_HEAD_TOKENS])


def head_repeat(titles) -> tuple:
    """(most cards of one product family, its head_key) over `titles`; (0, '') when no
    title has a key. A tie keeps the family seen first."""
    counts = Counter(k for k in map(head_key, titles) if k)
    if not counts:
        return 0, ""
    key, n = counts.most_common(1)[0]
    return n, key


def _title_key(title) -> str:
    try:
        from app.search import title_key
    except ImportError:   # a tree from before 2026-10-15
        return "" if title is None else str(title).casefold()
    return title_key(title)


def duplicate_cards(rows) -> list:
    """[(position, earlier position, 'title' | 'image')] for every card that repeats an
    earlier card: the same title (search.title_key, case-folded) or the same non-empty
    image URL. Positions are 1-based."""
    titles, images, out = {}, {}, []
    for pos, row in enumerate(rows, 1):
        title = _title_key(row.get("Product_title"))
        image = row.get("img_url")
        image = image.strip() if isinstance(image, str) else ""
        if title and title in titles:
            out.append((pos, titles[title], "title"))
        elif image and image in images:
            out.append((pos, images[image], "image"))
        if title:
            titles.setdefault(title, pos)
        if image:
            images.setdefault(image, pos)
    return out


def dup_exact(rows) -> int:
    """Cards that repeat an earlier card (duplicate_cards)."""
    return len(duplicate_cards(rows))


def _judged(row: dict) -> bool:
    """The reranker scored the card (a number, not None / NaN)."""
    score = row.get("rerank_score")
    return isinstance(score, (int, float)) and not isinstance(score, bool) and score == score


def _meal_has_product(meal) -> bool:
    """A plan's meal shows at least one product: an ingredient not listed as missing
    (app/meal_plan.build keeps a meal whose every ingredient found no product)."""
    if not isinstance(meal, dict):
        return False
    ingredients = meal.get("ingredients")
    missing = meal.get("missing")
    missing = {t for t in missing if isinstance(t, str)} if isinstance(missing, list) else set()
    return isinstance(ingredients, list) and any(
        isinstance(t, str) and t and t not in missing for t in ingredients)


def meal_columns(payload: dict) -> dict:
    """n_meals / meals_shared / meals_empty from the meals feature's `meal_plan`
    (2026-12-01: null | {"meals": [{"name", "ingredients", "missing"}],
    "shared": [{"term", "meals"}]}). No field (a tree without the feature) -> {} (blank:
    the scorer SKIPs); null -> 0 / 0 / 0. n_meals counts the meals that show at least one
    product, meals_empty the named meals that show none (every ingredient missing: the
    Nov 26 ask is "by each meal ... the combination of products"); meals_shared counts
    shared ingredients that at least two meals use."""
    if "meal_plan" not in payload:
        return {}
    plan = payload.get("meal_plan")
    if not isinstance(plan, dict):
        return {"n_meals": 0, "meals_shared": 0, "meals_empty": 0}
    meals = plan.get("meals")
    meals = meals if isinstance(meals, list) else []
    shared = plan.get("shared")
    n_shared = 0
    for item in shared if isinstance(shared, list) else ():
        used = item.get("meals") if isinstance(item, dict) else None
        if isinstance(used, list) and len({m for m in used if isinstance(m, (int, str))}) >= 2:
            n_shared += 1
    shown = sum(_meal_has_product(meal) for meal in meals)
    return {"n_meals": shown, "meals_shared": n_shared, "meals_empty": len(meals) - shown}


def safe_image(url) -> str:
    """The URL when the eyeball strip may show it (_SAFE_IMG_RE), else ''."""
    url = url.strip() if isinstance(url, str) else ""
    return url if _SAFE_IMG_RE.fullmatch(url) else ""


def device_gate(query: str, bundle, lines) -> tuple:
    """(device_gate, topped_up) for one page-1 search. device_gate: 'none' (no device ask,
    or an accessory ask), 'n/a' (a bundle: the gate runs on flat pages only), 'off'
    (TYPE_AWARE_RANKING or DEVICE_ROLE_RANKING off), 'acted:normal' / 'acted:drifted' /
    'dropped:minority_pool' / 'dropped:no_core_rows' (app.main's line), 'nolog' (an ask
    reached no gate: no_match, a guarded query, a failed search, or a tree from before
    2026-12-01, whose normal acted path logged nothing), 'nocapture' (logging.disable
    blocked app.main's INFO lines: main_log_lines could not read them); '' in a tree
    without device_role. topped_up = the line's catalog top-up rows (kept when acted,
    removed again with a dropped ask: its read_in), else None."""
    try:
        from app.device_role import requested_device
    except ImportError:   # a tree from before 2026-10-27
        return "", None
    ask = requested_device(query)
    if ask is None or getattr(ask, "accessory_asked", False):
        return "none", None
    if bundle:
        return "n/a", None
    if not (getattr(cfg, "TYPE_AWARE_RANKING", False)
            and getattr(cfg, "DEVICE_ROLE_RANKING", False)):
        return "off", None
    if getattr(lines, "captured", True) is False:
        return "nocapture", None
    for line in reversed(list(lines)):
        m = _GATE_ACTED_RE.search(line)
        if m:
            return f"acted:{m.group(1)}", int(m.group(3))
        m = _GATE_DROPPED_RE.search(line)
        if m:
            return f"dropped:{m.group(1)}", int(m.group(3))
    return "nolog", None


def excluded_rows(lines) -> str:
    """'X/Y' (X of Y pool rows dropped as stated exclusions), 'all:Y' (every row matched,
    none dropped) or '' (no exclusion acted), from app.main's 'Exclusions:' line (the
    last one); 'nocapture' when the lines could not be read (device_gate)."""
    if getattr(lines, "captured", True) is False:
        return "nocapture"
    for line in reversed(list(lines)):
        m = _EXCL_DROPPED_RE.search(line)
        if m:
            return f"{m.group(1)}/{m.group(2)}"
        m = _EXCL_ALL_RE.search(line)
        if m:
            return f"all:{m.group(1)}"
    return ""


class _LogLines(list):
    """main_log_lines' messages; `captured` is False when logging.disable blocked INFO."""
    captured = True


@contextlib.contextmanager
def main_log_lines(name: str = "app.main"):
    """The INFO+ messages `name` logs inside the block, whatever the logging set-up (the
    CLI sets the root to WARNING before app.main's basicConfig; a notebook has its own).
    When the logger would drop INFO, it is raised to INFO for the block and its INFO lines
    are kept from the console: only what was shown before is passed on to the parent
    handlers, so the run prints what it printed without this. A disabled logger (a
    dictConfig with disable_existing_loggers) is enabled for the block and shows nothing,
    as before; a process-wide logging.disable(INFO or above) cannot be read around:
    `captured` is then False and device_gate / excluded_rows say 'nocapture'."""
    lines = _LogLines()
    log = logging.getLogger(name)
    disabled = log.disabled
    shown = logging.CRITICAL + 1 if disabled else log.getEffectiveLevel()
    quiet = shown > logging.INFO
    lines.captured = log.manager.disable < logging.INFO

    class _Lines(logging.Handler):
        def emit(self, record):
            try:
                lines.append(record.getMessage())
            except Exception:  # noqa: BLE001 -- a bad record must not fail a search
                pass
            if quiet and record.levelno >= shown and log.parent is not None:
                log.parent.callHandlers(record)

    handler = _Lines(level=logging.INFO)
    level, propagate = log.level, log.propagate
    log.addHandler(handler)
    log.disabled = False
    if quiet:
        log.setLevel(logging.INFO)
        log.propagate = False
    try:
        yield lines
    finally:
        log.removeHandler(handler)
        log.setLevel(level)
        log.propagate = propagate
        log.disabled = disabled


def keyword_knobs() -> dict:
    """The knobs that shape a /keyword_search page (2026-12-01: one card per product, the
    family cap; VARIANT_COLLAPSE decides Fashion style groups)."""
    return {name: getattr(cfg, name, "absent")
            for name in ("KEYWORD_DEDUP", "KEYWORD_FAMILY_CAP", "VARIANT_COLLAPSE")}


@contextlib.contextmanager
def keyword_search_fn(engine=None):
    """(fetch, build seconds or None) for the pre-call check's keyword side: fetch(query,
    page, page_size, sponsored) = app.main.keyword_search called as the API serves it
    (every endpoint parameter passed; 0 LLM). The engine: `engine` (set for the block
    only), else the API's own (main._keyword_engine), else one built here on the loaded
    catalog as the API's start-up does -- KeywordSearchEngine().index(get_dataframe()):
    BM25 plus the product groups, ~50-60 s on the laptop's 300K rows -- and left on
    main._keyword_engine for the next check, as the API keeps it."""
    import app.main as main

    previous, build_s = main._keyword_engine, None
    if engine is None and previous is None:
        from app.keyword_search import KeywordSearchEngine
        from app.search import get_dataframe

        t0 = time.perf_counter()
        engine = KeywordSearchEngine()
        engine.index(get_dataframe())
        build_s = time.perf_counter() - t0
        previous = engine
    elif engine is None:
        engine = previous
    params = inspect.signature(main.keyword_search).parameters

    def fetch(query: str, page: int, page_size: int, sponsored: bool) -> dict:
        kwargs = {"query": query, "top_k": page_size, "page": page, "sponsored": sponsored}
        for name, p in params.items():
            if name not in kwargs and p.default is not p.empty:
                kwargs[name] = getattr(p.default, "default", p.default)
        return main.keyword_search(**kwargs)

    main._keyword_engine = engine
    try:
        yield fetch, build_s
    finally:
        main._keyword_engine = previous


def effective_config() -> dict:
    """app.main.effective_config() (the dict the API and the App log at start-up as
    "Effective config:"; no key, token or query), plus the meals knob when that dict has
    no meal key, and RERANK_INPUT_K as app/reranker.py imported it BY VALUE (CLAUDE.md:
    set it in the env before the first app import, else main.py's window and the reranker
    disagree). 0 LLM."""
    import app.main as main
    import app.reranker as reranker_module

    out = dict(main.effective_config())
    if not any(k.startswith("meal") for k in out):
        out["meal_plans"] = getattr(cfg, "MEAL_PLANS_ENABLED", "absent")
    out["rerank_input_k (reranker)"] = getattr(reranker_module, "RERANK_INPUT_K", "absent")
    return out


def two_page_metrics(spec: QuerySpec, payload: dict, page2: Optional[dict]) -> dict:
    """The page-1 + page-2 columns: the cards of pages 1 and 2 as served at PAGE_SIZE
    (page 1 alone when page 2 failed). A page 1 served WHOLE -- longer than PAGE_SIZE: a
    meal plan, app.main serves every slot on page 1 and page 2 is empty -- counts every
    card, so the last meal's slots are read too; the *_top12 columns read the first
    PAGE_SIZE cards. The rulers read the raw titles, as page_metrics does (a regex with a
    literal space must not judge one card two ways); titles_top24 is spacing-folded for
    display. context_fit_top24 / items_bad_top24 / vertical_top24 only where the spec sets
    their rulers; core_top24 only for a `core` row's flat page, as core_top12 (2026-12-01:
    E2's page 2 drifted to cameras behind 12 phones on page 1)."""
    served = list(payload.get("results") or [])
    page1 = served if len(served) > PAGE_SIZE else served[:PAGE_SIZE]
    rows = page1 + list((page2 or {}).get("results") or [])[:PAGE_SIZE]
    titles = [str(r.get("Product_title") or "") for r in rows]
    n_head, key = head_repeat(titles[:PAGE_SIZE])
    shown = (" ".join(t.split()).replace(TITLE_SEP.strip(), "|")[:TITLE_CHARS]
             for t in titles)
    m = {
        "total_results": payload.get("total_results"),
        "judged_top12": _share(_judged(r) for r in page1[:PAGE_SIZE]),
        "judged_top24": _share(_judged(r) for r in rows),
        "dup_exact_top24": dup_exact(rows),
        "head_repeat_top12": n_head,
        "head_repeat_key": key,
        "images_top24": TITLE_SEP.join(safe_image(r.get("img_url")) for r in rows),
        "titles_top24": TITLE_SEP.join(shown),
    }
    if spec.none_re or spec.any_re:
        m["context_fit_top24"] = _share(_fit_flags(spec, titles))
    if spec.vertical_in or spec.vertical_not:
        m["vertical_top24"] = _share(_vertical_flags(spec, rows))
    if spec.bad_re is not None:
        m["items_bad_top24"] = sum(bool(spec.bad_re.search(t)) for t in titles)
    if spec.core and not payload.get("bundle_type"):
        flags = core_flags(rows, spec.core)
        if flags is not None and flags:
            m["core_top24"] = _share(flags)
    m.update(meal_columns(payload))
    return m


# ------------------------------------------------------------------ memoisation
_RERANK_FIELDS = ("rerank_score", "bayesian_rating", "final_score", "reason")


def _dump(value) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _row_key(row: dict):
    ci = row.get("catalog_index")
    return ("ci", int(ci)) if ci is not None else ("title", str(row.get("Product_title")))


def _rerank_input_k() -> int:
    """The reranker's window, read where the reranker reads it."""
    import app.reranker as reranker_module

    return getattr(reranker_module, "RERANK_INPUT_K", cfg.RERANK_INPUT_K)


class Memo:
    """The first arm's LLM outputs for one (query, repeat), replayed to the second.

    Keys carry everything the LLM saw that can differ between arms: the translator
    sees the query and mode either way; the reranker's prompt is fixed by the query,
    the window (catalog_index in order: the same rows render the same lines), the
    constraints and top_k. A rerank output is stored as each row's key plus the
    fields the reranker set, and replayed ONTO the current call's rows: the same row
    can reach the ON arm under another source_intent (the bundle keep filter), and
    slotting reads it."""

    def __init__(self):
        self.translate, self.rerank, self.reused = {}, {}, set()

    def reset(self):
        self.translate.clear()
        self.rerank.clear()
        self.reused = set()


def memo_translate(real, memo: Memo):
    """Wrap app.main.understand_query (the name main CALLS) with the memo."""
    def understand_query(user_query, mode=None, errors=None, **kwargs):
        key = (user_query, mode, _dump(kwargs))
        if key in memo.translate:
            out, errs = copy.deepcopy(memo.translate[key])
            memo.reused.add("translate")
        else:
            errs = []
            out = real(user_query, mode=mode, errors=errs, **kwargs)
            memo.translate[key] = copy.deepcopy((out, errs))
        if errors is not None:
            # Replayed too: else the reusing arm's fell_back undercounts
            errors.extend(errs)
        return out
    return understand_query


def memo_rerank(real, memo: Memo):
    """Wrap app.main.llm_rerank with the memo (see Memo for the key)."""
    def llm_rerank(query, candidates, top_k, errors=None, constraints=None, **kwargs):
        window = list(candidates[:_rerank_input_k()])
        key = (query, tuple(_row_key(c) for c in window), _dump(constraints), top_k,
               _dump(kwargs))
        if key in memo.rerank:
            stored, errs = memo.rerank[key]
            by_key = {_row_key(c): c for c in window}
            ranked = [{**dict(by_key.get(k, {})), **copy.deepcopy(f)} for k, f in stored]
            errs = copy.deepcopy(errs)
            memo.reused.add("rerank")
        else:
            errs = []
            ranked = real(query, candidates, top_k=top_k, errors=errs,
                          constraints=constraints, **kwargs)
            by_key = {_row_key(c): c for c in window}
            stored = []
            for out in ranked:
                src = by_key.get(_row_key(out), {})
                stored.append((_row_key(out), copy.deepcopy(
                    {k: v for k, v in out.items() if k in _RERANK_FIELDS or k not in src})))
            memo.rerank[key] = (stored, copy.deepcopy(errs))
        if errors is not None:
            errors.extend(errs)
        return ranked
    return llm_rerank


# ------------------------------------------------------------------ running
@contextlib.contextmanager
def _patched(obj, attrs: dict):
    old = {k: getattr(obj, k) for k in attrs}
    for k, v in attrs.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def arms(mode: str) -> list:
    """[(label, knob value)]. Without the knob (pre-change code) one 'head' arm."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if not hasattr(cfg, "TYPE_AWARE_RANKING"):
        return [("head", None)]
    return {"off": [("off", False)], "on": [("on", True)],
            "both": [("off", False), ("on", True)]}[mode]


def search_kwargs(search_fn, rerank: bool) -> dict:
    """EVERY parameter of the endpoint fn, as /chat's _run_search passes them: one
    left out keeps its Query() object as the value. A parameter added later is
    passed its own Query() default."""
    kwargs = dict(top_k=PAGE_SIZE, page=1, rerank=rerank, recommend=False,
                  sponsored=True, translator_mode=None)
    for name, p in inspect.signature(search_fn).parameters.items():
        if name != "query" and name not in kwargs and p.default is not p.empty:
            kwargs[name] = getattr(p.default, "default", p.default)
    return kwargs


def _relevance_sets(specs, catalog) -> dict:
    need = [s for s in specs if s.relevance]
    if not need:
        return {}
    # The served frame, never a fresh read_csv: relevance is matched on the titles
    # as served (the local backend lowercased them in place until 2026-10-15; eval.md)
    from eval.run_eval import build_relevance_set

    if catalog is None:
        from app.search import get_dataframe

        catalog = get_dataframe()
    out = {}
    for s in need:
        rel = build_relevance_set(catalog, s.relevance)
        if not rel:
            print(f"[warn] no relevant products for {s.query!r}: P@k left blank")
        out[s.query] = rel or None
    return out


def _row_text_case() -> str:
    import app.search as search_module

    return getattr(search_module, "ROW_TEXT_CASE", "absent")


def _search_text() -> str:
    """Which product text the vectors embed: 'default' or 'compact_v<N>'
    (SEARCH_TEXT_COMPACT, 2026-11-20); "absent" in an older tree. Read after the search,
    so it names the index that search loaded."""
    import app.search as search_module

    mode = getattr(search_module, "search_text_mode", None)
    return mode() if callable(mode) else "absent"


def _prompts_sha() -> str:
    """run_eval's digest of every prompt (the QE and rerank prompts changed 2026-10-19),
    or "absent" in a tree from before it existed (the selftest travels to worktrees)."""
    try:
        from eval.run_eval import _prompts_sha as digest
    except ImportError:
        return "absent"
    return digest()


def _run_one(main, spec, arm, knob, rep, kwargs, memo, relevant) -> dict:
    if knob is not None:
        cfg.TYPE_AWARE_RANKING = knob
    page_cache.clear()
    memo.reused = set()
    t0 = time.perf_counter()
    with track_usage() as usage, main_log_lines() as log_lines:
        try:
            payload, failure = main.search(query=spec.query, **kwargs), None
        except Exception as e:  # noqa: BLE001 -- one query failing must not end the run
            payload, failure = {}, e
    wall_ms = round((time.perf_counter() - t0) * 1000)
    errors = list(payload.get("errors") or [])
    if failure is not None:
        errors.append({"stage": "search", "code": type(failure).__name__})
    fell_back, partial = error_labels(errors)
    requested = requested_types(spec.query)
    row = {
        "arm": arm, "knob": "absent" if knob is None else knob, "repeat": rep,
        # Outside the arms: it picks the general prompt and routing, so both arms share it
        "outfit_bundles": getattr(cfg, "OUTFIT_BUNDLES_ENABLED", "absent"),
        # The case of the row text the reranker reads; "absent" = code from before
        # 2026-10-15, whose local rows were lowercased (app/search.py ROW_TEXT_CASE)
        "row_text_case": _row_text_case(),
        # 2026-11-20: SEARCH_TEXT_COMPACT re-embeds ~40% of local rows from compact text
        "search_text": _search_text(),
        # Display knobs of 2026-10-19 (owner calls 1 and 2): both change page 1 as
        # served -- the band order and the cards (total_results counts cards) -- so an
        # A/B of either, or a before/after pair, must say which page it scored
        "rejects_after_tail": getattr(cfg, "REJECTS_AFTER_TAIL", "absent"),
        "variant_collapse": getattr(cfg, "VARIANT_COLLAPSE", "absent"),
        # 2026-10-27: device asks order the window, display, sorts and ads, and change the
        # reranker's inputs (a device text, a ` | role=` field); inside the arm's knob
        "device_role_ranking": getattr(cfg, "DEVICE_ROLE_RANKING", "absent"),
        # 2026-12-01: the meals feature's knob (a recipe ask naming no single dish gets
        # named meals: the `meal_plan` field n_meals / meals_shared read); outside the arms
        "meal_plans": getattr(cfg, "MEAL_PLANS_ENABLED", "absent"),
        "prompts_sha": _prompts_sha(),
        "group": spec.group, "query": spec.query,
        "requested": ",".join(sorted(requested)) if requested else "",
        "bundle_expected": "|".join(b or "flat" for b in expected_bundles(spec)),
        "fell_back": fell_back, "partial": partial,
        "memo": ";".join(sorted(memo.reused)),
        # The app's LLM reply memo (2026-10-27), which run() turns off; not the `memo`
        # column, which is this script's own replay of the first arm
        "llm_memo": getattr(cfg, "LLM_MEMO", "absent"),
        "memo_hits": usage.get("memo_hits", 0),
        "llm_calls": usage["calls"], "tokens_total": usage["total_tokens"],
    }
    if failure is None:
        row.update(page_metrics(spec, payload, relevant))
    # Latency only for what this arm actually ran: a replayed stage took ~0 ms
    lat = payload.get("latency_ms") or {}
    row["ms_translate"] = "" if "translate" in memo.reused else lat.get("translate", "")
    row["ms_retrieve"] = lat.get("retrieve", "")
    row["ms_rerank"] = "" if "rerank" in memo.reused else lat.get("rerank", "")
    row["ms_total"] = "" if memo.reused else wall_ms
    # Last, so nothing above (llm_calls, memo, latencies) sees page 2
    row.update(_review_columns(main, spec, kwargs, memo, payload, failure, log_lines))
    return row


def _page_two(main, spec, kwargs, memo) -> tuple:
    """(page-2 payload or None, its LLM calls) as the UI asks for it: follow_up=True on
    results already shown, so it is served from page_cache (or a fallen-back page's
    degraded store) with 0 calls. The calls count provider calls, memo hits and, under
    --mode both, stages this script's replay answered: each means page 2 ran the pipeline
    again. A failed page 2 counts as 'error:<type>' (the scorer's valid bar fails it)."""
    extra = {"page": 2}
    params = inspect.signature(main.search).parameters
    if "follow_up" in params or any(p.kind is p.VAR_KEYWORD for p in params.values()):
        extra["follow_up"] = True   # a tree from before 2026-10-15 has no follow_up
    reused, memo.reused = memo.reused, set()
    try:
        with track_usage() as usage:
            try:
                page2 = main.search(query=spec.query, **{**kwargs, **extra})
            except Exception as e:  # noqa: BLE001 -- reported in the row, never raised
                return None, f"error:{type(e).__name__}"
        return page2, usage["calls"] + usage.get("memo_hits", 0) + len(memo.reused)
    finally:
        memo.reused = reused


def _review_columns(main, spec, kwargs, memo, payload, failure, lines) -> dict:
    """The 2026-12-01 columns (COLUMNS): the device gate and exclusions page 1 logged,
    then page 2 and the two-page rulers; no page 2 when page 1 raised."""
    gate, topped_up = device_gate(spec.query, payload.get("bundle_type") or None, lines)
    out = {"device_gate": gate, "topped_up": topped_up, "excluded_rows": excluded_rows(lines)}
    if failure is None:
        page2, out["p2_llm_calls"] = _page_two(main, spec, kwargs, memo)
        out.update(two_page_metrics(spec, payload, page2))
    return out


def _print_row(row: dict) -> None:
    bits = [f"{row['arm']:4s} r{row['repeat']} {row['query'][:44]!r:47s}"]
    for label, col in (("mm4", "mismatch_top4"), ("mm12", "mismatch_top12"),
                       ("ctx4", "context_fit_top4"), ("vert4", "vertical_top4"),
                       ("core4", "core_top4"), ("core12", "core_top12"),
                       ("P@12", "P@12"), ("garm1st", "garment_slots_first"),
                       ("bad", "items_bad"), ("good", "items_good")):
        if row.get(col) not in (None, ""):
            bits.append(f"{label}={row[col]}")
    if row.get("bundle_type"):
        bits.append(f"bundle={row['bundle_type']}")
    if row.get("device_gate") not in (None, "", "none", "n/a"):
        bits.append(f"gate={row['device_gate']}")
    if row.get("dup_exact_top24"):
        bits.append(f"dup24={row['dup_exact_top24']}")
    if row.get("p2_llm_calls") not in (None, "", 0):
        bits.append(f"P2_CALLS={row['p2_llm_calls']}")
    if row["fell_back"]:
        bits.append(f"FELL_BACK={row['fell_back']}")
    if row["memo"]:
        bits.append(f"memo={row['memo']}")
    print(" ".join(bits))


def model_label() -> str:
    """The model the run used (else the one cfg selects), safe for a file name."""
    model = active_model()
    if not model:
        model = {"openai": cfg.OPENAI_MODEL, "gemini": cfg.GEMINI_MODEL,
                 "anthropic": cfg.ANTHROPIC_MODEL}.get(cfg.LLM_PROVIDER, cfg.LLM_PROVIDER)
    return model or "unknown"


def csv_path(out_dir, mode_label, tag="") -> Path:
    """eval_results/page_types_<mode>_<model>[_<tag>]_<ts>.csv"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = re.sub(r"[^A-Za-z0-9._-]+", "_", model_label())
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return out_dir / f"page_types_{mode_label}_{model}{'_' + tag if tag else ''}_{ts}.csv"


def _csv_row(row: dict) -> dict:
    return {k: ("" if v is None else v) for k, v in row.items()}


def run(mode="both", repeats=1, rerank=True, queries=None, relevance=None,
        out_dir=None, tag="", load=True, catalog=None):
    """Run every query `repeats` times per arm; write the CSV; print the summary.

    Returns (csv_path, rows). `load=False` and `catalog` are for the offline selftest
    (no catalog load); 10_page_eval.py passes out_dir (the UC Volume) and a tag."""
    import app.main as main

    # The app's LLM reply memo (2026-10-27) would replay the first sample of every
    # request: each arm and repeat must sample the model. A plain assignment, not
    # app.llm_memo, so this file still runs in a worktree from before the memo existed
    cfg.LLM_MEMO = False
    specs = _specs(queries, relevance)
    plan = arms(mode)
    mode_label = "head" if plan[0][0] == "head" else mode
    if mode == "both" and len(plan) == 1:
        print("!! cfg.TYPE_AWARE_RANKING does not exist (pre-change code): one 'head' "
              "arm instead of off + on")
    if load:
        from app.search import load_index

        load_index()
    relevant = _relevance_sets(specs, catalog)
    # Short on purpose: a HEAD worktree under the scratch dir sits near Windows' 260-char
    # path limit ("rel_context" = data/eval_queries_context.json)
    rel = "rel_" + Path(relevance).stem.removeprefix("eval_queries_") if relevance else ""
    tag = "_".join(t for t in (tag, "" if rerank else "rerank_off", rel) if t)

    memo = Memo()
    # Only `both` replays: a single arm's repeats must each sample the LLM afresh
    patches = ({"understand_query": memo_translate(main.understand_query, memo),
                "llm_rerank": memo_rerank(main.llm_rerank, memo)} if len(plan) > 1 else {})
    kwargs = search_kwargs(main.search, rerank)
    knob_before = getattr(cfg, "TYPE_AWARE_RANKING", _ABSENT)
    out_path = csv_path(out_dir or cfg.EVAL_RESULTS_DIR, mode_label, tag)
    print(f"=== page-type eval: mode={mode_label}, {len(specs)} queries x {repeats} "
          f"repeat(s), arms={[a for a, _ in plan]}, rerank={'on' if rerank else 'off'} ===")
    rows = []
    # Opened BEFORE the first LLM call (an unwritable path fails now, not after the
    # spend) and flushed per row, so an interrupted run keeps what it measured
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, restval="", extrasaction="ignore")
        writer.writeheader()
        try:
            with _patched(main, patches):
                # Repeats outermost: a provider hiccup then hits different queries,
                # not every repeat of one
                for rep in range(1, repeats + 1):
                    for spec in specs:
                        memo.reset()
                        for arm, knob in plan:
                            rows.append(_run_one(main, spec, arm, knob, rep, kwargs, memo,
                                                 relevant.get(spec.query)))
                            writer.writerow(_csv_row(rows[-1]))
                            f.flush()
                            _print_row(rows[-1])
        finally:
            if knob_before is not _ABSENT:
                cfg.TYPE_AWARE_RANKING = knob_before
            page_cache.clear()  # nothing from a forced knob value outlives the run

    summarise(rows, specs, rerank, out_path)
    return out_path, rows


# ------------------------------------------------------------------ summary
_SUMMARY_COLS = (
    ("mm4", "mismatch_top4"), ("mm12", "mismatch_top12"), ("unk12", "unknown_top12"),
    ("ctx4", "context_fit_top4"), ("ctx12", "context_fit_top12"),
    ("vert4", "vertical_top4"), ("vert12", "vertical_top12"),
    ("wrongG12", "wrong_gender_top12"), ("P@4", "P@4"), ("P@12", "P@12"),
    ("core4", "core_top4"), ("core12", "core_top12"), ("weak", "match_weak"),
    ("garm1st", "garment_slots_first"), ("int_bad", "intents_bad"),
    ("int_good", "intents_good"), ("item_bad", "items_bad"), ("item_good", "items_good"),
)


def _mean(rows, col) -> Optional[float]:
    vals = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
    return round(mean(vals), 3) if vals else None


def summarise(rows, specs, rerank, out_path) -> dict:
    arm_names = list(dict.fromkeys(r["arm"] for r in rows))
    print("\n=== Per query, mean over repeats (blank = not scored) ===")
    for spec in specs:
        for arm in arm_names:
            mine = [r for r in rows if r["query"] == spec.query and r["arm"] == arm]
            bits = [f"{label}={v}" for label, col in _SUMMARY_COLS
                    if (v := _mean(mine, col)) is not None]
            firsts = [r.get("first_mismatch") for r in mine
                      if r.get("first_mismatch") not in (None, "")]
            if firsts:
                bits.append(f"1st_mm={firsts}")
            bundles = sorted({r.get("bundle_type") or "flat" for r in mine})
            mixed = [r for r in mine if r.get("mixed_gender") is True]
            if mixed:
                bits.append(f"mixed_gender={len(mixed)}/{len(mine)}")
            print(f"  {spec.query[:44]:44s} {arm:4s} [{'/'.join(bundles)}] {' '.join(bits)}")

    print("\n=== Page-1 types, stakeholder queries ===")
    for spec in specs:
        if spec.group != "stakeholder":
            continue
        print(f"  {spec.query}")
        for r in rows:
            if r["query"] == spec.query:
                print(f"    {r['arm']:4s} r{r['repeat']}: {r.get('types_page', '')}")

    print("\n=== Mean over all scored rows ===")
    summary = {}
    for label, col in _SUMMARY_COLS:
        means = {arm: _mean([r for r in rows if r["arm"] == arm], col) for arm in arm_names}
        if all(v is None for v in means.values()):
            continue
        summary[col] = means
        cells = "  ".join(f"{arm}={'-' if v is None else v}" for arm, v in means.items())
        delta = ""
        if arm_names == ["off", "on"] and None not in means.values():
            delta = f"  (on-off {means['on'] - means['off']:+.3f})"
        print(f"  {label:9s} {cells}{delta}")

    degraded = [r for r in rows if r["fell_back"]]
    partial = [r for r in rows if r["partial"]]
    misrouted = [r for r in rows if r.get("bundle_ok") is False]
    print("\n=== Validity ===")
    if degraded:
        print(f"  !! {len(degraded)}/{len(rows)} RUNS RAN DEGRADED "
              f"({sorted({r['fell_back'] for r in degraded})}) -- those rows do NOT "
              "measure the full pipeline. Fix the cause before quoting them.")
    else:
        print(f"  degraded     = 0/{len(rows)}")
    if partial:
        print(f"  !  {len(partial)}/{len(rows)} runs had a PARTIAL stage "
              f"({sorted({lab for r in partial for lab in r['partial'].split(';')})}): "
              "the LLM's output was still used -- not a fallback")
        if any("translate:partial" in r["partial"] for r in partial):
            print("  !  translate:partial on ordinary shopper text is a guard false positive "
                  "or a screened reply: investigate before quoting these numbers")
    if misrouted:
        print(f"  !  routing differs from expected on {len(misrouted)} run(s): "
              + "; ".join(sorted({f"{r['query']!r} -> {r.get('bundle_type') or 'flat'}"
                                  for r in misrouted})))
    page2_calls = [r for r in rows if r.get("p2_llm_calls") not in (None, "", 0)]
    if page2_calls:
        print(f"  !  page 2 was not served from page_cache on {len(page2_calls)} run(s) "
              f"({sorted({str(r['p2_llm_calls']) for r in page2_calls})} LLM calls): a "
              "follow-up page re-ran the pipeline")
    reused = [r for r in rows if r["memo"]]
    if reused:
        print(f"  memo         = {len(reused)} run(s) replayed the first arm's LLM output "
              "(no latency recorded for those stages)")
    model = active_model()
    print(f"  llm          = {model or 'none built (no LLM call was made)'} "
          f"(seed sent: {'yes' if model and seed_sent() else 'no'})")
    knobs = {r["arm"]: r["knob"] for r in rows}
    print("  knob         = " + ("TYPE_AWARE_RANKING absent (pre-change code)"
                                 if "absent" in knobs.values() else
                                 ", ".join(f"{a}: TYPE_AWARE_RANKING={k}"
                                           for a, k in knobs.items())))
    print("  outfits      = OUTFIT_BUNDLES_ENABLED="
          + ",".join(sorted({str(r.get("outfit_bundles", "absent")) for r in rows})))
    print("  meals        = MEAL_PLANS_ENABLED="
          + ",".join(sorted({str(r.get("meal_plans", "absent")) for r in rows})))
    print("  row text     = "
          + ",".join(sorted({str(r.get("row_text_case", "absent")) for r in rows})))
    print("  search text  = "
          + ",".join(sorted({str(r.get("search_text", "absent")) for r in rows})))
    print("  display      = " + "; ".join(
        f"{name}=" + ",".join(sorted({str(r.get(column, "absent")) for r in rows}))
        for name, column in (("REJECTS_AFTER_TAIL", "rejects_after_tail"),
                             ("VARIANT_COLLAPSE", "variant_collapse"),
                             ("DEVICE_ROLE_RANKING", "device_role_ranking"))))
    print("  prompts_sha  = "
          + ",".join(sorted({str(r.get("prompts_sha", "absent")) for r in rows})))
    print(f"  rerank_on    = {rerank}")
    print("  llm_memo     = " + ",".join(sorted({str(r.get("llm_memo", "absent")) for r in rows}))
          + f" ({sum(int(r.get('memo_hits') or 0) for r in rows)} memo hits)")
    print(f"  backend      = {(cfg.SEARCH_BACKEND or 'local').lower()}")
    print(f"  saved to     = {out_path}")
    summary["n_runs"], summary["n_degraded"] = len(rows), len(degraded)
    return summary


# ------------------------------------------------------------------ offline selftest
def _fake_row(ci, title, vertical, categ, gender=None, score=0.9, shape="databricks",
              typed=False):
    """A catalog row in each backend's shape: Databricks keeps the case and None for a
    missing gender; 'local' fills '' and is LOWERCASED, the local shape until
    2026-10-15, kept so the selftest still proves main.py reads either case."""
    row = {"catalog_index": ci, "Product_title": title, "bsns_vrtcl_name": vertical,
           "categ_lvl2_name": categ, "gender": gender, "score": score,
           "parent_asin": f"SELFTEST{ci}", "average_rating": 4.5, "rating_number": 120,
           "price": 25.0}
    if shape == "local":
        row.update(Product_title=title.lower(), bsns_vrtcl_name=vertical.lower(),
                   categ_lvl2_name=categ.lower(), gender=gender or "")
    if typed:
        row[TYPE_COLUMN] = classify_title(title)[0] if is_fashion(vertical) else None
    return row


_BEACH = [("Women's Linen Sundress", "Fashion", "Women's Clothing", None),
          ("Flat Sandals for Women", "Fashion", "Women's Clothing", None),
          ("Gold Drop Earrings", "Fashion", "Women's Clothing", None),
          ("Bridal Lace Gown", "Fashion", "Women's Clothing", None),
          ("Beach Cover-Up Kaftan", "Fashion", "Women's Clothing", None),
          ("Lens Cleaning Cloths", "Electronics", "Camera Accessories", None),
          ("Men's Linen Shirt", "Fashion", "Men's Clothing", "men")]


def _selftest_metrics():
    """Rulers and metrics on hand-built pages, in BOTH row shapes."""
    spec = prepare({"query": "clothes for a beach wedding", "types": ["apparel"],
                    "bundle": None, "vertical_in": ["Fashion"], "gender": "women",
                    "context_none_of": ["bridal", "gown", "cover up"],
                    "component_bad": r"\bsandals?\b"})
    expected = {"types_page": "apparel,footwear,jewelry,apparel,apparel,electronics,apparel",
                "mismatch_top4": 0.5, "mismatch_top12": 0.429, "first_mismatch": 2,
                "unknown_top12": 0.0, "context_fit_top4": 0.75, "context_fit_top12": 0.714,
                "vertical_top4": 1.0, "vertical_top12": 0.857, "wrong_gender_top4": 0.0,
                "wrong_gender_top12": 0.143, "items_bad": 1, "bundle_ok": True}
    for shape in ("databricks", "local"):
        for typed in (False, True):
            results = [_fake_row(i, *t, shape=shape, typed=typed) for i, t in enumerate(_BEACH)]
            m = page_metrics(spec, {"results": results, "interpreted_as": ["linen sundress"]})
            got = {k: m.get(k) for k in expected}
            assert got == expected, (shape, typed, got)
            assert "garment_slots_first" not in m and "P@12" not in m
    # An annotated row's own product_type wins over the title
    assert row_type({TYPE_COLUMN: "footwear", "Product_title": "Linen Dress",
                     "bsns_vrtcl_name": "Fashion"}) == "footwear"
    # NaN/None product_type on a non-Fashion row is no type (it shows its vertical)
    assert type_label({TYPE_COLUMN: float("nan"), "Product_title": "Ring Light",
                       "bsns_vrtcl_name": "electronics"}) == "electronics"
    # Gender traps: substrings never gender a row; non-Fashion rows are neutral
    for row, want in [
        ({"Product_title": "Replacement Band", "bsns_vrtcl_name": "Fashion",
          "categ_lvl2_name": "Watch Accessories", "gender": None}, "neutral"),
        ({"Product_title": "Cowgirl Boots", "bsns_vrtcl_name": "fashion", "gender": ""},
         "neutral"),
        ({"Product_title": "Ramen Noodles for Men", "bsns_vrtcl_name": "Grocery",
          "gender": ""}, "neutral"),
        ({"Product_title": "Unisex Hoodie", "bsns_vrtcl_name": "Fashion", "gender": "unisex"},
         "neutral"),
        ({"Product_title": "mens jogger", "bsns_vrtcl_name": "fashion", "gender": ""}, "men"),
        ({"Product_title": "Ankle Boots", "bsns_vrtcl_name": "Fashion",
          "categ_lvl2_name": "Women’s Shoes", "gender": float("nan")}, "women"),
    ]:
        assert row_gender(row) == want, (row, row_gender(row))
    # Word-bounded terms: no 'nightgown' for gown, 'Cover-Up' and plurals do match
    rx = _terms_re(["gown", "cover up", "coat"])
    assert rx.search("Beach Cover-Up") and rx.search("ball gowns") and rx.search("COATS")
    assert not rx.search("satin nightgown") and not rx.search("raincoat")
    # Outfit page: garment slots, mixed gender, components on intents AND primaries
    spec = prepare({"query": "beach wedding outfit", "bundle": "outfit",
                    "component_good": r"\b(sun)?dress(es)?\b", "component_bad": r"\bclutch\b"})
    slots = [dict(_fake_row(1, "Women's Linen Sundress", "Fashion", "Women's Clothing"),
                  source_intent="linen sundress"),
             dict(_fake_row(2, "Men's Leather Sandals", "Fashion", "Men's Clothing"),
                  source_intent="flat sandals"),
             dict(_fake_row(3, "Straw Clutch", "Fashion", "Women's Clothing"),
                  source_intent="straw clutch")]
    m = page_metrics(spec, {"results": slots, "bundle_type": "outfit",
                            "interpreted_as": ["linen sundress", "flat sandals", "straw clutch"]})
    assert (m["garment_slots_first"], m["first_non_garment_slot"], m["mixed_gender"]) == \
        (1, 2, True), m
    assert m["slot_intent_types"] == "apparel,footwear,bag", m
    assert (m["intents_good"], m["items_good"], m["intents_bad"], m["items_bad"]) == \
        (1, 1, 1, 1), m
    assert m["bundle_ok"] and "mismatch_top4" not in m
    assert error_labels([{"stage": "translate", "code": "partial"},
                         {"stage": "rerank", "code": "LLMError"}]) == \
        ("rerank", "translate:partial")
    # Device core share (2026-10-27), both shapes: a row without the load-time columns
    # (every _fake_row here) gets them derived from its title
    spec = prepare({"query": "gift for a vintage watch collector", "core": "watch"})
    for shape in ("databricks", "local"):
        page = [_fake_row(1, "Men's Automatic Mechanical Wrist Watch", "Fashion",
                          "Men's Clothing", shape=shape),
                _fake_row(2, "Automatic Watch Winder for Single Watch", "Fashion",
                          "Unisex Clothing", shape=shape),
                _fake_row(3, "Screen Cleaner Kit, Laptop Monitor Cleaner", "Electronics",
                          "Computers", shape=shape)]
        m = page_metrics(spec, {"results": page, "match_quality": {"weak": True}})
        if core_flags(page, "watch") is not None:   # None in a pre-change worktree
            assert (m["core_top4"], m["core_top12"], m["first_core"]) ==                 (0.333, 0.333, 1), (shape, m)
            winder_first = page_metrics(spec, {"results": page[1:] + page[:1]})
            assert winder_first["first_core"] == 3 and "match_weak" not in winder_first
        assert m["match_weak"] is True
    # Validation fails fast
    for bad in ({"query": "x", "types": ["shoes"]}, {"query": "x", "bundle": "kit"},
                {"query": "x", "typo": 1}, {"query": "x", "component_bad": "("},
                {"query": "x", "core": "tracker"}):
        try:
            prepare(bad)
        except (ValueError, re.error):
            continue
        raise AssertionError(f"accepted {bad}")


def _selftest_review_columns():
    """The 2026-12-01 rulers on hand-built pages and log lines (no app.main import)."""
    # Product family: parentheticals, cuts and filler words; a tie keeps the first seen
    assert head_key("Echo Dot (4th Gen) | Smart speaker with Alexa") == "echo dot"
    assert head_key("All-new Echo Dot (5th Gen, 2022 release) Bundle with bulb") == "echo dot"
    assert head_key("Amy's Frozen Burrito, Bean & Rice, 6 oz") == "amy s frozen"
    assert head_key("Kasa Smart Plug HS103P2 - 2 pack") == "kasa smart plug"
    assert head_key("") == "" and head_key(None) == ""
    # who it is for is no family: two ROMWE dresses are two families, Amy's stays Amy's
    assert head_key("ROMWE Women's Floral Print Wrap Dress") == "romwe floral print"
    assert head_key("ROMWE Women’s Solid Midi Dress") == "romwe solid midi"
    assert head_key("Nike Mens Revolution 5 Running Shoe") == "nike revolution 5"
    assert head_key("Boyfriend Jeans for Women") == "boyfriend jeans"
    assert head_repeat(["Echo Dot (3rd Gen)", "Kasa Smart Plug", "Echo Dot (4th Gen)",
                        "Kasa Smart Plug Mini"]) == (2, "echo dot")
    assert head_repeat([]) == (0, "")
    # Exact repeats: a case-only title copy, a shared image, never an empty image
    page = [{"Product_title": "Black Midi Dress", "img_url": "https://x/1.jpg"},
            {"Product_title": "BLACK MIDI DRESS", "img_url": "https://x/2.jpg"},
            {"Product_title": "Band 22mm", "img_url": "https://x/3.jpg"},
            {"Product_title": "Band 20mm", "img_url": "https://x/3.jpg"},
            {"Product_title": "Plain Tee", "img_url": ""},
            {"Product_title": "Plain Tank", "img_url": None}]
    assert duplicate_cards(page) == [(2, 1, "title"), (4, 3, "image")]
    assert dup_exact(page) == 2 and dup_exact([]) == 0
    assert [_judged({"rerank_score": v}) for v in (80, 0, 40.5, None, float("nan"), True)] \
        == [True, True, True, False, False, False]
    # Meals: no field -> not scored; null -> 0; a plan -> the meals that show a product,
    # the named meals that show none, and shared terms (>= 2 meals)
    assert meal_columns({"results": []}) == {}
    assert meal_columns({"meal_plan": None}) == \
        {"n_meals": 0, "meals_shared": 0, "meals_empty": 0}
    plan = {"meals": [{"name": "a", "ingredients": ["eggs", "rice"], "missing": []},
                      {"name": "b", "ingredients": ["oil", "tofu"], "missing": ["tofu"]},
                      {"name": "c", "ingredients": ["eggs"]}],
            "shared": [{"term": "eggs", "meals": [0, 2]}, {"term": "salt", "meals": [1]},
                       {"term": "oil", "meals": [1, 1]}, "junk"]}
    assert meal_columns({"meal_plan": plan}) == \
        {"n_meals": 3, "meals_shared": 1, "meals_empty": 0}
    # a meal whose every ingredient found no product is named but shows nothing
    plan["meals"][1]["missing"] = ["oil", "tofu"]
    plan["meals"].append("junk")
    assert meal_columns({"meal_plan": plan}) == \
        {"n_meals": 2, "meals_shared": 1, "meals_empty": 2}
    assert [safe_image(u) for u in ("https://m.media/x.jpg", " https://a/b.png ",
                                    "http://a/b.png", "javascript:alert(1)",
                                    'https://a/b".jpg', "https://a/b c.jpg", None)] == \
        ["https://m.media/x.jpg", "https://a/b.png", "", "", "", "", ""]
    # The gate line app.main logs for page 1 (the last one wins), an exclusion line
    acted = ("Device-role ranking: device ask acted (path=drifted, core_pool=2, "
             "topped_up=13, core_window=15).")
    dropped = "Device-role ranking: device ask dropped (minority_pool, core_pool=0, read_in=0)."
    phone = "smartphone with a great camera"
    gates = [device_gate(phone, None, [dropped, acted]), device_gate(phone, None, [dropped]),
             device_gate(phone, None, ["Exclusions: 3 of 40 pool rows dropped."]),
             device_gate(phone, "setup", [acted]), device_gate("black dress", None, [acted]),
             device_gate("apple watch band", None, [acted])]
    if gates[0] != ("", None):   # "" = a tree without app/device_role.py
        assert gates == [("acted:drifted", 13), ("dropped:minority_pool", 0),
                         ("nolog", None), ("n/a", None), ("none", None), ("none", None)], gates
        old = getattr(cfg, "DEVICE_ROLE_RANKING", _ABSENT)
        try:
            cfg.DEVICE_ROLE_RANKING = False
            assert device_gate(phone, None, [acted]) == ("off", None)
        finally:
            if old is _ABSENT:
                del cfg.DEVICE_ROLE_RANKING
            else:
                cfg.DEVICE_ROLE_RANKING = old
    assert excluded_rows(["x", "Exclusions: 3 of 40 pool rows dropped."]) == "3/40"
    assert excluded_rows(["Exclusions: every one of 12 pool rows matched; none dropped."]) \
        == "all:12"
    assert excluded_rows([acted]) == ""
    # page 1's LAST line wins (a 2x re-retrieval logs a second one)
    assert excluded_rows(["Exclusions: 3 of 40 pool rows dropped.",
                          "Exclusions: 5 of 80 pool rows dropped."]) == "5/80"
    blocked = _LogLines([acted, "Exclusions: 3 of 40 pool rows dropped."])
    blocked.captured = False
    assert excluded_rows(blocked) == "nocapture"
    if gates[0] != ("", None):
        assert device_gate(phone, None, blocked) == ("nocapture", None)
        assert device_gate("black dress", None, blocked) == ("none", None)
    # Two pages: rulers over 24 cards, page 1 alone for the family and judged_top12
    spec = prepare({"query": "summer dress not floral", "context_none_of": ["floral"],
                    "component_bad": r"\bmini\b"})
    p1 = [{"Product_title": f"Solid Midi Dress {i}", "rerank_score": 80} for i in range(12)]
    p2 = [{"Product_title": "Floral Mini Dress", "rerank_score": None}] + \
        [{"Product_title": f"Linen Maxi Dress {i}"} for i in range(11)]
    m = two_page_metrics(spec, {"results": p1, "total_results": 40, "meal_plan": None},
                         {"results": p2})
    assert (m["total_results"], m["judged_top12"], m["judged_top24"], m["context_fit_top24"],
            m["items_bad_top24"], m["dup_exact_top24"], m["head_repeat_top12"],
            m["head_repeat_key"], m["n_meals"]) == \
        (40, 1.0, 0.5, 0.958, 1, 0, 12, "solid midi dress", 0), m
    titles = m["titles_top24"].split(TITLE_SEP)
    assert len(titles) == 24 and titles[12] == "Floral Mini Dress"
    alone = two_page_metrics(spec, {"results": p1[:2]}, None)
    assert alone["judged_top24"] == 1.0 and "n_meals" not in alone \
        and alone["total_results"] is None
    # page 2 is cut at PAGE_SIZE, and a family repeating on page 2 only is no page-1 repeat
    p1b = [{"Product_title": f"Brand{i} Linen Midi Dress"} for i in range(12)]
    p2b = [{"Product_title": f"Echo Dot (Gen {i}) Speaker"} for i in range(14)]
    m = two_page_metrics(spec, {"results": p1b}, {"results": p2b})
    assert (m["head_repeat_top12"], len(m["titles_top24"].split(TITLE_SEP))) == (1, 24), m
    assert two_page_metrics(spec, {"results": p2b[:12]}, None)["head_repeat_top12"] == 12
    # a page 1 served whole (a meal plan: 13 slots, page 2 empty): slot 13 is read too
    grocery = prepare({"query": "three meals", "bundle": "recipe", "vertical_in": ["grocery"],
                       "component_bad": r"\b(frozen (meals?|dinners?)|frying pans?)\b"})
    slots = [_fake_row(i, f"Staple {i} Rice", "Grocery", "Grocery") for i in range(12)] + \
        [_fake_row(12, "Banquet Frozen Dinner Salisbury Steak", "Grocery", "Grocery"),
         _fake_row(13, "Cast Iron Frying  Pan", "Home", "Kitchen")]
    whole = {"results": slots, "bundle_type": "recipe", "total_results": 14,
             "meal_plan": {"meals": [{"name": "a", "ingredients": ["rice"], "missing": []}],
                           "shared": []}}
    m = two_page_metrics(grocery, whole, {"results": []})
    page = page_metrics(grocery, whole)
    assert (page["items_bad"], page["n_results"], page["vertical_top12"]) == (0, 12, 1.0)
    # the double-spaced 'Frying  Pan' is no frying pan to either ruler: one card, one way
    assert (m["items_bad_top24"], m["vertical_top24"], m["judged_top24"], m["n_meals"],
            len(m["titles_top24"].split(TITLE_SEP))) == (1, 0.929, 0.0, 1, 14), m
    pan = page_metrics(grocery, {"results": slots[13:]})
    assert pan["items_bad"] == two_page_metrics(grocery, {"results": slots[13:]},
                                                None)["items_bad_top24"] == 0
    # images: https only, aligned with the titles
    imgs = two_page_metrics(spec, {"results": [
        {"Product_title": "A", "img_url": "https://img/a.jpg"},
        {"Product_title": "B || C", "img_url": "javascript:x"}]}, None)
    assert imgs["images_top24"].split(TITLE_SEP) == ["https://img/a.jpg", ""], imgs
    assert imgs["titles_top24"].split(TITLE_SEP) == ["A", "B | C"], imgs
    # core_top24 (2026-12-01): a `core` row's flat pages 1+2, by device_role.is_core; E2's
    # live page 2 drifted to cameras after its 15th phone (items_bad_top24 saw 2 of 9)
    phones = prepare({"query": "smartphone with a great camera", "core": "phone"})
    phone = [_fake_row(i, f"Samsung Galaxy A{i} Unlocked Android Smartphone 64GB",
                       "Electronics", "Electronics") for i in range(15)]
    other = [_fake_row(20 + i, t, "Electronics", "Electronics") for i, t in enumerate(
        ["SGIN Tablet, Android 12 Tablets, 10 inch Tablet with 2GB RAM",
         "High-Definition Document Camera with 5'' LCD Preview Screen",
         "LOREX LNC204 Wireless 720P HD IP Camera (Black)"] * 3)]
    if core_flags(phone[:1], "phone") is not None:   # None in a pre-change worktree
        m = two_page_metrics(phones, {"results": phone[:12]}, {"results": phone[12:] + other})
        assert m["core_top24"] == 0.625, m       # 15 phones of 24
        assert two_page_metrics(phones, {"results": phone[:12]}, None)["core_top24"] == 1.0
        assert "core_top24" not in two_page_metrics(
            phones, {"results": phone[:12], "bundle_type": "setup"}, None)
        assert "core_top24" not in two_page_metrics(spec, {"results": phone[:12]}, None)
    # The log capture: INFO lines kept whatever the level; the console (a parent's
    # handler here) shows what it showed without the capture, no more, no less
    parent = logging.getLogger("eval_page_types_selftest")
    child = logging.getLogger("eval_page_types_selftest.main")
    seen = []

    class _Seen(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    probe = _Seen()
    parent.addHandler(probe)
    parent.propagate = False
    try:
        for level, shown in ((logging.WARNING, ["shown 2"]),
                             (logging.INFO, ["hidden 1", "shown 2"])):
            seen.clear()
            parent.setLevel(level)
            with main_log_lines(child.name) as lines:
                child.info("hidden %d", 1)
                child.warning("shown %d", 2)
            assert lines == ["hidden 1", "shown 2"] and seen == shown, (level, lines, seen)
            assert lines.captured
            assert child.level == logging.NOTSET and child.propagate and not child.handlers
        # a disabled logger (dictConfig's disable_existing_loggers) is read and still
        # shows nothing; a process-wide logging.disable cannot be read around
        seen.clear()
        child.disabled = True
        with main_log_lines(child.name) as lines:
            child.info("hidden %d", 3)
            child.warning("hidden %d", 4)
        assert lines == ["hidden 3", "hidden 4"] and lines.captured and seen == [], seen
        assert child.disabled
        child.disabled = False
        logging.disable(logging.INFO)
        try:
            with main_log_lines(child.name) as lines:
                child.info("blocked %d", 5)
        finally:
            logging.disable(logging.NOTSET)
        assert lines == [] and lines.captured is False
    finally:
        parent.removeHandler(probe)
        parent.propagate = True
        parent.setLevel(logging.NOTSET)
        child.handlers.clear()
        child.setLevel(logging.NOTSET)
        child.propagate = True
        child.disabled = False


def _selftest_memo():
    """Replay rules: same key -> one real call with its errors replayed; another
    constraint list or window -> a real call; replay lands on the CURRENT rows."""
    memo, calls = Memo(), []

    def fake_translate(user_query, mode=None, errors=None):
        calls.append(("t", user_query))
        errors.append({"stage": "translate", "code": "partial", "detail": "x"})
        return {"intents": ["a"], "constraints": [], "bundle_type": None}

    wrapped = memo_translate(fake_translate, memo)
    e1, e2 = [], []
    out1 = wrapped("q", mode=None, errors=e1)
    out1["intents"].append("mutated")
    out2 = wrapped("q", mode=None, errors=e2)
    assert calls == [("t", "q")] and memo.reused == {"translate"}
    assert e1 == e2 == [{"stage": "translate", "code": "partial", "detail": "x"}]
    assert out2["intents"] == ["a"], "a replay must not share objects with the first arm"

    def fake_rerank(query, candidates, top_k, errors=None, constraints=None):
        calls.append(("r", _dump(constraints)))
        errors.append({"stage": "rerank", "code": "partial"})
        return [dict(c, rerank_score=90 - i, bayesian_rating=4.0, final_score=88.0 - i,
                     reason="ok") for i, c in enumerate(candidates[:top_k])][::-1]

    rr = memo_rerank(fake_rerank, memo)
    window = [{"catalog_index": i, "Product_title": f"T{i}", "source_intent": "dress"}
              for i in range(3)]
    calls.clear()
    memo.reset()
    errs_a, errs_b = [], []
    first = rr("q", window, top_k=15, errors=errs_a, constraints=[])
    moved = [dict(c, source_intent="sandals") for c in window]   # same rows, other slot
    second = rr("q", moved, top_k=15, errors=errs_b, constraints=[])
    assert len(calls) == 1 and memo.reused == {"rerank"} and errs_a == errs_b
    assert [r["catalog_index"] for r in second] == [r["catalog_index"] for r in first]
    assert [r["rerank_score"] for r in second] == [r["rerank_score"] for r in first]
    assert {r["source_intent"] for r in second} == {"sandals"}, second
    rr("q", window, top_k=15, errors=[],
       constraints=[{"type": "product_type", "value": "clothing only"}])
    rr("q", window[::-1], top_k=15, errors=[], constraints=[])
    rr("q", window, top_k=12, errors=[], constraints=[])
    assert len(calls) == 4, "constraints, window order and top_k are all in the key"
    # Only the window is in the key: rows past RERANK_INPUT_K are never sent
    k = _rerank_input_k()
    long = [{"catalog_index": i, "Product_title": f"T{i}"} for i in range(k + 3)]
    rr("q", long, top_k=15, errors=[], constraints=[])
    rr("q", long[:k] + long[:k - 1:-1], top_k=15, errors=[], constraints=[])
    assert len(calls) == 5


def _selftest_run():
    """app.main.search end to end with every LLM, retrieval and catalog dependency
    faked: memo, error replay, page_cache clearing, the knob, P@k and the CSV."""
    import tempfile

    import pandas as pd

    import app.llm_client as llm_client
    import app.main as main
    import app.search as search_module

    beach_db = [_fake_row(i, *t, score=0.95 - i / 100, typed=True)
                for i, t in enumerate(_BEACH)]
    beach_local = [_fake_row(20 + i, *t, score=0.95 - i / 100, shape="local")
                   for i, t in enumerate(_BEACH)]
    kitkat = [_fake_row(40 + i, f"Kit Kat Wafer Bar {i}", "Grocery", "Snacks",
                        score=0.9 - i / 100) for i in range(3)]
    outfit = {"linen sundress": [_fake_row(60, "Women's Linen Sundress", "Fashion",
                                           "Women's Clothing", score=0.95, typed=True)],
              "flat sandals": [_fake_row(61, "Women's Flat Sandals", "Fashion",
                                         "Women's Clothing", score=0.90, typed=True)],
              "straw clutch": [_fake_row(62, "Straw Clutch Bag", "Fashion",
                                         "Women's Clothing", score=0.85, typed=True)]}
    # Intents are unique per query: the fake retrieval finds its pool by them
    pools = {"clothes for a beach wedding": {"linen sundress": beach_db},
             "cloths for a beach wedding": {"light linen sundress": beach_local},
             "summer clothes": {"summer dress": beach_local},
             "kit kat": {"kit kat": kitkat},
             "beach wedding outfit": outfit}
    by_intents = {tuple(p): p for p in pools.values()}
    queries = [
        {"query": "clothes for a beach wedding", "group": "stakeholder", "types": ["apparel"],
         "vertical_in": ["fashion"], "context_none_of": ["bridal", "gown", "cover up"],
         "relevance": {"title_any_of": ["sundress", "shirt"]}},
        {"query": "cloths for a beach wedding", "types": ["apparel"]},
        {"query": "summer clothes", "types": ["apparel"]},
        {"query": "kit kat", "vertical_in": ["grocery"]},
        {"query": "beach wedding outfit", "bundle": "outfit",
         "component_good": r"\b(sun)?dress(es)?\b"},
    ]
    translate_calls, rerank_calls, clears = [], [], []

    def fake_understand(user_query, mode=None, errors=None):
        translate_calls.append(user_query)
        if user_query.startswith("cloths"):
            errors.append({"stage": "translate", "code": "LLMError", "detail": "fake"})
        if user_query == "summer clothes":
            errors.append({"stage": "translate", "code": "partial", "detail": "fake"})
        bundle = "outfit" if user_query.endswith("outfit") else None
        return {"intents": list(pools[user_query]), "bundle_type": bundle,
                "is_recipe": False, "constraints": [], "query": user_query}

    def fake_search(intents, top_k=30, per_intent_quota=None, keep=None):
        pool = by_intents[tuple(intents)]
        rows = []
        for term in intents:
            for r in pool[term]:
                r = dict(r, source_intent=term)
                if keep is None or keep(r, term):
                    rows.append(r)
        return sorted(rows, key=lambda r: r["score"], reverse=True)

    def fake_rerank(query, candidates, top_k, errors=None, constraints=None):
        window = candidates[:_rerank_input_k()]
        rerank_calls.append((query, tuple(_row_key(c) for c in window), _dump(constraints)))
        if query == "summer clothes":
            errors.append({"stage": "rerank", "code": "partial", "detail": "fake"})
        return [dict(c, rerank_score=90 - i, bayesian_rating=4.0, final_score=89.0 - i,
                     reason="ok") for i, c in enumerate(window)][:top_k]

    def no_call(*_a, **_k):
        raise AssertionError("the selftest must not load the catalog or call an LLM")

    real_clear = page_cache.clear

    def counting_clear():
        clears.append(1)
        real_clear()

    catalog = pd.DataFrame(beach_db)
    knob_before = getattr(cfg, "TYPE_AWARE_RANKING", _ABSENT)
    tmp = Path(tempfile.mkdtemp(prefix="page_types_selftest_"))
    qfile = tmp / "queries.json"
    qfile.write_text(json.dumps(queries), encoding="utf-8")
    fakes = {"understand_query": fake_understand, "llm_rerank": fake_rerank,
             "search_products": fake_search, "build_recommendations": no_call,
             "sponsored_map": lambda: {"SELFTEST0": {"sponsor": "Selftest", "bid": 1.0}}}
    with _patched(main, fakes), _patched(search_module, {"load_index": no_call}), \
            _patched(llm_client, {"get_llm_client": no_call}), \
            _patched(page_cache, {"clear": counting_clear}):
        out_path, rows = run(mode="both", repeats=2, queries=str(qfile), out_dir=tmp,
                             load=False, catalog=catalog)
        assert main.understand_query is fake_understand and main.llm_rerank is fake_rerank
    plan = arms("both")
    n_runs = len(queries) * 2 * len(plan)
    # one clear before every run, one after the last
    assert len(rows) == n_runs and len(clears) == n_runs + 1, (len(rows), len(clears))
    # page_cache emptied before each run AND the memo reset per repeat: else repeat 2
    # would be served from the cache and never reach the translator
    assert len(translate_calls) == len(queries) * 2, translate_calls
    assert getattr(cfg, "TYPE_AWARE_RANKING", _ABSENT) == knob_before
    assert not any(r["fell_back"].startswith("search") for r in rows), \
        [r["fell_back"] for r in rows]
    by = {(r["query"], r["repeat"], r["arm"]): r for r in rows}
    for (query, rep, arm), r in by.items():
        if query.startswith("cloths"):
            assert r["fell_back"] == "translate", r          # replayed into both arms
        else:
            assert r["fell_back"] == "", r
        if query == "summer clothes":
            assert set(r["partial"].split(";")) == {"translate:partial", "rerank:partial"}, r
        assert r["knob"] == ("absent" if plan[0][0] == "head" else arm == "on"), r
    flat = by[("clothes for a beach wedding", 1, plan[0][0])]
    # The whole 7-row pool is served, so these do not depend on main's ordering
    assert sorted(flat["types_page"].split(",")) == sorted(
        "apparel,footwear,jewelry,apparel,apparel,electronics,apparel".split(",")), flat
    assert (flat["mismatch_top12"], flat["context_fit_top12"], flat["vertical_top12"],
            flat["P@12"]) == (0.429, 0.714, 0.857, 0.286), flat
    assert flat["n_sponsored"] == 1 and flat["memo"] == "" and flat["ms_total"] != ""
    local = by[("cloths for a beach wedding", 1, plan[0][0])]
    assert sorted(local["types_page"].split(",")) == sorted(flat["types_page"].split(","))
    out = by[("beach wedding outfit", 1, plan[0][0])]
    assert (out["bundle_type"], out["n_results"], out["garment_slots_first"],
            out["intents_good"], out["mixed_gender"]) == ("outfit", 3, 1, 1, False), out
    if len(plan) == 2:
        for rep in (1, 2):
            for q in queries:
                off, on = by[(q["query"], rep, "off")], by[(q["query"], rep, "on")]
                assert off["memo"] == "" and "translate" in on["memo"].split(";"), on
                assert on["ms_translate"] == "" and on["ms_total"] == "", on
                real = [c for c in rerank_calls if c[0] == q["query"]]
                # one real rerank per arm, minus the replays (a hit <=> no 2nd call)
                want = 2 * 2 - sum("rerank" in by[(q["query"], r, "on")]["memo"]
                                   for r in (1, 2))
                assert len(real) == want, (q["query"], len(real), want)
            # A grocery pool with one intent: same window, same constraints -> replayed
            assert "rerank" in by[("kit kat", rep, "on")]["memo"], by[("kit kat", rep, "on")]
    with open(out_path, encoding="utf-8") as f:
        written = list(csv.DictReader(f))
    assert len(written) == n_runs and list(written[0]) == COLUMNS
    # provenance columns: what the served page depended on beyond the arm's knob
    assert {r["row_text_case"] for r in written} == {_row_text_case()}
    assert {r["search_text"] for r in written} == {_search_text()}
    assert {r["rejects_after_tail"] for r in written} ==         {str(getattr(cfg, "REJECTS_AFTER_TAIL", "absent"))}
    assert {r["variant_collapse"] for r in written} ==         {str(getattr(cfg, "VARIANT_COLLAPSE", "absent"))}
    assert {r["prompts_sha"] for r in written} == {_prompts_sha()}
    # 2026-12-01 columns: page 2 from page_cache (or the degraded store) with no call --
    # translate_calls above would have grown otherwise -- and the two-page rulers
    assert {r["meal_plans"] for r in written} == {str(getattr(cfg, "MEAL_PLANS_ENABLED",
                                                              "absent"))}
    assert all(r["p2_llm_calls"] == 0 for r in rows), [r["p2_llm_calls"] for r in rows]
    assert {r["p2_llm_calls"] for r in written} == {"0"}
    assert all(r["device_gate"] in ("none", "") and r["excluded_rows"] == "" for r in rows)
    assert all(r.get("n_meals") in (None, 0) for r in rows)   # no recipe ask here
    assert (flat["total_results"], flat["judged_top12"], flat["judged_top24"],
            flat["context_fit_top24"], flat["dup_exact_top24"]) == (7, 1.0, 1.0, 0.714, 0), flat
    assert len(flat["titles_top24"].split(TITLE_SEP)) == 7
    kitkat_row = by[("kit kat", 1, plan[0][0])]
    assert (kitkat_row["head_repeat_top12"], kitkat_row["head_repeat_key"]) == \
        (3, "kit kat wafer"), kitkat_row
    assert out_path.name.startswith(f"page_types_{'head' if len(plan) == 1 else 'both'}_")
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()


def selftest() -> int:
    failed = 0
    fns = (_selftest_metrics, _selftest_review_columns, _selftest_memo, _selftest_run)
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as e:  # noqa: BLE001 -- report each, then exit non-zero
            failed += 1
            import traceback

            traceback.print_exc()
            print(f"FAIL  {fn.__name__}: {type(e).__name__}: {str(e)[:500]}")
    print(f"\nselftest: {len(fns) - failed} passed, {failed} failed "
          f"(knob {'present' if hasattr(cfg, 'TYPE_AWARE_RANKING') else 'absent'})")
    return 1 if failed else 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mode", choices=MODES, default="both",
                   help="TYPE_AWARE_RANKING arm(s); 'both' replays the first arm's LLM output.")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--queries", default=None,
                   help="Page-type JSON (default data/page_type_queries.json).")
    p.add_argument("--relevance", default=None,
                   help="Eval-set JSON with relevance criteria, e.g. "
                        "data/eval_queries_context.json: served-page P@4 / P@12.")
    p.add_argument("--no-rerank", action="store_true", help="Disable the LLM rerank.")
    p.add_argument("--tag", default="", help="Extra CSV name tag.")
    p.add_argument("--selftest", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001 -- a non-reconfigurable stream prints as it can
        pass
    logging.basicConfig(level=logging.WARNING)   # before app.main sets INFO
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.selftest:
        sys.exit(selftest())
    if args.repeats < 1:
        p.error("--repeats must be >= 1")
    run(mode=args.mode, repeats=args.repeats, rerank=not args.no_rerank,
        queries=args.queries, relevance=args.relevance, tag=args.tag)


if __name__ == "__main__":
    main()
