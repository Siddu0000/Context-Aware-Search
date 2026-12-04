"""Offline tests for app/meal_plan.py (2026-12-01, MEAL_PLANS_ENABLED): which asks read as
meal asks, which several-meal phrasings route to the recipe bundle, how a reply's meals are
read, and the response's `meal_plan` over a bundle's slots (shared ingredients, missing
ones, the slot order, a chat refine). No LLM, no catalog, no network.

Why: the Nov 26 meeting (Sai + Niharika) asked that G1 "I need ingredients to prepare a
quick, healthy breakfast that takes less than 15 minutes." and G5 "Find groceries that I can
use to prepare three different meals without wasting ingredients." suggest meals: "the top
three meals and by each meal what is the combination of products that you can use and
cross use". A misread costs either way: a single dish read as a meal ask gets a pointless
plan (and a new memo key), a meal ask read as a dish keeps the flat list. The tables below
are the contract; a new meal or product word goes in app/meal_plan.py AND here.

Runs under pytest (`python -m pytest tests/test_meal_plan.py`) or plainly
(`python tests/test_meal_plan.py`).
"""

import contextlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.config as cfg  # noqa: E402
import app.translator as tr  # noqa: E402
from app import meal_plan as mp  # noqa: E402

G1 = "I need ingredients to prepare a quick, healthy breakfast that takes less than 15 minutes."
G5 = "Find groceries that I can use to prepare three different meals without wasting ingredients."

# Read as meal asks: several meals, or one meal with no dish named
READ = [
    G1, G5,
    "what can I cook for a family of four tonight", "what to make for dinner",
    "meal plan for the week", "meal prep", "meal prep for the week with chicken and rice",
    "help me plan 3 meals with the same ingredients", "dinners for the week",
    "three chicken dinners for the week",           # several meals beat a named food
    "ingredients for a light dinner", "ingredients for a healthy breakfast",
    "lunches for the week with shared ingredients", "cook a romantic dinner for two",
    "groceries for three meals", "ingredients for three easy dinners this week",
    "a week of dinners", "weeknight dinners for a family of four",
    "dinner ideas for the week", "healthy breakfast ideas", "two healthy lunches for work",
    "my kids' lunches for school", "a quick and easy dinner tonight",
    "dinner and lunch for the week", "a few cheap lunches",
    # what the shopping is for, no opener (2026-12-01 review: these kept the single list
    # while "ingredients for a healthy breakfast" got a plan)
    "ingredients for meals this week", "ingredients for family dinners",
    "ingredients for low carb lunches", "ingredients for dinner tonight",
    "ingredients for breakfast", "ingredients for lunch for my kids",
    "ingredients for christmas dinner", "groceries for breakfast",
    # cooking, though a ready-made word is near: no veto
    "hot dogs for three dinners ingredients", "instant pot dinners for the week ideas",
    "ingredients with frozen peas for three dinners",
    # 2026-12-01 live check (Q4): describing words inside "a week of ...", plural meals
    # this / next week, and the shopping for plural meals
    "what groceries do I need for a week of healthy lunches",
    "groceries for a week of healthy lunches", "a week of healthy lunches",
    "what groceries do I need for healthy lunches this week", "healthy lunches this week",
    "groceries i need for healthy lunches", "plan a week of quick vegetarian dinners",
    "plan next week's dinners", "grocery shopping for family dinners",
    "a grocery list for kids' lunches",
    # 2026-12-01 review: plural meals beat a named food for every shopping word, curly
    # apostrophes, the shopping filler's "that" / "'ll"
    "ingredients for chicken dinners", "recipes for pasta dinners",
    "ingredients needed for school lunches", "plan next week’s dinners",
    "groceries that i need for healthy lunches", "groceries we’ll need for family dinners",
    "keto ideas for dinners this week",
]
# Not meal asks: one named dish, a meal word naming a product, or no meal at all
NOT_READ = [
    "ingredients to make pancakes", "ingredients for chicken biryani",
    "meal prep containers", "cook book", "lunch box", "dinner plates", "breakfast tray",
    "pancakes for breakfast", "chicken curry for dinner", "ingredients for a birthday cake",
    "everything for a taco night", "how to make chicken pot pie",
    "egg replacer for baking cookies, my son cant have eggs", "outfit for a bake sale",
    "meal replacement shakes", "meal planner notebook", "meal plan pad",
    "a breakfast sausage recipe", "how to cook rice for dinner", "2 lb chicken for dinner",
    "a cup of coffee with breakfast", "bento lunch boxes for kids", "3 lunch boxes",
    "ingredients for a dinner party", "gluten free snacks", "breakfast tea", "lunch bag",
    "a quick breakfast smoothie", "dinner plate set", "a romantic dinner for two with steak",
    "what can i make with chicken", "breakfast in bed tray", "school lunch bags",
    "kids lunch box ideas", "some breakfast cereal", "dinnerware set", "lunchbox",
    # 2026-12-01 review: a product noun up to three describing words after the meal word
    "meal prep glass containers", "meal prep plastic containers", "meal prep food containers",
    "meal prep storage containers", "meal prep lunch boxes", "meal prep food scale",
    "meal prep glass container set", "meals for the week containers",
    "lunches for the week bento box", "dinner menu chalkboard",
    # ... a ready-made meal (a product whatever the count)
    "frozen dinners for the week", "microwave meals for the week",
    "freeze dried meals for 7 days", "3 frozen meals", "a few frozen dinners", "6 mre meals",
    "mre meals for 3 days", "backpacking meals for 5 days", "two person camping meals",
    "ready meals for the week", "two tv dinners", "tv dinners for the week",
    "frozen breakfasts for the week", "baby food meals for the week",
    "ingredients for 3 frozen meals",
    # ... a pet's
    "dog meals for the week", "automatic pet feeder 4 meals per day", "cat food for 2 meals",
    "meal prep for my dog",
    # 2026-12-01 (Q4's patterns): ready-made, pet and product phrasings with describing
    # words in between, a preposition in the describing run, and shopping that is bags
    "a week of frozen healthy dinners", "groceries for a week of frozen healthy dinners",
    "a week of frozen dinners groceries", "next week's frozen dinners groceries",
    "groceries for frozen dinners this week", "shopping list for tv dinners",
    "a week of healthy dog lunches", "plan a week of healthy dog lunches",
    "a week of healthy dog meals ideas", "this week's dog dinners ideas",
    "dog dinners this week ideas", "groceries for dog dinners",
    "groceries for a week of healthy lunch containers",
    "groceries for a week of healthy lunches containers",
    "groceries for a week of healthy lunch boxes",
    "a week of healthy lunches containers ideas", "next week's lunches containers ideas",
    "grocery list for kids lunches lunch box",
    "groceries for a week of snacks with lunches", "groceries for snacks with lunches",
    "groceries for next week's snacks with lunches",
    "grocery bags for school lunches", "grocery shopping bags for school lunches",
    # 2026-12-01 review: something to wear, give or decorate with for those meals (they
    # had become meal plans), and ready-meal brands and meal kits
    "outfit ideas for brunches this weekend", "what to wear to dinners this weekend ideas",
    "outfit ideas for business dinners next week", "plan outfits for work dinners next week",
    "outfit ideas for a week of business dinners", "outfit ideas for dinners for the weekend",
    "dress ideas for next week's dinners", "what to wear for work lunches next week ideas",
    "gift ideas for dinners this weekend", "hostess gift ideas for dinners this weekend",
    "centerpiece ideas for family dinners this weekend", "table decor ideas for dinners this week",
    "makeup ideas for dinners this weekend", "candles for dinners this weekend ideas",
    "music for family dinners this weekend ideas", "playlist ideas for dinners this weekend",
    "jackets for business dinners next week ideas", "napkins for dinners this weekend ideas",
    "invitations for dinners this weekend ideas", "games for family dinners this weekend ideas",
    "plan a week of healthy choice lunches", "groceries for lean cuisine dinners",
    "ideas for stouffers dinners this week", "3 lean cuisine dinners ideas",
    "plan a week of hello fresh dinners", "groceries for meal kit dinners",
    "a week of lunchable lunches ideas",
]
# The several-meal phrasings the router reads (meal_plan.routes_meals: MEAL_PLAN_PATTERNS
# next to a word that says the shopper cooks)
ROUTED = [
    G5, "groceries for three meals", "plan three vegetarian dinners",
    "dinner ideas for the week", "meal prep", "meal planning for two",
    "breakfast plans for the week", "dinner ideas", "lunch ideas for kids",
    "shopping list for weeknight dinners", "groceries for meals for 5 days",
    "help me plan 3 meals with the same ingredients",
    # 2026-12-01 live check: Q4 read as a meal ask and kept the general prompt's flat list
    "what groceries do I need for a week of healthy lunches",
    "groceries for a week of healthy lunches", "plan a week of quick vegetarian dinners",
    "what groceries do I need for healthy lunches this week",
    "ideas for easy dinners next week", "dinners next work week ideas",
    "plan next week's dinners", "this week's healthy lunches ideas",
    "groceries i need for healthy lunches", "groceries for family dinners",
    "grocery shopping for family dinners", "a grocery list for kids' lunches",
    # 2026-12-01 review: each limit of the new patterns pinned -- three describing words
    # (a fourth: NOT_ROUTED), "weekend", the apostrophe optional or curly, the shopping
    # heads and filler words (up to five)
    "groceries for a week of quick healthy vegetarian lunches",
    "plan next week's quick healthy vegetarian dinners",
    "groceries for quick healthy vegetarian lunches",
    "plan next weeks dinners", "plan next week’s dinners", "ideas for this weekend’s brunches",
    "a week’s worth of healthy lunches groceries",
    "brunches this weekend ideas", "ideas for this weekend's brunches",
    "shopping list for family dinners", "groceries to buy for family dinners",
    "groceries to get for family dinners", "groceries should i buy for healthy lunches",
    "groceries you will need for family dinners",
    "what groceries do we need to buy for family dinners",
    "groceries that i need for healthy lunches", "groceries i'll need for healthy lunches",
    "groceries we'll need for family dinners", "groceries do i really need for healthy lunches",
    # ... "ideas" / "plan" with nothing owning them, or a diet word before them
    "keto ideas for dinners this week", "vegetarian ideas for next week's dinners",
    "some ideas for family dinners this weekend", "help me plan lunches this week",
    # ... food words the not-food list must not catch
    "groceries for skirt steak dinners this week", "groceries and wine for dinners this week",
    "jacket potatoes for dinners this week ideas",
]
NOT_ROUTED = [
    G1, "ingredients for a light dinner", "what to make for dinner",
    "a quick and easy dinner tonight", "meal prep containers", "lunch box", "3 lunch boxes",
    "meal planner", "weekly meal planner pad", "breakfast tray",
    # several meals, no word that says the shopper cooks: may be products, keep today's
    # page (2026-12-01 review: "frozen dinners for the week" became a 3-meal plan)
    "dinners for the week", "meals for the week on a budget", "a week of dinners",
    "a week's worth of lunches", "weeknight dinners for a family of four",
    "two healthy lunches for work", "lunches for the work week", "meals for 5 days",
    "weekly dinners", "keto meals for the week", "weeknight dinners cast iron skillet",
    "3 meals a day multivitamin", "pill organizer for 3 meals a day",
    "protein powder for 2 meals", "4 meals a day protein",
    # ... and products and ready-made meals, with or without such a word
    "frozen dinners for the week", "6 mre meals", "two person camping meals",
    "dog meals for the week", "frozen meal ideas", "meal prep glass containers",
    "meals for the week containers", "dinner menu chalkboard",
    # 2026-12-01: Q4's patterns with no cook word, one meal this week, a product after it
    "a week of healthy lunches", "healthy lunches this week",
    "what to make for a quick lunch this week",
    "healthy lunches this week containers ideas",
    # ... and with a cook word but a ready-made, pet or product meal, a preposition in the
    # describing run, or shopping that is bags
    "a week of frozen dinners groceries", "groceries for a week of frozen healthy dinners",
    "next week's frozen dinners groceries", "groceries for frozen dinners this week",
    "shopping list for tv dinners", "a week of healthy dog meals ideas",
    "plan a week of healthy dog lunches", "this week's dog dinners ideas",
    "dog dinners this week ideas", "groceries for dog dinners",
    "a week of healthy lunches containers ideas",
    "groceries for a week of healthy lunches containers",
    "groceries for a week of healthy lunch containers",
    "groceries for a week of healthy lunch boxes", "next week's lunches containers ideas",
    "grocery list for kids lunches lunch box",
    "groceries for a week of snacks with lunches",
    "groceries for snacks with lunches", "groceries for next week's snacks with lunches",
    "grocery bags for school lunches", "grocery shopping bags for school lunches",
    # 2026-12-01 review: a fourth describing word, something to wear, give or decorate
    # with, another noun's ideas or plan, a ready-meal brand or a meal kit
    "groceries for a week of quick cheap healthy vegetarian lunches",
    "plan next week's quick cheap healthy vegetarian dinners",
    "groceries for quick cheap healthy vegetarian lunches",
    "outfit ideas for brunches this weekend", "what to wear to dinners this weekend ideas",
    "outfit ideas for business dinners next week", "plan outfits for work dinners next week",
    "outfit ideas for dinners for the weekend", "outfit ideas for a week of dinners",
    "gift ideas for dinners this weekend", "centerpiece ideas for family dinners this weekend",
    "makeup ideas for dinners this weekend", "music for family dinners this weekend ideas",
    "party ideas for dinners this weekend", "date ideas for a week of dinners",
    "wine ideas for dinners this weekend", "wine pairing ideas for next week's dinners",
    "seating plan for family dinners next week", "theme ideas for this weekend's brunches",
    "plan a week of healthy choice lunches", "groceries for lean cuisine dinners",
    "ideas for stouffers dinners this week", "3 lean cuisine dinners ideas",
    "plan a week of hello fresh dinners", "groceries for meal kit dinners",
]
# Several meals and a cook word (routes_meals reads them), but the knob-off route wins: a
# setup stays a setup, a styling ask the general prompt -- or an outfit with that knob on
# (2026-12-01 review: routes_meals was read before them). (query, route with meal plans
# off and on, outfit bundles off)
OTHER_ROUTES = [
    ("grill setup for family dinners this weekend ideas", "setup"),
    ("picnic setup for lunches this weekend ideas", "setup"),
    ("kitchen setup for cooking dinners this week", "setup"),
    ("grill setup for family dinners for the weekend ideas", "setup"),
    ("grill setup for next weekend’s family dinners ideas", "setup"),
    ("complete the look for brunches this weekend ideas", None),
    ("what goes with my dinners this weekend ideas", None),
]
# The asks that GET a plan with the knob on: a recipe route (either regex) and the meals
# prompt. A READ row with no recipe route only reads: the general prompt answers it, with
# no plan (READ_UNROUTED)
PLANNED = [
    G1, G5, "groceries for three meals", "ingredients for a light dinner",
    "ingredients for three easy dinners this week", "meal prep", "dinner ideas for the week",
    "ingredients for breakfast", "ingredients for family dinners",
    "what can I cook for a family of four tonight", "cook a romantic dinner for two",
    "plan three vegetarian dinners", "lunch ideas for kids",
    "what groceries do I need for a week of healthy lunches",
    "what groceries do I need for healthy lunches this week",
    "groceries i need for healthy lunches", "plan next week's dinners",
    # 2026-12-01 review: "ingredients" / "recipes" for plural meals with a dish word get the
    # meals prompt as "groceries" does (were RECIPE_PROMPT); a curly apostrophe routes
    "ingredients for chicken dinners", "recipes for pasta dinners",
    "ingredients needed for school lunches", "plan next week’s dinners",
    "groceries we’ll need for family dinners",
]
READ_UNROUTED = ["what to make for dinner", "my kids' lunches for school",
                 "a quick and easy dinner tonight", "dinners for the week",
                 "a week of dinners", "two healthy lunches for work",
                 "a week of healthy lunches", "healthy lunches this week",
                 "what to make for a quick lunch this week"]


def _dataset_queries():
    """The stable query sets (eval, recipe, stress, page types, the complex bank)."""
    out = []
    for path in ("data/eval_queries.json", "data/eval_queries_context.json",
                 "data/page_type_queries.json", "data/complex_queries.json"):
        data = json.load(open(ROOT / path, encoding="utf-8"))
        items = data["queries"] if isinstance(data, dict) else data
        out += [q["query"] if isinstance(q, dict) else q for q in items]
    stress = json.load(open(ROOT / "data/stress_queries.json", encoding="utf-8"))
    for key in ("queries", "guard_canaries", "guard_known_false_positives"):
        out += [q["query"] if isinstance(q, dict) else q for q in stress.get(key, [])]
    dishes = json.load(open(ROOT / "data/recipe_eval.json", encoding="utf-8"))["dishes"]
    out += [f"ingredients to make {d['dish']}" for d in dishes]
    return out


@contextlib.contextmanager
def meals_knob(on: bool):
    old = cfg.MEAL_PLANS_ENABLED
    cfg.MEAL_PLANS_ENABLED = on
    try:
        yield
    finally:
        cfg.MEAL_PLANS_ENABLED = old


# ------------------------------------------------------------------ the query
def test_read_and_not_read_tables():
    wrong = [q for q in READ if not mp.asks_for_meals(q)]
    wrong += [q for q in NOT_READ if mp.asks_for_meals(q)]
    assert not wrong, wrong
    # the lead's must-not list: every recipe_eval dish and the named single-dish asks
    dishes = json.load(open(ROOT / "data/recipe_eval.json", encoding="utf-8"))["dishes"]
    for d in dishes:
        assert not mp.asks_for_meals(f"ingredients to make {d['dish']}"), d["dish"]
    # case, spacing and punctuation do not change a reading
    assert mp.asks_for_meals(G5.upper()) and mp.asks_for_meals("  dinners   for the week ")
    assert not mp.asks_for_meals("") and not mp.asks_for_meals(None)


def test_routing_reading_is_narrow_and_implies_a_meal_ask():
    wrong = [q for q in ROUTED if not mp.routes_meals(q)]
    wrong += [q for q in NOT_ROUTED if mp.routes_meals(q)]
    assert not wrong, wrong
    # every routed ask gets the meals prompt (the router must never send a several-meal
    # ask to the single-dish prompt)
    for q in (ROUTED + READ + NOT_READ + NOT_ROUTED + PLANNED + READ_UNROUTED
              + [q for q, _ in OTHER_ROUTES]):
        assert not mp.routes_meals(q) or mp.plans_meals(q), q
        assert not mp.plans_meals(q) or mp.asks_for_meals(q), q


def test_planned_asks_get_the_meals_prompt_and_the_rest_keep_todays_route():
    """Route and reading together (2026-12-01 review: a READ row that no regex routes
    never gets a plan, whatever it reads). Knob on: every PLANNED ask is a recipe bundle
    sent RECIPE_MEALS_PROMPT; a READ_UNROUTED ask stays on the general prompt; no NOT_READ /
    NOT_ROUTED row moves route, and a recipe-routed one keeps RECIPE_PROMPT byte for byte
    -- "frozen dinners for the week", "6 mre meals" and "meal prep glass containers" keep
    today's page."""
    with meals_knob(True):
        for q in PLANNED:
            assert tr.detect_bundle_type(q) == "recipe", q
            assert tr.recipe_prompt(q) is tr.RECIPE_MEALS_PROMPT, q
        for q in READ_UNROUTED:
            assert mp.asks_for_meals(q) and tr.detect_bundle_type(q) is None, q
    for q in NOT_READ + NOT_ROUTED:
        with meals_knob(False):
            before = tr.detect_bundle_type(q)
        with meals_knob(True):
            assert tr.detect_bundle_type(q) == before, q
            if before == "recipe" and not mp.asks_for_meals(q):
                assert tr.recipe_prompt(q) is tr.RECIPE_PROMPT, q
    # every NOT_READ row that is recipe-routed keeps the single-dish prompt
    with meals_knob(True):
        for q in NOT_READ:
            if tr.detect_bundle_type(q) == "recipe":
                assert tr.recipe_prompt(q) is tr.RECIPE_PROMPT, q
    # the meal reading is the LAST route: a setup or a styling ask the reading alone would
    # have taken keeps its knob-off route, and a styling ask is an outfit with that knob on
    old_outfit = cfg.OUTFIT_BUNDLES_ENABLED
    try:
        for q, want in OTHER_ROUTES:
            assert mp.routes_meals(q), q
            for meals, outfits in ((False, False), (True, False), (True, True)):
                cfg.OUTFIT_BUNDLES_ENABLED = outfits
                with meals_knob(meals):
                    got = tr.detect_bundle_type(q)
                expect = "outfit" if outfits and tr.is_styling_ask(q) else want
                assert got == expect, (meals, outfits, q, got)
    finally:
        cfg.OUTFIT_BUNDLES_ENABLED = old_outfit


def test_the_dish_veto_covers_the_recipe_regex_dishes():
    """A dish the recipe regex knows is a dish here too ("a quick pizza for dinner")."""
    alternatives = tr._DISHES.strip("()").split("|")
    assert len(alternatives) >= 30
    for alt in alternatives:
        # each alternative's plain spelling (e.g. 'cookies?' -> 'cookies', 'cookie')
        for word in {re.sub(r"(\w)\?", r"\1", alt), re.sub(r"\w\?", "", alt)}:
            assert mp._DISH.fullmatch(word), (alt, word)
            assert not mp.asks_for_meals(f"ingredients for a quick {word} for dinner"), word


def test_dataset_queries_keep_their_route_and_prompt():
    """0 of the stable query sets move route with the knob on, and none of their recipe
    asks reads as a meal ask: every eval, recipe_eval and stress prompt is unchanged."""
    queries = _dataset_queries()
    assert len(queries) >= 240, len(queries)
    with meals_knob(False):
        before = {q: tr.detect_bundle_type(q) for q in queries}
    with meals_knob(True):
        after = {q: tr.detect_bundle_type(q) for q in queries}
        moved = [q for q in queries if before[q] != after[q]]
        meals = [q for q in queries if after[q] == "recipe" and tr.wants_meals(q)]
    assert moved == [] and meals == [], (moved, meals)


# ------------------------------------------------------------------ the reply
def test_read_meals_shapes():
    om = ["eggs", "spinach"]
    oa = ["oats", "milk"]
    want = [{"name": "Omelette", "ingredients": om}, {"name": "Oats", "ingredients": oa}]
    shapes = [
        {"meals": [{"name": "Omelette", "ingredients": om}, {"name": "Oats",
                                                              "ingredients": oa}]},
        {"meals": [{"dish": "Omelette", "items": om}, {"meal": "Oats", "products": oa}]},
        {"meals": {"Omelette": om, "Oats": oa}},
        {"meals": {"Omelette": {"ingredients": om}, "Oats": {"name": "Oats", "terms": oa}}},
        {"meals": [{"name": "Omelette", "ingredients": [{"ingredient": "eggs", "qty": "2"},
                                                         {"item": "spinach"}]},
                   {"name": "Oats", "ingredients": [{"name": "oats"}, "milk", 3, None]}]},
        {"search_terms": [{"dish": "Omelette", "ingredients": om},
                          {"dish": "Oats", "ingredients": oa}]},
        {"search_terms": {"Omelette": om, "Oats": oa}},
    ]
    for reply in shapes:
        assert mp.read_meals(reply) == want, reply
    # a nameless meal is read with name '' (the translator drops it); a bare string is
    # ONE ingredient; one dish object inside search_terms is no plan; junk reads nothing
    assert mp.read_meals({"meals": [{"ingredients": om}]}) == [{"name": "", "ingredients": om}]
    assert mp.read_meals({"meals": [{"name": "Toast", "ingredients": "bread, butter"}]}) == [
        {"name": "Toast", "ingredients": ["bread, butter"]}]
    assert mp.read_meals({"search_terms": [{"dish": "Omelette", "ingredients": om}]}) == []
    for junk in ({}, {"meals": None}, {"meals": "Omelette"}, {"meals": [1, "x", None]},
                 {"search_terms": ["eggs", "oats"]}, [], "meals", None):
        assert mp.read_meals(junk) == [], junk


def test_interleave_spreads_across_meals():
    assert mp.interleave([["a", "b", "c"], ["d", "A", "e"], ["f"]]) == \
        ["a", "d", "f", "b", "c", "e"]
    assert mp.interleave([]) == [] and mp.interleave([[], ["x"]]) == ["x"]
    assert mp.key("  Greek   Yogurt ") == "greek yogurt"


# ------------------------------------------------------------------ the response's plan
MEALS = [{"name": "Omelette", "ingredients": ["eggs", "spinach", "feta"]},
         {"name": "Fried rice", "ingredients": ["rice", "eggs", "peas", "saffron"]},
         {"name": "Rice bowl", "ingredients": ["rice", "spinach", "tofu"]}]


def _slot(term, score=80):
    return {"source_intent": term, "Product_title": f"{term} product", "rerank_score": score,
            "alternatives": []}


def test_build_marks_shared_and_missing():
    # every ingredient but saffron found a product
    slots = [_slot(t) for t in ("tofu", "rice", "eggs", "spinach", "feta", "peas")]
    plan = mp.build(MEALS, slots)
    assert plan == {
        "meals": [{"name": "Omelette", "ingredients": ["eggs", "spinach", "feta"],
                   "missing": []},
                  {"name": "Fried rice", "ingredients": ["rice", "eggs", "peas", "saffron"],
                   "missing": ["saffron"]},
                  {"name": "Rice bowl", "ingredients": ["rice", "spinach", "tofu"],
                   "missing": []}],
        # first-use order: Omelette's list first
        "shared": [{"term": "eggs", "meals": [0, 1]}, {"term": "spinach", "meals": [0, 2]},
                   {"term": "rice", "meals": [1, 2]}]}, plan
    # every ingredient is one slot's source_intent or missing
    terms = {s["source_intent"] for s in slots}
    for meal in plan["meals"]:
        assert all((t in terms) != (t in meal["missing"]) for t in meal["ingredients"])
    # a shared ingredient with no product is missing in each meal, never "shared"
    plan = mp.build(MEALS, [s for s in slots if s["source_intent"] != "eggs"])
    assert "eggs" not in [s["term"] for s in plan["shared"]]
    assert plan["meals"][0]["missing"] == ["eggs"] and "eggs" in plan["meals"][1]["missing"]
    # no meal, or no slot for any ingredient: no plan
    assert mp.build([], slots) is None and mp.build(MEALS, []) is None
    assert mp.build(MEALS, [_slot("bread")]) is None


def test_order_shared_first_then_each_meal_with_rejects_last():
    slots = [_slot("tofu"), _slot("rice"), _slot("eggs", 30), _slot("spinach"),
             _slot("feta", 20), _slot("peas"), _slot("olive oil")]
    plan = mp.build(MEALS, slots)

    def rejected(slot):
        return slot["rerank_score"] <= 40

    order = [s["source_intent"] for s in mp.order(slots, plan, rejected=rejected)]
    # shared (spinach, rice; the rejected eggs last of them), Omelette's own (feta: the
    # only one), Fried rice's own (peas), Rice bowl's own (tofu), then the unnamed slot
    assert order == ["spinach", "rice", "eggs", "feta", "peas", "tofu", "olive oil"], order
    assert [s["source_intent"] for s in mp.order(slots, None)] == \
        [s["source_intent"] for s in slots]
    # each slot exactly once
    assert len(mp.order(slots, plan)) == len(slots)


def test_restrict_after_a_refine():
    slots = [_slot(t) for t in ("tofu", "rice", "eggs", "spinach", "feta", "peas")]
    plan = mp.build(MEALS, slots)
    # "remove the eggs": the shared eggs leave both meals; saffron stays missing
    kept = [s for s in slots if s["source_intent"] != "eggs"]
    after = mp.restrict(plan, kept)
    assert after["meals"][0]["ingredients"] == ["spinach", "feta"]
    assert after["meals"][1] == {"name": "Fried rice", "ingredients": ["rice", "peas",
                                                                        "saffron"],
                                 "missing": ["saffron"]}
    assert [s["term"] for s in after["shared"]] == ["spinach", "rice"]
    # a meal left with nothing leaves the plan (and the indices follow)
    kept = [s for s in slots if s["source_intent"] not in ("eggs", "spinach", "feta")]
    after = mp.restrict(plan, kept)
    assert [m["name"] for m in after["meals"]] == ["Fried rice", "Rice bowl"]
    assert after["shared"] == [{"term": "rice", "meals": [0, 1]}]
    assert mp.restrict(plan, []) is None and mp.restrict(None, slots) is None
    # one meal left is no plan (the translator's rule: two meals or none): the page shows
    # the plain shopping list, never a "1 meals" plan (2026-12-01 review)
    # ("remove everything but the feta": Fried rice keeps only its missing saffron, which
    # is nothing to buy, so it leaves too)
    kept = [s for s in slots if s["source_intent"] == "feta"]
    assert mp.restrict(plan, kept) is None


# ------------------------------------------------------------------ databricks/08's row
def test_smoke_meal_plan_row_offline():
    """08's new row WARNs on fewer than 2 meals, no ingredient two meals share, or a meal
    ingredient missing from the reply's search_terms; clean on a cooperative reply. The
    pancakes row WARNs if one named dish came back as meals."""
    if str(ROOT / "databricks") not in sys.path:
        sys.path.insert(0, str(ROOT / "databricks"))
    smoke = {"__name__": "smoke_08"}
    src = (ROOT / "databricks/08_llm_smoke.py").read_text(encoding="utf-8")
    exec(compile(src, "08_llm_smoke.py", "exec"), smoke)  # noqa: S102 -- our own file
    assert smoke["_MEALS_QUERY"] == "ingredients for three easy dinners this week"
    assert tr.detect_bundle_type(smoke["_MEALS_QUERY"]) == "recipe"
    assert mp.asks_for_meals(smoke["_MEALS_QUERY"])

    good = {"search_terms": ["chicken thighs", "rice", "eggs", "peas", "black beans",
                             "tortillas"],
            "meals": [{"name": "Fried rice", "ingredients": ["chicken thighs", "rice", "eggs",
                                                             "peas"]},
                      {"name": "Bean burritos", "ingredients": ["black beans", "tortillas",
                                                                "rice"]}]}
    no_share = {"search_terms": ["chicken", "rice", "beans", "tortillas"],
                "meals": [{"name": "Chicken rice", "ingredients": ["chicken", "rice"]},
                          {"name": "Burritos", "ingredients": ["beans", "tortillas"]}]}
    unlisted = dict(good, search_terms=["chicken thighs", "rice", "eggs"])
    one = {"search_terms": ["chicken thighs", "rice"],
           "meals": [{"name": "Chicken rice", "ingredients": ["chicken thighs", "rice"]}]}
    cases = [(good, []), (no_share, ["no ingredient two meals share"]),
             (unlisted, ["missing from search_terms"]),
             # one meal is no plan: the app's reading has 0 meals
             (one, ["0 meal(s)"])]

    def model(reply):
        def answer(prompt):
            if prompt.startswith(tr.RECIPE_MEALS_PROMPT):
                return reply
            if prompt.startswith(tr.RECIPE_PROMPT):
                return {"search_terms": ["flour", "eggs", "milk", "butter"],
                        "meals": [{"name": "Pancakes", "ingredients": ["flour", "eggs"]},
                                  {"name": "Crepes", "ingredients": ["flour", "milk"]}]}
            return {"search_terms": ["wool sweater", "knit cardigan", "fleece pullover"]}
        return answer

    for reply, warns in cases:
        rows = []
        real = tr.generate_json
        tr.generate_json = lambda prompt, temperature=0.2, _a=model(reply): \
            json.loads(json.dumps(_a(prompt)))
        try:
            with meals_knob(True):
                smoke["_translator_checks"](rows)
        finally:
            tr.generate_json = real
        by = {r["check"]: r for r in rows}
        row = by["meal plan: three easy dinners"]
        problems = [(lvl, m) for lvl, m in row["problems"] if "no LLM reply" not in m]
        assert [lvl for lvl, _ in problems if lvl == "FAIL"] == [], problems
        got = [m for _, m in problems]
        assert len(got) == len(warns) and all(w in g for w, g in zip(warns, got)), \
            (warns, got)
        # pancakes (RECIPE_PROMPT): its meals are never read, so no WARN
        recipe = [m for _, m in by["recipe bundle"]["problems"] if "no LLM reply" not in m]
        assert not any("meal-plan prompt" in m for m in recipe), recipe
    # ... and the pancakes WARN is a routing check: it fires when the app's reading sends
    # one named dish the meal-plan prompt, even when the model then writes no meals
    # (2026-12-01 review: as written it read only the model's meals)
    rows, real, real_asks = [], tr.generate_json, mp.asks_for_meals
    flat = {"search_terms": ["all-purpose flour", "eggs", "milk", "butter", "baking powder"]}
    tr.generate_json = lambda prompt, temperature=0.2: json.loads(json.dumps(flat))
    mp.asks_for_meals = lambda q: True
    try:
        with meals_knob(True):
            smoke["_translator_checks"](rows)
    finally:
        tr.generate_json, mp.asks_for_meals = real, real_asks
    recipe = [m for r in rows if r["check"] == "recipe bundle" for _, m in r["problems"]]
    assert any("routing: one named dish was sent the meal-plan prompt" in m
               for m in recipe), recipe


# ------------------------------------------------------------------ plain runner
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
