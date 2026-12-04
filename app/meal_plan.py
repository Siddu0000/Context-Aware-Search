"""Meal plans: a food ask that names no single dish gets up to three meals that share
their ingredients, each ingredient one card (2026-12-01, MEAL_PLANS_ENABLED).

Why: the Nov 26 meeting (Sai + Niharika) on the review bank's grocery asks G1 "I need
ingredients to prepare a quick, healthy breakfast that takes less than 15 minutes." and G5
"Find groceries that I can use to prepare three different meals without wasting
ingredients.": "here are the top three meals and by each meal what is the combination of
products that you can use and cross use". Until then RECIPE_PROMPT folded up to three
dishes into ONE flat ingredient list (2026-11-19): the shopper saw a 22-slot shopping list
and never which meal an item was for, or which items do double duty.

- asks_for_meals(query): the query asks for meals, not one dish -- several meals ("three
  different meals", "dinners for the week", "meal prep", "dinner ideas") or one meal with
  no dish named ("a quick, healthy breakfast"). A named dish wins over a single meal
  ("pancakes for breakfast", "a chicken curry for dinner"), never over several meals
  ("three chicken dinners"). A meal word that names a product is no meal ("lunch box",
  "dinner plates", "breakfast tray", "meal prep containers"). translator.recipe_prompt()
  sends RECIPE_MEALS_PROMPT for such an ask.
- MEAL_PLAN_PATTERNS / routes_meals(query): the narrow several-meals phrasings
  translator.detect_bundle_type routes to the recipe bundle when no recipe pattern did
  ("groceries for three meals": the Shopping Assistant's rewritten G5; "a week of healthy
  lunches", "healthy lunches this week", "groceries I need for healthy lunches"), and
  only next to a shopper-cooks word (groceries, ingredients, cook, make, prepare, prep,
  recipes, shopping list; plan and ideas only when no other noun owns them: "dinner
  ideas", not "party ideas for dinners this weekend"): "frozen dinners for the week", "6
  mre meals" and "dog food for 2 meals" are products and keep today's flat page. Every
  routed ask also reads asks_for_meals. translator.detect_bundle_type reads it after the
  outfit and setup patterns and never for a styling ask ("grill setup for family dinners
  this weekend ideas" stays a setup).
- Never a meal ask, routed or not: a ready-made meal ("frozen dinners", "mre meals", "tv
  dinners", "camping meals", "lean cuisine dinners"), a pet's ("dog meals", "pet feeder";
  never "hot dogs"), something to wear, give or decorate with ("outfit ideas for brunches
  this weekend", "gift ideas for dinners"), or a meal word naming a product up to three
  describing words on ("meal prep glass containers", "meals for the week containers").
  Curly apostrophes read as straight ones ("next week’s dinners").
- read_meals(parsed): the meals in a reply, read tolerantly (a list of meal objects, a dict
  of dish -> ingredients, dish objects inside search_terms).
- build(meals, slots) / order(slots, plan) / restrict(plan, slots): the response's
  `meal_plan` over the bundle's slots (one slot per ingredient, `source_intent`), the slot
  order (shared ingredients first, then each meal's own), and the plan after a chat refine
  removed slots.

Pure re (no pandas, no I/O, no LLM), English-only and hand-maintained like exclusions.py
and product_type.py; tables in tests/test_meal_plan.py (a new meal or product word goes
here AND there). Model text read here (meal names, ingredients) is screened by the query
guard in app/translator.py before anything is searched or shown.
"""

import re
from typing import Callable, List, Optional

# At most this many meals in a plan: the meeting's "top three meals". A constant, not a
# knob: MAX_INTENTS (24) is the cap that bounds the retrieval fan-out
MAX_MEALS = 3

# ---------------------------------------------------------------- reading the query
_MEAL_WORDS = r"breakfasts?|brunch(?:es)?|lunch(?:es)?|dinners?|suppers?|meals?"
_PLURAL_MEALS = r"breakfasts|brunches|lunches|dinners|suppers|meals"
_COUNT = (r"two|three|four|five|six|seven|[2-9]|1[0-4]|several|different|multiple|some|"
          r"a\s+few|a\s+couple(?:\s+of)?|couple\s+of")
# Words a describing run never crosses: "2 lb chicken for dinner" is no count of meals,
# "frozen peas for dinners" no frozen dinner
_PREPS = r"for|of|to|with|without|in|on|at|from|by|and|or"
# A meal word naming a product, not a meal ("lunch box", "dinner plates", "breakfast
# tray", "meal prep containers", "meal planner", "meal replacement shakes")
_PRODUCT_NOUNS = (
    r"containers?|box(?:es)?|lunchbox(?:es)?|bags?|plates?|platters?|trays?|tables?|sets?|"
    r"kits?|bowls?|books?|cookbooks?|napkins?|placemats?|mats?|totes?|coolers?|jars?|"
    r"pails?|carts?|deliver(?:y|ies)|services?|replacements?|shakes?|bars?|planners?|pads?|"
    r"notepads?|notebooks?|journals?|magnets?|boards?|whiteboards?|chalkboards?|signs?|"
    r"calendars?|templates?|labels?|stickers?|scales?|organi[sz]ers?|carriers?|holders?|"
    r"bento"
)
# ... up to three describing words on, none a preposition or an article ("meal prep glass
# containers", "meal prep lunch boxes"; not "dinner ideas for the week", "meal prep with
# rice and beans"). 2026-12-01 review: one word on let "meal prep glass containers" through
_NOT_PRODUCT = (rf"(?![\s-]+(?:(?!(?:{_PREPS}|the|a|an|this|next|my|our)\b)[a-z0-9'-]+"
                rf"[\s-]+){{0,3}}(?:{_PRODUCT_NOUNS})\b)")

# Several meals: routed to the recipe bundle by translator.detect_bundle_type (knob on,
# next to a _COOK_SIGNAL word: routes_meals), kept apart from translator._RECIPE_PATTERNS
# (pinned byte for byte in test_routing)
MEAL_PLAN_PATTERNS = [
    # "three different meals", "3 easy dinners", "a few quick breakfasts": a count, at most
    # three describing words (no preposition: "2 lb chicken for dinner" is no count of
    # meals), then a PLURAL meal word
    rf"\b(?:{_COUNT})\s+(?:(?!(?:for|of|to|with|in|on|at|from|by)\b)[a-z0-9'-]+[\s,]+)"
    rf"{{0,3}}(?:{_PLURAL_MEALS})\b{_NOT_PRODUCT}",
    # "dinners for the week", "lunches for the work week", "meals for 5 days"
    rf"\b(?:{_MEAL_WORDS})\s+for\s+(?:(?:the|a|this|next|one|two|[1-7]|whole|entire)\s+)?"
    rf"(?:(?:whole|entire|work|school)\s*)?(?:week|weekend|month|days)\b{_NOT_PRODUCT}",
    # "a week of dinners", "a week's worth of meals", "a week of healthy lunches": at most
    # three describing words, none a preposition (2026-12-01 live check: "what groceries do
    # I need for a week of healthy lunches" read as a meal ask but no pattern routed it)
    rf"\b(?:a|one|the)\s+week(?:'s)?\s+(?:worth\s+)?of\s+(?:(?!(?:{_PREPS})\b)[a-z0-9'-]+"
    rf"[\s,]+){{0,3}}(?:{_PLURAL_MEALS})\b{_NOT_PRODUCT}",
    # "weeknight dinners", "weekly meals"
    rf"\b(?:weekly|weeknight|weekday)\s+(?:{_PLURAL_MEALS})\b{_NOT_PRODUCT}",
    # "meal prep", "meal plan", "meal planning", "meal ideas" (not "meal prep containers",
    # "meal planner", "meal plan pad")
    rf"\bmeal[\s-]*(?:plan(?:s|ning)?|prep(?:ping)?|ideas?)\b{_NOT_PRODUCT}",
    # "dinner ideas", "breakfast menu"
    rf"\b(?:breakfast|brunch|lunch|dinner|supper)[\s-]+(?:ideas?|plans?|menus?)\b{_NOT_PRODUCT}",
    # "healthy lunches this week", "dinners next work week", "next week's dinners": a PLURAL
    # meal word ("a quick lunch this week" is one meal; "lunches for this week" is above)
    rf"\b(?:(?:{_PLURAL_MEALS})\s+(?:this|next)\s+(?:(?:whole|entire|work|school)\s*)?"
    rf"(?:week|weekend)|(?:this|next)\s+week(?:end)?'?s\s+"
    rf"(?:(?!(?:{_PREPS})\b)[a-z0-9'-]+[\s,]+){{0,3}}(?:{_PLURAL_MEALS}))\b{_NOT_PRODUCT}",
    # "groceries I need for healthy lunches", "grocery shopping for family dinners",
    # "ingredients for chicken dinners": the shopping is for several meals (only these few
    # words between it and "for": "grocery bags for school lunches" is bags). "ingredients"
    # / "recipes" too (2026-12-01 review: "groceries for chicken dinners" got the meals
    # prompt, "ingredients for chicken dinners" the single-dish one; several meals beat a
    # named food, whatever the shopping word)
    rf"\b(?:groceries|grocery\s+(?:list|shopping)|shopping\s+list|ingredients?|recipes?)"
    rf"(?:\s+(?:i'll|we'll|you'll|i'd|we'd|i|we|you|that|really|do|does|should|would|will|"
    rf"can|could|need|needed|to|buy|get|must|have)){{0,5}}\s+for\s+"
    rf"(?:(?!(?:{_PREPS})\b)[a-z0-9'-]+[\s,]+){{0,3}}(?:{_PLURAL_MEALS})\b{_NOT_PRODUCT}",
]

# One meal with no dish: "a quick, healthy breakfast", "a light dinner", "my kids' lunches".
# An article or a describing word opens it, at most four words sit between (none a
# preposition: "a bag of rice for dinner" is rice), and the meal word is the HEAD of the
# phrase -- the end, punctuation or one of these words follows ("a breakfast sausage", "a
# lunch box" are products)
_OPENERS = (r"a|an|my|our|some|quick|healthy|light|simple|easy|cheap|fast|nutritious|"
            r"balanced|hearty|filling|romantic|cozy|cosy")
_HEAD_NEXT = (r"for|that|which|with|without|using|under|in|on|at|this|tonight|today|"
              r"tomorrow|next|i|we|you|to|and|or|from|ideas?|plans?|planning|prep|options?|"
              r"recipes?|ingredients?|groceries|menus?|please|everyone|kids|family|the")
_SINGLE_MEAL = re.compile(
    rf"\b(?:{_OPENERS})\b(?:[\s,]+(?!(?:for|of|with|to|from|in|on|at|by)\b)[a-z0-9'-]+)"
    rf"{{0,4}}?[\s,]+(?:{_MEAL_WORDS})\b"
    rf"(?=\s*(?:$|[.,;:!?)]|(?:{_HEAD_NEXT})\b))")
# What the shopping is FOR, no opener needed: "ingredients for breakfast", "groceries for
# family dinners", "ingredients for low carb lunches", "ingredients for meals this week"
# (2026-12-01 review: these kept the single list while "ingredients for a healthy
# breakfast" got a plan). The meal word is the head, as above: "ingredients for a dinner
# party" is a party
_FOR_MEAL = re.compile(
    rf"\b(?:ingredients?|groceries|grocery|shopping\s+list|recipes?)\s+for\s+"
    rf"(?:(?!(?:{_PREPS})\b)[a-z0-9'-]+[\s,]+){{0,3}}(?:{_MEAL_WORDS})\b"
    rf"(?=\s*(?:$|[.,;:!?)]|(?:{_HEAD_NEXT})\b))")
# A READY-MADE meal is a product, not a meal to cook ("frozen dinners for the week", "6 mre
# meals", "tv dinners", "freeze dried camping meals", "baby food meals"): the modifier up to
# two words before the meal word, none a preposition ("frozen peas for three dinners" is
# cooking; "instant pot dinners" is an appliance's, so cooking too)
_READY = (r"frozen|microwav(?:e|able|eable)|freeze[\s-]?dried|dehydrated|mres?|"
          r"ready(?:[\s-]?made|[\s-]to[\s-]eat)?|instant(?![\s-]+pots?\b)|tv|prepared|"
          r"pre[\s-]?made|pre[\s-]?packaged|packaged|canned|shelf[\s-]stable|camping|"
          r"backpacking|hiking|emergency|survival|food|"
          # ready-meal brands (Grocery titles in the catalog: 2-39 each), meal-kit services
          # and meal kits (68 titles) ("plan a week of healthy choice lunches", "groceries
          # for lean cuisine dinners", "groceries for meal kit dinners"; 2026-12-01 review)
          r"healthy\s+choice|lean\s+cuisine|stouffer'?s?|lunchables?|hello\s?fresh|"
          r"marie\s+callender'?s?|hungry[\s-]?man|blue\s+apron|meal[\s-]?kits?")
_READY_MADE = re.compile(
    rf"\b(?:{_READY})\b(?:[\s-]+(?!(?:{_PREPS})\b)[a-z0-9'-]+){{0,2}}[\s-]+"
    rf"(?:{_MEAL_WORDS})\b")
# A pet's meals ("dog meals for the week", "automatic pet feeder 4 meals per day"), never
# a hot / corn / chili dog
_PET = re.compile(r"(?<!hot )(?<!hot-)(?<!corn )(?<!chili )"
                  r"\b(?:dogs?|pupp(?:y|ies)|cats?|kittens?|pets?|feeders?)\b")
# Something to wear, give or set the table with for those meals, not the meals: never a
# meal ask, routed or not ("outfit ideas for brunches this weekend", "what to wear to
# dinners this weekend ideas", "gift ideas for dinners this weekend", "centerpiece ideas
# for family dinners", "jackets for business dinners next week ideas"; 2026-12-01 review:
# they had become meal plans). Not "dressing" or "skirt steak"; "coats" and "jackets" only
# as plurals ("coat the chicken", "jacket potatoes"); not wine (a grocery: "groceries and
# wine for dinners this week" keeps its plan)
_NOT_FOOD = re.compile(
    r"\b(?:outfits?|clothes|clothing|attire|apparel|wear(?:s|ing)?|dress(?:es)?|gowns?|"
    r"suits|tuxedos?|blazers?|jackets|coats|shirts?|blouses?|skirts?(?![\s-]+steaks?\b)|"
    r"jeans|pants|trousers|"
    r"sweaters?|ties|hats?|scarf|scarves|shoes?|sneakers|heels|boots|sandals|purses?|"
    r"handbags?|clutch(?:es)?|jewel(?:le)?ry|earrings?|necklaces?|bracelets?|makeup|"
    r"make-up|hairstyles?|gifts?|decor|decorations?|centerpieces?|tablescapes?|candles?|"
    r"flowers?|napkins?|tablecloths?|linens|invitations?|playlists?|music|games|"
    r"costumes?)\b")
# The shopper cooks: a several-meal phrasing routes only next to one of these words
# (routes_meals). Without one it may be a product ("frozen dinners for the week", "two
# person camping meals", "3 meals a day multivitamin", "weeknight dinners cast iron
# skillet") and keeps today's page: the general prompt, a flat page
_COOK_SIGNAL = re.compile(
    r"\b(?:grocer(?:y|ies)|ingredients?|cook(?:s|ing)?|make|making|prepare|preparing|"
    r"prep(?:ping)?|recipes?|shopping\s+list)\b")
# ... and "ideas" / "plan" count only when no other noun owns them: the word before is
# none, a meal or food word, a time word, or one of these function, describing and diet
# words ("dinner ideas", "ideas for easy dinners next week", "help me plan 3 meals", "this
# week's healthy lunches ideas", "keto ideas for dinners this week"; not "party ideas for
# dinners this weekend", "wine ideas for ...", "seating plan for family dinners":
# 2026-12-01 review, anywhere in the query they had routed any noun's ideas). A word
# missing here costs a plan (the general prompt, as with the knob off), never a wrong one
_IDEA_LEAD = (rf"{_MEAL_WORDS}|meal|food|menu|recipe|cooking|snacks?|dish(?:es)?|"
              r"week(?:end)?(?:'?s)?|weekly|weeknight|weekday|night|tonight|today|tomorrow|"
              r"month|a|an|the|i|we|you|me|us|my|our|your|to|let'?s|need|want|give|get|got|"
              r"have|help|with|and|or|please|some|any|more|few|new|good|great|best|top|easy|"
              r"quick|simple|healthy|cheap|fresh|fun|budget|family|light|hearty|nutritious|"
              r"balanced|romantic|cozy|cosy|comfort|friendly|vegetarian|vegan|keto|paleo|"
              r"carb|protein|free|based|mediterranean|fat|calorie|sugar|[0-9]+")
_IDEA_SIGNAL = re.compile(
    rf"(?:^|[.,;:!?]\s*|\b(?:{_IDEA_LEAD})[\s-]+)(?:ideas?|plan(?:s|ned|ning)?)\b")
# "what can I cook tonight", "what to make for dinner"
_WHAT_TO_COOK = re.compile(
    r"\bwhat\s+(?:can|should|could|do|to|shall)\s+(?:i\s+|we\s+)?"
    r"(?:cook|make|prepare|eat|have)\b")
# A named dish: the single-meal and what-to-cook readings step aside for it ("pancakes for
# breakfast", "a chicken curry for dinner", "what can I make with chicken"). The recipe
# regex's own dishes (translator._DISHES; tests/test_meal_plan.py keeps them in step)
# plus common dish names it lacks
_DISH = re.compile(
    r"\b(?:cakes?|breads?|cookies?|biscuits?|muffins?|pancakes?|waffles?|pasta|noodles?|"
    r"curr(?:y|ies)|soups?|stews?|salads?|smoothies?|pizzas?|pies?|omelettes?|omelets?|"
    r"sandwich(?:es)?|burgers?|casseroles?|risotto|tacos?|burritos?|dumplings?|sauces?|"
    r"gravy|chicken|fish|paneer|biryani|fried rice|"
    r"lasagn[ae]|guacamole|chil[ei]|enchiladas?|quiches?|frittatas?|oatmeal|porridge|"
    r"granola|parfaits?|shakshuka|hummus|sushi|ramen|kebabs?|steaks?|wraps?|"
    r"stir[\s-]?fry|fajitas?|chowder|bolognese|spaghetti|meatballs?|meatloaf|brownies?|"
    r"cupcakes?|scones?|crepes?|french toast|bagels?|toast|cereal)\b")
_PATTERNS = [re.compile(p) for p in MEAL_PLAN_PATTERNS]


# A phone or macOS types "next week’s" with U+2019 by default (2026-12-01 review: the
# possessive phrasings did not route with it)
_APOSTROPHES = str.maketrans({chr(0x2018): "'", chr(0x2019): "'", chr(0x02BC): "'"})


def _fold(query) -> str:
    return " ".join(str(query or "").casefold().translate(_APOSTROPHES).split())


def _not_a_meal(q: str) -> bool:
    """A ready-made meal, a pet's, or something to wear, give or decorate with: not the
    meals, whatever else the query says."""
    return bool(_READY_MADE.search(q) or _PET.search(q) or _NOT_FOOD.search(q))


def plans_meals(query) -> bool:
    """One of MEAL_PLAN_PATTERNS, no ready-made or pet meal: an ask for several meals."""
    q = _fold(query)
    return any(p.search(q) for p in _PATTERNS) and not _not_a_meal(q)


def routes_meals(query) -> bool:
    """The routing reading (translator.detect_bundle_type, knob on): several meals next to
    a word that says the shopper cooks. "groceries for three meals" routes; "frozen dinners
    for the week", "dinners for the week" and "party ideas for dinners this weekend" do not
    (the general prompt reads them)."""
    q = _fold(query)
    return plans_meals(q) and bool(_COOK_SIGNAL.search(q) or _IDEA_SIGNAL.search(q))


def asks_for_meals(query) -> bool:
    """The query asks for meals, not for one dish (the prompt choice for a recipe ask)."""
    q = _fold(query)
    if not q or _not_a_meal(q):
        return False
    if plans_meals(q):
        return True
    if _DISH.search(q):
        return False
    return bool(_SINGLE_MEAL.search(q) or _FOR_MEAL.search(q) or _WHAT_TO_COOK.search(q))


# ---------------------------------------------------------------- reading the reply
# Where a model puts a meal's name and its ingredient list (the prompt asks for "name" and
# "ingredients"; instruct models also write "dish" / "items" / ...). Ingredient entries
# may be phrase OBJECTS, read by the same text keys as translator._TERM_TEXT_KEYS
_NAME_KEYS = ("name", "dish", "meal", "title", "recipe")
_LIST_KEYS = ("ingredients", "items", "search_terms", "components", "products", "terms")
_TEXT_KEYS = ("name", "item", "ingredient", "product", "term", "search_term", "component",
              "title")


def _phrase(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _ingredients(raw) -> List[str]:
    """An ingredient list: strings, or objects with a name-like field (quantities are not
    phrases); a bare string is ONE ingredient. Never numbers, booleans or null."""
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out = []
    for t in raw:
        if isinstance(t, str):
            if t.strip():
                out.append(t.strip())
        elif isinstance(t, dict):
            text = next((_phrase(t[k]) for k in _TEXT_KEYS if _phrase(t.get(k))), "")
            if text:
                out.append(text)
    return out


def _meal_object(obj) -> Optional[dict]:
    """{"name": ..., "ingredients": [...]} from one meal object, else None."""
    if not isinstance(obj, dict):
        return None
    body = next((obj[k] for k in _LIST_KEYS if isinstance(obj.get(k), (list, str))), None)
    if body is None:
        return None
    name = next((_phrase(obj[k]) for k in _NAME_KEYS if _phrase(obj.get(k))), "")
    return {"name": name, "ingredients": _ingredients(body)}


def _meals_from(raw) -> List[dict]:
    """A list of meal objects, or a dict of dish -> ingredient list (or meal object)."""
    out = []
    if isinstance(raw, list):
        for obj in raw:
            meal = _meal_object(obj)
            if meal is not None:
                out.append(meal)
    elif isinstance(raw, dict):
        for name, body in raw.items():
            if isinstance(body, dict):
                meal = _meal_object(body)
                if meal is not None:
                    meal["name"] = meal["name"] or _phrase(name)
                    out.append(meal)
            elif isinstance(body, list):
                out.append({"name": _phrase(name), "ingredients": _ingredients(body)})
    return out


def read_meals(parsed) -> List[dict]:
    """The meals of a translator reply, [{"name": str, "ingredients": [str]}], in reply
    order: its "meals", else meals a model put inside "search_terms" (dish objects, or a
    dict of dish -> list), which need two at least to count. Names may be '' and lists
    empty: the translator screens and drops those."""
    if not isinstance(parsed, dict):
        return []
    meals = _meals_from(parsed.get("meals"))
    if meals:
        return meals
    inside = _meals_from(parsed.get("search_terms"))
    return inside if len(inside) >= 2 else []


def key(term) -> str:
    """How a meal's ingredient finds its search phrase: case and spacing folded."""
    return " ".join(str(term or "").casefold().split())


def interleave(lists: List[List[str]]) -> List[str]:
    """Round-robin across the meals' ingredient lists, first spelling of each kept: a cap
    on the union then takes from every meal, and the rerank window (one seat per slot in
    this order) judges every meal's items."""
    out, seen = [], set()
    for i in range(max((len(x) for x in lists), default=0)):
        for items in lists:
            if i < len(items) and key(items[i]) not in seen:
                seen.add(key(items[i]))
                out.append(items[i])
    return out


# ---------------------------------------------------------------- the response's plan
def build(meals: List[dict], slots: List[dict]) -> Optional[dict]:
    """The response's `meal_plan` over a bundle's slots, or None (no meal, or no slot for
    any meal's ingredient).

    {"meals": [{"name", "ingredients": [term], "missing": [term]}],
     "shared": [{"term", "meals": [meal index]}]}
    An ingredient is the `source_intent` of exactly one slot or listed in its meal's
    `missing` (searched, no product). `shared` holds the terms with a slot that two or
    more meals use, in first-use order (meal 1's list first)."""
    have = {s.get("source_intent") for s in slots if s.get("source_intent")}
    out_meals, users, first_use = [], {}, []
    for i, meal in enumerate(meals or []):
        ingredients = list(dict.fromkeys(
            t for t in meal.get("ingredients") or [] if isinstance(t, str) and t))
        out_meals.append({"name": meal.get("name") or "", "ingredients": ingredients,
                          "missing": [t for t in ingredients if t not in have]})
        for t in ingredients:
            if t in have:
                if t not in users:
                    users[t] = []
                    first_use.append(t)
                if i not in users[t]:
                    users[t].append(i)
    if not out_meals or not users:
        return None
    shared = [{"term": t, "meals": users[t]} for t in first_use if len(users[t]) > 1]
    return {"meals": out_meals, "shared": shared}


def order(slots: List[dict], plan: Optional[dict],
          rejected: Optional[Callable[[dict], bool]] = None) -> List[dict]:
    """The plan's slot order: the shared slots (first-use order), then each meal's own in
    its ingredient order; within each group a slot the reranker rejected goes last. Any
    slot the plan does not name (none, by construction) keeps its place at the end."""
    if not plan:
        return list(slots)
    rejected = rejected or (lambda slot: False)
    by_term = {}
    for slot in slots:
        by_term.setdefault(slot.get("source_intent"), slot)
    shared = [s["term"] for s in plan.get("shared") or []]
    shared_set = set(shared)
    groups = [shared] + [[t for t in m.get("ingredients") or [] if t not in shared_set]
                         for m in plan.get("meals") or []]
    out, placed = [], set()
    for group in groups:
        members = []
        for term in group:
            if term in by_term and term not in placed:
                placed.add(term)
                members.append(by_term[term])
        members.sort(key=lambda slot: bool(rejected(slot)))   # stable
        out += members
    taken = {id(s) for s in out}
    return out + [s for s in slots if id(s) not in taken]


def restrict(plan: Optional[dict], slots: List[dict]) -> Optional[dict]:
    """The plan after a chat refine removed slots ("remove the eggs"): an ingredient whose
    slot is gone leaves its meals (it is not 'missing': the shopper dropped it), a meal
    left with nothing to buy (no slot; its 'missing' alone does not keep it) leaves the
    plan, and `shared` is recomputed. None when fewer than
    two meals are left -- the translator's rule (two meals or no plan) holds after a refine
    too, and the page shows the plain shopping list (2026-12-01 review: a refine had left
    a one-meal "plan")."""
    if not plan:
        return None
    have = {s.get("source_intent") for s in slots if s.get("source_intent")}
    meals = []
    for meal in plan.get("meals") or []:
        missing = set(meal.get("missing") or [])
        ingredients = [t for t in meal.get("ingredients") or [] if t in have or t in missing]
        if any(t in have for t in ingredients):
            meals.append({"name": meal.get("name") or "", "ingredients": ingredients})
    return build(meals, slots) if len(meals) >= 2 else None
