"""One card per product on Keyword Search, and no product family filling a page.

Why (2026-12-01): the Nov 26 review of the Databricks App found Keyword Search showing
"the same thing repeated" on E6 ("Suggest smart home devices that can help me automate
lighting and control appliances using my phone."), and Niharika said repeats should not
be there. /keyword_search paged raw BM25 rows: every catalog row was a card, so one
listing sold by two stores, a belt in six sizes, or a tea in three pack counts each took
several seats ("men's leather belt": 10 of 12 page-1 cards were two products), while
/search already drops repeated titles and collapses Fashion variants. Measured offline on
the real catalog (34 queries, pages 1-3): 53 redundant cards before, 17 with Stage A.

Stage A -- product groups (KEYWORD_DEDUP). Precomputed ONCE per keyword engine, for every
catalog row, as the union of three equal-key relations:
  1. the same title, any store: case- and punctuation-folded, the stray mojibake "Â"
     removed. A title of fewer than 4 tokens ("Case", "Wireless Earbuds") merges within
     one store only: 21 of the 138 cross-store same-title groups were such generic titles
     with different images.
  2. Fashion rows: search.style_key(store, title), the rule /search's VARIANT_COLLAPSE
     uses -- kept as a second array so that knob still decides it per request.
  3. other rows, same store: the title minus pack phrases and unit quantities (Grocery:
     "16.9 oz", "100 Count", "Pack of 2", "Case of 12"; colour words KEPT, they name
     flavours: green / black tea) or minus pack phrases and colour words (Electronics and
     the rest). Every bare number is kept: it names a model ("Echo Dot (3rd Gen)" /
     "(4th Gen)", "Adapter for Phone 14" / "16"), which style_key would drop. Offline: of
     2,293 such groups, none differs in a digit once pack and unit quantities are gone.
The first-ranked row of a group is the card; its other matched rows travel with it as
`variants`, so no row is lost.

Stage B -- family cap (KEYWORD_FAMILY_CAP, provisional, pending owner confirmation). E6's
page 1 had 7 Amazon Echo listings: different products, so Stage A merges none of them.
Over the first FAMILY_DEPTH cards, at most `cap` cards of one family (brand, else store +
department + item_category, or product_type for Fashion) sit in any FAMILY_WINDOW
consecutive cards; an excess card moves down, never out. A family is exempt when it holds
at least half of the first FAMILY_HEAD cards (the query is about it) or when the query
names its brand ("starbucks coffee", "tp-link router"). It reorders the card list itself,
before paging, so every page size pages the same list. An ad card is pinned: it keeps
its Stage A position and is never counted (pinned_family_order), so the cap never decides
whether an ad reaches page 1, where alone it is labelled.

Pure python / numpy / re: no I/O, no LLM, no query text kept or logged. The word lists are
search.py's (colour, pack) plus the unit list below: English-only and hand-maintained, like
product_type's."""

import math
import re
from collections import Counter
from typing import Callable, List, Optional, Sequence

import numpy as np
import pandas as pd

from app import product_type as ptype
# search.py's own word lists and store key, private names included: one rule for what a
# pack, a colour word and a store are, here and in /search's VARIANT_COLLAPSE (the tests
# import both). It makes app.keyword_search import app.search (and its embedding stack,
# ~2 s); the app imports app.search anyway.
from app.search import _V_COLOUR_RE, _V_PACK_RE, _variant_store_key, style_key

# A title of fewer tokens is generic ("Case", "Stickers", "Wireless Earbuds"): it merges
# within one store only
SHORT_TITLE_TOKENS = 4
# Stage B geometry: a 12-card window (one default page), checked over the first 144
# cards (12 pages of 12); the share is judged on the first 36 (three pages)
FAMILY_WINDOW = 12
FAMILY_DEPTH = 144
FAMILY_HEAD = 36
FAMILY_SHARE = 0.5

_MOJIBAKE = "Â"   # a UTF-8 no-break space read as Latin-1 leaves "Â" ("GranvelaÂ Ultra-Thin")
_WORD_RE = re.compile(r"\w+")
# Unit quantities: what tells a Grocery listing's sizes apart, never the product. A bare
# number stays (a model, a flavour number); "each" is a pack word in these titles
_QTY_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*-?\s*(?:fl\.?\s*oz|oz|ounces?|lbs?|pounds?|g|grams?|kg|ml|l|liters?|"
    r"litres?|count|ct|packs?|pk|pcs|pieces?|bags?|sachets?|capsules?|tablets?|servings?|"
    r"bottles?|cans?|jars?)\b|\bpack of \d+\b|\bset of \d+\b|\bcase of \d+\b|\beach\b")


def _text(value) -> str:
    if isinstance(value, str):      # the common case first: ~2M cells at start-up
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _column(df: pd.DataFrame, col: str) -> List[str]:
    """A column as plain strings ('' when missing). Python strings on purpose: on pandas 3
    a `str` column's .str.replace runs pyarrow's RE2, whose \\w and \\b are ASCII-only,
    and these keys must read titles exactly as search.style_key's Python regexes do."""
    if col not in df.columns:
        return [""] * len(df)
    return [_text(v) for v in df[col].tolist()]


def _squash(text: str) -> str:
    """Punctuation to spaces, whitespace collapsed and stripped: the word runs joined by
    one space (one regex pass; the same string as sub([^\\w\\s]) + sub(\\s+) + strip)."""
    return " ".join(_WORD_RE.findall(text))


def fold_title(title: str) -> str:
    """Case and punctuation folded, the stray 'Â' removed (relation 1)."""
    return _squash(title.replace(_MOJIBAKE, "").casefold())


def title_key(title: str, store_key: str) -> str:
    """Relation 1: '' (never merged) for an empty title; a generic short title is keyed
    within its store."""
    folded = fold_title(title)
    if not folded:
        return ""
    if folded.count(" ") + 1 < SHORT_TITLE_TOKENS:
        return store_key + "\x1f" + folded
    return folded


def option_key(title: str, store_key: str, grocery: bool) -> str:
    """Relation 3 (non-Fashion rows): same store, the title minus pack phrases and unit
    quantities (Grocery, colour words kept) or minus pack phrases and colour words (the
    rest); every bare number kept. '' when nothing is left."""
    text = _V_PACK_RE.sub(" ", title.replace(_MOJIBAKE, "").casefold())
    if grocery:
        text = _squash(_QTY_RE.sub(" ", text))
    else:
        text = _squash(_V_COLOUR_RE.sub(" ", _squash(text)))
    return (store_key + "\x1f" + text) if text else ""


def _edges(keys: Sequence[str]):
    """(row, first row with the same key) for every row an earlier row shares a non-empty
    key with: the equal-key relation as a forest of edges."""
    codes, _ = pd.factorize(np.asarray(keys, dtype=object), use_na_sentinel=True)
    codes = np.where(np.asarray([bool(k) for k in keys]), codes, -1)
    rows = np.flatnonzero(codes >= 0)
    if not len(rows):
        return rows, rows
    valid = codes[rows]
    _, first = np.unique(valid, return_index=True)
    first_row = np.empty(valid.max() + 1, dtype=np.int64)
    first_row[valid[first]] = rows[first]
    roots = first_row[valid]
    keep = roots != rows
    return rows[keep], roots[keep]


def _components(n: int, edge_lists) -> np.ndarray:
    """Union of the relations: each row's group id is the smallest catalog row of its
    component. Only rows that share a key reach the Python loop (~30K of 300K)."""
    parent = list(range(n))

    def find(a):
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    for rows, roots in edge_lists:
        for a, b in zip(rows.tolist(), roots.tolist()):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)


class ProductGroups:
    """Group ids and families for every catalog row (positional = catalog_index)."""

    def __init__(self, with_style: np.ndarray, without_style: np.ndarray,
                 family: np.ndarray, family_brand: List[str]):
        self.with_style = with_style          # relations 1 + 2 + 3 (VARIANT_COLLAPSE on)
        self.without_style = without_style    # relations 1 + 3 (VARIANT_COLLAPSE off)
        self.family = family                  # int32 family code, -1 = none
        self.family_brand = family_brand      # code -> folded brand / store text

    def ids(self, style: bool) -> np.ndarray:
        return self.with_style if style else self.without_style

    def counts(self) -> dict:
        """Counts only (safety.md: never titles), for the start-up log."""
        return {"rows": int(len(self.with_style)),
                "products": int(len(np.unique(self.with_style))),
                "products_without_style": int(len(np.unique(self.without_style))),
                "families": len(self.family_brand)}


def build(df: pd.DataFrame) -> ProductGroups:
    """Every row's group ids and family, from the frame the keyword engine indexes."""
    n = len(df)
    titles = _column(df, "Product_title")
    stores = _column(df, "store")
    verticals = _column(df, "bsns_vrtcl_name")
    types = _column(df, ptype.TYPE_COLUMN)
    vertical_fashion = {v: ptype.is_fashion(v) for v in set(verticals)}
    fashion = [bool(t) or vertical_fashion[v] for t, v in zip(types, verticals)]
    grocery = [v.casefold().startswith("grocery") for v in verticals]
    store_keys_of = {s: _variant_store_key(s) for s in set(stores)}
    store_keys = [store_keys_of[s] for s in stores]

    k_title = [title_key(t, sk) for t, sk in zip(titles, store_keys)]
    # Relations 2 and 3 are within one store: a row alone in its store (among Fashion
    # rows, or among the rest) can share neither key, so it is not keyed at all (exact;
    # ~1 in 6 rows, the regex-heavy part of the build)
    shared = Counter((sk, f) for sk, f in zip(store_keys, fashion))
    k_style = [style_key(s, t) if f and shared[(sk, True)] > 1 else ""
               for s, sk, t, f in zip(stores, store_keys, titles, fashion)]
    k_option = [option_key(t, sk, g) if not f and shared[(sk, False)] > 1 else ""
                for t, sk, g, f in zip(titles, store_keys, grocery, fashion)]
    e_title, e_style, e_option = _edges(k_title), _edges(k_style), _edges(k_option)
    with_style = _components(n, (e_title, e_option, e_style))
    without_style = _components(n, (e_title, e_option))

    brands = _column(df, "brand")
    categories = _column(df, "item_category")
    labels = []
    for i in range(n):
        brand = brands[i] or stores[i]
        sub = types[i] if fashion[i] else categories[i]
        if not brand or not sub or sub == "unknown":
            labels.append(None)
            continue
        labels.append(_variant_store_key(brand) + "\x1f" + verticals[i] + "\x1f" + sub)
    codes, uniques = pd.factorize(np.asarray(labels, dtype=object), use_na_sentinel=True)
    family_brand = [str(u).split("\x1f", 1)[0] for u in uniques]
    return ProductGroups(with_style, without_style, codes.astype(np.int32), family_brand)


def brand_named(brand: str, query_terms, tokenize: Callable[[str], List[str]]) -> bool:
    """Whether the query names this brand: every one of its words is a query word ("tp
    link" in "tp-link router"). One shared word is not enough: "Bigelow Tea" is not named
    by "green tea", nor "Coffee Over Cardio" by "coffee beans"."""
    words = set(tokenize(brand))
    return bool(words) and words <= set(query_terms)


def family_order(families: Sequence[int], cap: int, exempt: Callable[[int], bool] = None,
                 window: int = FAMILY_WINDOW, head: int = FAMILY_HEAD,
                 share: float = FAMILY_SHARE, depth: int = FAMILY_DEPTH) -> List[int]:
    """Stage B: the new order of the first `depth` cards, as indices into `families`
    (their family codes in rank order, -1 = none). A card whose family already has `cap`
    cards among the previous window-1 placed waits; a waiting card goes back in as soon
    as its window allows, ahead of the next new card; when no new card is left the
    waiting ones are placed in order. Nothing is dropped, and a card never moves up past
    one it was ranked after unless that one waits. Exempt: a family holding at least
    `share` of the first `head` cards, or one `exempt(code)` names."""
    limit = min(len(families), depth)
    fams = [int(f) for f in families[:limit]]
    if cap <= 0 or limit == 0:
        return list(range(limit))
    seen = Counter(f for f in fams[:head] if f >= 0)
    floor = share * min(head, limit)
    free = {f for f, c in seen.items() if c >= floor}
    if exempt is not None:
        free |= {f for f in set(fams) if f >= 0 and f not in free and exempt(f)}

    placed: List[int] = []
    recent: List[int] = []
    waiting: List[int] = []

    def fits(j):
        f = fams[j]
        return f < 0 or f in free or recent[-(window - 1):].count(f) < cap

    def put(j):
        placed.append(j)
        recent.append(fams[j])

    nxt = 0
    while len(placed) < limit:
        back = next((w for w, j in enumerate(waiting) if fits(j)), None)
        if back is not None:
            put(waiting.pop(back))
        elif nxt < limit:
            if fits(nxt):
                put(nxt)
            else:
                waiting.append(nxt)
            nxt += 1
        else:
            put(waiting.pop(0))
    return placed


def pinned_family_order(families: Sequence[int], pinned: Sequence[bool], cap: int,
                        exempt: Callable[[int], bool] = None) -> List[int]:
    """family_order for the first FAMILY_DEPTH cards when some are PINNED (the ads): a
    pinned card keeps its exact position and is never counted against a family; the
    others are capped among themselves and fill the free positions in their new order.
    Why: the cap ran before main.py labels page 1's ads, so it decided paid placement --
    an ad of a capped family fell off page 1 and lost its label, one ranked after a
    capped family was lifted onto page 1 and labelled (2026-12-01 review). Pinned, an ad's
    page and label are what KEYWORD_DEDUP's card order gives, whatever the cap. The cap
    still holds in every window: any FAMILY_WINDOW consecutive cards hold at most that
    many consecutive unpinned ones."""
    limit = min(len(families), FAMILY_DEPTH)
    free = [i for i in range(limit) if not pinned[i]]
    order = family_order([families[i] for i in free], cap, exempt)
    placed = list(range(limit))
    for slot, j in zip(free, order):
        placed[slot] = free[j]
    return placed


def first_cards(groups: np.ndarray) -> np.ndarray:
    """Positions (in rank order) of each group's first row: the cards."""
    _, first = np.unique(groups, return_index=True)
    first.sort()
    return first


def members_by_group(groups: np.ndarray, page_groups: np.ndarray) -> dict:
    """{group id: [positions in rank order]} for the groups on one page."""
    positions = np.flatnonzero(np.isin(groups, page_groups))
    out: dict = {}
    for pos, gid in zip(positions.tolist(), groups[positions].tolist()):
        out.setdefault(gid, []).append(pos)
    return out


def ad_rows(asins: Optional[pd.Series], ad_asins) -> np.ndarray:
    """Catalog rows whose parent_asin is a sponsored one (compared as text, as
    main._boost_sponsored_keyword_rows does)."""
    if asins is None or not ad_asins:
        return np.empty(0, dtype=np.int64)
    text = np.asarray([_text(v) for v in asins.tolist()], dtype=object)
    return np.flatnonzero(pd.Series(text).isin(set(ad_asins)).to_numpy())
