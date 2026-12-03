"""A device family's own rows straight from the loaded catalog, for a device ask whose
pool holds too few of them (main._device_top_up, DEVICE_ROLE_RANKING).

Why (the 2026-11-26 review of the Databricks App): "I need a smartphone with a great
camera and battery life for travelling, but I don't want a flagship-priced phone" still
showed digital cameras. The catalog holds ~60 real phones against ~3,300 core cameras
and ~2,000 titles that sell something FOR a smartphone, so an embedding of "great camera"
retrieves cameras and an embedding of "smartphone" retrieves phone accessories: the
2026-11-19 top-up (one more search_products call for the words "smartphone", top 30)
yielded 3 core phones on gte-small and an unknown number on gte-large-en, and the window's
other 12 seats went to the drifted pool's digital cameras. The catalog itself knows which
rows ARE phones (catalog_taxonomy's load-time columns + device_role.is_core, on both
backends), so the top-up reads them from the frame instead: no embedding or Vector Search
call, the same rows on gte-small and gte-large-en.

Which of a family's core rows come first: a small lexical score, BM25 over their TITLE
tokens (app/keyword_search.py's tokenizer, idf over that family's core rows only) summed
over the translator's intents and the shopper's sanitised query, so "battery" / "camera"
/ "unlocked" / "renewed" in the ask move the matching phones up; ties by Bayesian rating
(app/scoring.py), then catalog position. Each row's source_intent is the intent it
matches best (the first intent on ties), so main.py's per-intent seats read it as they
read a retrieved row. `must_match` (main.py's normal path) keeps only the rows whose
title carries one of its words. A row read here has NO embedding score: its `score` is
None (no cosine was computed for it), and main.py's tail reason says how it was placed.

The family's core positions and their title postings are built once per loaded frame
and family (a vectorised prefilter on device_role.core_columns, then is_core on what is
left), one family at a time under its own lock, so a first request for the camera family
(~0.6 s on the laptop) never holds up a phone request; a reload (another frame object)
starts over. Pure pandas / numpy over the in-memory frame: no I/O, no LLM, no network.
Logs nothing (main.py logs counts).
"""

import math
import threading
import weakref
from typing import Dict, List, Optional, Sequence

import numpy as np

from app import device_role, search
from app.keyword_search import _tokenize
from app.scoring import bayesian_rating

# keyword_search.KeywordSearchEngine's BM25 constants
_K1, _B = 1.5, 0.75
# What is_core reads (the tie-break's rating columns are read on their own, in _build)
_COLUMNS = ("bsns_vrtcl_name", "Product_title", "item_category", "item_role", "watch_kind")
# A must_match word shorter than this is a contraction or possessive fragment ("don't" ->
# "don", "t"), never what the shopper asked for: "t" matched every "T-Mobile" phone
_MIN_MATCH_CHARS = 2


class _FamilyCore:
    """One family's core rows in one frame: positions, title keys, the rating prior and
    BM25 postings {token: (row offsets, tf weight)} (idf kept apart)."""
    __slots__ = ("positions", "title_keys", "prior", "postings", "idf")

    def __init__(self, positions, title_keys, prior, postings, idf):
        self.positions, self.title_keys, self.prior = positions, title_keys, prior
        self.postings, self.idf = postings, idf


_lock = threading.Lock()               # guards the three below, never held across a build
_frame_ref = None                       # weakref to the frame the cache was built on
_families: Dict[str, _FamilyCore] = {}
_family_locks: Dict[str, threading.Lock] = {}   # one build per family at a time


def _build(df, family: str) -> _FamilyCore:
    column, values = device_role.core_columns(family)
    if column not in df.columns or "Product_title" not in df.columns:
        return _FamilyCore(np.array([], dtype=int), [], np.array([]), {}, {})
    mask = df[column].isin(values).to_numpy()
    offsets = np.flatnonzero(mask)
    cols = [c for c in _COLUMNS if c in df.columns]
    rows = df.iloc[offsets][cols].to_dict(orient="records")
    keep = [i for i, r in enumerate(rows) if device_role.is_core(r, family)]
    positions = offsets[keep]
    titles = [rows[i].get("Product_title") for i in keep]
    title_keys = [search.title_key(t) for t in titles]
    ratings = df["average_rating"].to_numpy()[positions] if "average_rating" in df.columns \
        else [None] * len(keep)
    counts = df["rating_number"].to_numpy()[positions] if "rating_number" in df.columns \
        else [None] * len(keep)
    prior = np.array([bayesian_rating(a, n) for a, n in zip(ratings, counts)], dtype=float)
    docs = [_tokenize(t if isinstance(t, str) else "") for t in titles]
    lengths = np.array([len(d) for d in docs], dtype=float)
    avgdl = float(lengths.mean()) if len(docs) and lengths.mean() > 0 else 1.0
    tf: Dict[str, Dict[int, int]] = {}
    for i, doc in enumerate(docs):
        for token in doc:
            per = tf.setdefault(token, {})
            per[i] = per.get(i, 0) + 1
    n = len(docs)
    postings, idf = {}, {}
    for token, per in tf.items():
        rows_of = np.fromiter(per.keys(), dtype=int, count=len(per))
        freq = np.fromiter(per.values(), dtype=float, count=len(per))
        norm = _K1 * (1 - _B + _B * lengths[rows_of] / avgdl)
        postings[token] = (rows_of, freq * (_K1 + 1) / (freq + norm))
        idf[token] = math.log(1 + (n - len(per) + 0.5) / (len(per) + 0.5))
    return _FamilyCore(positions, title_keys, prior, postings, idf)


def _cached(df, family: str) -> Optional[_FamilyCore]:
    """The stored _FamilyCore of `family` for `df`, or None (call with _lock held)."""
    if _frame_ref is None or _frame_ref() is not df:
        return None
    return _families.get(family)


def _family_core(df, family: str) -> _FamilyCore:
    """The cached _FamilyCore of `family` in `df` (built on first use per frame). One
    build per family at a time, under that family's own lock: concurrent requests for the
    same family wait for one build, a request for another family does not wait at all."""
    global _frame_ref
    with _lock:
        if _frame_ref is None or _frame_ref() is not df:
            _frame_ref = weakref.ref(df)   # weak: a reloaded catalog frees the old one
            _families.clear()
            _family_locks.clear()
        core = _families.get(family)
        if core is not None:
            return core
        family_lock = _family_locks.setdefault(family, threading.Lock())
    with family_lock:
        with _lock:
            core = _cached(df, family)
        if core is not None:                 # another request built it meanwhile
            return core
        core = _build(df, family)
        with _lock:
            if _frame_ref is not None and _frame_ref() is df:
                core = _families.setdefault(family, core)
    return core


def warm(df) -> tuple:
    """Build every family's index for `df` now: (families, core rows). main.py's lifespan
    calls it once after the catalog loads, so no shopper's first device ask pays for a
    build -- per-family locks keep one build from blocking another family's request, but
    the builds are CPU-bound under the GIL: a phone build that takes 34 ms alone took
    569 ms next to a camera build (real catalog, laptop, 2026-12-01)."""
    rows = sum(len(_family_core(df, family).positions) for family in device_role.FAMILIES)
    return len(device_role.FAMILIES), rows


def _token_scores(core: _FamilyCore, tokens) -> np.ndarray:
    """BM25 of every core row's title against distinct tokens (each counted once)."""
    scores = np.zeros(len(core.positions), dtype=float)
    for token in dict.fromkeys(tokens):
        posting = core.postings.get(token)
        if posting is not None:
            rows_of, weight = posting
            scores[rows_of] += core.idf[token] * weight
    return scores


def _match_words(text) -> List[str]:
    """The tokens of a must_match / must_not_match text a title can be asked to carry."""
    return [t for t in _tokenize(text if isinstance(text, str) else "")
            if len(t) >= _MIN_MATCH_CHARS]


def _text_scores(core: _FamilyCore, text: str) -> np.ndarray:
    """BM25 of every core row's title against one text (each distinct token once)."""
    return _token_scores(core, _tokenize(text))


def core_rows(family: str, intents: Sequence, query: str, limit: int, skip_keys=frozenset(),
              keep=None, must_match: Optional[str] = None,
              must_not_match: Optional[str] = None) -> List[dict]:
    """Up to `limit` core rows of `family` from the loaded catalog, best lexical match to
    the intents + query first (module docstring), skipping any title key in `skip_keys`
    (the pool's) and repeating none, each in search_products' row shape with score None
    (no embedding placed it) and its best-matching intent as source_intent. `keep(row)`
    drops a row after it is built (main.py: the shopper's exclusions). With `must_match`
    only the rows whose title shares a word of 2+ characters with it ([] when it has
    none); with `must_not_match` none whose title shares one with it (main.py: the words
    the shopper negated, device_role.negated_words). [] when the family has no core rows
    or limit <= 0."""
    if limit <= 0:
        return []
    df = search.get_dataframe()
    core = _family_core(df, family)
    if not len(core.positions):
        return []
    eligible = None
    if must_match is not None:
        eligible = _token_scores(core, _match_words(must_match)) > 0
        if not eligible.any():
            return []
    blocked = _match_words(must_not_match)
    if blocked:
        allowed = ~(_token_scores(core, blocked) > 0)
        eligible = allowed if eligible is None else eligible & allowed
        if not eligible.any():
            return []
    terms = [t for t in dict.fromkeys(intents or []) if isinstance(t, str) and t.strip()]
    per_intent = [_text_scores(core, t) for t in terms]
    total = np.sum(per_intent, axis=0) if per_intent else np.zeros(len(core.positions))
    if isinstance(query, str) and query.strip() and query not in terms:
        total = total + _text_scores(core, query)
    best = np.argmax(np.vstack(per_intent), axis=0) if per_intent else None
    # best lexical match, then the better Bayesian rating, then the earlier catalog row
    order = np.lexsort((core.positions, -core.prior, -total))
    if eligible is not None:
        order = order[eligible[order]]
    fallback: Optional[str] = query if isinstance(query, str) and query.strip() else None
    out, seen, start = [], set(skip_keys), 0
    while len(out) < limit and start < len(order):
        # rows are built a batch at a time, so a `keep` that drops some still fills `limit`
        picked = []
        for i in order[start:]:
            start += 1
            key = core.title_keys[i]
            if key in seen:
                continue
            seen.add(key)
            intent = terms[int(best[i])] if best is not None else fallback
            picked.append((int(core.positions[i]), None, intent))
            if len(picked) >= limit - len(out):
                break
        rows = search.catalog_rows(picked)
        out.extend(r for r in rows if keep is None or keep(r))
    return out[:limit]
