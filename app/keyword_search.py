"""Self-contained BM25 keyword search with a Best-Match blend of relevance and
business signals. Deliberately NOT semantic — this is the CAS baseline."""

import math
import re
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from app import keyword_dedup

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "for", "of", "to", "and", "or", "in", "on", "with",
    "my", "your", "i", "me", "is", "are", "be", "this", "that", "it",
    "something", "some", "any", "at", "by", "from", "as",
}


def _tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS]


class KeywordSearchEngine:
    """Okapi BM25 over a product catalog with Best-Match re-ranking."""

    def __init__(
        self,
        text_fields: Tuple[str, ...] = (
            "Product_title", "categ_lvl2_name", "color", "material",
            "occasion", "prod_description",
        ),
        title_field: str = "Product_title",
        rating_field: str = "average_rating",
        count_field: str = "rating_number",
        title_weight: int = 3,
        k1: float = 1.5,
        b: float = 0.75,
        w_relevance: float = 0.7,
        w_popularity: float = 0.2,
        w_quality: float = 0.1,
        # Hit/miss basis: excludes prod_description/occasion (they false-hit intents)
        coverage_fields: Tuple[str, ...] = (
            "Product_title", "categ_lvl2_name", "color", "material",
        ),
    ):
        self.text_fields = text_fields
        self.title_field = title_field
        self.coverage_fields = coverage_fields
        self.rating_field = rating_field
        self.count_field = count_field
        self.title_weight = title_weight
        self.k1, self.b = k1, b
        self.w_relevance = w_relevance
        self.w_popularity = w_popularity
        self.w_quality = w_quality
        self._df: Optional[pd.DataFrame] = None
        self._n_docs: int = 0
        self._coverage_tokens: List[set] = []
        self._tf: List[dict] = []
        self._doc_len: np.ndarray = np.array([])
        self._avgdl: float = 0.0
        self._idf: dict = {}
        self._groups: Optional[keyword_dedup.ProductGroups] = None
        self._ad_cache: tuple = (frozenset(), None)
        self.index_timings: dict = {}

    def index(self, df: pd.DataFrame) -> None:
        t0 = time.perf_counter()
        self._df = df.reset_index(drop=True)
        self._tf, doc_len = [], []
        self._coverage_tokens: List[set] = []
        df_count: dict = {}
        # Plain column lists, not iterrows(): one Series per row is most of the
        # start-up time on 300K rows. A missing column reads as None, as row.get did.
        n_rows = len(self._df)
        columns = [
            (f, self._df[f].tolist() if f in self._df.columns else [None] * n_rows)
            for f in self.text_fields
        ]
        for i in range(n_rows):
            parts = []
            cov_parts = []
            for f, values in columns:
                val = values[i]
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    continue
                reps = self.title_weight if f == self.title_field else 1
                parts.extend([str(val)] * reps)
                if f in self.coverage_fields:
                    cov_parts.append(str(val))
            # Interned: 300K docs repeat a ~320K-word vocabulary ~32M times. With the
            # token lists no longer kept (only their count was ever read), the engine
            # fell from ~2.8 GB to ~0.8 GB -- the margin a 6 GB Databricks App needs.
            tokens = [sys.intern(t) for t in _tokenize(" ".join(parts))]
            self._coverage_tokens.append(
                {sys.intern(t) for t in _tokenize(" ".join(cov_parts))})
            counts: dict = {}
            for t in tokens:
                counts[t] = counts.get(t, 0) + 1
            self._tf.append(counts)
            doc_len.append(len(tokens))
            for term in counts:
                df_count[term] = df_count.get(term, 0) + 1
        self._n_docs = n_rows
        self._doc_len = np.array(doc_len, dtype=float)
        self._avgdl = float(self._doc_len.mean()) if len(self._doc_len) else 0.0
        n = self._n_docs
        self._idf = {
            term: math.log(1 + (n - dfq + 0.5) / (dfq + 0.5))
            for term, dfq in df_count.items()
        }
        # Business signals, coerced once (robust to messy numeric columns)
        self._rating = self._numeric_column(self._df, self.rating_field)
        self._count = self._numeric_column(self._df, self.count_field)
        t1 = time.perf_counter()
        # Product groups and families for search_page (KEYWORD_DEDUP / KEYWORD_FAMILY_CAP):
        # built here, once, so no request pays for them (~11-17 s on the 300K catalog on
        # top of ~39 s of BM25, laptop; the App's 2 vCPU unmeasured). Built whatever
        # those knobs say: they are read per request.
        self._groups = keyword_dedup.build(self._df)
        self._ad_cache = (frozenset(), None)
        self.index_timings = {"bm25_s": t1 - t0, "groups_s": time.perf_counter() - t1}

    def _bm25_scores(self, q_terms: List[str]) -> np.ndarray:
        n = self._n_docs
        scores = np.zeros(n, dtype=float)
        if not q_terms or self._avgdl == 0:
            return scores
        for i in range(n):
            tf, dl = self._tf[i], self._doc_len[i]
            s = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = f + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                s += idf * (f * (self.k1 + 1)) / denom
            scores[i] = s
        return scores

    @staticmethod
    def _numeric_column(df: pd.DataFrame, col: str) -> np.ndarray:
        """Coerce a column to floats; mess ('1,203', 'N/A', blanks) becomes 0.0."""
        if col not in df.columns:
            return np.zeros(len(df), dtype=float)
        s = df[col]
        if s.dtype == object:
            s = s.astype(str).str.replace(",", "", regex=False).str.strip()
        return pd.to_numeric(s, errors="coerce").fillna(0.0).to_numpy(dtype=float)

    @staticmethod
    def _norm(x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        lo, hi = float(x.min()), float(x.max())
        if hi - lo < 1e-9:
            return np.zeros_like(x)
        return (x - lo) / (hi - lo)

    def _rank(self, query: str):
        """The Best-Match ranking of the whole match set, shared by search() and
        search_page() so both page one order: (idx, bm25, best_match, order, num_matched,
        top_relevance, top_coverage), or None when nothing matches.

        idx = the matched catalog rows, best_match = their blended score, order = idx
        positions best first; bm25 covers the whole catalog."""
        if self._df is None:
            raise RuntimeError("KeywordSearchEngine.index() not called.")
        q_terms = _tokenize(query)
        bm25 = self._bm25_scores(q_terms)
        matched_mask = bm25 > 0
        num_matched = int(matched_mask.sum())
        top_relevance = float(bm25.max()) if len(bm25) else 0.0
        if num_matched == 0:
            return None

        idx = np.where(matched_mask)[0]
        rel = self._norm(bm25[idx])
        rating_arr = self._rating[idx] / 5.0
        count_arr = np.log1p(self._count[idx])
        pop = self._norm(count_arr)
        best_match = (
            self.w_relevance * rel
            + self.w_popularity * pop
            + self.w_quality * rating_arr
        )
        order = np.argsort(-best_match)

        # BM25 argmax, not blended rank-1: popularity can top-rank a partial match
        q_set = set(q_terms)
        top_doc_idx = int(np.argmax(bm25))
        top_tokens = self._coverage_tokens[top_doc_idx]
        top_coverage = (
            len(q_set & top_tokens) / len(q_set) if q_set else 0.0
        )
        return idx, bm25, best_match, order, num_matched, top_relevance, top_coverage

    def _row(self, cat_idx: int, keyword_score: float, best_match: float) -> dict:
        raw = self._df.iloc[cat_idx].to_dict()
        # Starlette serializes with allow_nan=False — a NaN would 500 the endpoint
        row = {
            key: (None if isinstance(v, float) and math.isnan(v) else v)
            for key, v in raw.items()
        }
        # Same catalog, same order — the positional index IS the catalog_index
        row["catalog_index"] = cat_idx
        row["keyword_score"] = round(float(keyword_score), 4)
        row["best_match_score"] = round(float(best_match), 4)
        return row

    def search(
        self, query: str, k: int = 12, offset: int = 0
    ) -> Tuple[List[dict], int, float, float]:
        """Return (results, num_matched, top_relevance, top_coverage), Best-Match ranked.

        `offset` skips that many ranked rows (a page of the Keyword Search page) and
        builds only the k rows returned; num_matched, top_relevance and top_coverage
        describe the whole match set, whatever the offset.
        top_coverage = fraction of the query's terms present in the top result.
        One row per catalog row: /unified_search (hybrid_router), the demo and
        /keyword_search with KEYWORD_DEDUP off read it; /keyword_search pages product
        cards through search_page()."""
        ranking = self._rank(query)
        if ranking is None:
            return [], 0, 0.0, 0.0
        idx, bm25, best_match, order, num_matched, top_relevance, top_coverage = ranking
        offset = max(0, int(offset))
        results = [self._row(int(idx[j]), bm25[idx[j]], best_match[j])
                   for j in order[offset:offset + k]]
        return results, num_matched, top_relevance, top_coverage

    def search_page(
        self, query: str, k: int = 12, offset: int = 0, *, style_groups: bool = True,
        family_cap: int = 0, ad_asins=frozenset(),
    ) -> dict:
        """One page of PRODUCT CARDS (KEYWORD_DEDUP; app/keyword_dedup.py): ranked exactly
        as search(), then each product group's first-ranked matched row is its card, and
        `offset` / `k` count cards, so no page repeats a product and paging skips none.

        style_groups = Fashion variants by search.style_key merge too (VARIANT_COLLAPSE).
        family_cap > 0 = Stage B over the first keyword_dedup.FAMILY_DEPTH cards.
        ad_asins = the sponsored parent_asins: each such row is a group of its own on every
        page (it never absorbs or joins an organic row), so the card list is the same on
        every page and an ad is never a swatch of an organic card, nor the reverse; and
        Stage B never moves an ad card (keyword_dedup.pinned_family_order).

        Returns {"results": card rows (search()'s row shape), "members": per card the
        catalog_index of every matched row of its group in rank order, itself first,
        "num_matched": rows, "num_cards": cards, "top_relevance", "top_coverage"}."""
        ranking = self._rank(query)
        if ranking is None:
            return {"results": [], "members": [], "num_matched": 0, "num_cards": 0,
                    "top_relevance": 0.0, "top_coverage": 0.0}
        idx, bm25, best_match, order, num_matched, top_relevance, top_coverage = ranking
        ranked = idx[order]
        groups = self._groups.ids(style_groups)[ranked]   # a copy: ads are re-keyed below
        ads = self._ad_mask(ad_asins)
        if ads is not None:
            hit = ads[ranked]
            groups[hit] = -1 - ranked[hit]
        cards = keyword_dedup.first_cards(groups)
        if family_cap > 0:
            head = cards[:keyword_dedup.FAMILY_DEPTH]
            q_terms = set(_tokenize(query))
            brands = self._groups.family_brand
            # An ad card (re-keyed to a negative group id above) keeps its Stage A place:
            # the provisional cap must not decide whether an ad is on page 1 and labelled
            new = keyword_dedup.pinned_family_order(
                self._groups.family[ranked[head]], groups[head] < 0, family_cap,
                exempt=lambda f: keyword_dedup.brand_named(brands[f], q_terms, _tokenize))
            cards = np.concatenate([head[np.asarray(new, dtype=np.int64)],
                                    cards[len(head):]])
        offset = max(0, int(offset))
        page = cards[offset:offset + k]
        by_group = keyword_dedup.members_by_group(groups, groups[page])
        results, members = [], []
        for pos in page.tolist():
            j = int(order[pos])
            cat_idx = int(idx[j])
            results.append(self._row(cat_idx, bm25[cat_idx], best_match[j]))
            members.append([int(ranked[p]) for p in by_group[int(groups[pos])]])
        return {"results": results, "members": members, "num_matched": num_matched,
                "num_cards": int(len(cards)), "top_relevance": top_relevance,
                "top_coverage": top_coverage}

    def _ad_mask(self, ad_asins) -> Optional[np.ndarray]:
        """The sponsored parent_asins' catalog rows as a mask, cached for the last
        sponsored set (data/sponsored.json changes rarely). One (key, mask) tuple, so a
        concurrent request never pairs one set's key with another set's mask."""
        key = frozenset(ad_asins or ())
        if not key:
            return None
        cached_key, cached = self._ad_cache
        if cached is not None and cached_key == key:
            return cached
        asins = self._df["parent_asin"] if "parent_asin" in self._df.columns else None
        mask = np.zeros(self._n_docs, dtype=bool)
        mask[keyword_dedup.ad_rows(asins, key)] = True
        self._ad_cache = (key, mask)
        return mask

    def group_counts(self) -> dict:
        """Rows, products and families of the index (counts only, for the start-up log)."""
        return self._groups.counts() if self._groups is not None else {}

    def rows(self, indices: List[int], columns: Tuple[str, ...]) -> List[dict]:
        """Light rows (these columns + catalog_index, NaN -> None) for the members a page
        shows as variants: one frame take per page, not a full row per member."""
        indices = [int(i) for i in indices]
        out = [{"catalog_index": i} for i in indices]
        for col in columns:
            if col not in self._df.columns:
                continue
            for row, v in zip(out, self._df[col].iloc[indices].tolist()):
                row[col] = None if isinstance(v, float) and math.isnan(v) else v
        return out
