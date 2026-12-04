"""The pre-call review check (2026-12-01): VERDICT: READY / NOT READY before a review call.

The Nov 26 review (Sai + Niharika) asked for these checks to be done BEFORE every review
call ("all these checks you should be doing before we come to the call").
data/review_queries.json holds the six queries of the Nov 19 App review (F5 long flight,
F7 summer dress that isn't floral, G1 quick breakfast, G5 three meals, E2 smartphone, E6
smart home), the Oct 27 meeting queries (M1 the watch gift, M2 "black dress", M3 "power
bank for camping") and two do-no-harm guards (X-F7 "floral summer dress", X-E2
"electrolyte tablets"), in eval/eval_page_types.py's own format, so
databricks/10_page_eval.py runs it as is. data/review_queries_meta.json holds each row's
pass bars, joined by query text (ids in the same order, each `_context` opens with its id).

This scores an eval_page_types run of that bank against the bars, checks Keyword Search on
the same queries (pages 1 and 2 as /keyword_search serves them, 0 LLM), prints the run's
own config (from its rows) and a parity block to set beside the App's "Effective config:"
start-up line, and ends with ONE line: VERDICT: READY, NOT READY or INCOMPLETE.

Bars (meta "pass"; the keyword bars under meta "keyword"):
  valid               every repeat: no fallback (fell_back ''), no partial stage, not
                      no_match, the rerank ran, the expected routing (bundle_ok), 0 memo
                      hits and page 2 from page_cache with 0 LLM calls (p2_llm_calls 0).
                      Stricter than a shopper sees: a 'partial' shows only a developer
                      caption, and it FAILs here. Never a known residual
  <column>_min / _max / _eq / _in / _range   on an eval_page_types column
                      (core_top4_min 0.75, device_gate_in [...], n_meals_range [2, 3])
Worst of N: a bar passes only if EVERY repeat passes (the App may have pinned the bad
sample). A blank column is SKIP, not FAIL: the meal columns on a tree without the meals
feature, an older CSV without a column (`excluded_rows_eq ""` reads a blank as the value
it wants). KNOWN = reported on every run, never blocking READY: a FAIL on a bar the row
lists under `known_bars` with its reason -- a string (any failure of that bar is the known
residual) or {"reason", "within": a relaxed value the failure must still meet, "match": a
regex every repeated pair's titles must match (keyword repeat bars)}. M3's page-quality
bars (CLAUDE.md Open work e12; `known_risk` labels the row), M1's keyword repeat (the WOCCI
20mm / 22mm band pair: up to 1 repeat, WOCCI titles only) and E6's bad items (1, the
unjudged tail at RERANK_INPUT_K 15). `valid` and the repeat bars of a row stay live. The
keyword bars read CARDS (KEYWORD_DEDUP: one card per product, as the API serves them): a
variant the dedup merged rides on its card and is no repeat, a repeat it leaves is one a
shopper sees.

The verdict: NOT READY on any FAIL that is not KNOWN (exit 1); INCOMPLETE when nothing
FAILs but the keyword check did not run or raised (exit 3); READY otherwise (exit 0);
exit 2 = bad arguments.

What it cannot see (eyeball these): a print only the IMAGE shows -- the eyeball strip
(`eyeball` rows, F7: every card of pages 1-2 with its picture; precall() shows it in the
notebook, --eyeball FILE writes it) and F7's print_titles list are for that --, "too short"
without mini / micro in the title, and what the App itself shows: the App replays
memo-pinned replies (LLM_MEMO on), this run samples fresh with the memo off. After a PASS,
run each review query once in the App and compare page 1 by eye; on a mismatch purge that
query's memo (`python -m app.llm_memo purge --query "..."` with LLM_MEMO_DIR set to the
App's volume) and restart the App. The parity block has no code version: an App staged
from an older tree with the same prompts and knobs reads the same.

Usage:
  Databricks (after Cell 1/2 and %pip install "fastapi==0.136.3"):
      exec(open("databricks/10_page_eval.py").read())
      csv_path, rows, verdict = precall()           # repeats=2, rerank on
  Locally, one command (REAL LLM calls, ~2 per query run: 22 runs at --repeats 2):
      python -X utf8 -m eval.score_review_queries --run [--repeats 2] [--eyeball FILE]
  Locally, two commands (the second scores an existing CSV, with the keyword check and the
  parity block: loads the catalog and builds BM25, ~1-2 min, 0 LLM; --no-keyword skips
  them and the verdict reads INCOMPLETE):
      python -X utf8 -m eval.eval_page_types --mode on --repeats 2 --queries data/review_queries.json
      python -X utf8 -m eval.score_review_queries eval_results/page_types_on_<model>_<ts>.csv
  In a notebook, on run()'s rows:
      from eval import score_review_queries as srq
      keyword, config = srq.app_checks()
      print(srq.render(srq.score(rows), keyword=keyword, parity=config))

score(), render() and eyeball_html() are stdlib only (a CSV scores anywhere). Every app
call goes through eval/eval_page_types.py: --run is its run() (the LLM memo off before any
LLM call, as in every eval harness), keyword_check() and parity() its 0-LLM helpers
(keyword_search_fn, effective_config). Nothing here logs: the console output carries the
bank's own queries, product titles of the scored pages and the run's intents, as the eval
CSV does, and the eyeball strip catalog titles and image links -- keep them out of shared
places, like the CSV.
"""
import argparse
import csv
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BANK_JSON = ROOT / "data" / "review_queries.json"
META_JSON = ROOT / "data" / "review_queries_meta.json"
PAGE = 12
OPS = ("min", "max", "eq", "in", "range")
# The keyword check's columns (keyword_check): /keyword_search cards, pages 1 and 2
KEYWORD_COLUMNS = ("kw_dup_exact_top24", "kw_head_repeat_top12", "kw_head_repeat_key",
                   "kw_num_matched", "kw_total_results", "kw_cards_top24", "kw_dups",
                   "kw_dup_pairs")
# Columns the scorer derives itself (render's info lines), never read from a row
DERIVED_INFO = ("print_titles_top24",)
# F7's eyeball list: titles on pages 1-2 naming a print or pattern the bad-item ruler
# does not ("tropical", "paisley", "Hawaiian"): a text ruler cannot judge them
PRINT_RE = re.compile(r"\b(prints?|printed|patterns?|patterned|tropical|lea(f|ves)|paisley|"
                      r"garden|bloom|petals?|lil(y|ies)|tulips?|orchids?|boho|hawaiian)\b",
                      re.IGNORECASE)
TITLE_SEP = " || "   # eval_page_types.TITLE_SEP (kept here: score() imports no app code)
# eval_page_types._SAFE_IMG_RE, the eyeball strip's second check on every image URL
SAFE_IMG_RE = re.compile(r"https://[^\s\"'<>|\\\x00-\x1f\x7f]+")
# effective_config() keys to set beside the App's "Effective config:" line. llm_memo and
# the spelling of llm_base_url are EXPECTED to differ (an eval runs with the memo off)
PARITY_KEYS = (
    "prompts_sha", "row_text_case", "llm_provider", "llm_model", "llm_base_url",
    "search_backend", "embedding_model", "embedding_service", "search_text", "catalog_fp",
    "translator_mode", "query_guard", "max_intents", "type_aware_ranking", "outfit_bundles",
    "rejects_after_tail", "device_role_ranking", "variant_collapse", "keyword_dedup",
    "keyword_family_cap", "weak_match_min_strong", "rerank_enabled", "rerank_input_k",
    "rerank_pool_k", "retrieval_top_k", "min_result_relevance", "sponsored_enabled",
    "sponsored_min_rerank_score", "llm_memo",
)
# The run's own settings, from its rows (eval_page_types writes them on every row): what
# a scored CSV ran with, set against this process's parity block (same key names)
RUN_KEYS = ("prompts_sha", "row_text_case", "search_text", "outfit_bundles",
            "rejects_after_tail", "variant_collapse", "device_role_ranking", "meal_plans",
            "llm_memo")
_RUN_NOT_COMPARED = frozenset({"llm_memo"})   # an eval runs with the memo off, by design
EXIT = {"READY": 0, "NOT READY": 1, "INCOMPLETE": 3}


# ------------------------------------------------------------------ cells
def _num(value):
    """A CSV cell ('', 'True', '0.25') or an in-memory value as a float; None when it is
    not a number."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return float(value)
    if value in ("True", "False"):
        return 1.0 if value == "True" else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _bool(value):
    """True / False from a bool or its CSV spelling; None otherwise."""
    if isinstance(value, bool):
        return value
    return {"True": True, "False": False, "true": True, "false": False}.get(value)


def _blank(value) -> bool:
    return value is None or value == ""


def _show(value) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return "''" if value == "" else str(value)


def split_bar(bar: str) -> tuple:
    """'core_top4_min' -> ('core_top4', 'min'); 'valid' -> ('valid', 'valid')."""
    if bar == "valid":
        return "valid", "valid"
    for op in OPS:
        if bar.endswith("_" + op):
            return bar[: -len(op) - 1], op
    raise ValueError(f"bar {bar!r} must end in one of {['_' + o for o in OPS]}")


# ------------------------------------------------------------------ one bar, one repeat
def valid_problems(row: dict) -> list:
    """Why a run does not measure the pipeline as a shopper meets it ([] = valid). A run
    from before 2026-12-01 has no p2_llm_calls: that part is not checked."""
    problems = []
    if row.get("fell_back"):
        problems.append(f"fell_back={row['fell_back']}")
    if row.get("partial"):
        problems.append(f"partial={row['partial']}")
    if _bool(row.get("no_match")) is True:
        problems.append("no_match")
    if _bool(row.get("rerank_succeeded")) is not True:
        problems.append(f"rerank_succeeded={_show(row.get('rerank_succeeded'))}")
    if _bool(row.get("bundle_ok")) is not True:
        problems.append(f"routing {row.get('bundle_type') or 'flat'} "
                        f"(expected {row.get('bundle_expected') or '?'})")
    if (_num(row.get("memo_hits")) or 0) != 0:
        problems.append(f"memo_hits={row.get('memo_hits')}")
    p2 = row.get("p2_llm_calls")
    if not _blank(p2) and _num(p2) != 0:
        problems.append(f"p2_llm_calls={p2}")
    return problems


def check_value(op: str, want, value) -> str:
    """PASS / FAIL / SKIP for one value against one bar."""
    if value is None or (value == "" and not (op == "eq" and want == "")):
        return "SKIP"
    if op == "eq":
        if isinstance(want, bool):
            ok = _bool(value) is want
        elif isinstance(want, (int, float)):
            ok = _num(value) is not None and _num(value) == float(want)
        else:
            ok = str(value) == str(want)
    elif op == "in":
        ok = str(value) in {str(w) for w in want}
    else:
        number = _num(value)
        if number is None:
            return "FAIL"
        if op == "min":
            ok = number >= float(want) - 1e-9
        elif op == "max":
            ok = number <= float(want) + 1e-9
        else:   # range [lo, hi], inclusive
            ok = float(want[0]) - 1e-9 <= number <= float(want[1]) + 1e-9
    return "PASS" if ok else "FAIL"


def check_bar(bar: str, want, rows: list) -> dict:
    """One bar over every repeat, worst of N: FAIL if any repeat fails, SKIP only if every
    repeat skips, else PASS."""
    column, op = split_bar(bar)
    per, values = [], []
    for row in rows:
        if op == "valid":
            problems = valid_problems(row)
            per.append("PASS" if not problems else "FAIL")
            values.append("ok" if not problems else "; ".join(problems))
        else:
            value = row.get(column)
            per.append(check_value(op, want, value))
            values.append(value)
    status = "FAIL" if "FAIL" in per else "SKIP" if all(s == "SKIP" for s in per) else "PASS"
    out = {"bar": bar, "want": want, "status": status, "values": values}
    if status == "FAIL" and column in ("n_meals", "meals_shared", "meals_empty"):
        knobs = sorted({str(r.get("meal_plans")) for r in rows if not _blank(r.get("meal_plans"))})
        if knobs and knobs != ["True"]:
            out["note"] = f"MEAL_PLANS_ENABLED={','.join(knobs)}"
    return out


# ------------------------------------------------------------------ the report
def load_meta(path=None) -> list:
    """The bars, in bank order."""
    with open(path or META_JSON, encoding="utf-8") as f:
        return json.load(f)


def _scored_rows(rows) -> tuple:
    """(rows the bars read, arms ignored): the 'on' arm when a run has one (the App runs
    TYPE_AWARE_RANKING on), else every row (a one-arm 'head' run)."""
    arms = sorted({str(r.get("arm") or "") for r in rows})
    if "on" in arms and len(arms) > 1:
        return [r for r in rows if str(r.get("arm") or "") == "on"], [a for a in arms if a != "on"]
    return rows, []


def _repeat(row) -> float:
    return _num(row.get("repeat")) or 0.0


def _split(cell) -> list:
    return str(cell or "").split(TITLE_SEP) if not _blank(cell) else []


def info_value(column: str, row: dict):
    """An info column's value for one repeat; print_titles_top24 is derived here."""
    if column == "print_titles_top24":
        return [t for t in _split(row.get("titles_top24")) if t and PRINT_RE.search(t)][:8]
    return row.get(column)


def eyeball_cards(row: dict) -> list:
    """[(title, image URL or '')] of one repeat's pages 1-2 (titles_top24, images_top24)."""
    titles = _split(row.get("titles_top24"))
    images = _split(row.get("images_top24"))
    images += [""] * (len(titles) - len(images))
    return [(t, i if SAFE_IMG_RE.fullmatch(i or "") else "") for t, i in zip(titles, images)]


def run_config(rows) -> dict:
    """The run's own settings (RUN_KEYS) from its rows: one value, or every value seen
    joined by ', ' when the repeats disagree. A key no row carries is left out."""
    out = {}
    for key in RUN_KEYS:
        seen = []
        for row in rows:
            value = row.get(key)
            if not _blank(value) and str(value) not in seen:
                seen.append(str(value))
        if seen:
            out[key] = ", ".join(seen)
    return out


def score(rows, meta=None) -> dict:
    """The report for one run of the bank: `rows` are eval_page_types rows (run()'s
    return value, or its CSV read with csv.DictReader)."""
    meta = load_meta() if meta is None else meta
    rows, ignored = _scored_rows(list(rows))
    known_queries = {m["query"] for m in meta}
    report = {"rows": len(rows), "arms_ignored": ignored, "run_config": run_config(rows),
              "unmatched_queries": sorted({str(r.get("query")) for r in rows
                                           if r.get("query") not in known_queries}),
              "items": []}
    for m in meta:
        mine = sorted((r for r in rows if r.get("query") == m["query"]), key=_repeat)
        item = {"id": m["id"], "query": m["query"], "group": m.get("group", ""),
                "known_risk": bool(m.get("known_risk")),
                "known_bars": dict(m.get("known_bars") or {}), "repeats": len(mine),
                "bars": [], "info": {}, "keyword_bars": m.get("keyword") or {}}
        if not mine:
            item["bars"].append({"bar": "rows", "want": ">= 1", "status": "FAIL",
                                 "values": ["no row for this query in the run"]})
        else:
            for bar, want in m.get("pass", {}).items():
                item["bars"].append(check_bar(bar, want, mine))
            for column in m.get("info", []):
                item["info"][column] = [info_value(column, r) for r in mine]
            if m.get("eyeball"):
                item["eyeball"] = [{"repeat": r.get("repeat"), "cards": eyeball_cards(r)}
                                   for r in mine]
        report["items"].append(item)
    return report


def _keyword_item(keyword, qid):
    if not isinstance(keyword, dict) or keyword.get("error"):
        return None
    return (keyword.get("items") or {}).get(qid)


def known_spec(item: dict, bar_name: str):
    """The row's known residual for one bar as {"reason", "within"?, "match"?}, else None.
    `valid` is never one: a fallback or a page-2 LLM call is never an accepted residual."""
    spec = (item.get("known_bars") or {}).get(bar_name)
    if bar_name == "valid" or not spec:
        return None
    return {"reason": spec} if isinstance(spec, str) else dict(spec)


def known_reason(item: dict, bar: dict, kw_values=None):
    """Why a FAILing bar is a known residual, else None: the row lists the bar under
    `known_bars`, every repeat still meets its `within` value, and (keyword repeat bars)
    every repeated pair's two titles match its `match` regex (kw_values: the keyword
    check's values for the row)."""
    if bar.get("status") != "FAIL":
        return None
    spec = known_spec(item, bar["bar"])
    if spec is None:
        return None
    reason = str(spec.get("reason") or "known residual")
    if "within" in spec:
        op = split_bar(bar["bar"])[1]
        if any(check_value(op, spec["within"], v) == "FAIL" for v in bar["values"]):
            return None
        reason += f"; tolerated up to {json.dumps(spec['within'])}"
    if spec.get("match"):
        pairs = (kw_values or {}).get("kw_dup_pairs")
        rx = re.compile(spec["match"], re.IGNORECASE)
        if not isinstance(pairs, list) or not pairs or not all(
                isinstance(p, (list, tuple)) and len(p) == 2
                and all(rx.search(str(t)) for t in p) for p in pairs):
            return None
    return reason


def _row_bars(item: dict, keyword=None) -> tuple:
    """(every bar of the row, AI-search ones first, then keyword; the keyword values)."""
    kw = _keyword_item(keyword, item["id"])
    return item["bars"] + (kw["bars"] if kw else []), (kw["values"] if kw else None)


def row_status(item: dict, keyword=None) -> tuple:
    """(PASS | FAIL | KNOWN, SKIP count) of one bank row, its keyword bars included: FAIL
    when a bar fails that is not a known residual (known_reason), KNOWN when every
    failing bar is one."""
    bars, kw_values = _row_bars(item, keyword)
    skips = sum(b["status"] == "SKIP" for b in bars)
    failing = [b for b in bars if b["status"] == "FAIL"]
    if any(known_reason(item, b, kw_values) is None for b in failing):
        return "FAIL", skips
    return ("KNOWN" if failing else "PASS"), skips


def verdict(report: dict, keyword=None) -> dict:
    """NOT READY when a bar FAILs that is not a known residual (keyword bars included when
    the keyword check ran); else INCOMPLETE when a row's keyword bars were not checked (no
    keyword check, or it raised); else READY. {"ready", "state", "fail": [ids], "known":
    [ids], "skip": n bars, "keyword_checked", "unchecked": [ids], "line"}."""
    fail, known, unchecked, skip = [], [], [], 0
    for item in report["items"]:
        status, skips = row_status(item, keyword)
        skip += skips
        if status == "FAIL":
            fail.append(item["id"])
        elif status == "KNOWN":
            known.append(item["id"])
        if item["keyword_bars"] and _keyword_item(keyword, item["id"]) is None:
            unchecked.append(item["id"])
    error = keyword.get("error") if isinstance(keyword, dict) else None
    if keyword is None or error:
        note = "keyword search NOT checked" + (f" ({error})" if error else "")
    elif unchecked:
        note = f"keyword search NOT checked for {', '.join(unchecked)}"
    else:
        note = ""
    state = "NOT READY" if fail else "INCOMPLETE" if unchecked else "READY"
    counts = (f"{len(fail)} FAIL{': ' + ', '.join(fail) if fail else ''}; {len(known)} KNOWN"
              f"{': ' + ', '.join(known) if known else ''}; {skip} SKIP"
              + (f"; {note}" if note else ""))
    return {"ready": state == "READY", "state": state, "fail": fail, "known": known,
            "skip": skip, "keyword_checked": not unchecked, "unchecked": unchecked,
            "line": f"VERDICT: {state} ({counts})"}


def _bar_line(bar: dict, item: dict, kw_values=None) -> str:
    want = json.dumps(bar["want"]) if not isinstance(bar["want"], str) else repr(bar["want"])
    values = ", ".join(_show(v) for v in bar["values"])
    note = f"  ({bar['note']})" if bar.get("note") else ""
    status = bar["status"]
    reason = known_reason(item, bar, kw_values)
    if reason:
        status, note = "KNOWN", note + f"  (known: {reason})"
    elif status == "FAIL" and known_spec(item, bar["bar"]):
        note += "  (beyond its known residual)"
    return f"      {status:5s} {bar['bar']} {want}: [{values}]{note}"


def config_mismatches(run: dict, parity: dict) -> list:
    """[(key, the run's value, this process's value)] where a scored run's settings
    (run_config) differ from the parity block's: the parity block and the keyword check
    describe THIS process, not the run that wrote a CSV."""
    out = []
    for key, value in (run or {}).items():
        if key in _RUN_NOT_COMPARED or key not in (parity or {}):
            continue
        here = parity[key]
        if value != _show(here) and value != str(here):
            out.append((key, value, here))
    return out


def render(report: dict, keyword=None, parity=None) -> str:
    """The report as text; the last line is the verdict."""
    out = [f"pre-call review check: {report['rows']} scored rows"]
    if report["arms_ignored"]:
        out.append(f"  (arm 'on' scored; ignored: {', '.join(report['arms_ignored'])})")
    if report["unmatched_queries"]:
        out.append(f"  !! {len(report['unmatched_queries'])} queries are not in the meta "
                   "(another bank?): ignored")
    run = report.get("run_config") or {}
    if run:
        out.append("\nrun config (from the scored rows):")
        out.extend(f"  {k:28s} = {v}" for k, v in run.items())
    if parity:
        out.append("\nconfig parity (this process; set beside the App's 'Effective config:' "
                   "line; llm_memo and the spelling of llm_base_url are expected to differ):")
        out.extend(f"  {k:28s} = {_show(v)}" for k, v in parity.items())
        for key, value, here in config_mismatches(run, parity):
            out.append(f"  !! {key}: the scored run had {value}, this process has "
                       f"{_show(here)} (the parity block and the keyword check describe "
                       "this process, not that run)")
    if isinstance(keyword, dict) and keyword.get("error"):
        out.append(f"\nkeyword search NOT checked: {keyword['error']}")
    elif keyword is not None:
        knobs = keyword.get("knobs") or {}
        out.append("\nkeyword search: " + " ".join(f"{k}={_show(v)}" for k, v in knobs.items())
                   + (f" (engine built in {keyword['build_s']:.0f} s)"
                      if keyword.get("build_s") else ""))
    for item in report["items"]:
        kw = _keyword_item(keyword, item["id"])
        kw_values = kw["values"] if kw else None
        status, skips = row_status(item, keyword)
        out.append(f"\n{item['id']:5s} {status:5s} {item['repeats']} repeat(s)"
                   + (f", {skips} SKIP" if skips else "")
                   + ("  [known risk]" if item["known_risk"] else "")
                   + f"  {item['query'][:70]}")
        out.extend(_bar_line(b, item, kw_values) for b in item["bars"])
        for column, values in item["info"].items():
            out.append(f"      info  {column}: " + " | ".join(
                json.dumps(v, ensure_ascii=False) if isinstance(v, list) else _show(v)
                for v in values))
        if item.get("eyeball"):
            out.append("      eyeball: every card of pages 1-2 needs a look at its picture "
                       "(precall() shows the strip; --eyeball FILE writes it)")
        if kw:
            v = kw["values"]
            out.append(f"      keyword: {v.get('kw_cards_top24')} cards on pages 1-2 of "
                       f"{v.get('kw_total_results')} ({v.get('kw_num_matched')} matching rows); "
                       f"top family {v.get('kw_head_repeat_key')!r}")
            out.extend(_bar_line(b, item, kw_values) for b in kw["bars"])
            for dup in v.get("kw_dups") or []:
                out.append(f"      kw dup: {dup}")
        elif item["keyword_bars"] and keyword is not None:
            out.append("      keyword: not checked for this row")
    out.append("\n" + verdict(report, keyword)["line"])
    return "\n".join(out)


def eyeball_html(report: dict) -> str:
    """The eyeball strip: each `eyeball` row's cards of pages 1-2 (every repeat) as
    pictures with their titles, for a print only the image shows (F7, the Nov 26 call).
    '' when no row has cards. Catalog text and URLs are escaped (html.escape, quote=True);
    an image is shown only from an https URL with no quote, space or control character
    (SAFE_IMG_RE). No script, no colour: layout only."""
    parts = []
    for item in report.get("items") or []:
        for rep in item.get("eyeball") or []:
            cards = rep.get("cards") or []
            if not cards:
                continue
            parts.append(f"<h4>{html.escape(str(item['id']), quote=True)} repeat "
                         f"{html.escape(str(rep.get('repeat')), quote=True)}: "
                         f"{html.escape(str(item['query']), quote=True)}</h4>")
            cells = []
            for pos, (title, image) in enumerate(cards, 1):
                img = (f'<img src="{html.escape(image, quote=True)}" alt="" '
                       'style="width:100%;height:150px;object-fit:contain">'
                       if image and SAFE_IMG_RE.fullmatch(image) else "<div>(no image)</div>")
                cells.append(f'<div style="width:150px;font-size:11px">{img}'
                             f"<div>#{pos} {html.escape(title, quote=True)}</div></div>")
            parts.append('<div style="display:flex;flex-wrap:wrap;gap:8px">'
                         + "".join(cells) + "</div>")
    return "\n".join(parts)


# ------------------------------------------------------------------ app-side checks
# Both go through eval/eval_page_types.py, the harness that owns every app.main call of the
# check (its run() turns the LLM memo off before any LLM call); neither makes an LLM call.
def parity() -> dict:
    """This process's effective config (eval_page_types.effective_config: app.main's
    "Effective config:" dict, the meals knob, RERANK_INPUT_K as the reranker imported it),
    the keys worth setting beside the App's start-up line. 0 LLM."""
    from eval import eval_page_types as ept

    eff = ept.effective_config()
    out = {k: eff.get(k, "absent") for k in PARITY_KEYS}
    for k, v in eff.items():   # the meals knob, under whatever key the config gives it
        if k.startswith("meal"):
            out[k] = v
    out["rerank_input_k (reranker)"] = eff.get("rerank_input_k (reranker)", "absent")
    return out


def keyword_check(meta=None, engine=None, page_size: int = PAGE, sponsored: bool = True) -> dict:
    """/keyword_search on every row with keyword bars, pages 1 and 2 at `page_size` cards,
    as the API serves it (KEYWORD_DEDUP and KEYWORD_FAMILY_CAP as cfg has them; sponsored
    on, the Keyword page's default). 0 LLM. The engine: `engine` if given, else the API's
    own, else one built on the loaded catalog as the API's start-up builds it (BM25 and
    the product groups, ~50-60 s on the laptop) and kept for the next check
    (eval_page_types.keyword_search_fn)."""
    from eval import eval_page_types as ept

    meta = load_meta() if meta is None else meta
    out = {"knobs": {**ept.keyword_knobs(), "sponsored": sponsored, "page_size": page_size},
           "build_s": None, "items": {}}
    with ept.keyword_search_fn(engine) as (fetch, build_s):
        out["build_s"] = build_s
        for m in meta:
            bars = m.get("keyword")
            if not bars:
                continue
            pages = [fetch(m["query"], page, page_size, sponsored) for page in (1, 2)]
            cards = (list(pages[0].get("results") or [])[:page_size]
                     + list(pages[1].get("results") or [])[:page_size])
            titles = [" ".join(str(r.get("Product_title") or "").split()) for r in cards]
            n_head, key = ept.head_repeat(titles[:page_size])
            dups = ept.duplicate_cards(cards)
            values = {
                "kw_dup_exact_top24": len(dups),
                "kw_head_repeat_top12": n_head,
                "kw_head_repeat_key": key,
                "kw_num_matched": pages[0].get("num_matched"),
                "kw_total_results": pages[0].get("total_results"),
                "kw_cards_top24": len(cards),
                "kw_dups": [f"#{pos} repeats #{first} by {how}: {titles[pos - 1][:60]!r}"
                            for pos, first, how in dups],
                # (the earlier card's title, the repeating card's): a known residual's
                # `match` reads both
                "kw_dup_pairs": [[titles[first - 1], titles[pos - 1]]
                                 for pos, first, _ in dups],
            }
            out["items"][m["id"]] = {"query": m["query"], "values": values,
                                     "bars": [check_bar(b, w, [values])
                                              for b, w in bars.items()]}
    return out


def app_checks(meta=None) -> tuple:
    """(keyword, parity) = keyword_check(meta) and parity(), each guarded: neither raises
    (it would lose the verdict after the LLM spend). A failure is {"error": <exception
    type>} -- the type only, never its message -- and the verdict reads INCOMPLETE (keyword)
    or the parity block names the error."""
    try:
        keyword = keyword_check(meta)
    except Exception as e:  # noqa: BLE001 -- reported in the verdict, never raised
        keyword = {"error": type(e).__name__, "knobs": {}, "build_s": None, "items": {}}
    try:
        config = parity()
    except Exception as e:  # noqa: BLE001
        config = {"error": type(e).__name__}
    return keyword, config


# ------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("csv", nargs="?", help="a page_types_*.csv of data/review_queries.json")
    ap.add_argument("--run", action="store_true",
                    help="run eval_page_types on the bank in-process first (memo off; "
                         "REAL LLM calls) and score that run")
    ap.add_argument("--repeats", type=int, default=2, help="with --run (default 2)")
    ap.add_argument("--no-rerank", action="store_true", help="with --run: rerank off "
                    "(every row then fails `valid`: a debugging aid only)")
    ap.add_argument("--keyword", action="store_true",
                    help="kept for the 2026-12-01 two-command form: the keyword check and "
                         "the parity block now run by default")
    ap.add_argument("--no-keyword", action="store_true",
                    help="skip the keyword check and the parity block (the verdict then "
                         "reads INCOMPLETE)")
    ap.add_argument("--queries", default=None, help=f"the bank (default {BANK_JSON.name})")
    ap.add_argument("--meta", default=None, help=f"the bars (default {META_JSON.name})")
    ap.add_argument("--json", default=None, help="also write the report here")
    ap.add_argument("--eyeball", default=None,
                    help="also write the eyeball strip (an HTML file: the eyeball rows' "
                         "cards with their pictures) here")
    args = ap.parse_args(argv)
    if bool(args.csv) == bool(args.run):
        ap.error("give a CSV to score, or --run (not both)")
    if args.repeats < 1:
        ap.error("--repeats must be >= 1")
    if args.keyword and args.no_keyword:
        ap.error("--keyword and --no-keyword contradict each other")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001 -- a non-reconfigurable stream prints as it can
        pass
    meta = load_meta(args.meta)
    if args.run:
        import logging

        logging.basicConfig(level=logging.WARNING)   # before app.main sets INFO
        logging.getLogger("httpx").setLevel(logging.WARNING)
        from eval import eval_page_types as ept

        _, rows = ept.run(mode="on", repeats=args.repeats, rerank=not args.no_rerank,
                          queries=args.queries or str(BANK_JSON))
    else:
        with open(args.csv, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    report = score(rows, meta)
    keyword, config = (None, None) if args.no_keyword else app_checks(meta)
    print(render(report, keyword=keyword, parity=config))
    result = verdict(report, keyword)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(json.dumps({"report": report, "keyword": keyword, "parity": config,
                                "verdict": result}, indent=1, default=str) + "\n")
    if args.eyeball:
        strip = eyeball_html(report)
        with open(args.eyeball, "w", encoding="utf-8") as f:
            f.write("<!doctype html><meta charset=\"utf-8\"><title>Eyeball strip</title>\n"
                    + (strip or "<p>No eyeball row has cards in this run.</p>") + "\n")
    return EXIT[result["state"]]


if __name__ == "__main__":
    sys.exit(main())
