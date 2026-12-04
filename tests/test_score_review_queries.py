"""Offline tests for the pre-call review check (2026-12-01): data/review_queries.json, its
bars in data/review_queries_meta.json, eval/score_review_queries.py and
databricks/10_page_eval.py's precall(). No LLM, no catalog load, no network: synthetic
eval rows, a tiny real keyword engine, app.main's own log functions on hand-built rows.

Runs under pytest or plainly: `python tests/test_score_review_queries.py`.
"""

import contextlib
import csv
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.config as cfg  # noqa: E402
from eval import eval_page_types as ept  # noqa: E402
from eval import score_review_queries as srq  # noqa: E402

BANK = ROOT / "data" / "review_queries.json"
IDS = ["F5", "F7", "G1", "G5", "E2", "E6", "M1", "M2", "M3", "X-F7", "X-E2"]
# eval_page_types.device_gate's values: a device_gate_in bar may name only these
GATE_VALUES = {"none", "n/a", "off", "acted:normal", "acted:drifted",
               "dropped:minority_pool", "dropped:no_core_rows", "nolog", "nocapture"}


@contextlib.contextmanager
def patched(obj, **values):
    old = {k: getattr(obj, k) for k in values}
    for k, v in values.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def _bank():
    with open(BANK, encoding="utf-8") as f:
        return json.load(f)


def _meta():
    return {m["id"]: m for m in srq.load_meta()}


def _passing(m, repeat=1) -> dict:
    """A run row meeting every bar of meta entry `m` exactly at its edge."""
    row = {"arm": "on", "repeat": repeat, "query": m["query"], "fell_back": "", "partial": "",
           "no_match": False, "rerank_succeeded": True, "bundle_ok": True, "bundle_type": "",
           "memo_hits": 0, "p2_llm_calls": 0, "meal_plans": True}
    for bar, want in m["pass"].items():
        column, op = srq.split_bar(bar)
        if op != "valid":
            row[column] = want[0] if op in ("in", "range") else want
    return row


def _rows(repeats=2) -> list:
    return [_passing(m, r) for m in srq.load_meta() for r in range(1, repeats + 1)]


def _kw_pass() -> dict:
    """A keyword check where every row with keyword bars meets them."""
    items = {}
    for m in srq.load_meta():
        if m.get("keyword"):
            values = {"kw_dup_exact_top24": 0, "kw_head_repeat_top12": 1, "kw_dups": [],
                      "kw_dup_pairs": []}
            items[m["id"]] = {"query": m["query"], "values": values,
                              "bars": [srq.check_bar(b, w, [values])
                                       for b, w in m["keyword"].items()]}
    return {"knobs": {"KEYWORD_DEDUP": True}, "build_s": None, "items": items}


def _kw_with(qid, dups) -> dict:
    """_kw_pass() with row `qid`'s keyword repeats set to `dups` [(first, repeat) titles]."""
    keyword = _kw_pass()
    m = _meta()[qid]
    values = {"kw_dup_exact_top24": len(dups), "kw_head_repeat_top12": 1,
              "kw_dups": [f"#{i + 2} repeats #{i + 1} by image: {b!r}" for i, (_, b)
                          in enumerate(dups)],
              "kw_dup_pairs": [list(p) for p in dups]}
    keyword["items"][qid] = {"query": m["query"], "values": values,
                             "bars": [srq.check_bar(b, w, [values])
                                      for b, w in m["keyword"].items()]}
    return keyword


def _status(report, qid, keyword=None) -> str:
    return srq.row_status(next(i for i in report["items"] if i["id"] == qid), keyword)[0]


# ------------------------------------------------------------------ the bank
def test_bank_loads_through_eval_page_types_and_matches_its_bars():
    specs = ept.load_queries("data/review_queries.json")
    meta = srq.load_meta()
    assert len(specs) == len(meta) == 11 and len({s.query for s in specs}) == 11
    assert [s.query for s in specs] == [m["query"] for m in meta]
    assert [m["id"] for m in meta] == IDS
    for entry, m in zip(_bank(), meta):
        # each _context opens with its id, as in the complex bank
        assert entry["_context"].split(":", 1)[0] == m["id"], m["id"]
        assert entry["group"] == m["group"], m["id"]
        assert m["pass"].get("valid") is True, m["id"]
        assert bool(m.get("keyword")) == (m["group"] != "guard"), m["id"]
    assert [m["id"] for m in meta if m["known_risk"]] == ["M3"]
    # a known_risk row names the bars its residual covers; F7 alone needs the picture look
    assert all(m.get("known_bars") for m in meta if m["known_risk"])
    assert [m["id"] for m in meta if m.get("eyeball")] == ["F7"]
    assert [s.group for s in specs].count("review") == 6
    # the bank must stay loadable by check_determinism --queries (objects with a query key)
    assert all(isinstance(e.get("query"), str) for e in _bank())


def test_every_bar_reads_a_column_the_eval_writes():
    for m in srq.load_meta():
        for bar, want in m["pass"].items():
            column, op = srq.split_bar(bar)
            assert op == "valid" or column in ept.COLUMNS, (m["id"], bar)
            if column == "device_gate":
                assert set(want) <= GATE_VALUES, (m["id"], want)
            if op == "range":
                assert len(want) == 2 and want[0] <= want[1], (m["id"], bar)
        for bar in m.get("keyword", {}):
            assert srq.split_bar(bar)[0] in srq.KEYWORD_COLUMNS, (m["id"], bar)
        for column in m.get("info", []):
            assert column in ept.COLUMNS or column in srq.DERIVED_INFO, (m["id"], column)
        for bar, spec in m.get("known_bars", {}).items():
            assert bar in m["pass"] or bar in m.get("keyword", {}), (m["id"], bar)
            # never `valid`, never a row's own repeat bars: a fallback, a page-2 LLM call
            # or a repeated card is no accepted residual (kw: only with `within` + `match`)
            assert bar not in ("valid", "dup_exact_top24_max", "head_repeat_top12_max"), bar
            spec = {"reason": spec} if isinstance(spec, str) else spec
            assert set(spec) <= {"reason", "within", "match"}, (m["id"], spec)
            assert isinstance(spec["reason"], str) and len(spec["reason"]) > 20, (m["id"], bar)
            if bar.startswith("kw_dup"):
                assert "within" in spec and spec.get("match"), (m["id"], bar)
            elif "match" in spec:
                raise AssertionError(f"{m['id']} {bar}: match reads keyword repeats only")
            if "within" in spec:
                op = srq.split_bar(bar)[1]
                want = m["pass"].get(bar, m.get("keyword", {}).get(bar))
                assert srq.check_value(op, spec["within"], want) == "PASS", (m["id"], bar)
    meta = _meta()
    assert {m["id"] for m in meta.values() if m.get("known_bars")} == {"E6", "M1", "M3"}
    assert set(meta["M3"]["known_bars"]) == {"context_fit_top4_min", "context_fit_top12_min",
                                             "vertical_top12_min"}
    assert meta["M1"]["pass"]["core_top12_min"] == 0.75
    for qid in ("G1", "G5"):   # a meal plan is served whole: its rulers read every slot
        bars = meta[qid]["pass"]
        assert bars["items_bad_top24_max"] == 0 and bars["meals_empty_max"] == 0, qid
        assert bars["vertical_top24_min"] == 0.9 and "items_bad_max" not in bars, qid
    assert meta["E2"]["pass"]["device_gate_in"] == ["acted:normal", "acted:drifted"]
    assert meta["M1"]["pass"]["device_gate_in"] == ["acted:normal", "acted:drifted"]
    assert meta["X-E2"]["pass"]["device_gate_in"] == ["none", "dropped:minority_pool",
                                                      "dropped:no_core_rows"]
    assert meta["G1"]["pass"]["n_meals_range"] == [2, 3]
    assert (meta["G5"]["pass"]["n_meals_range"], meta["G5"]["pass"]["meals_shared_min"]) == \
        ([3, 3], 1)
    for bad in ("core_top4", "core_top4_mean", "x_between"):
        try:
            srq.split_bar(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bar {bad!r}")


def test_the_app_reads_each_query_as_the_bank_says():
    """What each row checks rests on these readings (measured 2026-12-01): the regex
    routes G1 / G5 to the recipe prompt, F7 names two exclusions, E2 and X-E2 read as
    device asks (X-E2's pool must then drop it), the guard reads nothing excluded."""
    from app import device_role, exclusions
    from app.product_type import requested_types
    from app.translator import detect_bundle_type

    q = {m["id"]: m["query"] for m in srq.load_meta()}
    assert detect_bundle_type(q["G1"]) == detect_bundle_type(q["G5"]) == "recipe"
    for qid in ("F5", "F7", "E2", "E6", "M1", "M2", "M3", "X-F7", "X-E2"):
        assert detect_bundle_type(q[qid]) is None, qid
    assert exclusions.requested(q["F7"]) == {"floral", "mini"}
    assert not exclusions.requested(q["X-F7"])
    assert device_role.requested_device(q["E2"]).family == "phone"
    assert device_role.requested_device(q["X-E2"]).family == "tablet"
    gift = device_role.requested_device(q["M1"])
    assert gift.family == "watch" and gift.gift
    assert requested_types(q["F7"]) == requested_types(q["M2"]) == {"apparel"}
    specs = {s.query: s for s in ept.load_queries("data/review_queries.json")}
    f7, e2, e6 = specs[q["F7"]], specs[q["E2"]], specs[q["E6"]]
    # F7's ruler reads what app/exclusions.py drops for {floral, mini}, independently
    # written: a flower-girl dress is no floral print to either
    assert f7.none_re is None and f7.any_re is None
    from app.exclusions import matches
    for title, bad in (("Women's Floral Midi Dress", True), ("Bodycon Mini Dress", True),
                       ("Daisy Sundress", True),
                       ("Botanical Leaf Maxi Dress", True), ("Micro Pleated Dress", True),
                       ("Minimalist Linen Midi Dress", False),
                       ("Flower Girl Dress Lace Tulle", False),
                       ("Solid Knee Length Midi Dress", False)):
        assert bool(f7.bad_re.search(title)) is bad, title
        row = {"Product_title": title, "bsns_vrtcl_name": "Fashion"}
        assert matches(row, frozenset({"floral", "mini"})) is bad, title
    # stricter where the exclusions table has a gap: a hyphenated rose print is still a
    # floral the shopper sees (exclusions' 'rose prints?' needs a space)
    assert f7.bad_re.search("Rose-Print Wrap Dress")
    assert e2.bad_re.search("Kastar NB-7L Battery Pack for Canon PowerShot")
    assert not e2.bad_re.search("Motorola Moto G Power Unlocked Smartphone 48MP Camera")
    assert e6.good_re.search("Kasa Smart Plug HS103P2") and e6.bad_re.search("USB Hub 4 Port")
    # 'smart', lighting / Wi-Fi words only, then the device noun: a smart bulb, never a
    # smart TV or a network switch
    for title, good in (("GE CYNC Smart LED Color Bulb", True), ("ZOOZ Z-Wave Plus Dimmer", True),
                        ("MOES Smart Wake Up Light", True), ("Kasa Smart Wi-Fi Plug Mini", True),
                        ("Samsung UN48H5500 48-Inch 1080p 60Hz Smart LED TV", False),
                        ("Linksys LGS308P 8-Port Gigabit Ethernet Smart Managed Switch", False),
                        ("Fintie Keyboard Case - Smart Slim Shell Light", False),
                        ("Smart Watch for Men", False)):
        assert bool(e6.good_re.search(title)) is good, title
    assert e6.bad_re.search("Power Supply for Smartparts SP15MWA Digital Frame AC Adapter")


# ------------------------------------------------------------------ the scorer
def test_all_bars_met_is_ready_and_worst_of_n_fails_a_row():
    report = srq.score(_rows())
    v = srq.verdict(report, _kw_pass())
    assert v["ready"] and v["state"] == "READY" and v["fail"] == [] and v["skip"] == 0, v
    assert v["line"].startswith("VERDICT: READY") and "NOT checked" not in v["line"]
    rows = _rows()
    bad = next(r for r in rows if r["query"] == _meta()["E2"]["query"] and r["repeat"] == 2)
    bad["core_top4"] = 0.5          # repeat 1 still passes: worst of N fails the bar
    report = srq.score(rows)
    bar = next(b for i in report["items"] if i["id"] == "E2" for b in i["bars"]
               if b["bar"] == "core_top4_min")
    assert bar["status"] == "FAIL" and bar["values"] == [0.75, 0.5], bar
    v = srq.verdict(report, _kw_pass())
    assert not v["ready"] and v["fail"] == ["E2"] and v["line"].startswith("VERDICT: NOT READY")


def test_e2_page_two_must_hold_the_phone():
    """E2's page-2 bar (2026-12-01): the local live run (gte-small, qwen3.8-27b) met every
    page-1 bar, yet after its 15th phone page 2 showed a tablet, a document camera, an IP
    camera and digital cameras -- core_top24 0.625 (items_bad_top24, the info column, saw 2
    of them). That run now FAILs; a page 2 the catalog fill keeps on phones passes; a CSV
    written before the column (blank) is SKIP, not FAIL."""
    m = _meta()["E2"]
    assert m["pass"]["core_top24_min"] == 0.75 and "items_bad_top24" in m["info"]

    def scored(value):
        rows = _rows()
        for r in rows:
            if r["query"] == m["query"]:
                r["core_top24"] = value
        report = srq.score(rows)
        bar = next(b for i in report["items"] if i["id"] == "E2" for b in i["bars"]
                   if b["bar"] == "core_top24_min")
        return report, bar

    live, bar = scored(0.625)
    assert bar["status"] == "FAIL" and _status(live, "E2") == "FAIL", bar
    assert srq.verdict(live, _kw_pass())["fail"] == ["E2"]
    filled, bar = scored(1.0)
    assert bar["status"] == "PASS" and srq.verdict(filled, _kw_pass())["ready"]
    old, bar = scored("")
    assert bar["status"] == "SKIP" and _status(old, "E2") == "PASS", bar


def test_an_unchecked_keyword_side_is_incomplete_never_ready():
    """Keyword repeats were a Nov 26 complaint: a verdict that skipped them is INCOMPLETE
    (exit 3), whether nobody ran the check, it raised, or it missed a row; a FAIL still
    reads NOT READY."""
    report = srq.score(_rows(1))
    for keyword, note in ((None, "keyword search NOT checked)"),
                          ({"error": "MemoryError", "items": {}},
                           "keyword search NOT checked (MemoryError))")):
        v = srq.verdict(report, keyword)
        assert v["state"] == "INCOMPLETE" and not v["ready"] and not v["keyword_checked"], v
        assert v["line"].startswith("VERDICT: INCOMPLETE") and v["line"].endswith(note), v
        assert len(v["unchecked"]) == 9, v                    # every row but the guards
    partial = _kw_pass()
    del partial["items"]["E6"]
    v = srq.verdict(report, partial)
    assert v["state"] == "INCOMPLETE" and v["unchecked"] == ["E6"], v
    assert "keyword search NOT checked for E6" in v["line"]
    assert "keyword: not checked for this row" in srq.render(report, keyword=partial)
    text = srq.render(report, keyword={"error": "MemoryError", "items": {}})
    assert "keyword search NOT checked: MemoryError" in text
    rows = _rows(1)
    rows[0]["dup_exact_top24"] = 2
    assert srq.verdict(srq.score(rows), None)["state"] == "NOT READY"
    assert srq.EXIT == {"READY": 0, "NOT READY": 1, "INCOMPLETE": 3}


def test_valid_fails_on_every_notice_and_on_page_two_calls():
    m = _meta()["F5"]
    for change, problem in (({"fell_back": "rerank"}, "fell_back=rerank"),
                            ({"partial": "translate:partial"}, "partial="),
                            ({"no_match": "True"}, "no_match"),
                            ({"rerank_succeeded": False}, "rerank_succeeded=False"),
                            ({"bundle_ok": "False", "bundle_type": "setup"}, "routing setup"),
                            ({"memo_hits": 3}, "memo_hits=3"),
                            ({"p2_llm_calls": 2}, "p2_llm_calls=2"),
                            ({"p2_llm_calls": "error:HTTPException"}, "p2_llm_calls=error")):
        row = {**_passing(m), **change}
        bar = srq.check_bar("valid", True, [_passing(m, 1), row])
        assert bar["status"] == "FAIL" and problem in bar["values"][1], (change, bar)
    # a CSV from before 2026-12-01 has no p2_llm_calls: that part is not checked
    row = _passing(m)
    del row["p2_llm_calls"]
    assert srq.check_bar("valid", True, [row])["status"] == "PASS"


def test_blank_is_skip_except_where_blank_is_the_value():
    meta = _meta()
    rows = _rows(1)
    g5 = next(r for r in rows if r["query"] == meta["G5"]["query"])
    del g5["n_meals"]                         # a tree without the meals feature
    g5["meals_shared"] = g5["meals_empty"] = ""   # its CSV cells
    xf7 = next(r for r in rows if r["query"] == meta["X-F7"]["query"])
    assert xf7["excluded_rows"] == ""         # no exclusion acted: the PASS value
    report = srq.score(rows)
    bars = {b["bar"]: b["status"] for i in report["items"] if i["id"] == "G5" for b in i["bars"]}
    assert bars["n_meals_range"] == bars["meals_shared_min"] == bars["meals_empty_max"] \
        == "SKIP", bars
    assert _status(report, "X-F7") == "PASS"
    v = srq.verdict(report, _kw_pass())
    assert v["ready"] and v["skip"] == 3, v
    xf7["excluded_rows"] = "3/40"             # the guard's exclusion fired: a FAIL
    assert _status(srq.score(rows), "X-F7") == "FAIL"
    xf7["excluded_rows"] = "nocapture"        # the log lines were unreadable: no PASS
    assert _status(srq.score(rows), "X-F7") == "FAIL"
    # a meal plan of 0 meals FAILs, and says the knob was off; so does a named meal that
    # shows no product
    g5["n_meals"], g5["meal_plans"] = 0, False
    bar = srq.check_bar("n_meals_range", [3, 3], [g5])
    assert bar["status"] == "FAIL" and bar["note"] == "MEAL_PLANS_ENABLED=False", bar
    g5.update(n_meals=3, meals_empty=1, meals_shared=1, meal_plans=True)
    assert _status(srq.score(rows), "G5") == "FAIL"


def test_known_bars_tolerate_only_their_residual():
    """M3's residual is page quality (e12), so a fallback, a page-2 LLM call or a repeated
    card there still FAILs; M1's keyword residual is ONE WOCCI repeat, E6's one bad card."""
    meta = _meta()

    def run(qid, **change):
        rows = _rows(1)
        next(r for r in rows if r["query"] == meta[qid]["query"]).update(change)
        return srq.score(rows)

    for change in ({"context_fit_top4": 0.25}, {"context_fit_top12": 0.0},
                   {"vertical_top12": 0.5}):
        v = srq.verdict(run("M3", **change), _kw_pass())
        assert v["ready"] and v["known"] == ["M3"] and "1 KNOWN: M3" in v["line"], (change, v)
    for change in ({"fell_back": "translate;rerank"}, {"rerank_succeeded": False},
                   {"p2_llm_calls": 2}, {"dup_exact_top24": 4}, {"head_repeat_top12": 7},
                   {"context_fit_top4": 0.25, "fell_back": "rerank"}):
        v = srq.verdict(run("M3", **change), _kw_pass())
        assert not v["ready"] and v["fail"] == ["M3"], (change, v)
    report = srq.score(_rows(1))
    # M3's keyword bars are no residual of its rerank window
    assert srq.verdict(report, _kw_with("M3", [("A", "A")]))["fail"] == ["M3"]
    # M1: the WOCCI 20mm / 22mm pair is KNOWN; a second repeat, or another pair, FAILs
    wocci = ("WOCCI 20mm Watch Band, Premium Saddle Style Vintage Leather",
             "WOCCI 22mm Watch Band, Premium Saddle Style Vintage Leather")
    v = srq.verdict(report, _kw_with("M1", [wocci]))
    assert v["ready"] and v["known"] == ["M1"], v
    text = srq.render(report, keyword=_kw_with("M1", [wocci]))
    assert "KNOWN kw_dup_exact_top24_max 0: [1]  (known: WOCCI" in text, text
    assert "tolerated up to 1" in text
    for dups in ([wocci, wocci], [("Seiko 5 Automatic", "Seiko 5 Automatic Watch")],
                 [wocci, ("Timex Easy Reader", "Timex Easy Reader 35mm")]):
        v = srq.verdict(report, _kw_with("M1", dups))
        assert v["fail"] == ["M1"], (dups, v)
    assert "(beyond its known residual)" in srq.render(report,
                                                        keyword=_kw_with("M1", [wocci, wocci]))
    m1 = _kw_pass()
    m1["items"]["M1"]["bars"][1] = srq.check_bar("kw_head_repeat_top12_max", 3,
                                                 [{"kw_head_repeat_top12": 5}])
    assert srq.verdict(report, m1)["fail"] == ["M1"]
    assert srq.verdict(run("M1", first_core=3), _kw_pass())["fail"] == ["M1"]
    # E6: one plain power supply on page 1 is KNOWN (RERANK_INPUT_K 15), two FAIL
    v = srq.verdict(run("E6", items_bad=1), _kw_pass())
    assert v["ready"] and v["known"] == ["E6"], v
    assert srq.verdict(run("E6", items_bad=2), _kw_pass())["fail"] == ["E6"]
    # `valid` is never a known residual, whatever the meta says
    item = {"known_bars": {"valid": "anything"}}
    assert srq.known_reason(item, {"bar": "valid", "status": "FAIL", "values": ["x"]}) is None


def test_a_query_missing_from_the_run_fails_and_another_arm_is_ignored():
    rows = [r for r in _rows(1) if not r["query"].startswith("gift for")]
    rows.append({**_passing(_meta()["E2"]), "arm": "off", "core_top4": 0.0})
    report = srq.score(rows)
    assert report["arms_ignored"] == ["off"]
    assert _status(report, "M1") == "FAIL" and _status(report, "E2") == "PASS"


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ept.COLUMNS, restval="", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(ept._csv_row(row))


def test_a_csv_scores_like_the_rows_and_the_cli_exits_on_a_fail():
    """CSV mode runs the keyword check and the parity block by default (the guarded
    app_checks); --no-keyword skips them and the verdict reads INCOMPLETE (exit 3)."""
    rows = _rows()
    rows[0]["dup_exact_top24"] = 1            # F5 repeat 1 repeats a card
    tmp = Path(tempfile.mkdtemp(prefix="review_check_"))
    path = tmp / "page_types_on_test.csv"
    seen = []

    def app_checks(meta=None):
        seen.append(meta is not None)
        return _kw_pass(), {"prompts_sha": "abc"}

    try:
        _write_csv(path, rows)
        with open(path, encoding="utf-8", newline="") as f:
            from_csv = srq.score(csv.DictReader(f))
        in_memory = srq.score(rows)
        statuses = [[b["status"] for b in i["bars"]] for i in in_memory["items"]]
        assert [[b["status"] for b in i["bars"]] for i in from_csv["items"]] == statuses
        assert srq.verdict(from_csv, _kw_pass())["fail"] == ["F5"]
        with patched(srq, app_checks=app_checks):
            out = io.StringIO()
            with redirect_stdout(out):
                assert srq.main([str(path)]) == 1
            assert out.getvalue().rstrip().splitlines()[-1].startswith("VERDICT: NOT READY")
            rows[0]["dup_exact_top24"] = 0
            _write_csv(path, rows)
            for argv in ([str(path), "--json", str(tmp / "r.json")],
                         [str(path), "--keyword"]):          # the 2026-12-01 spelling
                with redirect_stdout(io.StringIO()):
                    assert srq.main(argv) == 0, argv
            assert seen == [True, True, True]
            saved = json.loads((tmp / "r.json").read_text(encoding="utf-8"))
            assert saved["verdict"]["state"] == "READY" and saved["keyword"]["items"]
            out = io.StringIO()
            with redirect_stdout(out):
                assert srq.main([str(path), "--no-keyword"]) == 3
            assert len(seen) == 3 and "VERDICT: INCOMPLETE" in out.getvalue()
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                srq.main([str(path), "--keyword", "--no-keyword"])
            except SystemExit as e:
                assert e.code == 2
            else:
                raise AssertionError("accepted --keyword --no-keyword")
    finally:
        for p in tmp.iterdir():
            p.unlink()
        tmp.rmdir()


def test_app_checks_never_raise_and_name_only_the_exception_type():
    def boom(*_a, **_k):
        raise MemoryError("/Volumes/secret/path holds 'black dress'")

    with patched(srq, keyword_check=boom, parity=boom):
        keyword, config = srq.app_checks()
    assert keyword["error"] == "MemoryError" and keyword["items"] == {}, keyword
    assert config == {"error": "MemoryError"}
    report = srq.score(_rows(1))
    v = srq.verdict(report, keyword)
    assert v["state"] == "INCOMPLETE" and "secret" not in v["line"], v
    text = srq.render(report, keyword=keyword, parity=config)
    assert "secret" not in text and "/Volumes" not in text


def test_run_config_is_the_scored_runs_and_a_mismatch_is_flagged():
    rows = _rows(1)
    for r in rows:
        r.update(prompts_sha="4e7900006a79", row_text_case="original+fine_fields+role",
                 device_role_ranking="True", llm_memo="False")
    rows[3]["device_role_ranking"] = "False"
    report = srq.score(rows)
    assert report["run_config"]["prompts_sha"] == "4e7900006a79"
    assert report["run_config"]["device_role_ranking"] == "True, False"
    assert report["run_config"]["meal_plans"] == "True"
    here = {"prompts_sha": "1aee3c86f3aa", "row_text_case": "original+fine_fields+role",
            "device_role_ranking": True, "meal_plans": True, "llm_memo": True}
    assert srq.config_mismatches(report["run_config"], here) == [
        ("prompts_sha", "4e7900006a79", "1aee3c86f3aa"),
        ("device_role_ranking", "True, False", True)]
    text = srq.render(report, keyword=_kw_pass(), parity=here)
    assert "run config (from the scored rows):" in text
    assert "!! prompts_sha: the scored run had 4e7900006a79, this process has 1aee3c86f3aa" \
        in text
    assert "!! llm_memo" not in text                 # the eval's memo is off by design
    same = {**here, "prompts_sha": "4e7900006a79", "device_role_ranking": True}
    rows[3]["device_role_ranking"] = "True"
    assert srq.config_mismatches(srq.score(rows)["run_config"], same) == []


def test_run_flag_runs_the_bank_in_mode_on_and_scores_it():
    """--run = eval_page_types.run(mode="on") on the bank (its run() turns the LLM memo
    off), then the keyword check and the parity block; exit 0 on READY. The scorer itself
    imports no app module: every LLM call of the check goes through that run()."""
    import ast

    seen = []

    def fake_run(**kw):
        seen.append(kw)
        return "x.csv", _rows(kw["repeats"])

    with patched(ept, run=fake_run), \
            patched(srq, keyword_check=lambda meta: _kw_pass(), parity=lambda: {"a": 1}):
        out = io.StringIO()
        with redirect_stdout(out):
            assert srq.main(["--run", "--repeats", "1"]) == 0
    assert seen == [{"mode": "on", "repeats": 1, "rerank": True,
                     "queries": str(srq.BANK_JSON)}], seen
    assert "config parity" in out.getvalue()
    for argv in ([], ["x.csv", "--run"], ["--run", "--repeats", "0"]):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                srq.main(argv)
        except SystemExit as e:
            assert e.code == 2, argv
        else:
            raise AssertionError(f"accepted {argv}")
    tree = ast.parse(Path(srq.__file__).read_text(encoding="utf-8"))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not {m for m in imported if m == "app" or m.startswith("app.")}, imported


def test_render_lists_every_row_the_info_and_ends_with_the_verdict():
    rows = _rows(1)
    f7 = next(r for r in rows if r["query"] == _meta()["F7"]["query"])
    f7["titles_top24"] = ept.TITLE_SEP.join(["Solid Midi Dress", "Tropical Print Maxi Dress",
                                             "Linen Wrap Dress"])
    f7["excluded_rows"] = "12/80"
    parity = {"prompts_sha": "abc", "rerank_input_k": 15}
    text = srq.render(srq.score(rows), keyword=_kw_pass(), parity=parity)
    lines = text.splitlines()
    assert lines[-1].startswith("VERDICT: READY")
    for qid in IDS:
        assert any(line.startswith(f"{qid} ") for line in lines), qid
    assert "info  print_titles_top24: [\"Tropical Print Maxi Dress\"]" in text
    assert "info  excluded_rows: 12/80" in text
    assert "prompts_sha" in text and "KEYWORD_DEDUP=True" in text
    assert "eyeball: every card of pages 1-2 needs a look" in text
    assert "keyword: not checked for this row" not in text


def test_eyeball_strip_shows_f7s_cards_escaped_with_safe_images_only():
    rows = _rows(2)
    f7 = [r for r in rows if r["query"] == _meta()["F7"]["query"]]
    titles = ["Solid Midi Dress", 'Evil <img src=x onerror=alert(1)> "Dress" & Co',
              "Plain Wrap Dress"]
    images = ["https://m.media-amazon.com/images/I/a.jpg", "javascript:alert(1)",
              'https://x/" onerror="alert(1)']
    for r in f7:
        r["titles_top24"] = ept.TITLE_SEP.join(titles)
        r["images_top24"] = ept.TITLE_SEP.join(images)
    report = srq.score(rows)
    item = next(i for i in report["items"] if i["id"] == "F7")
    assert [c["repeat"] for c in item["eyeball"]] == [1, 2]
    assert item["eyeball"][0]["cards"] == [(titles[0], images[0]), (titles[1], ""),
                                           (titles[2], "")]
    assert all("eyeball" not in i for i in report["items"] if i["id"] != "F7")
    page = srq.eyeball_html(report)
    assert page.count('<img src="https://m.media-amazon.com/images/I/a.jpg"') == 2
    assert "<img src=x" not in page and "javascript:" not in page and "onerror=\"" not in page
    assert "&lt;img src=x onerror=alert(1)&gt; &quot;Dress&quot; &amp; Co" in page
    assert page.count("(no image)") == 4 and "<script" not in page and "color" not in page
    assert srq.eyeball_html(srq.score(_rows(1))) == ""     # no titles in the run: no strip
    tmp = Path(tempfile.mkdtemp(prefix="review_eyeball_"))
    try:
        path = tmp / "run.csv"
        _write_csv(path, rows)
        with patched(srq, app_checks=lambda meta=None: (_kw_pass(), {})):
            with redirect_stdout(io.StringIO()):
                assert srq.main([str(path), "--eyeball", str(tmp / "strip.html")]) == 0
        strip = (tmp / "strip.html").read_text(encoding="utf-8")
        assert strip.startswith("<!doctype html>") and "&amp; Co" in strip
    finally:
        for p in tmp.iterdir():
            p.unlink()
        tmp.rmdir()


# ------------------------------------------------------------------ app-side
def test_device_gate_and_exclusions_parse_the_lines_app_main_logs():
    """Pins eval_page_types' parsers to main.py's own format strings: a reworded line
    would otherwise read 'nolog' and fail E2 / M1 on a healthy page."""
    import app.main as main

    rows = [{"Product_title": "Women's Floral Midi Dress", "bsns_vrtcl_name": "Fashion"},
            {"Product_title": "Solid Linen Midi Dress", "bsns_vrtcl_name": "Fashion"}]
    for verdict, read_in, want in (("normal", 0, ("acted:normal", 0)),
                                   ("drifted", 13, ("acted:drifted", 13)),
                                   ("minority_pool", 0, ("dropped:minority_pool", 0)),
                                   ("no_core_rows", 4, ("dropped:no_core_rows", 4))):
        with ept.main_log_lines() as lines:
            main._log_device_decision("smartphone", verdict, rows, rows, read_in)
        assert ept.device_gate("smartphone", None, lines) == want, (verdict, lines)
    with ept.main_log_lines() as lines:
        main._log_device_decision("smartphone", None, rows, rows, 0)   # no ask reached it
    assert lines == [] and ept.device_gate("smartphone", None, lines) == ("nolog", None)
    with ept.main_log_lines() as lines:
        kept = main._without_excluded(rows, frozenset({"floral"}))
    assert len(kept) == 1 and ept.excluded_rows(lines) == "1/2", lines
    with ept.main_log_lines() as lines:
        main._without_excluded(rows[:1], frozenset({"floral"}))
    assert ept.excluded_rows(lines) == "all:1", lines


def _tiny_engine():
    import pandas as pd

    from app.keyword_search import KeywordSearchEngine

    def row(i, title, store, img):
        return {"Product_title": title, "store": store, "img_url": img,
                "categ_lvl2_name": "Plugs", "bsns_vrtcl_name": "Electronics",
                "average_rating": 4.0, "rating_number": 100 - i, "parent_asin": f"T{i}"}

    rows = [row(0, "Kasa Smart Plug Mini HS105 WiFi", "Kasa", "https://img/a.jpg"),
            # the same listing from another seller: one product under KEYWORD_DEDUP
            row(1, "Kasa Smart Plug Mini HS105 WiFi", "PlugDepot", "https://img/b.jpg"),
            row(2, "Gosund Smart Plug WiFi Outlet", "Gosund", "https://img/c.jpg"),
            # another product sharing an image: a repeat the dedup leaves
            row(3, "Wemo Smart Plug WiFi Outlet", "Wemo", "https://img/c.jpg"),
            row(4, "Meross Smart Plug Outdoor", "Meross", "https://img/d.jpg"),
            row(5, "Blue Kettle", "Kettles", "https://img/e.jpg")]
    engine = KeywordSearchEngine()
    engine.index(pd.DataFrame(rows))
    return engine


def test_keyword_check_scores_the_cards_the_api_serves():
    import app.main as main

    meta = [{"id": "T1", "query": "smart plug",
             "keyword": {"kw_dup_exact_top24_max": 0, "kw_head_repeat_top12_max": 3}},
            {"id": "T2", "query": "no keyword bars here"}]
    engine, before = _tiny_engine(), main._keyword_engine
    got = {}
    for dedup in (True, False):
        with patched(cfg, KEYWORD_DEDUP=dedup):
            got[dedup] = srq.keyword_check(meta, engine=engine, sponsored=False)
        assert main._keyword_engine is before      # a given engine is set for the call only
    on, off = got[True], got[False]
    assert set(on["items"]) == {"T1"} and on["build_s"] is None
    assert on["knobs"]["KEYWORD_DEDUP"] is True and "KEYWORD_FAMILY_CAP" in on["knobs"]
    v_on, v_off = on["items"]["T1"]["values"], off["items"]["T1"]["values"]
    # dedup: the seller copy rides on the Kasa card; the shared image is still a repeat
    assert (v_on["kw_cards_top24"], v_on["kw_num_matched"], v_on["kw_total_results"]) == \
        (4, 5, 4), v_on
    assert v_on["kw_dup_exact_top24"] == 1 and "by image" in v_on["kw_dups"][0], v_on
    assert v_off["kw_cards_top24"] == 5 and v_off["kw_dup_exact_top24"] == 2, v_off
    assert (v_on["kw_head_repeat_top12"], v_off["kw_head_repeat_top12"]) == (1, 2)
    bars = {b["bar"]: b["status"] for b in on["items"]["T1"]["bars"]}
    assert bars == {"kw_dup_exact_top24_max": "FAIL", "kw_head_repeat_top12_max": "PASS"}
    # an API engine already in place is the one checked, and it stays
    with patched(main, _keyword_engine=engine):
        again = srq.keyword_check(meta, sponsored=False)
        assert main._keyword_engine is engine
    assert again["items"]["T1"]["values"]["kw_cards_top24"] == 4


def _paged_engine():
    """10 'smart plug' rows ranked by rating_number alone (equal titles' BM25): at 3 cards a
    page, Wemo (#3) and Govee (#4) share an image across the page break, and the Echo Dot
    family fills page 2 only."""
    import pandas as pd

    from app.keyword_search import KeywordSearchEngine

    def row(i, title, img):
        return {"Product_title": title, "store": title.split()[-1], "img_url": img,
                "categ_lvl2_name": "Plugs", "bsns_vrtcl_name": "Electronics",
                "average_rating": 4.0, "rating_number": 1000 - 10 * i, "parent_asin": f"P{i}"}

    titles = ["Smart Plug Kasa Alpha", "Smart Plug Meross Bravo", "Smart Plug Wemo Charlie",
              "Smart Plug Govee Delta", "Echo Dot Smart Plug Orion",
              "Echo Dot Smart Plug Lyra", "Smart Plug Sonoff Golf", "Smart Plug Tapo Hotel",
              "Smart Plug Eve India", "Smart Plug Leviton Kilo"]
    titles = [t if t.startswith("Echo") else t + " Model" for t in titles]   # 5 words each
    rows = [row(i, t, f"https://img/{2 if i == 3 else i}.jpg") for i, t in enumerate(titles)]
    rows.append(row(10, "Blue Kettle Juliet", "https://img/10.jpg"))
    engine = KeywordSearchEngine()
    engine.index(pd.DataFrame(rows))
    return engine


def test_keyword_check_reads_pages_one_and_two_as_the_api_pages_them():
    """Cards of pages 1 AND 2 (never page 3), each cut at the page size; a repeat across
    the page break counts; the family ruler reads page 1 only; `sponsored` reaches the
    endpoint as asked."""
    import functools

    import app.main as main

    meta = [{"id": "T", "query": "smart plug",
             "keyword": {"kw_dup_exact_top24_max": 0, "kw_head_repeat_top12_max": 1}}]
    engine, real, seen = _paged_engine(), main.keyword_search, []

    @functools.wraps(real)
    def spy(**kw):
        seen.append((kw["page"], kw["top_k"], kw["sponsored"]))
        return real(**kw)

    with patched(cfg, KEYWORD_DEDUP=True, KEYWORD_FAMILY_CAP=0), \
            patched(main, keyword_search=spy):
        got = srq.keyword_check(meta, engine=engine, page_size=3, sponsored=False)
        with patched(main, _keyword_engine=engine):
            pages = {p: [r["Product_title"] for r in real(
                query="smart plug", top_k=3, page=p, sponsored=False)["results"]]
                for p in (1, 2)}
    assert seen[:2] == [(1, 3, False), (2, 3, False)], seen
    v = got["items"]["T"]["values"]
    assert pages == {1: ["Smart Plug Kasa Alpha Model", "Smart Plug Meross Bravo Model",
                         "Smart Plug Wemo Charlie Model"],
                     2: ["Smart Plug Govee Delta Model", "Echo Dot Smart Plug Orion",
                         "Echo Dot Smart Plug Lyra"]}, pages
    assert (v["kw_cards_top24"], v["kw_total_results"], v["kw_num_matched"]) == (6, 10, 10), v
    assert v["kw_dup_exact_top24"] == 1 and v["kw_dups"][0].startswith("#4 repeats #3 by image")
    assert v["kw_dup_pairs"] == [["Smart Plug Wemo Charlie Model",
                                  "Smart Plug Govee Delta Model"]]
    # the Echo Dot pair sits on page 2: no page-1 family repeat
    assert (v["kw_head_repeat_top12"], v["kw_head_repeat_key"]) == (1, "smart plug kasa"), v
    bars = {b["bar"]: b["status"] for b in got["items"]["T"]["bars"]}
    assert bars == {"kw_dup_exact_top24_max": "FAIL", "kw_head_repeat_top12_max": "PASS"}


def test_keyword_engine_is_built_like_the_apis_and_kept():
    """No engine given and none in the API: one is built on the loaded catalog
    (KeywordSearchEngine().index(get_dataframe()), the start-up's call) and left on
    main._keyword_engine for the next check, as the API keeps it."""
    import pandas as pd

    import app.main as main
    import app.search as search

    frame = pd.DataFrame([{"Product_title": "Kasa Smart Plug Mini", "store": "Kasa",
                           "img_url": "https://img/a.jpg", "categ_lvl2_name": "Plugs",
                           "bsns_vrtcl_name": "Electronics", "average_rating": 4.0,
                           "rating_number": 10, "parent_asin": "B1"}])
    reads = []

    def get_dataframe():
        reads.append(1)
        return frame

    meta = [{"id": "T", "query": "smart plug",
             "keyword": {"kw_dup_exact_top24_max": 0}}]
    with patched(main, _keyword_engine=None), patched(search, get_dataframe=get_dataframe):
        got = srq.keyword_check(meta, sponsored=False)
        built = main._keyword_engine
        assert built is not None and reads == [1]
        assert isinstance(got["build_s"], float) and got["build_s"] >= 0
        assert got["items"]["T"]["values"]["kw_cards_top24"] == 1
        again = srq.keyword_check(meta, sponsored=False)        # reused, not rebuilt
        assert main._keyword_engine is built and reads == [1] and again["build_s"] is None


def test_parity_names_the_knobs_to_compare_with_the_app():
    out = srq.parity()
    for key in ("prompts_sha", "row_text_case", "rerank_input_k", "min_result_relevance",
                "llm_model", "embedding_service", "catalog_fp", "keyword_dedup",
                "keyword_family_cap", "device_role_ranking", "meal_plans",
                "rerank_input_k (reranker)"):
        assert key in out, key
    assert out["keyword_dedup"] == cfg.KEYWORD_DEDUP
    assert not any("key" in k and "api" in k for k in out)   # no secret in the block


def _exec_nb(name, ns):
    import os

    nb = ROOT / "databricks" / name
    with patched(sys, path=list(sys.path)):
        here = os.getcwd()
        os.chdir(ROOT)
        try:
            exec(compile(nb.read_text(encoding="utf-8"), str(nb), "exec"), ns)  # noqa: S102
        finally:
            os.chdir(here)
    return nb


def test_precall_in_10_runs_the_bank_in_mode_on_and_returns_the_verdict():
    ns = {"__name__": "nb10"}
    nb = _exec_nb("10_page_eval.py", ns)
    # precall binds THIS file's run() when the cell runs: 12 (and 08) define a run() of
    # their own in the same notebook, and the README runs 08 -> 10 -> 12 in one
    page_run = ns["run"]
    import inspect

    assert inspect.signature(ns["precall"]).parameters["_run"].default is page_run
    _exec_nb("12_determinism.py", ns)
    assert ns["run"] is not page_run
    assert inspect.signature(ns["precall"]).parameters["_run"].default is page_run
    seen, shown = [], []

    def fake_run(**kw):
        seen.append(kw)
        rows = _rows(kw["repeats"])
        for r in rows:
            if r["query"] == _meta()["F7"]["query"]:
                r["titles_top24"] = "Solid Midi Dress"
                r["images_top24"] = "https://img/a.jpg"
        return "x.csv", rows

    ns["displayHTML"] = shown.append
    with patched(srq, keyword_check=lambda meta=None: _kw_pass(),
                 parity=lambda: {"prompts_sha": "abc"}):
        out = io.StringIO()
        with redirect_stdout(out):
            csv_path, rows, verdict = ns["precall"](_run=fake_run)
    assert seen == [{"mode": "on", "repeats": 2, "rerank": True,
                     "queries": "data/review_queries.json"}], seen
    assert csv_path == "x.csv" and len(rows) == 22 and verdict["state"] == "READY", verdict
    assert out.getvalue().rstrip().splitlines()[-1] == verdict["line"]
    assert "config parity" in out.getvalue()
    assert len(shown) == 1 and '<img src="https://img/a.jpg"' in shown[0]   # the strip
    doc = nb.read_text(encoding="utf-8")
    assert "precall()" in doc and "data/review_queries.json" in doc


def test_precall_keeps_the_verdict_when_the_keyword_check_raises():
    """22 LLM-backed searches must not end in a traceback: a keyword check that raises
    (memory, a catalog column) prints its exception type and the verdict reads INCOMPLETE,
    or NOT READY when an AI-search bar failed; the tuple is still returned."""
    ns = {"__name__": "nb10"}
    _exec_nb("10_page_eval.py", ns)

    def boom(meta=None):
        raise MemoryError("engine build")

    for bad_row, state in ((False, "INCOMPLETE"), (True, "NOT READY")):
        def fake_run(**kw):
            rows = _rows(kw["repeats"])
            if bad_row:
                rows[0]["dup_exact_top24"] = 3
            return "x.csv", rows

        with patched(srq, keyword_check=boom, parity=lambda: {"prompts_sha": "abc"}):
            out = io.StringIO()
            with redirect_stdout(out):
                csv_path, rows, verdict = ns["precall"](_run=fake_run)
        assert csv_path == "x.csv" and len(rows) == 22, verdict
        assert verdict["state"] == state and not verdict["ready"], verdict
        assert "keyword search NOT checked: MemoryError" in out.getvalue()
        assert out.getvalue().rstrip().splitlines()[-1] == verdict["line"]


# ------------------------------------------------------------------ plain runner
if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001 -- report every failure, then exit non-zero
            failed += 1
            import traceback

            traceback.print_exc()
            print(f"FAIL  {name}: {type(e).__name__}: {str(e)[:500]}")
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
