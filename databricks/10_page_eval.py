"""Step 10: the app-path page-type eval on Databricks (gte-large-en + the workspace LLM).

eval/eval_page_types.py calls app.main.search in-process -- the code the App serves --
and scores page 1 as a shopper sees it: product types in the top 4 / top 12 of a
clothing ask, context fit (no bridal gowns or wool at a beach wedding, bridal wear on
a bridal ask), outfit slot order (outfit metrics only with OUTFIT_BUNDLES_ENABLED;
off, the default, outfit asks are flat apparel pages), setup components, that
type-vocabulary collisions ("ring light", "tea bags", "apple watch") keep their
vertical, and since 2026-10-27 the 10 'device' rows: the share of the top 4 / top 12
that IS the device ("gift for a vintage watch collector": watches before boxes,
winders and cleaning kits; "laptop for college", "iphone", "ipad", noise cancelling
headphones, "women's watch"), and the asks where DEVICE_ROLE_RANKING must do nothing
(an accessory ask "watch winder" / "headphone pads", an owner need "stop my laptop
from overheating", "airtag" with no device in the catalog). Watches sit in Fashion AND
Electronics, so whether the device gate acts can differ between gte-large-en and the
local gte-small: read core_top4 / core_top12 / first_core and, since 2026-12-01, the
device_gate column (app.main's "Device-role ranking:" line: acted:normal / acted:drifted /
dropped:minority_pool / dropped:no_core_rows; topped_up = the catalog top-up's rows).
04-06 score the reranker's own list and
cannot see main.py's ordering, which is where the demo complaint lived. The demo ran
on the App (gte-large-en + Qwen) while the diagnosis traces are local (gte-small +
gpt-oss), so this is the run that measures what the stakeholder saw.

mode="both" runs TYPE_AWARE_RANKING off then on and replays the translator (and any
identical rerank call) into the second arm. "off" is NOT the pre-change code: the
prompts, routing, the gender fix and the type= field sit outside the knob, while
DEVICE_ROLE_RANKING acts only inside it: the off arm has no device ordering, the on
arm has it while DEVICE_ROLE_RANKING is on (the default). For a true
before, run this from a Git folder at the previous commit with only
eval/eval_page_types.py, data/page_type_queries.json and app/product_type.py copied
in (the script types rows itself there and runs one 'head' arm); the 'core' columns
there also need app/device_role.py and app/catalog_taxonomy.py copied in (scoring
only: the old main.py never calls them).

The LLM memo (app/llm_memo.py) is OFF for the run: patch_eval_harness(memo=False) and
eval_page_types.run() both switch it off, and run() refuses to start otherwise -- a
memo would replay the first sample of every query on every repeat and arm. The CSV's
`llm_memo` / `memo_hits` columns record it (memo hits must be 0).

Cost: 2 LLM calls per query run; "both" adds only the rerank calls it cannot replay:
48 queries ~ 100-145 calls per repeat (96 in the off arm, at most one more rerank per
query in the on arm). Tokens, ESTIMATED: ~4.9K per translate + rerank (the 2026-10-20
live qwen3.8-27b mean was 4.4K, before 2026-10-27's ~0.5K of prompt growth), so
~0.24-0.38M per repeat. No index rebuild; the index must be ONLINE.

app.main is a FastAPI module and the runbook's Cell 1 does not install FastAPI. If
the import fails:
    %pip install "fastapi==0.136.3"     # the App's pin (app_bundle/requirements.txt); no --upgrade
    dbutils.library.restartPython()

Usage in a notebook:
    exec(open("databricks/10_page_eval.py").read())
    run()                                             # off + on, 1 repeat, rerank on
    run(repeats=3)                                    # the stakeholder before/after
    run(relevance="data/eval_queries_context.json")   # served-page P@4 / P@12, context set
    csv_path, rows, verdict = precall()               # BEFORE EVERY REVIEW CALL (below)

precall() (2026-12-01; the Nov 26 review: "all these checks you should be doing before we
come to the call") = run(mode="on", repeats=2, queries="data/review_queries.json"): the
six Nov 19 review queries (F5, F7, G1, G5, E2, E6), the Oct 27 meeting queries (the watch
gift, "black dress", "power bank for camping") and two do-no-harm guards, 11 rows, scored
by eval/score_review_queries.py against data/review_queries_meta.json (pages 1 and 2,
the device gate, exclusions, meal plans, repeats), plus Keyword Search on the same
queries (0 LLM; the first call builds the keyword engine, ~50 s on the laptop), a
config parity block to set beside the App's "Effective config:" log line and the eyeball
strip (F7's 24 cards with their pictures: a floral print only the image shows). It
prints one VERDICT: READY / NOT READY / INCOMPLETE line (INCOMPLETE: nothing failed, but
the keyword check raised). Cost, ESTIMATED: 22 runs x 2 LLM calls (up to 4 under
the one-retry rule) = 44-88 calls, ~77-121K tokens, ~4-6 min of LLM time. A PASS samples
the model fresh (memo off); the App replays its memo, so look at each review query once in
the App afterwards (eval/score_review_queries.py's docstring says how to purge one).
"""

import sys

sys.path.insert(0, "databricks")
import vs_shim  # noqa: E402


def run(mode="both", repeats=1, rerank=True, queries=None, relevance=None):
    """Page-type eval through app.main.search on Vector Search; the CSV goes to the UC
    Volume next to 04's. Returns (csv_path, rows)."""
    try:
        import fastapi  # noqa: F401 -- app.main needs it
    except ImportError as e:
        raise RuntimeError(
            'FastAPI is missing: %pip install "fastapi==0.136.3" (no --upgrade), then '
            "dbutils.library.restartPython() and run Cell 2 again."
        ) from e
    import logging

    from pyspark.sql import SparkSession

    import app.config as cfg
    import eval.eval_page_types as page_eval
    import eval.run_eval as run_eval

    # One INFO line per LLM request otherwise (the URL, never the query, but noise)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    spark = SparkSession.builder.getOrCreate()
    # memo=False, said out loud: an eval compares samples (owner call D5)
    vs_shim.patch_eval_harness(spark, memo=False)
    if cfg.LLM_MEMO:
        raise RuntimeError("The LLM memo is still on after vs_shim.patch_eval_harness: "
                           "this eval would replay stored replies. Set cfg.LLM_MEMO = False.")

    # The CSV name carries the model (eval_page_types adds it) and the index mode:
    # "vector" = the stored-vector index (2026-10-09 on), "text" = the old managed
    # one; their numbers are not comparable
    tag = f"databricks_gte_large_{cfg.VS_QUERY_MODE}"
    return page_eval.run(mode=mode, repeats=repeats, rerank=rerank, queries=queries,
                         relevance=relevance, out_dir=run_eval.EVAL_RESULTS_DIR, tag=tag)


REVIEW_QUERIES = "data/review_queries.json"


def precall(repeats=2, rerank=True, _run=run):
    """The pre-call review check (module docstring): run() on data/review_queries.json in
    mode "on", then the verdict with the keyword check and the config parity block, and
    the eyeball strip (F7's cards of pages 1-2 with their pictures) through the notebook's
    displayHTML. Returns (csv_path, rows, verdict); verdict["state"] is READY, NOT READY
    or INCOMPLETE (the keyword check raised: its exception type is printed, the AI-search
    verdict is kept), verdict["ready"] is True for READY only, and verdict["fail"] /
    ["known"] list the failing / known-residual row ids. `_run` is THIS file's run(),
    bound when the cell runs: 08 and 12 define a run() of their own in the same notebook."""
    from eval import score_review_queries as srq

    csv_path, rows = _run(mode="on", repeats=repeats, rerank=rerank, queries=REVIEW_QUERIES)
    report = srq.score(rows)
    keyword, config = srq.app_checks()
    print(srq.render(report, keyword=keyword, parity=config))
    strip = srq.eyeball_html(report)
    show = globals().get("displayHTML")
    if strip and callable(show):
        show(strip)
    elif strip:
        print("(eyeball strip: no displayHTML here; srq.eyeball_html(srq.score(rows)) "
              "returns its HTML)")
    return csv_path, rows, srq.verdict(report, keyword)
