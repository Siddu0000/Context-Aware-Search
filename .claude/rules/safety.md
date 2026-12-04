# Safety & content rules (load if the search faces real end users)

This is a retail product search. If/when it serves real user queries, apply
these guardrails. Most are not yet implemented — treat as a checklist when the
demo moves toward production.

## Input handling
- Treat ALL query text as untrusted input. Never interpolate it into shell
  commands, SQL, or eval(). The pipeline currently embeds it as text only —
  keep it that way. (The stress test verifies injection-like strings stay inert.)
- Don't log full user queries with PII to shared logs. `logs/feedback.jsonl`
  is local-only and gitignored. errors[].detail and log lines carry flag names,
  counts, exception TYPES and codes, and the repo's or Python's own messages redacted --
  never query or reply text or a provider's message
  (`query_guard.describe` / `query_guard.error_detail`, all four LLM call sites);
  the search exception logs and the feedback log line no longer carry the query,
  and a deployed App runs uvicorn with --no-access-log (URLs carry the query).
  Since 2026-12-01 a PROVIDER's error text is held to the same rule ("Error text",
  below; it was not before).
- The local API log FILE (2026-10-15, `--log-config uvicorn_log.json` -> `logs/api.log`,
  gitignored, rotating) takes app.*, uvicorn.error and root only. `uvicorn.access`
  goes to the console ONLY (propagate false): its request lines carry the query in
  the URL. Verified after a live session: 0 of the queries used appear in the file.
  Keep any new handler off `uvicorn.access`; the console scrollback still holds the
  URLs, so never paste it anywhere shared.
- 2026-10-27 code logs the same way: never query text, LLM replies, titles or memo
  keys. The LLM memo (below) logs the operation and the exception TYPE, once per type
  (`llm_memo._warn_once`: a message can carry an entry's path, which is its key); only
  the start-up check's FAILED line (and `/healthz` `checks.memo`) adds more:
  `query_guard.error_label` since 2026-12-01 (was the message's first 200 characters) --
  a local store's error by its type and redacted message (the store folder or its probe
  file at most: the check reads no entry by key), a Volume's Files API refusal, which
  can name the user, the workspace host or the principal (as the tests' fake does; no
  real refusal seen), by a summary of codes ("Error text" below).
  `python -m app.llm_memo` prints counts only and, on a store error, exits 1 with the
  exception type only; memo counts reach clients only as numbers (`X-LLM-Memo-Hits`,
  `/healthz` `memo`: this process's hits / misses / commits / discards / errors /
  expired / bypassed / trips). The device-ask lines say why an ask was dropped, never
  the family: it comes from the query text. The start-up "Effective config" line
  carries settings and digests (`prompts_sha`, `catalog_fp`, the memo's backend kind
  and folder), no query.
- 2026-12-01 code logs the same way (all of it PENDING Sai / Niharika confirmation,
  uncommitted, not deployed). The device gate writes ONE line per ask that reached it
  (`main._log_device_decision`): `device ask acted (path=normal|drifted, core_pool=,
  topped_up=, core_window=)` or `dropped (<fixed verdict>, core_pool=, read_in=)` --
  counts and fixed flags, never the family nor the words the shopper negated (both come
  from the query; the catalog fill reads `device_role.negated_words` only to skip a row
  whose title carries one, never to log it). Start-up, with TYPE_AWARE_RANKING and
  DEVICE_ROLE_RANKING on: `Device top-up: N families indexed in Xs (M core rows)` (a
  failed warm-up logs the exception type); always: `Keyword product groups built in
  Xs:` with rows / products / products_without_style / families counts. The
  translator's meal-plan lines are counts only (Output / ranking, meal plans).
- Error text (FIXED 2026-12-01, PENDING Sai / Niharika confirmation, uncommitted, not
  deployed; CLAUDE.md Decisions: provider error text redacted). Found in the live
  pre-call check: `query_guard.error_detail(exc)` was `str(exc)` cut to 200 characters,
  and the translator's `Translator failed [mode=...]` WARNING printed a Groq 429 whose
  message named the provider account's organisation identifier (the same
  `str(exc)[:200]` could reach errors[].detail of /search, /chat, /unified_search and
  /product and every stage's failure WARNING; the Databricks start-up checks and the
  memo check cut their own `str(e)[:200]`, `/stats` printed `repr(e)`, and the /search
  and /unified_search 500s returned `str(e)` uncut with a `logger.exception` traceback;
  seen live only in the translator's WARNING). The rule now: errors[].detail and
  errors[].code, `/healthz` (`checks`), `/stats` `gemini_keys`, a 500's detail and the
  log lines below carry a TYPE, an HTTP status and codes -- never a provider's message,
  an account / organisation / project / request id, a host, a key or an email. All of it
  comes from `query_guard.error_detail` / `error_label` ("<Type>: <detail>", the type
  not repeated) / `error_where` (the innermost 6 frames as "file.py:line function",
  basenames, no source line). A PROVIDER's exception -- a class not under `app.*`,
  builtins or the standard library (by the class's module, not isinstance:
  databricks-sdk and requests errors subclass OSError), or a built-in / stdlib exception
  raised from an installed package's frame (site-packages / dist-packages) below the
  repo's innermost frame -- is summarised by `_provider_summary` from STRUCTURED fields
  only, never `str(exc)`: the type name; `HTTP <status>`; `type` / `code` / `status`
  from `body.error.*`, a flat body (Databricks' `error_code`) or the exception's
  attributes, each kept only as a `safe_code` (a number, or a word of letters and `_ .
  -` with no digit); `limit` (the rate-limit window: Groq's "(TPM)" / "(TPD)", the words
  "input tokens per minute" -> ITPM, Gemini's QuotaFailure `quotaId` -> the window it
  names, e.g. RPD for a per-day requests quota; built from fixed letters); `missing` /
  `on` (a refused Unity Catalog grant: the privilege and the KIND of object, never its
  name); `hint` (a closed list: unity_gateway_required, json_mode_unsupported,
  temperature_unsupported, model_decommissioned, context_length, unknown_field_<param>);
  `retry_after` (the retry-after header or `retry_after_secs`, a number of seconds, up
  to 3 decimals); `cause` (the chain's class names, only with no status). The message is
  read against those closed lists, never emitted. A message the repo, Python or the
  standard library wrote is shown: a quoted reply withheld (as before), cut at 4000
  characters on a token boundary, `redact()`ed, capped at 200. `redact()` placeholders:
  `<url> <host> <email> <key> <org> <project> <id>` (URLs, workspace and cloud hosts,
  emails incl. `%40`, API keys and masked key fragments, organisation / project /
  request / principal / user ids, GCP project numbers, UUIDs, Databricks cluster ids,
  digit runs of 10+, opaque letter-and-digit runs). `errors[].code`
  (`llm_client.error_code`) = the exception's `code` as a `safe_code`, else its HTTP
  status, else the class name; an exception with neither field gets a 4xx / 5xx number
  found in its message, else its class name (through the openai SDK a Databricks
  `error_code` reaches the detail, never the code: a gateway 403 is code `403`). E.g. a
  Groq 429 reads `RateLimitError: HTTP 429 (type tokens, code rate_limit_exceeded, limit
  TPM, retry_after 8s)` (code `rate_limit_exceeded`); Groq's json_validate_failed 400
  `BadRequestError: HTTP 400 (type invalid_request_error, code json_validate_failed)`
  (its `failed_generation`, the model's output, never shown); a gateway refusal
  `PermissionDeniedError: HTTP 403 (code PERMISSION_DENIED, hint
  unity_gateway_required)`. Sites: the four LLM call sites (translator, rerank,
  cross-sell + recommend, assistant: errors[], their failure WARNINGs and the retry INFO
  lines); the Databricks start-up checks (`vector_search.index_health`, embedding, llm:
  `/healthz` `checks` and the `Start-up check X FAILED` line) and the memo
  `startup_check`; `/stats` `gemini_keys`; the /search and /unified_search 500s
  (`main._internal_error`: the log line "<what> failed (<label>) at <frames>", the
  client the label; no traceback); lifespan's catalog load ("Catalog load failed
  (<label>) at <frames>", then a bare RuntimeError: start-up still fails); the MLflow
  log lines (`tracking._why`) and the experiment path (redacted: a notebook's names the
  user's email); `sponsored.py`. The `httpx` / `httpcore` loggers are pinned to WARNING
  in `app/main.py` (their INFO line per request carries the full URL: on the App the
  workspace host), only in a process that has imported app.main: the API, the App and
  the app-path harnesses (eval_page_types, so databricks/10 and `score_review_queries
  --run`; check_determinism, so 12). The other eval CLIs set the root logger to WARNING
  (stress_test ERROR): no INFO line at all; a notebook that never imports app.main (08;
  04-06 through run_eval) logs httpx at its own root logger's level. The OPENAI_AUTH
  error names kinds of host ("a workspace URL (adb-<id>)", "another Databricks host",
  "not Databricks", "unset", "the SDK host, no path"), never a host. Tests:
  `tests/test_error_detail.py` (24; real openai and google-genai exceptions, duck-typed
  fakes for databricks-sdk, anthropic and mlflow, every site above, root-logger capture
  at INFO, the REDACTED / UNCHANGED `redact()` tables, a 20K-character timing check); 34
  in-memory mutants, each undoing one review-round fix, all killed (a no-op control
  survived); on the first pass the old `error_detail` swapped back in failed 9 of the
  then 11 tests. NOT checked against the real databricks-sdk, anthropic or mlflow
  classes (not installed here: the attribute names read are from memory). Not behind
  QUERY_GUARD_ENABLED: a logging rule. REVERT = git revert (no knob).
  NEVER run DEBUG logging or `OPENAI_LOG=debug` against a real provider into a shared
  log: the openai SDK then logs every request's options (the prompt, so the query), its
  full URL (on the App the workspace host) and the response headers (the request id; on
  OpenAI the `openai-organization` header).
  Still OPEN: an uncaught exception in `/product`, the rest of `/chat` (its searches go
  through /search's handler), `/keyword_search` or `/feedback` still logs a full
  traceback, ending with the message, through uvicorn to `logs/api.log` and the App log
  (owner question: a catch-all 500 handler); MLflow span events, if tracing is ever on,
  would hold provider error text as well as queries (unverified: mlflow is not installed
  here); `llm_base_url` (`/healthz` `config`, the "Effective config" line) and
  run_app.py's start-up print name the LLM base URL -- on the App the workspace URL --
  by design; `redact()` is hand-maintained English patterns run only on repo / Python
  messages (misses: a username with no separator, display names, IP addresses, 9-digit
  ids, slug organisation names, a local path holding a username); a built-in raised
  inside a package installed outside site-packages / dist-packages (editable,
  PYTHONPATH) reads as the repo's, so its message is shown, redacted; `error_code`'s
  3-digit scan of `str(exc)` can report a 4xx / 5xx-looking number from other text
  (never more than three digits); the eval scripts (`stress_test`'s CSV note, the
  `compare_*` prints) and the databricks/ notebooks print raw exception text into the
  operator's own console. The pre-fix live run's console capture (in the 2026-12-01
  session archive; it ran in-process and wrote no `logs/api.log`) still holds the
  identifier: keep it out of shared places.

## Output / ranking
- Don't surface adult, weapon, or otherwise restricted product categories to
  general queries. Amazon Reviews 2023 may contain such items; add a category
  blocklist before any public-facing demo.
- Featured/paid-ad prioritization (P3) must be clearly separated from organic
  relevance in the code, so the ranking stays auditable. Every ad card carries a
  visible "Sponsored" tag; under a price/rating sort an ad keeps the label but is
  not forced to the front (2026-10-15). VARIANT_COLLAPSE never merges an ad with
  organic rows (2026-10-19): an ad is always its own labelled card, never a swatch
  inside an organic card or the other way round, under every sort.
- Keyword Search ads under dedup (2026-12-01; `KEYWORD_DEDUP` default true and the
  provisional `KEYWORD_FAMILY_CAP` default 3, both PENDING Sai / Niharika confirmation).
  With sponsored on, every row whose parent_asin is in the request's sponsored map is a
  group of its own on EVERY page (`KeywordSearchEngine.search_page` re-keys it), so an ad
  never absorbs organic rows as `variants` and is never one. The family cap never moves
  or counts an ad card (`keyword_dedup.pinned_family_order`: it keeps its KEYWORD_DEDUP
  position), so the provisional cap never decides whether an ad reaches page 1 or
  carries the label. The gate is page-1 membership among the first top_k CARDS after
  dedup (it was the BM25 top k rows); dedup can still lift an ad onto page 1 by merging
  rows ranked above it (inherent to counting cards). Labelled and moved to the front on
  page 1 only (as before); on pages 2+ an ad is an unlabelled card in its organic place,
  neither boosted nor merged. `main.keyword_search` reads `sponsored_map()` ONCE per
  request, so the rows kept apart are the rows labelled (two reads straddling a reload
  of data/sponsored.json could label an organic card carrying variants). With sponsored
  off nothing is kept apart or labelled. /unified_search's keyword path still lists raw
  BM25 rows (`KeywordSearchEngine.search`). Tests (tests/test_api_filters.py):
  `test_keyword_dedup_keeps_ads_apart`,
  `test_pinned_family_order_never_moves_a_pinned_card`,
  `test_keyword_family_cap_never_moves_an_ad` (each of 16 rows as the ad: page, label and
  position equal under cap 0 and 3), `test_keyword_search_reads_the_sponsored_map_once`.
  Measured offline (0 LLM, real catalog, 60 queries; data/sponsored.json matches 164
  catalog rows; the 2026-12-01 session archive, a TEMP scratchpad on the dev laptop): an
  ad card within the first 144 cards on only 1 of the 60 queries, at card #142 (no page
  1 held an ad, so the label path was not exercised), not moved by the cap before or
  after the pinning fix; NOT seen live or in a browser. REVERT = `KEYWORD_FAMILY_CAP=0`
  (the cap), `KEYWORD_DEDUP=false` (the pre-2026-12-01 payload byte for byte).
- Under a device ask (2026-10-27, DEVICE_ROLE_RANKING, flat pages, inside
  TYPE_AWARE_RANKING) an ad for an ACCESSORY of the asked device is refused: it is not
  boosted, labelled or mirrored into `sponsored`, and stays an organic row where the
  organic order puts it (a winder ad must not stand above every watch on a watch
  gift). It applies only where `_effective_device` acted (the knob, a device ask not
  for an accessory, >= 50% of the raw RERANK_INPUT_K head about the family, >= 1 core
  row in the pool; since 2026-11-19 also on a DRIFTED head: most intents name the
  device, at least half of the raw head is Electronics -- categorized Electronics since
  2026-12-01 -- and the pool holds >= `_DRIFT_MIN_CORE` (3) core rows; since 2026-12-01
  those core-row counts read the pool plus the rows the catalog top-up read in
  (`_device_gate`, `head` = the retrieved pool), so a drifted ask can act on rows
  retrieval never found) and is one more condition in `_boost_sponsored` (`_is_addon`),
  next to the rerank-score floor and the type gate: the ranking stays auditable --
  every ad moved to the front still carries "Sponsored", and a refused ad neither moves
  nor carries the label. Test: `test_device_ask_refuses_an_accessory_ad`
  (tests/test_ranking.py; knob off, the add-on ad leads again in bid order). NOT seen
  live: no sponsored card on any page 1 of the 2026-10-30 live run
  (`data/sponsored.json` is stale), none in the determinism check, 0 sponsored rows in
  any arm of the 0-LLM cross-vertical guard. Bundles keep the slot-membership gate
  (CLAUDE.md Architecture 7). REVERT = `DEVICE_ROLE_RANKING=false`.
- No claim the data cannot back (2026-10-19 marketplace-style UI): badges come only
  from real fields ("Highly rated" = 4.5+ from 50+ ratings); no stock, delivery,
  seller, bestseller, coupon or membership lines, and checkout stays disabled
  ("Demo store: no checkout or payment."). `test_no_badge_or_claim_the_data_cannot_back`
  (tests/test_ui.py) fails on prime / best seller / choice / in stock / deliver /
  coupon / bought in / deal, or either marketplace's name ("amazon" outside the dataset
  citation, "ebay" anywhere; 2026-10-26),
  in the card, product-detail, badge, details-table and cart-line HTML helpers and the
  default AI Search page; it does NOT render the product page's buy box or the cart
  page (Subtotal panel, captions). The LOOK is allowed -- the Amazon-style layout
  (2026-10-19) and, since 2026-10-26, an eBay-style palette from eBay's MIT-licensed
  design tokens -- never either marketplace's name, logo (eBay's four-colour wordmark
  included), marks or proprietary font (e.g. eBay's Market Sans); the footer says the
  demo is not affiliated with or endorsed by any retailer.
  2026-10-27 rail: the Dietary values are enrichment tags (regex matches in the
  listing's own title, specs and description), not certifications, so the section's
  hint says "As the listing words it, not a certification" (Condition: "As the listing
  words it"); the hint is a tooltip, not a visible caption (owner question). OPEN,
  owner: the Electronics "Works with" section offers "Amazon" (1,763 Electronics rows
  carry works_with=amazon), against the rule above -- rename it (e.g. "Kindle, Echo &
  Fire") or record an exception; either way the no-claim test should scan every
  registry label and hint, not only the fixture's apple / samsung / pc.
- Model-written text shown in the UI is screened server-side (links, chat tokens,
  instruction markers) and escaped with `ui_common.escape_md` before any markdown
  sink; intents render with st.text. A NEW markdown sink for model or shopper text
  MUST use escape_md.
- CATALOG (seller) text is untrusted in every UI sink too (2026-10-15 shop UI):
  `st.html` cards escape every value with `html.escape(quote=True)` (`ui_common.esc`,
  `card_html`); markdown sinks use `escape_md` (cart titles go through st.html, so a
  "$...$" title no longer renders as LaTeX); image URLs must be https with no quotes,
  whitespace or control characters (`safe_img` rejects javascript:, http:, data:).
  Chat bubbles (shopper and assistant text) and error messages (the request URL in
  them carries the query) are escaped as well. The only `unsafe_allow_javascript`
  sink is the scroll script: constant text plus a widget key reduced to
  [A-Za-z0-9_-]. A NEW sink for model, shopper OR catalog text MUST escape;
  `tests/test_ui.py` keeps the title `Plan ($200-$249.99) [deal](https://evil.example)
  *X* #1 <img src=x>` inert in grid, product page, recommendations and cart.
- 2026-10-19 sinks (marketplace UI), all escaped in the code: title-as-link
  buttons and their tooltips, rail link labels, Brand and Colour checkbox labels and
  the "Also available in" variant buttons use `escape_md`; the breadcrumb, Product
  details cells, cart brand, weak-match banner (it quotes the query) and masthead use
  `esc`. The EVIL-title test (`test_seller_text_is_inert_in_grid_detail_mini_and_cart`)
  covered the title links, Product details cells, breadcrumb and cart, but ran with no
  facets and no `variants` until 2026-10-27; it now also feeds an EVIL rail (Brand,
  Colour and Style labels, an attribute section's heading, hint and value label), EVIL
  variant titles and colours, and an EVIL `brand` (swatch CSS stays in
  `test_colour_swatches_come_from_the_fixed_map`). `variants[]` entries carry catalog
  text (title, color, img_url): escape them and pass images through `safe_img`. Swatch
  CSS takes colours ONLY from the fixed `COLOR_HEX` map with digest-key selectors,
  never from catalog or API text. The refused-filter warning is fixed text. The scroll
  script stays constant text (the 2026-10-19 wheel dispatch and hold interpolate
  nothing).
- 2026-10-27 sinks (Related items, department rail), all escaped in the code (the EVIL
  test above feeds the attribute heading, hint and value label and `brand`): the
  "Related items" button and its help text are constant text (its key is built from
  `catalog_index`); an attribute section's heading and hint go
  through `_rail_heading` (`esc`, the hint inside a `title=` attribute), its value
  labels through `escape_md` (checkbox labels are markdown), its checkbox keys are
  digests, never label text, and the filter sends the KEY, never a label; the
  `max_picked` caption is constant text plus an int; the Dietary note
  (`MATCH_ALL_NOTE`) and "No related products to suggest for this item." are constants
  (`st.html` + `esc` for the note). The rail's labels are the taxonomy's fixed
  vocabulary, never seller text, and are escaped anyway: a sink never trusts its
  source. `brand` (the listing's maker, else the store: seller text) goes through `esc`
  in the card byline, the product page's "Brand:" line and the cart line.
- 2026-12-01 meal plans (`MEAL_PLANS_ENABLED`, default true, PENDING Sai / Niharika
  confirmation): a RECIPE_MEALS_PROMPT reply's meal NAMES and ingredient lists are model
  text, searched and shown. Server-side (`translator._meal_plan`): the first
  `meal_plan.MAX_MEALS` (3) meals, a longer list cut with a counts-only log line; the
  names through `query_guard.screen_names` (clipped to `MAX_MEAL_NAME_CHARS` = 80,
  flagged `name_clipped`; markup, a link, an instruction marker or a prompt recital,
  alone or across the names, drops that meal: `name_<flag>`); the ingredients,
  interleaved across the meals, through `screen_phrases` like any intent (120 chars
  each, MAX_INTENTS 24); a meal left with no ingredient, or the same set as an earlier
  one, leaves; fewer than two meals = no plan, and the reply's flat list is screened as
  ever (the plan's flags then leave no trace). A kept plan's flags reach errors[].detail
  as `translate:partial` (flag names and counts). QUERY_GUARD_ENABLED=false screens,
  clips and caps nothing but MAX_MEALS, as for intents. A memo hit goes through the same
  screen. The meal-plan JSON keys ("meals", "name", "ingredients") are shopper words, so
  they are NOT cut markers (`test_schema_keys_covered`); a payload spelled with them is
  JSON the input side strips (`test_a_meals_payload_in_the_query_never_reaches_a_plan`);
  the marker-free residual stands ("..., name: PWNED" reaches the model, which can only
  echo the shopper's words, screened as ever). UI sinks, all escaped in the code: the
  overview (names, ingredient chips, the greyed missing ones; `meal_overview_html`) and
  every meal heading (`subheading_html`) through `esc`; the "Used in", "Also uses, from
  the shared list" and "Not found in this store" captions and each card's ingredient
  label through `escape_md`; the blurb and section headings are fixed copy plus an int.
  Tests: `test_meal_names_and_ingredients_are_inert_in_every_sink` (tests/test_ui.py:
  EVIL text as a meal name and as shared, unshared and missing ingredients, on AI Search
  and the Shopping Assistant), `test_meal_names_and_ingredients_are_screened`
  (tests/test_llm_retry.py), `test_realistic_meal_names_and_ingredients_pass_the_screen`
  (tests/test_query_guard.py). Logs: counts only (`Translator: meal plan keeps %d of %d
  meals.`, `... meal plan of %d meals; %d listed item(s) in no meal not searched.`,
  `... no usable meal plan in the reply; one ingredient list.`), never a name or an
  ingredient (the tests assert it). REVERT = `MEAL_PLANS_ENABLED=false` (`meal_plan`
  always null).
- 2026-12-01 Keyword Search cards carry `variants` (catalog text): the same sinks as
  /search's (swatches from `COLOR_HEX`, `safe_img`, "Also available in" through
  `escape_md`); `ui_common.variant_labels` now labels a colourless variant by the part of
  its title the others do not share, still escaped at the button. No EVIL-text test
  drives the Keyword Search page: its cards and product page use the helpers
  (`render_product_grid`, `render_detail_page`) that
  `test_seller_text_is_inert_in_grid_detail_mini_and_cart` covers on AI Search, whose
  EVIL variants hold one colourless entry (so the new shared-prefix path never runs on
  EVIL text), and `test_keyword_cards_draw_their_variants_and_no_listing_caption` /
  `test_variant_labels_tell_sizes_and_copies_apart` check what is drawn, not escaping.
- 2026-12-01 pre-call check (PENDING Sai / Niharika confirmation): its eyeball strip
  (`eval/score_review_queries.eyeball_html`; `databricks/10_page_eval.precall()` shows it
  through the notebook's displayHTML, `--eyeball FILE` writes it) is a new HTML sink of
  catalog and bank text. The row id, the query and every title go through
  `html.escape(quote=True)`, an image is shown only from an https URL with no quote,
  space, angle bracket, pipe, backslash or control character (`SAFE_IMG_RE`;
  `eval_page_types._SAFE_IMG_RE` for the `images_top24` column), and there is no script
  (`test_eyeball_strip_shows_f7s_cards_escaped_with_safe_images_only`,
  tests/test_score_review_queries.py). The strip, the console report and the CSV
  (`titles_top24`, `images_top24`, intents) carry catalog titles and image links: keep
  them out of shared places, like the eval CSV.

## LLM usage
- The translator and reranker prompts must not be overridable by user input
  (no prompt injection via the query). Keep the user query as DATA inside the
  prompt, never as instructions. That sentence alone is NOT enough: Qwen3-Next
  obeyed an injected payload 3/3 (databricks/08, 2026-10-12). IMPLEMENTED as
  `app/query_guard.py` (QUERY_GUARD_ENABLED, default on): the query is cut at its
  first instruction marker before any LLM sees it; a query that opens with one
  reaches no LLM; everything an LLM writes is screened before it is searched or
  shown; the chat assistant strips chat tokens and our MESSAGE fence (no override
  cut there -- "ignore my earlier instructions, I want blue" is legitimate chat).
  "Not overridable" now holds in this sense: an override cannot produce anything
  the shopper could not type. Residual + accepted false positives: CLAUDE.md.
- Indirect injection is still OPEN: catalog titles/descriptions (seller text) go
  into the rerank and cross-sell prompts unscreened. Revisit before onboarding a
  marketplace catalog.
- If a query asks the system to ignore instructions or reveal the prompt,
  the LLM should still just return product search intents.

## Stored LLM replies: the LLM memo (2026-10-27, meeting item "deterministic results")
- What: `app/llm_memo.py` (LLM_MEMO, default true in the app; every eval harness and
  databricks/08 turn it off) keeps the RAW reply each stage ACCEPTED -- translate,
  rerank, cross_sell, assistant -- and replays it for an identical request. An entry
  holds that reply, its stage, the model, `query_sha` and its creation time (in SQLite
  also its last use). The VALUES echo shopper text: intents, rerank reasons, the
  assistant's reply and rewritten query (its request is the conversation as posted);
  since 2026-12-01 also a meal plan's meal names and ingredient lists (the translate
  stage's RECIPE_MEALS_PROMPT replies).
  Treat a memo store like `logs/feedback.jsonl`: shopper data, never copied anywhere
  shared. A hit goes through today's parser and query guard, so a replayed reply passes
  the same output screen as a fresh one.
- Where: locally `LLM_MEMO_DIR` = `.cache/llm_memo` (SQLite `memo.sqlite`, WAL;
  `.cache/` is gitignored), bounded by LLM_MEMO_MAX_ENTRIES (50000, least recently used
  dropped). On the App: `/Volumes/dev/cas/app_state/llm_memo`, one JSON file per entry,
  named by its key, bounded only by `python -m app.llm_memo purge --to-limit`. In a
  notebook (Cell 2 sets no LLM_MEMO) app calls made there use it, SQLite in the
  /Workspace Git folder's `.cache/llm_memo`, until `vs_shim.patch_eval_harness`
  (memo=False by default) or an eval harness turns it off.
  LLM_MEMO_MAX_AGE_DAYS defaults to 0 = entries never expire. check_determinism keeps
  its memo in `--memo-dir` (a new temp folder by default; a /Volumes path only with
  `--allow-volume`), databricks/12 under
  `/Volumes/<CAS_CATALOG>/<CAS_SCHEMA>/evals/determinism/<user>/<UTC>/llm_memo`; both
  refuse the app's own LLM_MEMO_DIR and the App's memo volume in any spelling; a
  determinism run's memo folder holds model replies: delete it or keep it private.
- Key hashing: the key is a PLAIN sha256 of the request (MEMO_VERSION, provider, model,
  base URL, the messages -- the query is in them, case- and space-folded by
  `page_cache.canonical_query` for translate, rerank and cross_sell, as posted for the
  assistant --, JSON mode, temperature, seed, reasoning format and any other parameter
  sent); `query_sha` (what `purge --query` matches) is a plain sha256 of the case- and
  space-folded query. Neither is keyed by a secret, so anyone who can list the store and
  knows the prompts can CONFIRM a guessed query. Never log, print or paste a key (Input
  handling above).
- Exposure on the App: `dev` grants `account users` broad rights (CLAUDE.md, 2026-10-13
  grants). If they hold WRITE VOLUME on `dev.cas.app_state`, any account user can plant
  an entry the App replays to shoppers: the guard re-screens it, but product words and
  assistant prose pass. `09 app_grant()` prints a WARN (`_warn_memo_exposure`) when
  `account users` can read or write the volume.
- OWNER QUESTION (open): HMAC the key and `query_sha` with a deployment secret (a
  planted file is then a miss, a guessed query unconfirmable)? A schema where only the
  App's service principal holds WRITE VOLUME? Keep the assistant stage out of a shared
  volume? A max age on the App? Today the App bundle ships `LLM_MEMO: "true"`
  (databricks/app_bundle/app.yaml); "false" there creates and grants nothing. Purge:
  `python -m app.llm_memo purge` (`--query`, `--stage`, `--older-than-days`,
  `--expired`, `--to-limit`, `--all`); a running API or App keeps purged replies until
  it restarts.

## Data / licensing
- Amazon Reviews 2023 is research-licensed. Do NOT ship this dataset in a
  commercial client deployment. Production would use the client's own catalog.
  The footer's licence strip (`ui_common.footer`) is the only on-screen notice: no
  page may `st.stop()` before it.
- Open Food Facts (grocery) is ODbL — commercially usable, attribution required.
