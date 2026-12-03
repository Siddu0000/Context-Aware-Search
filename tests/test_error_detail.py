"""Offline tests for error text: no provider account id, host, key or email in errors[],
/healthz, a 500's detail or a log line (2026-12-01).

Why: a live run on 2026-12-01 logged a Groq 429 whose message names the organisation
("Rate limit reached for model ... in organization `org_...`") in the translator's warning.
app/query_guard.py now summarises a PROVIDER's exception (openai, anthropic, google-genai,
httpx, databricks-sdk, mlflow ...) from its structured fields only -- type name, HTTP
status, the provider's error type and code -- and redact()s every message the repo or
Python wrote. llm_client.error_code returns only a safe token. safety.md: errors[].detail
and log lines carry flag names, counts and exception TYPES only.

No network, no LLM, no catalog: real openai / google-genai exception classes built on an
httpx.Response, duck-typed fakes for the SDKs not installed here (anthropic, databricks-sdk,
mlflow), fake generate_json at each call site. Runs under pytest
(`python -m pytest tests/test_error_detail.py`) or plainly (`python tests/test_error_detail.py`).
"""

import asyncio
import contextlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_ENABLED", "false")

import httpx  # noqa: E402
import openai  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi import HTTPException  # noqa: E402

import app.config as cfg  # noqa: E402
from app import llm_client, query_guard  # noqa: E402
from app.llm_client import LLMError, UnusableReply, error_code  # noqa: E402
from app.query_guard import error_detail, error_label, redact, safe_token  # noqa: E402

GROQ = "https://api.groq.com/openai/v1"
OPENAI = "https://api.openai.com/v1"
ORG_GROQ = "org_01hzq7c3kpe8rbw2xq5v9m4tyd"
ORG_OPENAI = "org-AbCdEfGhIjKlMnOpQrStUvWx"
REQ_ID = "req_01jdz9x7k2m4n6p8q0r1s3t5v7"
HOST = "adb-7855330416659580.0.azuredatabricks.net"
EMAIL = "jane.doe@example.com"
PRINCIPAL = "3f2b8c1e-9a7d-4e21-b5c3-0d9e8f7a6b5c"
# databricks_denied()'s summary: the code and the missing grant, read against closed lists
DENIED = "PermissionDenied (code PERMISSION_DENIED, missing USE_CATALOG, on catalog)"
# google_429()'s: "requests per minute" in its message is the window
GOOGLE = "ClientError: HTTP 429 (status RESOURCE_EXHAUSTED, limit RPM)"
# Nothing of these may reach errors[], /healthz, a 500 or a log line. Lower-cased checks
LEAKS = ("org_01hz", "org-abcd", "req_01j", "sk-proj", "****", "https:", "http:",
         "groq.com", "openai.com", "googleapis", "azuredatabricks", "adb-785", "7855330416659580",
         "jane.doe", "example.com", "123456789", "3f2b8c1e", "projects/1", "billing",
         "red shoes pwned", "failed_generation")


def assert_clean(*texts):
    for text in texts:
        low = str(text).lower()
        hits = [leak for leak in LEAKS if leak in low]
        assert not hits, (hits, text)


# ------------------------------------------------------------------ helpers
def status_error(status: int, body: dict, base: str = GROQ, headers: dict = None):
    """The openai SDK's own exception for an HTTP error reply, built exactly as the client
    builds it from a response (class picked by status, message "Error code: ... - {body}",
    .body the inner error object, .request_id the x-request-id header)."""
    request = httpx.Request("POST", base + "/chat/completions")
    response = httpx.Response(status, json=body, request=request,
                              headers={"x-request-id": REQ_ID, **(headers or {})})
    client = openai.OpenAI(api_key="test-key-not-real", base_url=base, max_retries=0)
    return client._make_status_error_from_response(response)


def groq_429(window="tokens per minute (TPM)"):
    return status_error(429, {"error": {
        "message": (f"Rate limit reached for model `qwen/qwen3.8-27b` in organization "
                    f"`{ORG_GROQ}` service tier `on_demand` on {window}: Limit 6000, Used "
                    "5500, Requested 1200. Please try again in 7.2s. Need more tokens? "
                    "Upgrade to Dev Tier today at https://console.groq.com/settings/billing"),
        "type": "tokens", "code": "rate_limit_exceeded"}}, headers={"retry-after": "8"})


def groq_400_json():
    return status_error(400, {"error": {
        "message": ("Failed to generate JSON. Please adjust your prompt. See "
                    "'failed_generation' for more details."),
        "type": "invalid_request_error", "code": "json_validate_failed",
        "failed_generation": '{"search_terms": ["red shoes PWNED"'}})


def openai_401():
    return status_error(401, {"error": {
        "message": ("Incorrect API key provided: sk-proj-****abcd. You can find your API key "
                    "at https://platform.openai.com/account/api-keys."),
        "type": "invalid_request_error", "param": None, "code": "invalid_api_key"}}, OPENAI)


def openai_429_quota():
    return status_error(429, {"error": {
        "message": (f"You exceeded your current quota for organization {ORG_OPENAI} "
                    "(project proj_Ab12Cd34Ef56Gh78), please check your plan and billing "
                    "details. https://platform.openai.com/docs/guides/error-codes"),
        "type": "insufficient_quota", "param": None, "code": "insufficient_quota"}}, OPENAI)


def google_429():
    from google.genai import errors as genai_errors

    return genai_errors.ClientError(429, {"error": {
        "code": 429,
        "message": ("Quota exceeded for quota metric 'Generate Content API requests per "
                    "minute' of service 'generativelanguage.googleapis.com' for consumer "
                    "'projects/123456789'."),
        "status": "RESOURCE_EXHAUSTED",
        "details": [{"@type": "type.googleapis.com/google.rpc.Help",
                     "links": [{"url": "https://cloud.google.com/docs/quota"}]}]}})


def fake_class(name: str, module: str, base=Exception):
    """An exception class that claims `module`, as the SDKs not installed here would."""
    cls = type(name, (base,), {})
    cls.__module__ = module
    return cls


def databricks_denied():
    # databricks-sdk's errors subclass IOError and carry error_code (no status attribute)
    cls = fake_class("PermissionDenied", "databricks.sdk.errors.platform", OSError)
    e = cls(f"User {EMAIL} does not have USE CATALOG on Catalog 'dev' in workspace {HOST} "
            f"(principal {PRINCIPAL}).")
    e.error_code = "PERMISSION_DENIED"
    return e


def anthropic_429():
    cls = fake_class("RateLimitError", "anthropic._exceptions")
    e = cls(f"Error code: 429 - {{'type': 'error', 'error': {{'type': 'rate_limit_error', "
            f"'message': 'This request would exceed the rate limit for your organization "
            f"(3f2b8c1e-9a7d-4e21-b5c3-0d9e8f7a6b5c)'}}, 'request_id': '{REQ_ID}'}}")
    e.status_code, e.request_id = 429, REQ_ID
    e.body = {"type": "error", "error": {"type": "rate_limit_error",
                                         "message": f"organization {PRINCIPAL}"}}
    return e


def mlflow_error():
    cls = fake_class("MlflowException", "mlflow.exceptions")
    e = cls(f"RESOURCE_DOES_NOT_EXIST: Experiment '/Users/{EMAIL}/cas' does not exist in "
            f"https://{HOST}/ml/experiments")
    e.error_code = "RESOURCE_DOES_NOT_EXIST"
    return e


class FakeLLM:
    """Stands in for a stage's generate_json: `reply(n)` gives the parsed reply of call n
    (1-based) or an exception to raise."""

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def __call__(self, prompt, temperature=0.2, **kw):
        self.calls += 1
        r = self.reply(self.calls)
        if isinstance(r, BaseException):
            raise r
        return json.loads(json.dumps(r))


@contextlib.contextmanager
def patched(obj, attrs: dict):
    old = {k: getattr(obj, k) for k in attrs}
    for k, v in attrs.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


@contextlib.contextmanager
def captured(name="app"):
    """Every record under `name`, all levels, formatted WITH any traceback (exc_info)."""
    records, fmt = [], logging.Formatter("%(levelname)s %(name)s %(message)s")

    class H(logging.Handler):
        def emit(self, record):
            records.append(fmt.format(record))

    log, handler = logging.getLogger(name), H(level=logging.DEBUG)
    old = log.level
    log.addHandler(handler)
    log.setLevel(logging.DEBUG)
    try:
        yield records
    finally:
        log.removeHandler(handler)
        log.setLevel(old)


@contextlib.contextmanager
def memo_off():
    with patched(cfg, {"LLM_MEMO": False}):
        yield


# ------------------------------------------------------------------ (a) the user's case
def test_the_live_case_org_and_request_ids_never_survive():
    # A provider-style exception whose message names the org and a request id, as the
    # 2026-12-01 translator warning did. Its class lives in openai's package
    cls = fake_class("RateLimitError", "openai._exceptions")
    e = cls(f"Error code: 429 - Rate limit reached in organization org_abc123 "
            f"(request id {REQ_ID}); see https://console.groq.com/settings/billing")
    e.status_code = 429
    detail = error_detail(e)
    assert detail == "RateLimitError: HTTP 429", detail
    assert "org_abc123" not in detail and REQ_ID not in detail
    assert error_code(e) == "429"
    assert_clean(detail, error_label(e), error_code(e))


# ------------------------------------------------------------------ (b) real openai errors
def test_real_openai_sdk_errors_keep_status_and_codes_only():
    cases = [
        (groq_429(), "RateLimitError: HTTP 429 (type tokens, code rate_limit_exceeded, "
                     "limit TPM, retry_after 8s)", "rate_limit_exceeded"),
        (groq_429("tokens per day (TPD)"), "RateLimitError: HTTP 429 (type tokens, code "
         "rate_limit_exceeded, limit TPD, retry_after 8s)", "rate_limit_exceeded"),
        (groq_400_json(), "BadRequestError: HTTP 400 (type invalid_request_error, code "
                          "json_validate_failed)", "json_validate_failed"),
        (openai_401(), "AuthenticationError: HTTP 401 (type invalid_request_error, code "
                       "invalid_api_key)", "invalid_api_key"),
        (openai_429_quota(), "RateLimitError: HTTP 429 (type insufficient_quota, code "
                             "insufficient_quota)", "insufficient_quota"),
    ]
    for e, want_detail, want_code in cases:
        # the raw text really does carry what must not leak
        assert ("org" in str(e) or "sk-proj" in str(e) or "failed_generation" in str(e)), e
        assert error_detail(e) == want_detail, (error_detail(e), want_detail)
        assert error_label(e) == want_detail          # the type is not repeated
        assert error_code(e) == want_code, error_code(e)
        assert_clean(error_detail(e), error_label(e), error_code(e))
    request = httpx.Request("POST", f"https://{HOST}/serving-endpoints/chat/invocations")
    for e, name in ((openai.APIConnectionError(request=request), "APIConnectionError"),
                    (openai.APITimeoutError(request=request), "APITimeoutError")):
        assert error_detail(e) == name and error_code(e) == name, (error_detail(e), error_code(e))


def test_an_unsafe_provider_code_falls_back_to_the_status_then_the_class():
    cls = fake_class("APIStatusError", "openai._exceptions")
    e = cls("whatever")
    e.code, e.status_code = f"limit for {ORG_GROQ}", 429
    assert error_code(e) == "429"
    e.status_code = None
    assert error_code(e) == "APIStatusError"
    e.code = ORG_GROQ                       # a "safe" shape that redact() would change
    assert error_code(e) == "APIStatusError" and error_detail(e) == "APIStatusError"
    assert safe_token("rate_limit_exceeded") == "rate_limit_exceeded"
    assert safe_token(429) == "429" and safe_token(True) is None and safe_token(None) is None
    assert safe_token("two words") is None and safe_token("x" * 65) is None


# ------------------------------------------------------------------ (c) (d) other SDKs
def test_google_databricks_anthropic_and_mlflow_errors_are_summarised():
    g = google_429()
    assert "projects/123456789" in str(g)
    assert error_detail(g) == GOOGLE, error_detail(g)
    assert error_code(g) == "429"
    d = databricks_denied()
    assert error_detail(d) == DENIED, error_detail(d)
    assert error_code(d) == "PermissionDenied"
    a = anthropic_429()
    assert error_detail(a) == "RateLimitError: HTTP 429 (type rate_limit_error)", error_detail(a)
    assert error_code(a) == "429"
    m = mlflow_error()
    assert error_detail(m) == "MlflowException (code RESOURCE_DOES_NOT_EXIST)", error_detail(m)
    httpx_err = httpx.ConnectError(f"[Errno 11001] getaddrinfo failed for {HOST}")
    assert error_detail(httpx_err) == "ConnectError"
    for e in (g, d, a, m, httpx_err):
        assert_clean(error_detail(e), error_label(e), error_code(e))


# ------------------------------------------------------------------ (e) repo messages
def test_the_repos_own_messages_are_unchanged_except_identifiers():
    assert error_detail(LLMError("boom 503")) == "boom 503"
    assert error_code(LLMError("boom 503")) == "503"
    assert error_label(LLMError("boom 503")) == "LLMError: boom 503"
    e = UnusableReply("LLM returned invalid JSON: '{\"ranked\": [{\"idx\": 0, \"score\": 500'")
    assert error_detail(e) == "LLM returned invalid JSON (reply withheld)"
    assert error_code(e) == "LLMError"
    e = UnusableReply("qwen/qwen3.8-27b reply truncated (hit max_tokens).")
    assert error_detail(e) == "qwen/qwen3.8-27b reply truncated (hit max_tokens)."
    assert error_detail(RuntimeError("Error code: 429 - rate limit reached")) == \
        "Error code: 429 - rate limit reached"
    assert error_code(RuntimeError("Error code: 429 - rate limit reached")) == "429"
    assert error_detail(TimeoutError()) == "" and error_label(TimeoutError()) == "TimeoutError"
    assert error_detail(LLMError("Bad shape: reply is list")) == "Bad shape: reply is list"
    for flags in ((("json", "marker"), ("link", "link", "over_cap")), ((), ("prompt_leak",))):
        text = query_guard.describe(*flags)
        assert redact(text) == text, text
    # a repo message naming a host or a URL: the sentence stays, the host goes
    host_error = LLMError(f"no answer from https://{HOST}/serving-endpoints (host {HOST}).")
    assert error_detail(host_error) == "no answer from <url> (host <host>).", \
        error_detail(host_error)
    # a builtin raised by a library (databricks-sdk's config ValueError) is redacted too
    config = ValueError(f"default auth: cannot configure default credentials. Config: "
                        f"host=https://{HOST}, client_id={PRINCIPAL}, user {EMAIL}")
    assert_clean(error_detail(config))
    assert error_detail(config).startswith("default auth: cannot configure default credentials")
    # the cap still holds, after redaction
    assert len(error_detail(RuntimeError("x " * 500))) == query_guard.MAX_ERROR_DETAIL_CHARS


# ------------------------------------------------------------------ (f) the call sites
def test_every_llm_call_site_logs_and_reports_no_provider_text():
    import app.assistant as asst
    import app.recommendations as recs
    import app.reranker as rr
    import app.translator as tr

    want = ("RateLimitError: HTTP 429 (type tokens, code rate_limit_exceeded, limit TPM, "
            "retry_after 8s)")
    anchor = {"Product_title": "Red Shoe", "categ_lvl2_name": "Shoes"}
    cands = [{"Product_title": f"Shoe {i}"} for i in range(3)]

    def unusable_then_429(empty):
        return lambda n: empty if n == 1 else groq_429()

    def db_down(*a, **k):
        raise databricks_denied()

    errs: dict = {}
    with memo_off(), captured() as logs:
        # translator: an unusable reply, the one retry, then the provider's 429
        errs["translate"] = []
        with patched(tr, {"generate_json": FakeLLM(unusable_then_429({"search_terms": []}))}):
            out = tr.understand_query("red shoes", errors=errs["translate"])
        assert out["intents"] == ["red shoes"]
        # reranker: the same
        errs["rerank"] = []
        with patched(rr, {"generate_json": FakeLLM(unusable_then_429({"ranked": []}))}):
            rr.rerank("red shoes", cands, top_k=3, errors=errs["rerank"])
        # assistant
        errs["assistant"] = []
        with patched(asst, {"generate_json": FakeLLM(lambda n: groq_429())}):
            asst.interpret("warm socks", errors=errs["assistant"])
        # cross-sell, then recommend()'s own failure (a Databricks error past the stage)
        errs["cross_sell"] = []
        with patched(recs, {"generate_json": FakeLLM(lambda n: groq_429())}):
            assert recs._complementary_phrases("red shoes", anchor, 3, errs["cross_sell"]) == []
        with patched(recs, {"generate_json": FakeLLM(lambda n: groq_429()),
                            "search_products": db_down, "_embedding_fallback": db_down}):
            errs["recommend"] = recs.recommend("red shoes", [anchor], use_llm=True)["errors"]
    for stage in ("translate", "rerank", "assistant", "cross_sell"):
        assert [(e["stage"], e["code"], e["detail"]) for e in errs[stage]] == \
            [(stage, "rate_limit_exceeded", want)], errs[stage]
    assert [(e["stage"], e["code"], e["detail"]) for e in errs["recommend"]] == [
        ("cross_sell", "rate_limit_exceeded", want),
        ("recommend", "PermissionDenied", DENIED),
    ], errs["recommend"]
    for line in ("Translator failed [mode=query_expansion] (" + want + ").",
                 "Rerank failed (" + want + ").", "Assistant interpret failed (" + want + ")",
                 "Complementary-phrase LLM call failed (" + want + ").",
                 f"recommend() failed ({DENIED})"):
        assert any(line in m for m in logs), (line, logs)
    assert any("general prompt reply unusable" in m for m in logs), logs
    assert any("Rerank: reply unusable" in m for m in logs), logs
    assert_clean(*logs, *[json.dumps(v) for v in errs.values()])


# ------------------------------------------------------------------ (g) health, 500s
def test_startup_checks_index_health_and_healthz_carry_no_identifiers():
    import app.main as main
    from app import device_catalog, llm_memo, search, vector_search

    def index_down(name=None):
        raise databricks_denied()

    def embed_down(texts, batch=False):
        raise openai_401()

    def llm_down(*a, **k):
        raise groq_429()

    with patched(vector_search, {"index_info": index_down}):
        health = vector_search.index_health(10)
    assert health == {"ok": False, "index": cfg.VS_INDEX,
                      "detail": DENIED}, health

    class Engine:
        def index(self, df):
            pass

    saved = (main._startup_checks, main._effective_config, main._keyword_engine)
    try:
        with memo_off(), patched(cfg, {"SEARCH_BACKEND": "databricks"}), \
                patched(vector_search, {"index_info": index_down, "embed_texts": embed_down}), \
                patched(llm_client, {"generate_json": llm_down,
                                     "get_llm_client": lambda: SimpleNamespace()}), \
                patched(main, {"load_index": lambda: None, "KeywordSearchEngine": Engine,
                               "get_dataframe": lambda: pd.DataFrame({"x": [1]})}), \
                patched(main.tracking, {"enable_autolog": lambda: None}), \
                patched(device_catalog, {"warm": lambda df: (0, 0)}), \
                patched(llm_memo, {"startup_check": lambda: {"ok": True, "detail": "off"}}), \
                patched(search, {"catalog_fingerprint": lambda: "fp0123456789"}), \
                captured("app") as logs:

            async def boot():
                async with main.lifespan(main.app):
                    pass

            asyncio.run(boot())
            served = main.healthz()
        checks = served["checks"]
        assert checks["index"]["detail"] == DENIED, checks
        assert checks["embedding"] == {"ok": False, "detail": (
            "AuthenticationError: HTTP 401 (type invalid_request_error, code invalid_api_key)")}
        assert checks["llm"]["detail"].startswith("RateLimitError: HTTP 429 (type tokens"), checks
        assert any(m.endswith("Start-up check index FAILED: " + DENIED) for m in logs), logs
        # The "Effective config" line carries the CONFIGURED base URL by design (a
        # setting, not an error: safety.md); every other line is checked
        assert_clean(json.dumps(served["checks"]),
                     *[m for m in logs if "Effective config:" not in m])
    finally:
        main._startup_checks, main._effective_config, main._keyword_engine = saved


def test_a_500_and_the_stats_page_carry_no_identifiers():
    import app.main as main

    def pool_down(*a, **k):
        raise databricks_denied()

    def route_down(*a, **k):
        raise RuntimeError(f"index query failed at https://{HOST}/api/2.0/vector-search for "
                           f"{EMAIL}")

    params = dict(query="red shoes", top_k=12, page=1, rerank=True, recommend=False,
                  sponsored=False, translator_mode=None)
    with memo_off(), patched(main, {"_pool_once": pool_down}), captured("app") as logs:
        try:
            main.search(**params)
            raise AssertionError("no 500")
        except HTTPException as e:
            assert e.status_code == 500
            assert e.detail == DENIED, e.detail
    with memo_off(), patched(main, {"_keyword_engine": object(), "hybrid_route": route_down}), \
            captured("app") as logs2:
        try:
            main.unified_search(query="red shoes", top_k=12, min_coverage=0.75, rerank=True,
                                sponsored=False)
            raise AssertionError("no 500")
        except HTTPException as e:
            assert e.status_code == 500
            assert e.detail == "RuntimeError: index query failed at <url> for <email>", e.detail
    # what failed and where, never a traceback (it would end with the message)
    assert any(m.startswith(f"ERROR app.main Search failed ({DENIED}) at ") and "main.py:" in m
               for m in logs), logs
    assert any("Unified search failed (RuntimeError: index query failed at <url> for "
               "<email>) at " in m for m in logs2), logs2
    assert not any("Traceback" in m for m in logs + logs2)
    assert_clean(*logs, *logs2)
    with patched(main, {"LLM_PROVIDER": "gemini"}), \
            patched(llm_client, {"get_llm_client": lambda: (_ for _ in ()).throw(google_429())}):
        stats = main.stats()
    assert stats["gemini_keys"] == {"error": GOOGLE}
    assert_clean(json.dumps(stats))


def test_tracking_logs_an_mlflow_failure_without_its_message():
    from app import tracking

    class Broken:
        def set_attributes(self, attributes):
            raise mlflow_error()

    with captured("app.tracking") as logs:
        tracking.set_span_attributes(Broken(), {"x": 1})
    assert logs == ["DEBUG app.tracking MLflow span attributes failed (MlflowException (code "
                    "RESOURCE_DOES_NOT_EXIST))."], logs


# ------------------------------------------------------------------ (h) redact()
REDACTED = [
    (f"in organization `{ORG_GROQ}` service tier", "in organization `<org>` service tier"),
    (f"for organization {ORG_OPENAI}, please", "for organization <org>, please"),
    ("project proj_Ab12Cd34Ef56Gh78", "project <project>"),
    (f"request id {REQ_ID}", "request id <id>"),
    ("'x-request-id': 'abc-123'", "'x-request-id': '<id>'"),
    ("request_id=9f8e7d6c", "request_id=<id>"),
    ("Incorrect API key provided: sk-proj-****abcd.", "Incorrect API key provided: <key>."),
    ("key sk-abc12*********************wxyz", "key <key>"),
    ("gsk_abcdefghijklmnop1234567890ABCDEF", "<key>"),
    ("sk-ant-api03-AbCdEf123456", "<key>"),
    ("AIzaSyA1234567890abcdefghijklmnopqrstuv", "<key>"),
    # a fake token built in two pieces: GitHub push protection reads a whole
    # 'dapi' + 32-hex literal as a live Databricks token and blocks the push
    ("dapi" + "0123456789abcdef0123456789abcdef-2", "<key>"),
    ("token ya29.a0AfH6SMBabcdefghijklmnop", "token <key>"),
    ("Authorization: Bearer abcdef1234567890", "Authorization: Bearer <key>"),
    ("api_key=hunter2", "api_key=<key>"),
    ("see https://console.groq.com/settings/billing now", "see <url> now"),
    ("Upgrade at https://console.groq.com/settings/billing.", "Upgrade at <url>."),
    (f"host {HOST}:443", "host <host>"),
    ("eastus-c3.azuredatabricks.net", "<host>"),
    ("dbc-1a2b3c4d-5e6f.cloud.databricks.com", "<host>"),
    ("myres.openai.azure.com", "<host>"),
    (f"user {EMAIL} lacks", "user <email> lacks"),
    ("consumer 'projects/123456789'", "consumer 'projects/<id>'"),
    ("projects/my-proj-42/locations/us-central1", "projects/<id>/locations/us-central1"),
    (f"principal {PRINCIPAL}", "principal <id>"),
    ("User 1234567890123456 does not have", "User <id> does not have"),
    ("workspace 7855330416659580", "workspace <id>"),
    ("digest e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "digest <id>"),
    ("chatcmpl-AbC123xyz", "<id>"),
    # each rule on its own (no keyword or prefix rule catches these first)
    ("Incorrect API key provided: abcd****wxyz.", "Incorrect API key provided: <key>."),
    (f"trace {PRINCIPAL} done", "trace <id> done"),
    ("quota for consumer 123456789012 exceeded", "quota for consumer <id> exceeded"),
    # review round (2026-12-01): URL-encoded emails, dotted masked keys, Entra / Azure AI
    # hosts, upper-case prefixed ids, name keys, cluster and warehouse ids, Basic creds
    ("token for jane.doe%40example.com expired", "token for <email> expired"),
    ("/Workspace/Users/jane.doe%40example.com/cas-app", "/Workspace/Users/<email>/cas-app"),
    ("key sk-proj-...wxyz was revoked", "key <key> was revoked"),
    ("key sk-ant-...AbCd was revoked", "key <key> was revoked"),
    ("directory 'contoso.onmicrosoft.com'", "directory '<host>'"),
    ("myres.cognitiveservices.azure.com", "<host>"),
    ("proj.services.ai.azure.com and gw.azure-api.net", "<host> and <host>"),
    ("limit for ORG_01HXABCDEF reached", "limit for <org> reached"),
    ("Config: username=jdoe, principal_name: cas-app-sp", "Config: username=<id>, principal_name: <id>"),
    ("cluster 0601-182128-dcbte59m is terminated", "cluster <id> is terminated"),
    ("warehouse abcdef1234567890 is stopped", "warehouse <id> is stopped"),
    ("Authorization: Basic dXNlcjpwYXNz", "Authorization: Basic <key>"),
    ("/Users/jane.doe@example.com/cas-evals", "/Users/<email>/cas-evals"),
]
UNCHANGED = [
    "qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b",
    "databricks-qwen3-next-80b-a3b-instruct", "system.ai.qwen3-next-80b-a3b-instruct",
    "system.ai.gte-large-en", "databricks-gte-large-en", "thenlper/gte-small",
    "claude-sonnet-5", "claude-3-5-sonnet@20240620", "meta-llama/Llama-3.3-70B-Instruct",
    "gpt-4o-mini-2024-07-18", "gemini-2.5-flash", "text-embedding-3-small",
    "LLM returned invalid JSON (reply withheld)", "LLMError", "UnprocessableEntityError",
    "qwen/qwen3.8-27b reply truncated (hit max_tokens).", "Reranker returned no valid indices.",
    "Bad search_terms shape (dict)", "Grounding search failed (TimeoutError)",
    "OPENAI_API_KEY not set (a Databricks App uses OPENAI_AUTH=databricks).",
    "catalog_index in /Volumes/dev/cas/raw/app_catalog.csv is not dense 0..N-1.",
    "Limit 6000, Used 5500, Requested 1200. Please try again in 7.2s.",
    "RateLimitError: HTTP 429 (type tokens, code rate_limit_exceeded, limit TPM)",
    "user does not have permission", "request id missing", "org-wide policy", "sk-learn",
    "Bearer authentication failed", "prompts_sha 0af957a6337a", "secret instructions spy kit",
    "a long word: pneumonoultramicroscopicsilicovolcanoconiosis", "1,486 MB in 32 s",
    "breathable outfit for a humid day", "*** note ***",
    # product lines and words the review round's rules must leave alone
    "SR Women's Basic 3/4 Sleeve Open Cardigan", "Basic 2019", "Basic 59FIFTY",
    "IronKey Basic D250", "Defender Basic 16 GB", "Basic Collection tee", "User-Agent",
    "username is required", "REQ_ABC missing", "/Shared/cas-evals", "a.k.a...", "sk-...",
    "PERMISSION_DENIED", "RESOURCE_EXHAUSTED", "rate_limit_exceeded",
]


def test_redact_table():
    for text, want in REDACTED:
        assert redact(text) == want, (text, redact(text), want)
        assert redact(want) == want, want                 # a fixed point
    for text in UNCHANGED:
        assert redact(text) == text, (text, redact(text))
    assert redact("") == "" and redact(None) == ""


def test_redact_is_linear_on_adversarial_input():
    inputs = ["a" * 20000, "1" * 20000, "a@" * 10000, "a." * 10000 + "@", "sk-" * 7000,
              "*" * 20000, "a***" * 5000, "user " * 4000, "request id " * 2000,
              "bearer " * 3000, "x" + "-a" * 10000, "adb-" + "1" * 20000, "https:/" * 3000,
              "a.b" * 7000, "org_" * 5000, "projects/" * 3000, ("0" * 8 + "-") * 2500,
              " " * 20000, "user" + " " * 20000 + "!", "a.a" * 6000 + ".azuredatabricks",
              "@" * 20000, "a@b." * 5000, ("x" * 23 + "1-") * 800,
              "organization " + "`" * 20000, "api_key" + " " * 20000 + "=x",
              "a%40" * 5000, "a%40b." * 3300, "%40" * 6600 + "a.com", "sk-proj-" + "." * 20000,
              "username=" * 2200, "0601-" * 4000, "f" * 20000 + "1", "basic " + "aB" * 9990]
    t0 = time.perf_counter()
    for text in inputs:
        start = time.perf_counter()
        redact(text)
        assert time.perf_counter() - start < 1.0, text[:20]
    assert time.perf_counter() - t0 < 3.0
    # error_detail bounds what it reads: a megabyte of message costs no more
    t0 = time.perf_counter()
    assert len(error_detail(RuntimeError("org_" * 250000))) <= query_guard.MAX_ERROR_DETAIL_CHARS
    assert time.perf_counter() - t0 < 1.0


# ------------------------------------------------------------------ review round (2026-12-01)
# A file name inside an installed package, as databricks-sdk's own frames carry
SDK_FILE = os.path.join("venv", "Lib", "site-packages", "databricks", "sdk", "oauth.py")


def sdk_function(source: str, name: str):
    """A function whose frames claim to be databricks-sdk's (compiled under its file name),
    raising what the SDK raises: plain built-ins carrying the identity provider's reply."""
    scope: dict = {}
    exec(compile(source, SDK_FILE, "exec"), scope)
    return scope[name]


IDP_REPLY = (f"invalid_client: AADSTS7000215: Invalid client secret for app 'cas-app-sp' in "
             f"directory 'contoso.onmicrosoft.com'; user jdoe, workspace ws-cas-prod, {EMAIL}")
SDK_NEEDLES = ("cas-app-sp", "contoso", "jdoe", "ws-cas-prod", "aadsts")
retrieve_token = sdk_function(
    "def retrieve_token(reply):\n"
    "    try:\n"
    "        raise ValueError(reply)\n"
    "    except Exception as e:\n"
    "        raise NotImplementedError(f'Not supported yet: {e}')\n", "retrieve_token")
call_back = sdk_function("def call_back(fn):\n    return fn()\n", "call_back")


def test_a_builtin_raised_inside_a_package_is_summarised():
    # databricks-sdk raises plain built-ins with the IdP's reply; the class alone said "ours"
    try:
        retrieve_token(IDP_REPLY)
        raise AssertionError("no raise")
    except NotImplementedError as e:
        assert error_detail(e) == "NotImplementedError (cause ValueError)", error_detail(e)
        assert error_label(e) == error_detail(e)
        assert_clean(error_detail(e), error_code(e))
        assert not any(n in error_detail(e).lower() for n in SDK_NEEDLES)
    # the same built-in raised by the test (or the repo) keeps its message, redacted
    try:
        raise ValueError(f"cannot read the catalog for {EMAIL}")
    except ValueError as e:
        assert error_detail(e) == "cannot read the catalog for <email>", error_detail(e)
    # the repo's own built-in, raised in a callback a package calls, stays the repo's
    from app import attributes

    try:
        call_back(lambda: attributes.parse_filters({"category": 5}))
        raise AssertionError("no raise")
    except ValueError as e:
        assert error_detail(e) == "category must be a comma-separated string or a list of them"
    # ... and end to end: the /search 500 and index_health
    import app.main as main
    from app import vector_search

    def sdk_down(*a, **k):
        retrieve_token(IDP_REPLY)

    with memo_off(), patched(main, {"_pool_once": sdk_down}), captured("app") as logs:
        try:
            main.search(query="red shoes", top_k=12, page=1, rerank=True, recommend=False,
                        sponsored=False, translator_mode=None)
            raise AssertionError("no 500")
        except HTTPException as e:
            assert e.detail == "NotImplementedError (cause ValueError)", e.detail
    with patched(vector_search, {"index_info": sdk_down}):
        assert vector_search.index_health(10)["detail"] == "NotImplementedError (cause ValueError)"
    # where it was raised still reaches the log: the frame trail, file names only
    assert any("Search failed (NotImplementedError (cause ValueError)) at " in m
               and m.endswith("oauth.py:5 retrieve_token") for m in logs), logs
    assert_clean(*logs)
    assert not any(n in m.lower() for m in logs for n in SDK_NEEDLES)


def test_the_500_frame_trail_has_no_directories():
    # a full path names the local user (C:\Users\<name>\...): basenames only
    import app.main as main

    def pool_down(*a, **k):
        raise databricks_denied()

    with memo_off(), patched(main, {"_pool_once": pool_down}), captured("app") as logs:
        try:
            main.search(query="red shoes", top_k=12, page=1, rerank=True, recommend=False,
                        sponsored=False, translator_mode=None)
        except HTTPException:
            pass
    trails = [m.split(") at ", 1)[1] for m in logs if "Search failed" in m]
    assert trails and not any("/" in t or "\\" in t for t in trails), trails


def test_a_cut_never_shows_half_an_identifier():
    # error_detail reads 4000 characters: a token running past the cut is dropped whole
    # (half an email or a host matches no rule), and the URL before it shrinks to <url>
    for text, gone in (
            ("https://" + "a" * (4000 - 8 - 14) + f" {EMAIL} rest", "jane"),
            ("https://files.example/presigned?sig=" + "A" * 3940 + f" owner {EMAIL}", "jane"),
            ("https://" + "b" * 3960 + f" host {HOST}", "adb-"),
    ):
        detail = error_detail(ValueError(text))
        assert gone not in detail, detail
        assert_clean(detail)
    # a token that ends AT the cut is whole, so it stays
    assert error_detail(ValueError("https://" + "a" * 3986 + " owner tail")) == "<url> owner"
    assert error_detail(RuntimeError("x" * 5000)) == ""   # one token past the cut: nothing


def test_databricks_bodies_through_the_openai_sdk_keep_their_codes():
    # Databricks serving and Unity Gateway reply {"error_code", "message"}; the openai SDK
    # keeps that as .body with .code / .type None. The code, the missing grant, the window
    # and the known refusals come back as constants; the message never does
    gw = f"https://{HOST}/ai-gateway/mlflow/v1"
    cases = [
        (403, {"error_code": "PERMISSION_DENIED", "message": (
            "PERMISSION_DENIED: Pay-per-token access to databricks-qwen3-next-80b-a3b-instruct "
            "is disabled in this workspace. Please use Unity Gateway.")},
         "PermissionDeniedError: HTTP 403 (code PERMISSION_DENIED, hint unity_gateway_required)"),
        (403, {"error_code": "PERMISSION_DENIED", "message": (
            f"PERMISSION_DENIED: User {PRINCIPAL} does not have CAN QUERY on serving endpoint "
            "databricks-qwen3-next-80b-a3b-instruct.")},
         "PermissionDeniedError: HTTP 403 (code PERMISSION_DENIED, missing CAN_QUERY, "
         "on serving_endpoint)"),
        (403, {"error_code": "PERMISSION_DENIED", "message": (
            f"User {EMAIL} does not have EXECUTE on Function 'system.ai.gte-large-en'.")},
         "PermissionDeniedError: HTTP 403 (code PERMISSION_DENIED, missing EXECUTE, on function)"),
        (400, {"error_code": "BAD_REQUEST",
               "message": 'Invalid request: json: unknown field "seed"'},
         "BadRequestError: HTTP 400 (code BAD_REQUEST, hint unknown_field_seed)"),
        (429, {"error_code": "REQUEST_LIMIT_EXCEEDED", "message": (
            "REQUEST_LIMIT_EXCEEDED: Exceeded workspace input tokens per minute rate limit for "
            f"databricks-qwen3-next-80b-a3b-instruct in {HOST}.")},
         "RateLimitError: HTTP 429 (code REQUEST_LIMIT_EXCEEDED, limit ITPM)"),
        (404, {"error_code": "ENDPOINT_NOT_FOUND",
               "message": "No API found for 'POST /ai-gateway/mlflow/v1/chat/completions'"},
         "NotFoundError: HTTP 404 (code ENDPOINT_NOT_FOUND)"),
        (401, {"error_code": "401", "message": f"Credential was not sent. [ReqId: {PRINCIPAL}]"},
         "AuthenticationError: HTTP 401"),
    ]
    for status, body, want in cases:
        e = status_error(status, body, gw)
        assert error_detail(e) == want, (error_detail(e), want)
        assert error_code(e) == str(status), error_code(e)     # unchanged: the status
        assert_clean(error_detail(e), error_label(e), error_code(e))
    # llm_client's JSON-mode / temperature fallbacks read the RAW message (never shown):
    # routing them through error_detail would make every such model fall back
    js = status_error(400, {"error_code": "BAD_REQUEST", "message": (
        "Response format type json_object is not supported for this model")}, gw)
    temp = status_error(400, {"error_code": "BAD_REQUEST", "message": (
        "claude-sonnet-5 does not support the temperature parameter")}, gw)
    assert llm_client._rejects_json_mode(js) and not llm_client._rejects_temperature(js)
    assert llm_client._rejects_temperature(temp) and not llm_client._rejects_json_mode(temp)
    assert error_detail(js).endswith("(code BAD_REQUEST, hint json_mode_unsupported)")
    assert error_detail(temp).endswith("(code BAD_REQUEST, hint temperature_unsupported)")
    # Gemini's per-day quota: the window from its QuotaFailure quotaId
    from google.genai import errors as genai_errors

    g = genai_errors.ClientError(429, {"error": {
        "code": 429, "status": "RESOURCE_EXHAUSTED",
        "message": "You exceeded your current quota, consumer 'projects/123456789'.",
        "details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
            {"quotaMetric": "generativelanguage.googleapis.com/generate_requests",
             "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}})
    assert error_detail(g) == "ClientError: HTTP 429 (status RESOURCE_EXHAUSTED, limit RPD)"
    assert_clean(error_detail(g))


def test_an_id_in_a_code_field_is_not_a_code():
    # a code is an enum word; letters mixed with digits there are more likely an id
    for value in ("ORG01HZQ7C3KPE8", "a1b2c3d4e5f6a7b8", "10.20.30.40", "E1001"):
        e = status_error(429, {"error": {"message": "x", "type": value, "code": value}})
        assert error_detail(e) == "RateLimitError: HTTP 429", error_detail(e)
        assert error_code(e) == "429", error_code(e)
    e = status_error(429, {"error": {"message": "x", "type": "myres.cognitiveservices.azure.com",
                                     "code": "rate_limit_exceeded"}})
    assert error_detail(e) == "RateLimitError: HTTP 429 (code rate_limit_exceeded)"
    assert query_guard.safe_code("PERMISSION_DENIED") == "PERMISSION_DENIED"
    assert query_guard.safe_code(429) == "429" and query_guard.safe_code("x1") is None


def test_status_less_failures_name_their_cause_and_http_errors_their_status():
    import socket

    def unreachable(request):
        try:
            raise socket.gaierror(11001, "getaddrinfo failed")
        except socket.gaierror as err:
            raise httpx.ConnectError(f"[Errno 11001] getaddrinfo failed for {HOST}",
                                     request=request) from err

    def stalled(request):
        raise httpx.ReadTimeout(f"read timed out from {HOST}", request=request)

    for handler, want in ((unreachable, "APIConnectionError (cause ConnectError < gaierror)"),
                          (stalled, "APITimeoutError (cause ReadTimeout)")):
        client = openai.OpenAI(api_key="test-key-not-real", base_url=f"https://{HOST}/v1",
                               max_retries=0,
                               http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        try:
            client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
            raise AssertionError("no raise")
        except openai.APIError as e:
            assert error_detail(e) == want, error_detail(e)
            assert error_code(e) == type(e).__name__
            assert_clean(error_detail(e))
    # httpx / requests status errors carry the status on .response only
    request = httpx.Request("GET", f"https://{HOST}/api/2.0/fs/files/Volumes/dev/cas/raw/x.csv")
    try:
        httpx.Response(403, request=request).raise_for_status()
    except httpx.HTTPStatusError as e:
        assert error_detail(e) == "HTTPStatusError: HTTP 403", error_detail(e)
        assert_clean(error_detail(e), error_code(e))
    # a standard-library class the repo hit keeps its (Python-written) message
    assert error_detail(json.JSONDecodeError("Expecting value", "", 0)) == \
        "Expecting value: line 1 column 1 (char 0)"


def test_the_openai_auth_error_names_kinds_of_host_never_the_host():
    from app import vector_search

    regional = "https://eastus-c3.azuredatabricks.net"
    workspace = f"https://{HOST}"
    want = ("OPENAI_AUTH=databricks: OPENAI_BASE_URL must be the SDK host + /ai-gateway/mlflow/v1 "
            "or + /serving-endpoints (SDK host: {}; OPENAI_BASE_URL: {}).")
    for sdk_host, base, kinds in (
            (regional, workspace + "/ai-gateway/mlflow/v1",
             ("another Databricks host", "a workspace URL (adb-<id>)")),
            (workspace, regional + "/serving-endpoints",
             ("a workspace URL (adb-<id>)", "another Databricks host")),
            (workspace, GROQ, ("a workspace URL (adb-<id>)", "not Databricks")),
            (workspace, workspace, ("a workspace URL (adb-<id>)", "the SDK host, no path")),
            ("", workspace + "/serving-endpoints", ("unset", "a workspace URL (adb-<id>)"))):
        sdk = SimpleNamespace(config=SimpleNamespace(host=sdk_host))
        with patched(vector_search, {"_workspace_client": lambda batch=False: sdk}), \
                patched(cfg, {"OPENAI_BASE_URL": base}):
            try:
                llm_client._databricks_token_provider()
                raise AssertionError("no raise")
            except LLMError as e:
                assert error_detail(e) == want.format(*kinds), error_detail(e)
                assert str(e) == want.format(*kinds)          # the message itself names none
                assert_clean(str(e))
    # on the workspace host the token provider is handed out, as before
    sdk = SimpleNamespace(config=SimpleNamespace(
        host=workspace, authenticate=lambda: {"Authorization": "Bearer t0k3n"}))
    with patched(vector_search, {"_workspace_client": lambda batch=False: sdk}), \
            patched(cfg, {"OPENAI_BASE_URL": workspace + "/ai-gateway/mlflow/v1"}):
        assert llm_client._databricks_token_provider()() == "t0k3n"


@contextlib.contextmanager
def root_records(level=logging.INFO):
    """Every record that reaches the ROOT logger at `level` (what uvicorn_log.json and the
    App's basicConfig write), with app.main imported (its logger levels applied)."""
    import app.main  # noqa: F401 -- pins the httpx / httpcore loggers

    records, fmt = [], logging.Formatter("%(levelname)s %(name)s %(message)s")

    class H(logging.Handler):
        def emit(self, record):
            records.append(fmt.format(record))

    root, handler = logging.getLogger(), H(level=logging.DEBUG)
    old = root.level
    root.addHandler(handler)
    root.setLevel(level)
    try:
        yield records
    finally:
        root.removeHandler(handler)
        root.setLevel(old)


def test_the_real_openai_path_logs_no_provider_text_at_info():
    # The four stages through the real _OpenAIBackend and openai SDK over a mock transport:
    # a Groq 429 with the org in its body and headers, on a workspace host. httpx's INFO
    # request line (the full URL) is pinned off by app.main
    import app.assistant as asst
    import app.recommendations as recs
    import app.reranker as rr
    import app.translator as tr

    body = json.loads(groq_429().response.text)
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(429, json=body, headers={
            "x-request-id": REQ_ID, "openai-organization": ORG_GROQ, "retry-after": "0"})

    base = f"https://{HOST}/ai-gateway/mlflow/v1"
    with memo_off(), patched(cfg, {"LLM_PROVIDER": "openai", "OPENAI_AUTH": "key",
                                   "OPENAI_API_KEY": "test-key-not-real",
                                   "OPENAI_BASE_URL": base}):
        backend = llm_client._OpenAIBackend()
        backend.client = openai.OpenAI(
            api_key="test-key-not-real", base_url=base, max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        errs = {k: [] for k in ("translate", "rerank", "assistant", "cross_sell")}
        with patched(llm_client, {"get_llm_client": lambda: backend}), root_records() as logs:
            tr.understand_query("red shoes", errors=errs["translate"])
            rr.rerank("red shoes", [{"Product_title": f"Shoe {i}"} for i in range(3)], top_k=3,
                      errors=errs["rerank"])
            asst.interpret("warm socks", errors=errs["assistant"])
            recs._complementary_phrases(
                "red shoes", {"Product_title": "Red Shoe", "categ_lvl2_name": "Shoes"}, 3,
                errs["cross_sell"])
    assert seen and all(HOST in url for url in seen)       # the host was really called
    want = ("RateLimitError: HTTP 429 (type tokens, code rate_limit_exceeded, limit TPM, "
            "retry_after 0s)")
    for stage, got in errs.items():
        assert [(e["code"], e["detail"]) for e in got] == [("rate_limit_exceeded", want)], got
    assert any("Translator failed" in m for m in logs), logs
    assert not any(m.split(" ", 2)[1] in {"httpx", "httpcore"} for m in logs), logs
    assert_clean(*logs, json.dumps(errs))
    assert not any("red shoes" in m or "warm socks" in m for m in logs)


def test_a_failed_catalog_load_logs_no_identifiers():
    # uvicorn's own lifespan driver (no port bound): Starlette logs a failed start-up's
    # traceback, which ends with the exception's message, to uvicorn.error
    import uvicorn
    from uvicorn.lifespan.on import LifespanOn

    import app.main as main

    def load_down():
        raise databricks_denied()

    with patched(main, {"load_index": load_down}), root_records(logging.DEBUG) as logs, \
            captured("uvicorn.error") as uv:
        config = uvicorn.Config(main.app, lifespan="on", log_config=None)
        config.load()
        lifespan = LifespanOn(config)
        asyncio.run(lifespan.startup())
    assert lifespan.startup_failed                          # start-up still fails
    assert any(m.startswith(f"ERROR app.main Catalog load failed ({DENIED}) at ")
               and "lifespan" in m for m in logs), logs
    assert any("RuntimeError: Catalog load failed" in m for m in uv), uv
    assert_clean(*logs, *uv)


def test_the_memo_probe_on_a_refusing_volume_reports_no_identifiers():
    from app import llm_memo

    class VolumeStore:
        kind = "volume"

        def probe(self):
            raise databricks_denied()

    class Memo:
        store = VolumeStore()

        def _error(self, op, e):
            pass

    with patched(cfg, {"LLM_MEMO": True}), patched(llm_memo, {"get_memo": lambda: Memo()}):
        check = llm_memo.startup_check(timeout=5)
    assert check["ok"] is False and check["detail"] == DENIED, check
    assert_clean(json.dumps(check))


def test_the_mlflow_experiment_path_is_logged_redacted():
    from app import tracking

    fake = SimpleNamespace(set_experiment=lambda name: None,
                           openai=SimpleNamespace(autolog=lambda: None))
    with patched(tracking, {"_mlflow": lambda: fake, "_autolog_on": False}), \
            patched(cfg, {"MLFLOW_EXPERIMENT": f"/Users/{EMAIL}/cas-evals"}), \
            captured("app.tracking") as logs:
        assert tracking.enable_autolog() is True
    assert logs == ["INFO app.tracking MLflow OpenAI autolog on "
                    "(experiment=/Users/<email>/cas-evals)."], logs


def test_sponsored_config_error_is_redacted():
    import tempfile

    from app import sponsored

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "sponsored.json"
        path.write_text(json.dumps({"sponsored": [{"parent_asin": "B0X", "bid": EMAIL}]}),
                        encoding="utf-8")
        with patched(cfg, {"SPONSORED_CONFIG": path}), \
                patched(sponsored, {"_map": None, "_mtime": None}), captured("app") as logs:
            assert sponsored.sponsored_map() == {}
    assert any("Could not load sponsored config (ValueError: " in m for m in logs), logs
    assert_clean(*logs)


def test_retry_info_lines_withhold_an_invalid_json_reply():
    # the INFO line before the one retry must not print the raw reply (it can echo the query)
    import app.reranker as rr
    import app.translator as tr

    bad = UnusableReply("LLM returned invalid JSON: '{\"search_terms\": [\"red shoes PWNED\"'")
    with memo_off(), captured() as logs:
        with patched(tr, {"generate_json": FakeLLM(lambda n: bad if n == 1 else groq_429())}):
            tr.understand_query("red shoes", errors=[])
        with patched(rr, {"generate_json": FakeLLM(lambda n: bad if n == 1 else groq_429())}):
            rr.rerank("red shoes", [{"Product_title": f"Shoe {i}"} for i in range(3)], top_k=3,
                      errors=[])
    assert sum("reply unusable" in m for m in logs) >= 2, logs
    assert_clean(*logs)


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
