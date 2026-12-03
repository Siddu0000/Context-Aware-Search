"""Shopping Assistant page — on-site helper bot over POST /chat."""

import os

import requests
import streamlit as st

from ui_common import (
    MEAL_PLAN_UI,
    apply_scroll,
    bundle_ui,
    escape_md,
    heading_html,
    inject_css,
    masthead,
    meal_plan_blurb,
    meal_plan_view,
    ns,
    render_detail_page,
    render_meal_plan,
    render_product_grid,
    set_surface,
    sget,
    sinit,
    sset,
)

BACKEND = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
CHAT_URL = f"{BACKEND}/chat"

set_surface("assistant")   # own namespace, isolated from the other surfaces
inject_css()
apply_scroll()             # one-shot: only after View, Back or Back to top

_DEFAULTS = {
    "chat_history": [],          # [{role, content}] — text transcript only
    "assistant_results": [],     # the ONE current results panel
    "assistant_query": "",       # the search behind the current panel
    "assistant_exclusions": [],  # active refine-exclusions on that search
    "assistant_meta": {},        # constraints / intents / bundle / meal plan / errors
    "query": "",                 # this surface's product-page context
    "view": "search",
    "detail_index": None,
    "detail_response": None,
    "return_card": None,
}
sinit(_DEFAULTS)


def _clear_conversation() -> None:
    # a fresh empty list / dict / str each time: _send appends to the history in place
    for k in ("chat_history", "assistant_results", "assistant_query",
              "assistant_exclusions", "assistant_meta"):
        sset(k, type(_DEFAULTS[k])())


def _settings():
    # 12 = three full rows of the 4-wide grid; the API's pool size is unchanged by it
    top_k = st.slider("Products to show", 2, 12, 12, key=ns("set_top_k"))
    show_recs = st.toggle(
        "Product recommendations",
        value=True,
        key=ns("set_recs"),
        help="Show items that pair well with a product on its page.",
    )
    show_debug = st.toggle(
        "Developer details",
        value=False,
        key=ns("set_dev"),
        help="Show the resolved search query, extracted constraints and raw "
        "ranking scores behind the current results.",
    )
    st.caption("New searches replace the results; refinements update them in place.")
    return top_k, show_recs, show_debug


_, (top_k, show_recs, show_debug) = masthead(settings=_settings, title="Shopping Assistant")
st.session_state["show_dev_details"] = show_debug


def _send(message: str):
    """POST the turn (+ history + refinement context); update session state."""
    # snapshot history BEFORE appending: sending the turn twice muddies new_topic
    history = [
        {"role": t["role"], "content": t["content"]}
        for t in sget("chat_history")
    ]
    user_turn = {"role": "user", "content": message}
    sget("chat_history").append(user_turn)

    try:
        r = requests.post(
            CHAT_URL,
            json={
                "message": message,
                "history": history,
                "top_k": top_k,
                "last_search_query": sget("assistant_query"),
                "exclusions": sget("assistant_exclusions"),
            },
            timeout=120,
        )
        r.raise_for_status()
        data = r.json()
    except requests.RequestException as e:
        sget("chat_history").append(
            {"role": "assistant",
             "content": f"Sorry — I couldn't reach the search service. ({e})"}
        )
        return

    reply_turn = {"role": "assistant", "content": data.get("reply", "")}
    action = data.get("action")

    if action in {"search", "refine"} and data.get("new_topic"):
        # unrelated goal: drop the finished topic's transcript, start a fresh page
        sset("chat_history", [user_turn, reply_turn])
    else:
        sget("chat_history").append(reply_turn)

    if action in {"search", "refine"}:
        # ONE results panel: replaced on a new search, updated on a refine
        sset("assistant_results", data.get("results", []))
        sset("assistant_query", data.get("search_query", ""))
        sset("assistant_exclusions", data.get("exclusions", []))
        sset("assistant_meta", {
            "constraints": data.get("constraints", []),
            "interpreted_as": data.get("interpreted_as", []),
            "errors": data.get("errors", []),
            "action": action,
            "new_topic": bool(data.get("new_topic")),
            "bundle_type": data.get("bundle_type"),
            "meal_plan": data.get("meal_plan"),   # null unless a recipe was planned as meals
        })
        sset("query", data.get("search_query", "") or message)


def _render_transcript():
    with st.container(border=True, key="cas_chat_panel"):
        with st.container(key="cas_chat_head", horizontal=True,
                          vertical_alignment="center", horizontal_alignment="distribute"):
            st.html('<div class="cas-panel-title">Chat</div>', width="stretch")
            if sget("chat_history") or sget("assistant_results"):
                st.button("Clear conversation", key=ns("clear_chat"), type="tertiary",
                          icon=":material/delete:", on_click=_clear_conversation)
        st.caption(
            "Chat the way you would with a shop assistant — it remembers the "
            "conversation, so you can refine your request as you go."
        )
        if not sget("chat_history"):
            with st.chat_message("assistant"):
                st.markdown("Hi! What are you shopping for today?")
        for turn in sget("chat_history"):
            with st.chat_message(turn["role"]):
                # Shopper text and model text: literal, line by line (a reply's line
                # breaks survive as markdown hard breaks; nothing in a line can become a
                # link)
                lines = str(turn["content"] or "").splitlines()
                st.markdown("  \n".join(escape_md(line) for line in lines))


def _render_results_panel():
    results = sget("assistant_results")
    if not results:
        return
    n = len(results)
    excl = sget("assistant_exclusions")
    meta_now = sget("assistant_meta") or {}
    bundle_type = meta_now.get("bundle_type")
    bui = bundle_ui(bundle_type)
    # A recipe planned as meals (2026-12-01): the AI Search sections, whole (the API
    # never cuts a plan to the panel's size)
    plan = meal_plan_view(meta_now.get("meal_plan")) if bundle_type == "recipe" else None
    if plan:
        st.html(heading_html(f"{MEAL_PLAN_UI['heading']} ({n})"))
        st.caption(meal_plan_blurb(plan, results))
    else:
        # bundles render one card per component with option tabs, as on AI Search
        st.html(heading_html(f"{bui['heading']} ({n})" if bui else f"Current results ({n})"))
        if bui:
            st.caption(bui["blurb"])
    bits = []
    # The query and exclusions are model-written (or the shopper's own words on a
    # fallback): escaped, so markdown in them renders as plain text
    if sget("assistant_query"):
        bits.append(f"showing: *{escape_md(sget('assistant_query'))}*")
    if excl:
        bits.append("excluding: " + ", ".join(f"*{escape_md(e)}*" for e in excl))
    if bits:
        st.caption(" · ".join(bits))

    meta = sget("assistant_meta") or {}
    if show_debug:
        dbg = []
        if meta.get("interpreted_as"):
            dbg.append("intents: " + " · ".join(escape_md(i) for i in meta["interpreted_as"]))
        if meta.get("constraints"):
            dbg.append("constraints: " + ", ".join(
                f"{escape_md(c.get('value'))} ({escape_md(c.get('type'))})"
                for c in meta["constraints"]
            ))
        if dbg:
            st.caption(" — ".join(dbg))
    for err in meta.get("errors") or []:
        code = err.get("code")
        if code == "partial" or (err.get("stage") == "translate" and code == "guarded"):
            # Not an outage, so dev detail only (as on AI Search): a partial stage WAS
            # applied (some entries unusable, or the query guard trimmed/screened), and
            # 'guarded' deliberately kept an instruction-shaped query from the LLM
            if show_debug:
                what = "skipped by the query guard" if code == "guarded" else "partly applied"
                st.caption(f"⚠️ {err.get('stage')} {what}: {err.get('detail', '')}")
            continue
        st.caption(f"⚠️ {err.get('stage')} unavailable (error {code})")

    if plan and render_meal_plan(results, meta_now.get("meal_plan"), key_ns="chatpanel_",
                                 related=show_recs):
        return
    render_product_grid(results, key_ns="chatpanel", bundle_type=bundle_type,
                        related=show_recs)


if sget("view") == "detail" and sget("detail_index") is not None:
    # Back lands on the card that opened the product (scroll target), as on AI Search
    render_detail_page(show_recs=show_recs, back_label="Back to the conversation")
else:
    _render_transcript()
    _render_results_panel()
    # Pinned to the bottom of the page (an inline input would drop the stick-to-bottom
    # container the Back-to-card hold works around: a visible-browser pass first)
    if prompt := st.chat_input("Ask me anything about what you're shopping for…"):
        with st.spinner("Looking through the catalogue…"):
            _send(prompt)
        st.rerun()
