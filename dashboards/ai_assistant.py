"""AI Assistant page: split-screen workspace with a global filter bar and slicers.

Left  : the canvas. By default it shows the portfolio dashboard: a filter bar (slicers), insight
        banner, KPI cards with sparklines and period deltas, and four tabs (Overview, Risk,
        Acquisition, Segment explorer). As soon as a question is asked, the default visuals are
        hidden and the canvas shows the AI-generated answer (snapshot tiles, findings, charts,
        evidence, insight tabs, data table). "Back to dashboard" returns to the default view and
        keeps the filters.
Right : the DataTalk Copilot: chat thread, text / voice input, suggested follow-ups, answer
        evidence, quick actions and example questions. The panel is sticky on wide screens.

Backend flow is unchanged. Questions are answered by ``agents.supervisor_agent.Supervisor``
(through ``core.runtime``); this module only handles interaction state and rendering. Typed,
spoken, quick-action, example, follow-up and dashboard-suggestion questions all enter the same
workflow through :func:`_submit`.

Filters only change which rows the *dashboard* draws. By default the copilot still answers over the
full portfolio, exactly as before. The optional "Scope AI answers to dashboard filters" toggle hands
the filtered frame to ``runtime.question_context`` instead of ``base_df``; nothing else in the
backend changes.

Charts in an AI answer are drawn by ``components.viz_switcher.render_answer_visuals``;
changing the chart type there re-draws from the stored result table and never calls the
supervisor, the LLM or SQL.

Session-state keys kept: ``chat_history``, ``active_query``, ``dashboard_df``,
``voice_transcript``, ``voice_transcript_edit``, ``_voice_seen``.
UI-only keys: ``ai_view`` ("dashboard" | "result"), ``ai_focus`` (index of the answer shown on the
canvas; ``None`` = latest) and ``ai_filters`` (committed filter / slicer values). Widgets use the
``aiw_`` key prefix; their values are mirrored into ``ai_filters`` so they survive switching to the
answer view and back (Streamlit drops widget state for widgets that are not rendered).
"""
from __future__ import annotations

from html import escape
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from components.email_draft import render_email_draft
from components.insight_panel import render_insight_panel
from components.viz_switcher import render_answer_visuals
from core import auth, runtime
from core.data import fmt_inr
from core.example_questions import EXAMPLE_CATEGORIES
from core.plot_style import (
    DPD_BUCKET_COLORS,
    LOAN_TYPE_COLORS,
    PALETTE,
    PLOTLY_CONFIG,
    style_figure,
)
from speech_utils import render_mic_recorder, render_speaker_button

PRIMARY_ACTIONS = [
    ("🔮 Forecast", "forecast next 6 months"),
    ("🚨 Anomalies", "detect anomalies"),
    ("⚠️ Delinquent", "delinquent loans"),
    ("🏙️ Cities", "top cities"),
    ("🔀 Compare", "Compare Mumbai vs Delhi side by side"),
]
MAX_HISTORY_MESSAGES = 100  # 50 question/answer pairs kept per session (tables + figures live in session memory)
MORE_ACTIONS = [
    ("🚨 Risk & anomalies", [("⚠️ NPA loans", "NPA loans"), ("⏳ Pending disbursal", "Pending disbursal"),
                            ("🎯 Risk overview", "Risk overview"), ("🚫 Rejected applications", "Rejected applications")]),
    ("📊 Quick analysis", [("📈 Monthly trend", "Monthly trend"), ("🌍 By city", "Loans by city"),
                          ("📲 By channel", "Channel analysis"), ("💼 Employment", "Employment breakdown"),
                          ("🏷️ By loan type", "Loan type breakdown"), ("🧮 Credit score", "Credit score analysis")]),
]
# Follow-up chips shown after an answer ("Suggested actions"); each is submitted as a normal question.
FOLLOW_UPS = [
    ("📈 Monthly trend", "Monthly trend"),
    ("🌍 By city", "Loans by city"),
    ("🎯 Risk overview", "Risk overview"),
]
CHAT_HEIGHT = 380  # px, scrollable message area of the copilot panel

# ── slicers ────────────────────────────────────────────────────────────────────
# (label, column) pairs. Empty selection means "All".
PRIMARY_FILTERS = [
    ("Year", "ApplicationYear"),
    ("City", "City"),
    ("Loan type", "Loan_Type"),
    ("Channel", "Application_Channel"),
    ("Loan status", "LoanStatusLabel"),
]
ADVANCED_FILTERS = [
    ("Employment", "Employment_Type"),
    ("Risk band", "Risk_Band"),
    ("Credit score band", "CreditScoreBand"),
    ("Income band", "IncomeBand"),
    ("Age band", "AgeBand"),
    ("Loan size band", "LoanSizeBand"),
]
FILTER_DIMS = PRIMARY_FILTERS + ADVANCED_FILTERS

# Dimensions available in the explorer / breakdown pickers.
DIMENSIONS = {
    "City": "City",
    "Loan type": "Loan_Type",
    "Channel": "Application_Channel",
    "Employment": "Employment_Type",
    "Risk band": "Risk_Band",
    "Credit score band": "CreditScoreBand",
    "Income band": "IncomeBand",
    "Age band": "AgeBand",
    "Loan size band": "LoanSizeBand",
    "Loan status": "LoanStatusLabel",
    "Year": "ApplicationYear",
    "Quarter": "Quarter",
}
# Natural (not alphabetical) order for banded dimensions.
DIM_ORDER = {
    "Risk_Band": ["Very Low", "Low", "Medium", "High", "Very High"],
    "CreditScoreBand": ["Poor (<600)", "Fair (600-649)", "Good (650-699)", "Very Good (700-749)", "Excellent (750+)"],
    "IncomeBand": ["< ₹5L", "₹5L-10L", "₹10L-20L", "₹20L-50L", "₹50L+"],
    "AgeBand": ["18-25", "26-35", "36-45", "46-55", "56+"],
    "LoanSizeBand": ["< ₹5L", "₹5L-10L", "₹10L-25L", "₹25L-50L", "₹50L+"],
    "LoanStatusLabel": ["Approved - Pending Disbursal", "Disbursed", "Closed", "Withdrawn", "Rejected"],
}
CHRONO_DIMS = ("ApplicationYear", "Quarter")
RISK_SCALE = [[0, "#10b981"], [0.5, "#f59e0b"], [1, "#ef4444"]]
BLUE_SCALE = [[0, "rgba(59,130,246,0.10)"], [1, "#2563eb"]]

_CSS = """
<style>
/* ── header ─────────────────────────────────────────────────────────────── */
.dt-ai-head{margin:2px 0 10px;}
.dt-ai-title{font-size:1.55rem;font-weight:800;letter-spacing:-.3px;line-height:1.15;}
.dt-ai-sub{font-size:.86rem;opacity:.72;margin-top:3px;}
.dt-ai-live{display:inline-block;width:8px;height:8px;border-radius:50%;background:#10b981;
  box-shadow:0 0 0 3px rgba(16,185,129,.2);margin-right:6px;}
.dt-ai-pills{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;}
.dt-ai-pill{display:inline-flex;align-items:center;gap:5px;padding:2px 10px;border-radius:999px;font-size:.7rem;
  font-weight:600;border:1px solid var(--dt-border);background:var(--dt-surface);opacity:.9;}
.dt-ai-pill.ai{border-color:rgba(59,130,246,.45);background:rgba(59,130,246,.1);color:#3b82f6;}
/* ── filter bar ─────────────────────────────────────────────────────────── */
.dt-ai-fbar-title{font-size:.68rem;text-transform:uppercase;letter-spacing:.08em;font-weight:800;opacity:.65;
  margin:0 0 2px;}
.dt-ai-chips{display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding-top:6px;}
.dt-ai-count{font-size:.76rem;opacity:.85;margin-right:4px;}
.dt-ai-chip{display:inline-flex;align-items:center;padding:2px 10px;border-radius:999px;font-size:.7rem;
  font-weight:600;border:1px solid rgba(59,130,246,.45);background:rgba(59,130,246,.1);color:#3b82f6;}
.dt-ai-chip.muted{border-color:var(--dt-border);background:var(--dt-surface);color:inherit;opacity:.8;}
/* ── insight banner ─────────────────────────────────────────────────────── */
.dt-ai-banner{display:flex;gap:12px;align-items:flex-start;padding:12px 16px;margin:4px 0 12px;
  border:1px solid rgba(59,130,246,.35);border-left:4px solid #3b82f6;border-radius:12px;
  background:rgba(59,130,246,.09);font-size:.9rem;line-height:1.55;}
.dt-ai-banner .ic{font-size:1.1rem;line-height:1.4;}
/* ── KPI cards ──────────────────────────────────────────────────────────── */
.dt-ai-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:10px;margin:6px 0 14px;}
.dt-ai-kpi{position:relative;border:1px solid var(--dt-border);border-radius:14px;padding:12px 14px 10px;
  background:var(--dt-surface);transition:transform .15s ease,box-shadow .15s ease;overflow:hidden;}
.dt-ai-kpi:hover{transform:translateY(-2px);box-shadow:0 6px 18px rgba(0,0,0,.12);}
.dt-ai-kpi .l{font-size:.66rem;text-transform:uppercase;letter-spacing:.07em;font-weight:700;opacity:.72;}
.dt-ai-kpi .v{font-size:1.5rem;font-weight:800;line-height:1.2;margin:3px 0 1px;}
.dt-ai-kpi .s{font-size:.72rem;opacity:.62;}
.dt-ai-kpi .row{display:flex;align-items:flex-end;justify-content:space-between;gap:6px;}
.dt-ai-kpi svg{flex:0 0 auto;opacity:.95;}
.dt-ai-delta{display:inline-block;margin-top:5px;padding:1px 8px;border-radius:999px;font-size:.68rem;font-weight:700;}
.dt-ai-delta.good{background:rgba(16,185,129,.16);color:#10b981;}
.dt-ai-delta.bad{background:rgba(239,68,68,.16);color:#ef4444;}
.dt-ai-delta.flat{background:rgba(128,128,128,.16);opacity:.85;}
.dt-ai-kpi.ans{border-top:3px solid #3b82f6;}
/* ── answer canvas ──────────────────────────────────────────────────────── */
.dt-ai-qchip{display:inline-block;max-width:100%;padding:6px 14px;margin:0 8px 10px 0;border-radius:999px;
  border:1px solid var(--dt-border);background:var(--dt-surface-strong);font-size:.86rem;font-weight:600;}
.dt-ai-qchip.scope{font-weight:600;font-size:.74rem;border-color:rgba(59,130,246,.45);
  background:rgba(59,130,246,.1);color:#3b82f6;}
.dt-ai-skel{height:92px;border-radius:12px;margin:8px 0;
  background:linear-gradient(90deg,var(--dt-surface) 25%,var(--dt-surface-strong) 50%,var(--dt-surface) 75%);
  background-size:200% 100%;animation:dt-ai-shimmer 1.4s infinite linear;}
@keyframes dt-ai-shimmer{0%{background-position:200% 0}100%{background-position:-200% 0}}
/* ── footer strip ───────────────────────────────────────────────────────── */
.dt-ai-foot{display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center;margin-top:14px;padding:9px 14px;
  border:1px solid var(--dt-border);border-radius:12px;background:var(--dt-surface);font-size:.72rem;opacity:.85;}
.dt-ai-foot span{white-space:nowrap;}
/* ── copilot ────────────────────────────────────────────────────────────── */
.dt-ai-chat-title{font-size:1.02rem;font-weight:800;}
.dt-ai-chat-sub{font-size:.72rem;opacity:.7;}
.dt-ai-chat-note{font-size:.66rem;opacity:.55;text-align:center;margin:2px 0 6px;}
.dt-ai-status{display:inline-block;margin-top:4px;padding:1px 9px;border-radius:999px;font-size:.68rem;font-weight:600;
  background:rgba(16,185,129,.14);color:#10b981;}
.st-key-ai_chat_panel [data-testid="stChatMessage"]{border-radius:14px;padding:.45rem .7rem;}
[data-testid="stColumn"]:has(> div > .st-key-ai_chat_panel),
[data-testid="stColumn"]:has(.st-key-ai_chat_panel){align-self:stretch;}
@media (min-width:1000px){
  .st-key-ai_chat_panel{position:sticky;top:4.4rem;max-height:calc(100vh - 5.2rem);overflow-y:auto;}
}
</style>
"""


# ═══════════════════════════════════════════════════════════════════════════════
# interaction state
# ═══════════════════════════════════════════════════════════════════════════════
def _submit(question: str) -> None:
    text = " ".join((question or "").split())
    if text:
        auth.audit("question", **auth.question_fields(text))
        st.session_state["chat_history"].append({"role": "user", "content": text})
        st.session_state["active_query"] = text
        st.session_state["ai_view"] = "result"  # hide the default dashboard, show AI results
        st.session_state["ai_focus"] = None


def _process_active_query(base_df: pd.DataFrame, scope_note: str = "") -> None:
    question = st.session_state["active_query"]
    with st.chat_message("assistant", avatar="🧠"):
        with st.status("🔍 DataTalk.AI is analysing…", expanded=True) as status:
            try:
                answer = runtime.get_supervisor().answer(question, runtime.question_context(base_df), status.write)
            except Exception:  # keep the chat usable; details go to the server log
                runtime.log.exception("question processing failed")
                status.update(label="Something went wrong", state="error")
                st.session_state["chat_history"].append(
                    {"role": "assistant", "content": "Unable to complete this request. Please retry; the error "
                                                     "has been logged.", "meta": {"route": "error"}})
                st.session_state["active_query"] = None
                return
            status.update(label="✅ Analysis ready", state="complete", expanded=False)
    st.session_state["chat_history"].append({
        "role": "assistant", "content": answer.text, "df": answer.table, "figs": list(answer.figures),
        "insight": answer.insight, "meta": answer.meta, "scope": scope_note,
    })
    del st.session_state["chat_history"][:-MAX_HISTORY_MESSAGES]
    st.session_state["dashboard_df"] = answer.filtered_df if answer.filtered_df is not None else base_df
    runtime.record_answer_telemetry(answer.meta)
    st.session_state["active_query"] = None
    st.rerun()


def _pairs(done: list) -> list:
    return [(done[i], done[i + 1]) for i in range(0, len(done) - 1, 2)
            if done[i].get("role") == "user" and done[i + 1].get("role") == "assistant"]


# ═══════════════════════════════════════════════════════════════════════════════
# filters / slicers
# ═══════════════════════════════════════════════════════════════════════════════
def _filters() -> dict:
    return st.session_state.setdefault("ai_filters", {})


def _save(name: str) -> None:
    """Widget callback: mirror a widget value into the committed filter dict."""
    value = st.session_state.get(f"aiw_{name}")
    if isinstance(value, tuple):
        _filters()[name] = tuple(value)
    elif isinstance(value, list):
        _filters()[name] = list(value)
    else:
        _filters()[name] = value


def _reset_filters() -> None:
    st.session_state["ai_filters"] = {}
    for key in [k for k in st.session_state if str(k).startswith("aiw_")]:
        del st.session_state[key]


def _ordered(df: pd.DataFrame, col: str) -> list:
    present = [v for v in df[col].dropna().unique()]
    order = DIM_ORDER.get(col)
    if order:
        known = [o for o in order if o in present]
        return known + sorted((v for v in present if v not in order), key=str)
    return sorted(present)


def _month_bounds(df: pd.DataFrame) -> tuple:
    months = sorted(df["ApplicationMonth"].dropna().astype(str).unique())
    months = [m for m in months if m != "NaT"]
    return (months[0], months[-1]) if months else ("", "")


def _score_bounds(df: pd.DataFrame) -> tuple:
    return int(df["Credit_Score"].min()), int(df["Credit_Score"].max())


def _apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Row subset for the dashboard (empty selections mean 'All')."""
    f = _filters()
    mask = pd.Series(True, index=df.index)
    for _, col in FILTER_DIMS:
        selected = f.get(col)
        if selected:
            mask &= df[col].isin(selected)
    score = f.get("score")
    if score:
        mask &= df["Credit_Score"].between(score[0], score[1])
    months = f.get("months")
    if months:
        mask &= df["ApplicationMonth"].astype(str).between(months[0], months[1])
    return df[mask]


def _active_filters(base_df: pd.DataFrame) -> list:
    """(label, text) for every filter that actually narrows the data."""
    f = _filters()
    out = []
    for label, col in FILTER_DIMS:
        selected = f.get(col)
        if selected:
            text = ", ".join(str(s) for s in selected[:2])
            if len(selected) > 2:
                text += f" +{len(selected) - 2}"
            out.append((label, text))
    score = f.get("score")
    if score and tuple(score) != _score_bounds(base_df):
        out.append(("Credit score", f"{score[0]}–{score[1]}"))
    months = f.get("months")
    if months and tuple(months) != _month_bounds(base_df):
        out.append(("Period", f"{months[0]} → {months[1]}"))
    return out


def _chips_html(base_df: pd.DataFrame, fdf: pd.DataFrame, active: list) -> str:
    total = max(len(base_df), 1)
    chips = "".join(f"<span class='dt-ai-chip'>{escape(label)}: {escape(text)}</span>" for label, text in active)
    if not active:
        chips = "<span class='dt-ai-chip muted'>No filters applied</span>"
    return (f"<div class='dt-ai-chips'><span class='dt-ai-count'><b>{len(fdf):,}</b> of {len(base_df):,} "
            f"applications ({len(fdf) / total * 100:.0f}%)</span>{chips}</div>")


def _multiselect(container, label: str, options: list, name: str) -> None:
    saved = [v for v in _filters().get(name, []) if v in options]
    container.multiselect(label, options, default=saved, key=f"aiw_{name}", placeholder="All",
                          on_change=_save, args=(name,))


def _pick(container, label: str, options: list, name: str, default, widget: str = "selectbox", **kw):
    """Selectbox / radio whose value survives leaving and re-entering the dashboard view."""
    saved = _filters().get(name, default)
    index = options.index(saved) if saved in options else options.index(default)
    fn = container.radio if widget == "radio" else container.selectbox
    return fn(label, options, index=index, key=f"aiw_{name}", on_change=_save, args=(name,), **kw)


def _render_filter_bar(base_df: pd.DataFrame, fdf: pd.DataFrame, active: list) -> None:
    """Slicer row, advanced filters, active-filter chips, reset and export."""
    with st.container(border=True):
        st.html("<div class='dt-ai-fbar-title'>🎚️ Filters &amp; slicers</div>")
        cols = st.columns(len(PRIMARY_FILTERS))
        for col, (label, name) in zip(cols, PRIMARY_FILTERS):
            _multiselect(col, label, _ordered(base_df, name), name)

        with st.expander("⚙️ More filters · period · credit score", expanded=False):
            adv = st.columns(3)
            for i, (label, name) in enumerate(ADVANCED_FILTERS):
                _multiselect(adv[i % 3], label, _ordered(base_df, name), name)
            s1, s2 = st.columns(2)
            lo, hi = _score_bounds(base_df)
            saved_score = _filters().get("score") or (lo, hi)
            saved_score = (max(lo, saved_score[0]), min(hi, saved_score[1]))
            s1.slider("Credit score range", lo, hi, value=saved_score, key="aiw_score", on_change=_save,
                      args=("score",))
            months = sorted(m for m in base_df["ApplicationMonth"].dropna().astype(str).unique() if m != "NaT")
            if len(months) > 1:
                saved_m = _filters().get("months") or (months[0], months[-1])
                saved_m = saved_m if all(m in months for m in saved_m) else (months[0], months[-1])
                s2.select_slider("Application period", options=months, value=saved_m, key="aiw_months",
                                 on_change=_save, args=("months",))

        info, b_reset, b_export = st.columns([6, 1.4, 1.6], vertical_alignment="center")
        info.html(_chips_html(base_df, fdf, active))
        b_reset.button("↺ Reset", key="ai_reset_filters", on_click=_reset_filters, disabled=not active,
                       width="stretch")
        b_export.download_button("⬇️ Export CSV", data=fdf.to_csv(index=False).encode("utf-8"),
                                 file_name="loan_portfolio_filtered.csv", mime="text/csv", key="ai_export_csv",
                                 disabled=fdf.empty, width="stretch")


def _render_scope_toggle(active: list, fdf: pd.DataFrame, base_df: pd.DataFrame) -> None:
    """Copilot-side switch: answer questions over the filtered rows instead of the whole portfolio."""
    st.toggle("🎯 Scope AI answers to dashboard filters", value=bool(_filters().get("scope", False)),
              key="aiw_scope", on_change=_save, args=("scope",), disabled=not active,
              help="Off (default): the copilot answers over the full portfolio. On: it answers over the rows "
                   "currently selected in the dashboard filters.")
    if active and _filters().get("scope"):
        if fdf.empty:
            st.caption("⚠️ No rows match the filters; answers use the full portfolio.")
        else:
            st.caption(f"Answers use {len(fdf):,} of {len(base_df):,} applications.")


# ═══════════════════════════════════════════════════════════════════════════════
# AI answer rendering (left canvas, result mode)
# ═══════════════════════════════════════════════════════════════════════════════
def _render_figures(figs: list, key: str) -> None:
    if not figs:
        return
    if len(figs) == 1:
        st.plotly_chart(figs[0], width="stretch", key=f"{key}_f0", config=PLOTLY_CONFIG)
        return
    if len(figs) > 2:
        st.plotly_chart(figs[0], width="stretch", key=f"{key}_f0", config=PLOTLY_CONFIG)
        rest = list(enumerate(figs))[1:]
    else:
        rest = list(enumerate(figs))
    for i in range(0, len(rest), 2):
        cols = st.columns(2)
        for col, (idx, fig) in zip(cols, rest[i:i + 2]):
            with col:
                st.plotly_chart(fig, width="stretch", key=f"{key}_f{idx}", config=PLOTLY_CONFIG)


def _answer_view(message: dict) -> SimpleNamespace:
    """Read-only view of a stored chat message in the shape the chart switcher expects.

    Chat history stores answers as dicts (``content``/``df``/``figs``/``insight``/``meta``);
    the route is recorded in ``meta`` by the supervisor.
    """
    meta = message.get("meta") or {}
    return SimpleNamespace(table=message.get("df"), figures=list(message.get("figs") or []), meta=meta,
                           insight=message.get("insight"), route=meta.get("route", ""))


def _fmt_num(v: float) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    if abs(v) >= 1000 or float(v).is_integer():
        return f"{v:,.0f}"
    return f"{v:,.2f}"


def _answer_snapshot(message: dict) -> None:
    """KPI-style tiles derived deterministically from the stored result table (no LLM, no SQL)."""
    table = message.get("df")
    if not isinstance(table, pd.DataFrame) or table.empty:
        return
    tiles = [_kpi_tile("Rows returned", f"{len(table):,}", "in the result table", cls="ans")]
    nums = [c for c in table.select_dtypes("number").columns if table[c].notna().any()]
    if nums:
        col = nums[0]
        series = table[col]
        label_cols = [c for c in table.columns if c not in nums]
        top_idx = series.idxmax()
        top_label = str(table.loc[top_idx, label_cols[0]]) if label_cols else f"row {top_idx}"
        tiles.append(_kpi_tile(f"Top · {col}", _fmt_num(float(series.max())), top_label, cls="ans"))
        tiles.append(_kpi_tile(f"Average · {col}", _fmt_num(float(series.mean())), f"across {series.notna().sum():,} rows",
                               cls="ans"))
    route = (message.get("meta") or {}).get("route")
    if route:
        tiles.append(_kpi_tile("Answered by", str(route).replace("_", " ").title(), "analysis route", cls="ans"))
    st.html(f"<div class='dt-ai-kpis'>{''.join(tiles)}</div>")


def render_answer(message: dict, key: str, question: str = "") -> None:
    """Render one assistant turn: snapshot, findings, charts, evidence + insight tabs, actions, data table."""
    _guard("Answer snapshot", lambda: _answer_snapshot(message))
    with st.container(border=True):
        st.markdown("**🧠 AI Insight Findings**")
        st.markdown(message.get("content", ""))
        if message.get("content"):
            render_speaker_button(message["content"], key=key)
    render_answer_visuals(_answer_view(message), key, render_original=_render_figures)
    if message.get("insight"):
        render_insight_panel(message["insight"], result_df=message.get("df"), card_key=key,
                             answer_text=message.get("content", ""))
    render_email_draft(message, key, question)
    table = message.get("df")
    if isinstance(table, pd.DataFrame) and not table.empty:
        with st.expander("📊 View result data", expanded=False):
            st.dataframe(table, width="stretch", hide_index=True)


def _render_canvas(pair: tuple, idx: int) -> None:
    user_msg, ai_msg = pair
    question = user_msg.get("content", "")
    scope = ai_msg.get("scope") or ""
    scope_chip = f"<span class='dt-ai-qchip scope'>🎯 Filtered scope · {escape(scope)}</span>" if scope else ""
    st.html(f"<div><span class='dt-ai-qchip'>🙋 {escape(question)}</span>{scope_chip}</div>")
    render_answer(ai_msg, key=f"hist_{idx}", question=question)


def _render_loading(question: str) -> None:
    st.html(f"<div class='dt-ai-qchip'>🙋 {escape(question)}</div>")
    st.info("🔍 Analysing your question — the findings, charts and insights will replace the dashboard here.")
    st.html("<div class='dt-ai-skel'></div><div class='dt-ai-skel' style='height:240px'></div>"
            "<div class='dt-ai-skel'></div>")


# ═══════════════════════════════════════════════════════════════════════════════
# default dashboard (left canvas, dashboard mode)
# ═══════════════════════════════════════════════════════════════════════════════
def _guard(label: str, fn) -> None:
    """Run one dashboard section; a failure must never break the rest of the tab."""
    try:
        fn()
    except Exception:
        runtime.log.exception("AI Assistant section failed: %s", label)
        st.caption(f"⚠️ {label} is unavailable for the current data.")


def _spark(values: list, color: str = "#3b82f6") -> str:
    vals = [float(v) for v in values if v is not None and not np.isnan(v)]
    if len(vals) < 2:
        return ""
    w, h, pad = 92, 28, 3
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    pts = [(pad + i * (w - 2 * pad) / (len(vals) - 1), h - pad - (v - lo) / span * (h - 2 * pad))
           for i, v in enumerate(vals)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"{pts[0][0]:.1f},{h} {line} {pts[-1][0]:.1f},{h}"
    return (f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' aria-hidden='true'>"
            f"<polygon points='{area}' fill='{color}' opacity='.14'/>"
            f"<polyline points='{line}' fill='none' stroke='{color}' stroke-width='2' stroke-linecap='round' "
            f"stroke-linejoin='round'/><circle cx='{pts[-1][0]:.1f}' cy='{pts[-1][1]:.1f}' r='2.6' fill='{color}'/></svg>")


def _kpi_tile(label: str, value: str, sub: str, spark: str = "", delta: str = "", cls: str = "") -> str:
    return (f"<div class='dt-ai-kpi {cls}'><div class='l'>{escape(label)}</div>"
            f"<div class='row'><div class='v'>{escape(value)}</div>{spark}</div>"
            f"<div class='s'>{escape(sub)}</div>{delta}</div>")


def _rate(num: float, den: float) -> float:
    return float(num) / float(den) * 100 if den else 0.0


def _month_series(df: pd.DataFrame, fn, n: int = 12) -> list:
    """Per-application-month metric series (last ``n`` months) used for sparklines and deltas."""
    d = df[df["ApplicationMonth"].notna() & (df["ApplicationMonth"].astype(str) != "NaT")]
    groups = sorted(d.groupby("ApplicationMonth"), key=lambda kv: kv[0])
    # A trailing month with far fewer applications than usual is incomplete; comparing it with the
    # previous month would show a false collapse, so it is left out of sparklines and deltas.
    if len(groups) >= 4:
        sizes = [len(g) for _, g in groups]
        if sizes[-1] < 0.5 * float(np.median(sizes[:-1])):
            groups = groups[:-1]
    out = []
    for _, g in groups:
        try:
            out.append(float(fn(g)))
        except Exception:
            out.append(float("nan"))
    return out[-n:]


def _delta_chip(series: list, up_is_good: bool, rate: bool = False) -> str:
    vals = [v for v in series if not np.isnan(v)]
    if len(vals) < 2:
        return ""
    cur, prev = vals[-1], vals[-2]
    if rate:
        diff, text = cur - prev, f"{cur - prev:+.1f} pp"
    else:
        if not prev:
            return ""
        diff, text = cur - prev, f"{(cur - prev) / abs(prev) * 100:+.1f}%"
    if abs(diff) < 1e-9:
        cls = "flat"
    else:
        cls = "good" if (diff > 0) == up_is_good else "bad"
    arrow = "▲" if diff > 0 else ("▼" if diff < 0 else "■")
    return f"<span class='dt-ai-delta {cls}'>{arrow} {text} vs prior month</span>"


def _headline(df: pd.DataFrame) -> str:
    """Deterministic 'key insight' banner computed from the data (no LLM)."""
    booked = df[df["IsBooked"]]
    parts = []
    if not booked.empty:
        par = booked.groupby("Loan_Type")["IsPAR30"].agg(["mean", "size"])
        par = par[par["size"] >= 30]
        portfolio = float(booked["IsPAR30"].mean()) * 100
        if not par.empty:
            name = par["mean"].idxmax()
            parts.append(f"<b>{escape(str(name))}</b> has the highest 30+ DPD rate at "
                         f"<b>{par.loc[name, 'mean'] * 100:.1f}%</b> (portfolio {portfolio:.1f}%).")
        city = booked.groupby("City")["Outstanding_Balance_INR"].sum().sort_values(ascending=False)
        if not city.empty and city.sum() > 0:
            parts.append(f"<b>{escape(str(city.index[0]))}</b> holds <b>{city.iloc[0] / city.sum() * 100:.0f}%</b> "
                         f"of the outstanding balance ({fmt_inr(city.iloc[0])}).")
    decided = int(df["IsDecided"].sum())
    if decided:
        parts.append(f"Approval rate is <b>{_rate(df['IsApproved'].sum(), decided):.1f}%</b> across "
                     f"{decided:,} decided applications.")
    return " ".join(parts) or "Ask the copilot a question to start exploring the portfolio."


def _kpi_strip(df: pd.DataFrame) -> None:
    booked = df[df["IsBooked"]]
    decided = int(df["IsDecided"].sum())

    def bk(g):
        return g[g["IsBooked"]]

    s_booked = _month_series(df, lambda g: g["IsBooked"].sum())
    s_rej = _month_series(df, lambda g: _rate(g["IsRejected"].sum(), g["IsDecided"].sum()))
    s_pend = _month_series(df, lambda g: g["IsPendingDisbursal"].sum())
    s_risk = _month_series(df, lambda g: g["AmountAtRiskINR"].sum())
    s_npa = _month_series(df, lambda g: bk(g)["IsNPA"].sum())
    s_int = _month_series(df, lambda g: bk(g)["Interest_Rate_Pct"].mean() if not bk(g).empty else np.nan)
    tiles = [
        _kpi_tile("Booked loans", f"{len(booked):,}", f"of {len(df):,} applications",
                  _spark(s_booked, "#3b82f6"), _delta_chip(s_booked, True)),
        _kpi_tile("Rejection rate", f"{_rate(df['IsRejected'].sum(), decided):.1f}%",
                  f"{int(df['IsRejected'].sum()):,} rejected",
                  _spark(s_rej, "#f59e0b"), _delta_chip(s_rej, False, rate=True)),
        _kpi_tile("Pending disbursal", f"{int(df['IsPendingDisbursal'].sum()):,}", "approved, not yet disbursed",
                  _spark(s_pend, "#8b5cf6"), _delta_chip(s_pend, False)),
        _kpi_tile("Amount at risk", fmt_inr(df["AmountAtRiskINR"].sum()), "outstanding on 30+ DPD loans",
                  _spark(s_risk, "#ef4444"), _delta_chip(s_risk, False)),
        _kpi_tile("NPA loans", f"{int(booked['IsNPA'].sum()):,}" if not booked.empty else "0",
                  "beyond the NPA DPD limit", _spark(s_npa, "#ef4444"), _delta_chip(s_npa, False)),
        _kpi_tile("Avg interest rate", f"{booked['Interest_Rate_Pct'].mean():.2f}%" if not booked.empty else "N/A",
                  "booked loans", _spark(s_int, "#10b981"), _delta_chip(s_int, True, rate=True)),
    ]
    st.html(f"<div class='dt-ai-kpis'>{''.join(tiles)}</div>")


# ── metric catalogue (drives the breakdown, explorer and heatmap) ──────────────
def _bk(g: pd.DataFrame) -> pd.DataFrame:
    return g[g["IsBooked"]]


# name -> (function(group) -> value, label format, higher_is_worse)
METRICS = {
    "Applications": (lambda g: float(len(g)), "{:,.0f}", False),
    "Approval rate (%)": (lambda g: _rate(g["IsApproved"].sum(), g["IsDecided"].sum()), "{:.1f}%", False),
    "Rejection rate (%)": (lambda g: _rate(g["IsRejected"].sum(), g["IsDecided"].sum()), "{:.1f}%", True),
    "Disbursed (₹ Cr)": (lambda g: float(_bk(g)["Approved_Loan_Amount_INR"].sum()) / 1e7, "₹{:,.1f} Cr", False),
    "Outstanding (₹ Cr)": (lambda g: float(_bk(g)["Outstanding_Balance_INR"].sum()) / 1e7, "₹{:,.1f} Cr", False),
    "30+ DPD rate (%)": (lambda g: _rate(_bk(g)["IsPAR30"].sum(), len(_bk(g))), "{:.1f}%", True),
    "NPA rate (%)": (lambda g: _rate(_bk(g)["IsNPA"].sum(), len(_bk(g))), "{:.1f}%", True),
    "Amount at risk (₹ Cr)": (lambda g: float(g["AmountAtRiskINR"].sum()) / 1e7, "₹{:,.2f} Cr", True),
    "Avg credit score": (lambda g: float(g["Credit_Score"].mean()), "{:.0f}", False),
    "Avg interest rate (%)": (lambda g: float(_bk(g)["Interest_Rate_Pct"].mean()) if len(_bk(g)) else np.nan,
                              "{:.2f}%", False),
}
RISK_METRICS = ["30+ DPD rate (%)", "NPA rate (%)", "Amount at risk (₹ Cr)", "Outstanding (₹ Cr)"]


def _by_dim(df: pd.DataFrame, dim: str, metric: str) -> pd.Series:
    """Metric per category of ``dim`` in natural order (bands / time) or sorted by value."""
    fn = METRICS[metric][0]
    s = pd.Series({k: fn(g) for k, g in df.groupby(dim, observed=True)}, dtype=float)
    if dim in DIM_ORDER:
        s = s.reindex([o for o in _ordered(df, dim) if o in s.index])
    elif dim in CHRONO_DIMS:
        s = s.sort_index()
    else:
        s = s.sort_values(ascending=False)
    return s


def _fig_by_dim(df: pd.DataFrame, dim_label: str, metric: str, height: int = 330) -> go.Figure:
    dim = DIMENSIONS[dim_label]
    s = _by_dim(df, dim, metric)
    _, fmt, risk = METRICS[metric]
    ordered = dim in DIM_ORDER or dim in CHRONO_DIMS
    horizontal = len(s) > 6 and not ordered
    if horizontal:
        s = s.iloc[::-1]
    names = [str(i) for i in s.index]
    text = [fmt.format(v) if pd.notna(v) else "" for v in s.values]
    color = "#ef4444" if risk else PALETTE[0]
    if horizontal:
        fig = go.Figure(go.Bar(y=names, x=s.values, orientation="h", marker_color=color, text=text,
                               textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}<br>" + metric + ": %{x:,.2f}<extra></extra>"))
        style_figure(fig, height, dict(l=10, r=50, t=56, b=20))
        fig.update_xaxes(rangemode="tozero", showgrid=True, gridcolor="rgba(128,128,128,0.18)")
        fig.update_yaxes(showgrid=False)
    else:
        fig = go.Figure(go.Bar(x=names, y=s.values, marker_color=color, text=text, textposition="outside",
                               cliponaxis=False,
                               hovertemplate="%{x}<br>" + metric + ": %{y:,.2f}<extra></extra>"))
        style_figure(fig, height)
        fig.update_yaxes(rangemode="tozero")
    fig.update_layout(title_text=f"{metric} by {dim_label.lower()}", showlegend=False, bargap=0.3)
    return fig


def _fig_heat(df: pd.DataFrame, row_label: str, col_label: str, metric: str, height: int = 360) -> go.Figure:
    rd, cd = DIMENSIONS[row_label], DIMENSIONS[col_label]
    fn, fmt, risk = METRICS[metric][0], METRICS[metric][1], METRICS[metric][2]
    cells = {key: fn(g) for key, g in df.groupby([rd, cd], observed=True)}
    rows, cols = _ordered(df, rd), _ordered(df, cd)
    z = [[cells.get((r, c), np.nan) for c in cols] for r in rows]
    text = [[fmt.format(v) if pd.notna(v) else "" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(c) for c in cols], y=[str(r) for r in rows], text=text, texttemplate="%{text}",
        colorscale=RISK_SCALE if risk else BLUE_SCALE, hoverongaps=False, colorbar=dict(thickness=10, len=0.8),
        hovertemplate="%{y} × %{x}<br>" + metric + ": %{text}<extra></extra>"))
    style_figure(fig, height)
    fig.update_layout(title_text=f"{metric}: {row_label.lower()} × {col_label.lower()}")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


def _fig_funnel(df: pd.DataFrame) -> go.Figure:
    stages = [("Applications", len(df)), ("Decided", int(df["IsDecided"].sum())),
              ("Approved", int(df["IsApproved"].sum())), ("Booked", int(df["IsBooked"].sum()))]
    fig = go.Figure(go.Funnel(
        y=[s for s, _ in stages], x=[v for _, v in stages], textinfo="value+percent initial",
        marker=dict(color=[PALETTE[i % len(PALETTE)] for i in range(len(stages))]),
        hovertemplate="%{y}: %{x:,}<extra></extra>"))
    style_figure(fig, 330)
    fig.update_layout(title_text="Application funnel", showlegend=False)
    return fig


def _fig_trend(df: pd.DataFrame, grain: str = "Monthly") -> go.Figure:
    key = "Quarter" if grain == "Quarterly" else "ApplicationMonth"
    d = df[df[key].notna() & (df[key].astype(str) != "NaT")]
    g = (d.groupby(key).agg(apps=(key, "size"), approved=("IsApproved", "sum"), decided=("IsDecided", "sum"))
         .sort_index().tail(12 if grain == "Quarterly" else 24))
    g["rate"] = np.where(g["decided"] > 0, g["approved"] / g["decided"].replace(0, np.nan) * 100, np.nan)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=g.index.astype(str), y=g["apps"], name="Applications", marker_color=PALETTE[0],
                         opacity=0.85, hovertemplate="%{x}<br>Applications: %{y:,}<extra></extra>"),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=g.index.astype(str), y=g["rate"], name="Approval rate", mode="lines+markers",
                             line=dict(color=PALETTE[2], width=3), marker=dict(size=6),
                             hovertemplate="%{x}<br>Approval rate: %{y:.1f}%<extra></extra>"), secondary_y=True)
    style_figure(fig, 330)
    fig.update_layout(title_text=f"{grain} applications & approval rate", hovermode="x unified",
                      legend=dict(orientation="h", y=1.14, x=0), bargap=0.25)
    fig.update_yaxes(secondary_y=True, showgrid=False, ticksuffix="%", rangemode="tozero")
    fig.update_xaxes(tickangle=-35, nticks=12)
    return fig


def _fig_loan_type(df: pd.DataFrame) -> go.Figure:
    b = df[df["IsBooked"]]
    g = (b.groupby("Loan_Type")["Approved_Loan_Amount_INR"].sum().sort_values(ascending=False) / 1e7)
    names = [str(i) for i in g.index]
    fig = go.Figure(go.Bar(
        x=names, y=g.values, marker_color=[LOAN_TYPE_COLORS.get(n, PALETTE[0]) for n in names],
        text=[f"₹{v:,.1f} Cr" for v in g.values], textposition="outside", cliponaxis=False,
        hovertemplate="%{x}<br>Disbursed: ₹%{y:,.2f} Cr<extra></extra>"))
    style_figure(fig, 330)
    fig.update_layout(title_text="Disbursed amount by loan type (₹ Cr)", showlegend=False, bargap=0.35)
    fig.update_yaxes(rangemode="tozero")
    return fig


def _fig_city(df: pd.DataFrame) -> go.Figure:
    b = df[df["IsBooked"]]
    g = (b.groupby("City").agg(out=("Outstanding_Balance_INR", "sum"), par=("IsPAR30", "mean"))
         .sort_values("out", ascending=False).head(8).iloc[::-1])
    fig = go.Figure(go.Bar(
        y=[str(i) for i in g.index], x=g["out"] / 1e7, orientation="h",
        marker=dict(color=g["par"] * 100, colorscale=RISK_SCALE,
                    colorbar=dict(title=dict(text="30+ DPD %"), thickness=10, len=0.75)),
        text=[f"₹{v:,.1f} Cr" for v in g["out"] / 1e7], textposition="outside", cliponaxis=False,
        customdata=g["par"] * 100,
        hovertemplate="%{y}<br>Outstanding: ₹%{x:,.2f} Cr<br>30+ DPD rate: %{customdata:.1f}%<extra></extra>"))
    style_figure(fig, 330, dict(l=10, r=40, t=56, b=20))
    fig.update_layout(title_text="Top cities by outstanding balance (colour = 30+ DPD rate)", showlegend=False)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)", title="₹ Cr")
    fig.update_yaxes(showgrid=False)
    return fig


def _fig_dpd(df: pd.DataFrame) -> go.Figure:
    order = ["Current", "1-30 DPD", "31-60 DPD", "61-90 DPD", "90+ DPD"]
    b = df[df["IsBooked"]]
    counts = b["DPDBucket"].value_counts().reindex(order).fillna(0)
    total = counts.sum() or 1
    fig = go.Figure(go.Bar(
        x=order, y=counts.values, marker_color=[DPD_BUCKET_COLORS.get(o, PALETTE[0]) for o in order],
        text=[f"{int(n):,} ({n / total * 100:.1f}%)" for n in counts.values], textposition="outside",
        cliponaxis=False, hovertemplate="%{x}<br>Loans: %{y:,}<extra></extra>"))
    style_figure(fig, 330)
    fig.update_layout(title_text="Delinquency profile of booked loans", showlegend=False, bargap=0.3)
    fig.update_yaxes(rangemode="tozero")
    return fig


def _scorecard(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, d in df.groupby("Loan_Type"):
        b = d[d["IsBooked"]]
        rows.append({
            "Loan type": str(name),
            "Applications": int(len(d)),
            "Approval rate (%)": round(_rate(d["IsApproved"].sum(), d["IsDecided"].sum()), 1),
            "Disbursed (₹ Cr)": round(float(b["Approved_Loan_Amount_INR"].sum()) / 1e7, 2),
            "Outstanding (₹ Cr)": round(float(b["Outstanding_Balance_INR"].sum()) / 1e7, 2),
            "30+ DPD rate (%)": round(_rate(b["IsPAR30"].sum(), len(b)), 1),
        })
    return pd.DataFrame(rows).sort_values("Disbursed (₹ Cr)", ascending=False)


def _top_exposures(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Largest amounts at risk among booked loans (loan-level, no customer identifiers)."""
    b = df[df["IsBooked"] & (df["AmountAtRiskINR"] > 0)].sort_values("AmountAtRiskINR", ascending=False).head(n)
    out = b[["Loan_ID", "City", "Loan_Type", "Risk_Band", "Days_Past_Due"]].copy()
    out["Outstanding (₹ L)"] = (b["Outstanding_Balance_INR"] / 1e5).round(2)
    out["At risk (₹ L)"] = (b["AmountAtRiskINR"] / 1e5).round(2)
    return out.rename(columns={"Loan_ID": "Loan ID", "Loan_Type": "Loan type", "Risk_Band": "Risk band",
                               "Days_Past_Due": "DPD"})


def _plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key, config=PLOTLY_CONFIG)


def _footer_strip(df: pd.DataFrame, mode: str) -> None:
    note = ("ask a question and these visuals are replaced by the AI-generated analysis"
            if mode == "dashboard" else "AI-generated insights · verify before use")
    st.html("<div class='dt-ai-foot'>"
            "<span>🛡️ Governed loan-portfolio data</span>"
            f"<span>🗃️ {len(df):,} applications in scope</span>"
            "<span>⚡ Source: live Databricks data</span>"
            f"<span>ℹ️ {escape(note)}</span></div>")


# ── dashboard tabs ─────────────────────────────────────────────────────────────
def _tab_overview(df: pd.DataFrame) -> None:
    _guard("Key insight", lambda: st.html(f"<div class='dt-ai-banner'><span class='ic'>💡</span>"
                                           f"<div>{_headline(df)}</div></div>"))
    _guard("Portfolio snapshot", lambda: _kpi_strip(df))
    c1, c2 = st.columns(2)
    with c1:
        grain = _pick(st, "Trend granularity", ["Monthly", "Quarterly"], "grain", "Monthly", widget="radio",
                      horizontal=True, label_visibility="collapsed")
        _guard("Trend", lambda: _plot(_fig_trend(df, grain), "dash_trend"))
    with c2:
        st.caption("Disbursed amount by loan type")
        _guard("Loan type chart", lambda: _plot(_fig_loan_type(df), "dash_loan_type"))
    c3, c4 = st.columns(2)
    with c3:
        _guard("City chart", lambda: _plot(_fig_city(df), "dash_city"))
    with c4:
        _guard("Delinquency chart", lambda: _plot(_fig_dpd(df), "dash_dpd"))

    def table() -> None:
        st.markdown("**Loan-type scorecard**")
        st.dataframe(_scorecard(df), width="stretch", hide_index=True, column_config={
            "Applications": st.column_config.NumberColumn(format="%d"),
            "Approval rate (%)": st.column_config.NumberColumn(format="%.1f"),
            "Disbursed (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
            "Outstanding (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
            "30+ DPD rate (%)": st.column_config.NumberColumn(format="%.1f"),
        })
    _guard("Scorecard", table)


def _tab_risk(df: pd.DataFrame) -> None:
    p1, p2 = st.columns(2)
    metric = _pick(p1, "Risk metric", RISK_METRICS, "risk_metric", RISK_METRICS[0])
    dim_label = _pick(p2, "Break down by", list(DIMENSIONS), "risk_dim", "City")
    _guard("Risk breakdown", lambda: _plot(_fig_by_dim(df, dim_label, metric, 360), "risk_by_dim"))
    c1, c2 = st.columns(2)
    with c1:
        _guard("Delinquency chart", lambda: _plot(_fig_dpd(df), "risk_dpd"))
    with c2:
        _guard("Risk heatmap", lambda: _plot(
            _fig_heat(df, "Loan type", "Credit score band", "30+ DPD rate (%)"), "risk_heat"))

    def exposures() -> None:
        st.markdown("**Top 10 exposures (amount at risk)**")
        table = _top_exposures(df)
        if table.empty:
            st.caption("No 30+ DPD loans in the current selection.")
            return
        st.dataframe(table, width="stretch", hide_index=True, column_config={
            "DPD": st.column_config.NumberColumn(format="%d"),
            "Outstanding (₹ L)": st.column_config.NumberColumn(format="%.2f"),
            "At risk (₹ L)": st.column_config.NumberColumn(format="%.2f"),
        })
    _guard("Top exposures", exposures)


def _tab_acquisition(df: pd.DataFrame) -> None:
    c1, c2 = st.columns(2)
    with c1:
        _guard("Funnel", lambda: _plot(_fig_funnel(df), "acq_funnel"))
    with c2:
        _guard("Approval by channel", lambda: _plot(_fig_by_dim(df, "Channel", "Approval rate (%)"), "acq_channel"))
    c3, c4 = st.columns(2)
    with c3:
        _guard("Approval by credit band", lambda: _plot(
            _fig_by_dim(df, "Credit score band", "Approval rate (%)"), "acq_credit"))
    with c4:
        _guard("Rejection by employment", lambda: _plot(
            _fig_by_dim(df, "Employment", "Rejection rate (%)"), "acq_employment"))


def _tab_explorer(df: pd.DataFrame) -> None:
    """Free-form slicer: any metric by any dimension, optionally crossed with a second dimension."""
    p1, p2, p3 = st.columns(3)
    metric = _pick(p1, "Metric", list(METRICS), "exp_metric", "Applications")
    dim_label = _pick(p2, "Group by", list(DIMENSIONS), "exp_dim", "Loan type")
    cross_opts = ["None"] + [d for d in DIMENSIONS if d != dim_label]
    cross = _pick(p3, "Cross with", cross_opts, "exp_cross", "None")
    if cross == "None":
        _guard("Explorer chart", lambda: _plot(_fig_by_dim(df, dim_label, metric, 380), "exp_chart"))
    else:
        _guard("Explorer heatmap", lambda: _plot(_fig_heat(df, dim_label, cross, metric, 420), "exp_heat"))

    def table() -> None:
        dim = DIMENSIONS[dim_label]
        rows = [{dim_label: str(k), **{m: round(METRICS[m][0](g), 2) for m in METRICS}}
                for k, g in df.groupby(dim, observed=True)]
        data = pd.DataFrame(rows)
        if data.empty:
            return
        with st.expander("📋 View as table", expanded=False):
            st.dataframe(data.sort_values(metric, ascending=False), width="stretch", hide_index=True)
    _guard("Explorer table", table)


def _render_default_dashboard(df: pd.DataFrame) -> None:
    t_over, t_risk, t_acq, t_exp = st.tabs(["📊 Overview", "🚨 Risk", "🧲 Acquisition", "🔬 Segment explorer"])
    with t_over:
        _tab_overview(df)
    with t_risk:
        _guard("Risk tab", lambda: _tab_risk(df))
    with t_acq:
        _guard("Acquisition tab", lambda: _tab_acquisition(df))
    with t_exp:
        _guard("Segment explorer", lambda: _tab_explorer(df))

    suggestions = [c.questions[0] for c in EXAMPLE_CATEGORIES if c.questions][:3]
    if suggestions:
        st.caption("Try asking the copilot →")
        cols = st.columns(len(suggestions))
        for i, (col, q) in enumerate(zip(cols, suggestions)):
            if col.button(q, key=f"dash_ask_{i}", width="stretch"):
                _submit(q)
                st.rerun()
    _guard("Footer", lambda: _footer_strip(df, "dashboard"))


# ═══════════════════════════════════════════════════════════════════════════════
# copilot panel (right)
# ═══════════════════════════════════════════════════════════════════════════════
def _render_example_questions(processing: bool, expanded: bool) -> None:
    """Browsable example questions; a click submits the question like a typed one."""
    with st.expander("💡 Example Questions", expanded=expanded):
        st.caption("Answered from the live loan-portfolio data through the same workflow as a typed question.")
        tabs = st.tabs([f"{c.icon} {c.name}" for c in EXAMPLE_CATEGORIES])
        for ci, (tab, category) in enumerate(zip(tabs, EXAMPLE_CATEGORIES)):
            with tab:
                st.caption(category.description)
                for qi, question in enumerate(category.questions):
                    if st.button(question, key=f"example_{ci}_{qi}", width="stretch", disabled=processing):
                        _submit(question)
                        st.rerun()


def _render_evidence_expander(message: dict) -> None:
    with st.expander("🔎 Answer evidence", expanded=False):
        meta = message.get("meta") or {}
        table = message.get("df")
        insight = message.get("insight") if isinstance(message.get("insight"), dict) else {}
        if meta.get("route"):
            st.caption(f"**Route:** {meta['route']}")
        if message.get("scope"):
            st.caption(f"**Scope:** filtered · {message['scope']}")
        if isinstance(table, pd.DataFrame):
            st.caption(f"**Rows returned:** {len(table):,}")
        sql = str(insight.get("_sql") or "").strip()
        if sql:
            st.code(sql, language="sql")
        else:
            st.caption("Answered by application logic; the result table is the evidence.")


def _render_follow_ups(processing: bool) -> None:
    """'Suggested actions' chips shown once an answer exists; each is a normal question."""
    st.caption("Suggested actions")
    cols = st.columns(len(FOLLOW_UPS))
    for i, (col, (label, question)) in enumerate(zip(cols, FOLLOW_UPS)):
        if col.button(label, key=f"followup_{i}", width="stretch", disabled=processing):
            _submit(question)
            st.rerun()


def _render_input_area(processing: bool) -> None:
    with st.container(key="chat_input_wrap"):
        prompt = st.chat_input("Ask about loans, approvals, disbursals or delinquency…", disabled=processing)
    with st.container(key="mic_below_chat"):
        render_mic_recorder("voice_transcript")
    st.html("<div class='dt-ai-chat-note'>AI-generated insights · Verify before use</div>")
    if prompt:
        _submit(prompt)
        st.rerun()
    if st.session_state.get("voice_transcript"):
        if st.session_state.get("_voice_seen") != st.session_state["voice_transcript"]:
            st.session_state["voice_transcript_edit"] = st.session_state["voice_transcript"]
            st.session_state["_voice_seen"] = st.session_state["voice_transcript"]
        edited = st.text_area("🎙️ Speech converted to text — review and send",
                              key="voice_transcript_edit", height=68)
        s1, s2 = st.columns(2)
        if s1.button("➤ Send", key="voice_send_btn", type="primary", width="stretch", disabled=processing):
            st.session_state["voice_transcript"] = ""
            st.session_state["_voice_seen"] = None
            _submit(edited)
            st.rerun()
        if s2.button("✖ Discard", key="voice_discard_btn", width="stretch", disabled=processing):
            st.session_state["voice_transcript"] = ""
            st.session_state["_voice_seen"] = None
            st.rerun()
    for start in range(0, len(PRIMARY_ACTIONS), 3):
        chunk = PRIMARY_ACTIONS[start:start + 3]
        cols = st.columns(3)
        for col, (label, question) in zip(cols, chunk):
            if col.button(label, width="stretch", key=f"pill_{label}", disabled=processing):
                _submit(question)
                st.rerun()


def _short(text: str, n: int = 300) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def _render_messages(pairs: list, focus: int, processing: bool, show_result: bool, history: list,
                     base_df: pd.DataFrame, scope_note: str = "") -> None:
    """Compact chat thread (newest first). Full answers live on the canvas."""
    if not history and not processing:
        st.html("<div class='dt-hero-chat' style='padding-top:18px'><div class='dt-orb'>🧠</div>"
                "<div class='dt-welcome' style='font-size:1.35rem'>Welcome to DataTalk.AI</div>"
                "<div style='font-weight:700;margin-top:2px'>Chat with your loan-portfolio data</div>"
                "<div class='dt-muted' style='font-size:.8rem;margin-top:4px'>Ask a question and the dashboard "
                "on the left turns into your answer.</div></div>")
    if processing:
        with st.chat_message("user", avatar="🙋"):
            st.markdown(st.session_state["active_query"])
        _process_active_query(base_df, scope_note)  # a successful answer reruns itself; returning means it failed
        st.rerun()  # redraw so the logged error answer is shown together with its question
    for idx in range(len(pairs) - 1, -1, -1):
        user_msg, ai_msg = pairs[idx]
        with st.chat_message("user", avatar="🙋"):
            st.markdown(user_msg.get("content", ""))
        with st.chat_message("assistant", avatar="🧠"):
            st.markdown(_short(ai_msg.get("content", "")))
            if show_result and idx == focus:
                st.html("<span class='dt-ai-status'>✔ Canvas updated</span>")
            else:
                if st.button("📈 View on canvas", key=f"focus_{idx}"):
                    st.session_state["ai_view"] = "result"
                    st.session_state["ai_focus"] = idx
                    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# page
# ═══════════════════════════════════════════════════════════════════════════════
def render_ai_assistant(base_df: pd.DataFrame) -> None:
    st.html(_CSS)
    history = st.session_state["chat_history"]
    processing = st.session_state["active_query"] is not None
    done = history[:-1] if processing else history
    pairs = _pairs(done)

    if "ai_view" not in st.session_state:
        st.session_state["ai_view"] = "result" if pairs else "dashboard"
    focus = st.session_state.get("ai_focus")
    if focus is None or not (0 <= focus < len(pairs)):
        focus = len(pairs) - 1
    show_result = st.session_state["ai_view"] == "result" and bool(pairs or processing)

    # Dashboard filters (UI only). The copilot keeps using the full portfolio unless the scope toggle is on.
    fdf = _apply_filters(base_df)
    active = _active_filters(base_df)
    scope_on = bool(active) and bool(_filters().get("scope")) and not fdf.empty
    ai_df = fdf if scope_on else base_df
    scope_note = f"{len(fdf):,} of {len(base_df):,} applications" if scope_on else ""

    left, right = st.columns([13, 7], gap="medium")

    # ── left: canvas ───────────────────────────────────────────────────────────
    with left:
        h1, h2 = st.columns([5, 2], vertical_alignment="center")
        with h1:
            if show_result:
                scope_pill = "<span class='dt-ai-pill ai'>🎯 Filtered scope</span>" if scope_on else ""
                st.html("<div class='dt-ai-head'><div class='dt-ai-title'>🧠 AI Analysis</div>"
                        "<div class='dt-ai-sub'>Generated from your question · KPIs, charts, insights and evidence "
                        "below</div><div class='dt-ai-pills'><span class='dt-ai-pill ai'>✨ AI-generated</span>"
                        f"<span class='dt-ai-pill'>🛡️ Governed data</span>{scope_pill}</div></div>")
            else:
                filt_pill = (f"<span class='dt-ai-pill ai'>🎚️ {len(active)} filter{'s' if len(active) != 1 else ''}"
                             "</span>") if active else ""
                st.html("<div class='dt-ai-head'><div class='dt-ai-title'>Portfolio Overview</div>"
                        "<div class='dt-ai-sub'><span class='dt-ai-live'></span>Governed insights. Conversational "
                        "reporting.</div><div class='dt-ai-pills'><span class='dt-ai-pill'>🛡️ Governed data</span>"
                        f"<span class='dt-ai-pill'>🗃️ {len(fdf):,} of {len(base_df):,} applications</span>"
                        f"<span class='dt-ai-pill'>⚡ Live Databricks data</span>{filt_pill}</div></div>")
        with h2:
            if show_result and not processing:
                if st.button("← Back to dashboard", key="back_to_dashboard", width="stretch"):
                    st.session_state["ai_view"] = "dashboard"
                    st.rerun()
        if processing:
            _render_loading(st.session_state["active_query"])
        elif show_result:
            _render_canvas(pairs[focus], focus)
            _guard("Footer", lambda: _footer_strip(ai_df, "result"))
        else:
            _guard("Filter bar", lambda: _render_filter_bar(base_df, fdf, active))
            if fdf.empty:
                st.warning("No applications match the selected filters. Widen or reset the filters to see data.")
            else:
                _render_default_dashboard(fdf)

    # ── right: copilot ─────────────────────────────────────────────────────────
    with right:
        with st.container(key="ai_chat_panel", border=True):
            c1, c2 = st.columns([3, 2], vertical_alignment="center")
            c1.html("<div class='dt-ai-chat-title'>🧠 DataTalk Copilot</div>"
                    "<div class='dt-ai-chat-sub'><span class='dt-ai-live'></span>Connected to governed data</div>")
            if history and c2.button("🗑️ New chat", width="stretch", key="new_chat"):
                st.session_state["chat_history"] = []
                st.session_state["dashboard_df"] = base_df
                st.session_state["ai_view"] = "dashboard"
                st.session_state["ai_focus"] = None
                st.rerun()
            _render_scope_toggle(active, fdf, base_df)
            messages = st.container(height=CHAT_HEIGHT, border=False)  # filled last so the input shows while busy
            with st.container():
                if pairs:
                    _render_follow_ups(processing)
                _render_input_area(processing)
            if pairs:
                _render_evidence_expander(pairs[focus][1])
            _render_example_questions(processing, expanded=not history and not processing)
            with st.expander("🗂️ More quick actions", expanded=False):
                for title, buttons in MORE_ACTIONS:
                    st.caption(title)
                    for start in range(0, len(buttons), 2):
                        cols = st.columns(2)
                        for col, (label, question) in zip(cols, buttons[start:start + 2]):
                            if col.button(label, width="stretch", key=f"more_{label}", disabled=processing):
                                _submit(question)
                                st.rerun()
            with messages:
                _render_messages(pairs, focus, processing, show_result, history, ai_df, scope_note)











# """AI Assistant page: split-screen workspace.

# Left  : the canvas. By default it shows the portfolio dashboard (KPIs, charts, scorecard).
#         As soon as a question is asked, the default visuals are hidden and the canvas shows
#         the AI-generated answer (findings, charts, evidence tiles, insight tabs, data table).
#         "Back to dashboard" returns to the default view.
# Right : the DataTalk Copilot — chat history, text / voice input, quick actions and
#         example questions. The panel is sticky on wide screens.

# Backend flow is unchanged. Questions are answered by ``agents.supervisor_agent.Supervisor``
# (through ``core.runtime``); this module only handles interaction state and rendering. Typed,
# spoken, quick-action, example and dashboard-suggestion questions all enter the same workflow
# through :func:`_submit`.

# Charts in an AI answer are drawn by ``components.viz_switcher.render_answer_visuals``;
# changing the chart type there re-draws from the stored result table and never calls the
# supervisor, the LLM or SQL.

# Session-state keys kept: ``chat_history``, ``active_query``, ``dashboard_df``,
# ``voice_transcript``, ``voice_transcript_edit``, ``_voice_seen``.
# New UI-only keys: ``ai_view`` ("dashboard" | "result") and ``ai_focus`` (index of the answer
# shown on the canvas; ``None`` = latest).
# """
# from __future__ import annotations

# from html import escape
# from types import SimpleNamespace

# import numpy as np
# import pandas as pd
# import plotly.graph_objects as go
# import streamlit as st
# from plotly.subplots import make_subplots

# from components.email_draft import render_email_draft
# from components.insight_panel import render_insight_panel
# from components.viz_switcher import render_answer_visuals
# from core import auth, runtime
# from core.data import fmt_inr
# from core.example_questions import EXAMPLE_CATEGORIES
# from core.plot_style import (
#     DPD_BUCKET_COLORS,
#     LOAN_TYPE_COLORS,
#     PALETTE,
#     PLOTLY_CONFIG,
#     style_figure,
# )
# from speech_utils import render_mic_recorder, render_speaker_button

# PRIMARY_ACTIONS = [
#     ("🔮 Forecast", "forecast next 6 months"),
#     ("🚨 Anomalies", "detect anomalies"),
#     ("⚠️ Delinquent", "delinquent loans"),
#     ("🏙️ Cities", "top cities"),
#     ("🔀 Compare", "Compare Mumbai vs Delhi side by side"),
# ]
# MAX_HISTORY_MESSAGES = 100  # 50 question/answer pairs kept per session (tables + figures live in session memory)
# MORE_ACTIONS = [
#     ("🚨 Risk & anomalies", [("⚠️ NPA loans", "NPA loans"), ("⏳ Pending disbursal", "Pending disbursal"),
#                             ("🎯 Risk overview", "Risk overview"), ("🚫 Rejected applications", "Rejected applications")]),
#     ("📊 Quick analysis", [("📈 Monthly trend", "Monthly trend"), ("🌍 By city", "Loans by city"),
#                           ("📲 By channel", "Channel analysis"), ("💼 Employment", "Employment breakdown"),
#                           ("🏷️ By loan type", "Loan type breakdown"), ("🧮 Credit score", "Credit score analysis")]),
# ]
# CHAT_HEIGHT = 380  # px, scrollable message area of the copilot panel

# _CSS = """
# <style>
# .dt-ai-head{margin:2px 0 10px;}
# .dt-ai-title{font-size:1.5rem;font-weight:800;letter-spacing:-.3px;line-height:1.15;}
# .dt-ai-sub{font-size:.86rem;opacity:.72;margin-top:3px;}
# .dt-ai-live{display:inline-block;width:8px;height:8px;border-radius:50%;background:#10b981;
#   box-shadow:0 0 0 3px rgba(16,185,129,.2);margin-right:6px;}
# .dt-ai-banner{display:flex;gap:12px;align-items:flex-start;padding:12px 16px;margin:4px 0 12px;
#   border:1px solid rgba(59,130,246,.35);border-left:4px solid #3b82f6;border-radius:12px;
#   background:rgba(59,130,246,.09);font-size:.9rem;line-height:1.55;}
# .dt-ai-banner .ic{font-size:1.1rem;line-height:1.4;}
# .dt-ai-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:6px 0 14px;}
# .dt-ai-kpi{border:1px solid var(--dt-border);border-radius:12px;padding:11px 14px;background:var(--dt-surface);}
# .dt-ai-kpi .l{font-size:.68rem;text-transform:uppercase;letter-spacing:.07em;font-weight:700;opacity:.72;}
# .dt-ai-kpi .v{font-size:1.45rem;font-weight:800;line-height:1.2;margin:3px 0 1px;}
# .dt-ai-kpi .s{font-size:.72rem;opacity:.62;}
# .dt-ai-qchip{display:inline-block;max-width:100%;padding:6px 14px;margin:0 0 10px;border-radius:999px;
#   border:1px solid var(--dt-border);background:var(--dt-surface-strong);font-size:.86rem;font-weight:600;}
# .dt-ai-chat-title{font-size:1.02rem;font-weight:800;}
# .dt-ai-chat-sub{font-size:.72rem;opacity:.7;}
# .dt-ai-skel{height:92px;border-radius:12px;margin:8px 0;
#   background:linear-gradient(90deg,var(--dt-surface) 25%,var(--dt-surface-strong) 50%,var(--dt-surface) 75%);
#   background-size:200% 100%;animation:dt-ai-shimmer 1.4s infinite linear;}
# @keyframes dt-ai-shimmer{0%{background-position:200% 0}100%{background-position:-200% 0}}
# [data-testid="stColumn"]:has(> div > .st-key-ai_chat_panel),
# [data-testid="stColumn"]:has(.st-key-ai_chat_panel){align-self:stretch;}
# @media (min-width:1000px){
#   .st-key-ai_chat_panel{position:sticky;top:4.4rem;max-height:calc(100vh - 5.2rem);overflow-y:auto;}
# }
# </style>
# """


# # ═══════════════════════════════════════════════════════════════════════════════
# # interaction state
# # ═══════════════════════════════════════════════════════════════════════════════
# def _submit(question: str) -> None:
#     text = " ".join((question or "").split())
#     if text:
#         auth.audit("question", **auth.question_fields(text))
#         st.session_state["chat_history"].append({"role": "user", "content": text})
#         st.session_state["active_query"] = text
#         st.session_state["ai_view"] = "result"  # hide the default dashboard, show AI results
#         st.session_state["ai_focus"] = None


# def _process_active_query(base_df: pd.DataFrame) -> None:
#     question = st.session_state["active_query"]
#     with st.chat_message("assistant", avatar="🧠"):
#         with st.status("🔍 DataTalk.AI is analysing…", expanded=True) as status:
#             try:
#                 answer = runtime.get_supervisor().answer(question, runtime.question_context(base_df), status.write)
#             except Exception:  # keep the chat usable; details go to the server log
#                 runtime.log.exception("question processing failed")
#                 status.update(label="Something went wrong", state="error")
#                 st.session_state["chat_history"].append(
#                     {"role": "assistant", "content": "Unable to complete this request. Please retry; the error "
#                                                      "has been logged.", "meta": {"route": "error"}})
#                 st.session_state["active_query"] = None
#                 return
#             status.update(label="✅ Analysis ready", state="complete", expanded=False)
#     st.session_state["chat_history"].append({
#         "role": "assistant", "content": answer.text, "df": answer.table, "figs": list(answer.figures),
#         "insight": answer.insight, "meta": answer.meta,
#     })
#     del st.session_state["chat_history"][:-MAX_HISTORY_MESSAGES]
#     st.session_state["dashboard_df"] = answer.filtered_df if answer.filtered_df is not None else base_df
#     runtime.record_answer_telemetry(answer.meta)
#     st.session_state["active_query"] = None
#     st.rerun()


# def _pairs(done: list) -> list:
#     return [(done[i], done[i + 1]) for i in range(0, len(done) - 1, 2)
#             if done[i].get("role") == "user" and done[i + 1].get("role") == "assistant"]


# # ═══════════════════════════════════════════════════════════════════════════════
# # AI answer rendering (left canvas, result mode)
# # ═══════════════════════════════════════════════════════════════════════════════
# def _render_figures(figs: list, key: str) -> None:
#     if not figs:
#         return
#     if len(figs) == 1:
#         st.plotly_chart(figs[0], width="stretch", key=f"{key}_f0", config=PLOTLY_CONFIG)
#         return
#     if len(figs) > 2:
#         st.plotly_chart(figs[0], width="stretch", key=f"{key}_f0", config=PLOTLY_CONFIG)
#         rest = list(enumerate(figs))[1:]
#     else:
#         rest = list(enumerate(figs))
#     for i in range(0, len(rest), 2):
#         cols = st.columns(2)
#         for col, (idx, fig) in zip(cols, rest[i:i + 2]):
#             with col:
#                 st.plotly_chart(fig, width="stretch", key=f"{key}_f{idx}", config=PLOTLY_CONFIG)


# def _answer_view(message: dict) -> SimpleNamespace:
#     """Read-only view of a stored chat message in the shape the chart switcher expects.

#     Chat history stores answers as dicts (``content``/``df``/``figs``/``insight``/``meta``);
#     the route is recorded in ``meta`` by the supervisor.
#     """
#     meta = message.get("meta") or {}
#     return SimpleNamespace(table=message.get("df"), figures=list(message.get("figs") or []), meta=meta,
#                            insight=message.get("insight"), route=meta.get("route", ""))


# def render_answer(message: dict, key: str, question: str = "") -> None:
#     """Render one assistant turn: findings, charts, evidence + insight tabs, actions, data table."""
#     with st.container(border=True):
#         st.markdown("**🧠 AI Insight Findings**")
#         st.markdown(message.get("content", ""))
#         if message.get("content"):
#             render_speaker_button(message["content"], key=key)
#     render_answer_visuals(_answer_view(message), key, render_original=_render_figures)
#     if message.get("insight"):
#         render_insight_panel(message["insight"], result_df=message.get("df"), card_key=key,
#                              answer_text=message.get("content", ""))
#     render_email_draft(message, key, question)
#     table = message.get("df")
#     if isinstance(table, pd.DataFrame) and not table.empty:
#         with st.expander("📊 View result data", expanded=False):
#             st.dataframe(table, width="stretch", hide_index=True)


# def _render_canvas(pair: tuple, idx: int) -> None:
#     user_msg, ai_msg = pair
#     question = user_msg.get("content", "")
#     st.html(f"<div class='dt-ai-qchip'>🙋 {escape(question)}</div>")
#     render_answer(ai_msg, key=f"hist_{idx}", question=question)


# def _render_loading(question: str) -> None:
#     st.html(f"<div class='dt-ai-qchip'>🙋 {escape(question)}</div>")
#     st.info("🔍 Analysing your question — the findings, charts and insights will replace the dashboard here.")
#     st.html("<div class='dt-ai-skel'></div><div class='dt-ai-skel' style='height:240px'></div>"
#             "<div class='dt-ai-skel'></div>")


# # ═══════════════════════════════════════════════════════════════════════════════
# # default dashboard (left canvas, dashboard mode)
# # ═══════════════════════════════════════════════════════════════════════════════
# def _guard(label: str, fn) -> None:
#     """Run one dashboard section; a failure must never break the rest of the tab."""
#     try:
#         fn()
#     except Exception:
#         runtime.log.exception("AI Assistant dashboard section failed: %s", label)
#         st.caption(f"⚠️ {label} is unavailable for the current data.")


# def _kpi_tile(label: str, value: str, sub: str) -> str:
#     return (f"<div class='dt-ai-kpi'><div class='l'>{escape(label)}</div><div class='v'>{escape(value)}</div>"
#             f"<div class='s'>{escape(sub)}</div></div>")


# def _rate(num: float, den: float) -> float:
#     return float(num) / float(den) * 100 if den else 0.0


# def _headline(df: pd.DataFrame) -> str:
#     """Deterministic 'key insight' banner computed from the data (no LLM)."""
#     booked = df[df["IsBooked"]]
#     parts = []
#     if not booked.empty:
#         par = booked.groupby("Loan_Type")["IsPAR30"].agg(["mean", "size"])
#         par = par[par["size"] >= 30]
#         portfolio = float(booked["IsPAR30"].mean()) * 100
#         if not par.empty:
#             name = par["mean"].idxmax()
#             parts.append(f"<b>{escape(str(name))}</b> has the highest 30+ DPD rate at "
#                          f"<b>{par.loc[name, 'mean'] * 100:.1f}%</b> (portfolio {portfolio:.1f}%).")
#         city = booked.groupby("City")["Outstanding_Balance_INR"].sum().sort_values(ascending=False)
#         if not city.empty and city.sum() > 0:
#             parts.append(f"<b>{escape(str(city.index[0]))}</b> holds <b>{city.iloc[0] / city.sum() * 100:.0f}%</b> "
#                          f"of the outstanding balance ({fmt_inr(city.iloc[0])}).")
#     decided = int(df["IsDecided"].sum())
#     if decided:
#         parts.append(f"Approval rate is <b>{_rate(df['IsApproved'].sum(), decided):.1f}%</b> across "
#                      f"{decided:,} decided applications.")
#     return " ".join(parts) or "Ask the copilot a question to start exploring the portfolio."


# def _kpi_strip(df: pd.DataFrame) -> None:
#     booked = df[df["IsBooked"]]
#     decided = int(df["IsDecided"].sum())
#     tiles = [
#         _kpi_tile("Booked loans", f"{len(booked):,}", f"of {len(df):,} applications"),
#         _kpi_tile("Rejection rate", f"{_rate(df['IsRejected'].sum(), decided):.1f}%",
#                   f"{int(df['IsRejected'].sum()):,} rejected"),
#         _kpi_tile("Pending disbursal", f"{int(df['IsPendingDisbursal'].sum()):,}", "approved, not yet disbursed"),
#         _kpi_tile("Amount at risk", fmt_inr(df["AmountAtRiskINR"].sum()), "outstanding on 30+ DPD loans"),
#         _kpi_tile("NPA loans", f"{int(booked['IsNPA'].sum()):,}" if not booked.empty else "0", "beyond the NPA DPD limit"),
#         _kpi_tile("Avg interest rate", f"{booked['Interest_Rate_Pct'].mean():.2f}%" if not booked.empty else "N/A",
#                   "booked loans"),
#     ]
#     st.html(f"<div class='dt-ai-kpis'>{''.join(tiles)}</div>")


# def _fig_monthly(df: pd.DataFrame) -> go.Figure:
#     d = df[df["ApplicationMonth"].notna() & (df["ApplicationMonth"].astype(str) != "NaT")]
#     g = (d.groupby("ApplicationMonth").agg(apps=("ApplicationMonth", "size"), approved=("IsApproved", "sum"),
#                                            decided=("IsDecided", "sum")).sort_index().tail(24))
#     g["rate"] = np.where(g["decided"] > 0, g["approved"] / g["decided"].replace(0, np.nan) * 100, np.nan)
#     fig = make_subplots(specs=[[{"secondary_y": True}]])
#     fig.add_trace(go.Bar(x=g.index.astype(str), y=g["apps"], name="Applications", marker_color=PALETTE[0],
#                          opacity=0.85, hovertemplate="%{x}<br>Applications: %{y:,}<extra></extra>"),
#                   secondary_y=False)
#     fig.add_trace(go.Scatter(x=g.index.astype(str), y=g["rate"], name="Approval rate", mode="lines+markers",
#                              line=dict(color=PALETTE[2], width=3), marker=dict(size=6),
#                              hovertemplate="%{x}<br>Approval rate: %{y:.1f}%<extra></extra>"), secondary_y=True)
#     style_figure(fig, 330)
#     fig.update_layout(title_text="Monthly applications & approval rate", hovermode="x unified",
#                       legend=dict(orientation="h", y=1.14, x=0), bargap=0.25)
#     fig.update_yaxes(secondary_y=True, showgrid=False, ticksuffix="%", rangemode="tozero")
#     fig.update_xaxes(tickangle=-35, nticks=12)
#     return fig


# def _fig_loan_type(df: pd.DataFrame) -> go.Figure:
#     b = df[df["IsBooked"]]
#     g = (b.groupby("Loan_Type")["Approved_Loan_Amount_INR"].sum().sort_values(ascending=False) / 1e7)
#     names = [str(i) for i in g.index]
#     fig = go.Figure(go.Bar(
#         x=names, y=g.values, marker_color=[LOAN_TYPE_COLORS.get(n, PALETTE[0]) for n in names],
#         text=[f"₹{v:,.1f} Cr" for v in g.values], textposition="outside", cliponaxis=False,
#         hovertemplate="%{x}<br>Disbursed: ₹%{y:,.2f} Cr<extra></extra>"))
#     style_figure(fig, 330)
#     fig.update_layout(title_text="Disbursed amount by loan type (₹ Cr)", showlegend=False, bargap=0.35)
#     fig.update_yaxes(rangemode="tozero")
#     return fig


# def _fig_city(df: pd.DataFrame) -> go.Figure:
#     b = df[df["IsBooked"]]
#     g = (b.groupby("City").agg(out=("Outstanding_Balance_INR", "sum"), par=("IsPAR30", "mean"))
#          .sort_values("out", ascending=False).head(8).iloc[::-1])
#     fig = go.Figure(go.Bar(
#         y=[str(i) for i in g.index], x=g["out"] / 1e7, orientation="h",
#         marker=dict(color=g["par"] * 100, colorscale=[[0, "#10b981"], [0.5, "#f59e0b"], [1, "#ef4444"]],
#                     colorbar=dict(title=dict(text="30+ DPD %"), thickness=10, len=0.75)),
#         text=[f"₹{v:,.1f} Cr" for v in g["out"] / 1e7], textposition="outside", cliponaxis=False,
#         customdata=g["par"] * 100,
#         hovertemplate="%{y}<br>Outstanding: ₹%{x:,.2f} Cr<br>30+ DPD rate: %{customdata:.1f}%<extra></extra>"))
#     style_figure(fig, 330, dict(l=10, r=40, t=56, b=20))
#     fig.update_layout(title_text="Top cities by outstanding balance (colour = 30+ DPD rate)", showlegend=False)
#     fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)", title="₹ Cr")
#     fig.update_yaxes(showgrid=False)
#     return fig


# def _fig_dpd(df: pd.DataFrame) -> go.Figure:
#     order = ["Current", "1-30 DPD", "31-60 DPD", "61-90 DPD", "90+ DPD"]
#     b = df[df["IsBooked"]]
#     counts = b["DPDBucket"].value_counts().reindex(order).fillna(0)
#     total = counts.sum() or 1
#     fig = go.Figure(go.Bar(
#         x=order, y=counts.values, marker_color=[DPD_BUCKET_COLORS.get(o, PALETTE[0]) for o in order],
#         text=[f"{int(n):,} ({n / total * 100:.1f}%)" for n in counts.values], textposition="outside",
#         cliponaxis=False, hovertemplate="%{x}<br>Loans: %{y:,}<extra></extra>"))
#     style_figure(fig, 330)
#     fig.update_layout(title_text="Delinquency profile of booked loans", showlegend=False, bargap=0.3)
#     fig.update_yaxes(rangemode="tozero")
#     return fig


# def _scorecard(df: pd.DataFrame) -> pd.DataFrame:
#     rows = []
#     for name, d in df.groupby("Loan_Type"):
#         b = d[d["IsBooked"]]
#         rows.append({
#             "Loan type": str(name),
#             "Applications": int(len(d)),
#             "Approval rate (%)": round(_rate(d["IsApproved"].sum(), d["IsDecided"].sum()), 1),
#             "Disbursed (₹ Cr)": round(float(b["Approved_Loan_Amount_INR"].sum()) / 1e7, 2),
#             "Outstanding (₹ Cr)": round(float(b["Outstanding_Balance_INR"].sum()) / 1e7, 2),
#             "30+ DPD rate (%)": round(_rate(b["IsPAR30"].sum(), len(b)), 1),
#         })
#     return pd.DataFrame(rows).sort_values("Disbursed (₹ Cr)", ascending=False)


# def _plot(fig: go.Figure, key: str) -> None:
#     st.plotly_chart(fig, width="stretch", key=key, config=PLOTLY_CONFIG)


# def _render_default_dashboard(df: pd.DataFrame) -> None:
#     _guard("Key insight", lambda: st.html(f"<div class='dt-ai-banner'><span class='ic'>💡</span>"
#                                            f"<div>{_headline(df)}</div></div>"))
#     _guard("Portfolio snapshot", lambda: _kpi_strip(df))
#     c1, c2 = st.columns(2)
#     with c1:
#         _guard("Monthly trend", lambda: _plot(_fig_monthly(df), "dash_monthly"))
#     with c2:
#         _guard("Loan type chart", lambda: _plot(_fig_loan_type(df), "dash_loan_type"))
#     c3, c4 = st.columns(2)
#     with c3:
#         _guard("City chart", lambda: _plot(_fig_city(df), "dash_city"))
#     with c4:
#         _guard("Delinquency chart", lambda: _plot(_fig_dpd(df), "dash_dpd"))

#     def table() -> None:
#         st.markdown("**Loan-type scorecard**")
#         st.dataframe(_scorecard(df), width="stretch", hide_index=True, column_config={
#             "Applications": st.column_config.NumberColumn(format="%d"),
#             "Approval rate (%)": st.column_config.NumberColumn(format="%.1f"),
#             "Disbursed (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
#             "Outstanding (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
#             "30+ DPD rate (%)": st.column_config.NumberColumn(format="%.1f"),
#         })
#     _guard("Scorecard", table)

#     suggestions = [c.questions[0] for c in EXAMPLE_CATEGORIES if c.questions][:3]
#     if suggestions:
#         st.caption("Try asking the copilot →")
#         cols = st.columns(len(suggestions))
#         for i, (col, q) in enumerate(zip(cols, suggestions)):
#             if col.button(q, key=f"dash_ask_{i}", width="stretch"):
#                 _submit(q)
#                 st.rerun()
#     st.caption(f"Source: governed loan-portfolio data · {len(df):,} applications · "
#                "ask a question and these visuals are replaced by the AI-generated analysis.")


# # ═══════════════════════════════════════════════════════════════════════════════
# # copilot panel (right)
# # ═══════════════════════════════════════════════════════════════════════════════
# def _render_example_questions(processing: bool, expanded: bool) -> None:
#     """Browsable example questions; a click submits the question like a typed one."""
#     with st.expander("💡 Example Questions", expanded=expanded):
#         st.caption("Answered from the live loan-portfolio data through the same workflow as a typed question.")
#         tabs = st.tabs([f"{c.icon} {c.name}" for c in EXAMPLE_CATEGORIES])
#         for ci, (tab, category) in enumerate(zip(tabs, EXAMPLE_CATEGORIES)):
#             with tab:
#                 st.caption(category.description)
#                 for qi, question in enumerate(category.questions):
#                     if st.button(question, key=f"example_{ci}_{qi}", width="stretch", disabled=processing):
#                         _submit(question)
#                         st.rerun()


# def _render_evidence_expander(message: dict) -> None:
#     with st.expander("🔎 Answer evidence", expanded=False):
#         meta = message.get("meta") or {}
#         table = message.get("df")
#         insight = message.get("insight") if isinstance(message.get("insight"), dict) else {}
#         if meta.get("route"):
#             st.caption(f"**Route:** {meta['route']}")
#         if isinstance(table, pd.DataFrame):
#             st.caption(f"**Rows returned:** {len(table):,}")
#         sql = str(insight.get("_sql") or "").strip()
#         if sql:
#             st.code(sql, language="sql")
#         else:
#             st.caption("Answered by application logic; the result table is the evidence.")


# def _render_input_area(processing: bool) -> None:
#     with st.container(key="chat_input_wrap"):
#         prompt = st.chat_input("Ask about loans, approvals, disbursals or delinquency…", disabled=processing)
#     with st.container(key="mic_below_chat"):
#         render_mic_recorder("voice_transcript")
#     if prompt:
#         _submit(prompt)
#         st.rerun()
#     if st.session_state.get("voice_transcript"):
#         if st.session_state.get("_voice_seen") != st.session_state["voice_transcript"]:
#             st.session_state["voice_transcript_edit"] = st.session_state["voice_transcript"]
#             st.session_state["_voice_seen"] = st.session_state["voice_transcript"]
#         edited = st.text_area("🎙️ Speech converted to text — review and send",
#                               key="voice_transcript_edit", height=68)
#         s1, s2 = st.columns(2)
#         if s1.button("➤ Send", key="voice_send_btn", type="primary", width="stretch", disabled=processing):
#             st.session_state["voice_transcript"] = ""
#             st.session_state["_voice_seen"] = None
#             _submit(edited)
#             st.rerun()
#         if s2.button("✖ Discard", key="voice_discard_btn", width="stretch", disabled=processing):
#             st.session_state["voice_transcript"] = ""
#             st.session_state["_voice_seen"] = None
#             st.rerun()
#     for start in range(0, len(PRIMARY_ACTIONS), 3):
#         chunk = PRIMARY_ACTIONS[start:start + 3]
#         cols = st.columns(3)
#         for col, (label, question) in zip(cols, chunk):
#             if col.button(label, width="stretch", key=f"pill_{label}", disabled=processing):
#                 _submit(question)
#                 st.rerun()


# def _short(text: str, n: int = 300) -> str:
#     text = " ".join(str(text or "").split())
#     return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


# def _render_messages(pairs: list, focus: int, processing: bool, show_result: bool, history: list,
#                      base_df: pd.DataFrame) -> None:
#     """Compact chat thread (newest first). Full answers live on the canvas."""
#     if not history and not processing:
#         st.html("<div class='dt-hero-chat' style='padding-top:18px'><div class='dt-orb'>🧠</div>"
#                 "<div class='dt-welcome' style='font-size:1.35rem'>Welcome to DataTalk.AI</div>"
#                 "<div style='font-weight:700;margin-top:2px'>Chat with your loan-portfolio data</div>"
#                 "<div class='dt-muted' style='font-size:.8rem;margin-top:4px'>Ask a question and the dashboard "
#                 "on the left turns into your answer.</div></div>")
#     if processing:
#         with st.chat_message("user", avatar="🙋"):
#             st.markdown(st.session_state["active_query"])
#         _process_active_query(base_df)  # a successful answer reruns itself; returning means it failed
#         st.rerun()  # redraw so the logged error answer is shown together with its question
#     for idx in range(len(pairs) - 1, -1, -1):
#         user_msg, ai_msg = pairs[idx]
#         with st.chat_message("user", avatar="🙋"):
#             st.markdown(user_msg.get("content", ""))
#         with st.chat_message("assistant", avatar="🧠"):
#             st.markdown(_short(ai_msg.get("content", "")))
#             if not (show_result and idx == focus):
#                 if st.button("📈 View on canvas", key=f"focus_{idx}"):
#                     st.session_state["ai_view"] = "result"
#                     st.session_state["ai_focus"] = idx
#                     st.rerun()


# # ═══════════════════════════════════════════════════════════════════════════════
# # page
# # ═══════════════════════════════════════════════════════════════════════════════
# def render_ai_assistant(base_df: pd.DataFrame) -> None:
#     st.html(_CSS)
#     history = st.session_state["chat_history"]
#     processing = st.session_state["active_query"] is not None
#     done = history[:-1] if processing else history
#     pairs = _pairs(done)

#     if "ai_view" not in st.session_state:
#         st.session_state["ai_view"] = "result" if pairs else "dashboard"
#     focus = st.session_state.get("ai_focus")
#     if focus is None or not (0 <= focus < len(pairs)):
#         focus = len(pairs) - 1
#     show_result = st.session_state["ai_view"] == "result" and bool(pairs or processing)

#     left, right = st.columns([13, 7], gap="medium")

#     # ── left: canvas ───────────────────────────────────────────────────────────
#     with left:
#         h1, h2 = st.columns([5, 2], vertical_alignment="center")
#         with h1:
#             if show_result:
#                 st.html("<div class='dt-ai-head'><div class='dt-ai-title'>🧠 AI Analysis</div>"
#                         "<div class='dt-ai-sub'>Generated from your question · charts, insights and evidence below"
#                         "</div></div>")
#             else:
#                 st.html("<div class='dt-ai-head'><div class='dt-ai-title'>Portfolio Overview</div>"
#                         "<div class='dt-ai-sub'><span class='dt-ai-live'></span>Governed insights. Conversational "
#                         "reporting.</div></div>")
#         with h2:
#             if show_result and not processing:
#                 if st.button("← Back to dashboard", key="back_to_dashboard", width="stretch"):
#                     st.session_state["ai_view"] = "dashboard"
#                     st.rerun()
#         if processing:
#             _render_loading(st.session_state["active_query"])
#         elif show_result:
#             _render_canvas(pairs[focus], focus)
#         else:
#             _render_default_dashboard(base_df)

#     # ── right: copilot ─────────────────────────────────────────────────────────
#     with right:
#         with st.container(key="ai_chat_panel", border=True):
#             c1, c2 = st.columns([3, 2], vertical_alignment="center")
#             c1.html("<div class='dt-ai-chat-title'>🧠 DataTalk Copilot</div>"
#                     "<div class='dt-ai-chat-sub'><span class='dt-ai-live'></span>Live Databricks data</div>")
#             if history and c2.button("🗑️ New chat", width="stretch", key="new_chat"):
#                 st.session_state["chat_history"] = []
#                 st.session_state["dashboard_df"] = base_df
#                 st.session_state["ai_view"] = "dashboard"
#                 st.session_state["ai_focus"] = None
#                 st.rerun()
#             messages = st.container(height=CHAT_HEIGHT, border=False)  # filled last so the input shows while busy
#             with st.container():
#                 _render_input_area(processing)
#             if pairs:
#                 _render_evidence_expander(pairs[focus][1])
#             _render_example_questions(processing, expanded=not history and not processing)
#             with st.expander("🗂️ More quick actions", expanded=False):
#                 for title, buttons in MORE_ACTIONS:
#                     st.caption(title)
#                     for start in range(0, len(buttons), 2):
#                         cols = st.columns(2)
#                         for col, (label, question) in zip(cols, buttons[start:start + 2]):
#                             if col.button(label, width="stretch", key=f"more_{label}", disabled=processing):
#                                 _submit(question)
#                                 st.rerun()
#             with messages:
#                 _render_messages(pairs, focus, processing, show_result, history, base_df)


















# """AI Assistant page: chat input (text or voice), quick actions, example questions
# and the answer thread.

# Questions are answered by ``agents.supervisor_agent.Supervisor``; this module only
# handles interaction state and rendering. Typed, spoken, quick-action and example
# questions all enter the same workflow through :func:`_submit`.

# Charts are drawn by ``components.viz_switcher.render_answer_visuals``: it shows the
# answer's original figures (same two-column layout as before) and, when the result
# supports more than one meaningful chart type, a compact "Visualization" selector.
# Changing the selection re-draws only that chart from the stored result table — it
# never calls the supervisor, the LLM or SQL.
# """
# from __future__ import annotations

# from types import SimpleNamespace

# import pandas as pd
# import streamlit as st

# from components.email_draft import render_email_draft
# from components.insight_panel import render_insight_panel
# from components.ui import section
# from components.viz_switcher import render_answer_visuals
# from core import auth, runtime
# from core.example_questions import EXAMPLE_CATEGORIES
# from core.plot_style import PLOTLY_CONFIG
# from speech_utils import render_mic_recorder, render_speaker_button

# PRIMARY_ACTIONS = [
#     ("🔮 Forecast", "forecast next 6 months"),
#     ("🚨 Anomalies", "detect anomalies"),
#     ("⚠️ Delinquent", "delinquent loans"),
#     ("🏙️ Cities", "top cities"),
#     ("🔀 Compare", "Compare Mumbai vs Delhi side by side"),
# ]
# MAX_HISTORY_MESSAGES = 100  # 50 question/answer pairs kept per session (tables + figures live in session memory)
# MORE_ACTIONS = [
#     ("🚨 Risk & anomalies", [("⚠️ NPA loans", "NPA loans"), ("⏳ Pending disbursal", "Pending disbursal"),
#                             ("🎯 Risk overview", "Risk overview"), ("🚫 Rejected applications", "Rejected applications")]),
#     ("📊 Quick analysis", [("📈 Monthly trend", "Monthly trend"), ("🌍 By city", "Loans by city"),
#                           ("📲 By channel", "Channel analysis"), ("💼 Employment", "Employment breakdown"),
#                           ("🏷️ By loan type", "Loan type breakdown"), ("🧮 Credit score", "Credit score analysis")]),
# ]


# def _submit(question: str) -> None:
#     text = " ".join((question or "").split())
#     if text:
#         auth.audit("question", **auth.question_fields(text))
#         st.session_state["chat_history"].append({"role": "user", "content": text})
#         st.session_state["active_query"] = text


# def _process_active_query(base_df: pd.DataFrame) -> None:
#     question = st.session_state["active_query"]
#     with st.chat_message("assistant", avatar="🧠"):
#         with st.status("🔍 DataTalk.AI is analysing…", expanded=True) as status:
#             try:
#                 answer = runtime.get_supervisor().answer(question, runtime.question_context(base_df), status.write)
#             except Exception:  # keep the chat usable; details go to the server log
#                 runtime.log.exception("question processing failed")
#                 status.update(label="Something went wrong", state="error")
#                 st.session_state["chat_history"].append(
#                     {"role": "assistant", "content": "Unable to complete this request. Please retry; the error "
#                                                      "has been logged.", "meta": {"route": "error"}})
#                 st.session_state["active_query"] = None
#                 return
#             status.update(label="✅ Analysis ready", state="complete", expanded=False)
#     st.session_state["chat_history"].append({
#         "role": "assistant", "content": answer.text, "df": answer.table, "figs": list(answer.figures),
#         "insight": answer.insight, "meta": answer.meta,
#     })
#     del st.session_state["chat_history"][:-MAX_HISTORY_MESSAGES]
#     st.session_state["dashboard_df"] = answer.filtered_df if answer.filtered_df is not None else base_df
#     runtime.record_answer_telemetry(answer.meta)
#     st.session_state["active_query"] = None
#     st.rerun()


# def _render_figures(figs: list, key: str) -> None:
#     if not figs:
#         return
#     if len(figs) == 1:
#         st.plotly_chart(figs[0], width="stretch", key=f"{key}_f0", config=PLOTLY_CONFIG)
#         return
#     if len(figs) > 2:
#         st.plotly_chart(figs[0], width="stretch", key=f"{key}_f0", config=PLOTLY_CONFIG)
#         rest = list(enumerate(figs))[1:]
#     else:
#         rest = list(enumerate(figs))
#     for i in range(0, len(rest), 2):
#         cols = st.columns(2)
#         for col, (idx, fig) in zip(cols, rest[i:i + 2]):
#             with col:
#                 st.plotly_chart(fig, width="stretch", key=f"{key}_f{idx}", config=PLOTLY_CONFIG)


# def _answer_view(message: dict) -> SimpleNamespace:
#     """Read-only view of a stored chat message in the shape the chart switcher expects.

#     Chat history stores answers as dicts (``content``/``df``/``figs``/``insight``/``meta``);
#     the route is recorded in ``meta`` by the supervisor.
#     """
#     meta = message.get("meta") or {}
#     return SimpleNamespace(table=message.get("df"), figures=list(message.get("figs") or []), meta=meta,
#                            insight=message.get("insight"), route=meta.get("route", ""))


# def render_answer(message: dict, key: str, question: str = "") -> None:
#     """Render one assistant turn (text, charts, read-aloud, insight panel, table)."""
#     st.markdown("**AI Insight Findings**")
#     st.markdown(message.get("content", ""))
#     render_answer_visuals(_answer_view(message), key, render_original=_render_figures)
#     render_email_draft(message, key, question)
#     if message.get("content"):
#         render_speaker_button(message["content"], key=key)
#     if message.get("insight"):
#         st.divider()
#         render_insight_panel(message["insight"], result_df=message.get("df"), card_key=key,
#                              answer_text=message.get("content", ""))
#     table = message.get("df")
#     if isinstance(table, pd.DataFrame) and not table.empty:
#         with st.expander("📊 View result data", expanded=False):
#             st.dataframe(table, width="stretch", hide_index=True)


# def _render_example_questions(processing: bool, expanded: bool) -> None:
#     """Browsable example questions; a click submits the question like a typed one."""
#     with st.expander("💡 Example Questions", expanded=expanded):
#         st.caption("Each example is answered from the live loan-portfolio data through the same workflow as a typed "
#                    "question.")
#         tabs = st.tabs([f"{c.icon} {c.name}" for c in EXAMPLE_CATEGORIES])
#         for ci, (tab, category) in enumerate(zip(tabs, EXAMPLE_CATEGORIES)):
#             with tab:
#                 st.caption(category.description)
#                 cols = st.columns(2)
#                 for qi, question in enumerate(category.questions):
#                     if cols[qi % 2].button(question, key=f"example_{ci}_{qi}", width="stretch",
#                                            disabled=processing):
#                         _submit(question)
#                         st.rerun()


# def render_ai_assistant(base_df: pd.DataFrame) -> None:
#     history = st.session_state["chat_history"]
#     processing = st.session_state["active_query"] is not None
#     left, right = st.columns([5, 1], vertical_alignment="center")
#     with left:
#         section("🧠 Ask DataTalk.AI · live Databricks data")
#     with right:
#         if history and st.button("🗑️ New chat", width="stretch", key="new_chat"):
#             st.session_state["chat_history"] = []
#             st.session_state["dashboard_df"] = base_df
#             st.rerun()
#     if not history and not processing:
#         st.markdown("<div class='dt-hero-chat'><div class='dt-orb'>🧠</div>"
#                     "<div class='dt-welcome'>Welcome to DataTalk.AI</div>"
#                     "<div style='font-weight:700;font-size:1.05rem;margin-top:2px'>Chat with your loan-portfolio data</div>"
#                     "<div class='dt-muted' style='font-size:.85rem;margin-top:4px'>Access trusted business intelligence through conversational queries against governed data sources.</div></div>",
#                     unsafe_allow_html=True)
#     with st.container(border=True):
#         with st.container(key="chat_input_wrap"):
#             prompt = st.chat_input(
#                 "Ask a question about your loans, approvals, disbursals or delinquency…",
#                 disabled=processing,
#             )
#         with st.container(key="mic_below_chat"):
#             render_mic_recorder("voice_transcript")
#         if prompt:
#             _submit(prompt)
#             st.rerun()
#         if st.session_state.get("voice_transcript"):
#             if st.session_state.get("_voice_seen") != st.session_state["voice_transcript"]:
#                 st.session_state["voice_transcript_edit"] = st.session_state["voice_transcript"]
#                 st.session_state["_voice_seen"] = st.session_state["voice_transcript"]
#             edited = st.text_area("🎙️ Speech converted to text — review and send",
#                                   key="voice_transcript_edit", height=68)
#             s1, s2, _ = st.columns([1, 1, 4])
#             if s1.button("➤ Send", key="voice_send_btn", type="primary", width="stretch", disabled=processing):
#                 st.session_state["voice_transcript"] = ""
#                 st.session_state["_voice_seen"] = None
#                 _submit(edited)
#                 st.rerun()
#             if s2.button("✖ Discard", key="voice_discard_btn", width="stretch", disabled=processing):
#                 st.session_state["voice_transcript"] = ""
#                 st.session_state["_voice_seen"] = None
#                 st.rerun()
#         cols = st.columns(len(PRIMARY_ACTIONS))
#         for col, (label, question) in zip(cols, PRIMARY_ACTIONS):
#             if col.button(label, width="stretch", key=f"pill_{label}", disabled=processing):
#                 _submit(question)
#                 st.rerun()
#     _render_example_questions(processing, expanded=not history and not processing)
#     if processing:
#         with st.chat_message("user", avatar="🙋"):
#             st.markdown(st.session_state["active_query"])
#         _process_active_query(base_df)  # a successful answer reruns itself; returning means it failed
#         st.rerun()  # redraw so the logged error answer is shown together with its question
#     done = history[:-1] if processing else history
#     pairs = [(done[i], done[i + 1]) for i in range(0, len(done) - 1, 2)
#              if done[i].get("role") == "user" and done[i + 1].get("role") == "assistant"]
#     for idx in range(len(pairs) - 1, -1, -1):
#         user_msg, ai_msg = pairs[idx]
#         with st.chat_message("user", avatar="🙋"):
#             st.markdown(user_msg.get("content", ""))
#         with st.chat_message("assistant", avatar="🧠"):
#             render_answer(ai_msg, key=f"hist_{idx}", question=user_msg.get("content", ""))
#     with st.expander("🗂️ More quick actions", expanded=False):
#         for title, buttons in MORE_ACTIONS:
#             st.caption(title)
#             cols = st.columns(len(buttons))
#             for col, (label, question) in zip(cols, buttons):
#                 if col.button(label, width="stretch", key=f"more_{label}", disabled=processing):
#                     _submit(question)
#                     st.rerun()