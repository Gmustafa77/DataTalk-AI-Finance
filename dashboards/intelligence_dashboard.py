"""Credit Decision & Portfolio Intelligence page (deterministic — no LLM calls).

Twelve filters drive summary tiles, the in-flight (approved, pending disbursal) detail,
monthly decision volume and rejection trends, city / loan-type / employment distributions,
loan-status mix, channel and risk-band mixes, month-over-month city growth, employment
segments and exports. Rates use their documented denominators: approval / rejection over
decided applications (approved + rejected); delinquency over booked loans.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from components.ui import page_title, section
from core.data import fmt_inr
from core.plot_style import DETERMINATION_COLORS, RISK_BAND_COLORS
from core.plot_style import PALETTE as CAT_SEQ
from core.plot_style import style_figure as S
from core.settings import DELINQUENCY_DPD, NPA_DPD, STRESS_DPD

PD_FILTER_KEYS = ["pd_myapplied", "pd_loantype", "pd_employment", "pd_city", "pd_channel",
                  "pd_riskband", "pd_status", "pd_repayment", "pd_bookedstate",
                  "pd_scoreband", "pd_incomeband", "pd_loanid"]

# Pending-disbursal ageing (days since application, measured against the latest application date
# in the data so the result is reproducible for a static extract).
PIPELINE_WATCH_DAYS = 30
PIPELINE_CRITICAL_DAYS = 60


def _pd_pct(numer, denom):
    return round(numer / denom * 100, 2) if denom else 0.0


def _pd_group_decisions(d: pd.DataFrame, group_col: str, top_n: int = None) -> pd.DataFrame:
    if d.empty:
        return pd.DataFrame()
    g = d.groupby(group_col).agg(
        TotalApplications=("Loan_ID", "count"),
        Decided=("IsDecided", "sum"),
        Approved=("IsApproved", "sum"),
        Rejected=("IsRejected", "sum"),
        Withdrawn=("IsWithdrawn", "sum"),
        Pending=("IsPendingDisbursal", "sum"),
    ).reset_index()
    g["ApprovedPct"] = g.apply(lambda r: _pd_pct(r["Approved"], r["Decided"]), axis=1)
    g["RejectedPct"] = g.apply(lambda r: _pd_pct(r["Rejected"], r["Decided"]), axis=1)
    g = g.sort_values("TotalApplications", ascending=False)
    if top_n:
        g = g.head(top_n)
    return g


_GROUP_RENAME = {"TotalApplications": "Total Applications", "Decided": "Decided", "Approved": "Approved",
                 "ApprovedPct": "Approval %", "Rejected": "Rejected", "RejectedPct": "Rejection %",
                 "Withdrawn": "Withdrawn", "Pending": "Pending Disbursal"}
_GROUP_COLS = ["Total Applications", "Decided", "Approved", "Approval %", "Rejected", "Rejection %", "Withdrawn",
               "Pending Disbursal"]


def render_intelligence_page(base_df: pd.DataFrame) -> None:
    for k in PD_FILTER_KEYS:
        if k not in st.session_state:
            st.session_state[k] = [] if k != "pd_bookedstate" and k != "pd_loanid" else ("(All)" if k == "pd_bookedstate" else "")

    page_title("📋", "Credit Decision & Portfolio Intelligence",
               "Approval / rejection outcomes, city and loan-type distributions, pending-disbursal detail and exports.")
    st.caption(
        "Credit decisions are read from Loan_Status: Approved = Disbursed + Closed + Approved - Pending Disbursal; "
        "Decided = Approved + Rejected (Withdrawn applications are excluded from approval and rejection rates)."
    )

    f1, f2, f3, f4, f5, f6 = st.columns(6)
    with f1:
        month_opts = sorted(base_df["ApplicationMonth"].dropna().unique())
        st.multiselect("📅 Month/Year Applied", month_opts, key="pd_myapplied")
    with f2:
        st.multiselect("🏷️ Loan Type", sorted(base_df["Loan_Type"].dropna().unique()), key="pd_loantype")
    with f3:
        st.multiselect("💼 Employment Type", sorted(base_df["Employment_Type"].dropna().unique()), key="pd_employment")
    with f4:
        st.multiselect("🏙️ City", sorted(base_df["City"].dropna().unique()), key="pd_city")
    with f5:
        st.multiselect("📲 Application Channel", sorted(base_df["Application_Channel"].dropna().unique()), key="pd_channel")
    with f6:
        st.multiselect("🎯 Risk Band", sorted(base_df["Risk_Band"].dropna().unique()), key="pd_riskband")

    f7, f8, f9, f10, f11, f12 = st.columns(6)
    with f7:
        st.multiselect("⚖️ Loan Status", sorted(base_df["Loan_Status"].dropna().unique()), key="pd_status")
    with f8:
        st.multiselect("💳 Repayment Status", sorted(base_df["Repayment_Status"].dropna().unique()), key="pd_repayment")
    with f9:
        st.selectbox("🏦 Booked vs Not Booked", ["(All)", "Booked", "Not Booked"], key="pd_bookedstate")
    with f10:
        st.multiselect("🧮 Credit Score Band", sorted(base_df["CreditScoreBand"].dropna().unique()), key="pd_scoreband")
    with f11:
        st.multiselect("💰 Income Band", sorted(base_df["IncomeBand"].dropna().unique()), key="pd_incomeband")
    with f12:
        st.text_input("🔎 Loan ID contains", key="pd_loanid")

    pdf = base_df.copy()
    if st.session_state["pd_myapplied"]:
        pdf = pdf[pdf["ApplicationMonth"].isin(st.session_state["pd_myapplied"])]
    for key, col in (("pd_loantype", "Loan_Type"), ("pd_employment", "Employment_Type"), ("pd_city", "City"),
                     ("pd_channel", "Application_Channel"), ("pd_riskband", "Risk_Band"), ("pd_status", "Loan_Status"),
                     ("pd_repayment", "Repayment_Status"), ("pd_scoreband", "CreditScoreBand"),
                     ("pd_incomeband", "IncomeBand")):
        if st.session_state[key]:
            pdf = pdf[pdf[col].isin(st.session_state[key])]
    if st.session_state["pd_bookedstate"] == "Booked":
        pdf = pdf[pdf["IsBooked"]]
    if st.session_state["pd_bookedstate"] == "Not Booked":
        pdf = pdf[~pdf["IsBooked"]]
    if st.session_state["pd_loanid"]:
        pdf = pdf[pdf["Loan_ID"].astype(str).str.contains(st.session_state["pd_loanid"], case=False, na=False)]

    if pdf.empty:
        st.warning("⚠️ No data for the selected filters.")
        return

    decided_n = int(pdf["IsDecided"].sum())
    approved_n = int(pdf["IsApproved"].sum())
    approval_pct = _pd_pct(approved_n, decided_n)
    s1, s2, s3, s4 = st.columns(4)
    for col, (lbl, val, icon) in zip([s1, s2, s3, s4], [
        ("Decided Applications", f"{decided_n:,}", "✅"),
        ("Approved Volume", f"{approved_n:,}", "🔀"),
        ("Approval %", f"{approval_pct}%", "🎯"),
        ("Total Applications (all)", f"{len(pdf):,}", "📁"),
    ]):
        col.markdown(f"""<div style="background:var(--dt-surface);
            border:1px solid var(--dt-border);border-top:3px solid var(--dt-accent);border-radius:12px;padding:14px;text-align:center;">
            <div style="font-size:.65rem;color:inherit;opacity:.72;text-transform:uppercase;letter-spacing:.08em;font-weight:700;">{icon} {lbl}</div>
            <div style="font-size:1.5rem;font-weight:800;color:inherit;margin-top:4px;">{val}</div></div>""",
                    unsafe_allow_html=True)

    render_open_cases_section(pdf, base_df)

    st.markdown("<br>", unsafe_allow_html=True)

    section('📈 Monthly Trend — Decided Volume & Rejection %')
    trend_src = pdf[pdf["IsDecided"]].copy()
    if not trend_src.empty:
        tm = trend_src.groupby("ApplicationMonth").agg(
            Decided=("Loan_ID", "count"),
            Rejected=("IsRejected", "sum"),
        ).reset_index().sort_values("ApplicationMonth")
        tm["RejectedPct"] = tm.apply(lambda r: _pd_pct(r["Rejected"], r["Decided"]), axis=1)

        fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
        fig_trend.add_trace(go.Bar(
            x=tm["ApplicationMonth"], y=tm["Decided"], name="Decided Applications",
            marker_color="#3b82f6", opacity=0.55,
        ), secondary_y=False)
        fig_trend.add_trace(go.Scatter(
            x=tm["ApplicationMonth"], y=tm["RejectedPct"], name="Rejection %",
            mode="lines+markers", line=dict(color="#ef4444", width=3),
            marker=dict(size=8, symbol="diamond"),
        ), secondary_y=True)
        S(fig_trend, height=420, margin=dict(l=16, r=110, t=24, b=24))
        fig_trend.update_layout(hovermode="x unified",
                                legend=dict(orientation="v", x=1.08, y=1, xanchor="left", font=dict(size=11)))
        fig_trend.update_yaxes(title_text="Decided Applications", secondary_y=False)
        fig_trend.update_yaxes(title_text="Rejection %", secondary_y=True, showgrid=False, ticksuffix="%")
        st.plotly_chart(fig_trend, width="stretch")
    else:
        st.info("No decided applications in the current filter to plot a trend.")

    st.markdown("<br>", unsafe_allow_html=True)

    section('🏙️ City Volume Distribution')
    sp = _pd_group_decisions(pdf, "City", top_n=12)
    if not sp.empty:
        disp = sp.rename(columns=_GROUP_RENAME)
        st.dataframe(
            disp[["City"] + _GROUP_COLS], width="stretch", hide_index=True,
            column_config={
                "Approval %": st.column_config.NumberColumn(format="%.2f%%"),
                "Rejection %": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

    st.markdown("<br>", unsafe_allow_html=True)

    section('🏷️ Loan Type Volume Distribution')
    pv = _pd_group_decisions(pdf, "Loan_Type", top_n=12)
    if not pv.empty:
        dispp = pv.rename(columns={"Loan_Type": "Loan Type", **_GROUP_RENAME})
        st.dataframe(
            dispp[["Loan Type"] + _GROUP_COLS], width="stretch", hide_index=True,
            column_config={
                "Approval %": st.column_config.NumberColumn(format="%.2f%%"),
                "Rejection %": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        section('💼 Employment Type — Rejection %')
        tk = _pd_group_decisions(pdf, "Employment_Type")
        if not tk.empty:
            fig = go.Figure(go.Bar(
                x=tk["Employment_Type"], y=tk["RejectedPct"],
                marker_color=[DETERMINATION_COLORS.get("Rejected", "#ef4444")] * len(tk),
                text=[f"{v:.1f}%" for v in tk["RejectedPct"]], textposition="outside",
            ))
            fig = S(fig, height=380)
            fig.update_layout(title="Rejection % by Employment Type", showlegend=False, xaxis=dict(tickangle=-15))
            st.plotly_chart(fig, width="stretch")

    with c2:
        section('⚖️ Loan Status Mix')
        dmix = pdf.groupby("Loan_Status")["Loan_ID"].count().reset_index()
        dmix.columns = ["Loan Status", "Count"]
        if not dmix.empty:
            fig = go.Figure(go.Pie(
                labels=dmix["Loan Status"], values=dmix["Count"], hole=0.5,
                marker=dict(colors=[DETERMINATION_COLORS.get(d, "#3b82f6") for d in dmix["Loan Status"]]),
            ))
            fig = S(fig, height=380)
            fig.update_layout(title="Application Outcome Mix", legend=dict(orientation="h", y=-0.1))
            st.plotly_chart(fig, width="stretch")

    st.markdown("<br>", unsafe_allow_html=True)

    section('📋 Loan Products & Risk — by Application Channel')
    r1, r2 = st.columns(2)
    with r1:
        rz = pdf.groupby(["Application_Channel", "Loan_Type"])["Loan_ID"].count().reset_index()
        rz.columns = ["Application Channel", "Loan Type", "Count"]
        if not rz.empty:
            fig = px.bar(rz, x="Count", y="Loan Type", color="Application Channel", orientation="h",
                         color_discrete_sequence=CAT_SEQ)
            fig = S(fig, height=420, margin=dict(l=16, r=120, t=24, b=24))
            fig.update_layout(yaxis={"categoryorder": "total ascending"},
                              legend=dict(orientation="v", x=1.02, y=1, xanchor="left", font=dict(size=11)))
            st.plotly_chart(fig, width="stretch")
    with r2:
        rr = pdf.groupby("Risk_Band")["Loan_ID"].count().reset_index()
        rr.columns = ["Risk Band", "Count"]
        if not rr.empty:
            fig = px.pie(rr, names="Risk Band", values="Count", hole=0.45, color="Risk Band",
                         color_discrete_map=RISK_BAND_COLORS, title="Risk Band Distribution")
            fig = S(fig, height=420)
            fig.update_layout(legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fig, width="stretch")

    st.markdown("<br>", unsafe_allow_html=True)

    section('🧭 Risk Band by City')
    ra = pdf.groupby(["Risk_Band", "City"])["Loan_ID"].count().reset_index()
    ra.columns = ["Risk Band", "City", "Application Count"]
    ra = ra.sort_values("Application Count", ascending=False)
    st.dataframe(ra, width="stretch", hide_index=True, height=320)

    st.markdown("<br>", unsafe_allow_html=True)

    section("📈 Top Cities — Largest % Increase in Booked Loans (Month over Month)")
    cd = pdf[pdf["IsBooked"]].copy()
    if not cd.empty:
        per_month = cd.groupby("ApplicationMonth")["Loan_ID"].count()
        months = sorted(m for m, n in per_month.items() if n >= 30)
        if len(months) >= 2:
            piv = cd.groupby(["City", "ApplicationMonth"])["Loan_ID"].count().unstack(fill_value=0)
            prev_m, last_m = months[-2], months[-1]
            if prev_m in piv.columns and last_m in piv.columns:
                inc = piv[[prev_m, last_m]].copy()
                inc.columns = ["Prev Month", "Last Month"]
                inc = inc[inc["Prev Month"] > 0]
                inc["% Increase"] = ((inc["Last Month"] - inc["Prev Month"]) / inc["Prev Month"] * 100).round(2)
                inc = inc.sort_values("% Increase", ascending=False).head(10).reset_index()
                st.dataframe(inc, width="stretch", hide_index=True,
                             column_config={"% Increase": st.column_config.NumberColumn(format="%.2f%%")})
                st.caption(f"Comparing **{prev_m}** → **{last_m}** — most recent two application months with at "
                           "least 30 booked loans in the filtered data.")
            else:
                st.info("Not enough overlapping booked-loan months to compute a period-over-period increase.")
        else:
            st.info("Need at least 2 months of booked-loan data for a period-over-period comparison.")

    st.markdown("<br>", unsafe_allow_html=True)

    section('💼 Employment Type Distribution')
    seg = pdf.groupby("Employment_Type")["Loan_ID"].count().reset_index()
    seg.columns = ["Employment Type", "Application Count"]
    seg["% of Total"] = (seg["Application Count"] / seg["Application Count"].sum() * 100).round(2)
    seg = seg.sort_values("Application Count", ascending=False)
    st.dataframe(seg, width="stretch", hide_index=True,
                 column_config={"% of Total": st.column_config.NumberColumn(format="%.2f%%")})

    st.markdown("<br>", unsafe_allow_html=True)

    d1, d2 = st.columns(2)
    with d1:
        section('📅 Decisions By Application Date')
        rcv = pdf.copy()
        rcv["Year"] = rcv["Application_Date"].dt.year
        rcv["Month"] = rcv["Application_Date"].dt.strftime("%B")
        rcv["MonthNo"] = rcv["Application_Date"].dt.month
        rc = rcv.groupby(["Year", "MonthNo", "Month"]).agg(
            Decided=("IsDecided", "sum"), Rejected=("IsRejected", "sum")
        ).reset_index()
        rc["Rejection %"] = rc.apply(lambda r: _pd_pct(r["Rejected"], r["Decided"]), axis=1)
        rc = rc.rename(columns={"Decided": "Decided Applications", "Rejected": "Rejected Applications"})
        st.dataframe(rc.sort_values(["Year", "MonthNo"], ascending=False).drop(columns="MonthNo"), width="stretch",
                     hide_index=True, height=300,
                     column_config={"Rejection %": st.column_config.NumberColumn(format="%.2f%%")})
    with d2:
        section('📅 Booked Loans By Application Date')
        cls = pdf[pdf["IsBooked"]].copy()
        cls["Year"] = cls["Application_Date"].dt.year
        cls["Month"] = cls["Application_Date"].dt.strftime("%B")
        cls["MonthNo"] = cls["Application_Date"].dt.month
        cc = cls.groupby(["Year", "MonthNo", "Month"]).agg(
            Booked=("Loan_ID", "count"), Delinquent=("IsPAR30", "sum"),
            Disbursed=("Approved_Loan_Amount_INR", "sum"),
        ).reset_index()
        cc[f"{DELINQUENCY_DPD}+ DPD %"] = cc.apply(lambda r: _pd_pct(r["Delinquent"], r["Booked"]), axis=1)
        cc["Disbursed (₹)"] = cc["Disbursed"].map(fmt_inr)
        cc = cc.rename(columns={"Booked": "Booked Loans", "Delinquent": f"{DELINQUENCY_DPD}+ DPD Loans"})
        st.dataframe(cc.sort_values(["Year", "MonthNo"], ascending=False).drop(columns=["MonthNo", "Disbursed"]),
                     width="stretch", hide_index=True, height=300,
                     column_config={f"{DELINQUENCY_DPD}+ DPD %": st.column_config.NumberColumn(format="%.2f%%")})

    st.markdown("<br>", unsafe_allow_html=True)

    section('📥 Export Current View')
    csv_bytes = pdf.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Download Filtered Data (CSV)", data=csv_bytes,
                       file_name="Spark_Credit_Decision_Intelligence_Export.csv", mime="text/csv",
                       width="content", type="primary")


def render_open_cases_section(pdf: pd.DataFrame, base_df: pd.DataFrame | None = None):
    """In-flight applications: approved but not yet disbursed (the lending pipeline)."""
    st.markdown("<br>", unsafe_allow_html=True)
    open_df = pdf[pdf["IsPendingDisbursal"]].copy()
    open_count = len(open_df)

    st.markdown(f"""<div style="background:var(--dt-surface);
        border:1px solid rgba(245,158,11,.35);border-radius:12px;padding:16px;
        text-align:center;max-width:260px;">
        <div style="font-size:.65rem;color:inherit;opacity:.72;text-transform:uppercase;letter-spacing:.08em;font-weight:700;">
            ⏳ Pending Disbursal</div>
        <div style="font-size:1.8rem;font-weight:800;color:#d97706;margin-top:4px;">{open_count:,}</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    section('📂 Approved – Pending Disbursal — Detail')

    if open_df.empty:
        st.success("✅ No approved loans are waiting for disbursal in the current filter.")
        return

    ref = base_df if base_df is not None and not base_df.empty else pdf
    as_of = pd.to_datetime(ref["Application_Date"]).max()
    open_df["Days Since Application"] = (as_of - open_df["Application_Date"]).dt.days.clip(lower=0)

    def _reason(r):
        reasons = ["Approved, awaiting disbursal"]
        if r["IsHighRiskBand"]:
            reasons.append(f"High risk band ({r['Risk_Band']})")
        if r["IsHighDTI"]:
            reasons.append("High debt-to-income")
        return "; ".join(reasons)

    def _priority(days):
        if days > PIPELINE_CRITICAL_DAYS:  return "🔴 Critical"
        if days > PIPELINE_WATCH_DAYS:     return "🟠 High"
        if days > PIPELINE_WATCH_DAYS / 2: return "🟡 Medium"
        return "🟢 Low"

    open_df["Pipeline Note"] = open_df.apply(_reason, axis=1)
    open_df["Priority (Age-Based)"] = open_df["Days Since Application"].apply(_priority)
    open_df["Applied On"] = open_df["Application_Date"].dt.date
    open_df["Approved Amount (₹)"] = open_df["Approved_Loan_Amount_INR"]

    disp_cols = ["Loan_ID", "Loan_Status", "Pipeline Note", "Loan_Type", "City", "Application_Channel",
                 "Priority (Age-Based)", "Applied On", "Days Since Application", "Approved Amount (₹)",
                 "Interest_Rate_Pct", "Tenure_Months", "Credit_Score", "PortfolioRiskScore"]
    disp = open_df[disp_cols].rename(columns={
        "Loan_ID": "Loan ID", "Loan_Status": "Current Status", "Loan_Type": "Loan Type",
        "Application_Channel": "Channel", "Interest_Rate_Pct": "Interest Rate %", "Tenure_Months": "Tenure (Months)",
        "Credit_Score": "Credit Score", "PortfolioRiskScore": "Risk Score",
    }).sort_values("Days Since Application", ascending=False)

    st.dataframe(
        disp, width="stretch", hide_index=True, height=420,
        column_config={"Risk Score": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                       "Approved Amount (₹)": st.column_config.NumberColumn(format="%.0f")},
    )
    st.caption(f"Days since application are measured against the latest application date in the data "
               f"({as_of:%d %b %Y}). Priority: > {PIPELINE_CRITICAL_DAYS} days critical, > {PIPELINE_WATCH_DAYS} days high. "
               f"Delinquency thresholds used elsewhere: {DELINQUENCY_DPD}/{STRESS_DPD}/{NPA_DPD} DPD.")

    csv_bytes = disp.to_csv(index=False).encode("utf-8")
    st.download_button("📥 Download Pending Disbursal (CSV)", data=csv_bytes,
                       file_name="Spark_Pending_Disbursal_Export.csv", mime="text/csv")
