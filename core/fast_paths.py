"""Deterministic quick actions ("fast paths") — pandas only, zero LLM calls.

``match_fast_path`` decides whether a question is a quick action; ``run_fast_path``
computes the answer from the in-memory dataset. Matching rules (unchanged
behaviour):

1. two values of the same dimension + "compare / vs / versus / side by side",
2. city rejection-rate month-over-month questions,
3. the first ``FAST_QUERIES`` trigger contained in the question (substring, case-insensitive).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from anomaly_detection import AnomalyConfig, detect_anomalies
from core.data import calculate_kpis, fmt_inr
from core.plot_style import (
    LOAN_STATUS_COLORS,
    LOAN_TYPE_COLORS,
    PALETTE,
    RISK_BAND_COLORS,
    SEQUENTIAL_BLUE,
    SEVERITY_COLORS,
    style_figure,
)
from core.schemas import AssistantAnswer
from core.settings import DELINQUENCY_DPD, HIGH_DTI_PCT, NPA_DPD, STRESS_DPD

ANOMALY_CONFIG = AnomalyConfig(delinquency_dpd=DELINQUENCY_DPD, stress_dpd=STRESS_DPD, npa_dpd=NPA_DPD,
                               high_dti_pct=HIGH_DTI_PCT, sla_days=DELINQUENCY_DPD,
                               aging_threshold_days=STRESS_DPD, escalation_level=NPA_DPD)

# Trigger phrase → handler. Evaluated in order; first substring match wins.
FAST_QUERIES: dict[str, str] = {
    "give me a summary": "summary",
    "top cities": "top_cities",
    "loan type breakdown": "loan_type_breakdown",
    "delinquent loans": "delinquent",
    "npa loans": "npa",
    "loans by city": "by_city",
    "channel analysis": "channel",
    "monthly trend": "monthly_trend",
    "employment breakdown": "employment",
    "risk overview": "risk_overview",
    "pending disbursal": "pending",
    "rejected applications": "rejected",
    "credit score analysis": "credit_score",
    "forecast": "forecast",
    "predict": "forecast",
    "future trend": "forecast",
    "anomaly": "anomaly_scan",
    "anomalies": "anomaly_scan",
    "detect anomalies": "anomaly_scan",
}
_COMPARE_RE = re.compile(r"\b(compare|vs|versus)\b|side by side", re.I)
COMPARE_DIMENSIONS = ("City", "Loan_Type", "Application_Channel", "Employment_Type", "Risk_Band")


@dataclass
class FastPathMatch:
    name: str
    compare_column: str | None = None
    compare_values: tuple[str, str] | None = None


# ═══════════════════════════════════════════════════════════════════════════════
# Matching
# ═══════════════════════════════════════════════════════════════════════════════
def is_city_rejection_mom_query(query: str) -> bool:
    """City rejection-rate month-over-month questions (the finance counterpart of the old
    provider overturn month-over-month quick action)."""
    q = re.sub(r"\s+", " ", (query or "").strip().lower())
    city = any(t in q for t in ("city", "cities"))
    reject = any(t in q for t in ("reject", "rejection", "rejected", "decline", "declined"))
    comparison = any(t in q for t in ("previous month", "prior month", "last month", "month over month",
                                      "month-over-month", "mom", "increase", "increased", "increasing"))
    multi_month = any(t in q for t in ("past 3 month", "past three month", "last 3 month", "last three month",
                                       "continuous", "continuously", "consecutive", "every month"))
    return city and reject and comparison and not multi_month


is_provider_overturn_mom_query = is_city_rejection_mom_query  # backward-compatible name


def match_fast_path(query: str, df: pd.DataFrame) -> FastPathMatch | None:
    q = (query or "").strip().lower()
    if _COMPARE_RE.search(q):
        for col in COMPARE_DIMENSIONS:
            if col not in df.columns:
                continue
            found = [v for v in df[col].dropna().unique().tolist()
                     if re.search(r"(?<![a-z])" + re.escape(str(v).lower()) + r"(?![a-z])", q)]
            if len(found) >= 2:
                found.sort(key=lambda v: q.find(str(v).lower()))  # keep the order the user wrote them in
                return FastPathMatch("comparison", col, (found[0], found[1]))
    if is_city_rejection_mom_query(query):
        return FastPathMatch("city_rejection_mom")
    for trigger, name in FAST_QUERIES.items():
        if trigger in q:
            return FastPathMatch(name)
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# Insight helper for deterministic answers
# ═══════════════════════════════════════════════════════════════════════════════
def static_insight(risk: str, summary: str, impact: str, success: str, actions: list[str],
                   rows: int, reasoning: str = "", metrics: dict | None = None) -> dict:
    """Insight contract (rendered by the insight panel) for a deterministic answer."""
    urgent = risk in {"Critical", "High"}
    return {
        "insight": summary, "key_finding": {"text": summary, "refs": []},
        "detailed_analysis": [summary],
        "business_impact": impact,
        "reasoning": reasoning or "Calculated from the loaded loan-portfolio dataset using deterministic application rules.",
        "supporting_metrics": metrics or {"Rows Evaluated": f"{rows:,}"},
        "recommended_actions": [
            {"priority": "Immediate" if i == 0 and urgent else "Monitor", "action": a, "owner": "Business owner",
             "timeframe": "Immediate review" if i == 0 and urgent else "Next review cycle",
             "success_measure": success, "evidence_ids": []}
            for i, a in enumerate(actions[:4])
        ],
        "strategic_improvements": [], "data_caveats": [], "_sql": "",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Forecast
# ═══════════════════════════════════════════════════════════════════════════════
def _monthly_frame(df: pd.DataFrame) -> pd.DataFrame:
    monthly = (df.groupby("ApplicationMonth")
               .agg(Volume=("Loan_ID", "count"), Rejected=("IsRejected", "sum"),
                    Disbursed=("Approved_Loan_Amount_INR", lambda x: float(x[df.loc[x.index, "IsBooked"]].sum())))
               .reset_index().sort_values("ApplicationMonth"))
    # A trailing month with far fewer applications than usual is an incomplete extract month:
    # leave it out so it does not bend the trend.
    if len(monthly) >= 4 and monthly["Volume"].iloc[-1] < 0.5 * monthly["Volume"].iloc[:-1].median():
        monthly = monthly.iloc[:-1]
    return monthly


def build_forecast(df: pd.DataFrame, periods: int = 6) -> dict:
    """Linear (np.polyfit) monthly forecast for application volume, rejections and disbursed amount."""
    if df.empty or "ApplicationMonth" not in df.columns:
        return {}
    monthly = _monthly_frame(df)
    if len(monthly) < 3:
        return {}
    t = np.arange(len(monthly))
    results: dict = {}
    for metric in ("Volume", "Rejected", "Disbursed"):
        y = monthly[metric].to_numpy(dtype=float)
        coeffs = np.polyfit(t, y, 1)
        fitted = np.polyval(coeffs, t)
        residuals = y - fitted
        future = np.clip(np.polyval(coeffs, np.arange(len(monthly), len(monthly) + periods)), 0, None)
        last = pd.Period(monthly["ApplicationMonth"].iloc[-1], "M")
        results[metric] = {
            "historical": monthly[["ApplicationMonth", metric]].rename(columns={"ApplicationMonth": "Month", metric: "Value"}),
            "forecast_months": [(last + i + 1).strftime("%Y-%m") for i in range(periods)],
            "forecast_values": future.tolist(),
            "slope": float(coeffs[0]),
            "trend": "upward" if coeffs[0] > 0 else "downward",
            "volatility": round(float(np.std(residuals)), 2),
            "r2": round(1 - float(np.sum(residuals ** 2)) / (float(np.sum((y - y.mean()) ** 2)) + 1e-9), 3),
            "last_month": str(last),
        }
    return results


def _forecast_figure(fd: dict, title: str = "Loan Application Volume Forecast — Next 6 Months") -> go.Figure:
    hist = fd["historical"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["Month"].tolist(), y=hist["Value"].tolist(), mode="lines+markers",
                             name="Historical", line=dict(color=PALETTE[0], width=2.5)))
    fig.add_trace(go.Scatter(x=fd["forecast_months"], y=fd["forecast_values"], mode="lines+markers",
                             name="Forecast", line=dict(color=PALETTE[1], width=2.5, dash="dot"),
                             marker=dict(size=8, symbol="diamond")))
    upper = [v + fd["volatility"] for v in fd["forecast_values"]]
    lower = [max(0, v - fd["volatility"]) for v in fd["forecast_values"]]
    fig.add_trace(go.Scatter(x=fd["forecast_months"] + fd["forecast_months"][::-1], y=upper + lower[::-1],
                             fill="toself", fillcolor="rgba(16,185,129,0.12)", line=dict(color="rgba(0,0,0,0)"),
                             name="±1σ band"))
    fig.update_layout(title=title, legend=dict(orientation="h", y=1.1))
    return style_figure(fig, 460)


# ═══════════════════════════════════════════════════════════════════════════════
# City rejection-rate month-over-month
# ═══════════════════════════════════════════════════════════════════════════════
def build_city_rejection_mom(df: pd.DataFrame, minimum_decided: int = 5, minimum_month_volume: int = 30):
    """Cities whose rejection rate (rejected ÷ decided applications) rose between the latest two
    application months that have at least ``minimum_month_volume`` decided applications."""
    required = ["City", "ApplicationMonth", "IsDecided", "IsRejected", "Loan_ID"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))
    w = df[df["IsDecided"] & df["City"].notna()].copy()
    if w.empty:
        return pd.DataFrame(), None, None
    per_month = w.groupby("ApplicationMonth")["Loan_ID"].count()
    months = sorted(m for m, n in per_month.items() if n >= minimum_month_volume)
    if len(months) < 2:
        return pd.DataFrame(), None, None
    prev_m, cur_m = months[-2], months[-1]
    g = (w[w["ApplicationMonth"].isin([prev_m, cur_m])]
         .groupby(["City", "ApplicationMonth"])
         .agg(Decided=("Loan_ID", "count"), Rejected=("IsRejected", "sum"))
         .reset_index())
    g["RejectionRate"] = np.where(g["Decided"] > 0, g["Rejected"] / g["Decided"] * 100, 0.0)
    piv = g.pivot_table(index="City", columns="ApplicationMonth",
                        values=["RejectionRate", "Decided", "Rejected"], aggfunc="sum", fill_value=0)
    out = pd.DataFrame({"City": piv.index})
    for label, month in (("Previous", prev_m), ("Current", cur_m)):
        out[f"{label} Month"] = month
        for metric, name in (("Decided", "Decided Applications"), ("Rejected", "Rejected Applications"),
                             ("RejectionRate", "Rejection Rate")):
            out[f"{label} {name}"] = piv[(metric, month)].to_numpy() if (metric, month) in piv.columns else 0
    out["Rate Increase"] = out["Current Rejection Rate"] - out["Previous Rejection Rate"]
    out = out[(out["Previous Decided Applications"] >= minimum_decided)
              & (out["Current Decided Applications"] >= minimum_decided) & (out["Rate Increase"] > 0)].copy()
    rate_cols = ["Previous Rejection Rate", "Current Rejection Rate", "Rate Increase"]
    out[rate_cols] = out[rate_cols].round(2)
    out = out.sort_values(["Rate Increase", "Current Decided Applications"], ascending=[False, False]).reset_index(drop=True)
    return out, prev_m, cur_m


build_provider_overturn_mom = build_city_rejection_mom  # backward-compatible name


def _city_mom(df: pd.DataFrame, status_fn: Callable[[str], None]) -> AssistantAnswer:
    status_fn("📈 Comparing city rejection rates for the latest two application months…")
    try:
        mom, prev_m, cur_m = build_city_rejection_mom(df)
    except ValueError as exc:
        return AssistantAnswer(text=f"Unable to calculate the city month-over-month comparison: {exc}",
                               route="fast_path")
    if prev_m is None:
        return AssistantAnswer(text="At least two months of decided applications are required to compare "
                                    "city rejection rates.", route="fast_path")
    if mom.empty:
        return AssistantAnswer(text=f"No city had a higher rejection rate in **{cur_m}** than in **{prev_m}**.",
                               table=mom, route="fast_path")
    chart = mom.head(15)
    fig = go.Figure()
    for name, col, color in ((f"Previous: {prev_m}", "Previous Rejection Rate", "#94a3b8"),
                             (f"Current: {cur_m}", "Current Rejection Rate", "#ef4444")):
        fig.add_trace(go.Bar(name=name, x=chart["City"], y=chart[col], marker_color=color,
                             text=[f"{v:.1f}%" for v in chart[col]], textposition="outside"))
    fig.update_layout(barmode="group", title=f"Cities With Increased Rejection Rate: {prev_m} vs {cur_m}",
                      yaxis_title="Rejection Rate (%)", legend=dict(orientation="h", y=1.12),
                      xaxis=dict(tickangle=-30), hovermode="x unified")
    top = mom.iloc[0]
    text = (f"**{len(mom):,} cit{'y' if len(mom) == 1 else 'ies'}** had a higher rejection rate in **{cur_m}** "
            f"than in **{prev_m}**.\n\n"
            f"The largest increase was in **{top['City']}**, rising from "
            f"**{top['Previous Rejection Rate']:.2f}%** to **{top['Current Rejection Rate']:.2f}%**, an increase of "
            f"**{top['Rate Increase']:.2f} percentage points**.")
    insight = static_insight(
        "Medium", text,
        "A rising rejection rate reduces origination volume and may indicate a change in applicant quality or "
        "credit policy in that city. The underlying applications should be reviewed before inferring a cause.",
        "Rejection rate for the flagged cities reviewed in the next monthly cycle.",
        ["Review the cities with the largest increases and verify each comparison has enough decided applications.",
         "Compare credit scores, DTI and channel mix of rejected applicants in the affected cities.",
         "Monitor the same cities during the next monthly reporting cycle."],
        len(df),
        reasoning=(f"Compared {prev_m} with {cur_m} by Application_Date (latest two months with at least 30 decided "
                   "applications). Rejection rate = rejected ÷ decided (approved + rejected) applications per city. "
                   "Only cities with at least 5 decided applications in both months and a positive increase are listed."),
        metrics={"Previous Month": prev_m, "Current Month": cur_m, "Cities Increased": f"{len(mom):,}",
                 "Largest Increase": f"{top['Rate Increase']:.2f} percentage points"},
    )
    return AssistantAnswer(text=text, table=mom.head(100), figures=[style_figure(fig, 520, dict(l=30, r=30, t=90, b=150))],
                           insight=insight, route="fast_path")


# ═══════════════════════════════════════════════════════════════════════════════
# Comparison
# ═══════════════════════════════════════════════════════════════════════════════
def comparison_charts(df: pd.DataFrame, col: str, val_a, val_b) -> list[go.Figure]:
    da, db = df[df[col] == val_a], df[df[col] == val_b]
    ka, kb = calculate_kpis(da), calculate_kpis(db)
    metrics = ["approval_rate", "par30_rate"]
    labels = ["Approval Rate %", "30+ DPD Rate %"]
    extra = [("Avg Credit Score", lambda d: d["Credit_Score"].mean()),
             ("Avg Interest Rate %", lambda d: d.loc[d["IsApproved"], "Interest_Rate_Pct"].mean())]
    fig_kpi = make_subplots(rows=1, cols=2, subplot_titles=["Rates (%)", "Credit Score & Pricing"],
                            specs=[[{}, {"secondary_y": True}]])
    for vals, frame, name, color in ((ka, da, val_a, PALETTE[0]), (kb, db, val_b, PALETTE[2])):
        fig_kpi.add_trace(go.Bar(name=str(name), x=labels, y=[vals.get(m, 0) for m in metrics], marker_color=color,
                                 text=[f"{vals.get(m, 0):.1f}%" for m in metrics], textposition="outside",
                                 legendgroup=str(name)), row=1, col=1)
        ys = [float(fn(frame)) if len(frame) else 0.0 for _, fn in extra]
        fig_kpi.add_trace(go.Bar(name=str(name), x=[extra[0][0]], y=[ys[0]], marker_color=color, showlegend=False,
                                 text=[f"{ys[0]:.0f}"], textposition="outside", legendgroup=str(name)),
                          row=1, col=2, secondary_y=False)
        fig_kpi.add_trace(go.Bar(name=str(name), x=[extra[1][0]], y=[ys[1]], marker_color=color, showlegend=False,
                                 text=[f"{ys[1]:.2f}%"], textposition="outside", legendgroup=str(name),
                                 opacity=0.8), row=1, col=2, secondary_y=True)
    fig_kpi.update_layout(barmode="group", title=f"KPI: {val_a} vs {val_b} "
                          f"({ka['total_applications']:,} vs {kb['total_applications']:,} applications)")
    status = make_subplots(rows=1, cols=2, subplot_titles=[str(val_a), str(val_b)])
    for frame, ci, color in ((da, 1, PALETTE[0]), (db, 2, PALETTE[2])):
        g = frame.groupby("Loan_Status")["Loan_ID"].count().reset_index()
        if not g.empty:
            status.add_trace(go.Bar(x=g["Loan_Status"], y=g["Loan_ID"],
                                    marker_color=[LOAN_STATUS_COLORS.get(s, color) for s in g["Loan_Status"]],
                                    showlegend=False), row=1, col=ci)
    status.update_layout(title="Applications by Loan Status")
    score = go.Figure()
    for frame, name, color in ((da, val_a, PALETTE[0]), (db, val_b, PALETTE[2])):
        score.add_trace(go.Histogram(x=frame["Credit_Score"], name=str(name), opacity=0.7, marker_color=color, nbinsx=20))
    score.update_layout(barmode="overlay", title="Credit Score Distribution")
    return [style_figure(fig_kpi, 420), style_figure(status, 400), style_figure(score, 380)]


# ═══════════════════════════════════════════════════════════════════════════════
# Dispatcher
# ═══════════════════════════════════════════════════════════════════════════════
_TABLE_COLS = ["Loan_ID", "Application_Date", "City", "Loan_Type", "Application_Channel", "Employment_Type",
               "Credit_Score", "Approved_Loan_Amount_INR", "Outstanding_Balance_INR", "Days_Past_Due",
               "Repayment_Status", "Risk_Band", "PortfolioRiskScore"]


def _cols(frame: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if c in frame.columns]


def _segment_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Standard per-segment portfolio table (counts, rates with their denominators, amounts)."""
    g = df.groupby(col).agg(
        Applications=("Loan_ID", "count"), Decided=("IsDecided", "sum"), Approved=("IsApproved", "sum"),
        Rejected=("IsRejected", "sum"), Booked=("IsBooked", "sum"), PAR30=("IsPAR30", "sum"), NPA=("IsNPA", "sum"),
        Avg_Credit_Score=("Credit_Score", "mean"), Avg_Risk=("PortfolioRiskScore", "mean"),
    ).reset_index()
    booked = df[df["IsBooked"]].groupby(col).agg(Disbursed_INR=("Approved_Loan_Amount_INR", "sum"),
                                                 Outstanding_INR=("Outstanding_Balance_INR", "sum"))
    g = g.merge(booked, on=col, how="left").fillna({"Disbursed_INR": 0, "Outstanding_INR": 0})
    g["Approval_Rate_%"] = np.where(g["Decided"] > 0, g["Approved"] / g["Decided"] * 100, np.nan).round(1)
    g["PAR30_Rate_%"] = np.where(g["Booked"] > 0, g["PAR30"] / g["Booked"] * 100, np.nan).round(1)
    g["Avg_Credit_Score"] = g["Avg_Credit_Score"].round(1)
    g["Avg_Risk"] = g["Avg_Risk"].round(3)
    for c in ("Decided", "Approved", "Rejected", "Booked", "PAR30", "NPA"):
        g[c] = g[c].astype(int)
    return g.sort_values("Applications", ascending=False).reset_index(drop=True)


def run_fast_path(match: FastPathMatch, df: pd.DataFrame, status_fn: Callable[[str], None]) -> AssistantAnswer:
    """Compute a quick-action answer from the in-memory dataset (no SQL, no LLM)."""
    name = match.name
    n = len(df)

    if name == "comparison" and match.compare_values:
        a, b = match.compare_values
        status_fn(f"🔀 Building comparison: {a} vs {b}…")
        insight = static_insight(
            "Medium", f"Comparison of {a} vs {b} across {match.compare_column.replace('_', ' ')}.",
            "Segment-level differences in approval, delinquency and pricing drive credit policy and growth priorities.",
            "Align credit policy, pricing and collections intensity across both segments.",
            ["Review the segment with the higher 30+ DPD rate for underwriting or collections gaps.",
             "Compare approval rates against credit-score mix before changing credit policy.",
             "Check pricing (average interest rate) against the risk profile of each segment."], n)
        return AssistantAnswer(text=f"🔀 **{a} vs {b}** — side-by-side analysis across KPIs, loan-status mix, "
                                    f"and credit scores.",
                               figures=comparison_charts(df, match.compare_column, a, b), insight=insight,
                               route="fast_path")

    if name in {"city_rejection_mom", "provider_mom"}:
        return _city_mom(df, status_fn)

    if name == "forecast":
        status_fn("🔮 Building predictive forecast model…")
        fc = build_forecast(df)
        if "Volume" not in fc:
            return AssistantAnswer(text="Insufficient history for a forecast — at least 3 months of loan "
                                        "applications are needed.", route="fast_path")
        v, dsb = fc["Volume"], fc["Disbursed"]
        insight = static_insight(
            "Medium",
            f"Linear trend analysis projects a {v['trend']} application-volume trajectory over the next 6 months. "
            f"R² = {v['r2']:.3f} indicates model fit quality.",
            "Forecasting application volume and disbursements supports funding, liquidity and staffing plans.",
            "Align the forecast with funding plans and credit-operations capacity.",
            ["Share the 6-month forecast with treasury and credit operations for capacity and funding review.",
             "Set alerts when monthly applications deviate more than 1σ from the forecast.",
             "Reconcile forecast assumptions with seasonal lending patterns and campaigns."], n,
            reasoning=f"Trend slope: {v['slope']:+,.1f} applications/month. Volatility: {v['volatility']:,.1f}. "
                      f"Linear least-squares fit on monthly application volume up to {v['last_month']} "
                      "(an incomplete trailing month is excluded); R² shows fit quality.",
            metrics={"Trend Direction": v["trend"].title(), "Monthly Slope": f"{v['slope']:+,.1f}",
                     "Model R²": str(v["r2"]), "Volatility (1σ)": f"{v['volatility']:,.1f}",
                     "Disbursement Trend": dsb["trend"].title()})
        return AssistantAnswer(text="🔮 **Predictive Forecast — 6-Month Outlook**",
                               figures=[_forecast_figure(v),
                                        _forecast_figure(dsb, "Disbursed Amount (INR) Forecast — Next 6 Months")],
                               insight=insight, route="fast_path")

    if name == "anomaly_scan":
        status_fn("🔍 Running statistical anomaly detection…")
        anomalies = detect_anomalies(df, ANOMALY_CONFIG)
        figs, table = [], None
        if anomalies:
            counts: dict[str, int] = {}
            for item in anomalies:
                counts[item.get("severity", "Medium")] = counts.get(item.get("severity", "Medium"), 0) + 1
            fig = go.Figure(go.Bar(x=list(counts), y=list(counts.values()), text=list(counts.values()),
                                   textposition="outside",
                                   marker_color=[SEVERITY_COLORS.get(k, "#94a3b8") for k in counts]))
            fig.update_layout(title="Anomaly Count by Severity Level", showlegend=False)
            figs.append(style_figure(fig, 380))
            table = pd.DataFrame([{"Severity": a.get("severity"), "Anomaly": a.get("detected"),
                                   "Category": a.get("category"), "Confidence": a.get("confidence"),
                                   "Recommended Action": a.get("recommended_action")} for a in anomalies])
        critical = any(a.get("severity") == "Critical" for a in anomalies)
        summary = (f"Statistical analysis detected {len(anomalies)} anomalies across the loan portfolio. "
                   + ("Critical severity items require immediate escalation." if critical
                      else "High-priority items are flagged for review." if anomalies else ""))
        insight = static_insight(
            "Critical" if critical else ("High" if anomalies else "Low"), summary.strip(),
            "Unaddressed anomalies can increase credit losses, NPA formation and lost origination volume.",
            "Every Critical and High anomaly has an owner and a documented remediation.",
            ["Triage Critical anomalies within 24 hours — assign credit-risk owners.",
             "Schedule High-severity reviews within 5 business days.",
             "Document remediation actions for the next risk committee."], n,
            reasoning="Seven statistical detectors (two-proportion z-tests with leave-one-out baselines, 2σ "
                      "risk-score outliers and a debt-to-income threshold) were run on the loaded dataset.",
            metrics={"Total Anomalies": str(len(anomalies)),
                     "Critical": str(sum(a.get("severity") == "Critical" for a in anomalies)),
                     "High": str(sum(a.get("severity") == "High" for a in anomalies)),
                     "Categories": str(len({a.get("category", "") for a in anomalies}))})
        return AssistantAnswer(text=f"🚨 **AI Anomaly Scan Complete — {len(anomalies)} Anomalies Detected**",
                               table=table, figures=figs, insight=insight, route="fast_path")

    if name == "summary":
        status_fn("⚡ Computing summary KPIs…")
        return AssistantAnswer(text="📊 **Dashboard Summary** — KPI cards above show the full picture.",
                               route="fast_path")

    if name == "top_cities":
        status_fn("⚡ Ranking cities by application volume…")
        top = (df.groupby("City")["Loan_ID"].count().reset_index().nlargest(10, "Loan_ID"))
        top.columns = ["City", "Applications"]
        fig = px.bar(top, x="Applications", y="City", orientation="h", text_auto=True,
                     color="Applications", color_continuous_scale=SEQUENTIAL_BLUE,
                     title="Top 10 Cities by Application Volume")
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
        return AssistantAnswer(text="🏆 **Top 10 Cities by Application Volume**", table=top,
                               figures=[style_figure(fig, 500)], route="fast_path")

    if name == "loan_type_breakdown":
        status_fn("⚡ Grouping by loan type…")
        grp = _segment_table(df, "Loan_Type")
        pie = px.pie(grp, names="Loan_Type", values="Applications", hole=0.45, color="Loan_Type",
                     title="Applications by Loan Type", color_discrete_map=LOAN_TYPE_COLORS)
        bar = px.bar(grp, x="Loan_Type", y="Disbursed_INR", text_auto=".3s", color="Loan_Type",
                     color_discrete_map=LOAN_TYPE_COLORS, title="Disbursed Amount (INR) by Loan Type")
        bar.update_layout(showlegend=False, yaxis_tickprefix="₹")
        return AssistantAnswer(text="📈 **Loan Type Breakdown**", table=grp,
                               figures=[style_figure(pie), style_figure(bar)], route="fast_path")

    if name == "delinquent":
        status_fn(f"⚡ Isolating loans more than {DELINQUENCY_DPD} days past due…")
        booked = df[df["IsBooked"]]
        sub = df[df["IsPAR30"]].copy()
        by_type = sub.groupby(["Loan_Type", "Repayment_Status"])["Loan_ID"].count().reset_index()
        by_type.columns = ["Loan Type", "Repayment Status", "Loans"]
        fig = px.bar(by_type, x="Loan Type", y="Loans", color="Repayment Status", barmode="stack",
                     title=f"30+ DPD Loans by Loan Type ({len(sub):,} total)")
        at_risk = float(sub["Outstanding_Balance_INR"].sum())
        total_out = float(booked["Outstanding_Balance_INR"].sum())
        rate = len(sub) / len(booked) * 100 if len(booked) else 0.0
        top_type = by_type.groupby("Loan Type")["Loans"].sum().idxmax() if not by_type.empty else "N/A"
        insight = static_insight(
            "High", f"{len(sub):,} booked loans are more than {DELINQUENCY_DPD} days past due, holding "
                    f"{fmt_inr(at_risk)} of outstanding balance.",
            "Delinquent balances drive expected credit loss and provisioning; early collections limit roll-forward "
            "into NPA.",
            f"30+ DPD rate reduced and no growth in loans rolling beyond {NPA_DPD} days past due.",
            [f"Prioritise collections on loans {STRESS_DPD}+ days past due before they become NPA.",
             f"Review underwriting for {top_type}, the largest contributor.",
             "Automate early-warning alerts at 1 and 30 days past due."], n,
            reasoning=f"30+ DPD rate is {rate:.1f}% of {len(booked):,} booked loans (Disbursed + Closed). "
                      f"Portfolio at risk by value: {at_risk / total_out * 100 if total_out else 0:.1f}% of outstanding.",
            metrics={"30+ DPD Loans": f"{len(sub):,}", "30+ DPD Rate": f"{rate:.1f}%",
                     "Outstanding at Risk": fmt_inr(at_risk),
                     "Avg Credit Score (30+ DPD)": f"{sub['Credit_Score'].mean():.0f}" if len(sub) else "—"})
        return AssistantAnswer(
            text=(f"🚨 **Delinquent Loans Isolated** — **{len(sub):,}** booked loans beyond {DELINQUENCY_DPD} days "
                  f"past due · outstanding at risk **{fmt_inr(at_risk)}**"),
            table=sub[_cols(sub, _TABLE_COLS)].head(50), figures=[style_figure(fig)], insight=insight,
            filtered_df=sub, route="fast_path")

    if name == "npa":
        status_fn(f"⚡ Filtering non-performing loans (DPD > {NPA_DPD})…")
        booked = df[df["IsBooked"]]
        sub = df[df["IsNPA"]].copy()
        grp = sub.groupby("Loan_Type").agg(Loans=("Loan_ID", "count"),
                                           Outstanding=("Outstanding_Balance_INR", "sum")).reset_index()
        fig = px.bar(grp, x="Loan_Type", y="Loans", text_auto=True, color="Loans",
                     color_continuous_scale=["#fca5a5", "#ef4444", "#7f1d1d"],
                     title=f"Non-Performing Loans (DPD > {NPA_DPD}) by Loan Type ({len(sub):,} loans)")
        fig.update_layout(coloraxis_showscale=False)
        npa_bal = float(sub["Outstanding_Balance_INR"].sum())
        insight = static_insight(
            "High", f"{len(sub):,} booked loans are non-performing (more than {NPA_DPD} days past due), with "
                    f"{fmt_inr(npa_bal)} outstanding.",
            "NPAs stop earning interest, require provisioning and reduce capital available for new lending.",
            "NPA count and balance reduced in the next reporting cycle.",
            ["Assign every NPA to a recovery owner and agree a resolution path.",
             "Review provisioning coverage for the NPA balance.",
             "Feed NPA characteristics back into underwriting rules."], n,
            metrics={"NPA Loans": f"{len(sub):,}",
                     "NPA Rate": f"{len(sub) / len(booked) * 100 if len(booked) else 0:.2f}%",
                     "NPA Outstanding": fmt_inr(npa_bal),
                     "Avg Risk (NPA)": f"{sub['PortfolioRiskScore'].mean():.3f}" if len(sub) else "—"})
        return AssistantAnswer(
            text=f"⚠️ **Non-Performing Loans** — **{len(sub):,}** loans beyond {NPA_DPD} days past due · "
                 f"outstanding **{fmt_inr(npa_bal)}**",
            table=sub[_cols(sub, _TABLE_COLS)].head(50), figures=[style_figure(fig)],
            insight=insight, filtered_df=sub, route="fast_path")

    if name == "by_city":
        status_fn("⚡ Grouping by city…")
        grp = _segment_table(df, "City")
        bar = px.bar(grp, x="City", y="Applications", text_auto=True, color="City",
                     color_discrete_sequence=PALETTE, title="Application Volume by City")
        bar.update_layout(showlegend=False, xaxis=dict(tickangle=-20))
        pie = px.pie(grp, names="City", values="Disbursed_INR", hole=0.45, title="Disbursed Amount Share by City",
                     color_discrete_sequence=PALETTE)
        return AssistantAnswer(text="🗺️ **City-Level Portfolio Analysis**", table=grp,
                               figures=[style_figure(bar), style_figure(pie)], route="fast_path")

    if name == "channel":
        status_fn("⚡ Analysing application channels…")
        grp = _segment_table(df, "Application_Channel")
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=grp["Application_Channel"], y=grp["Applications"], name="Applications",
                             marker_color=PALETTE[0], opacity=0.7), secondary_y=False)
        fig.add_trace(go.Scatter(x=grp["Application_Channel"], y=grp["Approval_Rate_%"], name="Approval Rate %",
                                 mode="lines+markers", line=dict(color=PALETTE[1], width=3)), secondary_y=True)
        fig.update_yaxes(title_text="Applications", secondary_y=False)
        fig.update_yaxes(title_text="Approval Rate", ticksuffix="%", secondary_y=True, showgrid=False)
        fig.update_layout(title="Application Volume and Approval Rate by Channel", legend=dict(orientation="h", y=1.1))
        return AssistantAnswer(text="🏢 **Application Channel Analysis**", table=grp, figures=[style_figure(fig)],
                               route="fast_path")

    if name == "monthly_trend":
        status_fn("⚡ Building monthly trend…")
        trend = (df.groupby(["ApplicationMonth", "Loan_Type"]).agg(Applications=("Loan_ID", "count"))
                 .reset_index().sort_values("ApplicationMonth"))
        fig = px.area(trend, x="ApplicationMonth", y="Applications", color="Loan_Type",
                      color_discrete_map=LOAN_TYPE_COLORS, title="Monthly Loan Applications by Loan Type")
        return AssistantAnswer(text="📈 **Monthly Application Volume Trend**", figures=[style_figure(fig)],
                               route="fast_path")

    if name == "employment":
        status_fn("⚡ Employment-type breakdown…")
        grp = _segment_table(df, "Employment_Type")
        pie = px.pie(grp, names="Employment_Type", values="Applications", hole=0.45,
                     title="Applications by Employment Type", color_discrete_sequence=PALETTE)
        mix = df.groupby(["Employment_Type", "Loan_Status"])["Loan_ID"].count().reset_index()
        bar = px.bar(mix, x="Employment_Type", y="Loan_ID", color="Loan_Status", barmode="stack",
                     color_discrete_map=LOAN_STATUS_COLORS, labels={"Loan_ID": "Applications"},
                     title="Loan Status Mix by Employment Type")
        return AssistantAnswer(text="💼 **Employment Type Analysis**", table=grp,
                               figures=[style_figure(pie), style_figure(bar)], route="fast_path")

    if name == "risk_overview":
        status_fn("⚡ Computing risk distribution…")
        order = ["Very Low", "Low", "Medium", "High", "Very High"]
        grp = df.groupby("Risk_Band").agg(Applications=("Loan_ID", "count"), Booked=("IsBooked", "sum"),
                                          PAR30=("IsPAR30", "sum")).reindex(order).dropna(how="all").reset_index()
        grp["PAR30_Rate_%"] = np.where(grp["Booked"] > 0, grp["PAR30"] / grp["Booked"] * 100, np.nan).round(1)
        fig = px.bar(grp, x="Risk_Band", y="Applications", text_auto=True, color="Risk_Band",
                     color_discrete_map=RISK_BAND_COLORS, title="Applications by Risk Band",
                     category_orders={"Risk_Band": order})
        fig.update_layout(showlegend=False)
        return AssistantAnswer(text="🎯 **Credit Risk Band Overview**", table=grp,
                               figures=[style_figure(fig)], route="fast_path")

    if name == "pending":
        status_fn("⚡ Filtering approved loans pending disbursal…")
        sub = df[df["IsPendingDisbursal"]].copy()
        by_type = sub.groupby("Loan_Type").agg(Loans=("Loan_ID", "count"),
                                               Amount=("Approved_Loan_Amount_INR", "sum")).reset_index()
        fig = px.bar(by_type, x="Loan_Type", y="Loans", color="Loan_Type", color_discrete_map=LOAN_TYPE_COLORS,
                     text_auto=True, title=f"Approved – Pending Disbursal by Loan Type ({len(sub):,} loans, "
                                           f"{fmt_inr(sub['Approved_Loan_Amount_INR'].sum())})")
        fig.update_layout(showlegend=False)
        return AssistantAnswer(text=f"⏳ **Approved – Pending Disbursal** — **{len(sub):,}** loans worth "
                                    f"**{fmt_inr(sub['Approved_Loan_Amount_INR'].sum())}** awaiting disbursal.",
                               table=sub[_cols(sub, _TABLE_COLS)].head(50), figures=[style_figure(fig)],
                               filtered_df=sub, route="fast_path")

    if name == "rejected":
        status_fn("⚡ Filtering rejected applications…")
        sub = df[df["IsRejected"]].copy()
        decided = int(df["IsDecided"].sum())
        bands = sub.groupby("CreditScoreBand")["Loan_ID"].count().reset_index(name="Rejected")
        fig = px.bar(bands, x="CreditScoreBand", y="Rejected", text_auto=True, color="CreditScoreBand",
                     color_discrete_sequence=PALETTE, title=f"Rejected Applications by Credit Score Band ({len(sub):,})")
        fig.update_layout(showlegend=False)
        insight = static_insight(
            "Medium", f"{len(sub):,} applications were rejected — {len(sub) / decided * 100 if decided else 0:.1f}% "
                      f"of {decided:,} decided applications.",
            "Rejections reduce origination volume; their profile shows where policy or lead quality could improve.",
            "Rejection rate tracked monthly by channel and credit-score band.",
            ["Compare rejected applicants' credit score and DTI by channel.",
             "Review policy rules that reject applicants in the higher credit-score bands.",
             "Share lead-quality feedback with the channels with the highest rejection rates."], n,
            metrics={"Rejected": f"{len(sub):,}",
                     "Rejection Rate": f"{len(sub) / decided * 100 if decided else 0:.1f}%",
                     "Avg Credit Score (Rejected)": f"{sub['Credit_Score'].mean():.0f}" if len(sub) else "—",
                     "Avg DTI (Rejected)": f"{sub['Debt_to_Income_Ratio_Pct'].mean():.1f}%" if len(sub) else "—"})
        return AssistantAnswer(text=f"🚫 **Rejected Applications** — **{len(sub):,}** rejected.",
                               table=sub[_cols(sub, _TABLE_COLS)].head(50), figures=[style_figure(fig)],
                               insight=insight, filtered_df=sub, route="fast_path")

    if name == "credit_score":
        status_fn("⚡ Analysing credit score bands…")
        order = ["Poor (<600)", "Fair (600-649)", "Good (650-699)", "Very Good (700-749)", "Excellent (750+)"]
        grp = _segment_table(df, "CreditScoreBand")
        grp["CreditScoreBand"] = pd.Categorical(grp["CreditScoreBand"], categories=order, ordered=True)
        grp = grp.sort_values("CreditScoreBand").reset_index(drop=True)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=grp["CreditScoreBand"].astype(str), y=grp["Approval_Rate_%"], name="Approval Rate %",
                             marker_color=PALETTE[1], opacity=0.8), secondary_y=False)
        fig.add_trace(go.Scatter(x=grp["CreditScoreBand"].astype(str), y=grp["PAR30_Rate_%"], name="30+ DPD Rate %",
                                 mode="lines+markers", line=dict(color="#ef4444", width=3)), secondary_y=True)
        fig.update_yaxes(title_text="Approval Rate", ticksuffix="%", secondary_y=False)
        fig.update_yaxes(title_text="30+ DPD Rate", ticksuffix="%", secondary_y=True, showgrid=False)
        fig.update_layout(title="Approval and Delinquency by Credit Score Band", legend=dict(orientation="h", y=1.1))
        grp["CreditScoreBand"] = grp["CreditScoreBand"].astype(str)
        return AssistantAnswer(text="🧮 **Credit Score Analysis**", table=grp, figures=[style_figure(fig)],
                               route="fast_path")

    raise ValueError(f"Unknown fast path: {name}")


__all__ = ["FAST_QUERIES", "FastPathMatch", "match_fast_path", "run_fast_path", "build_forecast",
           "build_city_rejection_mom", "build_provider_overturn_mom", "comparison_charts", "static_insight",
           "ANOMALY_CONFIG", "is_city_rejection_mom_query", "is_provider_overturn_mom_query"]
