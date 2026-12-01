"""Risk & Findings page for DataTalk.AI — loan-portfolio credit risk (deterministic — no LLM calls).

Usage:
    from components.risk_findings import RiskConfig, render_risk_findings_tab
    with t_risk:
        render_risk_findings_tab(
            current_df,
            RiskConfig(sla_days=DELINQUENCY_DPD, escalation_level=NPA_DPD,
                       aging_threshold=STRESS_DPD),
            detect_anomalies_fn=lambda d: detect_anomalies(d, ANOMALY_CONFIG),
            risk_emoji=RISK_EMOJI,
        )

Population: BOOKED loans (Loan_Status Disbursed + Closed) — the credit-risk portfolio.

Sections
  0. Scope bar            filters (application date, city, loan type, channel, employment, risk band)
  1. Risk posture         overall risk index, 8 KPI cards with status, period-over-period deltas
  2. Findings             evidence-based findings, severity-ranked, each with owner, timeframe,
                          success measure, contributors and a Draft in Outlook button
  3. Risk register        composite risk score per City / Loan Type / Channel / Employment, tiers, mail
  4. Risk analytics       heatmap · Pareto · risk matrix · DPD buckets · trend · city radar · loan-type mix
  5. Loan watchlist       highest-DPD / highest-risk active loans, 30+ DPD loans, mail + CSV
  6. Anomaly intelligence your detect_anomalies() scan, with mail per anomaly and CSV
  7. Exports              findings, register, watchlist (CSV) and full risk summary mail

Design rules
  * Every number shown is computed from the filtered dataframe; no hardcoded values.
  * Thresholds live in RiskConfig, not in the UI code.
  * Optional columns are detected — sections hide themselves when a column is missing.
  * Rates are never summed; portfolio rates are recomputed from loan counts.

Finance mapping (internal key → meaning). The internal keys keep their original names so the
rendering code and its structure are unchanged; every user-facing label uses the finance meaning:
  IsOverdue     → 30+ DPD (PAR30) loan            IsEscalated  → NPA loan (DPD > NPA threshold)
  IsTransferred → high debt-to-income loan         IsOpen       → active (Disbursed) loan
  IsAgedOpen    → active loan DPD > stress level   CaseAgeDays  → days past due
  backlog       → outstanding balance at risk      ComplianceRiskScore → PortfolioRiskScore
  member share  → high-risk band share (Risk_Band High / Very High)
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.outlook_mail import MAIL_CSS, esc, mail_button, mail_url, short
from core.plot_style import style_figure


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class RiskConfig:
    sla_days: int = 30                        # delinquency threshold in days past due ("30+ DPD")
    escalation_level: int = 90                # NPA threshold in days past due
    aging_threshold: int = 60                 # stressed-loan threshold in days past due
    high_dti_pct: float = 40.0                # debt-to-income above this = high leverage
    high_risk_score: float = 0.5
    min_entity_volume: int = 30               # entities below this are flagged "low volume"
    watchlist_size: int = 50
    trend_window_days: int = 90               # loans originated in the last N days vs the N days before
    # (watch, critical) thresholds per KPI
    thresholds: dict = field(default_factory=lambda: {
        "overdue_pct": (5.0, 10.0),           # 30+ DPD rate of booked loans
        "escalated_pct": (1.0, 3.0),          # NPA rate of booked loans
        "transferred_pct": (15.0, 30.0),      # high-DTI share of booked loans
        "open_pct": (85.0, 95.0),             # active share of booked loans (informational)
        "backlog_pct": (5.0, 10.0),           # PAR30 by value: at-risk outstanding ÷ outstanding
        "avg_age": (5.0, 15.0),               # average days past due
        "avg_risk": (0.2, 0.4),
        "member_pct": (25.0, 40.0),           # high-risk band (High / Very High) share
        "aged_open_pct": (3.0, 6.0),          # active loans beyond the stress DPD
    })
    # composite score weights (sum to 1)
    weights: dict = field(default_factory=lambda: {
        "overdue_rate": 0.35, "avg_risk": 0.20, "aged_open_rate": 0.20,
        "escalation_rate": 0.15, "transfer_rate": 0.10,
    })
    # dimension label -> column (missing columns are skipped automatically)
    dimensions: dict = field(default_factory=lambda: {
        "City": "City",
        "Loan Type": "Loan_Type",
        "Channel": "Application_Channel",
        "Employment Type": "Employment_Type",
    })
    date_column_candidates: tuple = ("Application_Date", "ApplicationDate")
    case_id: str = "Loan_ID"
    key_prefix: str = "rf"


# Display names for the composite-score drivers and register columns (internal key → finance label).
DRIVER_LABELS = {"overdue_rate": "30+ DPD rate", "avg_risk": "avg risk score", "aged_open_rate": "stressed-loan rate",
                 "escalation_rate": "NPA rate", "transfer_rate": "high-DTI share"}
REGISTER_EXPORT_NAMES = {
    "Cases": "Booked Loans", "Open": "Active Loans", "Overdue": "30+ DPD Loans", "Escalated": "NPA Loans",
    "Transferred": "High DTI Loans", "AgedOpen": "Stressed Active Loans", "HighRisk": "High Risk Score Loans",
    "AvgRisk": "Avg Risk Score", "AvgAge": "Avg Days Past Due", "OldestOpen": "Max DPD (Active)",
    "Overdue %": "30+ DPD %", "Escalated %": "NPA %", "Transferred %": "High DTI %", "Aged Open %": "Stressed Active %",
    "Share of Overdue %": "Share of 30+ DPD %", "Outstanding": "Outstanding INR", "AtRisk": "At-Risk Outstanding INR",
}


SEV_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3, "Info": 4}
SEV_COLOR = {"Critical": "#dc2626", "High": "#ea580c", "Medium": "#eab308", "Low": "#16a34a", "Info": "#3b82f6"}
SEV_ICON = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢", "Info": "🔵"}
TIER_COLOR = {"Critical": "#dc2626", "High": "#ea580c", "Medium": "#eab308", "Low": "#16a34a"}

MARGIN = dict(l=10, r=20, t=50, b=20)
SEQ = ["#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444", "#06b6d4", "#f43f5e", "#6366f1"]

CSS = """
<style>
.rf-head{display:flex;justify-content:space-between;align-items:flex-end;gap:12px;flex-wrap:wrap;margin:4px 0 14px;}
.rf-title{font-size:1.25rem;font-weight:800;}
.rf-sub{font-size:.8rem;opacity:.72;margin-top:2px;}
.rf-sec{font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;color:var(--dt-accent);font-weight:800;margin:22px 0 10px;
  display:flex;align-items:center;gap:8px;}
.rf-sec:after{content:"";flex:1;height:1px;background:var(--dt-border);}
.rf-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:8px;}
@media (max-width:1100px){.rf-grid{grid-template-columns:repeat(2,minmax(0,1fr));}}
.rf-card{background:var(--dt-surface);border:1px solid var(--dt-border);border-radius:12px;
  padding:14px 16px;position:relative;overflow:hidden;}
.rf-card:before{content:"";position:absolute;top:0;left:0;right:0;height:3px;background:var(--acc);}
.rf-l{font-size:.64rem;opacity:.72;text-transform:uppercase;letter-spacing:.1em;font-weight:700;margin-bottom:6px;}
.rf-v{font-size:1.6rem;font-weight:800;line-height:1.05;}
.rf-s{font-size:.74rem;opacity:.72;margin:4px 0 6px;min-height:1em;}
.rf-row{display:flex;justify-content:space-between;align-items:center;gap:6px;}
.rf-badge{display:inline-block;padding:2px 9px;border-radius:20px;font-size:.64rem;font-weight:800;letter-spacing:.03em;}
.rf-delta{font-size:.7rem;font-weight:700;}
.rf-index{display:flex;gap:18px;align-items:center;background:linear-gradient(135deg,rgba(37,99,235,.08),rgba(124,58,237,.05));
  border:1px solid var(--dt-border);border-radius:14px;padding:16px 20px;margin-bottom:14px;flex-wrap:wrap;}
.rf-index-score{font-size:2.6rem;font-weight:900;line-height:1;}
.rf-index-lbl{font-size:.66rem;opacity:.75;text-transform:uppercase;letter-spacing:.12em;font-weight:800;}
.rf-index-txt{font-size:.86rem;line-height:1.6;flex:1;min-width:260px;}
.rf-find{background:var(--dt-surface);border:1px solid var(--bc);border-left:4px solid var(--sc);
  border-radius:0 12px 12px 0;padding:14px 16px;margin-bottom:12px;}
.rf-find-t{font-size:.96rem;font-weight:800;margin:4px 0 6px;}
.rf-find-d{font-size:.86rem;line-height:1.7;}
.rf-chip{display:inline-block;background:var(--dt-surface-strong);border-radius:20px;padding:2px 9px;
  font-size:.68rem;margin:2px 4px 2px 0;}
.rf-kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;margin:10px 0;}
.rf-kv div{background:var(--dt-surface-strong);border:1px solid var(--dt-border);border-radius:8px;padding:7px 10px;}
.rf-kv b{display:block;font-size:.62rem;opacity:.72;text-transform:uppercase;letter-spacing:.08em;}
.rf-kv span{font-size:.88rem;font-weight:700;}
.rf-act{background:rgba(37,99,235,.07);border:1px solid rgba(37,99,235,.22);border-radius:8px;padding:9px 12px;
  font-size:.84rem;margin-top:8px;}
.rf-foot{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-top:10px;
  padding-top:10px;border-top:1px dashed var(--dt-border);}
.rf-hint{font-size:.7rem;opacity:.72;}
.rf-bar{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;padding:12px 14px;
  margin:6px 0 10px;border-radius:10px;background:var(--dt-surface);border:1px solid var(--dt-border);}
.rf-bar-t{font-size:.84rem;font-weight:700;}
.rf-bar-s{font-size:.72rem;opacity:.72;margin-top:2px;}
.rf-empty{background:rgba(37,99,235,.06);border:1px solid rgba(37,99,235,.18);border-radius:12px;padding:18px 22px;
  text-align:center;font-size:.9rem;}
</style>
"""


# ═══════════════════════════════════════════════════════════════════════════════
# DATA PREPARATION
# ═══════════════════════════════════════════════════════════════════════════════
def _bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype(float) > 0
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def _prepare(df: pd.DataFrame, cfg: RiskConfig) -> tuple[pd.DataFrame, str | None, list]:
    """Booked loans with the generic risk flags this page renders (see the mapping in the module docstring)."""
    d = df.copy()
    missing = []
    if "IsBooked" in d:
        d = d[_bool(d["IsBooked"])].copy()
    elif "Loan_Status" in d:
        d = d[d["Loan_Status"].astype(str).isin(["Disbursed", "Closed"])].copy()
    else:
        missing.append("IsBooked")
    dpd = pd.to_numeric(d["Days_Past_Due"], errors="coerce") if "Days_Past_Due" in d else pd.Series(np.nan, index=d.index)
    if "Days_Past_Due" not in d:
        missing.append("Days_Past_Due")
    d["CaseAgeDays"] = dpd
    d["IsOverdue"] = dpd.fillna(0) > cfg.sla_days
    d["IsEscalated"] = dpd.fillna(0) > cfg.escalation_level
    if "Debt_to_Income_Ratio_Pct" in d:
        d["IsTransferred"] = pd.to_numeric(d["Debt_to_Income_Ratio_Pct"], errors="coerce").fillna(0) > cfg.high_dti_pct
    else:
        d["IsTransferred"] = False
        missing.append("Debt_to_Income_Ratio_Pct")
    if "Loan_Status" in d:
        d["IsClosed"] = d["Loan_Status"].astype(str).eq("Closed")
    elif "IsClosed" in d:
        d["IsClosed"] = _bool(d["IsClosed"])
    else:
        d["IsClosed"] = False
        missing.append("Loan_Status")
    score = "PortfolioRiskScore" if "PortfolioRiskScore" in d else None
    d["ComplianceRiskScore"] = pd.to_numeric(d[score], errors="coerce") if score else np.nan
    if score is None:
        missing.append("PortfolioRiskScore")
    d["Outstanding"] = pd.to_numeric(d["Outstanding_Balance_INR"], errors="coerce").fillna(0) \
        if "Outstanding_Balance_INR" in d else 0.0
    d["AtRisk"] = np.where(d["IsOverdue"], d["Outstanding"], 0.0)
    d["IsOpen"] = ~d["IsClosed"]
    d["OpenAgingDays"] = np.where(d["IsOpen"], d["CaseAgeDays"].fillna(0), 0)
    if cfg.case_id not in d:
        d[cfg.case_id] = np.arange(len(d)).astype(str)
    date_col = next((c for c in cfg.date_column_candidates if c in d), None)
    if date_col:
        d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
        if d[date_col].isna().all():
            date_col = None
    d["IsAgedOpen"] = d["IsOpen"] & (d["CaseAgeDays"] > cfg.aging_threshold)
    d["IsHighRisk"] = d["ComplianceRiskScore"] > cfg.high_risk_score
    if "Risk_Band" in d:
        d["HighRiskBandLabel"] = np.where(d["Risk_Band"].astype(str).isin(["High", "Very High"]), "High risk band",
                                          "Other bands")
    return d, date_col, missing


def _dims(d: pd.DataFrame, cfg: RiskConfig) -> dict:
    return {lbl: col for lbl, col in cfg.dimensions.items() if col in d and d[col].nunique(dropna=True) > 1}


def _pct(n: float, base: float) -> float:
    return round(n / base * 100, 1) if base else 0.0


def _kpis(d: pd.DataFrame) -> dict:
    n = len(d)
    open_n = int(d["IsOpen"].sum())
    total_out = float(d["Outstanding"].sum()) if "Outstanding" in d else 0.0
    at_risk = float(d["AtRisk"].sum()) if "AtRisk" in d else 0.0
    member_n = int((d["HighRiskBandLabel"] == "High risk band").sum()) if "HighRiskBandLabel" in d else None
    return {
        "n": n,
        "overdue_n": int(d["IsOverdue"].sum()), "overdue_pct": _pct(d["IsOverdue"].sum(), n),
        "escalated_n": int(d["IsEscalated"].sum()), "escalated_pct": _pct(d["IsEscalated"].sum(), n),
        "transferred_n": int(d["IsTransferred"].sum()), "transferred_pct": _pct(d["IsTransferred"].sum(), n),
        "open_n": open_n, "open_pct": _pct(open_n, n),
        "aged_open_n": int(d["IsAgedOpen"].sum()), "aged_open_pct": _pct(d["IsAgedOpen"].sum(), open_n),
        "backlog_days": int(round(at_risk)), "backlog_pct": round(at_risk / total_out * 100, 1) if total_out else 0.0,
        "outstanding": total_out,
        "avg_age": round(float(d["CaseAgeDays"].mean()), 1) if d["CaseAgeDays"].notna().any() else 0.0,
        "max_age": int(d["CaseAgeDays"].max()) if d["CaseAgeDays"].notna().any() else 0,
        "oldest_open": int(d.loc[d["IsOpen"], "CaseAgeDays"].max()) if (d["IsOpen"].any() and d["CaseAgeDays"].notna().any()) else 0,
        "avg_risk": round(float(d["ComplianceRiskScore"].mean()), 3) if d["ComplianceRiskScore"].notna().any() else 0.0,
        "high_risk_n": int(d["IsHighRisk"].sum()),
        "member_n": member_n, "member_pct": _pct(member_n, n) if member_n is not None else None,
    }


def _inr(v: float) -> str:
    v = float(v or 0)
    if abs(v) >= 1e7:
        return f"₹{v / 1e7:,.2f} Cr"
    if abs(v) >= 1e5:
        return f"₹{v / 1e5:,.2f} L"
    return f"₹{v:,.0f}"


def _status(value: float | None, key: str, cfg: RiskConfig) -> str:
    if value is None or key not in cfg.thresholds:
        return "Info"
    watch, crit = cfg.thresholds[key]
    if value > crit:
        return "Critical"
    if value > watch:
        return "Medium"
    return "Low"


# ═══════════════════════════════════════════════════════════════════════════════
# RISK REGISTER (composite score per entity)
# ═══════════════════════════════════════════════════════════════════════════════
def build_register(d: pd.DataFrame, col: str, cfg: RiskConfig) -> pd.DataFrame:
    g = d.groupby(col, dropna=True).agg(
        Cases=(cfg.case_id, "count"), Open=("IsOpen", "sum"), Overdue=("IsOverdue", "sum"),
        Escalated=("IsEscalated", "sum"), Transferred=("IsTransferred", "sum"),
        AgedOpen=("IsAgedOpen", "sum"), HighRisk=("IsHighRisk", "sum"),
        AvgRisk=("ComplianceRiskScore", "mean"), AvgAge=("CaseAgeDays", "mean"),
        OldestOpen=("OpenAgingDays", "max"), Outstanding=("Outstanding", "sum"), AtRisk=("AtRisk", "sum"),
    ).reset_index().rename(columns={col: "Entity"})
    if g.empty:
        return g
    for c in ("Open", "Overdue", "Escalated", "Transferred", "AgedOpen", "HighRisk"):
        g[c] = g[c].astype(int)
    g["Overdue %"] = (g["Overdue"] / g["Cases"] * 100).round(1)
    g["Escalated %"] = (g["Escalated"] / g["Cases"] * 100).round(1)
    g["Transferred %"] = (g["Transferred"] / g["Cases"] * 100).round(1)
    g["Aged Open %"] = np.where(g["Open"] > 0, g["AgedOpen"] / g["Open"].replace(0, np.nan) * 100, 0).round(1)
    g["Share of Overdue %"] = (g["Overdue"] / max(int(g["Overdue"].sum()), 1) * 100).round(1)
    g["AvgRisk"] = g["AvgRisk"].fillna(0).round(3)
    g["AvgAge"] = g["AvgAge"].fillna(0).round(1)
    g["OldestOpen"] = g["OldestOpen"].fillna(0).astype(int)

    # composite score: percentile rank of each driver (eligible entities only), weighted, 0–100
    eligible = g["Cases"] >= cfg.min_entity_volume
    base = g[eligible] if eligible.sum() >= 3 else g
    drivers = {"overdue_rate": "Overdue %", "avg_risk": "AvgRisk", "aged_open_rate": "Aged Open %",
               "escalation_rate": "Escalated %", "transfer_rate": "Transferred %"}
    score = np.zeros(len(g))
    for key, colname in drivers.items():
        w = cfg.weights.get(key, 0)
        ref = base[colname].values
        if w == 0 or np.nanstd(ref) == 0:
            continue
        score += w * np.array([float((ref <= v).mean()) for v in g[colname].values])
    g["Risk Score"] = (score * 100).round(0).astype(int)
    g["Tier"] = pd.cut(g["Risk Score"], bins=[-1, 29, 49, 69, 101], labels=["Low", "Medium", "High", "Critical"]).astype(str)
    g["Low Volume"] = ~eligible
    g.loc[g["Low Volume"], "Tier"] = g.loc[g["Low Volume"], "Tier"] + " (low vol.)"
    g["Top Driver"] = [
        DRIVER_LABELS.get(max(((k, (base[c] <= row[c]).mean() * cfg.weights.get(k, 0)) for k, c in drivers.items()),
                              key=lambda t: t[1])[0], "")
        for _, row in g.iterrows()
    ]
    return g.sort_values(["Risk Score", "Overdue"], ascending=[False, False]).reset_index(drop=True)


def portfolio_index(reg: pd.DataFrame) -> int:
    """Volume-weighted composite score across entities (0–100)."""
    if reg is None or reg.empty or reg["Cases"].sum() == 0:
        return 0
    return int(round(float((reg["Risk Score"] * reg["Cases"]).sum() / reg["Cases"].sum())))


# ═══════════════════════════════════════════════════════════════════════════════
# FINDINGS ENGINE
# ═══════════════════════════════════════════════════════════════════════════════
def _finding(sev, title, detail, metrics, action, owner, timeframe, success, contributors=None, category=""):
    return {"severity": sev, "title": title, "detail": detail, "metrics": metrics,
            "action": action, "owner": owner, "timeframe": timeframe, "success": success,
            "contributors": contributors or [], "category": category}


def _top_contrib(reg: pd.DataFrame | None, count_col: str, k: int = 3) -> list:
    if reg is None or reg.empty or count_col not in reg:
        return []
    top = reg.nlargest(k, count_col)
    total = max(float(reg[count_col].sum()), 1.0)
    money = count_col in {"AtRisk", "Outstanding"}
    return [f"{r.Entity} — {_inr(getattr(r, count_col)) if money else f'{int(getattr(r, count_col)):,}'} "
            f"({getattr(r, count_col) / total * 100:.1f}%)"
            for r in top.itertuples() if getattr(r, count_col) > 0]


def build_findings(d: pd.DataFrame, k: dict, cfg: RiskConfig, reg: pd.DataFrame | None,
                   dim_label: str, prev: dict | None = None, trend: tuple = (None, None)) -> list:
    out = []
    t = cfg.thresholds
    ent = dim_label.lower()
    # 1 PAR30 (30+ DPD) rate
    if k["overdue_pct"] > t["overdue_pct"][0]:
        sev = "Critical" if k["overdue_pct"] > t["overdue_pct"][1] else "High"
        top = reg.nlargest(1, "Overdue").iloc[0] if reg is not None and not reg.empty else None
        out.append(_finding(
            sev, f"30+ DPD rate {k['overdue_pct']}% exceeds the {t['overdue_pct'][0]:.0f}% watch level",
            f"{k['overdue_n']:,} of {k['n']:,} booked loans are more than {cfg.sla_days} days past due."
            + (f" {top.Entity} carries the most 30+ DPD loans ({int(top.Overdue):,}, {top['Share of Overdue %']}% of all 30+ DPD)." if top is not None else ""),
            {"30+ DPD loans": f"{k['overdue_n']:,}", "30+ DPD rate": f"{k['overdue_pct']}%",
             "Watch / critical": f"{t['overdue_pct'][0]:.0f}% / {t['overdue_pct'][1]:.0f}%"},
            f"Intensify early collections for the {ent}s with the most 30+ DPD loans, highest balances first.",
            "Collections Head", "Within 1 week" if sev == "Critical" else "Next 2 weeks",
            f"30+ DPD rate below {t['overdue_pct'][0]:.0f}%.", _top_contrib(reg, "Overdue"), "Delinquency"))
    # 2 Portfolio at risk by value
    if k["backlog_pct"] > t["backlog_pct"][0]:
        sev = "High" if k["backlog_pct"] > t["backlog_pct"][1] else "Medium"
        out.append(_finding(
            sev, f"Portfolio at risk (PAR30) is {k['backlog_pct']}% of outstanding balance",
            f"{_inr(k['backlog_days'])} of {_inr(k['outstanding'])} outstanding sits in loans more than "
            f"{cfg.sla_days} days past due.",
            {"At-risk outstanding": _inr(k["backlog_days"]), "PAR30 by value": f"{k['backlog_pct']}%",
             "Total outstanding": _inr(k["outstanding"])},
            "Review provisioning coverage and prioritise recovery on the largest at-risk balances.",
            "Credit Risk Manager", "Next month-end close",
            f"PAR30 by value below {t['backlog_pct'][0]:.0f}%.", _top_contrib(reg, "AtRisk"), "Portfolio at Risk"))
    # 3 Stressed active loans
    if k["aged_open_pct"] > t["aged_open_pct"][0]:
        sev = "High" if k["aged_open_pct"] > t["aged_open_pct"][1] else "Medium"
        out.append(_finding(
            sev, f"{k['aged_open_pct']}% of active loans are more than {cfg.aging_threshold} days past due",
            f"{k['aged_open_n']:,} active loans have passed {cfg.aging_threshold} days past due and are close to "
            f"becoming non-performing; the highest DPD on an active loan is {k['oldest_open']:,} days.",
            {"Stressed active loans": f"{k['aged_open_n']:,}", "Max DPD (active)": f"{k['oldest_open']:,} days",
             "Active loans": f"{k['open_n']:,}"},
            f"Assign a recovery owner to every active loan beyond {cfg.aging_threshold} DPD and review weekly.",
            "Collections Team Leads", "This week",
            f"No active loan beyond {cfg.aging_threshold} DPD without a recovery owner.",
            _top_contrib(reg, "AgedOpen"), "Stressed Loans"))
    # 4 NPA
    if k["escalated_pct"] > t["escalated_pct"][0]:
        sev = "High" if k["escalated_pct"] > t["escalated_pct"][1] else "Medium"
        out.append(_finding(
            sev, f"NPA rate {k['escalated_pct']}% (more than {cfg.escalation_level} days past due)",
            f"{k['escalated_n']:,} booked loans are non-performing assets.",
            {"NPA loans": f"{k['escalated_n']:,}", "NPA rate": f"{k['escalated_pct']}%"},
            "Agree a resolution path (restructure, settle or recover) for every NPA and confirm provisioning.",
            "Recovery & Legal Head", "Next 2 weeks", f"NPA rate below {t['escalated_pct'][0]:.0f}%.",
            _top_contrib(reg, "Escalated"), "NPA"))
    # 5 High debt-to-income
    if k["transferred_pct"] > t["transferred_pct"][0]:
        sev = "High" if k["transferred_pct"] > t["transferred_pct"][1] else "Medium"
        out.append(_finding(
            sev, f"High-DTI share {k['transferred_pct']}% (DTI above {cfg.high_dti_pct:.0f}%)",
            f"{k['transferred_n']:,} booked loans went to borrowers with debt-to-income above {cfg.high_dti_pct:.0f}%, "
            "which increases repayment stress.",
            {"High-DTI loans": f"{k['transferred_n']:,}", "High-DTI share": f"{k['transferred_pct']}%"},
            "Review affordability rules and DTI caps for new lending.",
            "Credit Policy Owner", "Next 30 days", f"High-DTI share below {t['transferred_pct'][0]:.0f}%.",
            _top_contrib(reg, "Transferred"), "Leverage"))
    # 6 High risk score
    if k["high_risk_n"] > 0 and k["avg_risk"] > t["avg_risk"][0]:
        sev = "High" if k["avg_risk"] > t["avg_risk"][1] else "Medium"
        out.append(_finding(
            sev, f"{k['high_risk_n']:,} loans score above {cfg.high_risk_score} portfolio risk",
            f"Average portfolio risk score is {k['avg_risk']} against a watch level of {t['avg_risk'][0]}.",
            {"High-risk loans": f"{k['high_risk_n']:,}", "Avg risk score": f"{k['avg_risk']}"},
            "Put high-risk-score loans on the watchlist for credit review.",
            "Credit Risk Manager", "Next 2 weeks", f"Average risk score below {t['avg_risk'][0]}.",
            _top_contrib(reg, "HighRisk"), "Risk Score"))
    # 7 Concentration
    if reg is not None and len(reg) >= 3 and k["overdue_n"] > 0:
        top = reg.nlargest(1, "Overdue").iloc[0]
        if top["Share of Overdue %"] >= 40:
            out.append(_finding(
                "High", f"{top.Entity} holds {top['Share of Overdue %']}% of all 30+ DPD loans",
                f"One {ent} accounts for {int(top.Overdue):,} of {k['overdue_n']:,} loans more than {cfg.sla_days} "
                f"days past due, so portfolio quality depends heavily on it.",
                {"30+ DPD loans": f"{int(top.Overdue):,}", "Share": f"{top['Share of Overdue %']}%",
                 "Its 30+ DPD rate": f"{top['Overdue %']}%"},
                f"Set a dedicated recovery plan for {top.Entity} with weekly progress tracking.",
                f"{dim_label} Credit Lead — {top.Entity}", "Next 2 weeks",
                f"{top.Entity} share of 30+ DPD below 40%.", [], "Concentration"))
    # 8 Statistical outliers among entities
    if reg is not None and not reg.empty:
        el = reg[~reg["Low Volume"]]
        if len(el) >= 5:
            mu, sd = el["Overdue %"].mean(), el["Overdue %"].std(ddof=0)
            outl = el[el["Overdue %"] > mu + 2 * sd] if sd > 0 else el.iloc[0:0]
            for _, r in outl.head(3).iterrows():
                out.append(_finding(
                    "High", f"{r['Entity']} is a delinquency outlier ({r['Overdue %']}% 30+ DPD)",
                    f"Its 30+ DPD rate is more than two standard deviations above the {ent} average of {mu:.1f}% "
                    f"({int(r['Overdue']):,} of {int(r['Cases']):,} booked loans).",
                    {"30+ DPD rate": f"{r['Overdue %']}%", f"{dim_label} average": f"{mu:.1f}%",
                     "Booked loans": f"{int(r['Cases']):,}"},
                    f"Root-cause review of {r['Entity']}: borrower mix, underwriting exceptions, collections coverage.",
                    f"{dim_label} Credit Lead — {r['Entity']}", "Next 2 weeks",
                    f"{r['Entity']} 30+ DPD rate at or below {mu:.1f}%.", [], "Outlier"))
    # 9 Trend vs prior origination window
    tc, tp = trend
    if tc and tp and tp.get("n", 0) >= 20 and tc["n"] >= 20:
        delta = round(tc["overdue_pct"] - tp["overdue_pct"], 1)
        prev = tp
        if delta >= 2:
            out.append(_finding(
                "High" if delta >= 5 else "Medium",
                f"30+ DPD rate up {delta} percentage points for loans originated in the last {cfg.trend_window_days} days",
                f"Loans applied for in the last {cfg.trend_window_days} days are 30+ DPD at {tc['overdue_pct']}% "
                f"compared with {prev['overdue_pct']}% for the prior window (recent loans have had less time to "
                f"become delinquent, so a rise is a strong early-warning signal).",
                {"Current": f"{tc['overdue_pct']}%", "Prior": f"{prev['overdue_pct']}%", "Change": f"+{delta} percentage points"},
                "Check recent underwriting changes, channel mix and pricing for new originations.",
                "Credit Policy Owner", "Within 1 week", "30+ DPD rate back to the prior-window level.", [], "Trend"))
    # 10 High-risk band share
    if k.get("member_pct") is not None and k["member_pct"] > t["member_pct"][0]:
        out.append(_finding(
            "Medium" if k["member_pct"] > t["member_pct"][1] else "Low",
            f"High / Very High risk-band loans at {k['member_pct']}%",
            f"{k['member_n']:,} booked loans were rated High or Very High risk at origination.",
            {"High-risk band loans": f"{k['member_n']:,}", "Share": f"{k['member_pct']}%"},
            "Confirm risk-based pricing and limits are applied to high-risk-band lending.",
            "Credit Policy Owner", "Next quarter", f"High-risk band share below {t['member_pct'][0]:.0f}%.",
            [], "Risk Mix"))
    if not out:
        out.append(_finding(
            "Low", "Risk profile within thresholds",
            f"30+ DPD ({k['overdue_pct']}%), NPA ({k['escalated_pct']}%) and PAR30 by value ({k['backlog_pct']}%) "
            f"are all within their watch levels.",
            {"30+ DPD rate": f"{k['overdue_pct']}%", "NPA rate": f"{k['escalated_pct']}%",
             "PAR30 by value": f"{k['backlog_pct']}%"},
            "Continue monthly monitoring of the KPIs on this tab.", "Credit Risk Reporting Owner", "Monthly",
            "All KPIs stay within watch levels.", [], "Health"))
    out.sort(key=lambda f: SEV_ORDER.get(f["severity"], 9))
    for i, f in enumerate(out, 1):
        f["id"] = f"RF-{i:02d}"
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# MAIL BODIES
# ═══════════════════════════════════════════════════════════════════════════════
def _scope_text(scope: list) -> str:
    return "; ".join(scope) if scope else "All booked loans"


def _finding_mail(f: dict, scope: list) -> tuple:
    subject = f"[DataTalk.AI] {f['severity']} risk finding: {short(f['title'], 90)}"
    lines = ["Hi,", "", "Please take ownership of the following risk finding from the DataTalk.AI Risk & Findings review.", "",
             f"FINDING ({f['id']} · {f['severity']})", f["title"], "", f["detail"], "", "KEY METRICS"]
    lines += [f"- {k}: {v}" for k, v in f["metrics"].items()]
    if f["contributors"]:
        lines += ["", "TOP CONTRIBUTORS"] + [f"- {c}" for c in f["contributors"]]
    lines += ["", "REQUESTED ACTION", f["action"], "", f"Owner role: {f['owner']}", f"Timeframe: {f['timeframe']}",
              f"Success measure: {f['success']}", "", f"Scope: {_scope_text(scope)}",
              f"Generated: {date.today():%d %b %Y}", "", "Please confirm ownership and the target date by reply.", "", "Thanks,"]
    return subject, "\n".join(lines)


def _entity_mail(row: pd.Series, dim_label: str, cfg: RiskConfig, scope: list) -> tuple:
    subject = f"[DataTalk.AI] {dim_label} credit risk review: {short(row['Entity'], 60)} — {row['Tier']} (score {row['Risk Score']})"
    lines = ["Hi,", "", f"The DataTalk.AI risk register flags {row['Entity']} for review.", "",
             f"{dim_label.upper()} RISK PROFILE",
             f"- Composite risk score: {row['Risk Score']} / 100 ({row['Tier']})",
             f"- Top driver: {row['Top Driver']}",
             f"- Booked loans: {int(row['Cases']):,} · Active: {int(row['Open']):,}",
             f"- Outstanding: {_inr(row.get('Outstanding', 0))} · at risk (30+ DPD): {_inr(row.get('AtRisk', 0))}",
             f"- 30+ DPD: {int(row['Overdue']):,} ({row['Overdue %']}%) — {row['Share of Overdue %']}% of all 30+ DPD",
             f"- Active loans beyond {cfg.aging_threshold} DPD: {int(row['AgedOpen']):,} ({row['Aged Open %']}% of active)",
             f"- NPA: {int(row['Escalated']):,} ({row['Escalated %']}%) · High DTI: {int(row['Transferred']):,} ({row['Transferred %']}%)",
             f"- Avg risk score: {row['AvgRisk']} · Avg days past due: {row['AvgAge']} · Max DPD (active): {int(row['OldestOpen']):,}",
             "", "REQUESTED ACTION",
             f"Review the delinquent and non-performing loans for {row['Entity']}, confirm the main cause behind the "
             f"{row['Top Driver']} and share a recovery plan with target dates.",
             "", f"Scope: {_scope_text(scope)}", f"Generated: {date.today():%d %b %Y}", "", "Thanks,"]
    return subject, "\n".join(lines)


def _summary_mail(k: dict, findings: list, reg: pd.DataFrame | None, dim_label: str, idx: int, scope: list, cfg) -> tuple:
    subject = f"[DataTalk.AI] Credit Risk & Findings summary — {date.today():%d %b %Y} — risk index {idx}/100"
    crit = sum(f["severity"] == "Critical" for f in findings)
    high = sum(f["severity"] == "High" for f in findings)
    lines = ["Hi,", "", "Summary of the current loan-portfolio credit risk position from DataTalk.AI.", "",
             f"Scope: {_scope_text(scope)}", f"Portfolio risk index: {idx} / 100", "", "HEADLINE KPIs",
             f"- Booked loans: {k['n']:,} · Outstanding: {_inr(k['outstanding'])}",
             f"- 30+ DPD (> {cfg.sla_days} days): {k['overdue_n']:,} ({k['overdue_pct']}%) · PAR30 by value: {k['backlog_pct']}%",
             f"- NPA (> {cfg.escalation_level} days): {k['escalated_n']:,} ({k['escalated_pct']}%)",
             f"- Active: {k['open_n']:,} · beyond {cfg.aging_threshold} DPD: {k['aged_open_n']:,}",
             f"- High DTI (> {cfg.high_dti_pct:.0f}%): {k['transferred_n']:,} ({k['transferred_pct']}%)",
             f"- Avg days past due: {k['avg_age']} · Avg risk score: {k['avg_risk']}", "",
             f"FINDINGS ({len(findings)} total · {crit} critical · {high} high)"]
    lines += [f"{i}. [{f['severity']}] {f['title']} — {f['owner']}, {f['timeframe']}" for i, f in enumerate(findings[:6], 1)]
    if reg is not None and not reg.empty:
        lines += ["", f"TOP {dim_label.upper()} RISKS"]
        lines += [f"- {r['Entity']}: score {int(r['Risk Score'])} ({r['Tier']}), 30+ DPD {int(r['Overdue']):,}"
                  for _, r in reg[~reg["Low Volume"]].head(5).iterrows()]
    lines += ["", "Please review and confirm owners by reply.", "", "Thanks,"]
    return subject, "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# RENDER HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def _sec(title: str) -> None:
    st.markdown(f"<div class='rf-sec'>{esc(title)}</div>", unsafe_allow_html=True)


def _style(fig: go.Figure, h: int) -> go.Figure:
    return style_figure(fig, h, MARGIN)


def _delta_html(cur: float | None, prev: float | None, lower_is_better: bool = True, unit: str = "") -> str:
    if cur is None or prev is None:
        return ""
    dv = round(cur - prev, 1)
    if abs(dv) < 0.05:
        return "<span class='rf-delta' style='color:inherit;opacity:.72'>→ flat</span>"
    good = (dv < 0) if lower_is_better else (dv > 0)
    col = "#10b981" if good else "#ef4444"
    arrow = "▲" if dv > 0 else "▼"
    return f"<span class='rf-delta' style='color:{col}' title='vs prior window'>{arrow} {abs(dv)}{unit}</span>"


def _card(label, value, sub, status, delta="", accent="#3b82f6") -> str:
    sc = SEV_COLOR.get(status, "#3b82f6")
    word = {"Critical": "Critical", "Medium": "Watch", "Low": "Healthy", "Info": "Info", "High": "High"}.get(status, status)
    return (f"<div class='rf-card' style='--acc:{accent}'><div class='rf-l'>{esc(label)}</div>"
            f"<div class='rf-v'>{esc(value)}</div><div class='rf-s'>{esc(sub)}</div>"
            f"<div class='rf-row'><span class='rf-badge' style='background:{sc}22;color:{sc};border:1px solid {sc}44'>"
            f"{esc(word)}</span>{delta}</div></div>")


def _window_kpis(d: pd.DataFrame, date_col: str | None, cfg: RiskConfig) -> tuple:
    if not date_col:
        return None, None
    end = d[date_col].max()
    if pd.isna(end):
        return None, None
    w = timedelta(days=cfg.trend_window_days)
    cur = d[(d[date_col] > end - w) & (d[date_col] <= end)]
    prv = d[(d[date_col] > end - 2 * w) & (d[date_col] <= end - w)]
    if len(cur) < 20 or len(prv) < 20:
        return None, None
    return _kpis(cur), _kpis(prv)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTIONS
# ═══════════════════════════════════════════════════════════════════════════════
def _scope_bar(d: pd.DataFrame, date_col: str | None, dims: dict, cfg: RiskConfig) -> tuple:
    kp = cfg.key_prefix
    scope = []
    with st.expander("🎛️ Scope & filters", expanded=False):
        cols = st.columns(3)
        if date_col:
            lo, hi = d[date_col].min().date(), d[date_col].max().date()
            with cols[0]:
                rng = st.date_input("Application date range", (lo, hi), min_value=lo, max_value=hi, key=f"{kp}_dates")
            if isinstance(rng, (list, tuple)) and len(rng) == 2 and (rng[0] != lo or rng[1] != hi):
                d = d[(d[date_col].dt.date >= rng[0]) & (d[date_col].dt.date <= rng[1])]
                scope.append(f"Applied {rng[0]:%d %b %Y} – {rng[1]:%d %b %Y}")
        slots = list(dims.items())
        if "Risk_Band" in d and d["Risk_Band"].nunique() > 1:
            slots.append(("Risk band", "Risk_Band"))
        for i, (lbl, col) in enumerate(slots):
            with cols[(i + 1) % 3]:
                opts = sorted(d[col].dropna().astype(str).unique().tolist())
                sel = st.multiselect(lbl, opts, key=f"{kp}_f_{col}", placeholder=f"All {lbl.lower()}s")
            if sel:
                d = d[d[col].astype(str).isin(sel)]
                scope.append(f"{lbl}: {', '.join(sel[:3])}{' +' + str(len(sel) - 3) if len(sel) > 3 else ''}")
        c1, c2 = st.columns(2)
        with c1:
            only_open = st.toggle("Active loans only (exclude Closed)", key=f"{kp}_open_only")
        with c2:
            only_high = st.toggle(f"High risk score only (> {cfg.high_risk_score})", key=f"{kp}_high_only")
        if only_open:
            d = d[d["IsOpen"]]
            scope.append("Active only")
        if only_high:
            d = d[d["IsHighRisk"]]
            scope.append("High risk only")
    return d, scope


def _posture(k: dict, cur: dict | None, prv: dict | None, idx: int, findings: list, cfg: RiskConfig) -> None:
    tier = "Critical" if idx >= 70 else "High" if idx >= 50 else "Medium" if idx >= 30 else "Low"
    col = TIER_COLOR[tier]
    crit = sum(f["severity"] == "Critical" for f in findings)
    high = sum(f["severity"] == "High" for f in findings)
    lead = findings[0]["title"] if findings else "No findings"
    st.markdown(
        f"<div class='rf-index'><div style='text-align:center;min-width:120px'>"
        f"<div class='rf-index-lbl'>Risk index</div><div class='rf-index-score' style='color:{col}'>{idx}</div>"
        f"<div class='rf-index-lbl' style='color:{col}'>{tier}</div></div>"
        f"<div class='rf-index-txt'><b style='color:inherit'>{len(findings)} finding(s)</b> · "
        f"<span style='color:#dc2626'>{crit} critical</span> · <span style='color:#ea580c'>{high} high</span><br>"
        f"Lead issue: {esc(lead)}<br><span style='color:inherit;opacity:.72;font-size:.74rem'>Risk index = volume-weighted composite "
        f"score of the register below (0 = lowest relative risk, 100 = highest).</span></div></div>",
        unsafe_allow_html=True,
    )
    p = prv or {}
    c = cur or {}
    has = bool(cur and prv)
    unit_pp = " pts"
    cards = [
        _card("🔗 30+ DPD loans", f"{k['overdue_pct']}%", f"{k['overdue_n']:,} of {k['n']:,} (> {cfg.sla_days} DPD)",
              _status(k["overdue_pct"], "overdue_pct", cfg),
              _delta_html(c.get("overdue_pct"), p.get("overdue_pct"), True, unit_pp) if has else "", "#ef4444"),
        _card("💸 PAR30 by value", f"{k['backlog_pct']}%", f"{_inr(k['backlog_days'])} of {_inr(k['outstanding'])}",
              _status(k["backlog_pct"], "backlog_pct", cfg),
              _delta_html(c.get("backlog_pct"), p.get("backlog_pct"), True, unit_pp) if has else "", "#f43f5e"),
        _card(f"🕰️ Active > {cfg.aging_threshold} DPD", f"{k['aged_open_pct']}%",
              f"{k['aged_open_n']:,} of {k['open_n']:,} active · max {k['oldest_open']:,} DPD",
              _status(k["aged_open_pct"], "aged_open_pct", cfg), "", "#06b6d4"),
        _card(f"⚠️ NPA (> {cfg.escalation_level} DPD)", f"{k['escalated_pct']}%", f"{k['escalated_n']:,} loans",
              _status(k["escalated_pct"], "escalated_pct", cfg),
              _delta_html(c.get("escalated_pct"), p.get("escalated_pct"), True, unit_pp) if has else "", "#f59e0b"),
        _card(f"📉 High DTI (> {cfg.high_dti_pct:.0f}%)", f"{k['transferred_pct']}%", f"{k['transferred_n']:,} loans",
              _status(k["transferred_pct"], "transferred_pct", cfg),
              _delta_html(c.get("transferred_pct"), p.get("transferred_pct"), True, unit_pp) if has else "", "#8b5cf6"),
        _card("⏱️ Avg days past due", f"{k['avg_age']}d", f"Max {k['max_age']:,} DPD",
              _status(k["avg_age"], "avg_age", cfg),
              _delta_html(c.get("avg_age"), p.get("avg_age"), True, "d") if has else "", "#3b82f6"),
        _card("🎯 Avg portfolio risk", f"{k['avg_risk']}", f"{k['high_risk_n']:,} above {cfg.high_risk_score}",
              _status(k["avg_risk"], "avg_risk", cfg),
              _delta_html(c.get("avg_risk"), p.get("avg_risk"), True) if has else "", "#6366f1"),
        _card("🧭 High-risk band share", f"{k['member_pct']}%" if k["member_pct"] is not None else "n/a",
              f"{k['member_n']:,} High / Very High" if k["member_n"] is not None else "Column not available",
              _status(k["member_pct"], "member_pct", cfg), "", "#10b981"),
    ]
    st.markdown("<div class='rf-grid'>" + "".join(cards) + "</div>", unsafe_allow_html=True)
    if has:
        st.caption(f"Arrows compare loans applied for in the last {cfg.trend_window_days} days with the "
                   f"{cfg.trend_window_days} days before (pts = percentage points). Green = improving. Recent loans "
                   "have had less time to become delinquent.")


def _findings_section(findings: list, scope: list, cfg: RiskConfig) -> None:
    kp = cfg.key_prefix
    sevs = [s for s in SEV_ORDER if any(f["severity"] == s for f in findings)]
    cats = sorted({f["category"] for f in findings})
    c1, c2 = st.columns([1, 1])
    with c1:
        sel_s = st.multiselect("Severity", sevs, default=sevs, key=f"{kp}_fs")
    with c2:
        sel_c = st.multiselect("Category", cats, default=cats, key=f"{kp}_fc")
    shown = [f for f in findings if f["severity"] in sel_s and f["category"] in sel_c]
    if not shown:
        st.info("No findings match the selected filters.")
        return
    left, right = st.columns(2, gap="medium")
    for i, f in enumerate(shown):
        sc = SEV_COLOR[f["severity"]]
        kv = "".join(f"<div><b>{esc(k)}</b><span>{esc(v)}</span></div>" for k, v in f["metrics"].items())
        contrib = ("<div style='margin-top:6px'><span class='rf-hint'>Top contributors: </span>"
                   + "".join(f"<span class='rf-chip'>{esc(c)}</span>" for c in f["contributors"]) + "</div>"
                   if f["contributors"] else "")
        subj, body = _finding_mail(f, scope)
        btn = mail_button(mail_url(subj, body), "Draft in Outlook", f"Outlook draft for {f['id']}")
        html_card = (
            f"<div class='rf-find' style='--sc:{sc};--bc:{sc}33'>"
            f"<div class='rf-row'><span class='rf-badge' style='background:{sc}22;color:{sc};border:1px solid {sc}44'>"
            f"{SEV_ICON[f['severity']]} {esc(f['severity'])}</span>"
            f"<span class='rf-hint'>{esc(f['id'])} · {esc(f['category'])}</span></div>"
            f"<div class='rf-find-t'>{esc(f['title'])}</div><div class='rf-find-d'>{esc(f['detail'])}</div>"
            f"<div class='rf-kv'>{kv}</div>{contrib}"
            f"<div class='rf-act'><b style='color:{sc}'>⚡ Action:</b> {esc(f['action'])}<br>"
            f"<span class='rf-chip'>👤 {esc(f['owner'])}</span><span class='rf-chip'>🗓️ {esc(f['timeframe'])}</span>"
            f"<span class='rf-chip'>🎯 {esc(f['success'])}</span></div>"
            f"<div class='rf-foot'><span class='rf-hint'>Add the assignee in To, then send.</span>{btn}</div></div>"
        )
        with (left if i % 2 == 0 else right):
            st.markdown(html_card, unsafe_allow_html=True)


def _register_section(reg: pd.DataFrame, dim_label: str, cfg: RiskConfig, scope: list) -> None:
    kp = cfg.key_prefix
    tiers = ["Critical", "High", "Medium", "Low"]
    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        q = st.text_input(f"Search {dim_label.lower()}", key=f"{kp}_reg_q", placeholder="Type to filter…")
    with c2:
        sel_t = st.multiselect("Tier", tiers, default=tiers, key=f"{kp}_reg_t")
    with c3:
        hide_low = st.toggle(f"Hide low volume (< {cfg.min_entity_volume} loans)", value=False, key=f"{kp}_reg_lv")
    view = reg.copy()
    if q:
        view = view[view["Entity"].astype(str).str.contains(q, case=False, na=False)]
    view = view[view["Tier"].str.split(" ").str[0].isin(sel_t)]
    if hide_low:
        view = view[~view["Low Volume"]]
    st.dataframe(
        view[["Entity", "Tier", "Risk Score", "Top Driver", "Cases", "Open", "Overdue", "Overdue %",
              "Share of Overdue %", "Aged Open %", "Escalated %", "Transferred %", "Outstanding", "AtRisk",
              "AvgRisk", "AvgAge", "OldestOpen"]],
        hide_index=True, width="stretch", height=min(38 * (len(view) + 1), 460),
        column_config={
            "Entity": st.column_config.TextColumn(dim_label, width="large"),
            "Risk Score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%d"),
            "Cases": st.column_config.NumberColumn("Booked loans", format="%d"),
            "Open": st.column_config.NumberColumn("Active", format="%d"),
            "Overdue": st.column_config.NumberColumn("30+ DPD", format="%d"),
            "Overdue %": st.column_config.NumberColumn("30+ DPD %", format="%.1f%%"),
            "Share of Overdue %": st.column_config.NumberColumn("Share of 30+ DPD", format="%.1f%%"),
            "Aged Open %": st.column_config.NumberColumn(f"Active > {cfg.aging_threshold} DPD", format="%.1f%%"),
            "Escalated %": st.column_config.NumberColumn("NPA %", format="%.1f%%"),
            "Transferred %": st.column_config.NumberColumn("High DTI %", format="%.1f%%"),
            "Outstanding": st.column_config.NumberColumn("Outstanding (₹)", format="%.0f"),
            "AtRisk": st.column_config.NumberColumn("At-risk (₹)", format="%.0f"),
            "AvgRisk": st.column_config.ProgressColumn("Avg risk", min_value=0, max_value=1, format="%.3f"),
            "AvgAge": st.column_config.NumberColumn("Avg DPD", format="%.1f d"),
            "OldestOpen": st.column_config.NumberColumn("Max DPD (active)", format="%d d"),
        },
    )
    st.caption("Risk score = weighted percentile rank on 30+ DPD rate (35%), avg portfolio risk score (20%), "
               f"stressed-loan rate (active > {cfg.aging_threshold} DPD, 20%), NPA rate (15%) and high-DTI share (10%), "
               f"compared across {dim_label.lower()}s with at least {cfg.min_entity_volume} booked loans.")
    if view.empty:
        return
    c1, c2 = st.columns([2, 1])
    with c1:
        pick = st.selectbox(f"Email a {dim_label.lower()} risk review", view["Entity"].astype(str).tolist(), key=f"{kp}_reg_pick")
    row = view[view["Entity"].astype(str) == pick].iloc[0]
    subj, body = _entity_mail(row, dim_label, cfg, scope)
    with c2:
        st.markdown("<div style='height:28px'></div>" + mail_button(mail_url(subj, body), "Draft in Outlook",
                    f"Outlook draft for {pick}"), unsafe_allow_html=True)


def _analytics_section(d: pd.DataFrame, reg: pd.DataFrame, dim_label: str, dim_col: str,
                       date_col: str | None, dims: dict, cfg: RiskConfig) -> None:
    kp = cfg.key_prefix
    tabs = st.tabs(["🔥 Heatmap", "📊 Pareto", "🎯 Risk matrix", "🕰️ DPD buckets", "📈 Trend", "🗺️ City radar",
                    "🧩 Loan-type mix"])

    top = reg[~reg["Low Volume"]].head(15) if (~reg["Low Volume"]).sum() >= 3 else reg.head(15)

    with tabs[0]:
        metrics = ["Overdue %", "Aged Open %", "Escalated %", "Transferred %", "AvgRisk"]
        z = top[metrics].copy()
        zs = (z - z.mean()) / z.std(ddof=0).replace(0, 1)
        fig = go.Figure(go.Heatmap(
            z=zs.values, x=["30+ DPD %", f"Active > {cfg.aging_threshold} DPD %", "NPA %", "High DTI %", "Avg risk"],
            y=top["Entity"].astype(str), colorscale=[[0, "#0f2744"], [0.5, "#1e3a8a"], [1, "#ef4444"]],
            text=z.round(2).values, texttemplate="%{text}", zmid=0,
            hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>", colorbar=dict(title="vs avg (σ)"),
        ))
        fig.update_layout(title=f"Risk drivers by {dim_label.lower()} — colour = distance from average", yaxis=dict(autorange="reversed"))
        st.plotly_chart(_style(fig, max(360, 40 + 30 * len(top))), width="stretch", key=f"{kp}_heat")

    with tabs[1]:
        p = reg[reg["Overdue"] > 0].sort_values("Overdue", ascending=False).head(20)
        if p.empty:
            st.info("No 30+ DPD loans in scope.")
        else:
            cum = p["Overdue"].cumsum() / reg["Overdue"].sum() * 100
            fig = go.Figure()
            fig.add_bar(x=p["Entity"].astype(str), y=p["Overdue"], name="30+ DPD loans", marker_color="#ef4444",
                        text=p["Overdue"], textposition="outside")
            fig.add_scatter(x=p["Entity"].astype(str), y=cum, name="Cumulative %", yaxis="y2", mode="lines+markers",
                            line=dict(color="#f59e0b", width=3))
            fig.add_hline(y=80, line_dash="dot", line_color="#94a3b8", yref="y2",
                          annotation_text="80%", annotation_font_color="#94a3b8")
            n80 = int((cum <= 80).sum()) + 1
            fig.update_layout(title=f"30+ DPD Pareto — {min(n80, len(p))} {dim_label.lower()}(s) drive ~80% of 30+ DPD loans",
                              yaxis2=dict(overlaying="y", side="right", range=[0, 105], ticksuffix="%", showgrid=False),
                              legend=dict(orientation="h", y=1.1), xaxis=dict(tickangle=-30))
            st.plotly_chart(_style(fig, 440), width="stretch", key=f"{kp}_pareto")

    with tabs[2]:
        m = reg.copy()
        mx, my = m["Cases"].median(), m["Overdue %"].median()
        fig = px.scatter(m, x="Cases", y="Overdue %", size=np.clip(m["AvgRisk"].fillna(0) * 60 + 6, 6, 60),
                         color="Tier", hover_name="Entity", log_x=bool(m["Cases"].max() / max(m["Cases"].min(), 1) > 50),
                         color_discrete_map={**TIER_COLOR, **{f"{t} (low vol.)": "#64748b" for t in TIER_COLOR}},
                         hover_data={"Risk Score": True, "Overdue": True, "AvgRisk": ":.3f"},
                         labels={"Cases": "Booked loans", "Overdue %": "30+ DPD %", "Overdue": "30+ DPD loans",
                                 "AvgRisk": "Avg risk"})
        fig.add_vline(x=mx, line_dash="dot", line_color="#475569")
        fig.add_hline(y=my, line_dash="dot", line_color="#475569")
        fig.add_annotation(x=1, y=1, xref="paper", yref="paper", text="High volume · high 30+ DPD → act first",
                           showarrow=False, font=dict(color="#ef4444", size=11), xanchor="right")
        fig.update_layout(title="Risk matrix — booked loans vs 30+ DPD rate (bubble = avg risk score)",
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(_style(fig, 460), width="stretch", key=f"{kp}_matrix")

    with tabs[3]:
        op = d[d["IsOpen"] & d["CaseAgeDays"].notna()].copy()
        if op.empty:
            st.info("No active loans in scope.")
        else:
            bins = [-1, 0, cfg.sla_days, cfg.aging_threshold, cfg.escalation_level, 10 ** 6]
            labels = ["Current (0)", f"1–{cfg.sla_days} DPD", f"{cfg.sla_days + 1}–{cfg.aging_threshold} DPD",
                      f"{cfg.aging_threshold + 1}–{cfg.escalation_level} DPD", f">{cfg.escalation_level} DPD"]
            op["Bucket"] = pd.cut(op["CaseAgeDays"], bins=bins, labels=labels)
            top_e = op[dim_col].value_counts().head(10).index
            op["Group"] = np.where(op[dim_col].isin(top_e), op[dim_col].astype(str), "Other")
            ct = op.groupby(["Group", "Bucket"], observed=False).size().reset_index(name="Active loans")
            fig = px.bar(ct, x="Active loans", y="Group", color="Bucket", orientation="h",
                         color_discrete_sequence=["#10b981", "#84cc16", "#f59e0b", "#f97316", "#ef4444"],
                         category_orders={"Bucket": labels})
            fig.update_layout(title=f"Active loans by days-past-due bucket — top {dim_label.lower()}s", barmode="stack",
                              legend=dict(orientation="h", y=1.1), yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(_style(fig, 440), width="stretch", key=f"{kp}_aging")
    with tabs[4]:
        if not date_col:
            st.info("An application-date column is needed for trends.")
        else:
            gran = st.radio("Granularity", ["Week", "Month"], horizontal=True, key=f"{kp}_gran")
            freq = "W-MON" if gran == "Week" else "MS"
            t = d.dropna(subset=[date_col]).set_index(date_col).groupby(pd.Grouper(freq=freq)).agg(
                Received=(cfg.case_id, "count"), Overdue=("IsOverdue", "sum"),
                Escalated=("IsEscalated", "sum"), Open=("IsOpen", "sum")).reset_index()
            t = t[t["Received"] > 0]  # "Received" = booked loans applied for in the period
            if len(t) < 2:
                st.info("Not enough periods for a trend.")
            else:
                t["Overdue %"] = (t["Overdue"] / t["Received"] * 100).round(1)
                t["Escalated %"] = (t["Escalated"] / t["Received"] * 100).round(1)
                fig = go.Figure()
                fig.add_bar(x=t[date_col], y=t["Received"], name="Booked loans", marker_color="rgba(37,99,235,.45)")
                fig.add_scatter(x=t[date_col], y=t["Overdue %"], name="30+ DPD %", yaxis="y2", mode="lines+markers",
                                line=dict(color="#ef4444", width=3))
                fig.add_scatter(x=t[date_col], y=t["Escalated %"], name="NPA %", yaxis="y2", mode="lines+markers",
                                line=dict(color="#f59e0b", width=2, dash="dot"))
                fig.add_hline(y=cfg.thresholds["overdue_pct"][1], yref="y2", line_dash="dash", line_color="#991b1b",
                              annotation_text="30+ DPD critical", annotation_font_color="#ef4444")
                fig.update_layout(title=f"Booked loans and delinquency rates by {gran.lower()} (by application date)",
                                  yaxis=dict(title="Booked loans"), hovermode="x unified",
                                  yaxis2=dict(overlaying="y", side="right", ticksuffix="%", showgrid=False),
                                  legend=dict(orientation="h", y=1.12))
                st.plotly_chart(_style(fig, 440), width="stretch", key=f"{kp}_trend")
                st.caption("The most recent period may be incomplete and recently booked loans have had less time to "
                           "become delinquent (loan seasoning).")

    with tabs[5]:
        site_col = dims.get("City")
        if not site_col:
            st.info("City column not available.")
        else:
            sd = d.groupby(site_col).agg(o=("IsOverdue", "mean"), e=("IsEscalated", "mean"), t=("IsTransferred", "mean"),
                                         a=("IsAgedOpen", "mean"), r=("ComplianceRiskScore", "mean"),
                                         n=(cfg.case_id, "count")).reset_index()
            sd = sd.nlargest(8, "n")
            cats = ["30+ DPD %", "NPA %", "High DTI %", f"Active > {cfg.aging_threshold} DPD %", "Risk ×100"]
            fig = go.Figure()
            for i, r in sd.iterrows():
                vals = [r.o * 100, r.e * 100, r.t * 100, r.a * 100, (r.r if pd.notna(r.r) else 0) * 100]
                clr = SEQ[i % len(SEQ)]
                fig.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=cats + [cats[0]], fill="toself",
                                              name=str(r[site_col]), line=dict(color=clr, width=2), opacity=.35))
            fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                         radialaxis=dict(visible=True, gridcolor="rgba(99,102,241,.15)", ticksuffix="%"),
                                         angularaxis=dict(gridcolor="rgba(99,102,241,.15)")),
                              title="City risk profile — top 8 cities by booked loans (all axes are percentages)",
                              legend=dict(orientation="h", y=-0.12))
            st.plotly_chart(_style(fig, 460), width="stretch", key=f"{kp}_radar")

    with tabs[6]:
        task_col = dims.get("Loan Type")
        if not task_col:
            st.info("Loan type column not available.")
        else:
            ca = d.groupby(task_col).agg(Count=(cfg.case_id, "count"), Overdue=("IsOverdue", "mean"),
                                         Risk=("ComplianceRiskScore", "mean")).reset_index().sort_values("Count", ascending=False)
            ca["Overdue %"] = (ca["Overdue"] * 100).round(1)
            fig = px.bar(ca, x=task_col, y="Count", color="Overdue %", text="Count",
                         color_continuous_scale=["#10b981", "#f59e0b", "#ef4444"],
                         hover_data={"Risk": ":.3f", "Overdue %": True},
                         labels={"Count": "Booked loans", "Overdue %": "30+ DPD %"})
            fig.update_layout(title="Booked loans by loan type (colour = 30+ DPD rate)", xaxis=dict(tickangle=-20))
            fig.update_traces(textposition="outside")
            st.plotly_chart(_style(fig, 420), width="stretch", key=f"{kp}_task")


def _watchlist_section(d: pd.DataFrame, dims: dict, cfg: RiskConfig, scope: list) -> pd.DataFrame:
    kp = cfg.key_prefix
    c1, c2 = st.columns([1.3, 1])
    with c1:
        mode = st.radio("List", ["Highest DPD (active)", "Highest risk (active)", "30+ DPD"], horizontal=True,
                        key=f"{kp}_wl_mode")
    with c2:
        size = st.slider("Rows", 10, 200, cfg.watchlist_size, 10, key=f"{kp}_wl_n")
    if mode == "Highest DPD (active)":
        w = d[d["IsOpen"]].sort_values(["CaseAgeDays", "Outstanding"], ascending=False)
    elif mode == "Highest risk (active)":
        w = d[d["IsOpen"]].sort_values(["ComplianceRiskScore", "CaseAgeDays"], ascending=False)
    else:
        w = d[d["IsOverdue"]].sort_values(["CaseAgeDays", "Outstanding"], ascending=False)
    cols = [cfg.case_id] + list(dims.values())
    date_col = next((c for c in cfg.date_column_candidates if c in d), None)
    if date_col:
        cols.append(date_col)
    cols += ["Loan_Status", "Outstanding_Balance_INR", "Days_Past_Due", "Repayment_Status", "Credit_Score",
             "Debt_to_Income_Ratio_Pct", "PortfolioRiskScore", "IsOverdue", "IsEscalated", "IsTransferred"]
    cols = [c for c in dict.fromkeys(cols) if c in w]
    w = w[cols].head(size)
    if w.empty:
        st.info("No loans match this list.")
        return w
    st.dataframe(w, hide_index=True, width="stretch", height=min(36 * (len(w) + 1), 420),
                 column_config={"Days_Past_Due": st.column_config.NumberColumn("DPD", format="%d d"),
                                "Outstanding_Balance_INR": st.column_config.NumberColumn("Outstanding (₹)", format="%.0f"),
                                "PortfolioRiskScore": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1, format="%.3f"),
                                "IsOverdue": st.column_config.CheckboxColumn("30+ DPD"),
                                "IsEscalated": st.column_config.CheckboxColumn("NPA"),
                                "IsTransferred": st.column_config.CheckboxColumn("High DTI")})
    ids = w[cfg.case_id].astype(str).head(20).tolist()
    dpd = w["Days_Past_Due"] if "Days_Past_Due" in w else pd.Series([np.nan] * len(w), index=w.index)
    bal = w["Outstanding_Balance_INR"] if "Outstanding_Balance_INR" in w else pd.Series([np.nan] * len(w), index=w.index)
    subj = f"[DataTalk.AI] Loan watchlist — {mode} ({len(w)} loans)"
    body = "\n".join(["Hi,", "", f"Please review the following loans flagged in DataTalk.AI ({mode.lower()}).", "",
                      f"Scope: {_scope_text(scope)}", f"Loans listed: {len(w)} (first {len(ids)} shown below; full list attached as CSV)", ""]
                     + [f"- {lid} · {int(a) if pd.notna(a) else '?'} DPD · outstanding {_inr(b) if pd.notna(b) else '?'}"
                        for lid, a, b in zip(ids, dpd.head(20), bal.head(20))]
                     + ["", "Please confirm collection owners and next actions by reply.", "", "Thanks,"])
    st.markdown("<div class='rf-bar'><div><div class='rf-bar-t'>Share this watchlist</div>"
                "<div class='rf-bar-s'>Download the CSV, then attach it to the Outlook draft</div></div>"
                + mail_button(mail_url(subj, body), "Draft in Outlook", "Outlook draft with the loan list", "secondary")
                + "</div>", unsafe_allow_html=True)
    st.download_button("📥 Download watchlist (CSV)", w.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"Loan_Watchlist_{mode.replace(' ', '_').replace('(', '').replace(')', '')}.csv",
                       mime="text/csv", key=f"{kp}_wl_dl")
    return w


def _anomaly_section(d: pd.DataFrame, detect_fn: Callable | None, cfg: RiskConfig, scope: list,
                     risk_emoji: dict | None) -> None:
    kp = cfg.key_prefix
    if detect_fn is None:
        st.markdown("<div class='rf-empty'>Anomaly detection is not connected. Pass <code>detect_anomalies_fn</code> "
                    "to <code>render_risk_findings_tab</code>.</div>", unsafe_allow_html=True)
        return
    flag = next((c for c in ("IsPAR30", "IsOverdue") if c in d), None)
    sig = (len(d), int(d[flag].sum()) if flag else 0, int(d["IsBooked"].sum()) if "IsBooked" in d else 0)
    if st.button("🔍 Run anomaly detection scan", key=f"{kp}_anom_btn"):
        with st.spinner("Running statistical anomaly detection…"):
            try:
                st.session_state[f"{kp}_anoms"] = (sig, detect_fn(d) or [])
            except Exception as e:  # never break the tab
                st.error(f"Anomaly scan failed: {e}")
                return
    saved = st.session_state.get(f"{kp}_anoms")
    if saved is None:
        st.markdown("<div class='rf-empty'>Click <b style='color:var(--dt-accent)'>Run anomaly detection scan</b> to check "
                    "delinquency spikes, NPA concentration, rejection and withdrawal spikes, risk-score outliers and "
                    "high debt-to-income concentration in the current scope."
                    "</div>", unsafe_allow_html=True)
        return
    old_sig, anomalies = saved
    if old_sig != sig:
        st.warning("Filters changed since the last scan — run the scan again to refresh results.")
    if not anomalies:
        st.success("✅ No statistical anomalies detected in the current scope.")
        return
    counts = {}
    for a in anomalies:
        counts[a.get("severity", "Medium")] = counts.get(a.get("severity", "Medium"), 0) + 1
    chips = "".join(
        f"<div style='flex:1;min-width:110px;text-align:center;background:var(--dt-surface);border:1px solid "
        f"{SEV_COLOR.get(s, '#3b82f6')}44;border-radius:10px;padding:10px'><div class='rf-l'>{esc(s)}</div>"
        f"<div style='font-size:1.6rem;font-weight:800;color:{SEV_COLOR.get(s, '#94a3b8')}'>{c}</div></div>"
        for s, c in sorted(counts.items(), key=lambda kv: SEV_ORDER.get(kv[0], 9)))
    st.markdown(f"<div style='display:flex;gap:10px;flex-wrap:wrap;margin:6px 0 14px'>{chips}</div>", unsafe_allow_html=True)
    cats = sorted({a.get("category", "") for a in anomalies})
    sel = st.multiselect("Category", cats, default=cats, key=f"{kp}_anom_cat")
    shown = sorted([a for a in anomalies if a.get("category", "") in sel],
                   key=lambda a: SEV_ORDER.get(a.get("severity", "Medium"), 9))
    emo = risk_emoji or SEV_ICON
    for _i, a in enumerate(shown):
        sev = a.get("severity", "Medium")
        sc = SEV_COLOR.get(sev, "#94a3b8")
        conf = round(float(a.get("confidence", 0) or 0) * 100)
        with st.expander(f"{emo.get(sev, '⚪')} {a.get('detected', 'Anomaly')} — {sev} ({conf}% confidence)",
                         expanded=(sev == "Critical")):
            c1, c2 = st.columns([1.6, 1])
            with c1:
                parts = [("Category", a.get("category", "")), ("Root cause", a.get("root_cause", "")),
                         ("Financial risk", a.get("financial_risk", "")), ("Historical context", a.get("historical_comparison", ""))]
                st.markdown("".join(f"<div class='rf-find-d' style='margin-bottom:8px'><b style='color:inherit'>{esc(k)}:</b> "
                                    f"{esc(v)}</div>" for k, v in parts if v), unsafe_allow_html=True)
                if a.get("recommended_action"):
                    st.markdown(f"<div class='rf-act'><b style='color:{sc}'>⚡ Recommended action:</b> "
                                f"{esc(a['recommended_action'])}</div>", unsafe_allow_html=True)
            with c2:
                sup = a.get("supporting_metrics") or {}
                if sup:
                    st.markdown("<div class='rf-kv'>" + "".join(f"<div><b>{esc(k)}</b><span>{esc(v)}</span></div>"
                                                               for k, v in sup.items()) + "</div>", unsafe_allow_html=True)
            subj = f"[DataTalk.AI] {sev} anomaly: {short(a.get('detected', 'Anomaly'), 90)}"
            body = "\n".join(["Hi,", "", "DataTalk.AI detected the following anomaly in the loan-portfolio data.", "",
                              f"ANOMALY ({sev}, {conf}% confidence)", str(a.get("detected", "")), "",
                              f"Category: {a.get('category', '')}", f"Root cause hypothesis: {a.get('root_cause', '')}"]
                             + [f"- {k}: {v}" for k, v in sup.items()]
                             + ["", "RECOMMENDED ACTION", str(a.get("recommended_action", "")), "",
                                f"Scope: {_scope_text(scope)}", "", "Please investigate and confirm by reply.", "", "Thanks,"])
            st.markdown("<div class='rf-foot'><span class='rf-hint'>Add the assignee in To, then send.</span>"
                        + mail_button(mail_url(subj, body), "Draft in Outlook") + "</div>", unsafe_allow_html=True)
    exp = pd.DataFrame([{"ID": a.get("id"), "Detected": a.get("detected"), "Category": a.get("category"),
                         "Severity": a.get("severity"), "Confidence": a.get("confidence"),
                         "Root Cause": a.get("root_cause"), "Recommended Action": a.get("recommended_action")} for a in shown])
    st.download_button("📥 Download anomaly report (CSV)", exp.to_csv(index=False).encode("utf-8-sig"),
                       file_name="Anomaly_Report.csv", mime="text/csv", key=f"{kp}_anom_dl")


def _scoped_applications(full: pd.DataFrame, date_col: str | None, dims: dict, cfg: RiskConfig,
                         booked_view: pd.DataFrame) -> pd.DataFrame:
    """All applications under the scope-bar selections (used by the anomaly scan)."""
    kp = cfg.key_prefix
    out = full
    if date_col and date_col in out:
        dates = pd.to_datetime(out[date_col], errors="coerce")
        rng = st.session_state.get(f"{kp}_dates")
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            out = out[(dates.dt.date >= rng[0]) & (dates.dt.date <= rng[1])]
    slots = list(dims.items()) + ([("Risk band", "Risk_Band")] if "Risk_Band" in out else [])
    for _, col in slots:
        sel = st.session_state.get(f"{kp}_f_{col}") or []
        if sel and col in out:
            out = out[out[col].astype(str).isin(sel)]
    if st.session_state.get(f"{kp}_open_only") or st.session_state.get(f"{kp}_high_only"):
        return full[full.index.isin(booked_view.index)]   # those toggles only make sense for booked loans
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════
def render_risk_findings_tab(df: pd.DataFrame, cfg: RiskConfig | None = None,
                             detect_anomalies_fn: Callable[[pd.DataFrame], list] | None = None,
                             risk_emoji: dict | None = None) -> None:
    cfg = cfg or RiskConfig()
    kp = cfg.key_prefix
    st.markdown(CSS + MAIL_CSS, unsafe_allow_html=True)

    if df is None or df.empty:
        st.info("No loan data is loaded.")
        return
    base, date_col, missing = _prepare(df, cfg)
    if base.empty:
        st.info("No booked (Disbursed or Closed) loans are in the current population.")
        return
    dims = _dims(base, cfg)

    # header
    period = (f"{base[date_col].min():%d %b %Y} – {base[date_col].max():%d %b %Y}" if date_col else "All dates")
    st.markdown(f"<div class='rf-head'><div><div class='rf-title'>🛡️ Risk & Findings</div>"
                f"<div class='rf-sub'>{len(base):,} booked loans · {esc(period)} · delinquency > {cfg.sla_days} DPD · "
                f"stress > {cfg.aging_threshold} DPD · NPA > {cfg.escalation_level} DPD</div></div></div>",
                unsafe_allow_html=True)
    if missing:
        st.caption(f"Columns not found and treated as empty: {', '.join(missing)}.")

    d, scope = _scope_bar(base, date_col, dims, cfg)
    if d.empty:
        st.warning("No loans match the selected filters.")
        return
    if scope:
        st.markdown("".join(f"<span class='rf-chip'>🔎 {esc(s)}</span>" for s in scope), unsafe_allow_html=True)

    # analyse-by dimension
    if not dims:
        st.warning("No grouping columns (city, loan type, channel, employment type) were found.")
        return
    labels = list(dims)
    c1, _ = st.columns([1, 3])
    with c1:
        dim_label = st.selectbox("Analyse risk by", labels, key=f"{kp}_dim")
    dim_col = dims[dim_label]

    k = _kpis(d)
    cur, prv = _window_kpis(d, date_col, cfg)
    reg = build_register(d, dim_col, cfg)
    idx = portfolio_index(reg)
    # trend rule compares the last window with the one before (current-window KPIs vs prior-window KPIs)
    findings = build_findings(d, k, cfg, reg, dim_label, prev=None, trend=(cur, prv))

    # 1 posture
    _sec("Risk posture")
    _posture(k, cur, prv, idx, findings, cfg)

    # summary mail bar
    subj, body = _summary_mail(k, findings, reg, dim_label, idx, scope, cfg)
    st.markdown("<div class='rf-bar'><div><div class='rf-bar-t'>Share the risk summary</div>"
                f"<div class='rf-bar-s'>Index, headline KPIs, {len(findings)} finding(s) and top {dim_label.lower()} risks "
                f"in one Outlook draft</div></div>"
                + mail_button(mail_url(subj, body), "Email risk summary", "Opens one Outlook draft", "secondary")
                + "</div>", unsafe_allow_html=True)

    # sections as tabs
    t1, t2, t3, t4, t5 = st.tabs([f"🚨 Findings ({len(findings)})", f"📋 Risk register ({len(reg)})",
                                  "📊 Risk analytics", "🗂️ Loan watchlist", "🤖 Anomaly intelligence"])
    with t1:
        _findings_section(findings, scope, cfg)
        fx = pd.DataFrame([{"ID": f["id"], "Severity": f["severity"], "Category": f["category"], "Finding": f["title"],
                            "Detail": f["detail"], "Action": f["action"], "Owner": f["owner"], "Timeframe": f["timeframe"],
                            "Success measure": f["success"], "Top contributors": "; ".join(f["contributors"])}
                           for f in findings])
        st.download_button("📥 Download findings (CSV)", fx.to_csv(index=False).encode("utf-8-sig"),
                           file_name="Risk_Findings.csv", mime="text/csv", key=f"{kp}_find_dl")
    with t2:
        _register_section(reg, dim_label, cfg, scope)
        st.download_button("📥 Download risk register (CSV)",
                           reg.rename(columns={"Entity": dim_label, **REGISTER_EXPORT_NAMES}).to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"Risk_Register_{dim_label.replace(' ', '_')}.csv", mime="text/csv",
                           key=f"{kp}_reg_dl")
    with t3:
        _analytics_section(d, reg, dim_label, dim_col, date_col, dims, cfg)
    with t4:
        _watchlist_section(d, dims, cfg, scope)
    with t5:
        # Anomaly detectors also need rejected / withdrawn applications, so they get every application
        # in the same scope (date range and dimension filters), not only the booked loans.
        _anomaly_section(_scoped_applications(df, date_col, dims, cfg, d), detect_anomalies_fn, cfg, scope, risk_emoji)


__all__ = ["RiskConfig", "render_risk_findings_tab", "build_register", "build_findings", "portfolio_index"]
