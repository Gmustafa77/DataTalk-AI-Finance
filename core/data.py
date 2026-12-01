"""Loan-portfolio dataset: data access (Databricks or local CSV), derived business columns and KPI maths.

Pure pandas/Databricks code — no Streamlit. ``core.runtime`` adds Streamlit caching.

Every derived column is computed from the raw loan columns only; nothing is invented:

* status flags come from ``Loan_Status`` (Disbursed / Closed / Approved - Pending Disbursal /
  Rejected / Withdrawn),
* delinquency flags come from ``Days_Past_Due`` with the thresholds in ``core.settings``,
* bands (credit score, income, age, loan size, DPD) are fixed, documented cut-offs,
* ``PortfolioRiskScore`` is a transparent 0–1 composite of those flags (see ``enrich``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.settings import (
    APPROVED_STATUSES,
    BOOKED_STATUSES,
    DECIDED_STATUSES,
    DELINQUENCY_DPD,
    HIGH_DTI_PCT,
    HIGH_RISK_BANDS,
    NPA_DPD,
    RAW_COLUMNS,
    STATUS_CLOSED,
    STATUS_DISBURSED,
    STATUS_PENDING,
    STATUS_REJECTED,
    STATUS_WITHDRAWN,
    STRESS_DPD,
    Settings,
)

DATE_COLUMNS = ("Application_Date",)
NUMERIC_COLUMNS = ("Age", "Annual_Income_INR", "Credit_Score", "Existing_EMI_INR", "Debt_to_Income_Ratio_Pct",
                   "Requested_Loan_Amount_INR", "Approved_Loan_Amount_INR", "Interest_Rate_Pct", "Tenure_Months",
                   "EMI_Amount_INR", "Outstanding_Balance_INR", "Days_Past_Due")
# Categorical fields whose distinct values are shown to the LLM as filter grounding.
VALUE_CONTEXT_FIELDS = ("Loan_Status", "Loan_Type", "City", "Employment_Type", "Application_Channel",
                        "Risk_Band", "Repayment_Status")

CREDIT_SCORE_BANDS = ([-np.inf, 599, 649, 699, 749, np.inf],
                      ["Poor (<600)", "Fair (600-649)", "Good (650-699)", "Very Good (700-749)", "Excellent (750+)"])
INCOME_BANDS = ([-np.inf, 500_000, 1_000_000, 2_000_000, 5_000_000, np.inf],
                ["< ₹5L", "₹5L-10L", "₹10L-20L", "₹20L-50L", "₹50L+"])
AGE_BANDS = ([-np.inf, 25, 35, 45, 55, np.inf], ["18-25", "26-35", "36-45", "46-55", "56+"])
LOAN_SIZE_BANDS = ([-np.inf, 500_000, 1_000_000, 2_500_000, 5_000_000, np.inf],
                   ["< ₹5L", "₹5L-10L", "₹10L-25L", "₹25L-50L", "₹50L+"])
DPD_BUCKET_ORDER = ["Current", "1-30 DPD", "31-60 DPD", "61-90 DPD", "90+ DPD", "Not Booked"]

KPI_META: dict[str, tuple[str, str]] = {
    "Total Applications": ("total_applications", "📁"),
    "Approval Rate": ("approval_rate", "✅"),
    "Disbursed Amount": ("disbursed_amount", "💰"),
    "Outstanding Balance": ("outstanding_balance", "🏦"),
    "30+ DPD Rate": ("par30_rate", "⚠️"),
    "Avg Credit Score": ("avg_credit_score", "🎯"),
}


# ── formatting helpers ─────────────────────────────────────────────────────────
def fmt_inr(value: Any, decimals: int = 2) -> str:
    """Indian-style currency: ₹ x.xx Cr (crore) / ₹ x.xx L (lakh) / ₹ x,xxx."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(v):
        return "N/A"
    sign = "-" if v < 0 else ""
    v = abs(v)
    if v >= 1e7:
        return f"{sign}₹{v / 1e7:,.{decimals}f} Cr"
    if v >= 1e5:
        return f"{sign}₹{v / 1e5:,.{decimals}f} L"
    return f"{sign}₹{v:,.0f}"


# ── data access ────────────────────────────────────────────────────────────────
def databricks_connect(settings: Settings):
    """Open a Databricks SQL connection (context manager)."""
    from databricks import sql as dbsql  # lazy: keeps module import cheap

    return dbsql.connect(
        server_hostname=settings.databricks_server_hostname,
        http_path=settings.databricks_http_path,
        access_token=settings.databricks_access_token.get_secret_value(),
    )


def full_load_sql(settings: Settings) -> str:
    return f"SELECT {', '.join(f'`{c}`' for c in RAW_COLUMNS)} FROM {settings.fq_table}"


def load_local_raw(path: str | Path) -> pd.DataFrame:
    """Read the local loan CSV (UTF-8 with or without BOM) and keep the approved raw columns."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Local dataset not found: {path}")
    raw = pd.read_csv(path, encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError("Local dataset is missing required column(s): " + ", ".join(missing))
    return raw[list(RAW_COLUMNS)]


def _band(series: pd.Series, spec: tuple[list, list]) -> pd.Series:
    bins, labels = spec
    return pd.cut(pd.to_numeric(series, errors="coerce"), bins=bins, labels=labels).astype("string").fillna("Unknown")


def enrich(raw: pd.DataFrame) -> pd.DataFrame:
    """Add every pandas-only derived column used by dashboards and fast paths."""
    df = raw.copy()
    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            if isinstance(df[col].dtype, pd.DatetimeTZDtype):
                df[col] = df[col].dt.tz_localize(None)
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("Loan_Status", "Loan_Type", "City", "Employment_Type", "Application_Channel", "Risk_Band",
                "Repayment_Status"):
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    if "Application_Date" in df.columns:
        df["ApplicationMonth"] = df["Application_Date"].dt.to_period("M").astype(str)
        df["ApplicationYear"] = df["Application_Date"].dt.year
        df["Quarter"] = df["Application_Date"].dt.to_period("Q").astype(str)

    status = df["Loan_Status"].fillna("Unknown") if "Loan_Status" in df.columns else pd.Series("Unknown", index=df.index)
    df["LoanStatusLabel"] = status.astype(str)
    df["IsApproved"] = status.isin(APPROVED_STATUSES).astype(bool)
    df["IsBooked"] = status.isin(BOOKED_STATUSES).astype(bool)
    df["IsActive"] = status.eq(STATUS_DISBURSED).astype(bool)
    df["IsClosed"] = status.eq(STATUS_CLOSED).astype(bool)
    df["IsRejected"] = status.eq(STATUS_REJECTED).astype(bool)
    df["IsWithdrawn"] = status.eq(STATUS_WITHDRAWN).astype(bool)
    df["IsPendingDisbursal"] = status.eq(STATUS_PENDING).astype(bool)
    df["IsDecided"] = status.isin(DECIDED_STATUSES).astype(bool)

    dpd = df["Days_Past_Due"].fillna(0) if "Days_Past_Due" in df.columns else pd.Series(0, index=df.index)
    booked = df["IsBooked"]
    df["IsDelinquent"] = booked & (dpd > 0)
    df["IsPAR30"] = booked & (dpd > DELINQUENCY_DPD)
    df["IsStressed"] = booked & (dpd > STRESS_DPD)
    df["IsNPA"] = booked & (dpd > NPA_DPD)
    band = df["Risk_Band"] if "Risk_Band" in df.columns else pd.Series("", index=df.index)
    df["IsHighRiskBand"] = band.isin(HIGH_RISK_BANDS).fillna(False).astype(bool)
    dti = df["Debt_to_Income_Ratio_Pct"] if "Debt_to_Income_Ratio_Pct" in df.columns else pd.Series(0.0, index=df.index)
    df["IsHighDTI"] = (dti.fillna(0) > HIGH_DTI_PCT).astype(bool)

    if {"Approved_Loan_Amount_INR", "Requested_Loan_Amount_INR"} <= set(df.columns):
        req = df["Requested_Loan_Amount_INR"].where(df["Requested_Loan_Amount_INR"] > 0)
        ratio = df["Approved_Loan_Amount_INR"] / req * 100
        df["ApprovalRatioPct"] = ratio.where(df["IsApproved"]).round(2)
    else:
        df["ApprovalRatioPct"] = np.nan
    out_bal = df["Outstanding_Balance_INR"].fillna(0) if "Outstanding_Balance_INR" in df.columns else 0.0
    df["AmountAtRiskINR"] = np.where(df["IsPAR30"], out_bal, 0.0)

    # Transparent composite credit-risk score (0-1); every term is a flag defined above.
    risk = (0.05 + 0.25 * df["IsPAR30"].astype(float) + 0.20 * df["IsNPA"].astype(float)
            + 0.10 * df["IsDelinquent"].astype(float) + 0.20 * df["IsHighRiskBand"].astype(float)
            + 0.15 * df["IsHighDTI"].astype(float))
    df["PortfolioRiskScore"] = risk.clip(0.01, 0.99).round(3)

    df["CreditScoreBand"] = _band(df.get("Credit_Score"), CREDIT_SCORE_BANDS) if "Credit_Score" in df else "Unknown"
    df["IncomeBand"] = _band(df.get("Annual_Income_INR"), INCOME_BANDS) if "Annual_Income_INR" in df else "Unknown"
    df["AgeBand"] = _band(df.get("Age"), AGE_BANDS) if "Age" in df else "Unknown"
    df["LoanSizeBand"] = (_band(df.get("Requested_Loan_Amount_INR"), LOAN_SIZE_BANDS)
                          if "Requested_Loan_Amount_INR" in df else "Unknown")
    bucket = pd.Series(np.select(
        [~booked, dpd <= 0, dpd <= 30, dpd <= 60, dpd <= 90],
        ["Not Booked", "Current", "1-30 DPD", "31-60 DPD", "61-90 DPD"], default="90+ DPD"), index=df.index)
    df["DPDBucket"] = bucket
    return df


# ── KPIs ───────────────────────────────────────────────────────────────────────
def calculate_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Headline portfolio KPIs. Rates use their documented denominators:

    * approval_rate  = approved (incl. pending disbursal) ÷ decided applications (approved + rejected)
    * par30_rate     = booked loans with DPD > 30 ÷ booked loans (Disbursed + Closed)
    """
    if df is None or df.empty:
        return {key: 0 for key, _ in KPI_META.values()}
    total = len(df)
    decided = int(df["IsDecided"].sum())
    approved = int(df["IsApproved"].sum())
    booked = df[df["IsBooked"]]
    n_booked = len(booked)
    return {
        "total_applications": total,
        "approval_rate": round(approved / decided * 100, 1) if decided else 0.0,
        "disbursed_amount": float(booked["Approved_Loan_Amount_INR"].sum()) if n_booked else 0.0,
        "outstanding_balance": float(booked["Outstanding_Balance_INR"].sum()) if n_booked else 0.0,
        "par30_rate": round(int(booked["IsPAR30"].sum()) / n_booked * 100, 1) if n_booked else 0.0,
        "avg_credit_score": round(float(df["Credit_Score"].mean()), 1) if df["Credit_Score"].notna().any() else 0.0,
        # extra figures used by other pages (not shown as KPI cards)
        "booked_loans": n_booked,
        "rejected_count": int(df["IsRejected"].sum()),
        "npa_count": int(booked["IsNPA"].sum()) if n_booked else 0,
        "par30_count": int(booked["IsPAR30"].sum()) if n_booked else 0,
    }


def fmt_kpi(label: str, value: Any) -> str:
    if value is None:
        return "N/A"
    if label in {"Approval Rate", "30+ DPD Rate"}:
        return f"{value:.1f}%"
    if label in {"Disbursed Amount", "Outstanding Balance"}:
        return fmt_inr(value)
    if label == "Avg Credit Score":
        return f"{value:.0f}"
    return f"{int(value):,}" if isinstance(value, (int, float, np.number)) else str(value)


def kpi_delta(label: str, current: float, baseline: dict) -> tuple[str, bool]:
    """Formatted delta vs. the baseline and whether the change is favourable."""
    diff = current - baseline.get(KPI_META[label][0], 0)
    if label == "Approval Rate":
        return f"{diff:+.1f} pts", diff >= 0
    if label == "30+ DPD Rate":
        return f"{diff:+.1f} pts", diff <= 0
    if label in {"Disbursed Amount", "Outstanding Balance"}:
        return ("+" if diff >= 0 else "") + fmt_inr(diff), diff >= 0
    if label == "Avg Credit Score":
        return f"{diff:+.0f}", diff >= 0
    return f"{int(diff):+,}", diff >= 0


# ── LLM grounding ──────────────────────────────────────────────────────────────
def value_context(df: pd.DataFrame | None, max_values_per_field: int = 25) -> dict:
    """Distinct categorical values and the date range, sent to the planner and SQL agent."""
    if df is None or df.empty:
        return {}
    context: dict[str, Any] = {}
    for name in VALUE_CONTEXT_FIELDS:
        if name not in df.columns:
            continue
        values = sorted({str(v) for v in df[name].dropna().unique()})
        context[name] = values if len(values) <= max_values_per_field else {
            "sample_values": values[:10], "distinct_count": len(values),
            "note": "High-cardinality field; sample is not an allow-list.",
        }
    if "Application_Date" in df.columns and df["Application_Date"].notna().any():
        context["available_date_range"] = [str(df["Application_Date"].min().date()),
                                           str(df["Application_Date"].max().date())]
    return context
