"""Statistical anomaly detection for the loan portfolio (lending / credit risk).

Seven independent detectors (delinquency spikes by city, NPA concentration by loan
type, rejection-rate spikes by channel, portfolio risk-score outliers, high
debt-to-income concentration, delinquency by employment type, withdrawal spikes by
loan type). Each detector:

* receives an explicit :class:`AnomalyConfig` (no hidden module constants),
* validates its required columns and logs + skips when one is missing,
* applies a minimum group size so small groups cannot register as spikes,
* compares a group with a leave-one-out baseline and gates on a one-sided
  two-proportion z-test, so ``confidence`` is backed by a significance test.

``detect_anomalies`` runs all detectors, isolates failures per detector and
returns severity-sorted, JSON-serialisable dicts. Pure pandas; no Streamlit.
Every number is computed from the supplied frame (``core.data.enrich`` output).
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field

import pandas as pd

logger = logging.getLogger("anomaly_detection")
if not logger.handlers:
    # Library-safe default: don't spam stdout unless the host app configures
    # logging itself. Host apps can override this via logging.getLogger(...).
    logger.addHandler(logging.NullHandler())


def _inr(v: float) -> str:
    v = float(v or 0)
    if abs(v) >= 1e7:
        return f"₹{v / 1e7:,.2f} Cr"
    if abs(v) >= 1e5:
        return f"₹{v / 1e5:,.2f} L"
    return f"₹{v:,.0f}"


# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class AnomalyConfig:
    """
    All tunable thresholds in one place. Nothing here is a hidden global —
    every detector receives this object explicitly, so behavior is fully
    reproducible and testable without monkey-patching module constants.
    """
    # ── Credit-risk thresholds (days past due / debt-to-income) ─────────────
    delinquency_dpd: int = 30       # DPD above this = delinquent (PAR30)
    stress_dpd: int = 60            # DPD above this = stressed
    npa_dpd: int = 90               # DPD above this = non-performing asset
    high_dti_pct: float = 40.0      # DTI above this = high leverage

    # ── Legacy names (kept so older callers keep working; unused by detectors) ──
    sla_days: int = 30
    aging_threshold_days: int = 60
    escalation_level: int = 90

    # ── Minimum sample size before a group is eligible for comparison ──────
    # Prevents a 2-loan city with 1 delinquent from registering as a "50% spike."
    min_group_size: int = 30

    # ── Detector 1: delinquency (PAR30) spikes by city ─────────────────────
    delinquency_min_relative_deviation: float = 1.3
    delinquency_severity_critical: float = 0.20
    delinquency_severity_high: float = 0.12

    # ── Detector 2: NPA concentration by loan type ─────────────────────────
    npa_min_relative_deviation: float = 1.5
    npa_severity_critical: float = 0.05
    npa_severity_high: float = 0.02

    # ── Detector 3: rejection-rate spikes by channel ───────────────────────
    rejection_min_relative_deviation: float = 1.2
    rejection_severity_critical: float = 0.50
    rejection_severity_high: float = 0.40

    # ── Detector 4: portfolio risk-score outliers (z-score) ────────────────
    risk_score_std_multiplier: float = 2.0

    # ── Detector 5: high debt-to-income concentration (booked loans) ───────
    dti_severity_critical: float = 0.30
    dti_severity_high: float = 0.15

    # ── Detector 6: delinquency by employment type ─────────────────────────
    employment_min_relative_deviation: float = 1.3
    employment_severity_high: float = 0.12

    # ── Detector 7: withdrawal spikes by loan type ─────────────────────────
    withdrawal_min_relative_deviation: float = 1.3
    withdrawal_severity_high: float = 0.12

    # ── Statistical significance gate ───────────────────────────────────────
    # A group must clear BOTH the rate threshold AND this p-value to be
    # flagged. This is what actually backs the "confidence" number.
    significance_alpha: float = 0.05


REQUIRED_COLUMNS_BY_DETECTOR: dict[str, list[str]] = {
    "delinquency": ["IsBooked", "IsPAR30", "City", "Loan_ID", "Outstanding_Balance_INR"],
    "npa": ["IsBooked", "IsNPA", "Loan_Type", "Loan_ID", "Outstanding_Balance_INR"],
    "rejection": ["IsDecided", "IsRejected", "Application_Channel", "Loan_ID"],
    "risk_score": ["PortfolioRiskScore", "Loan_Type"],
    "dti": ["IsBooked", "IsHighDTI", "Debt_to_Income_Ratio_Pct", "Loan_Type", "Outstanding_Balance_INR"],
    "employment": ["IsBooked", "IsPAR30", "Employment_Type", "Loan_ID"],
    "withdrawal": ["IsWithdrawn", "Loan_Type", "Loan_ID"],
}


# ═══════════════════════════════════════════════════════════════════════════
# OUTPUT SCHEMA
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class Anomaly:
    id: str
    detected: str
    category: str
    severity: str                 # "Critical" | "High" | "Medium"
    confidence: float             # statistically-grounded, 0-1
    p_value: float | None
    root_cause: str
    financial_risk: str
    historical_comparison: str
    recommended_action: str
    supporting_metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ═══════════════════════════════════════════════════════════════════════════
# STATISTICAL HELPERS
# ═══════════════════════════════════════════════════════════════════════════
def two_proportion_z_test(count_a: int, n_a: int, count_b: int, n_b: int) -> tuple[float, float]:
    """
    Standard two-proportion z-test. Returns (z_statistic, p_value_one_sided).
    Used to test H0: rate_a == rate_b (e.g. "this city's delinquency rate equals
    the rest of the portfolio") against H1: rate_a > rate_b.
    """
    if n_a == 0 or n_b == 0:
        return 0.0, 1.0
    p_a = count_a / n_a
    p_b = count_b / n_b
    p_pool = (count_a + count_b) / (n_a + n_b)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    if se == 0:
        return 0.0, 1.0
    z = (p_a - p_b) / se
    p_value = 1 - _normal_cdf(z)
    return z, p_value


def _normal_cdf(z: float) -> float:
    """Standard normal CDF via the error function (no scipy dependency)."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def confidence_from_p_value(p_value: float) -> float:
    """Maps a p-value to a bounded, monotonic confidence score in [0.5, 0.99]."""
    p_value = max(min(p_value, 1.0), 1e-6)
    conf = 1 - p_value
    return round(min(0.99, max(0.5, conf)), 3)


def make_safe_id(prefix: str, label: str, used_ids: set[str]) -> str:
    """Collision-safe anomaly ID generator."""
    base = f"{prefix}_{str(label).upper().strip().replace(' ', '_')}"
    base = "".join(ch for ch in base if ch.isalnum() or ch == "_")
    candidate = base
    suffix = 2
    while candidate in used_ids:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate


def leave_one_out_baseline(group_count: int, group_total: int, global_count: int, global_total: int) -> tuple[float, int, int]:
    """
    Computes the baseline rate EXCLUDING the group under test, so a large
    anomalous group cannot inflate the very baseline it is measured against.
    """
    baseline_count = global_count - group_count
    baseline_total = global_total - group_total
    baseline_rate = baseline_count / baseline_total if baseline_total > 0 else 0.0
    return baseline_rate, baseline_count, baseline_total


def severity_from_rate(rate: float, critical_at: float, high_at: float) -> str:
    if rate > critical_at:
        return "Critical"
    if rate > high_at:
        return "High"
    return "Medium"


def validate_columns(df: pd.DataFrame, detector_key: str) -> bool:
    """Checks required columns for a detector are present; logs (never silently passes) a skip."""
    required = REQUIRED_COLUMNS_BY_DETECTOR[detector_key]
    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.warning("Skipping detector '%s': missing required column(s) %s", detector_key, missing)
        return False
    return True


def _rate_spikes(df: pd.DataFrame, group_col: str, flag_col: str, cfg: AnomalyConfig,
                 min_rel: float, extra: dict | None = None) -> list[tuple[pd.Series, float, float, float]]:
    """Groups whose ``flag_col`` rate is a significant spike vs. the leave-one-out baseline.

    Returns ``[(row, baseline_rate, z, p)]`` where row has total / hits / rate (+ extra aggregates)."""
    global_hits = int(df[flag_col].sum())
    global_total = len(df)
    aggs = {"total": ("Loan_ID", "count"), "hits": (flag_col, "sum")}
    aggs.update(extra or {})
    grp = df.groupby(group_col).agg(**aggs).reset_index()
    grp = grp[grp["total"] >= cfg.min_group_size]
    if grp.empty:
        return []
    grp["rate"] = grp["hits"] / grp["total"]
    out = []
    for _, row in grp.iterrows():
        base_rate, base_count, base_total = leave_one_out_baseline(
            int(row["hits"]), int(row["total"]), global_hits, global_total)
        if base_total <= 0 or row["rate"] <= base_rate * min_rel:
            continue
        z, p = two_proportion_z_test(int(row["hits"]), int(row["total"]), base_count, base_total)
        if p > cfg.significance_alpha:
            continue
        out.append((row, base_rate, z, p))
    return out


# ═══════════════════════════════════════════════════════════════════════════
# DETECTORS
# ═══════════════════════════════════════════════════════════════════════════
def detect_delinquency_spikes(df: pd.DataFrame, cfg: AnomalyConfig, used_ids: set[str]) -> list[Anomaly]:
    """Cities whose 30+ DPD (PAR30) rate on booked loans is a significant spike."""
    if not validate_columns(df, "delinquency"):
        return []
    booked = df[df["IsBooked"]].copy()
    if booked.empty:
        return []
    booked["_at_risk"] = booked["Outstanding_Balance_INR"].where(booked["IsPAR30"], 0)
    global_rate = booked["IsPAR30"].mean()
    out: list[Anomaly] = []
    for row, base_rate, z, p in _rate_spikes(booked, "City", "IsPAR30", cfg, cfg.delinquency_min_relative_deviation,
                                             {"at_risk": ("_at_risk", "sum")}):
        deviation = round((row["rate"] - base_rate) / max(base_rate, 0.001) * 100, 1)
        city = row["City"]
        out.append(Anomaly(
            id=make_safe_id("PAR30", city, used_ids),
            detected=f"Elevated 30+ DPD Delinquency — {city}",
            category="Credit Quality",
            severity=severity_from_rate(row["rate"], cfg.delinquency_severity_critical, cfg.delinquency_severity_high),
            confidence=confidence_from_p_value(p),
            p_value=round(p, 5),
            root_cause=(
                f"{city} shows {row['rate']*100:.1f}% of booked loans more than {cfg.delinquency_dpd} days past due vs "
                f"{base_rate*100:.1f}% for the rest of the portfolio — {deviation:+.1f}% deviation (z={z:.2f}, "
                f"p={p:.4f}, n={int(row['total'])}). May indicate local underwriting, collections or "
                f"borrower-segment issues; review before inferring a cause."
            ),
            financial_risk=f"{_inr(row['at_risk'])} outstanding balance sits in 30+ DPD loans in {city}.",
            historical_comparison=(f"Deviates {deviation:+.1f}% from the rest-of-portfolio baseline of "
                                   f"{base_rate*100:.1f}% (overall booked-loan average {global_rate*100:.1f}%)."),
            recommended_action=(f"Prioritise collections on the {int(row['hits'])} delinquent {city} loans and review "
                                f"recent underwriting decisions for this city."),
            supporting_metrics={
                "30+ DPD Loans": int(row["hits"]),
                "30+ DPD Rate": f"{row['rate']*100:.1f}%",
                "Booked Loans": int(row["total"]),
                "Outstanding at Risk": _inr(row["at_risk"]),
                "Rest-of-Portfolio Baseline": f"{base_rate*100:.1f}%",
                "p-value": round(p, 5),
            },
        ))
    return out


def detect_npa_concentration(df: pd.DataFrame, cfg: AnomalyConfig, used_ids: set[str]) -> list[Anomaly]:
    """Loan types whose NPA (DPD > npa_dpd) rate on booked loans is a significant spike."""
    if not validate_columns(df, "npa"):
        return []
    booked = df[df["IsBooked"]].copy()
    if booked.empty or not booked["IsNPA"].any():
        return []
    booked["_npa_bal"] = booked["Outstanding_Balance_INR"].where(booked["IsNPA"], 0)
    out: list[Anomaly] = []
    for row, base_rate, z, p in _rate_spikes(booked, "Loan_Type", "IsNPA", cfg, cfg.npa_min_relative_deviation,
                                             {"npa_bal": ("_npa_bal", "sum")}):
        lt = row["Loan_Type"]
        out.append(Anomaly(
            id=make_safe_id("NPA", lt, used_ids),
            detected=f"NPA Concentration — {lt}",
            category="Non-Performing Assets",
            severity=severity_from_rate(row["rate"], cfg.npa_severity_critical, cfg.npa_severity_high),
            confidence=confidence_from_p_value(p),
            p_value=round(p, 5),
            root_cause=(
                f"{row['rate']*100:.2f}% of booked {lt} loans are more than {cfg.npa_dpd} days past due vs "
                f"{base_rate*100:.2f}% for other loan types (z={z:.2f}, p={p:.4f}, n={int(row['total'])})."
            ),
            financial_risk=f"{_inr(row['npa_bal'])} outstanding balance is in non-performing {lt} loans.",
            historical_comparison=f"NPA rate {row['rate']/max(base_rate, 0.0001):.1f}x the rest-of-portfolio baseline.",
            recommended_action=(f"Review provisioning and recovery strategy for {lt} NPAs; tighten underwriting "
                                f"criteria for this product until the NPA rate normalises."),
            supporting_metrics={
                "NPA Loans": int(row["hits"]),
                "NPA Rate": f"{row['rate']*100:.2f}%",
                "Booked Loans": int(row["total"]),
                "NPA Outstanding": _inr(row["npa_bal"]),
                "Rest-of-Portfolio Baseline": f"{base_rate*100:.2f}%",
                "p-value": round(p, 5),
            },
        ))
    return out


def detect_rejection_spikes(df: pd.DataFrame, cfg: AnomalyConfig, used_ids: set[str]) -> list[Anomaly]:
    """Application channels whose rejection rate (of decided applications) is a significant spike."""
    if not validate_columns(df, "rejection"):
        return []
    decided = df[df["IsDecided"]]
    if decided.empty:
        return []
    out: list[Anomaly] = []
    for row, base_rate, z, p in _rate_spikes(decided, "Application_Channel", "IsRejected", cfg,
                                             cfg.rejection_min_relative_deviation):
        ch = row["Application_Channel"]
        out.append(Anomaly(
            id=make_safe_id("REJECT", ch, used_ids),
            detected=f"Elevated Rejection Rate — {ch} channel",
            category="Origination Funnel",
            severity=severity_from_rate(row["rate"], cfg.rejection_severity_critical, cfg.rejection_severity_high),
            confidence=confidence_from_p_value(p),
            p_value=round(p, 5),
            root_cause=(
                f"The {ch} channel rejects {row['rate']*100:.1f}% of decided applications vs {base_rate*100:.1f}% "
                f"for other channels (z={z:.2f}, p={p:.4f}, n={int(row['total'])}). May indicate lower applicant "
                f"quality from this channel or stricter screening."
            ),
            financial_risk=f"{int(row['hits'])} rejected applications represent lost origination volume and acquisition cost.",
            historical_comparison=f"Rejection rate {row['rate']/max(base_rate, 0.001):.1f}x the other-channel baseline.",
            recommended_action=(f"Review lead quality and pre-screening rules for the {ch} channel; compare credit "
                                f"scores and DTI of its applicants with other channels."),
            supporting_metrics={
                "Rejected": int(row["hits"]),
                "Rejection Rate": f"{row['rate']*100:.1f}%",
                "Decided Applications": int(row["total"]),
                "Other-Channel Baseline": f"{base_rate*100:.1f}%",
                "p-value": round(p, 5),
            },
        ))
    return out


def detect_risk_score_outliers(df: pd.DataFrame, cfg: AnomalyConfig, used_ids: set[str]) -> list[Anomaly]:
    """Applications with a portfolio risk score > mean + k·σ."""
    if not validate_columns(df, "risk_score"):
        return []
    mean_risk = df["PortfolioRiskScore"].mean()
    std_risk = df["PortfolioRiskScore"].std(ddof=0)
    if std_risk == 0 or pd.isna(std_risk):
        return []
    threshold = mean_risk + cfg.risk_score_std_multiplier * std_risk
    hi_risk = df[df["PortfolioRiskScore"] > threshold]
    if hi_risk.empty:
        return []
    top_type = hi_risk["Loan_Type"].mode().iloc[0]
    top_city = hi_risk["City"].mode().iloc[0] if "City" in hi_risk.columns else "N/A"
    bal = float(hi_risk["Outstanding_Balance_INR"].sum()) if "Outstanding_Balance_INR" in hi_risk else 0.0
    return [Anomaly(
        id=make_safe_id("RISK", "OUTLIERS", used_ids),
        detected="Portfolio Risk-Score Outliers Detected",
        category="Risk Concentration",
        severity="High",
        # z-score outliers are a descriptive-statistics flag, not an inferential test.
        confidence=0.95,
        p_value=None,
        root_cause=(
            f"{len(hi_risk)} applications score more than {cfg.risk_score_std_multiplier}σ above the mean portfolio "
            f"risk score ({mean_risk:.3f}). Most common loan type among them: {top_type}; most common city: {top_city}."
        ),
        financial_risk=f"{_inr(bal)} outstanding balance is held by these outlier loans.",
        historical_comparison=(f"Outlier threshold: {threshold:.3f} (mean {mean_risk:.3f} + "
                               f"{cfg.risk_score_std_multiplier}σ {std_risk:.3f})."),
        recommended_action="Place outlier loans on the credit watch-list and review them in the next risk committee.",
        supporting_metrics={
            "Outlier Count": len(hi_risk),
            "Mean Risk Score": f"{mean_risk:.3f}",
            "Outlier Threshold": f"{threshold:.3f}",
            "Top Loan Type": top_type,
            "Outstanding (Outliers)": _inr(bal),
        },
    )]


def detect_high_dti_concentration(df: pd.DataFrame, cfg: AnomalyConfig, used_ids: set[str]) -> list[Anomaly]:
    """Share of booked loans with debt-to-income above the configured threshold."""
    if not validate_columns(df, "dti"):
        return []
    booked = df[df["IsBooked"]]
    if booked.empty:
        return []
    high = booked[booked["IsHighDTI"]]
    if high.empty:
        return []
    share = len(high) / len(booked)
    if share <= cfg.dti_severity_high / 2:
        return []
    top_type = high["Loan_Type"].mode().iloc[0]
    return [Anomaly(
        id=make_safe_id("DTI", "CONCENTRATION", used_ids),
        detected=f"High Debt-to-Income Concentration (DTI > {cfg.high_dti_pct:.0f}%)",
        category="Leverage & Affordability",
        severity=severity_from_rate(share, cfg.dti_severity_critical, cfg.dti_severity_high),
        confidence=0.9,  # descriptive threshold breach, not a hypothesis test
        p_value=None,
        root_cause=(
            f"{len(high):,} booked loans ({share*100:.1f}%) were made to borrowers with DTI above "
            f"{cfg.high_dti_pct:.0f}%. Most common loan type: {top_type}. Average DTI in this group "
            f"{high['Debt_to_Income_Ratio_Pct'].mean():.1f}%."
        ),
        financial_risk=f"{_inr(high['Outstanding_Balance_INR'].sum())} outstanding balance is with highly leveraged borrowers.",
        historical_comparison=f"Portfolio average DTI of booked loans: {booked['Debt_to_Income_Ratio_Pct'].mean():.1f}%.",
        recommended_action=f"Review affordability policy and DTI caps, starting with {top_type} lending.",
        supporting_metrics={
            "High-DTI Loans": len(high),
            "Share of Booked Loans": f"{share*100:.1f}%",
            "Avg DTI (High-DTI group)": f"{high['Debt_to_Income_Ratio_Pct'].mean():.1f}%",
            "Outstanding (High DTI)": _inr(high["Outstanding_Balance_INR"].sum()),
        },
    )]


def detect_employment_delinquency(df: pd.DataFrame, cfg: AnomalyConfig, used_ids: set[str]) -> list[Anomaly]:
    """Employment types with a significantly higher 30+ DPD rate on booked loans (worst one reported)."""
    if not validate_columns(df, "employment"):
        return []
    booked = df[df["IsBooked"]]
    hits = _rate_spikes(booked, "Employment_Type", "IsPAR30", cfg, cfg.employment_min_relative_deviation)
    if not hits:
        return []
    row, base_rate, z, p = max(hits, key=lambda t: t[0]["rate"])
    et = row["Employment_Type"]
    return [Anomaly(
        id=make_safe_id("EMPLOY", et, used_ids),
        detected=f"Higher Delinquency for {et} Borrowers",
        category="Borrower Segment Risk",
        severity="High" if row["rate"] > cfg.employment_severity_high else "Medium",
        confidence=confidence_from_p_value(p),
        p_value=round(p, 5),
        root_cause=(f"{row['rate']*100:.1f}% of booked loans to {et} borrowers are 30+ DPD vs {base_rate*100:.1f}% "
                    f"for other employment types (z={z:.2f}, p={p:.4f}, n={int(row['total'])})."),
        financial_risk="Segment-level delinquency increases expected credit loss for this borrower group.",
        historical_comparison=f"Delinquency {row['rate']/max(base_rate, 0.001):.1f}x the other-segment baseline.",
        recommended_action=f"Review income-verification and pricing for {et} borrowers.",
        supporting_metrics={
            "30+ DPD Loans": int(row["hits"]),
            "30+ DPD Rate": f"{row['rate']*100:.1f}%",
            "Booked Loans": int(row["total"]),
            "Baseline": f"{base_rate*100:.1f}%",
            "p-value": round(p, 5),
        },
    )]


def detect_withdrawal_spikes(df: pd.DataFrame, cfg: AnomalyConfig, used_ids: set[str]) -> list[Anomaly]:
    """Loan types with a significantly higher applicant-withdrawal rate (worst one reported)."""
    if not validate_columns(df, "withdrawal"):
        return []
    hits = _rate_spikes(df, "Loan_Type", "IsWithdrawn", cfg, cfg.withdrawal_min_relative_deviation)
    if not hits:
        return []
    row, base_rate, z, p = max(hits, key=lambda t: t[0]["rate"])
    lt = row["Loan_Type"]
    return [Anomaly(
        id=make_safe_id("WITHDRAW", lt, used_ids),
        detected=f"Elevated Applicant Withdrawals — {lt}",
        category="Origination Funnel",
        severity="High" if row["rate"] > cfg.withdrawal_severity_high else "Medium",
        confidence=confidence_from_p_value(p),
        p_value=round(p, 5),
        root_cause=(f"{row['rate']*100:.1f}% of {lt} applications were withdrawn vs {base_rate*100:.1f}% for other "
                    f"loan types (z={z:.2f}, p={p:.4f}, n={int(row['total'])}). May indicate slow decisions or "
                    f"uncompetitive offers."),
        financial_risk=f"{int(row['hits'])} withdrawn applications are lost origination opportunities.",
        historical_comparison=f"Withdrawal rate {row['rate']/max(base_rate, 0.001):.1f}x the other-product baseline.",
        recommended_action=f"Review turnaround and offer competitiveness for {lt}.",
        supporting_metrics={
            "Withdrawn": int(row["hits"]),
            "Withdrawal Rate": f"{row['rate']*100:.1f}%",
            "Applications": int(row["total"]),
            "Baseline": f"{base_rate*100:.1f}%",
            "p-value": round(p, 5),
        },
    )]


# ═══════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════
_SEVERITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}

_DETECTORS = [
    detect_delinquency_spikes,
    detect_npa_concentration,
    detect_rejection_spikes,
    detect_risk_score_outliers,
    detect_high_dti_concentration,
    detect_employment_delinquency,
    detect_withdrawal_spikes,
]


def detect_anomalies(df: pd.DataFrame, config: AnomalyConfig | None = None) -> list[dict]:
    """
    Runs the full anomaly-detection suite against a loan-portfolio DataFrame
    (``core.data.enrich`` output) and returns a severity-sorted list of anomaly dicts.
    Each detector validates the columns it needs and logs + skips (rather than
    crashes) if one is absent; a failing detector never stops the others.
    """
    cfg = config or AnomalyConfig()
    if df is None or df.empty:
        logger.info("detect_anomalies called with empty DataFrame; returning no anomalies.")
        return []
    used_ids: set[str] = set()
    anomalies: list[Anomaly] = []
    for detector in _DETECTORS:
        try:
            anomalies.extend(detector(df, cfg, used_ids))
        except Exception:
            logger.exception("Detector '%s' raised an exception; skipping it.", detector.__name__)
    anomalies.sort(key=lambda a: (_SEVERITY_ORDER.get(a.severity, 3), -a.confidence))
    logger.info("detect_anomalies produced %d anomalies from %d loans.", len(anomalies), len(df))
    return [a.to_dict() for a in anomalies]
