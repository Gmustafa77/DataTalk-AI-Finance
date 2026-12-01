"""Centralised configuration for DataTalk.AI.

Two kinds of configuration live here:

* ``Settings`` — runtime settings read from environment variables or a local
  ``.env`` file (pydantic-settings). Secrets are typed as ``SecretStr`` so they are
  never printed by accident.
* Business constants — the credit-risk rules (delinquency / stress / NPA days past
  due, high debt-to-income) and the approved loan-portfolio table schema. They are code, not environment, because changing them
  changes the meaning of every metric.

Precedence: real environment variables > ``.env`` file > defaults below.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Business rules (single source of truth) ────────────────────────────────────
# Credit-risk thresholds on ``Days_Past_Due`` (DPD). They are code, not environment,
# because changing them changes the meaning of every delinquency metric.
DELINQUENCY_DPD = 30     # DPD above this = delinquent "PAR30" loan (portfolio at risk)
STRESS_DPD = 60          # DPD above this = severely stressed loan (watch-list ageing threshold)
NPA_DPD = 90             # DPD above this = non-performing asset (NPA)
HIGH_DTI_PCT = 40.0      # Debt_to_Income_Ratio_Pct above this = high leverage
HIGH_RISK_BANDS: tuple[str, ...] = ("High", "Very High")   # Risk_Band values treated as high risk

# Backward-compatible aliases. Older modules (and the engine config) still read these
# names; they now carry the finance thresholds above.
SLA_DAYS = DELINQUENCY_DPD          # "overdue" threshold      -> delinquency DPD
AGING_THRESHOLD = STRESS_DPD        # "aged" threshold          -> stressed DPD
ESCALATION_LEVEL = NPA_DPD          # "escalation" threshold    -> NPA DPD

# ── Loan status vocabulary (values present in ``Loan_Status``) ─────────────────
STATUS_DISBURSED = "Disbursed"
STATUS_CLOSED = "Closed"
STATUS_PENDING = "Approved - Pending Disbursal"
STATUS_REJECTED = "Rejected"
STATUS_WITHDRAWN = "Withdrawn"
APPROVED_STATUSES: tuple[str, ...] = (STATUS_DISBURSED, STATUS_CLOSED, STATUS_PENDING)
BOOKED_STATUSES: tuple[str, ...] = (STATUS_DISBURSED, STATUS_CLOSED)       # money actually lent
DECIDED_STATUSES: tuple[str, ...] = (*APPROVED_STATUSES, STATUS_REJECTED)  # credit decision taken

# ── Approved schema ────────────────────────────────────────────────────────────
RAW_COLUMNS: tuple[str, ...] = (
    "Loan_ID", "Customer_ID", "Application_Date", "City", "Age", "Employment_Type",
    "Annual_Income_INR", "Loan_Type", "Application_Channel", "Credit_Score", "Existing_EMI_INR",
    "Debt_to_Income_Ratio_Pct", "Requested_Loan_Amount_INR", "Approved_Loan_Amount_INR",
    "Interest_Rate_Pct", "Tenure_Months", "Loan_Status", "Risk_Band", "EMI_Amount_INR",
    "Outstanding_Balance_INR", "Days_Past_Due", "Repayment_Status",
)

# Columns computed in pandas by ``core.data.enrich``. They do not exist in SQL.
DERIVED_COLUMNS: frozenset[str] = frozenset({
    "ApplicationMonth", "ApplicationYear", "Quarter", "LoanStatusLabel",
    "IsApproved", "IsBooked", "IsActive", "IsClosed", "IsRejected", "IsWithdrawn", "IsPendingDisbursal",
    "IsDecided", "IsDelinquent", "IsPAR30", "IsStressed", "IsNPA", "IsHighRiskBand", "IsHighDTI",
    "ApprovalRatioPct", "AmountAtRiskINR", "PortfolioRiskScore", "CreditScoreBand", "IncomeBand",
    "AgeBand", "LoanSizeBand", "DPDBucket",
})

# Person-level identifiers. Answers that project these columns row by row are never
# written to the Q&A store (``QA.json``).
SENSITIVE_COLUMNS: frozenset[str] = frozenset({"Loan_ID", "Customer_ID"})

# Estimated USD per 1M tokens, used only for the session cost estimate in the UI.
LLM_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "openai/gpt-oss-20b": {"input": 0.075, "output": 0.30},
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
}


class Settings(BaseSettings):
    """Runtime configuration. Every field maps to an upper-case environment variable."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore",
        case_sensitive=False,
    )

    # Databricks
    databricks_server_hostname: str = ""
    databricks_http_path: str = ""
    databricks_access_token: SecretStr = SecretStr("")
    databricks_catalog: str = ""
    databricks_schema: str = ""
    databricks_table: str = "loan_applications"
    data_cache_ttl_seconds: int = Field(0, ge=0, description="0 = keep loaded data until refreshed")

    # Data source. "auto" = Databricks when its credentials are set, otherwise the local CSV.
    # The local CSV is loaded into an in-process SQL engine (core.local_sql) so the AI SQL
    # workflow, the dashboards and every export behave exactly as they do on Databricks.
    data_source: Literal["auto", "databricks", "local"] = "auto"
    local_data_path: Path = PROJECT_ROOT / "data" / "finance_loan_dataset_10000.csv"

    # LLM (Groq)
    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = "openai/gpt-oss-20b"
    llm_temperature: float = Field(0.0, ge=0.0, le=1.0)
    llm_seed: int | None = 7
    llm_timeout_seconds: float = Field(45.0, gt=0)
    llm_max_attempts: int = Field(3, ge=1, le=5)
    llm_retry_base_seconds: float = Field(1.0, ge=0)
    llm_response_format: Literal["json_object", "json_schema"] = "json_object"

    # Deterministic replay of LLM decisions (same prompt → same plan, SQL, narrative)
    llm_memo_enabled: bool = True
    llm_memo_path: Path = PROJECT_ROOT / "data" / "llm_memo.json"
    llm_memo_max_entries: int = Field(2000, ge=1)
    llm_memo_ttl_hours: float = Field(0.0, ge=0, description="0 = recorded decisions never expire")

    # Query guard rails
    max_row_query_limit: int = Field(200, ge=1)
    max_result_rows: int = Field(5000, ge=1)
    sql_cache_ttl_seconds: int = Field(300, ge=0)
    sql_cache_max_entries: int = Field(64, ge=0)
    prompt_max_values_per_field: int = Field(25, ge=1)

    # Analytics engine
    max_sub_questions: int = Field(5, ge=1, le=10)
    max_parallel_workers: int = Field(1, ge=1, le=8)
    enable_sql_repair: bool = True
    enable_response_validator: bool = True
    insight_llm_narrative: bool = True

    # Backend Q&A store (QA.json) — consulted before any LLM call
    qa_cache_enabled: bool = True
    qa_cache_path: Path = PROJECT_ROOT / "data" / "QA.json"
    qa_cache_max_entries: int = Field(500, ge=1)
    qa_cache_max_entry_kb: int = Field(768, ge=16)
    qa_cache_max_age_hours: float = Field(0.0, ge=0, description="0 = stored answers never expire")

    # Entity resolution — partial / alias / abbreviation / multi-name provider matching.
    # Runs before the AI workflow and only enriches grounding values; set
    # ENTITY_RESOLUTION_ENABLED=false to restore the previous behaviour exactly.
    entity_resolution_enabled: bool = True
    entity_resolution_column: str = "City"
    # Columns the resolver indexes. Only raw (SQL-queryable) text columns, so a resolved value can
    # always be used in a WHERE clause. Empty list = auto-detect every text column.
    entity_resolution_columns: list[str] = Field(default_factory=lambda: [
        "City", "Loan_Type", "Employment_Type", "Application_Channel", "Loan_Status", "Risk_Band",
        "Repayment_Status"])
    entity_resolution_fuzzy_cutoff: float = Field(88.0, ge=50, le=100,
                                                  description="typo tolerance; higher = stricter")
    entity_resolution_max_values: int = Field(25, ge=1, le=200,
                                              description="values listed per mention before LIKE is used")
    entity_aliases: dict[str, list[str] | str] = Field(
        default_factory=dict,
        description='JSON, e.g. {"BLR": "Bengaluru", "Bombay": "Mumbai"}')

    # Outlook drafts
    insight_mail_client: Literal["outlook_web", "desktop"] = "outlook_web"
    insight_mail_cc: str = ""

    # Login gate (components/login_page.py). Off unless LOGIN_ENABLED=true. LOGIN_USERS is a JSON object
    # of users with scrypt password hashes (create with scripts/hash_password.py), never plain passwords.
    login_enabled: bool = False
    login_idle_minutes: float = Field(30.0, ge=1)
    login_max_session_minutes: float = Field(480.0, ge=1)
    login_max_attempts: int = Field(5, ge=1, le=50)
    login_lockout_minutes: float = Field(15.0, ge=1)
    login_users: SecretStr = SecretStr("")
    # Self-service "Create account" on the login screen. Anyone who can open the app could otherwise create
    # an account, so it only appears when LOGIN_REGISTRATION_ENABLED=true AND LOGIN_REGISTRATION_CODE is set
    # (min. 8 characters); new users must enter that code. New accounts are saved to LOGIN_USERS in .env.
    login_registration_enabled: bool = False
    login_registration_code: SecretStr = SecretStr("")

    # Download PIN (components/export_gate.py). Everyone can view data; downloads need this PIN, entered once
    # per session and valid for EXPORT_UNLOCK_MINUTES. With no PIN set, downloads stay disabled (fail closed)
    # unless EXPORT_PIN_REQUIRED=false restores the old "anyone may download" behaviour.
    export_pin: SecretStr = SecretStr("")
    export_pin_required: bool = True
    export_unlock_minutes: float = Field(10.0, ge=1)

    log_level: str = "INFO"

    @field_validator("qa_cache_path", "llm_memo_path", "local_data_path")
    @classmethod
    def _anchor_relative_path(cls, v: Path) -> Path:
        """Relative paths are resolved against the project root, not the working directory."""
        return v if v.is_absolute() else PROJECT_ROOT / v

    # ── derived helpers ────────────────────────────────────────────────────────
    @property
    def fq_table(self) -> str:
        """Back-ticked, fully qualified name of the approved table."""
        parts = [p for p in (self.databricks_catalog, self.databricks_schema) if p]
        if self.databricks_catalog and not self.databricks_schema:
            parts = []  # a catalog without a schema is not addressable
        return ".".join(f"`{p}`" for p in [*parts, self.databricks_table])

    @property
    def databricks_configured(self) -> bool:
        return bool(self.databricks_server_hostname and self.databricks_http_path
                    and self.databricks_access_token.get_secret_value())

    @property
    def use_local_data(self) -> bool:
        """True when the app reads the local CSV instead of Databricks."""
        if self.data_source == "local":
            return True
        if self.data_source == "databricks":
            return False
        return not self.databricks_configured

    @property
    def llm_configured(self) -> bool:
        return bool(self.groq_api_key.get_secret_value())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings instance (restart the app after editing ``.env``)."""
    return Settings()