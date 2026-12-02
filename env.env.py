# ══════════════════════════════════════════════════════════════════════════════
# DataTalk.AI — Loan Portfolio (Finance) edition
# ══════════════════════════════════════════════════════════════════════════════

# ── Data source (NEW) ──────────────────────────────────────────────────────────
# auto       = Databricks when the 3 credentials below are filled, otherwise the local CSV
# local      = always use the CSV in data/ (in-process SQL engine)
# databricks = always use Databricks
DATA_SOURCE=auto
LOCAL_DATA_PATH=data/finance_loan_dataset_10000.csv

# ── Databricks (optional) ──────────────────────────────────────────────────────
# Upload finance_loan_dataset_10000.csv as table my_catalog.default.loan_applications
DATABRICKS_SERVER_HOSTNAME="dbc-42941b77-0ac9.cloud.databricks.com" 
DATABRICKS_HTTP_PATH="/sql/1.0/warehouses/cb926af07c79073a"
DATABRICKS_ACCESS_TOKEN="dapi51764e7ef3141c75ad50a38948da6149"
DATABRICKS_CATALOG="my_catalog" 
DATABRICKS_SCHEMA="default"
DATABRICKS_TABLE="finance_loan_dataset"

# 0 = keep loaded table until "Refresh data"; otherwise seconds
DATA_CACHE_TTL_SECONDS=0

GROQ_API_KEY=
GROQ_MODEL=openai/gpt-oss-20b
LLM_TEMPERATURE=0
LLM_SEED=7
LLM_TIMEOUT_SECONDS=45
LLM_MAX_ATTEMPTS=3
LLM_RETRY_BASE_SECONDS=1.0
# json_object (default, widest model support) or json_schema
LLM_RESPONSE_FORMAT=json_object

# ── Query guard rails ──────────────────────────────────────────────────────────
MAX_ROW_QUERY_LIMIT=200
MAX_RESULT_ROWS=5000
SQL_CACHE_TTL_SECONDS=300
SQL_CACHE_MAX_ENTRIES=64
PROMPT_MAX_VALUES_PER_FIELD=25

# ── Entity matching (city names typed in questions) ────────────────────────────
ENTITY_RESOLUTION_COLUMN=City

# ── Analytics engine ───────────────────────────────────────────────────────────
MAX_SUB_QUESTIONS=5
MAX_PARALLEL_WORKERS=1
ENABLE_SQL_REPAIR=true
ENABLE_RESPONSE_VALIDATOR=true
INSIGHT_LLM_NARRATIVE=true

# ── Persistent question-answer cache ───────────────────────────────────────────
# Complete chatbot answers (new file names, so appeals answers are never mixed in)
QA_CACHE_ENABLED=true
QA_CACHE_PATH=data/QA_finance.json
QA_CACHE_MAX_ENTRIES=500
QA_CACHE_MAX_ENTRY_KB=768
QA_CACHE_MAX_AGE_HOURS=24

# Individual LLM decisions
LLM_MEMO_ENABLED=true
LLM_MEMO_PATH=data/llm_memo_finance.json
LLM_MEMO_MAX_ENTRIES=2000
LLM_MEMO_TTL_HOURS=0

# ── Outlook drafts ─────────────────────────────────────────────────────────────
INSIGHT_MAIL_CLIENT=outlook_web
INSIGHT_MAIL_CC=

LOG_LEVEL=INFO

LOGIN_ENABLED=true

LOGIN_REGISTRATION_ENABLED=true
LOGIN_REGISTRATION_CODE=dev-mustafa

EXPORT_PIN=dev-mustafa
EXPORT_UNLOCK_MINUTES=10

LOGIN_USERS='{"gulam_77":{"name":"Gulam Mustafa","password_hash":"scrypt$32768$8$1$Zpufm46KSZIi7vRbXsUPKA==$q1pnjgHArkqzd0q70hDayefI/rojjYuYdZlVa6hfnqc="},"gulam":{"name":"Gulam Mustafa","password_hash":"scrypt$32768$8$1$gv0ug3Qnwp4Yk3P4y4S3cw==$mEPZHf/GqlCN6qPlKr4YFfOe65eUvc8K1fdAd5ugjyg="},"admin":{"name":"Admin","password_hash":"scrypt$32768$8$1$UY3UCPfJaRMOIVKPCIJUUg==$vTC8bdVPkW5c14vDbD8bSzGgnnKH31vCpQGbBTWlp2c="},"mustafa":{"name":"gulam_77","password_hash":"scrypt$32768$8$1$TSN8IFwBnNYPOf8VLXdYIg==$u6dSw8oVeMQXjAo6fB4GoGZMiBrOBURJtekpINj/6NU="},"gulam248987":{"name":"Gulam Mustafa","password_hash":"scrypt$32768$8$1$rkY5KP0yhzG2zFS31NkknA==$QKtMudFoxNQEZw8nk73fZVoupkjXFgIf8JfsL0/nXs4="}}'




