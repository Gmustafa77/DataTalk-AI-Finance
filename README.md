# DataTalk.AI — Loan Portfolio (Finance) Edition

Same application, architecture, UI and features as the Healthcare Appeals version, migrated to the
loan-applications dataset (`data/finance_loan_dataset_10000.csv`, 10,000 rows, 22 columns).

## Run (Windows)
```
copy .env.example .env        (add GROQ_API_KEY for the AI chat; Databricks is optional)
uv sync
uv run streamlit run app.py
```
Without Databricks credentials the app uses the bundled CSV through an in-process SQL engine
(`core/local_sql.py`), so the chatbot, SQL generation, dashboards and exports all work locally.
For Databricks: load the CSV as table `loan_applications` and set the DATABRICKS_* variables.

## Finance metrics (all computed from dataset columns)
| Metric | Definition |
|---|---|
| Approval rate | (Disbursed + Closed + Approved-Pending) ÷ (those + Rejected) |
| Disbursed / Outstanding | Σ approved amount / Σ outstanding of booked loans (Disbursed + Closed) |
| 30+ DPD (PAR30) rate | Booked loans with Days_Past_Due > 30 ÷ booked loans |
| NPA rate | Booked loans with Days_Past_Due > 90 ÷ booked loans |
| Avg credit score / interest / DTI | Means of the source columns |
| Portfolio risk score | 0–1 composite of PAR30, NPA, any DPD, High/Very High risk band, DTI > 40% |

Thresholds live in `core/settings.py` (DELINQUENCY_DPD, STRESS_DPD, NPA_DPD, HIGH_DTI_PCT).

## What changed
- `core/settings.py`, `core/data.py` — new schema, derived columns, KPIs, INR formatting, local data source
- `core/local_sql.py` (new) — Spark-SQL → SQLite engine for local mode
- `prompts.py` + all agents — finance schema notes, certified metric dictionary, finance wording
- `core/fast_paths.py`, `anomaly_detection.py` — finance quick actions and 7 credit-risk detectors
- Dashboards (Deep Dive, Intelligence, Risk & Findings, Data Explorer, Documentation), AI Assistant
  quick actions / examples, login page, emails, header — finance KPIs, filters, charts and labels
- `PROMPT_VERSION` bumped: old QA.json / llm_memo entries are not reused

## Tests
`python -m pytest tests -q` — end-to-end AI pipeline with a scripted LLM (planner → SQL → validation →
execution → charts → insight → synthesis) and result checks against pandas.
