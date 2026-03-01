# FraudGuard — Build Plan

> Real-time transaction fraud detection and explainability engine.
> **Status:** Scaffold only — no implementation code yet.

---

## Architecture overview

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│  Simulator  │────▶│   Redpanda   │────▶│  Consumer   │────▶│   DuckDB     │
│ (ingestion) │     │   (Kafka)    │     │ (ingestion) │     │  (raw layer) │
└─────────────┘     └──────────────┘     └─────────────┘     └──────┬───────┘
                                                                    │
                                                                    ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│  Streamlit  │◀────│   FastAPI    │◀────│  XGBoost +  │◀────│  dbt models  │
│ (dashboard) │     │  (api/)      │     │    SHAP     │     │ (dbt_fraud/) │
└─────────────┘     └──────┬───────┘     └─────────────┘     └──────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │ Claude API   │
                    │ (NL explain) │
                    └──────────────┘
```

---

## Repository structure

```
fraudguard/
├── README.md
├── PLAN.md                          ← this file
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .gitignore
│
├── ingestion/                       # Data simulation + streaming ingestion
│   ├── __init__.py
│   ├── config/
│   │   └── settings.py              # Pydantic settings (Kafka, DuckDB)
│   ├── simulator/
│   │   ├── __init__.py
│   │   ├── generator.py             # Synthetic transaction generator
│   │   ├── schemas.py               # Transaction event Pydantic models
│   │   └── cli.py                   # CLI entry: fraud-simulate
│   └── kafka/
│       ├── __init__.py
│       ├── producer.py              # Publish raw transactions
│       └── consumer.py              # Consume → persist to DuckDB
│
├── dbt_fraud/                       # dbt feature engineering project
│   ├── dbt_project.yml
│   ├── profiles.yml.example
│   ├── packages.yml
│   ├── models/
│   │   ├── staging/
│   │   │   └── stg_transactions.sql
│   │   ├── intermediate/
│   │   │   └── int_transaction_features.sql
│   │   └── marts/
│   │       └── mart_fraud_training_features.sql
│   ├── macros/
│   │   └── .gitkeep
│   └── seeds/
│       └── .gitkeep
│
├── ml/                              # Model training & explainability utilities
│   ├── __init__.py
│   ├── config/
│   │   └── training_config.yaml
│   ├── features/
│   │   └── __init__.py              # Feature column registry
│   ├── training/
│   │   ├── __init__.py
│   │   ├── pipeline.py              # Train / evaluate XGBoost
│   │   └── cli.py                   # CLI entry: fraud-train
│   ├── explain/
│   │   ├── __init__.py
│   │   └── shap_utils.py            # TreeExplainer wrapper
│   └── artifacts/
│       └── .gitkeep                 # model.json, metrics, SHAP background
│
├── api/                             # FastAPI scoring + explainability service
│   ├── __init__.py
│   ├── main.py                      # App factory + lifespan
│   ├── config/
│   │   └── settings.py
│   ├── routers/
│   │   ├── health.py
│   │   ├── score.py                 # POST /score
│   │   └── explain.py               # POST /explain (SHAP + Claude)
│   ├── services/
│   │   ├── model_loader.py
│   │   ├── scorer.py
│   │   └── claude_explainer.py
│   └── schemas/
│       └── requests.py
│
├── dashboard/                       # Streamlit analyst dashboard
│   ├── __init__.py
│   ├── app.py                       # Main Streamlit entry
│   ├── config.py
│   └── pages/
│       ├── 1_live_feed.py
│       ├── 2_transaction_detail.py
│       └── 3_model_metrics.py
│
├── tests/
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_simulator.py
│   │   ├── test_scorer.py
│   │   └── test_shap_utils.py
│   └── integration/
│       ├── test_api_score.py
│       └── test_kafka_pipeline.py
│
├── infra/
│   ├── docker-compose.yml           # Redpanda + optional services
│   ├── redpanda/
│   │   └── redpanda.yaml
│   ├── docker/
│   │   └── Dockerfile.api           # (Phase 6+) containerized API
│   └── monitoring/
│       ├── prometheus.yml
│       └── grafana/
│           └── dashboards/
│               └── .gitkeep
│
└── data/                            # Local dev data (gitignored)
    ├── raw/
    ├── processed/
    └── duckdb/
        └── .gitkeep
```

---

## Dependency matrix

| Package | Version | Role |
|---------|---------|------|
| Python | **3.11.x** (supports 3.12) | Runtime |
| fastapi | 0.115.6 | REST API |
| uvicorn | 0.34.0 | ASGI server |
| pydantic | 2.10.4 | Schema validation |
| pydantic-settings | 2.7.0 | Env-based config |
| streamlit | 1.41.1 | Analyst dashboard |
| xgboost | 2.1.3 | Fraud classifier |
| shap | 0.46.0 | Feature attributions |
| scikit-learn | 1.6.0 | Metrics, splits, preprocessing |
| pandas | 2.2.3 | Tabular data |
| numpy | 2.2.1 | Numerics |
| duckdb | 1.1.3 | Local OLAP storage |
| dbt-core | 1.9.0 | SQL transformations |
| dbt-duckdb | 1.9.1 | dbt ↔ DuckDB adapter |
| confluent-kafka | 2.6.1 | Kafka/Redpanda client |
| anthropic | 0.42.0 | Claude NL explanations |
| httpx | 0.28.1 | Async HTTP (dashboard → API) |
| python-dotenv | 1.0.1 | Env loading |
| joblib | 1.4.2 | Model serialization helpers |
| pytest | 8.3.4 | Testing |
| ruff | 0.8.4 | Linting |
| mypy | 1.14.1 | Type checking |

---

## Build phases

### Phase 0 — Scaffold (current)

**Goal:** Repo structure, dependency pins, config templates, this plan.

**Deliverables:**
- [x] Folder tree + `.gitkeep` placeholders
- [x] `pyproject.toml`, `requirements.txt`, `.env.example`
- [x] `PLAN.md`
- [x] dbt project skeleton (`dbt_project.yml`, model stubs)
- [x] `docker-compose.yml` for Redpanda

**Exit criteria:** `pip install -e ".[dev]"` succeeds; dbt parses; Redpanda starts via Docker.

---

### Phase 1 — Data simulation

**Goal:** Generate realistic synthetic transaction streams with controllable fraud rate.

**Tasks:**
1. Define `TransactionEvent` schema (amount, merchant, geo, device, timestamp, `is_fraud` label for training).
2. Build generator with fraud patterns: velocity spikes, geo anomalies, round amounts, high-risk MCCs.
3. CLI: `fraud-simulate --rate 10 --fraud-rate 0.02 --output kafka|file`
4. Seed DuckDB with a static batch for offline dbt/ML dev.

**Key files:** `ingestion/simulator/generator.py`, `schemas.py`, `cli.py`

**Exit criteria:** Simulator emits valid JSON events at configurable TPS; batch export loads into DuckDB.

---

### Phase 2 — Streaming ingestion

**Goal:** Redpanda topic → consumer → DuckDB raw table, near-real-time.

**Tasks:**
1. Docker Compose: Redpanda single-node + topic auto-create.
2. Producer wraps simulator output → `transactions.raw` topic.
3. Consumer: deserialize, validate, INSERT into `raw.transactions` in DuckDB.
4. Idempotency via `transaction_id` primary key; dead-letter on schema failure.

**Key files:** `ingestion/kafka/producer.py`, `consumer.py`, `infra/docker-compose.yml`

**Exit criteria:** End-to-end latency < 2s at 50 TPS; raw table row count matches produced events.

---

### Phase 3 — dbt feature engineering

**Goal:** Transform raw transactions into ML-ready feature tables.

**Tasks:**
1. Configure `dbt-duckdb` profile pointing at `data/duckdb/fraud.db`.
2. **Staging:** clean types, dedupe, parse timestamps.
3. **Intermediate:** rolling velocity (1h/24h txn count & amount), geo distance from home, merchant risk score.
4. **Mart:** `mart_fraud_training_features` — one row per transaction with label + feature vector columns.
5. Add dbt tests: `unique`, `not_null` on keys; accepted values on categorical fields.

**Key files:** `dbt_fraud/models/**/*.sql`, `dbt_project.yml`

**Exit criteria:** `dbt run && dbt test` passes; mart table has expected feature columns documented in `ml/features/`.

---

### Phase 4 — Model training

**Goal:** Train, evaluate, and persist an XGBoost fraud classifier.

**Tasks:**
1. Load features from DuckDB mart via dbt ref or direct query.
2. Time-based train/val/test split (no leakage).
3. Handle class imbalance (`scale_pos_weight` or SMOTE — prefer scale_pos_weight first).
4. Track metrics: PR-AUC (primary), ROC-AUC, precision@k, recall@threshold.
5. Save model to `ml/artifacts/xgb_fraud_model.json`; export SHAP background sample.
6. CLI: `fraud-train --config ml/config/training_config.yaml`

**Key files:** `ml/training/pipeline.py`, `ml/config/training_config.yaml`

**Exit criteria:** Val PR-AUC ≥ 0.85 on synthetic data; model artifact + metrics JSON committed (or documented path).

---

### Phase 5 — FastAPI scoring service

**Goal:** Real-time inference API consumed by dashboard and optionally Kafka scoring consumer.

**Tasks:**
1. Load XGBoost model at startup (lifespan hook).
2. `POST /score` — accept transaction payload, compute/on-demand features or lookup precomputed, return `{score, is_fraud, threshold}`.
3. `GET /health`, `GET /metrics` (Prometheus-compatible stub).
4. Optional: scoring consumer reads `transactions.raw`, publishes to `transactions.scored`.

**Key files:** `api/main.py`, `api/routers/score.py`, `api/services/scorer.py`

**Exit criteria:** `/score` p99 latency < 100ms locally; OpenAPI docs at `/docs`.

---

### Phase 6 — Claude-based explainability layer

**Goal:** Turn SHAP values into analyst-readable fraud explanations.

**Tasks:**
1. `TreeExplainer` on scored transaction → top-k feature attributions.
2. `POST /explain` — runs SHAP, formats structured prompt, calls Claude API.
3. Prompt template: transaction summary + SHAP table → concise explanation + recommended action.
4. Cache explanations by `transaction_id` (in-memory or DuckDB) to avoid duplicate API calls.
5. Graceful fallback when API key missing: return SHAP-only JSON.

**Key files:** `api/services/claude_explainer.py`, `ml/explain/shap_utils.py`, `api/routers/explain.py`

**Exit criteria:** Explanation references top SHAP features accurately; latency logged; cost per call estimated.

---

### Phase 7 — Streamlit analyst dashboard

**Goal:** Live fraud monitoring UI for portfolio demos.

**Tasks:**
1. **Live feed page:** poll/subscribe to scored transactions; color-code by risk.
2. **Transaction detail:** score gauge, SHAP bar chart, Claude explanation text.
3. **Model metrics:** load training metrics JSON; PR curve, confusion matrix.
4. Configure via `DASHBOARD_API_BASE_URL`.

**Key files:** `dashboard/app.py`, `dashboard/pages/*.py`

**Exit criteria:** Dashboard renders live data from API; explanation page works end-to-end.

---

### Phase 8 — Monitoring & hardening

**Goal:** Observability, CI, and production-readiness polish for portfolio presentation.

**Tasks:**
1. Structured logging (JSON) across ingestion, API, consumer.
2. Prometheus metrics: score latency, fraud rate, consumer lag, Claude API errors.
3. Grafana dashboard JSON in `infra/monitoring/`.
4. GitHub Actions: lint (ruff), type-check (mypy), pytest.
5. README demo script: `./scripts/demo.sh` — spin up stack, simulate, train, serve, open dashboard.

**Key files:** `infra/monitoring/`, `.github/workflows/ci.yml`

**Exit criteria:** CI green; Grafana shows live metrics during demo; README documents full walkthrough.

---

## Phase dependency graph

```
Phase 0 (Scaffold)
    │
    ▼
Phase 1 (Simulation) ──► Phase 2 (Streaming) ──► Phase 3 (dbt)
                                                      │
                                                      ▼
                                               Phase 4 (Training)
                                                      │
                                                      ▼
                                               Phase 5 (FastAPI)
                                                      │
                                    ┌─────────────────┴─────────────────┐
                                    ▼                                   ▼
                             Phase 6 (Claude)                   Phase 7 (Streamlit)
                                    │                                   │
                                    └─────────────────┬─────────────────┘
                                                      ▼
                                               Phase 8 (Monitoring)
```

Phases 6 and 7 can run in parallel once Phase 5 is complete.

---

## Design decisions (locked for v1)

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Message broker | Redpanda | Kafka-compatible, single-binary Docker, no Zookeeper |
| Dev database | DuckDB | Zero-ops local OLAP; dbt-duckdb adapter is mature |
| Feature store | dbt marts in DuckDB | Keeps stack simple; no Feast/Redis for v1 |
| Model format | XGBoost JSON | Portable, no pickle security concerns |
| Explainability | SHAP TreeExplainer + Claude | SHAP for fidelity; Claude for analyst UX |
| Feature serving | On-demand in API | Acceptable for portfolio scale; precompute later if needed |
| Python version | 3.11.x | Best ML wheel compatibility |

---

## Open questions (defer to implementation)

1. **Real-time features:** Compute velocity in API vs. materialized dbt incremental model?
2. **Kafka exactly-once:** At-least-once + idempotent DuckDB upsert is sufficient for v1?
3. **Claude model:** Default `claude-sonnet-4-20250514` — swap via env var.
4. **Authentication:** None for v1 demo; add API key middleware in Phase 8 if needed.

---

## Next step

Proceed to **Phase 1 — Data simulation** unless you want to adjust structure, versions, or phase ordering first.
