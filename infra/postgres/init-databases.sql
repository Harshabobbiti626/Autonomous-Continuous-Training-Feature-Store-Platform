-- Bootstrap isolated databases for Feast SQL Registry, MLflow, Policy Guard State, and Warehouse Mirror
CREATE DATABASE feast_registry;
CREATE DATABASE mlflow;
CREATE DATABASE mlops_state;
CREATE DATABASE offline_warehouse;

\connect mlops_state;

CREATE TABLE IF NOT EXISTS drift_window_state (
    model_name TEXT PRIMARY KEY,
    consecutive_drift_count INTEGER NOT NULL DEFAULT 0,
    last_alert_id TEXT,
    last_drift_at TIMESTAMPTZ,
    last_retrain_triggered_at TIMESTAMPTZ,
    last_labeled_cutoff_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS retraining_runs (
    run_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    trigger_alert_id TEXT NOT NULL,
    trigger_reason TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('RUNNING', 'COMPLETED_PROMOTED', 'COMPLETED_REJECTED', 'FAILED')),
    execution_profile TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    lease_expires_at TIMESTAMPTZ NOT NULL,
    new_model_version TEXT,
    details JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_retraining_runs_model_status
    ON retraining_runs (model_name, status);

CREATE TABLE IF NOT EXISTS audit_events (
    event_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    alert_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    run_id TEXT,
    reason TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

\connect offline_warehouse;

CREATE TABLE IF NOT EXISTS customer_risk_features (
    customer_id VARCHAR(64) NOT NULL,
    event_timestamp TIMESTAMPTZ NOT NULL,
    created_timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    tx_count_7d INTEGER NOT NULL,
    tx_amount_sum_30d DOUBLE PRECISION NOT NULL,
    avg_tx_amount_30d DOUBLE PRECISION NOT NULL,
    credit_utilization_ratio DOUBLE PRECISION NOT NULL,
    days_since_last_delinquency INTEGER NOT NULL,
    debt_to_income_ratio DOUBLE PRECISION NOT NULL,
    account_tier VARCHAR(32) NOT NULL,
    requested_loan_amount DOUBLE PRECISION NOT NULL,
    is_default INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_customer_risk_features_ts
    ON customer_risk_features (customer_id, event_timestamp DESC);

