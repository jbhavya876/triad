-- Enable pgvector
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ── EPISODES (live store) ────────────────────────────────────────────────────
CREATE TABLE episodes (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    asset_id            TEXT NOT NULL,
    opened_at           TIMESTAMPTZ NOT NULL,
    closed_at           TIMESTAMPTZ NOT NULL,

    -- Regime labels (fast path guess + slow path correction)
    regime_at_entry     TEXT NOT NULL,     -- 'trending' | 'mean_reverting' | 'crisis' | 'unknown'
    regime_authoritative TEXT,             -- filled by slow path, NULL until set

    -- Signal context
    active_signals      TEXT[] NOT NULL,
    signal_snapshot     JSONB NOT NULL,
    feature_version     TEXT NOT NULL,     -- e.g. 'v1.0'

    -- KNN embedding (128-dim)
    context_vector      vector(128),

    -- Decision and outcome
    direction           TEXT NOT NULL,     -- 'long' | 'short' | 'flat'
    size_pct            REAL NOT NULL,
    confidence          REAL NOT NULL,
    outcome_pnl         REAL,
    outcome_duration_s  INTEGER,
    max_adverse_excursion REAL,

    -- Flags
    salience_flag       BOOLEAN NOT NULL DEFAULT FALSE,
    synthetic           BOOLEAN NOT NULL DEFAULT FALSE,
    stress_test_results JSONB,

    -- Lifecycle
    ttl_days            INTEGER,           -- NULL = permanent
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ANN index for KNN retrieval (only on real episodes)
CREATE INDEX ON episodes
    USING ivfflat (context_vector vector_l2_ops)
    WITH (lists = 100)
    WHERE synthetic = FALSE;

-- Time-based lookup
CREATE INDEX ON episodes (asset_id, closed_at DESC);
CREATE INDEX ON episodes (regime_at_entry, salience_flag);

-- ── CHAIN HEADS ──────────────────────────────────────────────────────────────
CREATE TABLE chain_heads (
    id              BIGSERIAL PRIMARY KEY,
    recorded_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    event_count     BIGINT NOT NULL,
    asset_id        TEXT NOT NULL,
    head_hash       BYTEA NOT NULL,        -- 32 bytes, SHA256
    anchor_tx       TEXT                   -- blockchain tx hash, NULL until anchored
);

CREATE INDEX ON chain_heads (asset_id, recorded_at DESC);

-- ── SIGNAL SCORES (signal marketplace) ──────────────────────────────────────
CREATE TABLE signal_scores (
    id              BIGSERIAL PRIMARY KEY,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    signal_class    TEXT NOT NULL,         -- 'microstructure' | 'crossasset' etc.
    feature_name    TEXT NOT NULL,         -- specific feature within class
    regime          TEXT NOT NULL,
    rolling_accuracy REAL NOT NULL,
    window_trend    REAL NOT NULL DEFAULT 0.0,
    current_weight  REAL NOT NULL DEFAULT 1.0,
    decay_warning   BOOLEAN NOT NULL DEFAULT FALSE,

    UNIQUE (signal_class, feature_name, regime)
);

-- ── MODEL METADATA ──────────────────────────────────────────────────────────
CREATE TABLE model_metadata (
    model_id        TEXT PRIMARY KEY,
    regime          TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'SHADOW',   -- 'SHADOW' | 'LIVE' | 'RETIRED'
    episodes_seen   INTEGER NOT NULL DEFAULT 0,
    rolling_accuracy REAL,
    max_drawdown    REAL,
    stability_score REAL,
    shadow_pnl      REAL,
    last_promoted_at TIMESTAMPTZ,
    last_retrained_at TIMESTAMPTZ,
    feature_version TEXT NOT NULL,
    onnx_path       TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ── SANDBOX SCHEMA (black swan sim, physically isolated) ────────────────────
CREATE SCHEMA sandbox;

CREATE TABLE sandbox.episodes (
    LIKE episodes INCLUDING ALL
);

-- Override: all sandbox episodes are synthetic by definition
ALTER TABLE sandbox.episodes
    ADD CONSTRAINT sandbox_synthetic_only CHECK (synthetic = TRUE);