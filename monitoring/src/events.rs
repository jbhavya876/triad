//! # Events Module
//!
//! Defines the canonical data contracts (event types, enums, and structs) shared
//! between the `monitoring` (Witness Node) and `fast-path` (Execution Engine) crates.
//!
//! Every message flowing through NATS is serialized/deserialized using these types,
//! ensuring a single source of truth for the data schema across the entire system.

use serde::{Deserialize, Serialize};
use uuid::Uuid;
use sha2::{Sha256, Digest};

/// Number of dimensions in the signal vector carried by each [`ObservationEvent`].
/// Sized to 32 to leave headroom for future signal classes beyond the 4 currently active.
pub const SIGNAL_DIMS: usize = 32;

/// Semantic version tag embedded in every event so that consumers can reject
/// stale events produced by an older schema of the monitoring node.
pub const FEATURE_VERSION: &str = "v1.0";

// ─────────────────────────────────────────────────────────────
//  Enumerations
// ─────────────────────────────────────────────────────────────

/// Categorizes the *source* of a signal within an [`ObservationEvent`].
///
/// Each class maps to a distinct data pipeline (e.g., `Microstructure` comes from
/// live order-book feeds, `OnChain` from blockchain mempool monitoring).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalClass {
    /// Level-2 order book microstructure: spread, imbalance, VPIN, spoofing score.
    Microstructure,
    /// Cross-asset correlation signals (e.g., BTC vs ETH correlation breaks).
    CrossAsset,
    /// Social and news sentiment signals.
    Sentiment,
    /// On-chain data: mempool congestion, whale wallet movements.
    OnChain,
    /// Internal system health signals reported by the engine itself.
    SelfHealth,
}

/// The market regime inferred (or hypothesised) at the time of an observation.
///
/// The fast-path classifier produces a *hint* in real-time; the slow-path authoritative
/// regime is later written back to Postgres (`regime_authoritative` column).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegimeTag {
    /// Persistent directional price movement; momentum strategies favoured.
    Trending,
    /// Price oscillates around a stable mean; reversion strategies favoured.
    MeanReverting,
    /// Extreme volatility / tail event; risk reduction is priority.
    Crisis,
    /// Classifier confidence below threshold — no actionable regime signal.
    Unknown,
}

/// Operational status of any external API dependency.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiStatus {
    /// All endpoints responding within SLA.
    Ok,
    /// Partial outage or elevated latency; system continues but with reduced data quality.
    Degraded,
    /// API is unreachable; downstream logic should halt or fall back to stale data.
    Down,
}

// ─────────────────────────────────────────────────────────────
//  Structs
// ─────────────────────────────────────────────────────────────

/// A lightweight snapshot of system health metrics embedded in every [`ObservationEvent`].
///
/// Allows the slow-path consumer to flag episodes that were entered during
/// degraded conditions — useful for training data quality filtering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthSnapshot {
    /// 99th-percentile round-trip latency to the exchange WebSocket, in milliseconds.
    pub latency_p99_ms: f32,
    /// Estimated slippage on the most recent fill, in basis points.
    pub slippage_bps: f32,
    /// Operational status of the primary market data API.
    pub api_status: ApiStatus,
    /// Number of unacknowledged messages backed up in the NATS JetStream consumer.
    pub queue_consumer_lag: u64,
}

/// The core market intelligence packet published to NATS on every order-book tick.
///
/// The monitoring (Witness) node computes this struct and publishes it to the subject
/// `observations.microstructure.<asset_id>`. The fast-path engine subscribes and reacts.
///
/// # Commitment Hash Chain
/// Each event carries `prev_hash` (the hash of the previous event) and
/// `commitment_hash` (H_n = SHA256(H_{n-1} || current_event_fields)).
/// This creates a tamper-evident, append-only log anchored by [`ObservationEvent::compute_hash`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservationEvent {
    /// Globally unique identifier for this event (UUID v4).
    pub id: Uuid,
    /// Wall-clock time in nanoseconds since UNIX epoch when the event was created.
    pub timestamp_ns: u64,
    /// Market pair identifier, e.g. `"BTC-USD"`.
    pub asset_id: String,
    /// Which intelligence pipeline produced this event.
    pub signal_class: SignalClass,
    /// Fast-path regime classifier's best guess at current market conditions.
    pub regime_hint: RegimeTag,
    /// Classifier confidence score in [0, 1]. Values below the model's `unknown_threshold`
    /// result in `RegimeTag::Unknown`.
    pub confidence: f32,
    /// Dense feature vector of length [`SIGNAL_DIMS`].
    /// Active indices: [0]=spread, [1]=imbalance, [2]=spoofing_score, [3]=VPIN.
    pub signal_vector: Vec<f64>,
    /// Arbitrary key-value payload for additional price data.
    /// Current keys: `"best_bid"`, `"best_ask"`.
    pub payload: std::collections::HashMap<String, f64>,
    /// System health metrics at the moment of event creation.
    pub system_health: HealthSnapshot,
    /// Schema version tag to allow consumers to reject stale-format events.
    pub feature_version: String,
    /// SHA256 hash of the *previous* event, enabling hash chain verification.
    pub prev_hash: [u8; 32],
    /// SHA256 hash of this event's key fields, chained onto `prev_hash`.
    pub commitment_hash: [u8; 32],
}

/// A complete record of a single round-trip trade, produced by the fast-path
/// execution engine when a position is closed.
///
/// Published to `episodes.closed.<asset_id>` and consumed by the slow-path
/// `episode_store.py` worker, which archives it to Postgres for later KNN retrieval.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClosedEpisode {
    /// UUID matching the [`ActiveTrade`] ID generated at entry.
    pub id: Uuid,
    /// Market pair identifier, e.g. `"BTC-USD"`.
    pub asset_id: String,
    /// Nanosecond timestamp when the trade was opened.
    pub opened_at_ns: u64,
    /// Nanosecond timestamp when the trade was closed.
    pub closed_at_ns: u64,
    /// Trade direction: `"long"` (bought at ask) or `"short"` (sold at bid).
    pub direction: String,
    /// Fill price at entry.
    pub entry_price: f64,
    /// Fill price at exit (mid-price used for paper trading).
    pub exit_price: f64,
    /// Net profit/loss in USD for the position (positive = profit).
    pub realized_pnl: f64,
    /// Maximum unrealized loss observed while the trade was open (always ≤ 0).
    /// Used to calculate Maximum Adverse Excursion (MAE) for risk analytics.
    pub max_adverse_excursion: f64,
    /// The exact [`ObservationEvent`] that triggered the entry decision.
    /// Stored verbatim so the slow-path can reconstruct the full market context.
    pub entry_observation: ObservationEvent,
}

impl ObservationEvent {
    /// Computes the SHA-256 commitment hash for this event, chained onto `prev_hash`.
    ///
    /// The hash covers the previous hash plus a deterministic subset of the event's fields
    /// (`id`, `timestamp_ns`, `asset_id`, `confidence`, and the full `signal_vector`).
    /// This produces an append-only, tamper-evident chain where any mutation of a past
    /// event invalidates all subsequent hashes.
    ///
    /// # Arguments
    /// * `prev_hash` — The commitment hash of the immediately preceding event (or `[0u8; 32]` for genesis).
    /// * `event` — The current event whose fields are hashed.
    ///
    /// # Returns
    /// A 32-byte raw SHA-256 digest.
    pub fn compute_hash(prev_hash: &[u8; 32], event: &ObservationEvent) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(prev_hash);
        hasher.update(event.id.as_bytes());
        hasher.update(event.timestamp_ns.to_le_bytes());
        hasher.update(event.asset_id.as_bytes());
        // Hash the IEEE-754 bit representation of confidence to avoid floating-point ambiguity
        hasher.update([event.confidence.to_bits().to_le_bytes()[0]]);
        
        // Hash every element of the signal vector as little-endian IEEE-754 bits
        for f in &event.signal_vector {
            hasher.update(f.to_bits().to_le_bytes()); 
        }
        
        hasher.finalize().into()
    }
}