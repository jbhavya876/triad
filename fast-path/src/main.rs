//! # Fast-Path Execution Engine
//!
//! The **Fast-Path** is the real-time decision and paper trading engine of Triad.
//! It subscribes to the `observations.microstructure.BTC-USD` NATS subject and, on
//! every observation tick (~10 ms cadence), decides whether to open, hold, or close
//! a paper trade position.
//!
//! ## Decision Pipeline (per tick)
//! ```text
//! ObservationEvent (NATS)
//!     │
//!     ├─ [1] Hot-reload check  ──► ModelLoader (every 5s)
//!     │
//!     ├─ [2] Active trade?
//!     │       YES → PnL check → exit if TP/SL hit → publish ClosedEpisode
//!     │       NO  → [3] Entry evaluation
//!     │               ├─ KNN memory lookup (MemoryBank)
//!     │               └─ ONNX neural net inference (OnnxBrain)
//!     │                       → predicted_direction ∈ {long, short, flat}
//!     │                       → open position if not flat
//!     │
//!     └─ [4] Heartbeat log (every 1000 events)
//! ```
//!
//! ## Risk Rules (paper trading)
//! * **Take Profit**: close when unrealized PnL > $20
//! * **Stop Loss**: close when unrealized PnL < -$10
//! * Closed trades are published to `episodes.closed.BTC-USD` for archival by the slow path.
mod risk_engine;
use risk_engine::{RiskEngine, SafetyTier};
mod onnx_engine;
use onnx_engine::OnnxBrain;
mod memory;
use memory::MemoryBank;
mod model_loader;
mod classifier;

use anyhow::Result;
use futures_util::StreamExt;
use model_loader::ModelLoader;
use monitoring::events::{ClosedEpisode, ObservationEvent};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tracing::{info, warn};

// ─────────────────────────────────────────────────────────────
//  Execution Engine State
// ─────────────────────────────────────────────────────────────

/// Simulated trading portfolio for paper execution.
///
/// Tracks the available USD balance and any currently open position.
/// In live trading, this would be replaced by an exchange order management system (OMS).
struct PaperPortfolio {
    /// Current USD cash balance (starts at $100,000).
    pub usd_balance: f64,
    /// The active open trade, if any. `None` means the engine is flat (no position).
    pub active_trade: Option<ActiveTrade>,
}

/// Represents a single open paper trade position.
struct ActiveTrade {
    /// Globally unique ID for this trade (matched in the [`ClosedEpisode`] when closed).
    pub id: uuid::Uuid,
    /// Direction of the trade: `"long"` or `"short"`.
    pub direction: String,
    /// Mid-price (or best ask/bid) at the time of entry in USD.
    pub entry_price: f64,
    /// Position size in BTC (fixed at 1.0 BTC for paper trading).
    pub size_btc: f64,
    /// Nanosecond timestamp when this trade was opened.
    pub opened_at_ns: u64,
    /// Maximum Adverse Excursion (MAE): tracks the worst unrealized PnL seen while open.
    /// Always ≤ 0.0; a larger negative magnitude means a deeper drawdown.
    pub max_drawdown: f64,
    /// The exact [`ObservationEvent`] that triggered this trade entry.
    /// Serialized into the [`ClosedEpisode`] for slow-path learning.
    pub entry_context: ObservationEvent,
}

impl PaperPortfolio {
    /// Constructs a new portfolio with the given starting USD capital.
    pub fn new(starting_capital: f64) -> Self {
        Self {
            usd_balance: starting_capital,
            active_trade: None,
        }
    }
}

// ─────────────────────────────────────────────────────────────
//  Main Entry Point
// ─────────────────────────────────────────────────────────────

/// Entry point for the Fast-Path Execution Engine.
///
/// Initialises all subsystems (NATS, ModelLoader, MemoryBank, OnnxBrain) and then
/// enters the main event loop, processing one [`ObservationEvent`] per iteration.
#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();

    // Connect to the local NATS cluster and subscribe to the microstructure feed
    let nats = async_nats::connect("nats://localhost:4222").await?;
    let mut messages = nats.subscribe("observations.microstructure.BTC-USD").await?;

    info!("Fast Path Paper Execution Engine Live. Capital: $100,000");

    let mut portfolio = PaperPortfolio::new(100_000.0);
    let mut event_count = 0;

    // ── Model Path Resolution ──────────────────────────────────────────────────
    // CARGO_MANIFEST_DIR points to fast-path/; climb one level to reach workspace root.
    // This ensures the paths are correct regardless of the working directory at runtime.
    let workspace_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf();
    let regime_model_path = workspace_root.join("infra/models/regime_fast_v1.bin");
    let onnx_model_path   = workspace_root.join("infra/models/onnx/decision_brain.onnx");

    // ── Subsystem Initialization ───────────────────────────────────────────────

    // ModelLoader: watches the regime classifier binary and hot-reloads it when updated
    let mut loader = ModelLoader::new(&regime_model_path);
    loader.check_and_reload(); // Perform the initial load at startup
    let mut last_reload_check = Instant::now();

    // MemoryBank: spawns a background task that periodically rebuilds the HNSW index
    // from Postgres, giving the engine access to historical episode win-rate context
    let memory_bank = MemoryBank::new("postgres://triad:triad@localhost:5435/triad".to_string());

    // OnnxBrain: loads the ONNX decision model into memory for sub-millisecond inference
    let mut onnx_brain = OnnxBrain::new(&onnx_model_path)?;
    let mut risk_engine = RiskEngine::new();

    // ─────────────────────────────────────────────────────────
    //  Main Event Loop
    // ─────────────────────────────────────────────────────────
    while let Some(msg) = messages.next().await {
        // ⏱️ Start Health Clock
        risk_engine.start_tick();

        // ── [1] Hot-Reload Check (throttled to every 5 seconds) ───────────────
        if last_reload_check.elapsed().as_secs() > 5 {
            loader.check_and_reload();
            last_reload_check = Instant::now();
        }

        let start_time = Instant::now();

        // Deserialize the incoming NATS message; skip malformed frames silently
        let raw_event: ObservationEvent = match serde_json::from_slice(&msg.payload) {
            Ok(e) => e,
            Err(_) => {
                risk_engine.end_tick(); // End clock before skipping
                continue;
            }
        };

        // Extract best bid/ask from the event payload; skip if prices are missing
        let best_bid = *raw_event.payload.get("best_bid").unwrap_or(&0.0);
        let best_ask = *raw_event.payload.get("best_ask").unwrap_or(&0.0);
        if best_bid == 0.0 || best_ask == 0.0 { 
            risk_engine.end_tick(); // End clock before skipping
            continue; 
        }

        let current_mid = (best_bid + best_ask) / 2.0;

        // 🛡️ Evaluate System Health
        let tier = risk_engine.evaluate_health();

        // ── [2] Evaluate New Trades (Entry Logic & Risk Overlay) ──────────────
        if portfolio.active_trade.is_none() {
            // KILL SWITCH / DEGRADED OVERLAY: Prevent new trades if not Tier 1
            if tier > SafetyTier::Tier1 {
                // Do not consult ONNX. We are degraded.
            } else {
                // Extract the 4 active microstructure signals from the signal vector
                let signal_vector = &raw_event.signal_vector;
                let spread     = signal_vector[0] as f32;
                let imbalance  = signal_vector[1] as f32;
                let spoofing   = signal_vector[2] as f32;
                let vpin       = signal_vector[3] as f32;
                
                // Query the HNSW memory bank for the KNN win-rate
                let mut knn_win_rate = 0.5_f32;
                if let Some(win_rate) = memory_bank.consult_history(signal_vector, 5).await {
                    knn_win_rate = win_rate;
                }

                // Run ONNX neural net inference
                let features = [spread, imbalance, spoofing, vpin, knn_win_rate];
                let predicted_direction = onnx_brain.predict(features).unwrap_or("flat");

                if predicted_direction != "flat" {
                    let size_btc = 1.0; 
                    let entry_price = if predicted_direction == "long" { best_ask } else { best_bid }; 

                    portfolio.active_trade = Some(ActiveTrade {
                        id: uuid::Uuid::new_v4(),
                        direction: predicted_direction.to_string(),
                        entry_price,
                        size_btc,
                        opened_at_ns: raw_event.timestamp_ns,
                        max_drawdown: 0.0,
                        entry_context: raw_event.clone(), 
                    });

                    info!(
                        direction = predicted_direction,
                        price = entry_price,
                        win_rate = format!("{:.0}%", knn_win_rate * 100.0),
                        "TRADE OPENED (ONNX NEURAL NET)"
                    );
                }
            }
        }

        // ── [3] Manage Active Trade (Exit Logic & Kill Switch) ────────────────
        // Use .take() to temporarily pull the trade out of the portfolio for evaluation
        if let Some(mut trade) = portfolio.active_trade.take() {
            let unrealized_pnl = if trade.direction == "long" {
                (current_mid - trade.entry_price) * trade.size_btc
            } else {
                (trade.entry_price - current_mid) * trade.size_btc
            };

            if unrealized_pnl < trade.max_drawdown {
                trade.max_drawdown = unrealized_pnl;
            }

            let mut should_close = false;
            let mut close_reason = "";

            // KILL SWITCH OVERLAY: If Tier 3, liquidate immediately regardless of profit
            if tier == SafetyTier::Tier3 {
                should_close = true;
                close_reason = "KILL SWITCH";
            } else if unrealized_pnl > 20.0 {
                should_close = true;
                close_reason = "TAKE PROFIT";
            } else if unrealized_pnl < -10.0 {
                should_close = true;
                close_reason = "STOP LOSS";
            }

            if should_close {
                let closed_episode = ClosedEpisode {
                    id: trade.id,
                    asset_id: "BTC-USD".to_string(),
                    opened_at_ns: trade.opened_at_ns,
                    closed_at_ns: SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap()
                        .as_nanos() as u64,
                    direction: trade.direction.clone(),
                    entry_price: trade.entry_price,
                    exit_price: current_mid,
                    realized_pnl: unrealized_pnl,
                    max_adverse_excursion: trade.max_drawdown,
                    entry_observation: trade.entry_context.clone(),
                };

                portfolio.usd_balance += unrealized_pnl;
                // active_trade remains None because we took it out above

                match serde_json::to_vec(&closed_episode) {
                    Ok(payload) => {
                        match nats.publish("episodes.closed.BTC-USD", payload.into()).await {
                            Ok(_) => {
                                let _ = nats.flush().await; 
                                info!("SUCCESS: Blasted ClosedEpisode to NATS JetStream");
                            }
                            Err(e) => warn!("NATS PUBLISH ERROR: {}", e),
                        }
                    }
                    Err(e) => warn!("JSON SERIALIZATION ERROR: {}", e),
                }

                info!(
                    pnl = format!("{:.2}", unrealized_pnl),
                    new_balance = format!("{:.2}", portfolio.usd_balance),
                    reason = close_reason,
                    "TRADE CLOSED"
                );
            } else {
                // Trade is still healthy, put it back in the portfolio
                portfolio.active_trade = Some(trade);
            }
        } 

        // ── [4] Heartbeat ─────────────────────────────────────────────────────
        event_count += 1;
        if event_count % 1000 == 0 {
            info!(latency_micros = start_time.elapsed().as_micros(), "Execution Engine Heartbeat");
        }

        // ⏱️ End Health Clock
        risk_engine.end_tick();
    }

    Ok(())
}