//! # Monitoring — Witness Node
//!
//! The **Witness Node** is the entry point of the Triad data pipeline. It connects to the
//! Binance WebSocket Combined Stream, reconstructs a live Level-2 order book, computes
//! four microstructure signals, and publishes a structured [`ObservationEvent`] to NATS
//! on every depth update (~10 ms cadence).
//!
//! ## Architecture
//! ```text
//! Binance WebSocket ──► LocalOrderBook ──► Signal Computation ──► NATS publish
//!       │                  VpinTracker
//!       └─ Trade Stream ──►
//! ```
//!
//! ## Signals Produced
//! | Index | Name       | Description                                    |
//! |-------|------------|------------------------------------------------|
//! | 0     | spread     | Absolute best bid-ask spread (USD)             |
//! | 1     | imbalance  | Top-5 level volume imbalance [0, 1]            |
//! | 2     | spoofing   | Volume cancelled near top-of-book this tick    |
//! | 3     | VPIN       | Rolling Volume-Synchronized PIN estimate       |
//!
//! ## Resilience
//! The outer reconnection loop in `main` ensures the node automatically restarts
//! after any WebSocket disconnection or crossed-book data corruption event.

mod events;
mod orderbook;

use anyhow::{Context, Result};
use events::{ObservationEvent, FEATURE_VERSION, SIGNAL_DIMS};
use futures_util::StreamExt;
use orderbook::{LocalOrderBook, VpinTracker};
use tokio::time::{sleep, Duration};
use tokio_tungstenite::{connect_async, tungstenite::protocol::Message};
use tracing::{error, info, warn};
use serde::Deserialize;

// ─────────────────────────────────────────────────────────────
//  Binance WebSocket JSON Structures
// ─────────────────────────────────────────────────────────────

/// Outer wrapper for Binance Combined Stream multiplexed messages.
///
/// The `stream` field identifies which sub-stream the `data` belongs to,
/// e.g. `"btcusdt@trade"` or `"btcusdt@depth@100ms"`.
#[derive(Debug, Deserialize)]
struct MultiplexEvent {
    stream: String,
    data: serde_json::Value,
}

/// A single trade event from the Binance `@trade` stream.
/// We only need quantity and direction; price is tracked via the order book.
#[derive(Debug, Deserialize)]
struct BinanceTrade {
    /// Trade quantity in base asset (BTC).
    #[serde(rename = "q")] qty: String,
    /// `true` if the buyer was the market maker (i.e., the *seller* was the aggressor).
    #[serde(rename = "m")] is_buyer_maker: bool,
}

/// An incremental order book update from the Binance `@depth@100ms` stream.
/// Contains only the *changed* price levels (not the full book).
#[derive(Debug, Deserialize)]
struct BinanceDiff {
    /// The final `lastUpdateId` covered by this update (monotonically increasing).
    #[serde(rename = "u")] final_update_id: u64,
    /// Changed bid levels: `[price_str, qty_str]`. `qty = "0"` means delete the level.
    #[serde(rename = "b")] bids: Vec<[String; 2]>,
    /// Changed ask levels: same format as bids.
    #[serde(rename = "a")] asks: Vec<[String; 2]>,
}

/// Initial order book state from the Binance REST depth endpoint.
/// Used to seed the [`LocalOrderBook`] before applying WebSocket diffs.
#[derive(Debug, Deserialize)]
#[allow(non_snake_case)]
struct BinanceSnapshot {
    /// The `lastUpdateId` at the time of the snapshot (used to validate first diff).
    lastUpdateId: u64,
    bids: Vec<[String; 2]>,
    asks: Vec<[String; 2]>,
}

// ─────────────────────────────────────────────────────────────
//  Helpers
// ─────────────────────────────────────────────────────────────

/// Fetches the initial order book snapshot from the Binance REST API.
///
/// This is called at startup (and after reconnects) to seed the [`LocalOrderBook`]
/// before the WebSocket diff stream begins. Without this, we'd have no reference
/// state to apply incremental updates against.
///
/// Binance requires the snapshot to be fetched *before* subscribing to the WebSocket
/// to avoid missed updates during the connection window.
async fn fetch_snapshot(symbol: &str) -> Result<BinanceSnapshot> {
    let url = format!("https://api.binance.com/api/v3/depth?symbol={}&limit=100", symbol.to_uppercase());
    info!("Fetching REST snapshot from {}", url);
    let resp = reqwest::get(&url).await?.json::<BinanceSnapshot>().await?;
    Ok(resp)
}

/// Parses a `Vec<[String; 2]>` (Binance price-quantity pairs) into `Vec<(f64, f64)>`.
///
/// Invalid or non-parsable strings are silently filtered out via `filter_map`.
fn parse_levels(levels: Vec<[String; 2]>) -> Vec<(f64, f64)> {
    levels.into_iter()
        .filter_map(|lvl| {
            let price = lvl[0].parse::<f64>().ok()?;
            let qty = lvl[1].parse::<f64>().ok()?;
            Some((price, qty))
        })
        .collect()
}

// ─────────────────────────────────────────────────────────────
//  Entry Point
// ─────────────────────────────────────────────────────────────

/// Main entry point for the Witness Node.
///
/// Sets up NATS connectivity and the outer **reconnection loop**, which persists
/// order book and VPIN state across WebSocket disconnects. On clean exits or
/// crashes inside `run_witness_node`, the loop waits 2 seconds and retries.
#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();

    // 1. Connect to the local NATS cluster (started via `docker compose up`)
    let nats = async_nats::connect("nats://localhost:4222").await?;
    // Create a JetStream context so the Slow Path can subscribe durably to NATS subjects
    let jetstream = async_nats::jetstream::new(nats.clone());
    
    // State shared across reconnection attempts — persisting this avoids resetting
    // the hash chain or VPIN rolling window on every disconnect.
    let mut prev_hash = [0u8; 32]; // Genesis hash: all zeros
    let mut event_count: u64 = 0;

    // The order book and VPIN tracker survive reconnects so signals stay continuous
    let mut orderbook = LocalOrderBook::new();
    let mut vpin = VpinTracker::new(1.0, 50); // 1 BTC buckets, 50-bucket window

    // Outer reconnection loop: the Witness Node must never permanently stop
    loop {
        info!("Initiating Binance WebSocket connection...");
        match run_witness_node(&nats, &mut prev_hash, &mut event_count, &mut orderbook, &mut vpin).await {
            Ok(_) => warn!("Witness node exited cleanly. Reconnecting..."),
            Err(e) => error!("Witness node crashed: {}. Reconnecting in 2s...", e),
        }
        sleep(Duration::from_secs(2)).await;
    }
}

// ─────────────────────────────────────────────────────────────
//  Core Processing Loop
// ─────────────────────────────────────────────────────────────

/// The inner event processing loop for a single WebSocket session.
///
/// Each call to this function represents one WebSocket connection lifetime.
/// All mutable state is accepted by reference so it can persist across reconnects.
///
/// # Flow
/// 1. Fetch REST snapshot (only if not yet synced).
/// 2. Connect to the Binance Combined Stream (trade + depth@100ms).
/// 3. For each message: route to trade or orderbook handler, compute signals,
///    publish an [`ObservationEvent`] to NATS, and chain the commitment hash.
///
/// Returns `Err` on any fatal condition (WebSocket error, crossed book), which
/// triggers a reconnect in the outer loop.
async fn run_witness_node(
    nats: &async_nats::Client,
    prev_hash: &mut [u8; 32],
    event_count: &mut u64,
    orderbook: &mut LocalOrderBook,
    vpin: &mut VpinTracker,
) -> Result<()> {
    // Step 1: Seed the order book from REST only on first run or after a crossed-book reset
    if !orderbook.is_synced {
        let snapshot = fetch_snapshot("BTCUSDT").await?;
        orderbook.init_from_snapshot(
            snapshot.lastUpdateId,
            parse_levels(snapshot.bids),
            parse_levels(snapshot.asks),
        );
        orderbook.is_synced = true;
        info!("Order book initialized from REST. Last Update ID: {}", snapshot.lastUpdateId);
    }

    // Step 2: Connect to the Binance Combined Stream (trade feed + 100ms depth diffs)
    let url = "wss://stream.binance.com:9443/stream?streams=btcusdt@trade/btcusdt@depth@100ms";
    let (ws_stream, _) = connect_async(url).await.context("WebSocket connection failed")?;
    info!("Connected to Binance Multiplex Stream (Trade + Depth)");

    let (_, mut read) = ws_stream.split();

    // Step 3: The Hot Loop — processes every incoming WebSocket frame
    while let Some(msg) = read.next().await {
        let text = match msg {
            Ok(Message::Text(text)) => text,
            Ok(Message::Ping(_)) => continue, // WebSocket keepalive, no data
            Err(e) => anyhow::bail!("WebSocket read error: {}", e),
            _ => continue, // Ignore binary or close frames
        };

        // All Binance combined stream messages are wrapped in a MultiplexEvent envelope
        let event: MultiplexEvent = match serde_json::from_str(&text) {
            Ok(e) => e,
            Err(_) => continue, // Skip malformed frames
        };

        let mut spoofing_score = 0.0;

        // Route the inner data to the appropriate state machine
        if event.stream == "btcusdt@trade" {
            // Trade stream: update the VPIN bucket tracker
            if let Ok(trade) = serde_json::from_value::<BinanceTrade>(event.data) {
                let qty: f64 = trade.qty.parse().unwrap_or(0.0);
                vpin.add_trade(qty, trade.is_buyer_maker);
            }
        } else if event.stream == "btcusdt@depth@100ms" {
            // Depth diff stream: apply the update and extract the spoofing score
            if let Ok(diff) = serde_json::from_value::<BinanceDiff>(event.data) {
                spoofing_score = orderbook.apply_diff(
                    diff.final_update_id,
                    parse_levels(diff.bids),
                    parse_levels(diff.asks),
                ).unwrap_or(0.0);
            }
        }

        *event_count += 1;
        
        // ── Signal Computation ────────────────────────────────────────────────
        
        let spread = orderbook.calculate_spread();

        // Guard: a crossed book means we missed a sequence update; force restart
        if !orderbook.is_synced {
            anyhow::bail!("Order book synchronization lost (crossed book). Forcing restart.");
        }

        let imbalance = orderbook.calculate_imbalance();
        let current_vpin = vpin.calculate_vpin();

        // Pack computed signals into the canonical signal vector
        let mut signal_vector = vec![0.0; SIGNAL_DIMS];
        signal_vector[0] = spread;
        signal_vector[1] = imbalance;
        signal_vector[2] = spoofing_score;
        signal_vector[3] = current_vpin;

        // Include live best bid/ask prices in the auxiliary payload so the fast-path
        // execution engine can use them for entry/exit fill price calculations
        let mut payload = std::collections::HashMap::new();
        payload.insert("best_bid".to_string(), orderbook.bids.keys().next_back().map(|k| **k).unwrap_or(0.0));
        payload.insert("best_ask".to_string(), orderbook.asks.keys().next().map(|k| **k).unwrap_or(0.0));

        // ── Event Construction & Hash Chaining ────────────────────────────────

        let mut obs = ObservationEvent {
            id: uuid::Uuid::new_v4(),
            timestamp_ns: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos() as u64,
            asset_id: "BTC-USD".to_string(),
            signal_class: events::SignalClass::Microstructure,
            regime_hint: events::RegimeTag::Unknown, // Fast-path fills this in
            confidence: 0.5,
            signal_vector,
            payload, 
            system_health: events::HealthSnapshot {
                latency_p99_ms: 1.0,
                slippage_bps: 0.0,
                api_status: events::ApiStatus::Ok,
                queue_consumer_lag: 0,
            },
            feature_version: events::FEATURE_VERSION.to_string(),
            prev_hash: *prev_hash,
            commitment_hash: [0u8; 32], // Populated below
        };

        // Chain the SHA-256 commitment hash: H_n = SHA256(H_{n-1} || event_fields)
        obs.commitment_hash = ObservationEvent::compute_hash(prev_hash, &obs);
        *prev_hash = obs.commitment_hash;

        // Publish to NATS — every subscriber (fast-path, slow-path, analyzers) gets this
        let payload = serde_json::to_vec(&obs)?;
        nats.publish("observations.microstructure.BTC-USD", payload.into()).await?;

        // Log a summary every 100 ticks (~10 seconds) to avoid terminal flooding
        if *event_count % 100 == 0 {
            info!(
                spread = format!("{:.2}", spread),
                imbalance = format!("{:.3}", imbalance),
                vpin = format!("{:.3}", current_vpin),
                spoof = format!("{:.2}", spoofing_score),
                "Live Intel"
            );
        }
    }

    Ok(())
}