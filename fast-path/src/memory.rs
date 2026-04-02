//! # Memory Bank Module
//!
//! Implements the **episodic memory** subsystem of the fast-path execution engine.
//!
//! The [`MemoryBank`] maintains a RAM-resident Hierarchical Navigable Small World
//! (HNSW) index populated with past closed trading episodes from Postgres. At trade
//! entry time, the engine queries this index to find the K nearest episodes to the
//! current market context, and computes the fraction of those neighbours that were
//! profitable — the **KNN win-rate**.
//!
//! ## Architecture
//! ```text
//! Postgres (episodes table)
//!     │  background refresh every 60s
//!     ▼
//! HNSW Index (instant-distance) ←── shared via Arc<RwLock<...>>
//!     │  sub-millisecond reads
//!     ▼
//! consult_history() → KNN win-rate [0, 1]
//!     │
//!     ▼
//! ONNX Brain (combined feature: [spread, imbalance, spoof, vpin, knn_win_rate])
//! ```
//!
//! ## Concurrency Model
//! * The **background task** holds a `write` lock only while swapping in a new index.
//! * The **hot loop** acquires a `read` lock for each KNN query (<1 ms).
//! * These two operations never block each other in practice because HNSW build and
//!   swap is rare (every 60 s) and queries are majority-time readers.

use anyhow::Result;
use instant_distance::{Builder, HnswMap, Point, Search};
use std::sync::Arc;
use tokio::sync::RwLock;
use tokio_postgres::NoTls;
use tracing::{info, warn};

// ─────────────────────────────────────────────────────────────
//  Geometric Point Type
// ─────────────────────────────────────────────────────────────

/// A 4-dimensional context vector representing a single closed episode's market state.
///
/// The four dimensions map to the live microstructure signals at the time of entry:
/// `[spread, imbalance, spoofing_score, VPIN]`.
///
/// Used as the point type for the HNSW index — the [`Point::distance`] implementation
/// defines the similarity metric (Euclidean L2 here).
#[derive(Clone, Debug)]
pub struct EpisodePoint([f32; 4]);

impl Point for EpisodePoint {
    /// Computes the Euclidean (L2) distance between two episode context vectors.
    ///
    /// L2 distance is appropriate here because all four features are normalized
    /// and live on a comparable scale — there's no need for cosine similarity.
    fn distance(&self, other: &Self) -> f32 {
        self.0.iter().zip(other.0.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt()
    }
}

/// Metadata stored alongside each [`EpisodePoint`] in the HNSW index.
///
/// When a nearest neighbour is retrieved, its `pnl` is inspected to determine
/// whether that historical episode was profitable (pnl > 0).
#[derive(Clone, Debug)]
pub struct EpisodeMeta {
    /// Realized PnL of this historical episode in USD. Positive = winning trade.
    pub pnl: f32,
}

// ─────────────────────────────────────────────────────────────
//  Memory Bank
// ─────────────────────────────────────────────────────────────

/// An in-memory KNN store backed by an HNSW index of historical trade episodes.
///
/// On construction, a Tokio background task is spawned that:
/// 1. Connects to Postgres and fetches all real (non-synthetic) episodes.
/// 2. Builds a fresh HNSW index from those episodes.
/// 3. Atomically swaps the index into the shared `RwLock`.
/// 4. Sleeps for 60 seconds, then repeats.
///
/// The main event loop reads from the index via [`consult_history`][MemoryBank::consult_history],
/// holding only a short-lived read lock.
pub struct MemoryBank {
    /// Thread-safe, shared HNSW map. `None` until the first background build completes.
    hnsw_index: Arc<RwLock<Option<HnswMap<EpisodePoint, EpisodeMeta>>>>,
}

impl MemoryBank {
    /// Creates a [`MemoryBank`] and immediately spawns a background refresh task.
    ///
    /// The engine can start calling [`consult_history`][MemoryBank::consult_history]
    /// immediately — it will return `None` (falling back to neutral win-rate 0.5) until
    /// the first Postgres fetch completes.
    ///
    /// # Arguments
    /// * `db_dsn` — PostgreSQL connection string, e.g. `"postgres://triad:triad@localhost:5435/triad"`.
    pub fn new(db_dsn: String) -> Self {
        let index_lock = Arc::new(RwLock::new(None));
        let index_clone = index_lock.clone();

        // Spawn a background Tokio task that periodically rebuilds the HNSW index from DB
        tokio::spawn(async move {
            loop {
                match Self::fetch_and_build(&db_dsn).await {
                    Ok(new_map) => {
                        // Acquire write lock and atomically replace the old index
                        let mut write_guard = index_clone.write().await;
                        *write_guard = Some(new_map);
                        info!("🧠 Memory Bank (HNSW) updated in RAM.");
                    }
                    Err(e) => warn!("Failed to refresh Memory Bank: {}", e),
                }
                // Refresh every 60 seconds — frequent enough to pick up recent trades,
                // infrequent enough to avoid constant Postgres load
                tokio::time::sleep(tokio::time::Duration::from_secs(60)).await;
            }
        });

        Self { hnsw_index: index_lock }
    }

    /// Fetches all real episodes from Postgres and builds a fresh HNSW index.
    ///
    /// Queries `context_vector` as text to parse the pgvector `[f1, f2, ...]` format.
    /// Only the first 4 dimensions are used (matching the live signal vector layout).
    ///
    /// Episodes marked `synthetic = TRUE` are excluded — they are stress-test artefacts
    /// and should not influence real-time win-rate estimates.
    ///
    /// # Returns
    /// A fully built [`HnswMap`] ready for sub-millisecond queries, or an error if
    /// the database is unreachable or the query fails.
    async fn fetch_and_build(dsn: &str) -> Result<HnswMap<EpisodePoint, EpisodeMeta>> {
        let (client, connection) = tokio_postgres::connect(dsn, NoTls).await?;
        
        // tokio_postgres requires the connection to be driven in a separate task
        tokio::spawn(async move {
            if let Err(e) = connection.await { warn!("DB connection error: {}", e); }
        });

        // Fetch outcome PnL and the raw 128-dim context vector as text for parsing
        let rows = client.query(
            "SELECT outcome_pnl, context_vector::text FROM episodes WHERE synthetic = FALSE",
            &[],
        ).await?;
        
        let mut points = Vec::new();
        let mut values = Vec::new();

        for row in rows {
            let pnl: f32 = row.get(0);
            let vec_str: String = row.get(1);
            
            // Parse the pgvector text format "[0.1,0.2,...]" back into a Vec<f32>
            let trimmed = vec_str.trim_matches(|c| c == '[' || c == ']');
            let floats: Vec<f32> = trimmed.split(',').filter_map(|s| s.parse().ok()).collect();

            // We only use the first 4 dimensions (the live microstructure signals)
            if floats.len() >= 4 {
                points.push(EpisodePoint([floats[0], floats[1], floats[2], floats[3]]));
                values.push(EpisodeMeta { pnl });
            }
        }

        // Build the HNSW graph structure using instant-distance defaults
        Ok(Builder::default().build(points, values))
    }

    /// Queries the HNSW index for the K nearest historical episodes and returns
    /// the fraction of those neighbours that were profitable (KNN win-rate).
    ///
    /// This is the primary entry point used by the execution engine's main loop.
    /// It holds a read lock for only the duration of the KNN search, typically < 1 ms.
    ///
    /// # Distance Gate
    /// If the average distance to the K nearest neighbours exceeds **2.0** (a tuned
    /// threshold indicating a "novel" market context unlike anything in history), the
    /// method returns `None` rather than a misleading win-rate estimate.
    ///
    /// # Arguments
    /// * `live_signals` — The current signal vector (at least 4 elements: spread, imbalance, spoof, VPIN).
    /// * `k` — Number of nearest neighbours to retrieve (typically 5).
    ///
    /// # Returns
    /// * `Some(win_rate)` — Fraction of K neighbours with positive PnL, in [0, 1].
    /// * `None` — Index not yet built, or distance gate failed (novel context).
    pub async fn consult_history(&self, live_signals: &[f64], k: usize) -> Option<f32> {
        let read_guard = self.hnsw_index.read().await;
        let map = read_guard.as_ref()?; // Returns None if the index hasn't been built yet

        // Cast the live signal vector to an EpisodePoint for the HNSW query
        let query = EpisodePoint([
            live_signals[0] as f32, 
            live_signals[1] as f32, 
            live_signals[2] as f32, 
            live_signals[3] as f32,
        ]);

        let mut search = Search::default();
        // Retrieve the K nearest neighbours from the HNSW graph
        let results: Vec<_> = map.search(&query, &mut search).take(k).collect();

        if results.is_empty() { return None; }

        // ── Distance Gate: reject novel market contexts ────────────────────────
        // If the closest episodes are all far away, this context has no historical precedent.
        let mut total_dist = 0.0;
        let mut winning_trades = 0;

        for item in &results {
            total_dist += item.distance;
            if item.value.pnl > 0.0 { winning_trades += 1; }
        }

        let avg_dist = total_dist / results.len() as f32;
        if avg_dist > 2.0 {
            warn!("Distance Gate Failed (Novel Market Context). Avg Dist: {:.2}", avg_dist);
            return None; // Signal to the engine: no historical basis — use model only
        }

        // Return the win rate: fraction of K neighbours that were profitable
        Some(winning_trades as f32 / results.len() as f32)
    }
}