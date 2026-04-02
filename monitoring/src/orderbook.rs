//! # Order Book & VPIN Module
//!
//! Provides two stateful data structures used by the Witness Node to extract
//! real-time market microstructure signals from raw Binance WebSocket feed data:
//!
//! * [`LocalOrderBook`] — Maintains a live, in-memory Level-2 order book that is
//!   initialised from a REST snapshot and kept current via incremental WebSocket diffs.
//!   Computes **bid-ask spread**, **order book imbalance**, and a **spoofing score**.
//!
//! * [`VpinTracker`] — Implements a rolling-window approximation of the
//!   *Volume-Synchronized Probability of Informed Trading* (VPIN) metric, which
//!   quantifies toxic order flow and the presence of informed traders.

use ordered_float::OrderedFloat;
use std::collections::BTreeMap;
use tracing::warn;

// ─────────────────────────────────────────────────────────────
//  Local Order Book
// ─────────────────────────────────────────────────────────────

/// An in-memory, incrementally-updated Level-2 order book.
///
/// Uses [`BTreeMap`] keyed on [`OrderedFloat`] so that best bid/ask can be read
/// in O(log n) time without needing to sort. Bids are iterated in *reverse* order
/// (highest price first); asks in *forward* order (lowest price first).
///
/// # Synchronization Protocol (Binance)
/// 1. Fetch the REST depth snapshot → call [`LocalOrderBook::init_from_snapshot`].
/// 2. Feed subsequent WebSocket `depthUpdate` events into [`LocalOrderBook::apply_diff`].
/// 3. If the book becomes crossed (best_bid ≥ best_ask), `is_synced` is set to `false`
///    so the outer loop can force a full restart.
pub struct LocalOrderBook {
    /// The `lastUpdateId` of the latest processed depth update (monotonically increasing).
    pub last_update_id: u64,
    /// `true` once the book has been seeded and is receiving live diffs without gaps.
    pub is_synced: bool,
    /// Bid side: price (descending on iteration via `.rev()`) → quantity.
    pub bids: BTreeMap<OrderedFloat<f64>, f64>,
    /// Ask side: price (ascending on iteration) → quantity.
    pub asks: BTreeMap<OrderedFloat<f64>, f64>,
}

impl LocalOrderBook {
    /// Creates a new, empty, unsynced order book.
    pub fn new() -> Self {
        Self {
            last_update_id: 0,
            is_synced: false,
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
        }
    }

    /// Seeds the order book from a REST API snapshot, replacing any existing state.
    ///
    /// Levels with `qty == 0.0` are filtered out (Binance sends zero-qty entries to
    /// represent deletions in diffs, and occasionally in snapshots as well).
    ///
    /// # Arguments
    /// * `last_update_id` — From the REST snapshot `lastUpdateId` field.
    /// * `bids` / `asks` — Parsed price-quantity pairs from the snapshot.
    pub fn init_from_snapshot(&mut self, last_update_id: u64, bids: Vec<(f64, f64)>, asks: Vec<(f64, f64)>) {
        self.last_update_id = last_update_id;
        self.bids.clear();
        self.asks.clear();

        for (price, qty) in bids {
            if qty > 0.0 { self.bids.insert(OrderedFloat(price), qty); }
        }
        for (price, qty) in asks {
            if qty > 0.0 { self.asks.insert(OrderedFloat(price), qty); }
        }
    }

    /// Applies an incremental WebSocket depth update to the live book.
    ///
    /// Out-of-order updates (where `final_update_id ≤ self.last_update_id`) are silently
    /// dropped to preserve idempotency in the case of reconnect replays.
    ///
    /// # Spoofing Score
    /// Returns the total volume of *aggressive top-of-book cancellations* observed in this
    /// diff. Specifically, any bid cancelled within 0.1% of the current best bid, or any
    /// ask cancelled within 0.1% of the current best ask, is counted. High values suggest
    /// layering / spoofing behaviour by market participants.
    ///
    /// # Returns
    /// * `Ok(spoofed_vol)` — Total volume of suspicious cancellations (0.0 if none).
    /// * `Err(...)` — Currently unused; kept for forward compatibility.
    pub fn apply_diff(&mut self, final_update_id: u64, bids: Vec<(f64, f64)>, asks: Vec<(f64, f64)>) -> Result<f64, &'static str> {
        if final_update_id <= self.last_update_id {
            // Out of order or old message, drop it safely
            return Ok(0.0);
        }

        let mut spoofed_vol = 0.0;
        
        // Capture best prices *before* applying this diff so we measure cancellations
        // against the previous top-of-book state (not the post-diff state).
        let best_bid = self.bids.keys().next_back().copied().unwrap_or(OrderedFloat(0.0));
        let best_ask = self.asks.keys().next().copied().unwrap_or(OrderedFloat(f64::MAX));

        // Process bid-side updates: qty=0 means delete; qty>0 means insert/update.
        for (price, qty) in bids {
            let p = OrderedFloat(price);
            if qty == 0.0 {
                // If the cancelled level is within 0.1% of best bid → flag as potential spoof
                if let Some(old_qty) = self.bids.remove(&p) {
                    if *p >= *best_bid * 0.999 { spoofed_vol += old_qty; }
                }
            } else {
                self.bids.insert(p, qty);
            }
        }

        // Process ask-side updates: same semantics as bids.
        for (price, qty) in asks {
            let p = OrderedFloat(price);
            if qty == 0.0 {
                if let Some(old_qty) = self.asks.remove(&p) {
                    // Cancelled within 0.1% above best ask → flag as potential spoof
                    if *p <= *best_ask * 1.001 { spoofed_vol += old_qty; }
                }
            } else {
                self.asks.insert(p, qty);
            }
        }

        self.last_update_id = final_update_id;
        Ok(spoofed_vol)
    }

    /// Computes the absolute bid-ask spread: `best_ask - best_bid`.
    ///
    /// As a side effect, if the book is *crossed* (best_bid ≥ best_ask — a sign of
    /// data corruption or a missed update sequence gap), `is_synced` is set to `false`
    /// so the caller can trigger a reconnect and re-snapshot.
    ///
    /// Returns `0.0` if either side of the book is empty or the book is crossed.
    pub fn calculate_spread(&mut self) -> f64 {
        let best_bid = self.bids.keys().next_back().map(|k| **k).unwrap_or(0.0);
        let best_ask = self.asks.keys().next().map(|k| **k).unwrap_or(0.0);
        
        if best_bid == 0.0 || best_ask == 0.0 { 
            return 0.0; 
        }

        // Detect a crossed book — this indicates a sequence gap or data corruption.
        if best_bid >= best_ask {
            warn!("Order book crossed! Bid: {}, Ask: {}. Flagging for resync.", best_bid, best_ask);
            self.is_synced = false; // The main loop will detect this and force a restart
            return 0.0;
        }

        best_ask - best_bid
    }

    /// Computes *order book imbalance* across the top 5 price levels on each side.
    ///
    /// Imbalance = bid_qty / (bid_qty + ask_qty), normalized to [0, 1].
    /// * Values near 1.0 → heavy buy pressure (more bids than asks at top of book).
    /// * Values near 0.0 → heavy sell pressure.
    /// * Returns 0.5 if both sides are empty (neutral / no data).
    pub fn calculate_imbalance(&self) -> f64 {
        let mut bid_qty = 0.0;
        let mut ask_qty = 0.0;

        // Sum the top-5 bid levels (highest prices, iterated in reverse)
        for (_, qty) in self.bids.iter().rev().take(5) { bid_qty += qty; }
        // Sum the top-5 ask levels (lowest prices)
        for (_, qty) in self.asks.iter().take(5) { ask_qty += qty; }

        if bid_qty + ask_qty == 0.0 { return 0.5; }
        bid_qty / (bid_qty + ask_qty)
    }
}

// ─────────────────────────────────────────────────────────────
//  VPIN Tracker
// ─────────────────────────────────────────────────────────────

/// Rolling-window VPIN (Volume-Synchronized Probability of Informed Trading) calculator.
///
/// VPIN measures the rate of *toxic order flow* — trades driven by informed participants
/// who have an information edge over market makers. High VPIN values (~0.7+) are
/// associated with elevated adverse selection risk and often precede sharp price moves.
///
/// # Algorithm
/// Trades are accumulated into fixed-volume *buckets*. When a bucket fills:
/// 1. `bucket_imbalance = |buy_vol - sell_vol|` is recorded.
/// 2. The bucket's volumes are reset.
///
/// VPIN = mean(|buy_vol - sell_vol|) / bucket_volume, averaged over the rolling window.
///
/// This is a real-time approximation; the exact academic formulation uses volume-time
/// rather than calendar-time, but rolling bucket averages are standard in practice.
pub struct VpinTracker {
    /// Volume threshold that triggers a new bucket (in base asset units, e.g. BTC).
    pub volume_bucket_size: f64,
    /// Buy volume accumulated in the current incomplete bucket.
    pub current_buy_vol: f64,
    /// Sell volume accumulated in the current incomplete bucket.
    pub current_sell_vol: f64,
    /// Circular buffer of completed bucket imbalances for the rolling window.
    pub bucket_imbalances: std::collections::VecDeque<f64>,
    /// Maximum number of completed buckets retained in the rolling window.
    pub window_size: usize,
}

impl VpinTracker {
    /// Creates a new VPIN tracker.
    ///
    /// # Arguments
    /// * `bucket_size` — Volume (in base asset units) required to close a bucket.
    /// * `window_size` — Number of completed buckets to include in the rolling VPIN average.
    pub fn new(bucket_size: f64, window_size: usize) -> Self {
        Self {
            volume_bucket_size: bucket_size,
            current_buy_vol: 0.0,
            current_sell_vol: 0.0,
            bucket_imbalances: std::collections::VecDeque::with_capacity(window_size),
            window_size,
        }
    }

    /// Processes a single trade from the exchange and updates the bucket state.
    ///
    /// Binance trade streams use `is_buyer_maker` to indicate trade direction:
    /// * `is_buyer_maker = true` → the buyer placed the resting order; the **seller** was
    ///   the aggressor (i.e., a market sell order was executed).
    /// * `is_buyer_maker = false` → the **buyer** was the aggressor (market buy order).
    ///
    /// When enough volume accumulates to fill a bucket, the bucket's imbalance is pushed
    /// onto the rolling deque and the bucket resets to zero.
    ///
    /// # Note
    /// Volume remainder after bucket flush is zeroed rather than carried forward.
    /// This is a standard real-time approximation that avoids fractional bucket accounting.
    pub fn add_trade(&mut self, qty: f64, is_buyer_maker: bool) {
        if is_buyer_maker {
            // Seller was the aggressor — classify as sell volume
            self.current_sell_vol += qty;
        } else {
            // Buyer was the aggressor — classify as buy volume
            self.current_buy_vol += qty;
        }

        // Check if the current bucket has reached its target volume
        let total_vol = self.current_buy_vol + self.current_sell_vol;
        if total_vol >= self.volume_bucket_size {
            let imbalance = (self.current_buy_vol - self.current_sell_vol).abs();
            
            // Maintain the rolling window: drop the oldest bucket if at capacity
            if self.bucket_imbalances.len() == self.window_size {
                self.bucket_imbalances.pop_front();
            }
            self.bucket_imbalances.push_back(imbalance);

            // Reset the current bucket (zeroing remainder is the standard real-time approach)
            self.current_buy_vol = 0.0;
            self.current_sell_vol = 0.0;
        }
    }

    /// Calculates the current VPIN score from the rolling window of bucket imbalances.
    ///
    /// VPIN = Σ|buy_vol - sell_vol| / (n_buckets × bucket_size)
    ///
    /// Returns `0.0` if no complete buckets have been recorded yet.
    /// The result is in [0, 1], where values above ~0.5 are considered elevated risk.
    pub fn calculate_vpin(&self) -> f64 {
        if self.bucket_imbalances.is_empty() { return 0.0; }
        
        let sum_imbalance: f64 = self.bucket_imbalances.iter().sum();
        let total_bucket_volume = self.bucket_imbalances.len() as f64 * self.volume_bucket_size;
        
        sum_imbalance / total_bucket_volume
    }
}