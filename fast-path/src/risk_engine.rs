use std::time::{Duration, Instant};
use tracing::{info, warn};

const LATENCY_WINDOW: usize = 100;
const TIER2_LATENCY_US: u64 = 5_000;  // 5ms
const TIER3_LATENCY_US: u64 = 20_000; // 20ms

#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub enum SafetyTier {
    Tier1 = 1, // Normal: Full AI control
    Tier2 = 2, // Degraded: No new positions, manage existing
    Tier3 = 3, // Kill Switch: Liquidate immediately
}

pub struct RiskEngine {
    latencies: [u64; LATENCY_WINDOW],
    head: usize,
    count: usize,
    last_event_start: Option<Instant>,
    
    pub current_tier: SafetyTier,
    tier_entered_at: Instant,
}

impl RiskEngine {
    pub fn new() -> Self {
        Self {
            latencies: [0; LATENCY_WINDOW],
            head: 0,
            count: 0,
            last_event_start: None,
            current_tier: SafetyTier::Tier1,
            tier_entered_at: Instant::now(),
        }
    }

    /// Call at the exact moment a WebSocket event is received
    pub fn start_tick(&mut self) {
        self.last_event_start = Some(Instant::now());
    }

    /// Call after the ML inference is complete to record execution time
    pub fn end_tick(&mut self) {
        if let Some(start) = self.last_event_start {
            self.latencies[self.head] = start.elapsed().as_micros() as u64;
            self.head = (self.head + 1) % LATENCY_WINDOW;
            if self.count < LATENCY_WINDOW { self.count += 1; }
        }
    }

    /// Calculates p99 latency and evaluates the state machine
    pub fn evaluate_health(&mut self) -> SafetyTier {
        if self.count == 0 { return self.current_tier; }

        // Calculate p99 latency
        let mut sorted = self.latencies[..self.count].to_vec();
        sorted.sort_unstable();
        let p99_idx = ((self.count as f64 * 0.99) as usize).min(self.count - 1);
        let p99_us = sorted[p99_idx];

        // Determine required tier based on latency
        let required_tier = if p99_us > TIER3_LATENCY_US {
            SafetyTier::Tier3
        } else if p99_us > TIER2_LATENCY_US {
            SafetyTier::Tier2
        } else {
            SafetyTier::Tier1
        };

        // Escalate immediately
        if required_tier > self.current_tier {
            self.transition(required_tier, p99_us);
        } 
        // Recover conservatively (must hold tier for 10 seconds before stepping down)
        else if required_tier < self.current_tier && self.tier_entered_at.elapsed() > Duration::from_secs(10) {
            let step_down = match self.current_tier {
                SafetyTier::Tier3 => SafetyTier::Tier2,
                SafetyTier::Tier2 => SafetyTier::Tier1,
                SafetyTier::Tier1 => SafetyTier::Tier1,
            };
            self.transition(step_down, p99_us);
        }

        self.current_tier
    }

    fn transition(&mut self, new_tier: SafetyTier, p99_us: u64) {
        if new_tier != self.current_tier {
            self.current_tier = new_tier;
            self.tier_entered_at = Instant::now();
            
            match new_tier {
                SafetyTier::Tier3 => warn!("🛑 KILL SWITCH ACTIVATED (Tier 3). p99 Latency: {}µs", p99_us),
                SafetyTier::Tier2 => warn!("⚠️ SAFETY DEGRADED (Tier 2). p99 Latency: {}µs", p99_us),
                SafetyTier::Tier1 => info!("✅ SAFETY RECOVERED (Tier 1). p99 Latency: {}µs", p99_us),
            }
        }
    }
}