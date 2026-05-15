"""
Scores individual microstructure signals against episode outcomes.
"""
import logging
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Optional
import asyncpg

logger = logging.getLogger("signal_scorer")

# Regime-specific signal thresholds. Defines what "signal fired" means for each feature.
SIGNAL_THRESHOLDS = {
    "trending": {
        "vpin":          0.40,
        "spoofing":      0.50,
        "imbalance":     0.30,   # abs value
        "spread_norm":   0.30,
        "vpin_toxic":    1.0,    # binary
        "imbalance_abs": 0.25,
    },
    "mean_reverting": {
        "vpin":          0.45,
        "spoofing":      0.60,
        "imbalance":     0.20,
        "spread_norm":   0.35,
        "vpin_toxic":    1.0,
        "imbalance_abs": 0.20,
    },
    "crisis": {
        "vpin":          0.50,
        "spoofing":      0.70,
        "imbalance":     0.15,   # in crisis, even small imbalance is signal
        "spread_norm":   0.50,
        "vpin_toxic":    1.0,
        "imbalance_abs": 0.15,
    },
}

ACTIVE_SIGNALS = ["vpin", "spoofing", "imbalance", "spread_norm", "vpin_toxic", "imbalance_abs"]
MIN_PROFIT = 0.0008   # 8bps — episode is "positive outcome" if pnl > this

@dataclass
class SignalScore:
    signal_name:      str
    regime:           str
    window_end:       datetime
    window_size:      int
    accuracy:         float
    true_positives:   int
    false_positives:  int
    true_negatives:   int
    false_negatives:  int
    weight:           float = 1.0
    decay_flag:       bool  = False
    decay_streak:     int   = 0

async def fetch_episodes_for_scoring(pool: asyncpg.Pool, regime: str, lookback_days: int = 7, limit: int = 200) -> list[dict]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    rows = await pool.fetch(
        """
        SELECT id, closed_at, regime_authoritative, outcome_pnl, signal_snapshot
        FROM episodes
        WHERE synthetic = FALSE
          AND regime_authoritative = $1
          AND closed_at > $2
          AND outcome_pnl IS NOT NULL
          AND signal_snapshot IS NOT NULL
        ORDER BY closed_at DESC
        LIMIT $3
        """,
        regime, cutoff, limit,
    )
    return [dict(r) for r in rows]

def extract_signal_value(episode: dict, signal_name: str) -> Optional[float]:
    snap = episode.get("signal_snapshot") or {}
    if isinstance(snap, str):
        import json
        try: snap = json.loads(snap)
        except Exception: return None

    key_map = {
        "vpin":          "vpin",
        "spoofing":      "spoofing",
        "imbalance":     "imbalance",
        "spread_norm":   "spread_norm",
        "vpin_toxic":    "vpin_is_toxic",
        "imbalance_abs": "imbalance", 
    }
    key = key_map.get(signal_name)
    if not key or snap.get(key) is None: return None
    
    val = float(snap.get(key))
    if signal_name == "imbalance_abs": val = abs(val)
    return val

def score_signal(episodes: list[dict], signal_name: str, regime: str) -> Optional[SignalScore]:
    if regime not in SIGNAL_THRESHOLDS: return None
    threshold = SIGNAL_THRESHOLDS[regime].get(signal_name)
    if threshold is None: return None

    tp = fp = tn = fn = 0
    for ep in episodes:
        val = extract_signal_value(ep, signal_name)
        if val is None: continue

        signal_fired = val > threshold
        profitable   = float(ep["outcome_pnl"]) > MIN_PROFIT

        if signal_fired and profitable: tp += 1
        elif signal_fired and not profitable: fp += 1
        elif not signal_fired and not profitable: tn += 1
        elif not signal_fired and profitable: fn += 1

    total = tp + fp + tn + fn
    if total == 0: return None

    accuracy = (tp + tn) / total
    window_end = episodes[0]["closed_at"] if episodes else datetime.now(timezone.utc)
    if hasattr(window_end, "astimezone"): window_end = window_end.astimezone(timezone.utc)

    return SignalScore(
        signal_name=signal_name, regime=regime, window_end=window_end, window_size=total,
        accuracy=accuracy, true_positives=tp, false_positives=fp, true_negatives=tn, false_negatives=fn,
    )

async def score_all_signals(pool: asyncpg.Pool, regime: str) -> list[SignalScore]:
    episodes = await fetch_episodes_for_scoring(pool, regime)
    if len(episodes) < 20:
        logger.debug(f"Insufficient episodes for {regime} — need 20, have {len(episodes)}")
        return []
    
    scores = [score_signal(episodes, sig, regime) for sig in ACTIVE_SIGNALS]
    return [s for s in scores if s is not None]

async def write_scores(pool: asyncpg.Pool, scores: list[SignalScore]) -> int:
    if not scores: return 0
    async with pool.acquire() as conn:
        for score in scores:
            await conn.execute(
                """
                INSERT INTO signal_scores (
                    signal_name, regime, window_end, window_size, accuracy, true_positives, false_positives,
                    true_negatives, false_negatives, weight, decay_flag, decay_streak
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                ON CONFLICT (signal_name, regime, window_end) DO UPDATE
                SET accuracy = EXCLUDED.accuracy, window_size = EXCLUDED.window_size,
                    true_positives = EXCLUDED.true_positives, false_positives = EXCLUDED.false_positives,
                    true_negatives = EXCLUDED.true_negatives, false_negatives = EXCLUDED.false_negatives,
                    weight = EXCLUDED.weight, decay_flag = EXCLUDED.decay_flag, decay_streak = EXCLUDED.decay_streak
                """,
                score.signal_name, score.regime, score.window_end, score.window_size, score.accuracy,
                score.true_positives, score.false_positives, score.true_negatives, score.false_negatives,
                score.weight, score.decay_flag, score.decay_streak
            )
    return len(scores)