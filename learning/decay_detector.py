"""
Detects signal decay and manages weight updates.

Decay logic:
- Accuracy < DECAY_THRESHOLD for DECAY_PERSISTENCE consecutive windows → weight = DECAY_WEIGHT
- Accuracy recovers above RECOVERY_THRESHOLD → weight = 1.0, streak resets

Weight multipliers are used by M4/M6 feature assembly to downweight
signals that no longer predict well in a regime.
"""
import logging
from typing import Optional
import asyncpg

logger = logging.getLogger("decay_detector")

DECAY_THRESHOLD      = 0.45   # accuracy below this starts decay streak
RECOVERY_THRESHOLD   = 0.55   # accuracy above this clears decay
DECAY_PERSISTENCE    = 3      # consecutive bad windows to trigger decay
DECAY_WEIGHT         = 0.1    # weight for decayed signals
NORMAL_WEIGHT        = 1.0

async def get_recent_scores(pool: asyncpg.Pool, signal_name: str, regime: str, n: int = 5) -> list[dict]:
    """Fetch the last N scores for this signal/regime pair, newest first."""
    rows = await pool.fetch(
        """
        SELECT window_end, accuracy, weight, decay_flag, decay_streak
        FROM signal_scores
        WHERE signal_name = $1 AND regime = $2
        ORDER BY window_end DESC
        LIMIT $3
        """,
        signal_name, regime, n,
    )
    return [dict(r) for r in rows]

async def update_decay_state(pool: asyncpg.Pool, signal_name: str, regime: str, new_accuracy: float) -> tuple[float, bool, int]:
    """
    Update decay state for this signal/regime based on new accuracy.
    Returns (new_weight, decay_flag, decay_streak).
    """
    recent = await get_recent_scores(pool, signal_name, regime, n=DECAY_PERSISTENCE)
    
    if not recent:
        # First score for this signal/regime
        return NORMAL_WEIGHT, False, 0
        
    # Current state from most recent score
    prev = recent[0]
    prev_streak = int(prev["decay_streak"] or 0)
    prev_decay  = bool(prev["decay_flag"])
    
    # Check if new accuracy continues or breaks a decay streak
    if new_accuracy < DECAY_THRESHOLD:
        decay_streak = prev_streak + 1
    elif new_accuracy >= RECOVERY_THRESHOLD:
        decay_streak = 0
    else:
        # Between thresholds — hold current streak
        decay_streak = prev_streak
        
    # Apply decay if streak exceeds persistence
    if decay_streak >= DECAY_PERSISTENCE:
        weight     = DECAY_WEIGHT
        decay_flag = True
    else:
        weight     = NORMAL_WEIGHT
        decay_flag = False
        
    # Log transitions
    if decay_flag and not prev_decay:
        logger.warning(
            f"SIGNAL DECAY: {signal_name} in {regime} — "
            f"accuracy={new_accuracy:.3f} for {decay_streak} windows → weight={weight}"
        )
    elif not decay_flag and prev_decay:
        logger.info(
            f"Signal recovered: {signal_name} in {regime} — "
            f"accuracy={new_accuracy:.3f} → weight={weight}"
        )
        
    return weight, decay_flag, decay_streak

async def apply_decay_detection(pool: asyncpg.Pool, scores: list) -> list:
    """
    Apply decay detection to a batch of new scores.
    Modifies score.weight, score.decay_flag, score.decay_streak in place.
    """
    for score in scores:
        weight, decay_flag, decay_streak = await update_decay_state(
            pool, score.signal_name, score.regime, score.accuracy,
        )
        score.weight       = weight
        score.decay_flag   = decay_flag
        score.decay_streak = decay_streak
        
    return scores