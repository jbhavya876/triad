"""
Fetches current signal weights from signal_scores table.
Used by M4 training and M6 training to apply dynamic feature weighting.
"""
import asyncio
import logging
from typing import Optional
import asyncpg

logger = logging.getLogger("signal_weights")

CACHE_TTL_SECONDS = 300   # refresh weights every 5 minutes
_cache: dict[tuple[str, str], float] = {}   # (signal, regime) -> weight
_last_refresh: Optional[float] = None

async def get_weights(pool: asyncpg.Pool, regime: str) -> dict[str, float]:
    """Get current weights for all signals in a regime. Cached for 5 mins."""
    global _last_refresh, _cache
    now = asyncio.get_event_loop().time()
    
    if _last_refresh and (now - _last_refresh) < CACHE_TTL_SECONDS:
        return {sig: _cache.get((sig, regime), 1.0) for sig in [
            "vpin", "spoofing", "imbalance", "spread_norm", "vpin_toxic", "imbalance_abs"
        ]}
        
    rows = await pool.fetch(
        """
        SELECT DISTINCT ON (signal_name, regime)
            signal_name, regime, weight
        FROM signal_scores
        WHERE regime = $1
        ORDER BY signal_name, regime, window_end DESC
        """,
        regime,
    )
    
    for row in rows:
        _cache[(row["signal_name"], row["regime"])] = float(row["weight"])
        
    _last_refresh = now
    return {sig: _cache.get((sig, regime), 1.0) for sig in [
        "vpin", "spoofing", "imbalance", "spread_norm", "vpin_toxic", "imbalance_abs"
    ]}

def apply_weights_to_features(features: list[float], weights: dict[str, float]) -> list[float]:
    """
    Apply signal weights to a 10-dim regime feature vector.
    Layout: [mean_vpin_5, mean_vpin_20, std_vpin_20, mean_imb_5, std_imb_20,
             imb_momentum, mean_spread_5, mean_spoof_5, vpin_momentum, mean_vpin_toxic_20]
    """
    weighted = features.copy()
    
    w_vpin = weights.get("vpin", 1.0)
    weighted[0] *= w_vpin
    weighted[1] *= w_vpin
    weighted[2] *= w_vpin
    weighted[8] *= w_vpin
    
    w_imb = weights.get("imbalance", 1.0)
    weighted[3] *= w_imb
    weighted[4] *= w_imb
    weighted[5] *= w_imb
    
    weighted[6] *= weights.get("spread_norm", 1.0)
    weighted[7] *= weights.get("spoofing", 1.0)
    weighted[9] *= weights.get("vpin_toxic", 1.0)
    
    return weighted