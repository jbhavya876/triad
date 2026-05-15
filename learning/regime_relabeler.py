"""
Retroactively corrects episode regime labels.

For each episode where regime_authoritative IS NULL or differs from
regime_at_entry, finds the closest authoritative label by timestamp
and updates the record.

This is the component that makes the training data for M6 and M11
progressively more accurate over time.
"""
import asyncio
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional
import asyncpg

logger = logging.getLogger("regime_relabeler")

# How far back to look for episodes needing relabeling
RELABEL_LOOKBACK_DAYS = 7
# Minimum corrections before triggering KNN index rebuild
REBUILD_THRESHOLD = 20

class EpisodeRelabeler:
    def __init__(self, postgres_pool: asyncpg.Pool):
        self._pool              = postgres_pool
        self._corrections_since_rebuild = 0
        self._total_corrections = 0

    async def relabel_batch(
        self,
        authoritative_regime: str,
        window_end: datetime,
    ) -> int:
        """
        Find episodes opened within ±90 seconds of window_end
        and set regime_authoritative if not already set or if different
        from the current authoritative label.
        Returns count of episodes corrected.
        """
        window_start = window_end - timedelta(seconds=90)
        window_stop  = window_end + timedelta(seconds=90)
        
        async with self._pool.acquire() as conn:
            # Episodes in this time window that need labeling
            episodes = await conn.fetch(
                """
                SELECT id, regime_at_entry, regime_authoritative
                FROM episodes
                WHERE opened_at BETWEEN $1 AND $2
                  AND synthetic = FALSE
                """,
                window_start,
                window_stop,
            )
            
            corrections = 0
            for ep in episodes:
                ep_id             = ep["id"]
                fast_path_regime  = ep["regime_at_entry"]
                current_auth      = ep["regime_authoritative"]
                
                # Skip if already has an authoritative label that matches
                if current_auth == authoritative_regime:
                    continue
                    
                await conn.execute(
                    """
                    UPDATE episodes
                    SET regime_authoritative = $1
                    WHERE id = $2
                    """,
                    authoritative_regime,
                    ep_id,
                )
                corrections += 1
                
                # Log when fast path was wrong
                if fast_path_regime != authoritative_regime:
                    logger.debug(
                        f"Corrected episode {ep_id}: "
                        f"fast_path={fast_path_regime} → "
                        f"authoritative={authoritative_regime}"
                    )
                    
        if corrections > 0:
            self._corrections_since_rebuild += corrections
            self._total_corrections         += corrections
            logger.info(
                f"Relabeled {corrections} episodes "
                f"(total={self._total_corrections}, "
                f"since_rebuild={self._corrections_since_rebuild})"
            )
            
        return corrections

    async def relabel_unlabeled(self) -> int:
        """
        On startup or periodic sweep: set regime_authoritative = regime_at_entry
        for any episodes that have no authoritative label at all.
        This is a fallback — M4's label is better than NULL.
        """
        async with self._pool.acquire() as conn:
            result = await conn.execute(
                """
                UPDATE episodes
                SET regime_authoritative = regime_at_entry
                WHERE regime_authoritative IS NULL
                  AND synthetic = FALSE
                  AND closed_at > NOW() - INTERVAL '7 days'
                """,
            )
            
        count = int(result.split()[-1])
        if count > 0:
            logger.info(f"Fallback labeled {count} episodes with fast-path regime")
            
        return count

    def needs_index_rebuild(self) -> bool:
        """True if enough corrections have accumulated to warrant KNN rebuild."""
        return self._corrections_since_rebuild >= REBUILD_THRESHOLD

    def reset_rebuild_counter(self):
        self._corrections_since_rebuild = 0

    async def correction_stats(self) -> dict:
        """Query correction accuracy — how often did M4 agree with M8?"""
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (
                        WHERE regime_at_entry = regime_authoritative
                    ) AS agreed,
                    COUNT(*) FILTER (
                        WHERE regime_authoritative IS NOT NULL
                          AND regime_at_entry != regime_authoritative
                    ) AS corrected
                FROM episodes
                WHERE synthetic = FALSE
                  AND regime_authoritative IS NOT NULL
                  AND closed_at > NOW() - INTERVAL '7 days'
                """
            )
            
        total     = row["total"]    or 0
        agreed    = row["agreed"]   or 0
        corrected = row["corrected"] or 0
        
        return {
            "total":      total,
            "agreed":     agreed,
            "corrected":  corrected,
            "agreement_rate": agreed / total if total > 0 else 0.0,
        }