"""
episode_store.py — Slow-Path Episode Archiver
==============================================

This is the "Slow Path" worker that bridges the real-time execution engine and the
persistent Postgres database. It runs as a long-lived process, consuming closed trade
episodes from NATS JetStream and storing them with their full market context in Postgres.

Architecture:
    Fast-Path Engine
        └─ publishes ClosedEpisode → NATS JetStream (subject: episodes.closed.BTC-USD)
                └─ this worker consumes, enriches, and archives to Postgres
                        └─ used by MemoryBank (HNSW index) for KNN win-rate queries

The context_vector stored in Postgres is a 128-dimensional pgvector embedding derived
from the 4 live microstructure signals. The remaining 124 dimensions are currently zeroed
(with a tiny noise perturbation) to preserve the schema for future multi-signal expansion.

Dependencies:
    pip install asyncpg nats-py numpy

Usage:
    python experiencing/episode_store.py
"""

import asyncio
import json
import asyncpg
import numpy as np
import nats
from nats.js.errors import NotFoundError  
from datetime import datetime, timezone

# PostgreSQL connection string matching the infra/docker-compose.yml configuration
DB_DSN = "postgres://triad:triad@localhost:5435/triad"


async def init_db():
    """
    Establishes a persistent asyncpg connection to Postgres.

    Returns:
        asyncpg.Connection: an open database connection.
    """
    print("Connecting to Postgres...")
    return await asyncpg.connect(DB_DSN)


def create_dummy_context_vector(signals):
    """
    Builds a 128-dimensional context vector for pgvector storage.

    The first `len(signals)` dimensions are populated with the actual live
    microstructure signal values (spread, imbalance, spoofing, VPIN). The
    remaining dimensions are zeroed, then a tiny Gaussian noise (σ=0.01) is
    added across all dimensions to prevent exact duplicate vectors — this keeps
    the HNSW index well-formed and avoids degenerate nearest-neighbour results.

    Args:
        signals (list[float]): The signal_vector from the entry ObservationEvent.
                               Active indices: [0]=spread, [1]=imbalance,
                               [2]=spoofing, [3]=VPIN.

    Returns:
        str: pgvector literal string in the format "[f1,f2,...,f128]".
    """
    vector = np.zeros(128, dtype=np.float32)
    for i, val in enumerate(signals):
        if i < 128:
            vector[i] = val
    # Add tiny noise to prevent exact duplicates in the HNSW index
    vector += np.random.normal(0, 0.01, 128)
    return "[" + ",".join(map(str, vector.tolist())) + "]"


async def main():
    """
    Main coroutine — connects to Postgres and NATS, then processes closed episodes
    from NATS JetStream in a durable subscription loop.

    JetStream provides at-least-once delivery guarantees: if this process crashes,
    unacknowledged messages will be redelivered on restart (via the durable consumer
    name "episode-archiver").
    """
    conn = await init_db()
    
    print("Connecting to NATS...")
    nc = await nats.connect("nats://localhost:4222")
    js = nc.jetstream()

    # Idempotently ensure the CLOSED_EPISODES JetStream stream exists.
    # The fast-path publishes to this stream; creating it here if missing
    # prevents race conditions on first startup.
    print("Checking JetStream configuration...")
    try:
        await js.stream_info("CLOSED_EPISODES")
        print("Stream 'CLOSED_EPISODES' found.")
    except NotFoundError:
        print("Stream not found. Provisioning 'CLOSED_EPISODES'...")
        await js.add_stream(name="CLOSED_EPISODES", subjects=["episodes.closed.>"])

    print("Subscribing to episodes.closed.BTC-USD...")
    # Durable consumer: "episode-archiver" ensures this worker resumes from
    # the last acknowledged message after a crash or restart.
    sub = await js.subscribe("episodes.closed.BTC-USD", durable="episode-archiver")

    print("Episode Store Worker Live. Waiting for closed trades...")

    async for msg in sub.messages:
        # Acknowledge immediately so NATS knows we have the message.
        # The INSERT below is idempotent on the UUID primary key, so
        # at-least-once delivery does not cause duplicate rows.
        await msg.ack()
        episode = json.loads(msg.data)
        
        # Extract the ObservationEvent snapshot captured at trade entry
        obs = episode['entry_observation']
        
        # Build the 128-dim context vector from the 4 live signals
        vector_str = create_dummy_context_vector(obs['signal_vector'])
        
        # Convert nanosecond timestamps to Python datetime objects for Postgres
        opened_at = datetime.fromtimestamp(episode['opened_at_ns'] / 1e9, tz=timezone.utc)
        closed_at = datetime.fromtimestamp(episode['closed_at_ns'] / 1e9, tz=timezone.utc)
        duration_s = (closed_at - opened_at).total_seconds()

        try:
            await conn.execute(
                """
                INSERT INTO episodes (
                    id, asset_id, opened_at, closed_at, regime_at_entry, 
                    active_signals, signal_snapshot, feature_version, 
                    context_vector, direction, size_pct, confidence, 
                    outcome_pnl, outcome_duration_s, max_adverse_excursion
                ) VALUES (
                    $1, $2, $3, $4, $5, 
                    $6, $7, $8, 
                    $9::vector, $10, $11, $12, 
                    $13, $14, $15
                )
                """,
                episode['id'],           # $1  UUID primary key
                episode['asset_id'],     # $2  e.g. "BTC-USD"
                opened_at,               # $3
                closed_at,               # $4
                obs['regime_hint'],      # $5  fast-path regime guess at entry
                # Active signal names — used by the slow-path for feature importance analysis
                ['spread', 'imbalance', 'spoof', 'vpin'],   # $6
                # Entry/exit prices stored as JSONB for ad-hoc querying
                json.dumps({"entry_price": episode['entry_price'], "exit_price": episode['exit_price']}), # $7
                obs['feature_version'],  # $8  schema version tag
                vector_str,              # $9  128-dim pgvector embedding
                episode['direction'],    # $10 "long" | "short"
                1.0,                     # $11 size_pct (full position, 1 BTC paper)
                obs['confidence'],       # $12 classifier confidence at entry
                float(episode['realized_pnl']),           # $13 actual P&L in USD
                int(duration_s),         # $14 trade duration in seconds
                float(episode['max_adverse_excursion'])   # $15 worst drawdown seen
            )
            print(f"Archived Episode {episode['id'][:8]} | PnL: ${episode['realized_pnl']:.2f} | Vector Inserted")
        except Exception as e:
            print(f"Failed to insert episode into Postgres: {e}")


if __name__ == "__main__":
    asyncio.run(main())