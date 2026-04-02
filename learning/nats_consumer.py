"""
nats_consumer.py — Development Observation Stream Inspector
============================================================

A lightweight debugging utility that subscribes to the live
`observations.microstructure.BTC-USD` NATS JetStream subject and prints a
summary of every 100th event to stdout.

This script is NOT part of the production data pipeline — it exists as a
developer tool to verify that:
    1. The Witness Node (monitoring/) is producing events on the correct subject.
    2. The commitment hash chain is advancing correctly (each hash is 8 char prefix).
    3. Event fields (timestamp, asset_id, regime_hint, confidence) are well-formed.

Usage:
    python learning/nats_consumer.py

Requirements:
    - NATS server running at nats://localhost:4222 (via `docker compose up`)
    - Witness Node process running and connected to Binance WebSocket

Output format (every 100th message):
    [  100] ts=<ns> asset=BTC-USD regime=unknown conf=0.50 fv=v1.0 hash=abcd1234...
"""

import asyncio
import json
import nats


async def main():
    """
    Main coroutine — subscribes to the microstructure observation stream
    and prints a diagnostic summary every 100 messages.

    Uses a JetStream durable consumer named "learning-consumer" so that if this
    script restarts, it resumes from where it left off rather than re-reading
    all historical messages.
    """
    # Connect to the local NATS cluster
    nc = await nats.connect("nats://localhost:4222")
    js = nc.jetstream()

    # Subscribe with a durable consumer to preserve position across restarts
    sub = await js.subscribe(
        "observations.microstructure.BTC-USD",
        durable="learning-consumer",
    )
    
    print("Listening on observations.microstructure.BTC-USD ...")
    count = 0
    
    async for msg in sub.messages:
        # Acknowledge each message so NATS advances the consumer offset
        await msg.ack()
        event = json.loads(msg.data)
        count += 1
        
        # Decode the raw commitment_hash bytes for display (first 8 hex chars)
        curr_hash_bytes = bytes(event["commitment_hash"])
        hash_hex = curr_hash_bytes.hex()
        
        # Log a one-liner summary every 100 messages to avoid terminal flooding
        if count % 100 == 0:
            print(
                f"[{count:>6}] "
                f"ts={event['timestamp_ns']} "
                f"asset={event['asset_id']} "
                f"regime={event['regime_hint']} "
                f"conf={event['confidence']:.2f} "
                f"fv={event['feature_version']} "
                f"hash={hash_hex[:8]}..."
            )


if __name__ == "__main__":
    asyncio.run(main())