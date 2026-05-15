"""
Module 8 & 9 main process. Orchestrates:
  - AuthoritativeClassifier (LightGBM inference every 60s)
  - EpisodeRelabeler (retroactive label correction)
  - SignalScorer & DecayDetector (M9 immune system)
  - ClassifierDistiller (LightGBM → LogReg → M4 binary)
  - UnknownRegimeHandler (Unknown state escalation)
"""
import asyncio
import json
import logging
import os
from datetime import datetime, timezone
import asyncpg
import nats

from authoritative_classifier import AuthoritativeClassifier, INFERENCE_CYCLE
from classifier_distiller      import distill
from regime_relabeler          import EpisodeRelabeler
from unknown_regime_handler    import UnknownRegimeHandler

# --- NEW M9 IMPORTS ---
import signal_scorer
import decay_detector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)-28s %(levelname)s %(message)s",
)
logger = logging.getLogger("m8")

TIMESCALE_DSN = os.getenv("TIMESCALE_DSN", "postgresql://triad:triad@localhost:5433/triad_signals")
POSTGRES_DSN  = os.getenv("POSTGRES_DSN",  "postgresql://triad:triad@localhost:5435/triad")
NATS_URL      = os.getenv("NATS_URL",      "nats://localhost:4222")

DISTILL_EVERY_N_CYCLES = 30

async def ensure_streams(js):
    streams = {
        "REGIME_AUTHORITATIVE": ["regime.authoritative.>"],
        "MODEL_UPDATES":        ["model.updated.>"],
        "UNKNOWN_REGIME":       ["regime.unknown.>"],
    }
    for name, subjects in streams.items():
        try: await js.find_stream(name)
        except Exception:
            await js.add_stream(name=name, subjects=subjects)
            logger.info(f"Created NATS stream: {name}")

async def publish_authoritative_label(js, label, asset_id: str = "BTCUSDT"):
    payload = {
        "asset_id": asset_id, "regime": label.regime, "confidence": label.confidence,
        "probabilities": label.probabilities, "window_end": label.window_end.isoformat(),
        "unknown": label.unknown, "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    await js.publish(f"regime.authoritative.{asset_id}", json.dumps(payload).encode())

async def publish_unknown_escalation(js, handler, asset_id: str = "BTCUSDT"):
    payload = handler.build_escalation_payload()
    await js.publish(f"regime.unknown.{asset_id}", json.dumps(payload).encode())
    logger.warning(f"Unknown regime escalation published — {handler.consecutive_cycles} consecutive cycles")

async def main():
    logger.info("M8/M9 Orchestrator starting")
    ts_pool = await asyncpg.create_pool(TIMESCALE_DSN, min_size=1, max_size=3)
    pg_pool = await asyncpg.create_pool(POSTGRES_DSN,  min_size=2, max_size=5)
    
    nc = await nats.connect(NATS_URL)
    js = nc.jetstream()
    await ensure_streams(js)

    classifier = AuthoritativeClassifier(ts_pool)
    relabeler  = EpisodeRelabeler(pg_pool)
    unk_handler = UnknownRegimeHandler()

    await relabeler.relabel_unlabeled()
    cycle_count = 0

    while True:
        cycle_start = asyncio.get_event_loop().time()
        try:
            label = await classifier.run_cycle()
            if label:
                await publish_authoritative_label(js, label)
                corrections = await relabeler.relabel_batch(label.regime, label.window_end)

                if relabeler.needs_index_rebuild():
                    logger.info(f"Triggering KNN index rebuild ({relabeler._corrections_since_rebuild} corrections)")
                    await js.publish("index.updated", b'{"action":"reload_knn","reason":"regime_corrections"}')
                    relabeler.reset_rebuild_counter()

                # ── M9: SIGNAL MARKETPLACE SCORING ──
                # Runs immediately after history is corrected
                try:
                    for regime in ["trending", "mean_reverting", "crisis"]:
                        scores = await signal_scorer.score_all_signals(pg_pool, regime)
                        if scores:
                            scores = await decay_detector.apply_decay_detection(pg_pool, scores)
                            count = await signal_scorer.write_scores(pg_pool, scores)
                            logger.debug(
                                f"[M9] {regime}: scored {count} signals, "
                                f"avg_acc={sum(s.accuracy for s in scores)/len(scores):.3f}"
                            )
                except Exception as e:
                    logger.error(f"M9 scoring error: {e}", exc_info=True)
                # ────────────────────────────────────

                action = unk_handler.update(label.unknown, label.confidence)
                if action in ["escalate", "notify"]:
                    await publish_unknown_escalation(js, unk_handler)

        except Exception as e:
            logger.error(f"Inference cycle error: {e}", exc_info=True)

        cycle_count += 1
        if cycle_count % DISTILL_EVERY_N_CYCLES == 0:
            logger.info(f"Cycle {cycle_count}: running distillation")
            try:
                success = await distill(nc)
                if success: logger.info("Distillation complete — M4 will hot-reload within 60s")
            except Exception as e:
                logger.error(f"Distillation error: {e}", exc_info=True)

        elapsed = asyncio.get_event_loop().time() - cycle_start
        sleep_for = max(0, INFERENCE_CYCLE - elapsed)
        await asyncio.sleep(sleep_for)

if __name__ == "__main__":
    asyncio.run(main())