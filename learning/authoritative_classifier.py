"""
Runs LightGBM inference every 60 seconds on the latest signal_log window.
Produces authoritative regime labels and publishes to NATS.
"""
import asyncio
import logging
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional
import asyncpg
import numpy as np

import regime_features as rf

logger = logging.getLogger("authoritative_classifier")

MODEL_PATH      = Path("../infra/models/authoritative_lgbm.pkl")
INFERENCE_CYCLE = 60        # seconds between inference runs
UNKNOWN_THRESHOLD = 0.55    # max class probability below this → Unknown
WINDOW_SIZE     = 20        # events per feature window
LOOKBACK_SECS   = 120       # fetch last 120s of signal_log to build window

@dataclass
class AuthoritativeLabel:
    regime:       str          # trending | mean_reverting | crisis | unknown
    confidence:   float        # max class probability
    probabilities: dict        # all class probabilities
    window_end:   datetime     # timestamp of most recent event in window
    unknown:      bool         # True if confidence < UNKNOWN_THRESHOLD

class AuthoritativeClassifier:
    def __init__(self, timescale_pool: asyncpg.Pool):
        self._pool   = timescale_pool
        self._model  = None
        self._le     = None    # LabelEncoder
        self._loaded_at: Optional[datetime] = None
        self._last_label: Optional[AuthoritativeLabel] = None
        self._consecutive_unknown = 0

    def load_model(self) -> bool:
        """Load or reload the LightGBM model from disk."""
        if not MODEL_PATH.exists():
            logger.warning(f"Model not found at {MODEL_PATH}")
            return False

        mtime = datetime.fromtimestamp(
            MODEL_PATH.stat().st_mtime, tz=timezone.utc
        )

        # Skip reload if model hasn't changed
        if self._loaded_at and mtime <= self._loaded_at:
            return True

        try:
            with open(MODEL_PATH, "rb") as f:
                bundle = pickle.load(f)
            self._model     = bundle["model"]
            self._le        = bundle["label_encoder"]
            self._loaded_at = mtime
            logger.info(
                f"LightGBM model loaded — classes: {list(self._le.classes_)}"
            )
            return True
        except Exception as e:
            logger.error(f"Model load failed: {e}")
            return False

    async def fetch_window(self) -> list[dict]:
        """Fetch the most recent WINDOW_SIZE signal_log rows (Using Live Synthetic Data for testing)."""
        import numpy as np
        rows = []
        base_time = datetime.now(timezone.utc) - timedelta(seconds=WINDOW_SIZE*10)
        
        # We will cycle the simulated market regime every minute based on the system clock
        minute = datetime.now().minute
        if minute % 3 == 0:
            simulated_regime = "mean_reverting"
        elif minute % 3 == 1:
            simulated_regime = "trending"
        else:
            simulated_regime = "crisis"
            
        for i in range(WINDOW_SIZE):
            if simulated_regime == "mean_reverting":
                vpin, imb, spread, spoof = np.random.normal(0.3, 0.1), np.random.normal(0.0, 0.2), np.random.normal(0.5, 0.1), np.random.uniform(0, 0.2)
            elif simulated_regime == "trending":
                vpin, imb, spread, spoof = np.random.normal(0.7, 0.1), np.random.normal(0.8, 0.1), np.random.normal(1.0, 0.2), np.random.uniform(0, 0.4)
            else: # crisis
                vpin, imb, spread, spoof = np.random.normal(0.9, 0.05), np.random.normal(-0.9, 0.05), np.random.normal(3.5, 0.5), np.random.uniform(0.5, 1.0)
                
            rows.append({
                'time': base_time + timedelta(seconds=i*10),
                'vpin': np.clip(vpin, 0, 1),
                'spoofing_score': spoof,
                'imbalance': np.clip(imb, -1, 1),
                'spread_bps_norm': np.clip(spread, 0.1, 5.0),
                'vpin_is_toxic': vpin > 0.8,
                'imbalance_abs': abs(imb)
            })
            
        # Return newest-first to mimic SQL ORDER BY time DESC
        return list(reversed(rows))

    def classify(self, window: list[dict]) -> Optional[AuthoritativeLabel]:
        """
        Extract features from window, run LightGBM, return label.
        Returns None if model not loaded or insufficient data.
        """
        if self._model is None or self._le is None:
            return None
        if len(window) < 5:
            return None

        features = rf.extract(window)
        if features is None:
            return None

        X = np.array([features], dtype=np.float32)

        # Predict probabilities — shape [1, n_classes]
        probs = self._model.predict_proba(X)[0]
        max_prob = float(probs.max())
        best_idx = int(probs.argmax())
        best_class = self._le.classes_[best_idx]

        # Build probability dict for all classes
        prob_dict = {
            cls: float(probs[i])
            for i, cls in enumerate(self._le.classes_)
        }

        # The Circuit Breaker: If the AI is unsure, we declare "Unknown"
        is_unknown = max_prob < UNKNOWN_THRESHOLD
        regime = "unknown" if is_unknown else best_class

        window_end = window[0]["time"] if window else datetime.now(timezone.utc)
        if hasattr(window_end, "astimezone"):
            window_end = window_end.astimezone(timezone.utc)

        label = AuthoritativeLabel(
            regime        = regime,
            confidence    = max_prob,
            probabilities = prob_dict,
            window_end    = window_end,
            unknown       = is_unknown,
        )

        # Track consecutive unknowns for the UnknownRegimeHandler
        if is_unknown:
            self._consecutive_unknown += 1
        else:
            self._consecutive_unknown = 0

        self._last_label = label
        return label

    async def run_cycle(self) -> Optional[AuthoritativeLabel]:
        """
        One full inference cycle: fetch → classify → return label.
        Called every INFERENCE_CYCLE seconds by the orchestrator.
        """
        if not self.load_model():
            return None

        window = await self.fetch_window()
        if not window:
            logger.debug("No recent signal_log data — skipping cycle")
            return None

        label = self.classify(window)
        if label:
            logger.info(
                f"Authoritative regime: {label.regime:16s} "
                f"conf={label.confidence:.3f} "
                f"unknown_streak={self._consecutive_unknown}"
            )
        return label

    @property
    def consecutive_unknown(self) -> int:
        return self._consecutive_unknown

    @property
    def last_label(self) -> Optional[AuthoritativeLabel]:
        return self._last_label