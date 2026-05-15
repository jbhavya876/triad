"""
Manages the Unknown regime state.

When M8 classifies Unknown for an extended period (> 30 consecutive minutes),
it signals the experiencing process to dispatch a contrastive replay batch
and flags current episodes as high-priority regime boundary candidates.

Unknown is a discovery state — it means the market is doing something
the system hasn't seen before.
"""
import logging
from datetime import datetime, timezone

logger = logging.getLogger("unknown_regime_handler")

# 30 consecutive minutes at 60s cycle = 30 cycles
UNKNOWN_ESCALATION_CYCLES = 30
# After escalation, notify every N additional cycles (avoid spam)
ESCALATION_NOTIFY_EVERY   = 10

class UnknownRegimeHandler:
    def __init__(self):
        self._consecutive_unknown  = 0
        self._escalated            = False
        self._escalation_notify_count = 0

    def update(self, is_unknown: bool, confidence: float) -> str:
        """
        Update unknown streak counter. Returns action string:
          'none'       — no action needed
          'escalate'   — first escalation threshold crossed
          'notify'     — periodic notification after escalation
        """
        if not is_unknown:
            if self._consecutive_unknown > 0:
                logger.info(
                    f"Unknown streak ended after {self._consecutive_unknown} cycles"
                )
            # Reset state
            self._consecutive_unknown  = 0
            self._escalated            = False
            self._escalation_notify_count = 0
            return "none"

        self._consecutive_unknown += 1
        
        # Trigger the initial escalation
        if self._consecutive_unknown == UNKNOWN_ESCALATION_CYCLES:
            self._escalated = True
            logger.warning(
                f"Unknown regime for {self._consecutive_unknown} consecutive "
                f"cycles (~{self._consecutive_unknown} minutes) — escalating"
            )
            return "escalate"

        # Periodically remind the system we are still flying blind
        if self._escalated:
            self._escalation_notify_count += 1
            if self._escalation_notify_count % ESCALATION_NOTIFY_EVERY == 0:
                return "notify"

        return "none"

    def build_escalation_payload(self) -> dict:
        """Builds the JSON payload to blast over NATS when escalating."""
        return {
            "event":              "unknown_regime_escalation",
            "consecutive_cycles": self._consecutive_unknown,
            "duration_minutes":   self._consecutive_unknown,
            "timestamp":          datetime.now(timezone.utc).isoformat(),
            "action_required":    "contrastive_replay",
        }

    @property
    def is_in_unknown(self) -> bool:
        return self._consecutive_unknown > 0

    @property
    def consecutive_cycles(self) -> int:
        return self._consecutive_unknown