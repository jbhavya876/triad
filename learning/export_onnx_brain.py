"""
export_onnx_brain.py — ONNX Decision Model Exporter
======================================================

Trains a scikit-learn Random Forest classifier and exports it to ONNX format
for consumption by the Rust fast-path ONNX Brain (`fast-path/src/onnx_engine.rs`).

The model takes 5 features as input and predicts a trade direction (flat/long/short):

    Features (5):
        [0] spread       — Bid-ask spread from the order book (USD)
        [1] imbalance    — Top-5 level order book imbalance [0, 1]
        [2] spoofing     — Volume cancelled near top-of-book this tick
        [3] vpin         — Rolling VPIN (informed order flow proxy) [0, 1]
        [4] knn_win_rate — Historical KNN win-rate from the MemoryBank [0, 1]

    Output Classes:
        0 = flat   (no trade — hold cash)
        1 = long   (buy at best ask)
        2 = short  (sell at best bid)

The training data is currently synthetic/hand-crafted to encode basic priors.
In production this should be replaced with labeled episodes from Postgres.

ONNX Export Note:
    The `zipmap=False` option is required to emit raw int64 class labels as the
    output tensor. Without it, skl2onnx wraps the output in a ZipMap operator
    (output becomes a list of dicts), which the Rust ort library cannot extract
    with `try_extract::<i64>()`.

Dependencies:
    pip install scikit-learn skl2onnx numpy

Usage:
    python learning/export_onnx_brain.py
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from pathlib import Path

# Output path — relative to the repo root (run from repo root or learning/ directory)
ONNX_OUT_PATH = Path("../infra/models/onnx/decision_brain.onnx")


def export_model():
    """ 
    Trains a Random Forest on synthetic data and exports it to ONNX.

    Training Data Rationale:
    ─────────────────────────
    Each row encodes a market microstructure scenario and its expected direction:
    
        Class 1 (LONG):
            [0.01, 0.95, 0.0, 0.4, 0.8]  — High imbalance + good historical win-rate
            [0.01, 0.85, 0.0, 0.6, 0.6]  — Good imbalance + moderate VPIN, decent history
        
        Class 2 (SHORT):
            [0.01, 0.10, 0.0, 0.4, 0.8]  — Low imbalance (sell pressure) + good history
            [0.01, 0.20, 0.0, 0.5, 0.7]  — Same pattern with higher VPIN
            [0.01, 0.50, 6.0, 0.3, 0.6]  — High spoofing (buyers being spoofed → short)
            [0.01, 0.60, 4.0, 0.2, 0.5]  — Moderate spoofing
        
        Class 0 (FLAT):
            [0.01, 0.90, 0.0, 0.4, 0.2]  — Good imbalance BUT poor historical win-rate
            [-0.5, 0.90, 0.0, 0.4, 0.8]  — Negative spread (crossed book) → no trade
            [0.01, 0.50, 0.0, 0.1, 0.5]  — Neutral conditions, low signal conviction
    """
    # ── Synthetic Training Data ────────────────────────────────────────────────
    X_train = np.array([
        # [spread, imbalance, spoofing, vpin, knn_win_rate]
        [0.01, 0.95, 0.0, 0.4, 0.8],  # → LONG:  buy-side pressure, good history
        [0.01, 0.85, 0.0, 0.6, 0.6],  # → LONG:  strong imbalance, moderate VPIN
        [0.01, 0.10, 0.0, 0.4, 0.8],  # → SHORT: sell-side pressure, good history
        [0.01, 0.20, 0.0, 0.5, 0.7],  # → SHORT: low imbalance, moderate signals
        [0.01, 0.50, 6.0, 0.3, 0.6],  # → SHORT: spoofing detected → fade the bids
        [0.01, 0.60, 4.0, 0.2, 0.5],  # → SHORT: moderate spoofing
        [0.01, 0.90, 0.0, 0.4, 0.2],  # → FLAT:  good imbalance BUT poor KNN win-rate
        [-0.5, 0.90, 0.0, 0.4, 0.8],  # → FLAT:  negative spread = crossed book, no trade
        [0.01, 0.50, 0.0, 0.1, 0.5],  # → FLAT:  neutral market, no conviction
    ], dtype=np.float32)

    y_train = np.array([1, 1, 2, 2, 2, 2, 0, 0, 0], dtype=np.int64)

    # ── Model Training ─────────────────────────────────────────────────────────
    # Small forest (10 trees, depth 3) for minimal inference latency on the hot path
    clf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42)
    clf.fit(X_train, y_train)

    # ── ONNX Export ────────────────────────────────────────────────────────────
    # Input: batch of float32 feature vectors with 5 features per row
    initial_type = [('float_input', FloatTensorType([None, 5]))]
    
    # zipmap=False: emit raw int64 class indices instead of [{class: prob}, ...] dicts.
    # This is required for compatibility with `ort`'s `try_extract::<i64>()` in Rust.
    onnx_model = convert_sklearn(
        clf, 
        initial_types=initial_type, 
        target_opset=12,                        # ONNX opset 12 is broadly supported
        options={type(clf): {'zipmap': False}}  # Critical: raw int64 labels, not dicts
    )

    # Write the serialized ONNX protobuf to disk
    ONNX_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ONNX_OUT_PATH, "wb") as f:
        f.write(onnx_model.SerializeToString())
    
    print(f"✅ ONNX Model exported to {ONNX_OUT_PATH}")


if __name__ == "__main__":
    export_model()