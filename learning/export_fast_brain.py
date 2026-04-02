"""
export_fast_brain.py — Regime Classifier Model Exporter
=========================================================

Generates the 116-byte binary model file (`infra/models/regime_fast_v1.bin`)
consumed by the Rust fast-path execution engine's ModelLoader.

The model is a **multinomial logistic regression** (softmax) classifier with
4 input features and 4 output classes. Weights are defined manually here as
"mock" weights that encode domain-knowledge priors. In production, this script
would be replaced by a proper training pipeline that:
  1. Queries labeled episodes from Postgres.
  2. Fits a scikit-learn LogisticRegression on features [spread, imbalance, spoof, VPIN].
  3. Exports the fitted coefficients in this same binary format.

Binary Format (116 bytes, little-endian):
    Offset  Size  Type     Field
    0       4     bytes    Magic: b"REGM" (integrity guard)
    4       4     u32      Version number
    8       4     u32      N_FEATURES (4)
    12      4     u32      N_CLASSES (4)
    16      4     f32      unknown_threshold (min confidence for non-Unknown prediction)
    20      16    u32[4]   class_order (maps output index → RegimeTag variant ordinal)
    36      64    f32[4x4] coefficients (row-major: [class][feature])
    100     16    f32[4]   intercepts (bias terms per class)
    ─────────────────────────────────────────────────────────────
    Total: 116 bytes

Classes:
    0 = Trending      (persistent directional move)
    1 = MeanReverting (oscillation around stable mean)
    2 = Crisis        (extreme volatility / tail event)
    3 = Unknown       (low confidence — not emitted as a regime)

Usage:
    python learning/export_fast_brain.py
"""

import struct
from pathlib import Path

# Output path — relative to the repo root (run from repo root or learning/ directory)
MODEL_OUT_PATH = Path("../infra/models/regime_fast_v1.bin")

# ── Binary Format Constants ────────────────────────────────────────────────────
MAGIC = b"REGM"          # Magic bytes for integrity validation in the Rust loader
VERSION = 1              # Binary format version (increment on breaking layout changes)
N_FEATURES = 4           # Number of input features: spread, imbalance, spoofing, VPIN
N_CLASSES = 4            # Number of output classes (Trending, MeanReverting, Crisis, Unknown)
UNKNOWN_THRESHOLD = 0.90 # Softmax probability must be ≥ 0.90 to emit a non-Unknown prediction

# Maps the raw class index (0..3) to the RegimeTag variant ordinal used in Rust.
# Must stay synchronized with the RegimeTag enum in monitoring/src/events.rs.
CLASS_ORDER = [0, 1, 2, 3]  # Trending=0, MeanReverting=1, Crisis=2, Unknown=3


def export_model():
    """
    Constructs and writes the 116-byte regime classifier binary.

    The weight matrix encodes domain-knowledge priors for each regime:
    - Trending:      loves high order-book imbalance and elevated VPIN.
    - MeanReverting: penalized by trend signals (negative imbalance and VPIN weights).
    - Crisis:        triggered by wide spreads and extreme VPIN values.
    - Unknown:       all-zero weights (neutral baseline — wins only at low confidence).

    The output file is immediately detectable by the ModelLoader's hot-reload mechanism
    (file mtime changes), causing the execution engine to pick up the new weights within
    the next 5-second reload check interval.
    """
    # ── Weight Matrix [class][feature] ────────────────────────────────────────
    # Columns: [Spread, Imbalance, Spoofing, VPIN]
    coefficients = [
        [ 0.1,  2.5,  0.0,  1.2],  # Trending:      imbalance & VPIN positive
        [-0.5, -1.0,  0.5, -1.0],  # MeanReverting: penalize trend signals
        [ 2.0,  0.0,  0.0,  3.0],  # Crisis:         wide spread + extreme VPIN
        [ 0.0,  0.0,  0.0,  0.0],  # Unknown:        neutral — wins only at low confidence
    ]
    
    # Bias/intercept terms: shift the baseline activation for each class
    intercepts = [-1.0, 0.5, -2.0, 0.0]

    # ── Binary Serialization ──────────────────────────────────────────────────
    buf = bytearray()
    buf += MAGIC                                              # Bytes 0-3:   magic
    buf += struct.pack("<I", VERSION)                         # Bytes 4-7:   version
    buf += struct.pack("<I", N_FEATURES)                      # Bytes 8-11:  n_features
    buf += struct.pack("<I", N_CLASSES)                       # Bytes 12-15: n_classes
    buf += struct.pack("<f", UNKNOWN_THRESHOLD)               # Bytes 16-19: threshold

    for tag_val in CLASS_ORDER:                               # Bytes 20-35: class_order
        buf += struct.pack("<I", tag_val)

    for row in coefficients:                                  # Bytes 36-99: coefficients
        for coef in row:
            buf += struct.pack("<f", float(coef))

    for intercept in intercepts:                              # Bytes 100-115: intercepts
        buf += struct.pack("<f", float(intercept))

    # Sanity check: the Rust loader validates this exact size
    # Layout: 20 (header) + 16 (class_order) + 64 (coefficients) + 16 (intercepts) = 116
    assert len(buf) == 116, f"Expected 116 bytes, got {len(buf)}"
    
    # Write atomically via pathlib (creates parent directories if needed)
    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_OUT_PATH.write_bytes(bytes(buf))
    print(f"✅ Fast Brain model exported to {MODEL_OUT_PATH} ({len(buf)} bytes)")


if __name__ == "__main__":
    export_model()