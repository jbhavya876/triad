"""
One-time training script: fits LightGBM on synthetic signal_log data.
Run this before starting m8_main.py.
"""
import argparse
import asyncio
import logging
import pickle
from pathlib import Path
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from datetime import datetime, timedelta

import regime_features as rf
import regime_labeler  as rl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train_authoritative")

MODEL_OUT_PATH = Path("../infra/models/authoritative_lgbm.pkl")
WINDOW_SIZE    = 20
STRIDE         = 3      
MIN_ROWS       = 2000

def generate_synthetic_data(num_rows: int = 5000) -> list[dict]:
    """Generates synthetic microstructure data to bypass the missing DB table."""
    logger.info(f"Generating {num_rows} synthetic market events...")
    rows = []
    base_time = datetime.utcnow() - timedelta(days=30)
    
    # Let's create realistic market phases
    np.random.seed(42)
    current_regime = "mean_reverting"
    
    for i in range(num_rows):
        # Regime switching logic (every ~500 events)
        if i % 500 == 0:
            current_regime = np.random.choice(["mean_reverting", "trending", "crisis"], p=[0.7, 0.2, 0.1])
            
        if current_regime == "mean_reverting":
            vpin = np.clip(np.random.normal(0.3, 0.1), 0, 1)
            imb = np.clip(np.random.normal(0.0, 0.2), -1, 1)
            spread = np.clip(np.random.normal(0.5, 0.1), 0.1, 5.0)
            spoof = np.random.uniform(0, 0.2)
        elif current_regime == "trending":
            vpin = np.clip(np.random.normal(0.7, 0.1), 0, 1)
            imb = np.clip(np.random.normal(0.8, 0.1) * np.random.choice([-1, 1]), -1, 1)
            spread = np.clip(np.random.normal(1.0, 0.2), 0.1, 5.0)
            spoof = np.random.uniform(0, 0.4)
        else: # crisis
            vpin = np.clip(np.random.normal(0.9, 0.05), 0, 1)
            imb = np.clip(np.random.normal(-0.9, 0.05), -1, 1)
            spread = np.clip(np.random.normal(3.5, 0.5), 0.1, 5.0)
            spoof = np.random.uniform(0.5, 1.0)
            
        toxic = True if vpin > 0.8 else False
            
        rows.append({
            'time': base_time + timedelta(seconds=i*10),
            'vpin': vpin,
            'spoofing_score': spoof,
            'imbalance': imb,
            'spread_bps_norm': spread,
            'vpin_is_toxic': toxic,
            'imbalance_abs': abs(imb)
        })
    return rows

def build_dataset(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, LabelEncoder]:
    X, y = [], []
    for start in range(0, len(rows) - WINDOW_SIZE, STRIDE):
        window = list(reversed(rows[start : start + WINDOW_SIZE]))
        features = rf.extract(window)
        if features is None:
            continue
        label = rl.label(features)
        X.append(features)
        y.append(label)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    logger.info(f"Classes: {list(le.classes_)}")
    return np.array(X), y_enc, le

def train(X: np.ndarray, y_enc: np.ndarray, le: LabelEncoder) -> lgb.LGBMClassifier:
    from collections import Counter
    counts = Counter(le.inverse_transform(y_enc))
    logger.info(f"Class distribution: {dict(counts)}")

    n_total = len(y_enc)
    n_classes = len(le.classes_)
    class_weights = {
        i: n_total / (n_classes * count)
        for i, (cls, count) in enumerate(zip(le.classes_, [counts[c] for c in le.classes_]))
    }

    clf = lgb.LGBMClassifier(
        n_estimators     = 300,
        max_depth        = 5,
        learning_rate    = 0.05,
        num_leaves       = 31,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        class_weight     = class_weights,
        random_state     = 42,
        verbose          = -1,
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accs = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_enc)):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y_enc[train_idx], y_enc[val_idx]
        
        clf.fit(X_tr, y_tr)
        fold_acc = (clf.predict(X_val) == y_val).mean()
        fold_accs.append(fold_acc)
        logger.info(f"  Fold {fold+1}: accuracy={fold_acc:.3f}")
        
    logger.info(f"CV accuracy: {np.mean(fold_accs):.3f} ± {np.std(fold_accs):.3f}")

    clf.fit(X, y_enc)

    importances = clf.feature_importances_
    feature_names = [
        "mean_vpin_5", "mean_vpin_20", "std_vpin_20",
        "mean_imb_5", "std_imb_20", "imb_momentum",
        "mean_spread_5", "mean_spoof_5",
        "vpin_momentum", "mean_vpin_toxic_20",
    ]
    ranked = sorted(zip(feature_names, importances), key=lambda x: -x[1])
    logger.info("Feature importances:")
    for name, imp in ranked:
        logger.info(f"  {name:25s}: {imp:.4f}")

    preds = clf.predict(X)
    logger.info("\n" + classification_report(y_enc, preds, target_names=le.classes_, zero_division=0))
    
    return clf

def save(clf: lgb.LGBMClassifier, le: LabelEncoder, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump({"model": clf, "label_encoder": le}, f)
    logger.info(f"Model saved → {out_path} ({out_path.stat().st_size:,} bytes)")

def main(min_rows: int):
    # Bypass the database and use synthetic data
    rows = generate_synthetic_data(max(5000, min_rows))
    
    X, y_enc, le = build_dataset(rows)
    logger.info(f"Dataset: {len(X)} samples × {X.shape[1]} features")
    
    clf = train(X, y_enc, le)
    save(clf, le, MODEL_OUT_PATH)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-rows", type=int, default=MIN_ROWS)
    args = parser.parse_args()
    main(args.min_rows)