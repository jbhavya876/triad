//! # Regime Classifier Module
//!
//! Provides a pure, zero-allocation softmax linear classifier that predicts the
//! current market **regime** from a 4-dimensional microstructure feature vector.
//!
//! The classifier is a simple **multinomial logistic regression** (softmax) model
//! whose weights are loaded at runtime from the custom binary format produced by
//! `learning/export_fast_brain.py`. It runs entirely in-process with no heap
//! allocations, keeping inference latency well under 1 microsecond.
//!
//! ## Regimes
//! | Class | [`RegimeTag`]      | Description                        |
//! |-------|--------------------|------------------------------------|
//! |   0   | `Trending`         | Persistent directional momentum    |
//! |   1   | `MeanReverting`    | Oscillation around a stable mean   |
//! |   2   | `Crisis`           | Extreme volatility / tail event    |
//! |   3   | `Unknown`          | Below confidence threshold         |

use monitoring::events::RegimeTag;
use crate::model_loader::{FastClassifierWeights, N_CLASSES, N_FEATURES};

/// Predicts the current market regime using a softmax linear classifier.
///
/// # Algorithm
/// 1. **Logits** — Compute a dot product for each class: `z_c = w_c · x + b_c`.
/// 2. **Softmax** — Convert logits to probabilities with numerical stability via
///    max-subtraction: `p_c = exp(z_c - max(z)) / Σ exp(z_i - max(z))`.
/// 3. **Argmax** — Select the class with the highest probability.
/// 4. **Threshold** — If the winning probability is below `weights.unknown_threshold`,
///    return [`RegimeTag::Unknown`] rather than a low-confidence prediction.
///
/// # Arguments
/// * `features` — A slice of at least [`N_FEATURES`] (4) live signal values:
///   `[spread, imbalance, spoofing_score, VPIN]`.
/// * `weights` — The currently loaded classifier weights from [`ModelLoader`].
///
/// # Returns
/// `(RegimeTag, confidence)` where `confidence` is the softmax probability of the
/// winning class in `[0, 1]`. Returns `(Unknown, 0.0)` if `features.len() < N_FEATURES`.
pub fn predict_regime(features: &[f64], weights: &FastClassifierWeights) -> (RegimeTag, f32) {
    // Guard: return Unknown immediately if the feature vector is too short
    if features.len() < N_FEATURES { return (RegimeTag::Unknown, 0.0); }

    // ── Step 1: Compute logits (z = W·x + b) ──────────────────────────────────
    let mut logits = [0f32; N_CLASSES];
    for cls in 0..N_CLASSES {
        let mut dot = weights.intercepts[cls]; // Start with the bias term
        for feat in 0..N_FEATURES {
            dot += weights.coefficients[cls][feat] * features[feat] as f32;
        }
        logits[cls] = dot;
    }

    // ── Step 2: Numerically stable softmax ────────────────────────────────────
    // Subtracting the max logit prevents exp() overflow while preserving probabilities.
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = [0f32; N_CLASSES];
    let mut sum = 0f32;
    for i in 0..N_CLASSES {
        probs[i] = (logits[i] - max_logit).exp();
        sum += probs[i];
    }
    // Normalize so probabilities sum to 1.0
    for i in 0..N_CLASSES { probs[i] /= sum; }

    // ── Step 3: Argmax — find the class with the highest probability ──────────
    let (best_idx, &best_prob) = probs.iter().enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap()).unwrap();

    // ── Step 4: Confidence threshold — refuse to predict if not confident ─────
    if best_prob < weights.unknown_threshold {
        return (RegimeTag::Unknown, best_prob);
    }

    // Map the raw class index (from `class_order`) to the corresponding RegimeTag
    let tag = match weights.class_order[best_idx] {
        0 => RegimeTag::Trending,
        1 => RegimeTag::MeanReverting,
        2 => RegimeTag::Crisis,
        _ => RegimeTag::Unknown,
    };

    (tag, best_prob)
}

// ─────────────────────────────────────────────────────────────
//  Unit Tests
// ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_loader::FastClassifierWeights;

    /// Constructs a synthetic weights struct where class 0 (Trending) has a massive
    /// intercept bias, making it the overwhelming winner for any non-trivial feature vector.
    fn make_weights(unknown_threshold: f32) -> FastClassifierWeights {
        let mut coefficients = [[0f32; N_FEATURES]; N_CLASSES];
        coefficients[0] = [1.0, 1.0, 1.0, 1.0]; // Trending gets high scores
        let mut intercepts = [0f32; N_CLASSES];
        intercepts[0] = 10.0; // Massive bias toward class 0
        FastClassifierWeights {
            coefficients,
            intercepts,
            class_order: [0, 1, 2, 3],
            unknown_threshold,
        }
    }

    #[test]
    fn test_trending_classification() {
        // Low threshold → classifier should confidently predict Trending
        let weights = make_weights(0.1);
        let features = [0.5, 0.5, 0.5, 0.5];
        let (tag, prob) = predict_regime(&features, &weights);
        assert_eq!(tag, RegimeTag::Trending);
        assert!(prob > 0.9, "Expected high confidence, got {}", prob);
    }

    #[test]
    fn test_unknown_when_below_threshold() {
        // Threshold set impossibly high — even a confident prediction should return Unknown
        let weights = make_weights(0.9999);
        let features = [0.0, 0.0, 0.0, 0.0]; // neutral features → lower confidence
        let (tag, _) = predict_regime(&features, &weights);
        assert_eq!(tag, RegimeTag::Unknown);
    }

    #[test]
    fn test_insufficient_features_returns_unknown() {
        // Feature vector shorter than N_FEATURES → should return Unknown with 0 confidence
        let weights = make_weights(0.1);
        let features = [0.5]; // Only 1 feature, needs N_FEATURES (4)
        let (tag, prob) = predict_regime(&features, &weights);
        assert_eq!(tag, RegimeTag::Unknown);
        assert_eq!(prob, 0.0);
    }
}