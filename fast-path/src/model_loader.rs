//! # Model Loader Module
//!
//! Handles loading and **hot-reloading** of the fast-path regime classifier binary.
//!
//! The regime model (`regime_fast_v1.bin`) is a compact 116-byte binary file exported
//! by `learning/export_fast_brain.py`. The [`ModelLoader`] watches the file's mtime
//! and reloads it automatically when the Python training pipeline writes a new version,
//! allowing the AI brain to be updated without restarting the execution engine.
//!
//! ## Binary Format (116 bytes, little-endian)
//! ```text
//! Offset  Size  Field
//! 0       4     Magic bytes: b"REGM"
//! 4       4     Version (u32)
//! 8       4     N_FEATURES (u32) — currently 4
//! 12      4     N_CLASSES (u32)  — currently 4
//! 16      4     unknown_threshold (f32)
//! 20      16    class_order: [u32; 4]      — maps class index → RegimeTag variant
//! 36      64    coefficients: [f32; 4×4]   — row-major (class × feature)
//! 100     16    intercepts: [f32; 4]
//! ──────────────────────────────────────────────
//!         116 bytes total
//! ```

use anyhow::{bail, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use tracing::{info, warn};

/// Number of input features accepted by the classifier: [spread, imbalance, spoofing, VPIN].
pub const N_FEATURES: usize = 4;

/// Number of output classes: [Trending, MeanReverting, Crisis, Unknown].
pub const N_CLASSES: usize = 4;

/// Magic bytes that must appear at offset 0 of a valid model file.
/// Used to quickly reject corrupted or wrong-type files without parsing.
pub const MAGIC: &[u8; 4] = b"REGM";

/// The deserialized, in-memory representation of the regime classifier weights.
///
/// Produced by [`ModelLoader::load`] and consumed by [`predict_regime`][crate::classifier::predict_regime].
#[derive(Debug, Clone)]
pub struct FastClassifierWeights {
    /// Weight matrix: `coefficients[class][feature]` — the slope term for each class-feature pair.
    pub coefficients: [[f32; N_FEATURES]; N_CLASSES],
    /// Bias vector: `intercepts[class]` — the intercept / offset for each class.
    pub intercepts: [f32; N_CLASSES],
    /// Maps the classifier's raw output indices to [`RegimeTag`] variant ordinals.
    /// For example, `class_order[0] = 0` means index 0 → `RegimeTag::Trending`.
    pub class_order: [u32; N_CLASSES],
    /// Minimum softmax probability required for a prediction to be considered confident.
    /// Predictions below this threshold are surfaced as `RegimeTag::Unknown`.
    pub unknown_threshold: f32,
}

/// Watches a regime model binary file and hot-reloads it when the file changes.
///
/// On each call to [`ModelLoader::check_and_reload`], the file's modification time is
/// compared against the last known mtime. If it has changed (or this is the first load),
/// the file is re-parsed and the in-memory weights are updated — all without stopping
/// the execution engine's main event loop.
pub struct ModelLoader {
    /// Absolute path to the `.bin` model file being watched.
    path: PathBuf,
    /// The file modification time at the time of the last successful load.
    /// `None` means the file has never been loaded successfully.
    last_mtime: Option<SystemTime>,
    /// The currently loaded classifier weights, ready for use by the classifier.
    /// `None` until the first successful load.
    pub weights: Option<FastClassifierWeights>,
}

impl ModelLoader {
    /// Creates a new [`ModelLoader`] pointing to the specified model file path.
    ///
    /// The file is NOT loaded on construction — call [`check_and_reload`][ModelLoader::check_and_reload]
    /// to perform the initial load.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            last_mtime: None,
            weights: None,
        }
    }

    /// Checks whether the model file has been updated and reloads if necessary.
    ///
    /// Compares the file's current `mtime` against `self.last_mtime`. A reload is
    /// triggered if: (a) this is the first call, or (b) the file has been modified.
    ///
    /// If the file is missing or unreadable, a warning is logged and the previous
    /// weights (if any) are kept. This ensures the engine continues running even
    /// if the file is temporarily unavailable during a training pipeline write.
    ///
    /// # Returns
    /// * `true` — A new model was loaded and `self.weights` has been updated.
    /// * `false` — No change detected, or load failed (previous weights retained).
    pub fn check_and_reload(&mut self) -> bool {
        let mtime = match fs::metadata(&self.path).and_then(|m| m.modified()) {
            Ok(t) => t,
            Err(e) => {
                // Log a warning but do NOT crash — the training pipeline may still be writing
                warn!("Waiting for AI model at {:?}: {}", self.path, e);
                return false;
            }
        };

        // No change in mtime → skip reload to avoid unnecessary file I/O
        if self.last_mtime == Some(mtime) {
            return false;
        }

        match self.load() {
            Ok(w) => {
                self.weights = Some(w);
                self.last_mtime = Some(mtime);
                info!("🧠 Fast Brain hot-reloaded from {:?}", self.path);
                true
            }
            Err(e) => {
                warn!("Failed to reload model: {}", e);
                false // Keep whatever weights we had before
            }
        }
    }

    /// Reads and deserializes the binary model file into [`FastClassifierWeights`].
    ///
    /// Validates the magic bytes and exact byte length before parsing to prevent
    /// crashes from corrupted or truncated files. Offsets are hard-coded to match
    /// the layout produced by `learning/export_fast_brain.py`.
    ///
    /// # Binary Layout
    /// See the [module-level documentation][super] for the full byte-offset table.
    ///
    /// # Errors
    /// Returns `Err` if the file cannot be read, is not exactly 116 bytes,
    /// or does not begin with the `b"REGM"` magic sequence.
    fn load(&self) -> Result<FastClassifierWeights> {
        let data = fs::read(&self.path)?;

        // Validate the fixed binary size (ensures all expected field slices exist)
        if data.len() != 116 { bail!("Invalid byte size. Expected 116, got {}", data.len()); }

        // Validate magic header to guard against loading wrong file types
        if &data[0..4] != MAGIC { bail!("Invalid magic bytes"); }

        // Parse the confidence threshold (f32 at offset 16)
        let unknown_threshold = f32::from_le_bytes(data[16..20].try_into()?);
        
        // Parse the class-to-regime mapping array (4 × u32, starting at offset 20)
        let mut class_order = [0u32; N_CLASSES];
        for i in 0..N_CLASSES {
            class_order[i] = u32::from_le_bytes(data[20 + i * 4..24 + i * 4].try_into()?);
        }

        // Parse the weight matrix (4 × 4 × f32, starting at offset 36, row-major)
        let mut coefficients = [[0f32; N_FEATURES]; N_CLASSES];
        let coef_offset = 36;
        for cls in 0..N_CLASSES {
            for feat in 0..N_FEATURES {
                let off = coef_offset + (cls * N_FEATURES + feat) * 4;
                coefficients[cls][feat] = f32::from_le_bytes(data[off..off + 4].try_into()?);
            }
        }

        // Parse the bias/intercept vector (4 × f32, immediately after coefficients)
        let mut intercepts = [0f32; N_CLASSES];
        let int_offset = 36 + N_CLASSES * N_FEATURES * 4;
        for i in 0..N_CLASSES {
            intercepts[i] = f32::from_le_bytes(data[int_offset + i * 4..int_offset + i * 4 + 4].try_into()?);
        }

        Ok(FastClassifierWeights { coefficients, intercepts, class_order, unknown_threshold })
    }
}

// ─────────────────────────────────────────────────────────────
//  Unit Tests
// ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Constructs a minimal valid 116-byte model blob in memory using the correct
    /// binary layout, suitable for testing the parser without needing a real file.
    fn make_valid_blob() -> Vec<u8> {
        let mut data = vec![0u8; 116];
        data[0..4].copy_from_slice(MAGIC);                         // magic: b"REGM"
        // bytes 4-15: version, N_FEATURES, N_CLASSES (zeroed — unused by parser)
        data[16..20].copy_from_slice(&0.6f32.to_le_bytes());       // unknown_threshold = 0.6
        // class_order[0..4] = [0, 1, 2, 3]
        for i in 0..4usize {
            data[20 + i * 4..24 + i * 4].copy_from_slice(&(i as u32).to_le_bytes());
        }
        // coefficients and intercepts remain 0.0 (zeroed buffer)
        data
    }

    #[test]
    fn test_missing_file_returns_false() {
        // A loader pointing to a nonexistent path should return false without panicking
        let mut loader = ModelLoader::new("/nonexistent/path/model.bin");
        let reloaded = loader.check_and_reload();
        assert!(!reloaded, "Should return false for a missing file");
        assert!(loader.weights.is_none(), "Weights should remain None");
    }

    #[test]
    fn test_valid_blob_parses_threshold() {
        // Write the valid blob to a temp file and verify the threshold is parsed correctly
        let tmp = std::env::temp_dir().join("triad_test_model.bin");
        std::fs::write(&tmp, make_valid_blob()).unwrap();
        let mut loader = ModelLoader::new(&tmp);
        let reloaded = loader.check_and_reload();
        assert!(reloaded, "Should successfully load valid blob");
        let w = loader.weights.as_ref().unwrap();
        assert!((w.unknown_threshold - 0.6).abs() < 1e-6);
        assert_eq!(w.class_order, [0, 1, 2, 3]);
        std::fs::remove_file(&tmp).ok();
    }

    #[test]
    fn test_wrong_size_blob_is_rejected() {
        // A 50-byte file should be rejected with no panic
        let tmp = std::env::temp_dir().join("triad_test_model_bad.bin");
        std::fs::write(&tmp, vec![0u8; 50]).unwrap();
        let mut loader = ModelLoader::new(&tmp);
        let reloaded = loader.check_and_reload();
        assert!(!reloaded, "Should reject incorrectly sized blob");
        std::fs::remove_file(&tmp).ok();
    }

    #[test]
    fn test_wrong_magic_is_rejected() {
        // A file with wrong magic bytes should be rejected even if otherwise valid
        let mut blob = make_valid_blob();
        blob[0..4].copy_from_slice(b"BAAD"); // corrupt magic
        let tmp = std::env::temp_dir().join("triad_test_model_magic.bin");
        std::fs::write(&tmp, blob).unwrap();
        let mut loader = ModelLoader::new(&tmp);
        let reloaded = loader.check_and_reload();
        assert!(!reloaded, "Should reject blob with wrong magic bytes");
        std::fs::remove_file(&tmp).ok();
    }
}