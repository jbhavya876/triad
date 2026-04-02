//! # ONNX Brain Module
//!
//! Wraps the `ort` (ONNX Runtime) library to provide low-latency neural network
//! inference for the fast-path trade direction decision.
//!
//! The model (`infra/models/onnx/decision_brain.onnx`) is a Random Forest classifier
//! trained by `learning/export_onnx_brain.py` and exported to ONNX format.
//! It accepts 5 features and outputs one of three trade directions.
//!
//! ## Model I/O
//! | Direction | Input Features (5)                                      |
//! |-----------|--------------------------------------------------------|
//! | **Input** | `[spread, imbalance, spoofing, VPIN, knn_win_rate]`    |
//!
//! | Class | Output Label | Meaning                     |
//! |-------|--------------|-----------------------------|
//! | 0     | `"flat"`     | No trade — hold cash        |
//! | 1     | `"long"`     | Buy at best ask             |
//! | 2     | `"short"`    | Sell at best bid            |
//!
//! ## Performance
//! Sessions are configured with `GraphOptimizationLevel::Level3` (maximum ONNX graph
//! optimizations) and single-threaded intra-op execution (`with_intra_threads(1)`) to
//! minimize latency in the single-core hot loop.

use anyhow::Result;
use ndarray::{Array2, CowArray};
use ort::{Environment, GraphOptimizationLevel, Session, SessionBuilder, Value};
use std::path::Path;
use std::sync::Arc;
use tracing::info;

/// A loaded ONNX inference session for the trade direction decision model.
///
/// Owns an [`Environment`] (ONNX Runtime global context) and a [`Session`]
/// (the compiled, optimized model graph). Both must stay alive for the duration
/// of the program, so the environment is held in an `Arc` alongside the session.
pub struct OnnxBrain {
    /// The compiled ONNX inference session (model graph in memory).
    session: Session,
    /// ONNX Runtime global environment; kept alive to prevent premature cleanup.
    /// Prefixed with `_` to make the intentionally "unused" lifetime hold clear.
    _env: Arc<Environment>, 
}

impl OnnxBrain {
    /// Loads an ONNX model from disk and creates an optimized inference session.
    ///
    /// Applies maximum graph-level optimizations (`Level3`) to minimize per-call overhead,
    /// and restricts to a single intra-op thread to avoid latency spikes from thread
    /// scheduling in the time-sensitive event loop.
    ///
    /// # Arguments
    /// * `model_path` — Path to the `.onnx` model file (e.g. `infra/models/onnx/decision_brain.onnx`).
    ///
    /// # Errors
    /// Returns `Err` if the file does not exist, is not a valid ONNX model,
    /// or if ONNX Runtime fails to initialize.
    pub fn new(model_path: impl AsRef<Path>) -> Result<Self> {
        // Initialize the ONNX Runtime global environment
        let env = Environment::builder()
            .with_name("triad")
            .build()?
            .into_arc();

        // Build an optimized session from the model file
        let session = SessionBuilder::new(&env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)? // Maximize compile-time opts
            .with_intra_threads(1)?   // Single-threaded: lower and more predictable latency
            .with_model_from_file(model_path)?;
        
        info!("🤖 ONNX Decision Brain loaded successfully.");
        Ok(Self { session, _env: env })
    }

    /// Runs inference on a single 5-feature observation and returns the predicted trade direction.
    ///
    /// The features array is shaped into a `(1, 5)` matrix (batch size 1), converted
    /// to a dynamically-typed `CowArray` as required by `ort`, and fed through the model.
    ///
    /// # Arguments
    /// * `features` — `[spread, imbalance, spoofing_score, VPIN, knn_win_rate]` as `f32`.
    ///
    /// # Returns
    /// * `Ok("long")`  — Model predicts class 1: buy at ask.
    /// * `Ok("short")` — Model predicts class 2: sell at bid.
    /// * `Ok("flat")`  — Model predicts class 0 (or any unrecognized class): hold cash.
    ///
    /// # Errors
    /// Returns `Err` if ONNX Runtime fails during inference (rare after successful init).
    pub fn predict(&mut self, features: [f32; 5]) -> Result<&'static str> {
        // Reshape the flat array into a (1, 5) matrix for batch inference
        let array = Array2::from_shape_vec((1, 5), features.to_vec())?;
        
        // Convert to a dynamically-dimensioned CowArray as required by the ort API
        let cow_array = CowArray::from(array.into_dyn());
        let input_value = Value::from_array(self.session.allocator(), &cow_array)?;
        
        // Run the inference graph
        let outputs = self.session.run(vec![input_value])?;
        
        // Extract the integer class label from the output tensor
        let extracted = outputs[0].try_extract::<i64>()?;
        let view = extracted.view();
        let slice = view.as_slice().unwrap_or(&[0]);
        let class = slice.first().unwrap_or(&0);

        // Map the class index to a human-readable direction string
        match class {
            1 => Ok("long"),
            2 => Ok("short"),
            _ => Ok("flat"), // Class 0 or any unexpected value → hold cash
        }
    }
}