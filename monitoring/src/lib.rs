//! # Monitoring Crate — Public Library Interface
//!
//! Re-exports the canonical event types and order book utilities so they can be
//! referenced as a path dependency by the `fast-path` crate:
//!
//! ```toml
//! # fast-path/Cargo.toml
//! monitoring = { path = "../monitoring" }
//! ```
//!
//! Both `events` and `orderbook` are marked `pub` so their types are accessible
//! via `monitoring::events::ObservationEvent`, etc.

/// Canonical data contracts shared across the entire Triad pipeline.
/// Defines [`ObservationEvent`], [`ClosedEpisode`], all enums, and the
/// SHA-256 commitment hash chain implementation.
pub mod events;

/// In-memory order book and VPIN tracker, also shared for type-level access.
pub mod orderbook;