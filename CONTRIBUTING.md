# Contributing to Triad

Thank you for your interest in contributing! This document covers how to set up
your development environment, the branching model, and code standards.

---

## Development Setup

### Prerequisites

- **Rust** `stable` (managed automatically via `rust-toolchain.toml`)
- **Python** `3.10+`
- **Docker & Docker Compose**

### First-time setup

```bash
# Clone the repo
git clone https://github.com/<your-username>/triad.git
cd triad

# Start infrastructure
cd infra && docker compose up -d && cd ..

# Generate model files
cd learning
python export_fast_brain.py
python export_onnx_brain.py
cd ..

# Verify Rust builds
cargo build --workspace

# Run Rust tests
cargo test --workspace
```

### Python setup

```bash
pip install asyncpg nats-py numpy scikit-learn skl2onnx ruff
```

---

## Branching Strategy

| Branch | Purpose |
|--------|---------|
| `main` | Stable, always compiles and passes tests |
| `develop` | Integration branch — merge feature branches here first |
| `feat/<name>` | Feature branches — branch from `develop` |
| `fix/<name>` | Bug fix branches |

---

## Code Standards

### Rust

- Run `cargo fmt --all` before every commit.
- Run `cargo clippy --all-targets -- -D warnings` and fix all warnings.
- All public functions and types **must have doc comments** (`///`).
- All modules **must have a module-level doc comment** (`//!`).
- Unit tests go in `#[cfg(test)]` blocks within the same file.

### Python

- Use `ruff check` + `ruff format` for linting and formatting.
- All functions must have docstrings following the Google style.

---

## Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(fast-path): add regime-weighted position sizing
fix(monitoring): handle crossed book on reconnect
docs: update architecture diagram in README
refactor(memory): extract distance gate into separate fn
test(classifier): add edge case for zero-feature vector
chore: bump ort to v1.17
```

---

## Pull Requests

1. Open PRs against `develop` (not `main`).
2. Fill in the PR description with **what changed** and **why**.
3. Ensure CI passes (all `cargo test`, `cargo clippy`, `ruff check`).
4. Keep PRs focused — one feature or fix per PR.

---

## Project Structure Quick Reference

```
fast-path/src/    Rust execution engine
monitoring/src/   Rust witness node (market data)
experiencing/     Python slow-path episode archiver
learning/         Python model training & export scripts
infra/            Docker Compose + Postgres schema + model binaries
```
