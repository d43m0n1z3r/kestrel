//! kestrel — library crate.
//!
//! Everything the `kestrel` binary exposes is defined here so integration
//! tests (and future embedders) can `use kestrel::…` directly. The binary is
//! a thin clap dispatch layer on top of this crate.
//!
//! Layer map (SPEC.md §3):
//! - `model`     — canonical schemas (`Provider`, `ModelAsset`, `LoadedInstance`)
//! - `error`     — typed errors → deterministic exit codes 0–5
//! - `config`    — TOML config, XDG paths, custom adapters
//! - `parsers`   — zero-load GGUF / safetensors / companions
//! - `providers` — per-runtime adapters + discovery + registry
//! - `reconcile` — disk-truth ↔ live-truth matching (no ghost dupes)
//! - `hw`        — hardware collectors + fit calculator
//! - `ops`       — lifecycle / storage / bench / doctor / logs / snippet
//! - `ui`        — TUI loop, render, widgets, formatters
//! - `daemon`    — [feature = "daemon"] SQLite ring buffer + alerts
//! - `proxy`     — [feature = "proxy"] 127.0.0.1 OpenAI/Anthropic router

pub mod cli;
pub mod config;
pub mod error;
pub mod hw;
pub mod model;
pub mod ops;
pub mod parsers;
pub mod providers;
pub mod reconcile;
pub mod ui;

#[cfg(feature = "daemon")]
pub mod daemon;

#[cfg(feature = "proxy")]
pub mod proxy;
