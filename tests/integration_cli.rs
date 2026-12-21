//! Pure integration tests — reconcile, CLI parsing, exit codes, fit calculator,
//! parsers, and the canonical model schema. No network, no GPU: everything runs
//! against synthetic in-test fixtures (see `common::synthetic_*`).
//!
//! Source-module preamble mirrors `mock_providers.rs` — see
//! `tests/fixtures/README.md` for why this exists and how to retire it.

#![allow(dead_code)] // lib items this test crate never calls

// The crate has a lib target — pull the real modules in as a normal dependency.
use kestrel::{cli, error, model, ops, parsers, reconcile};

mod common;

use std::time::Duration;

use clap::Parser as _;
use common::{GgufValue, temp_model_file};
use kestrel::cli::{Cli, Command, OutputOpts};
use kestrel::error::KestrelError;
use kestrel::hw::fit::{evaluate, FitVerdict, KvQuant};
use kestrel::model::{HostInfo, IntegrityStatus, InstanceState, LoadedInstance, ModelAsset,
                     ModelFormat, ProviderKind, ProviderRef, Snapshot, canonical_id};
use kestrel::reconcile::reconcile;

// ---------------------------------------------------------------------------
// Fixture builders
// ---------------------------------------------------------------------------

/// A synthetic GGUF-family disk asset (no real file needed for reconcile/fit).
fn synthetic_asset(hash: Option<&str>) -> ModelAsset {
    ModelAsset {
        canonical_id: canonical_id(ModelFormat::Gguf, Some("qwen3"), Some("Q4_K_M"), hash),
        display_name: "qwen3-14b".into(),
        provider_refs: vec![ProviderRef {
            provider_id: "ollama".into(),
            kind: ProviderKind::Ollama,
            local_ref: "qwen3:14b-q4_K_M".into(),
            quantization: Some("Q4_K_M".into()),
        }],
        storage_paths: vec![],
        family: Some("qwen3".into()),
        architecture: Some("qwen3".into()),
        param_count_b: Some(14.0),
        format: ModelFormat::Gguf,
        quantization: Some("Q4_K_M".into()),
        apparent_bytes: 8_000_000_000,
        unique_bytes: 8_000_000_000,
        content_hash: hash.map(str::to_string),
        dedupe_group_id: None,
        context_max: Some(32_768),
        modalities: vec![],
        capabilities: vec![],
        companion_files: vec![],
        license: None,
        integrity_status: IntegrityStatus::Ok,
        last_modified: None,
        last_used_at: None,
    }
}

/// A synthetic live instance.
fn synthetic_instance(id: &str) -> LoadedInstance {
    LoadedInstance {
        instance_id: id.into(),
        provider_id: "ollama".into(),
        model_asset_id: None,
        pid: Some(4242),
        state: InstanceState::Ready,
        vram_bytes: 6_100_000_000,
        ram_bytes: 0,
        gpu_split_pct: None,
        gpu_indices: vec![],
        ctx_configured: Some(32_768),
        kv_cache_bytes: None,
        slots_total: None,
        slots_busy: None,
        keep_alive_expires_at: None,
        prompt_tps: None,
        gen_tps: None,
        ttft_ms: None,
        queue_depth: None,
        uptime_sec: None,
        endpoint_url: None,
    }
}

// ---------------------------------------------------------------------------
// Reconciliation engine
// ---------------------------------------------------------------------------

#[test]
fn reconcile_tier1_links_instance_via_hash_suffix() {
    // instance_id convention `provider:ref#<hash>` + asset content_hash → linked.
    let report = reconcile(
        vec![synthetic_asset(Some("cafe1234"))],
        vec![synthetic_instance("ollama:m#cafe1234")],
    );
    assert!(report.unmapped.is_empty(), "tier-1 hash match must link, not unmapped");
    assert_eq!(report.loaded.len(), 1);
    assert_eq!(
        report.loaded[0].model_asset_id.as_deref(),
        Some(report.models[0].canonical_id.as_str()),
        "instance must point at the asset's canonical_id"
    );
}

#[test]
fn reconcile_tier2_links_instance_via_path_prefix() {
    // Contract: instance_id "path:<path>" matches the asset's storage path.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("qwen3.gguf");
    std::fs::write(&path, b"GGUF-payload").unwrap();

    let mut asset = synthetic_asset(None);
    asset.storage_paths = vec![path.clone()];

    let report = reconcile(vec![asset], vec![synthetic_instance(&format!("path:{}", path.display()))]);
    assert!(report.unmapped.is_empty(), "tier-2 path match must link");
    assert!(report.loaded[0].model_asset_id.is_some());
}

#[test]
fn reconcile_unmatched_instance_is_labeled_unmapped_not_duplicated() {
    let report = reconcile(
        vec![synthetic_asset(Some("cafe1234"))],
        vec![synthetic_instance("llama_cpp:external")],
    );
    assert_eq!(report.loaded.len(), 1, "no ghost duplicate rows");
    assert_eq!(report.loaded[0].model_asset_id, None, "external instances keep asset id None");
    assert_eq!(report.unmapped, vec!["llama_cpp:external".to_string()]);
}

// ---------------------------------------------------------------------------
// CLI surface
// ---------------------------------------------------------------------------

fn parse(args: &[&str]) -> Cli {
    Cli::try_parse_from(args).unwrap_or_else(|e| panic!("expected `{args:?}` to parse: {e}"))
}

#[test]
fn cli_status_json_flag_enables_json_mode() {
    let cli = parse(&["kestrel", "status", "--json"]);
    assert!(cli.output.json_mode());
    assert!(matches!(cli.command, Command::Status));
}

#[test]
fn cli_output_modes_are_mutually_exclusive() {
    // --compact conflicts with --json (and jsonl/csv): clap must reject it.
    assert!(
        Cli::try_parse_from(["kestrel", "status", "--compact", "--json"]).is_err(),
        "--compact --json must be a parse error"
    );
    assert!(
        Cli::try_parse_from(["kestrel", "ls", "--json", "--csv"]).is_err(),
        "--json --csv must be a parse error"
    );
    // --jsonl alone is valid and counts as json mode.
    let cli = parse(&["kestrel", "ls", "--jsonl"]);
    assert!(cli.output.json_mode());
}

#[test]
fn cli_fit_parses_ctx_kv_quant_and_parallel() {
    let cli = parse(&["kestrel", "fit", "model.gguf", "--ctx", "8192", "--kv-quant", "q8_0", "--parallel", "2"]);
    match cli.command {
        Command::Fit { model, ctx, kv_quant, parallel } => {
            assert_eq!(model, "model.gguf");
            assert_eq!(ctx, Some(8192));
            assert_eq!(kv_quant, "q8_0");
            assert_eq!(parallel, 2);
        }
        other => panic!("expected Fit, got {other:?}"),
    }
    // And the kv string round-trips through the contract parser.
    assert!(matches!(KvQuant::parse("q8_0"), Ok(KvQuant::Q8_0)));
    assert!(KvQuant::parse("bogus").is_err());
}

#[test]
fn cli_rm_yes_flag_parses_and_dry_run_is_overridable() {
    let cli = parse(&["kestrel", "rm", "m", "--yes"]);
    match cli.command {
        Command::Rm { model, dry_run, yes } => {
            assert_eq!(model, "m");
            // Preview-by-default is enforced in the dispatch layer
            // (effective_dry = dry_run || !yes), not by the flag default.
            assert!(!dry_run);
            assert!(yes, "--yes is the deletion confirmation");
        }
        other => panic!("expected Rm, got {other:?}"),
    }
}

#[test]
fn cli_top_interval_parses_human_spans_and_rejects_unitless() {
    let cli = parse(&["kestrel", "top", "--interval", "500ms"]);
    match cli.command {
        Command::Top { interval } => assert_eq!(interval.0, Duration::from_millis(500)),
        other => panic!("expected Top, got {other:?}"),
    }
    let cli = parse(&["kestrel", "top", "--interval", "2s"]);
    match cli.command {
        Command::Top { interval } => assert_eq!(interval.0, Duration::from_secs(2)),
        other => panic!("expected Top, got {other:?}"),
    }
    assert!(
        Cli::try_parse_from(["kestrel", "top", "--interval", "5"]).is_err(),
        "unitless interval `5` must be rejected"
    );
}

#[test]
fn cli_rejects_unknown_subcommand() {
    assert!(Cli::try_parse_from(["kestrel", "bogus"]).is_err());
}

#[test]
fn cli_completions_parse_valid_shells() {
    let cli = parse(&["kestrel", "completions", "bash"]);
    assert!(matches!(cli.command, Command::Completions { .. }));
}

// ---------------------------------------------------------------------------
// Exit codes (SPEC §5/§6.H: 0 ok · 1 runtime · 2 args · 3 degraded · 4 unreachable · 5 oom)
// ---------------------------------------------------------------------------

#[test]
fn error_exit_codes_match_spec_table() {
    assert_eq!(KestrelError::Runtime("x".into()).exit_code(), 1);
    assert_eq!(KestrelError::InvalidArgument("x".into()).exit_code(), 2);
    assert_eq!(KestrelError::Degraded("x".into()).exit_code(), 3);
    assert_eq!(KestrelError::ProviderUnreachable("x".into()).exit_code(), 4);
    assert_eq!(KestrelError::InsufficientMemory("x".into()).exit_code(), 5);
}

// ---------------------------------------------------------------------------
// Fit calculator
// ---------------------------------------------------------------------------

#[test]
fn fit_f16_full_gpu_and_kv_cache_scales_with_parallel() {
    let asset = synthetic_asset(None);

    let one = evaluate(&asset, 32_768, KvQuant::F16, 1, 24_000_000_000, 64_000_000_000).unwrap();
    assert!(
        matches!(one.verdict, FitVerdict::FullGpu | FitVerdict::PartialOffload { .. }),
        "8 GB weights @ 24 GB free VRAM must fit or partially offload, got {:?}",
        one.verdict
    );
    assert!(one.total_estimate_bytes > asset.apparent_bytes, "total must include KV + overhead");
    assert!(one.kv_cache_bytes > 0, "f16 KV cache at 32k ctx must be > 0");

    let two = evaluate(&asset, 32_768, KvQuant::F16, 2, 24_000_000_000, 64_000_000_000).unwrap();
    assert!(two.kv_cache_bytes > one.kv_cache_bytes, "KV cache must scale with --parallel");
    assert!(two.total_estimate_bytes > one.total_estimate_bytes);
}

#[test]
fn fit_oom_when_no_vram_and_tiny_ram() {
    let asset = synthetic_asset(None);
    let report = evaluate(&asset, 32_768, KvQuant::F16, 1, 0, 1_000_000_000).unwrap();
    assert!(matches!(report.verdict, FitVerdict::OomRisk));
}

#[test]
fn fit_q4_0_kv_cache_is_smaller_than_f16() {
    let asset = synthetic_asset(None);
    let f16 = evaluate(&asset, 32_768, KvQuant::F16, 1, 24_000_000_000, 64_000_000_000).unwrap();
    let q4 = evaluate(&asset, 32_768, KvQuant::Q4_0, 1, 24_000_000_000, 64_000_000_000).unwrap();
    assert!(q4.kv_cache_bytes < f16.kv_cache_bytes, "q4_0 KV must be strictly smaller than f16");
}

// ---------------------------------------------------------------------------
// Parsers (zero-load) against synthetic fixtures
// ---------------------------------------------------------------------------

#[test]
fn parse_any_reads_synthetic_safetensors() {
    let bytes = common::synthetic_safetensors(&[("model.weight", "F32", &[2, 2])]);
    let (_dir, path) = temp_model_file("model.safetensors", &bytes);

    let asset = parsers::parse_any(&path).expect("valid synthetic safetensors must parse");
    assert_eq!(asset.format, ModelFormat::Safetensors);
    assert_eq!(asset.param_count_b, Some(4f64 / 1e9), "2×2 F32 tensor = 4 parameters");
    assert_eq!(asset.apparent_bytes, bytes.len() as u64);
}

#[test]
fn parse_any_reads_synthetic_gguf_header() {
    let bytes = common::synthetic_gguf(&[
        ("general.architecture", GgufValue::Str("qwen3".into())),
        ("qwen3.context_length", GgufValue::U64(32_768)),
        ("general.parameter_count", GgufValue::U64(14_000_000_000)),
    ]);
    let (_dir, path) = temp_model_file("model-Q4_K_M.gguf", &bytes);

    let asset = parsers::parse_any(&path).expect("valid synthetic GGUF must parse");
    assert_eq!(asset.format, ModelFormat::Gguf);
    assert_eq!(asset.family.as_deref(), Some("qwen3"));
    assert_eq!(asset.context_max, Some(32_768));
    assert_eq!(asset.param_count_b, Some(14.0));
    assert_eq!(asset.quantization.as_deref(), Some("Q4_K_M"), "quant comes from the filename");
}

#[test]
fn parse_any_rejects_garbage_gguf_and_empty_files() {
    // Wrong magic but `.gguf` extension → must be a hard parse error, never a guess.
    let (_dir, garbage) = temp_model_file("garbage.gguf", b"THIS IS NOT A GGUF FILE AT ALL......");
    match parsers::parse_any(&garbage) {
        Err(KestrelError::Parse(_)) => {}
        other => panic!("garbage .gguf must yield KestrelError::Parse, got {other:?}"),
    }

    // Completely empty file → some parse/validation error (never Ok, never a crash).
    let (_dir, empty) = temp_model_file("empty.gguf", &[]);
    assert!(parsers::parse_any(&empty).is_err(), "empty file must not parse");
}

// ---------------------------------------------------------------------------
// Canonical schema
// ---------------------------------------------------------------------------

#[test]
fn canonical_id_is_deterministic_and_hash_truncated_to_8() {
    let a = canonical_id(ModelFormat::Gguf, Some("llama"), Some("Q4_K_M"), Some("abcdef1234567890"));
    let b = canonical_id(ModelFormat::Gguf, Some("llama"), Some("Q4_K_M"), Some("abcdef1234567890"));
    assert_eq!(a, b, "canonical ids must be deterministic");
    assert_eq!(a.split(':').next_back(), Some("abcdef12"), "content hash is truncated to 8 chars");
    assert_eq!(
        canonical_id(ModelFormat::Gguf, Some("llama"), None, None),
        canonical_id(ModelFormat::Gguf, Some("llama"), None, None),
        "None components must also be stable"
    );
}

#[test]
fn snapshot_empty_stamps_schema_version_1_0() {
    let snap = Snapshot::empty(HostInfo::default());
    assert_eq!(snap.schema_version, "1.0");
    assert!(snap.models.is_empty() && snap.loaded.is_empty() && snap.providers.is_empty());

    // And it round-trips through JSON with the version intact (the --json envelope).
    let json = serde_json::to_string(&snap).unwrap();
    assert!(json.contains(r#""schema_version":"1.0""#));
}

#[test]
fn output_opts_json_mode_covers_json_and_jsonl() {
    let out = OutputOpts { json: true, ..Default::default() };
    assert!(out.json_mode());
    let out = OutputOpts { jsonl: true, ..Default::default() };
    assert!(out.json_mode());
    let out = OutputOpts { csv: true, ..Default::default() };
    assert!(!out.json_mode(), "csv is a table mode, not json mode");
}
