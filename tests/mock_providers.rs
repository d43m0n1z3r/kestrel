//! Provider contract tests — `SPEC.md` §9 "Provider mock integration tests".
//!
//! Every adapter is driven against a local [`MockServer`](common::MockServer) on an
//! ephemeral loopback port; no real servers, no GPUs, no external network. These
//! tests encode the *frozen contracts* (adapter struct names, `Config` provider
//! injection, response-field normalization): at integration time a failure here
//! pins an adapter bug, not a test bug.
//!
//! Assertions are deliberately tolerant on contract-unspecified details (e.g.
//! whether a provider sets `model_asset_id` directly or encodes the digest in
//! `instance_id`) and strict on contract-guaranteed ones (status, version,
//! hash normalization, VRAM/ctx numbers, slot counts).

#![allow(dead_code)] // lib items this test crate never calls

// The crate has a lib target — pull the real modules in as a normal dependency.

mod common;

use kestrel::{config, error, model, ops, providers, reconcile};
use std::time::Duration;

use common::MockServer;
use kestrel::config::{Config, ProviderConfig};
use kestrel::model::{InstanceState, ProviderStatus};
use kestrel::providers::llama_cpp::LlamaCppAdapter;
use kestrel::providers::ollama::OllamaAdapter;
use kestrel::providers::sglang::SglangAdapter;
use kestrel::providers::vllm::VllmAdapter;
// Trait must be in scope for `.scan()` on the adapters.
use kestrel::providers::ProviderAdapter;

/// Hard ceiling per scan so a misbehaving adapter can never hang the suite.
const SCAN_TIMEOUT: Duration = Duration::from_secs(30);

/// `Config::default()` with one provider entry pinned to the mock's URL.
fn config_with_host(provider_key: &str, base_url: &str) -> Config {
    let mut cfg = Config::default();
    cfg.providers.insert(
        provider_key.to_string(),
        ProviderConfig {
            host: Some(base_url.to_string()),
            ..ProviderConfig::default()
        },
    );
    cfg
}

/// Same, but for providers keyed on explicit ports (llama.cpp discovery).
fn config_with_host_and_ports(provider_key: &str, base_url: &str, port: u16) -> Config {
    let mut cfg = config_with_host(provider_key, base_url);
    if let Some(pc) = cfg.providers.get_mut(provider_key) {
        pc.ports = vec![port];
    }
    cfg
}

// ---------------------------------------------------------------------------
// Ollama
// ---------------------------------------------------------------------------

/// A healthy Ollama mock: version probe, model list, running instances.
fn ollama_routes() -> Vec<(&'static str, &'static str, u16, String)> {
    vec![
        ("GET", "/api/version", 200, r#"{"version":"0.5.4"}"#.to_string()),
        (
            "GET",
            "/api/tags",
            200,
            r#"{"models":[{"name":"qwen3:14b-q4_K_M","size":8500000000,"digest":"sha256:deadbeef1234567890"}]}"#
                .to_string(),
        ),
        (
            "GET",
            "/api/ps",
            200,
            r#"{"models":[{"name":"qwen3:14b-q4_K_M","model":"deadbeef1234567890","size":8500000000,"size_vram":6100000000,"expires_at":"2099-01-01T00:00:00Z","context_length":32768}]}"#
                .to_string(),
        ),
    ]
}

#[tokio::test]
async fn ollama_scan_reports_version_assets_and_loaded_instance() {
    let server = MockServer::start(ollama_routes());
    let cfg = config_with_host("ollama", &server.url(""));

    let scan = tokio::time::timeout(SCAN_TIMEOUT, OllamaAdapter::new(&cfg).scan())
        .await
        .expect("ollama scan timed out (30s)")
        .expect("ollama scan against healthy mock must not error");

    // Provider plane: Running + version from /api/version.
    let provider = scan.provider.expect("healthy mock must yield a Provider");
    assert_eq!(provider.status, ProviderStatus::Running);
    assert_eq!(provider.version.as_deref(), Some("0.5.4"));

    // Disk/live plane: the tagged model appears with the digest normalized
    // WITHOUT the `sha256:` prefix (contract: content_hash is the bare hex).
    let asset = scan
        .assets
        .iter()
        .find(|a| a.content_hash.as_deref() == Some("deadbeef1234567890"))
        .expect("asset with normalized digest (no `sha256:` prefix) must be present");

    // Runtime plane: size_vram → vram_bytes, context_length → ctx_configured.
    let inst = scan
        .loaded
        .iter()
        .find(|i| i.vram_bytes == 6_100_000_000)
        .expect("loaded instance with size_vram=6100000000 must be present");
    assert_eq!(inst.ctx_configured, Some(32_768));

    // Reconciliation hook: the instance must let `reconcile` tier-0/tier-1 find
    // the asset. Contract-sanctioned forms (any one suffices):
    //   a) model_asset_id set directly to the asset's canonical_id,
    //   b) model_asset_id set to the bare content hash,
    //   c) the digest embedded in instance_id (`…#<hash>`).
    let carries_hash = inst.model_asset_id.as_deref() == Some(asset.canonical_id.as_str())
        || inst.model_asset_id.as_deref() == asset.content_hash.as_deref()
        || inst.instance_id.contains("deadbeef1234567890");
    assert!(
        carries_hash,
        "instance must be linkable to the asset via model_asset_id or a `#<hash>` instance_id \
         (model_asset_id={:?}, instance_id={:?}, canonical_id={:?})",
        inst.model_asset_id, inst.instance_id, asset.canonical_id
    );
}

#[tokio::test]
async fn ollama_scan_on_closed_port_reports_unreachable_without_crashing() {
    // Bind-then-drop: a port that is *guaranteed* closed (deterministic — the
    // machine may legitimately run a real Ollama on 11434).
    let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = closed.local_addr().unwrap().port();
    drop(closed);

    let cfg = config_with_host("ollama", &format!("http://127.0.0.1:{port}"));

    let scan = tokio::time::timeout(SCAN_TIMEOUT, OllamaAdapter::new(&cfg).scan())
        .await
        .expect("scan on closed port must not hang");

    match scan {
        Ok(scan) => {
            // Contract: unreachable is reported as a *status*, not an error.
            let provider = scan.provider.expect("scan Ok must still describe the provider");
            assert_eq!(provider.status, ProviderStatus::Unreachable);
            assert!(scan.loaded.is_empty(), "nothing can be loaded on a dead port");
        }
        Err(e) => {
            // Tolerant fallback: adapters may instead return ProviderUnreachable.
            assert!(
                matches!(e, error::KestrelError::ProviderUnreachable(_)),
                "expected Unreachable status or ProviderUnreachable error, got: {e}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// vLLM
// ---------------------------------------------------------------------------

fn vllm_routes() -> Vec<(&'static str, &'static str, u16, String)> {
    vec![
        (
            "GET",
            "/v1/models",
            200,
            r#"{"object":"list","data":[{"id":"Qwen/Qwen3-14B"}]}"#.to_string(),
        ),
        (
            "GET",
            "/metrics",
            200,
            "# HELP vllm:num_requests_running Number of requests in progress.\n\
             # TYPE vllm:num_requests_running gauge\n\
             vllm:num_requests_running 2\n"
                .to_string(),
        ),
    ]
}

#[tokio::test]
async fn vllm_scan_reports_models_and_running_slots_from_metrics() {
    let server = MockServer::start(vllm_routes());
    let cfg = config_with_host("vllm", &server.url(""));

    let scan = tokio::time::timeout(SCAN_TIMEOUT, VllmAdapter::new(&cfg).scan())
        .await
        .expect("vllm scan timed out (30s)")
        .expect("vllm scan against healthy mock must not error");

    let provider = scan.provider.expect("healthy mock must yield a Provider");
    assert_eq!(provider.status, ProviderStatus::Running);

    // Contract: the served model is surfaced, and the live instance carries the
    // endpoint URL plus busy-slot telemetry from Prometheus /metrics.
    let inst = scan
        .loaded
        .iter()
        .find(|i| i.endpoint_url.as_deref().is_some_and(|u| u.contains(&server.addr.to_string())))
        .unwrap_or_else(|| {
            scan.loaded
                .first()
                .expect("vllm with a served model must yield a loaded instance")
        });

    if let Some(busy) = inst.slots_busy {
        assert_eq!(busy, 2, "slots_busy must come from vllm:num_requests_running");
    }
    assert_eq!(inst.state, InstanceState::Ready, "vLLM serving /v1/models is ready");
}

#[tokio::test]
async fn vllm_401_everywhere_reports_auth_required() {
    let routes: Vec<(&'static str, &'static str, u16, String)> = vec![
        ("GET", "/v1/models", 401, String::new()),
        ("GET", "/metrics", 401, String::new()),
        ("GET", "/health", 401, String::new()),
    ];
    let server = MockServer::start(routes);
    let cfg = config_with_host("vllm", &server.url(""));

    let scan = tokio::time::timeout(SCAN_TIMEOUT, VllmAdapter::new(&cfg).scan())
        .await
        .expect("vllm scan timed out (30s)")
        .expect("auth failure must be a status, not a scan error");

    let provider = scan.provider.expect("auth-401 mock must still describe the provider");
    assert_eq!(provider.status, ProviderStatus::AuthRequired);
    // No assertion on `loaded`: the contract specifies the status only, and an
    // adapter may legitimately keep a placeholder instance row around.
}

// ---------------------------------------------------------------------------
// SGLang
// ---------------------------------------------------------------------------

#[tokio::test]
async fn sglang_scan_reports_ready_state() {
    let routes: Vec<(&'static str, &'static str, u16, String)> = vec![
        ("GET", "/health", 200, String::new()),
        (
            "GET",
            "/get_model_info",
            200,
            r#"{"model_path":"/models/qwen3"}"#.to_string(),
        ),
        (
            "GET",
            "/v1/models",
            200,
            r#"{"object":"list","data":[{"id":"qwen3"}]}"#.to_string(),
        ),
    ];
    let server = MockServer::start(routes);
    let cfg = config_with_host("sglang", &server.url(""));

    let scan = tokio::time::timeout(SCAN_TIMEOUT, SglangAdapter::new(&cfg).scan())
        .await
        .expect("sglang scan timed out (30s)")
        .expect("sglang scan against healthy mock must not error");

    let provider = scan.provider.expect("healthy /health must yield a Provider");
    assert_eq!(provider.status, ProviderStatus::Running);

    // Ready state: either a live instance or at minimum the served model id.
    let ready = scan
        .loaded
        .iter()
        .any(|i| i.state == InstanceState::Ready)
        || scan
            .assets
            .iter()
            .any(|a| a.display_name.contains("qwen3") || a.provider_refs.iter().any(|r| r.local_ref.contains("qwen3")));
    assert!(ready, "sglang mock serves qwen3 — scan must surface it as ready");
}

// ---------------------------------------------------------------------------
// llama.cpp (llama-server)
// ---------------------------------------------------------------------------

fn llama_cpp_routes(health_status: u16) -> Vec<(&'static str, &'static str, u16, String)> {
    vec![
        ("GET", "/health", health_status, String::new()),
        (
            "GET",
            "/props",
            200,
            r#"{"model_path":"/tmp/qwen3.gguf","total_ctx":16384}"#.to_string(),
        ),
        (
            "GET",
            "/v1/models",
            200,
            r#"{"object":"list","data":[{"id":"qwen3-14b"}]}"#.to_string(),
        ),
        (
            "GET",
            "/slots",
            200,
            r#"[{"is_processing":true},{"is_processing":false}]"#.to_string(),
        ),
    ]
}

#[tokio::test]
async fn llama_cpp_scan_reports_slots_ctx_and_ready_state() {
    let server = MockServer::start(llama_cpp_routes(200));
    let cfg = config_with_host_and_ports("llama_cpp", &server.url(""), server.addr.port());

    let scan = tokio::time::timeout(SCAN_TIMEOUT, LlamaCppAdapter::new(&cfg).scan())
        .await
        .expect("llama.cpp scan timed out (30s)")
        .expect("llama.cpp scan against healthy mock must not error");

    let provider = scan.provider.expect("healthy /health must yield a Provider");
    assert_eq!(provider.status, ProviderStatus::Running);

    let inst = scan
        .loaded
        .first()
        .expect("llama-server with slots must yield a loaded instance");
    assert_eq!(inst.slots_total, Some(2), "/slots has 2 entries");
    assert_eq!(inst.slots_busy, Some(1), "exactly one slot is_processing");
    assert_eq!(inst.ctx_configured, Some(16_384), "/props total_ctx must map to ctx_configured");
}

#[tokio::test]
async fn llama_cpp_503_health_reports_loading_state() {
    let server = MockServer::start(llama_cpp_routes(503));
    let cfg = config_with_host_and_ports("llama_cpp", &server.url(""), server.addr.port());

    let scan = tokio::time::timeout(SCAN_TIMEOUT, LlamaCppAdapter::new(&cfg).scan())
        .await
        .expect("llama.cpp scan timed out (30s)")
        .expect("503 health must be a status, not a scan error");

    // Contract: `/health` 503 = weights are being paged in → instance Loading.
    if let Some(inst) = scan.loaded.first() {
        assert_eq!(inst.state, InstanceState::Loading, "/health 503 must map to state Loading");
    } else {
        // Tolerant alternative: adapter models "loading" purely at provider level.
        let provider = scan.provider.expect("scan Ok must describe the provider");
        assert_eq!(provider.status, ProviderStatus::Degraded, "no instance + 503 ⇒ provider Degraded");
    }
}
