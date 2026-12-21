//! [feature = "proxy"] — 127.0.0.1-only OpenAI/Anthropic unified router
//! (phase 3, behind `proxy` feature; SPEC §6.G).
//!
//! Forwarding by model name/alias across all detected providers:
//! - `POST /v1/chat/completions` → routed to the provider serving `model`
//!   (OpenAI dialect: ollama, llama.cpp, vLLM, SGLang, LocalAI, …)
//! - `POST /v1/messages` → routed to providers exposing the Anthropic dialect
//! - `GET /v1/models` → aggregated model list across providers
//! - `GET /stats` → per-model request counts + latency telemetry (SQLite)
//!
//! Auto-wake on demand: an ollama target that is not resident is warmed via
//! `/api/generate` before forwarding. Idle TTL eviction: models idle longer
//! than `--ttl` are evicted (keep_alive: 0). Loopback bind only.

use crate::config::Config;
use crate::error::KestrelResult;
use crate::model::{ApiDialect, InstanceState, ProviderKind};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use rusqlite::Connection;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;

// ---------------------------------------------------------------------------
// Routing state
// ---------------------------------------------------------------------------

/// Where a model lives and how to talk to it.
#[derive(Debug, Clone)]
pub struct Target {
    pub model_id: String,
    pub provider_id: String,
    pub base_url: String,
    pub dialect: ApiDialect,
    /// ollama targets can be auto-woken / TTL-evicted.
    pub wakeable: bool,
}

#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub port: u16,
    /// Idle TTL before eviction (ollama `keep_alive: 0`).
    pub ttl: Duration,
    pub db: PathBuf,
}

#[derive(Default)]
struct Inner {
    /// model_id (lowercased) → routing target.
    routes: HashMap<String, Target>,
    /// model_id → last request instant (TTL eviction).
    last_used: HashMap<String, Instant>,
    /// model_id → (requests, total_latency_ms, errors) since proxy start.
    stats: HashMap<String, (u64, u64, u64)>,
}

#[derive(Clone)]
struct ProxyState {
    cfg: Config,
    inner: Arc<RwLock<Inner>>,
    db: PathBuf,
}

// ---------------------------------------------------------------------------
// Startup
// ---------------------------------------------------------------------------

/// `proxy start`: bind 127.0.0.1:port, launch the resolver + eviction tasks.
pub async fn start(port: u16, ttl: Duration) -> KestrelResult<()> {
    let cfg = Config::load();
    let db = telemetry_db_path();
    {
        // Schema up-front so a broken db fails fast, not on first request.
        let conn = open_db(&db)?;
        init_schema(&conn)?;
    }
    let state = ProxyState {
        cfg,
        inner: Arc::new(RwLock::new(Inner::default())),
        db,
    };

    // Background resolver: rebuild the model→target map.
    {
        let state = state.clone();
        tokio::spawn(async move {
            loop {
                let routes = build_routes(&state.cfg).await;
                let mut inner = state.inner.write().await;
                inner.routes = routes;
                drop(inner);
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
        });
    }
    // Background evictor: idle-TTL eviction for wakeable targets.
    {
        let state = state.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(30)).await;
                evict_idle(&state, ttl).await;
            }
        });
    }

    let app = Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(anthropic_messages))
        .route("/stats", get(stats))
        .route("/health", get(|| async { "ok" }))
        .with_state(state);

    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port)); // loopback only
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| crate::error::KestrelError::Runtime(format!("bind {addr}: {e}")))?;
    println!("kestrel proxy · http://{addr}/v1 · TTL {ttl:?} · routes refresh 2s");
    axum::serve(listener, app)
        .await
        .map_err(|e| crate::error::KestrelError::Runtime(format!("proxy server: {e}")))?;
    Ok(())
}

pub fn telemetry_db_path() -> PathBuf {
    crate::config::Config::path()
        .parent()
        .unwrap_or(std::path::Path::new("."))
        .join("proxy.sqlite3")
}

fn open_db(path: &PathBuf) -> KestrelResult<Connection> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    Ok(Connection::open(path)?)
}

fn init_schema(conn: &Connection) -> KestrelResult<()> {
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;
         CREATE TABLE IF NOT EXISTS proxy_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts INTEGER NOT NULL,
            model TEXT NOT NULL,
            provider TEXT NOT NULL,
            latency_ms INTEGER NOT NULL,
            status INTEGER NOT NULL,
            tokens INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_proxy_model ON proxy_requests(model);",
    )?;
    Ok(())
}

fn record_telemetry(db: &PathBuf, model: &str, provider: &str, latency_ms: u64, status: u16, tokens: Option<u64>) {
    if let Ok(conn) = open_db(db) {
        let _ = init_schema(&conn);
        let _ = conn.execute(
            "INSERT INTO proxy_requests (ts, model, provider, latency_ms, status, tokens)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            rusqlite::params![
                chrono::Utc::now().timestamp_millis(),
                model,
                provider,
                latency_ms as i64,
                status as i64,
                tokens.map(|t| t as i64)
            ],
        );
    }
}

// ---------------------------------------------------------------------------
// Route resolution
// ---------------------------------------------------------------------------

/// Scan all providers and build model_id → Target. Ollama instances are the
/// wakeable ones; every OpenAI-dialect provider serves /v1/chat/completions.
async fn build_routes(cfg: &Config) -> HashMap<String, Target> {
    let mut routes = HashMap::new();
    for adapter in crate::providers::registry(cfg) {
        let scan = match adapter.scan().await {
            Ok(s) => s,
            Err(_) => continue,
        };
        let Some(provider) = scan.provider else { continue };
        if provider.status == crate::model::ProviderStatus::Unreachable {
            continue;
        }
        let dialect = provider
            .api_dialects
            .first()
            .copied()
            .unwrap_or(ApiDialect::Openai);
        let base = provider.base_urls.first().cloned();
        for inst in scan.loaded {
            if inst.state != InstanceState::Ready && inst.state != InstanceState::Busy {
                continue;
            }
            let Some(base) = base.clone() else { continue };
            let model_id = inst
                .instance_id
                .strip_prefix("ollama:")
                .and_then(|r| r.split_once('#').map(|(t, _)| t.to_string()))
                .or_else(|| inst.model_asset_id.clone())
                .unwrap_or_else(|| inst.instance_id.clone());
            let wakeable = provider.kind == ProviderKind::Ollama;
            routes.insert(
                model_id.to_lowercase(),
                Target {
                    model_id,
                    provider_id: provider.id.clone(),
                    base_url: base.trim_end_matches('/').to_string(),
                    dialect,
                    wakeable,
                },
            );
        }
    }
    routes
}

/// Auto-wake + resolve: ollama targets missing from the live roster are warmed
/// before forwarding; the fresh target is patched into the route cache.
async fn ensure_warm(state: &ProxyState, model: &str) -> Option<Target> {
    let lower = model.to_lowercase();
    let target = {
        let inner = state.inner.read().await;
        inner.routes.get(&lower).cloned()
    };
    if let Some(t) = target {
        return Some(t);
    }
    // Miss → try warming (ollama only), then re-resolve once.
    let base = crate::ops::lifecycle::ollama_base(&state.cfg);
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(120)) // model load can be slow
        .build()
        .ok()?;
    let resp = client
        .post(format!("{base}/api/generate"))
        .json(&serde_json::json!({ "model": model, "stream": false }))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let routes = build_routes(&state.cfg).await;
    let target = routes.get(&lower).cloned();
    if let Some(t) = &target {
        state.inner.write().await.routes.insert(lower, t.clone());
    }
    target
}

/// Evict wakeable (ollama) targets idle longer than `ttl`.
async fn evict_idle(state: &ProxyState, ttl: Duration) {
    let now = Instant::now();
    let to_evict: Vec<String> = {
        let inner = state.inner.read().await;
        inner
            .last_used
            .iter()
            .filter(|(m, t)| {
                now.duration_since(**t) > ttl
                    && inner
                        .routes
                        .get(&m.to_lowercase())
                        .is_some_and(|t| t.wakeable)
            })
            .map(|(m, _)| m.clone())
            .collect()
    };
    if to_evict.is_empty() {
        return;
    }
    let base = crate::ops::lifecycle::ollama_base(&state.cfg);
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap_or_default();
    for m in to_evict {
        let _ = client
            .post(format!("{base}/api/generate"))
            .json(&serde_json::json!({ "model": m, "keep_alive": 0 }))
            .send()
            .await;
        let mut inner = state.inner.write().await;
        inner.last_used.remove(&m);
        let _ = m;
    }
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

async fn list_models(State(state): State<ProxyState>) -> Json<serde_json::Value> {
    let inner = state.inner.read().await;
    let mut ids: Vec<String> = inner.routes.keys().cloned().collect();
    ids.sort();
    Json(serde_json::json!({
        "object": "list",
        "data": ids.into_iter()
            .map(|id| serde_json::json!({"id": id, "object": "model", "owned_by": "kestrel-proxy"}))
            .collect::<Vec<_>>()
    }))
}

async fn chat_completions(
    State(state): State<ProxyState>,
    body: axum::body::Bytes,
) -> impl IntoResponse {
    forward_openai(state, body).await
}

async fn anthropic_messages(
    State(state): State<ProxyState>,
    body: axum::body::Bytes,
) -> impl IntoResponse {
    forward_anthropic(state, body).await
}

async fn stats(State(state): State<ProxyState>) -> Json<serde_json::Value> {
    let inner = state.inner.read().await;
    let mut rows: Vec<serde_json::Value> = Vec::new();
    for (model, (reqs, total_ms, errors)) in &inner.stats {
        rows.push(serde_json::json!({
            "model": model,
            "requests": reqs,
            "avg_latency_ms": if *reqs > 0 { total_ms / reqs } else { 0 },
            "errors": errors,
        }));
    }
    Json(serde_json::json!({ "requests": rows }))
}

async fn forward_openai(state: ProxyState, raw: axum::body::Bytes) -> impl IntoResponse {
    let started = Instant::now();
    let Ok(body) = serde_json::from_slice::<serde_json::Value>(&raw) else {
        return err_response(StatusCode::BAD_REQUEST, "invalid JSON body");
    };
    let Some(model) = body["model"].as_str().map(str::to_string) else {
        return err_response(StatusCode::BAD_REQUEST, "missing `model` field");
    };

    let Some(target) = ensure_warm(&state, &model).await else {
        return err_response(
            StatusCode::NOT_FOUND,
            &format!("no provider currently serves `{model}`"),
        );
    };

    let url = format!("{}/v1/chat/completions", target.base_url);
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .unwrap_or_default();
    let resp = match client.post(&url).header("Content-Type", "application/json").body(raw.clone()).send().await {
        Ok(r) => r,
        Err(e) => {
            return err_response(
                StatusCode::BAD_GATEWAY,
                &format!("upstream {url}: {e}"),
            );
        }
    };
    let status = resp.status();
    let payload = resp.bytes().await.unwrap_or_default();
    let latency = started.elapsed().as_millis() as u64;
    let tokens = serde_json::from_slice::<serde_json::Value>(&payload)
        .ok()
        .and_then(|v| {
            v["usage"]["completion_tokens"]
                .as_u64()
                .or_else(|| v["usage"]["output_tokens"].as_u64())
        });

    {
        let mut inner = state.inner.write().await;
        let e = inner
            .stats
            .entry(model.clone())
            .or_insert((0, 0, 0));
        e.0 += 1;
        e.1 += latency;
        if !status.is_success() {
            e.2 += 1;
        }
        inner.last_used.insert(model.to_lowercase(), Instant::now());
    }
    record_telemetry(
        &state.db,
        &model,
        &target.provider_id,
        latency,
        status.as_u16(),
        tokens,
    );

    (StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY), payload)
}

/// Anthropic dialect: route only to providers that natively expose
/// `/v1/messages` (llama.cpp, vLLM, SGLang — SPEC §5).
async fn forward_anthropic(state: ProxyState, raw: axum::body::Bytes) -> impl IntoResponse {
    let started = Instant::now();
    let Ok(body) = serde_json::from_slice::<serde_json::Value>(&raw) else {
        return err_response(StatusCode::BAD_REQUEST, "invalid JSON body");
    };
    let Some(model) = body["model"].as_str().map(str::to_string) else {
        return err_response(StatusCode::BAD_REQUEST, "missing `model` field");
    };
    let target = {
        let inner = state.inner.read().await;
        inner.routes.get(&model.to_lowercase()).cloned()
    };
    let Some(target) = target else {
        return err_response(
            StatusCode::NOT_FOUND,
            &format!("no provider currently serves `{model}`"),
        );
    };
    if target.dialect != ApiDialect::Anthropic {
        return err_response(
            StatusCode::NOT_IMPLEMENTED,
            &format!(
                "`{}` on {} does not expose the Anthropic dialect (openai-dialect models use /v1/chat/completions)",
                model, target.provider_id
            ),
        );
    }
    let url = format!("{}/v1/messages", target.base_url);
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .unwrap_or_default();
    let resp = match client.post(&url).header("Content-Type", "application/json").body(raw.clone()).send().await {
        Ok(r) => r,
        Err(e) => {
            return err_response(StatusCode::BAD_GATEWAY, &format!("upstream {url}: {e}"));
        }
    };
    let status = resp.status();
    let payload = resp.bytes().await.unwrap_or_default();
    let latency = started.elapsed().as_millis() as u64;
    {
        let mut inner = state.inner.write().await;
        let e = inner.stats.entry(model.clone()).or_insert((0, 0, 0));
        e.0 += 1;
        e.1 += latency;
        if !status.is_success() {
            e.2 += 1;
        }
        inner.last_used.insert(model.to_lowercase(), Instant::now());
    }
    record_telemetry(&state.db, &model, &target.provider_id, latency, status.as_u16(), None);
    (StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY), payload)
}

fn err_response(status: StatusCode, msg: &str) -> (StatusCode, axum::body::Bytes) {
    (
        status,
        axum::body::Bytes::from(
            serde_json::json!({"error": {"message": msg, "type": "kestrel_proxy_error"}})
                .to_string(),
        ),
    )
}
