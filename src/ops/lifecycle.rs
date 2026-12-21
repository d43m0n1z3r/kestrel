//! Lifecycle — provider-mediated load/unload/free + capability matrix (`SPEC.md` §6.D).
//!
//! All control is mediated through provider adapters discovered by the
//! registry scan — kestrel never spawns or kills model servers itself.

use crate::config::Config;
use crate::error::{KestrelError, KestrelResult};
use crate::model::{LoadedInstance, ProviderKind};
use crate::ops::storage::human_bytes;
use crate::providers::registry;

/// What one provider can do right now (capability bits → verbs).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ProviderVerbs {
    pub provider_id: String,
    pub can_load: bool,
    pub can_unload: bool,
    pub can_pull: bool,
    pub loaded_models: Vec<String>,
    pub loaded_vram_bytes: u64,
}

#[derive(Debug, Default, serde::Serialize)]
pub struct LifecycleReport {
    pub summary: String,
    pub providers: Vec<ProviderVerbs>,
}

pub fn run() -> KestrelResult<LifecycleReport> {
    let cfg = Config::load();
    let rt = tokio::runtime::Runtime::new().map_err(|e| KestrelError::Runtime(e.to_string()))?;
    rt.block_on(async {
        let mut providers: Vec<ProviderVerbs> = Vec::new();
        for adapter in registry(&cfg) {
            let scan = match adapter.scan().await {
                Ok(s) => s,
                Err(_) => continue, // unreachable provider: skip, never fail the whole report
            };
            let Some(provider) = scan.provider else { continue };
            let caps = provider.capabilities;
            let loaded_models = instance_model_names(&scan.loaded);
            let loaded_vram_bytes: u64 = scan.loaded.iter().map(|i| i.vram_bytes).sum();
            providers.push(ProviderVerbs {
                provider_id: provider.id.clone(),
                can_load: caps.contains(crate::model::Capability::LOAD),
                can_unload: caps.contains(crate::model::Capability::UNLOAD),
                can_pull: caps.contains(crate::model::Capability::PULL),
                loaded_models,
                loaded_vram_bytes,
            });
        }

        let summary = providers
            .iter()
            .map(|p| {
                let verbs = [
                    ("load", p.can_load),
                    ("unload", p.can_unload),
                    ("pull", p.can_pull),
                ]
                .iter()
                .filter(|(_, can)| *can)
                .map(|(v, _)| *v)
                .collect::<Vec<_>>()
                .join("/");
                let verb_str = if verbs.is_empty() { "-".to_string() } else { verbs };
                let loaded_str = if p.loaded_models.is_empty() {
                    "0 loaded".to_string()
                } else {
                    format!(
                        "{} loaded ({})",
                        p.loaded_models.len(),
                        human_bytes(p.loaded_vram_bytes)
                    )
                };
                format!("{}: {} · {}", p.provider_id, verb_str, loaded_str)
            })
            .collect::<Vec<_>>()
            .join(" · ");

        Ok(LifecycleReport { summary, providers })
    })
}

fn instance_model_names(loaded: &[LoadedInstance]) -> Vec<String> {
    loaded
        .iter()
        .map(|i| {
            i.model_asset_id
                .clone()
                .unwrap_or_else(|| i.instance_id.clone())
        })
        .collect()
}

// ---------------------------------------------------------------------------
// free — emergency eviction (Ollama keep_alive: 0)
// ---------------------------------------------------------------------------

/// Ollama request body that evicts a model immediately.
/// `keep_alive_body("m")` → `{"model":"m","keep_alive":0}`.
/// Built as a literal (not `serde_json::json!`) so key order is guaranteed —
/// `json!` goes through `serde_json::Map` (BTreeMap) and sorts keys.
pub fn keep_alive_body(model: &str) -> String {
    let escaped = serde_json::to_string(model).unwrap_or_else(|_| "\"\"".to_string());
    format!("{{\"model\":{escaped},\"keep_alive\":0}}")
}

/// `free`: for every adapter exposing the UNLOAD capability, evict each loaded
/// model of Ollama-kind providers via `POST {endpoint}/api/generate` with
/// `keep_alive: 0`. Models whose name contains `keep` are spared. Failures are
/// skipped (counted, never fatal). Returns the number of successful evictions.
pub async fn unload_all() -> KestrelResult<usize> {
    unload_all_keep(None).await
}

/// `free --keep <model>`: same as [`unload_all`] but skips matching models.
async fn unload_all_keep(keep: Option<&str>) -> KestrelResult<usize> {
    let cfg = Config::load();
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()?;
    let base = ollama_base(&cfg);
    // Live roster comes straight from /api/ps — Ollama instances carry no
    // per-instance endpoint_url, so a registry-scan loop would silently
    // evict nothing (observed bug: free claimed reclaimed VRAM, evicted 0).
    let resp = client
        .get(format!("{base}/api/ps"))
        .send()
        .await
        .map_err(|e| KestrelError::ProviderUnreachable(format!("ollama ps: {e}")))?;
    if !resp.status().is_success() {
        return Err(KestrelError::ProviderUnreachable(format!(
            "ollama ps → HTTP {}",
            resp.status()
        )));
    }
    let ps: serde_json::Value = resp.json().await?;
    let mut evicted = 0usize;
    for m in ps["models"].as_array().cloned().unwrap_or_default() {
        let name = match m["name"].as_str() {
            Some(n) => n.to_string(),
            None => continue,
        };
        if let Some(keep) = keep {
            if name.to_lowercase().contains(&keep.to_lowercase()) {
                continue; // spared by --keep
            }
        }
        let ok = client
            .post(format!("{base}/api/generate"))
            .header("Content-Type", "application/json")
            .body(keep_alive_body(&name))
            .send()
            .await
            .map(|resp| resp.status().is_success())
            .unwrap_or(false);
        if ok {
            evicted += 1;
        }
    }
    Ok(evicted)
}

/// `free [--keep M]`: pre-scan the registry, sum the VRAM of evictable
/// instances not matching `keep`, evict everything else, and time it.
/// Returns (reclaimable VRAM bytes, evicted count, elapsed time).
/// `--force` is accepted by the CLI but ignored here: eviction is already
/// unconditional (kept models are honored via `keep`).
pub async fn free_reclaim(keep: Option<&str>) -> KestrelResult<(u64, usize, std::time::Duration)> {
    let t0 = std::time::Instant::now();
    let cfg = Config::load();
    let mut evictable_bytes = 0u64;
    for adapter in registry(&cfg) {
        let scan = match adapter.scan().await {
            Ok(s) => s,
            Err(_) => continue,
        };
        let Some(provider) = scan.provider else { continue };
        let is_ollama = provider.kind == ProviderKind::Ollama;
        let can_unload = provider.capabilities.contains(crate::model::Capability::UNLOAD);
        if !(is_ollama && can_unload) {
            continue;
        }
        for instance in &scan.loaded {
            if let Some(keep) = keep {
                if instance_matches(instance, keep) {
                    continue;
                }
            }
            evictable_bytes += instance.vram_bytes;
        }
    }
    let evicted = unload_all_keep(keep).await?;
    Ok((evictable_bytes, evicted, t0.elapsed()))
}

// ---------------------------------------------------------------------------
// Ollama endpoint resolution (mirrors providers/ollama.rs precedence)
// ---------------------------------------------------------------------------

/// Add scheme + default port when missing (`127.0.0.1` → `http://127.0.0.1:11434`).
fn normalize_host(h: &str) -> String {
    let with_scheme = if h.starts_with("http://") || h.starts_with("https://") {
        h.to_string()
    } else {
        format!("http://{h}")
    };
    let after_scheme = with_scheme
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    let authority = after_scheme.split('/').next().unwrap_or(after_scheme);
    let has_port = authority.rsplit(':').next().is_some_and(|p| p.parse::<u16>().is_ok());
    if has_port {
        with_scheme
    } else {
        format!("{with_scheme}:{DEFAULT_OLLAMA_PORT}")
    }
}

const DEFAULT_OLLAMA_PORT: u16 = 11434;

/// Ollama base URL: config host > `OLLAMA_HOST` > default (SPEC §5).
pub fn ollama_base(cfg: &Config) -> String {
    let raw = cfg
        .providers
        .get("ollama")
        .and_then(|p| p.host.clone())
        .filter(|h| !h.is_empty())
        .or_else(|| std::env::var("OLLAMA_HOST").ok().filter(|h| !h.is_empty()))
        .unwrap_or_else(|| format!("127.0.0.1:{DEFAULT_OLLAMA_PORT}"));
    normalize_host(&raw)
}

/// Build the `POST /api/generate` load body. Literal-built (not `json!`) so key
/// order is stable and omitted fields stay absent (Ollama's provider-default
/// keep_alive applies when the key is missing).
pub fn load_body(model: &str, keep_alive_secs: Option<u64>, ctx: Option<u64>) -> String {
    let escaped = serde_json::to_string(model).unwrap_or_else(|_| "\"\"".to_string());
    let mut s = format!("{{\"model\":{escaped}");
    if let Some(ttl) = keep_alive_secs {
        s.push_str(&format!(",\"keep_alive\":{ttl}"));
    }
    if let Some(c) = ctx {
        s.push_str(&format!(",\"options\":{{\"num_ctx\":{c}}}"));
    }
    s.push('}');
    s
}

/// Parse an idle TTL like `15m` / `300s` / `2h` / `1d` / `0` into seconds.
/// Bare numbers are seconds; `0` means "evict immediately".
pub fn parse_ttl(s: &str) -> KestrelResult<u64> {
    let s = s.trim();
    let split = s
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(s.len());
    let (num, unit) = s.split_at(split);
    let n: u64 = num
        .parse()
        .map_err(|_| KestrelError::InvalidArgument(format!("invalid ttl `{s}` (expected e.g. 15m, 300s, 0)")))?;
    let secs = match unit {
        "" | "s" | "sec" | "secs" => n,
        "m" | "min" | "mins" => n.saturating_mul(60),
        "h" | "hr" | "hrs" | "hour" | "hours" => n.saturating_mul(3600),
        "d" | "day" | "days" => n.saturating_mul(86_400),
        other => {
            return Err(KestrelError::InvalidArgument(format!(
                "unknown ttl unit `{other}` (use s/m/h/d, or 0)"
            )))
        }
    };
    Ok(secs)
}

/// Which route a `load`/`unload` request takes.
enum Route {
    Ollama,
    Unsupported(String),
}

/// Resolve the provider route for a model reference: explicit `--provider`,
/// else ollama tag convention (`name:tag` contains `:`), else a registry scan
/// for the first Running provider whose assets/instances contain the model.
async fn resolve_route(cfg: &Config, provider: Option<&str>, model: &str) -> KestrelResult<Route> {
    if let Some(p) = provider {
        return Ok(match p {
            "ollama" => Route::Ollama,
            other => Route::Unsupported(format!(
                "{other} load/unload is not wired yet (only the ollama native adapter is)"
            )),
        });
    }
    if model.contains(':') {
        return Ok(Route::Ollama); // ollama tag convention: `qwen3:4b`
    }
    for adapter in registry(cfg) {
        let scan = match adapter.scan().await {
            Ok(s) => s,
            Err(_) => continue,
        };
        let Some(p) = scan.provider else { continue };
        if p.status != crate::model::ProviderStatus::Running {
            continue;
        }
        let has_model = scan.assets.iter().any(|a| asset_matches(a, model))
            || scan.loaded.iter().any(|i| instance_matches(i, model));
        if has_model {
            return Ok(match p.kind {
                crate::model::ProviderKind::Ollama => Route::Ollama,
                kind => Route::Unsupported(format!(
                    "{} load/unload for `{model}` is not wired yet (kind: {})",
                    p.id,
                    kind.label()
                )),
            });
        }
    }
    Err(KestrelError::ProviderUnreachable(
        "cannot determine provider; pass --provider".to_string(),
    ))
}

fn asset_matches(a: &crate::model::ModelAsset, needle: &str) -> bool {
    let needle = needle.to_lowercase();
    a.canonical_id.to_lowercase().contains(&needle)
        || a.display_name.to_lowercase().contains(&needle)
        || a.provider_refs
            .iter()
            .any(|r| r.local_ref.to_lowercase().contains(&needle))
}

fn instance_matches(i: &LoadedInstance, needle: &str) -> bool {
    let needle = needle.to_lowercase();
    i.instance_id.to_lowercase().contains(&needle)
        || i.model_asset_id
            .as_deref()
            .map(|m| m.to_lowercase().contains(&needle))
            .unwrap_or(false)
}

// ---------------------------------------------------------------------------
// load / unload / pull / delete — ollama native control plane
// ---------------------------------------------------------------------------

/// `load <model>`: warm a model into memory. Ollama route: `POST /api/generate`
/// with an empty prompt (side effect: load) + `keep_alive` seconds from `--ttl`.
/// Non-ollama routes report `UnsupportedByProvider` (SPEC §5 — never silent).
pub async fn load_model(
    cfg: &Config,
    provider: Option<&str>,
    model: &str,
    ttl: Option<&str>,
    ctx: Option<u64>,
) -> KestrelResult<String> {
    match resolve_route(cfg, provider, model).await? {
        Route::Unsupported(name) => Err(KestrelError::UnsupportedByProvider(name)),
        Route::Ollama => {
            let keep_alive = match ttl {
                Some(t) => Some(parse_ttl(t)?),
                None => None, // omit → provider default
            };
            let base = ollama_base(cfg);
            let url = format!("{base}/api/generate");
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(300))
                .build()?;
            let resp = client
                .post(&url)
                .header("Content-Type", "application/json")
                .body(load_body(model, keep_alive, ctx))
                .send()
                .await?;
            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                let lower = body.to_lowercase();
                if lower.contains("out of memory") || lower.contains("oom") {
                    return Err(KestrelError::InsufficientMemory(format!(
                        "ollama refused to load `{model}`: {}",
                        body.lines().next().unwrap_or("").trim()
                    )));
                }
                return Err(KestrelError::ProviderUnreachable(format!(
                    "load `{model}` via {url} → HTTP {status}: {}",
                    body.lines().next().unwrap_or("").trim()
                )));
            }
            let ttl_desc = ttl.map(|t| format!("ttl {t}")).unwrap_or_else(|| "provider default ttl".into());
            Ok(format!("loaded `{model}` ({ttl_desc})"))
        }
    }
}

/// `unload <model> [--provider P]`: evict matching ollama models via
/// `POST /api/generate` with `keep_alive: 0`. Returns the eviction count.
pub async fn unload_model(
    cfg: &Config,
    model: &str,
    provider_filter: Option<&str>,
) -> KestrelResult<usize> {
    if let Some(p) = provider_filter {
        if p != "ollama" {
            return Err(KestrelError::UnsupportedByProvider(format!(
                "{p} unload is not wired yet (only the ollama native adapter is)"
            )));
        }
    }
    let base = ollama_base(cfg);
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()?;
    let ps = client
        .get(format!("{base}/api/ps"))
        .send()
        .await
        .map_err(|e| KestrelError::ProviderUnreachable(format!("ollama /api/ps: {e}")))?;
    if !ps.status().is_success() {
        return Err(KestrelError::ProviderUnreachable(format!(
            "ollama /api/ps → HTTP {}",
            ps.status()
        )));
    }
    let body: serde_json::Value = ps.json().await?;
    let names: Vec<String> = body["models"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m["name"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let needle = model.to_lowercase();
    let mut evicted = 0usize;
    for name in &names {
        if !name.to_lowercase().contains(&needle) {
            continue;
        }
        let url = format!("{base}/api/generate");
        let ok = client
            .post(&url)
            .header("Content-Type", "application/json")
            .body(keep_alive_body(name))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
        if ok {
            evicted += 1;
        }
    }
    Ok(evicted)
}

/// `pull ollama:<tag>`: stream `POST /api/pull` NDJSON progress lines, printing
/// `\r{status} {pct}%` per update. Returns the total transfer size in bytes
/// (0 when the server never reported a total).
pub async fn pull_ollama(cfg: &Config, tag: &str) -> KestrelResult<u64> {
    use std::io::Write;
    let base = ollama_base(cfg);
    // NOTE: no whole-request timeout — a multi-GB pull legitimately runs for
    // minutes; reqwest's total timeout would abort mid-stream (observed as
    // "error decoding response body" at ~30 s). Connect timeout still applies.
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(5))
        .build()?;
    let mut resp = client
        .post(format!("{base}/api/pull"))
        .header("Content-Type", "application/json")
        .body(format!(
            "{{\"model\":{},\"stream\":true}}",
            serde_json::to_string(tag).unwrap_or_else(|_| "\"\"".to_string())
        ))
        .send()
        .await?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(KestrelError::ProviderUnreachable(format!(
            "pull `{tag}` → HTTP {status}: {}",
            body.lines().next().unwrap_or("").trim()
        )));
    }

    let mut buf: Vec<u8> = Vec::new();
    let mut total: u64 = 0;
    while let Some(chunk) = resp.chunk().await? {
        buf.extend_from_slice(&chunk);
        while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = buf.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim()) else {
                continue;
            };
            let status = v["status"].as_str().unwrap_or("…").to_string();
            let completed = v["completed"].as_u64();
            let t = v["total"].as_u64();
            if let Some(t) = t {
                total = total.max(t);
            }
            // Error payloads surface as {"error": "..."} lines.
            if let Some(err) = v["error"].as_str() {
                return Err(KestrelError::ProviderUnreachable(format!(
                    "pull `{tag}` failed: {err}"
                )));
            }
            let pct = match (completed, t) {
                (Some(c), Some(t)) if t > 0 => format!(" {:.1}%", c as f64 / t as f64 * 100.0),
                _ => String::new(),
            };
            print!("\r{status}{pct}        ");
            let _ = std::io::stdout().flush();
        }
    }
    println!();
    Ok(total)
}

/// `rm <model>` (ollama refs): `DELETE /api/delete {"model": tag}`.
pub async fn ollama_delete(cfg: &Config, tag: &str) -> KestrelResult<()> {
    let base = ollama_base(cfg);
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()?;
    let resp = client
        .delete(format!("{base}/api/delete"))
        .header("Content-Type", "application/json")
        .body(format!(
            "{{\"model\":{}}}",
            serde_json::to_string(tag).unwrap_or_else(|_| "\"\"".to_string())
        ))
        .send()
        .await?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(KestrelError::ProviderUnreachable(format!(
            "ollama delete `{tag}` → HTTP {status}: {}",
            body.lines().next().unwrap_or("").trim()
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// free — emergency eviction (Ollama keep_alive: 0)
// ---------------------------------------------------------------------------

/// `start|stop|restart <provider>`: kestrel does not yet keep a tracked
/// subprocess table (SPEC §6.D "manage tracked subprocesses or OS services"),
/// so these verbs report `UnsupportedByProvider` with a clear message instead
/// of guessing at systemd units or killing arbitrary PIDs. Once the daemon
/// (phase-3, `feature = "daemon"`) tracks spawned servers, this routes there.
pub fn service_control(provider: &str, verb: &str) -> KestrelResult<()> {
    Err(KestrelError::UnsupportedByProvider(format!(
        "{verb} {provider}: no tracked subprocess table yet"
    )))
}

// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_alive_body_shape() {
        assert_eq!(keep_alive_body("m"), r#"{"model":"m","keep_alive":0}"#);
    }

    #[test]
    fn keep_alive_body_escapes_model_names() {
        let body = keep_alive_body("hf.co/org/model:Q4");
        assert!(body.contains(r#""model":"hf.co/org/model:Q4""#));
    }

    #[test]
    fn service_control_is_unsupported_for_now() {
        let err = service_control("ollama", "start").unwrap_err();
        assert!(matches!(err, KestrelError::UnsupportedByProvider(_)));
        assert!(err.to_string().contains("start ollama"));
    }

    #[test]
    fn parse_ttl_units() {
        assert_eq!(parse_ttl("15m").unwrap(), 900);
        assert_eq!(parse_ttl("300s").unwrap(), 300);
        assert_eq!(parse_ttl("0").unwrap(), 0);
        assert_eq!(parse_ttl("2h").unwrap(), 7200);
        assert_eq!(parse_ttl("1d").unwrap(), 86_400);
        assert_eq!(parse_ttl("45").unwrap(), 45, "bare number = seconds");
        assert_eq!(parse_ttl(" 10m ").unwrap(), 600, "trim whitespace");
    }

    #[test]
    fn parse_ttl_rejects_garbage() {
        assert!(matches!(parse_ttl("soon"), Err(KestrelError::InvalidArgument(_))));
        assert!(matches!(parse_ttl("10x"), Err(KestrelError::InvalidArgument(_))));
        assert!(matches!(parse_ttl("m"), Err(KestrelError::InvalidArgument(_))));
        assert!(matches!(parse_ttl(""), Err(KestrelError::InvalidArgument(_))));
    }

    #[test]
    fn load_body_shape_with_and_without_optionals() {
        assert_eq!(load_body("m", None, None), r#"{"model":"m"}"#);
        assert_eq!(
            load_body("m", Some(900), None),
            r#"{"model":"m","keep_alive":900}"#
        );
        assert_eq!(
            load_body("m", Some(0), Some(8192)),
            r#"{"model":"m","keep_alive":0,"options":{"num_ctx":8192}}"#
        );
    }

    #[test]
    fn normalize_host_fill_scheme_and_port() {
        assert_eq!(normalize_host("127.0.0.1"), "http://127.0.0.1:11434");
        assert_eq!(normalize_host("localhost:11435"), "http://localhost:11435");
        assert_eq!(
            normalize_host("http://10.0.0.9:1234"),
            "http://10.0.0.9:1234"
        );
    }

}
