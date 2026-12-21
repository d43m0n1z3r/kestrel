//! Declarative TOML + executable JSON plugins (`~/.config/kestrel/adapters/*.toml`).
//!
//! Two modes per `CustomAdapter`:
//! - `command`: spawn an executable (5s timeout), parse its stdout JSON
//!   leniently: `{ provider: {...}, models: [...], loaded: [...] }` (SPEC §7).
//! - `base_url`: HTTP-poll `models_endpoint` (default `/v1/models`) for
//!   loaded model ids and `health_endpoint` for liveness.
//!
//! `api_key_env` names an env var whose value is attached as
//! `Authorization: Bearer …` — the value is never logged or echoed.
//! Adapter failures are isolated: one broken adapter must not sink the rest.

use crate::config::{Config, CustomAdapter};
use crate::error::{KestrelError, KestrelResult};
use crate::model::{
    ApiDialect, Capability, InstanceState, LoadedInstance, ModelAsset, Provider, ProviderKind,
    ProviderStatus,
};
use crate::providers::localai::scan_model_dir;
use crate::providers::vllm::{extract_model_ids, http_client, port_of};
use crate::providers::{ProviderAdapter, ProviderScan};
use std::process::Stdio;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct CustomAdapterSet {
    adapters: Vec<CustomAdapter>,
}

impl CustomAdapterSet {
    pub fn new(cfg: &Config) -> Self {
        Self { adapters: cfg.load_adapters() }
    }
}

/// Lenient plugin payload parse: every section is optional and individually
/// skippable if malformed. Never surfaces the raw payload in errors.
pub(crate) fn parse_plugin_payload(
    text: &str,
    fallback_id: &str,
) -> (Option<Provider>, Vec<ModelAsset>, Vec<LoadedInstance>) {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(text) else {
        return (None, Vec::new(), Vec::new());
    };

    let provider = v.get("provider").and_then(|p| {
        let id = p
            .get("id")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_id)
            .to_string();
        let status = p
            .get("status")
            .and_then(|s| serde_json::from_value::<ProviderStatus>(s.clone()).ok())
            .unwrap_or(ProviderStatus::Running);
        Some(Provider {
            id,
            kind: ProviderKind::Custom,
            status,
            version: p.get("version").and_then(|x| x.as_str()).map(str::to_string),
            pid: p.get("pid").and_then(|x| x.as_u64()).map(|x| x as u32),
            bind_addr: p.get("bind_addr").and_then(|x| x.as_str()).map(str::to_string),
            port: p.get("port").and_then(|x| x.as_u64()).map(|x| x as u16),
            base_urls: p
                .get("base_urls")
                .and_then(|x| x.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str())
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default(),
            api_dialects: vec![ApiDialect::Openai],
            auth_enabled: p.get("auth_enabled").and_then(|x| x.as_bool()),
            capabilities: Capability::LIST_LIVE.union(Capability::LIST_DISK),
        })
    });

    let models = v
        .get("models")
        .and_then(|m| m.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| serde_json::from_value::<ModelAsset>(m.clone()).ok())
                .collect()
        })
        .unwrap_or_default();

    let loaded = v
        .get("loaded")
        .and_then(|l| l.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|l| serde_json::from_value::<LoadedInstance>(l.clone()).ok())
                .collect()
        })
        .unwrap_or_default();

    (provider, models, loaded)
}

fn adapter_dialect(a: &CustomAdapter) -> ApiDialect {
    match a.dialect.as_deref() {
        Some("anthropic") => ApiDialect::Anthropic,
        Some("ollama") => ApiDialect::Ollama,
        Some("native") => ApiDialect::Native,
        _ => ApiDialect::Openai,
    }
}

/// Bearer key from the configured env var *name*. Returns None silently when
/// unset — the value never appears in output or errors.
fn bearer_key(a: &CustomAdapter) -> Option<String> {
    a.api_key_env
        .as_deref()
        .and_then(|name| std::env::var(name).ok())
        .filter(|v| !v.is_empty())
}

fn models_url(a: &CustomAdapter) -> String {
    let base = a.base_url.trim_end_matches('/');
    let endpoint = a
        .models_endpoint
        .as_deref()
        .filter(|e| !e.is_empty())
        .unwrap_or("/v1/models");
    format!("{base}/{}", endpoint.trim_start_matches('/'))
}

/// Execute-mode scan: spawn command, parse lenient JSON from stdout.
async fn scan_command(a: &CustomAdapter) -> KestrelResult<(Option<Provider>, Vec<ModelAsset>, Vec<LoadedInstance>)> {
    let mut parts = a
        .command
        .as_deref()
        .unwrap_or_default()
        .split_whitespace();
    let Some(prog) = parts.next() else {
        return Err(KestrelError::InvalidArgument(format!(
            "custom adapter '{}': empty command",
            a.id
        )));
    };
    let args: Vec<&str> = parts.collect();

    let child = tokio::process::Command::new(prog)
        .args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| {
            KestrelError::Runtime(format!("custom adapter '{}': cannot spawn: {e}", a.id))
        })?;

    // 5s hard timeout; kill_on_drop ensures the child dies with the future.
    let output = match tokio::time::timeout(Duration::from_secs(5), child.wait_with_output()).await
    {
        Err(_) => {
            return Err(KestrelError::Runtime(format!(
                "custom adapter '{}': timed out after 5s",
                a.id
            )));
        }
        Ok(Err(e)) => {
            return Err(KestrelError::Runtime(format!(
                "custom adapter '{}': {e}",
                a.id
            )));
        }
        Ok(Ok(out)) => out,
    };

    let stdout = String::from_utf8_lossy(&output.stdout);
    if stdout.trim().is_empty() {
        if output.status.success() {
            return Ok((None, Vec::new(), Vec::new()));
        }
        return Err(KestrelError::Runtime(format!(
            "custom adapter '{}': exited with {} and no JSON on stdout",
            a.id, output.status
        )));
    }
    Ok(parse_plugin_payload(&stdout, &a.id))
}

/// HTTP-mode scan: models_endpoint for ids, health_endpoint for liveness.
async fn scan_http(a: &CustomAdapter) -> KestrelResult<ProviderScan> {
    let base = a.base_url.trim_end_matches('/').to_string();
    let http = http_client()?;

    let mut req = http.get(models_url(a));
    if let Some(key) = bearer_key(a) {
        req = req.bearer_auth(key);
    }
    let resp = match req.send().await {
        Ok(r) => r,
        Err(_) => {
            return Ok(ProviderScan {
                provider: Some(http_provider(a, &base, ProviderStatus::Unreachable)),
                ..ProviderScan::default()
            });
        }
    };
    let code = resp.status().as_u16();
    if code == 401 || code == 403 {
        return Ok(ProviderScan {
            provider: Some(http_provider(a, &base, ProviderStatus::AuthRequired)),
            ..ProviderScan::default()
        });
    }

    let ids = if code == 200 {
        resp.json::<serde_json::Value>()
            .await
            .map(|v| extract_model_ids(&v))
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    // Health gate refines status: 200 = Running, 503 = Degraded (loading).
    let mut status = ProviderStatus::Running;
    if let Some(h) = a.health_endpoint.as_deref().filter(|h| !h.is_empty()) {
        let url = format!("{base}/{}", h.trim_start_matches('/'));
        let mut hreq = http.get(&url);
        if let Some(key) = bearer_key(a) {
            hreq = hreq.bearer_auth(key);
        }
        if let Ok(r) = hreq.send().await {
            match r.status().as_u16() {
                200 => status = ProviderStatus::Running,
                503 => status = ProviderStatus::Degraded,
                401 | 403 => status = ProviderStatus::AuthRequired,
                _ => status = ProviderStatus::Degraded,
            }
        }
    }

    let loaded = ids
        .iter()
        .map(|id| LoadedInstance {
            instance_id: format!("{}:{id}", a.id),
            provider_id: a.id.clone(),
            model_asset_id: None,
            pid: None,
            state: InstanceState::Ready,
            vram_bytes: 0,
            ram_bytes: 0,
            gpu_split_pct: None,
            gpu_indices: Vec::new(),
            ctx_configured: None,
            kv_cache_bytes: None,
            slots_total: None,
            slots_busy: None,
            keep_alive_expires_at: None,
            prompt_tps: None,
            gen_tps: None,
            ttft_ms: None,
            queue_depth: None,
            uptime_sec: None,
            endpoint_url: Some(models_url(a)),
        })
        .collect();

    Ok(ProviderScan {
        provider: Some(http_provider(a, &base, status)),
        assets: Vec::new(),
        loaded,
    })
}

fn http_provider(a: &CustomAdapter, base: &str, status: ProviderStatus) -> Provider {
    Provider {
        id: a.id.clone(),
        kind: ProviderKind::Custom,
        status,
        version: None,
        pid: None,
        bind_addr: Some(if base.contains("0.0.0.0") { "0.0.0.0" } else { "127.0.0.1" }.into()),
        port: port_of(base),
        base_urls: vec![base.to_string()],
        api_dialects: vec![adapter_dialect(a)],
        auth_enabled: a.api_key_env.as_ref().map(|_| true),
        capabilities: Capability::LIST_LIVE.union(Capability::LIST_DISK),
    }
}

/// Disk-only scan for `extra_model_dirs` on adapters with neither command nor base_url.
fn scan_disk_only(a: &CustomAdapter) -> ProviderScan {
    let mut assets = Vec::new();
    let mut budget: usize = 2000;
    for d in &a.extra_model_dirs {
        let dir = crate::providers::localai::expand_tilde(d);
        scan_model_dir(&dir, &a.id, ProviderKind::Custom, &mut assets, &mut budget);
    }
    if assets.is_empty() {
        return ProviderScan::default();
    }
    ProviderScan {
        provider: Some(Provider {
            id: a.id.clone(),
            kind: ProviderKind::Custom,
            status: ProviderStatus::Running,
            version: None,
            pid: None,
            bind_addr: None,
            port: None,
            base_urls: Vec::new(),
            api_dialects: vec![adapter_dialect(a)],
            auth_enabled: None,
            capabilities: Capability::LIST_DISK,
        }),
        assets,
        loaded: Vec::new(),
    }
}

#[async_trait::async_trait]
impl ProviderAdapter for CustomAdapterSet {
    fn id(&self) -> String {
        "custom".to_string()
    }

    async fn scan(&self) -> KestrelResult<ProviderScan> {
        // Failures are isolated per adapter: successes always aggregate; only
        // when *every* adapter fails does the first error surface (main.rs
        // collect_snapshot then records it as a warning).
        let mut provider: Option<Provider> = None;
        let mut assets: Vec<ModelAsset> = Vec::new();
        let mut loaded: Vec<LoadedInstance> = Vec::new();
        let mut first_err: Option<KestrelError> = None;
        let mut ok_any = false;

        for a in &self.adapters {
            let result: KestrelResult<ProviderScan> = if a.command.is_some() {
                scan_command(a).await.map(|(p, ms, ls)| ProviderScan {
                    provider: p.map(|mut p| {
                        if p.id.is_empty() || p.id == "custom" {
                            p.id = a.id.clone();
                        }
                        p
                    }),
                    assets: ms,
                    loaded: ls,
                })
            } else if !a.base_url.is_empty() {
                scan_http(a).await
            } else if !a.extra_model_dirs.is_empty() {
                Ok(scan_disk_only(a))
            } else {
                // Nothing configured for this adapter — skip silently.
                Ok(ProviderScan::default())
            };

            match result {
                Ok(scan) => {
                    if scan.provider.is_some() || !scan.assets.is_empty() || !scan.loaded.is_empty() {
                        ok_any = true;
                    }
                    if provider.is_none() {
                        provider = scan.provider;
                    }
                    assets.extend(scan.assets);
                    loaded.extend(scan.loaded);
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }

        if !ok_any {
            if let Some(e) = first_err {
                return Err(e);
            }
        }
        Ok(ProviderScan { provider, assets, loaded })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Full canonical LoadedInstance JSON — the plugin contract (SPEC §7) sends
    /// complete objects; entries missing required fields are skipped leniently.
    fn full_instance_json(id: &str) -> String {
        format!(
            r#"{{
                "instance_id": "{id}", "provider_id": "koboldcpp",
                "model_asset_id": null, "pid": null, "state": "ready",
                "vram_bytes": 100, "ram_bytes": 0, "gpu_split_pct": null,
                "gpu_indices": [], "ctx_configured": null, "kv_cache_bytes": null,
                "slots_total": null, "slots_busy": null, "keep_alive_expires_at": null,
                "prompt_tps": null, "gen_tps": null, "ttft_ms": null,
                "queue_depth": null, "uptime_sec": null,
                "endpoint_url": "http://127.0.0.1:5001"
            }}"#
        )
    }

    /// Full canonical ModelAsset JSON (all fields, no serde defaults).
    fn full_asset_json(id: &str) -> String {
        format!(
            r#"{{
                "canonical_id": "{id}", "display_name": "{id}",
                "provider_refs": [], "storage_paths": [],
                "family": null, "architecture": null, "param_count_b": null,
                "format": "gguf", "quantization": null,
                "apparent_bytes": 0, "unique_bytes": 0,
                "content_hash": null, "dedupe_group_id": null,
                "context_max": null, "modalities": [], "capabilities": [],
                "companion_files": [], "license": null,
                "integrity_status": "ok",
                "last_modified": null, "last_used_at": null
            }}"#
        )
    }

    #[test]
    fn lenient_parse_accepts_minimal_payload() {
        let json = format!(
            r#"{{"provider": {{"id": "koboldcpp", "status": "running"}},
                "loaded": [{}]}}"#,
            full_instance_json("koboldcpp:qwen")
        );
        let (provider, models, loaded) = parse_plugin_payload(&json, "fallback");
        let p = provider.expect("provider present");
        assert_eq!(p.id, "koboldcpp");
        assert_eq!(p.kind, ProviderKind::Custom);
        assert_eq!(p.status, ProviderStatus::Running);
        assert!(models.is_empty(), "missing models section is fine");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].state, InstanceState::Ready);
    }

    #[test]
    fn lenient_parse_defaults_missing_provider_fields() {
        // provider object present but without id → falls back to adapter id.
        let (provider, models, loaded) = parse_plugin_payload(r#"{"provider":{}}"#, "myadapter");
        assert_eq!(provider.unwrap().id, "myadapter");
        assert!(models.is_empty());
        assert!(loaded.is_empty());
    }

    #[test]
    fn empty_object_yields_no_provider() {
        let (provider, models, loaded) = parse_plugin_payload("{}", "myadapter");
        assert!(provider.is_none(), "no provider section → no provider row");
        assert!(models.is_empty());
        assert!(loaded.is_empty());
    }

    #[test]
    fn lenient_parse_skips_malformed_entries() {
        let json = format!(
            r#"{{
                "provider": {{"status": "running"}},
                "models": [{{"not": "a model asset"}}, {}],
                "loaded": [{{"bogus": true}}, {}]
            }}"#,
            full_asset_json("m1"),
            full_instance_json("x")
        );
        let (provider, models, loaded) = parse_plugin_payload(&json, "p");
        let p = provider.unwrap();
        assert_eq!(p.id, "p", "missing id falls back to adapter id");
        assert_eq!(models.len(), 1, "only valid model entries survive");
        assert_eq!(models[0].canonical_id, "m1");
        assert_eq!(loaded.len(), 1, "only valid instance entries survive");
        assert_eq!(loaded[0].instance_id, "x");
    }

    #[test]
    fn invalid_json_yields_empty_not_error() {
        let (provider, models, loaded) = parse_plugin_payload("not json at all", "x");
        assert!(provider.is_none());
        assert!(models.is_empty());
        assert!(loaded.is_empty());
    }

    #[test]
    fn status_strings_map_via_serde() {
        for (s, expected) in [
            ("running", ProviderStatus::Running),
            ("stopped", ProviderStatus::Stopped),
            ("degraded", ProviderStatus::Degraded),
            ("auth_required", ProviderStatus::AuthRequired),
            ("unreachable", ProviderStatus::Unreachable),
        ] {
            let parsed: ProviderStatus = serde_json::from_value(serde_json::json!(s)).unwrap();
            assert_eq!(parsed, expected);
        }
    }

    #[test]
    fn models_url_joins_base_and_endpoint() {
        let a = CustomAdapter {
            id: "koboldcpp".into(),
            base_url: "http://127.0.0.1:5001/v1".into(),
            models_endpoint: Some("/models".into()),
            ..Default::default()
        };
        assert_eq!(models_url(&a), "http://127.0.0.1:5001/v1/models");
        let bare = CustomAdapter {
            id: "x".into(),
            base_url: "http://127.0.0.1:5001".into(),
            ..Default::default()
        };
        assert_eq!(models_url(&bare), "http://127.0.0.1:5001/v1/models");
    }

    #[test]
    fn bearer_key_reads_env_by_name_only() {
        let a = CustomAdapter {
            id: "k".into(),
            api_key_env: Some("KESTREL_TEST_PLUGIN_KEY".into()),
            ..Default::default()
        };
        // Unset env var → no key, no error.
        assert_eq!(bearer_key(&a), None);
        // The adapter config only ever carries the NAME, never a value.
        assert!(serde_json::to_string(&a).unwrap().contains("KESTREL_TEST_PLUGIN_KEY"));
    }
}
