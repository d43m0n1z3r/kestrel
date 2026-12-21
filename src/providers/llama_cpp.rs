//! llama.cpp `llama-server` adapter — `SPEC.md` §5.
//!
//! Live: `/health` (200 ready, 503 loading), `/props`, `/v1/models`, `/slots`
//! on configured ports (default 9931 + 8080) plus `/proc`-discovered ports.
//! Disk: model files from `-m/--model` cmdline args of running servers.
//! instance_id conventions (reconcile.rs): `path:<model path>` for tier-2
//! matching, `llama_cpp:<port>` for port-only instances.

use crate::config::Config;
use crate::error::KestrelResult;
use crate::model::{
    ApiDialect, Capability, InstanceState, LoadedInstance, ModelAsset, Provider, ProviderKind,
    ProviderStatus,
};
use crate::providers::discover;
use crate::providers::{ProviderScan, ProviderAdapter};

use std::time::Duration;

pub const DEFAULT_PORTS: &[u16] = &[9931, 8080];
const HTTP_TIMEOUT: Duration = Duration::from_secs(2);

/// Ollama stores its weights as content-addressed blobs named
/// `sha256-<64 hex>`. Its runner workers are llama.cpp-derived and answer
/// `/health` + `/props` on ephemeral ports — probed blind, they surfaced as
/// phantom llama.cpp instances (observed live: loading an ollama model
/// produced an extra `sha256-5d89…` row that died with it). Any such file is
/// ollama-managed: the ollama adapter already reports it via /api/ps.
fn is_ollama_blob(model_path: &str) -> bool {
    std::path::Path::new(model_path)
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            name.len() == 71
                && name.starts_with("sha256-")
                && name[7..].chars().all(|c| c.is_ascii_hexdigit())
        })
}

#[derive(Debug, Clone)]
pub struct LlamaCppAdapter {
    ports: Vec<u16>,
}

impl LlamaCppAdapter {
    pub fn new(cfg: &Config) -> Self {
        let mut ports: Vec<u16> = cfg
            .providers
            .get("llama_cpp")
            .map(|p| p.ports.clone())
            .unwrap_or_default();
        if ports.is_empty() {
            ports.extend_from_slice(DEFAULT_PORTS);
        }
        Self { ports }
    }

    fn client() -> KestrelResult<reqwest::Client> {
        reqwest::Client::builder()
            .timeout(HTTP_TIMEOUT)
            .connect_timeout(HTTP_TIMEOUT)
            .build()
            .map_err(|e| crate::error::KestrelError::Runtime(format!("http client: {e}")))
    }

    /// Probe one port: /health → /props → /v1/models → /slots.
    async fn probe_port(
        &self,
        client: &reqwest::Client,
        port: u16,
        pid: Option<u32>,
    ) -> Option<LoadedInstance> {
        let base = format!("http://127.0.0.1:{port}");
        let health = client.get(format!("{base}/health")).send().await.ok()?;
        if !health.status().is_success() {
            // 503 = loading (SPEC §5) — still a live instance.
            let state = if health.status().as_u16() == 503 {
                InstanceState::Loading
            } else {
                return None; // 404/401/etc: not a llama-server on this port
            };
            return Some(self.instance(base, port, state, None, None, None, pid));
        }

        // /props (model path + context) and /slots run concurrently — both
        // only matter once /health said "llama-server".
        let props_fut = async {
            match client.get(format!("{base}/props")).send().await {
                Ok(r) if r.status().is_success() => r.json::<serde_json::Value>().await.ok(),
                _ => None,
            }
        };
        let slots_fut = async {
            match client.get(format!("{base}/slots")).send().await {
                Ok(r) if r.status().is_success() => r.json::<serde_json::Value>().await.ok(),
                _ => None,
            }
        };
        let (props, slots_raw) = tokio::join!(props_fut, slots_fut);
        let model_path = props
            .as_ref()
            .and_then(|p| p.get("model_path").or_else(|| p.get("model")))
            .and_then(|v| v.as_str())
            .map(str::to_string);
        // Phantom filter (observed: any loopback service answering `/health`
        // 200 got reported as a llama-server). A real llama-server exposes
        // model identity via `/props` — require it.
        let Some(model_path) = model_path else {
            return None;
        };
        // Ollama runner workers (llama.cpp-derived) expose /props with their
        // blob path — those models belong to the ollama adapter.
        if is_ollama_blob(&model_path) {
            return None;
        }
        let model_path = Some(model_path);
        let ctx = props.as_ref().and_then(|p| {
            p.get("default_generation_settings")
                .and_then(|d| d.get("n_ctx"))
                .or_else(|| p.get("total_ctx"))
                .or_else(|| p.get("n_ctx"))
                .and_then(|v| v.as_u64())
        });

        // /slots (may 404 when --slots not enabled)
        let slots: Option<(u32, u32)> = slots_raw
            .and_then(|v| v.as_array().cloned())
        .map(|arr| {
                let total = arr.len() as u32;
                let busy = arr
                    .iter()
                    .filter(|s| s.get("is_processing").and_then(|b| b.as_bool()).unwrap_or(false))
                    .count() as u32;
                (total, busy)
            });

        Some(self.instance(base, port, InstanceState::Ready, model_path, ctx, slots, pid))
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn instance(
        &self,
        base: String,
        port: u16,
        state: InstanceState,
        model_path: Option<String>,
        ctx: Option<u64>,
        slots: Option<(u32, u32)>,
        pid: Option<u32>,
    ) -> LoadedInstance {
        let instance_id = match &model_path {
            Some(p) => format!("path:{p}"),
            None => format!("llama_cpp:{port}"),
        };
        // VRAM attribution from NVML per-process accounting (observed gap:
        // llama.cpp rows showed 0B while the server actually held ~4 GB).
        let mut vram_bytes = 0u64;
        let mut gpu_indices: Vec<u32> = Vec::new();
        if let Some(pid) = pid {
            for (gpu, bytes) in crate::hw::pid_vram_totals_for(pid) {
                vram_bytes += bytes;
                gpu_indices.push(gpu);
            }
        }
        LoadedInstance {
            instance_id,
            provider_id: format!("llama_cpp:{port}"),
            model_asset_id: None, // reconcile.rs links via path/hash
            pid,
            state,
            vram_bytes,
            ram_bytes: 0,
            gpu_split_pct: None,
            gpu_indices: gpu_indices.clone(),
            ctx_configured: ctx,
            kv_cache_bytes: None,
            slots_total: slots.map(|(t, _)| t),
            slots_busy: slots.map(|(_, b)| b),
            keep_alive_expires_at: None,
            prompt_tps: None,
            gen_tps: None,
            ttft_ms: None,
            queue_depth: None,
            uptime_sec: None,
            endpoint_url: Some(base),
        }
    }
}

#[async_trait::async_trait]
impl ProviderAdapter for LlamaCppAdapter {
    fn id(&self) -> String {
        "llama_cpp".to_string()
    }

    async fn scan(&self) -> KestrelResult<ProviderScan> {
        let timing = std::env::var_os("KESTREL_TIMING").is_some();
        let t0 = std::time::Instant::now();
        // Ports owned by ollama processes (server or runner children) belong
        // to the ollama adapter — probing them blind reported phantom
        // llama.cpp instances. Same-user processes are attributable via
        // /proc/<pid>/fd; cross-user ones fall back to the blob-name filter
        // in probe_port.
        let ollama_ports: std::collections::HashSet<u16> = {
            let owners = discover::socket_inode_owners();
            discover::scan_listening_ports()
                .unwrap_or_default()
                .into_iter()
                .filter_map(|(inode, port)| {
                    owners.get(&inode).copied().and_then(|pid| {
                        discover::is_ollama_family(pid).then_some(port)
                    })
                })
                .collect()
        };
        // Probe order: user-configured ports first (authoritative), then
        // /proc-discovered extras (SPEC §5 non-default port discovery).
        let mut ordered: Vec<u16> = self.ports.clone();
        if let Ok(procs) = discover::scan_processes() {
            for p in procs.iter().filter(|p| p.exe_hint.contains("llama")) {
                if let Some(port) = p.port {
                    if !ordered.contains(&port) {
                        ordered.push(port);
                    }
                }
            }
        }
        if let Ok(listeners) = discover::scan_listening_ports() {
            for (_, port) in listeners {
                if ollama_ports.contains(&port) {
                    continue;
                }
                if !ordered.contains(&port) {
                    ordered.push(port);
                }
            }
        }
        // Cap total probes (SPEC §5). All ports probed concurrently: wall time
        // is one probe, not the sum (perf target SPEC §2).
        ordered.truncate(16);
        if timing {
            eprintln!("[timing] llama_cpp discover: {:?} ports={:?}", t0.elapsed(), ordered);
        }

        // pid-per-port from /proc: enables VRAM attribution + stop support.
        let pid_by_port: std::collections::HashMap<u16, u32> = discover::scan_processes()
            .unwrap_or_default()
            .into_iter()
            .filter(|p| p.exe_hint.contains("llama"))
            .filter_map(|p| p.port.map(|port| (port, p.pid)))
            .collect();

        let client = Self::client()?;
        let mut set = tokio::task::JoinSet::new();
        for port in ordered.iter().copied() {
            let adapter = self.clone();
            let client = client.clone();
            let pid = pid_by_port.get(&port).copied();
            set.spawn(async move {
                let t = std::time::Instant::now();
                let r = adapter.probe_port(&client, port, pid).await;
                if std::env::var_os("KESTREL_TIMING").is_some() {
                    eprintln!("[timing] llama_cpp probe :{port} {:?}", t.elapsed());
                }
                (port, r)
            });
        }
        let mut probed: Vec<(u16, Option<LoadedInstance>)> = Vec::new();
        while let Some(joined) = set.join_next().await {
            if let Ok(pair) = joined {
                probed.push(pair);
            }
        }
        // Keep config-first ordering semantics (position in `ordered`), not
        // raw port numbers — user-configured endpoints stay authoritative.
        let rank: std::collections::HashMap<u16, usize> =
            ordered.iter().enumerate().map(|(i, p)| (*p, i)).collect();
        probed.sort_by_key(|(p, _)| rank.get(p).copied().unwrap_or(usize::MAX));

        let mut loaded = Vec::new();
        let mut assets = Vec::new();

        for (port, inst) in probed {
            if let Some(inst) = inst {
                // Disk truth from the running process's -m path.
                if let Some(path) = inst
                    .instance_id
                    .strip_prefix("path:")
                    .map(std::path::PathBuf::from)
                {
                    if let Ok(mut asset) = crate::parsers::parse_any(&path) {
                        asset.provider_refs.push(crate::model::ProviderRef {
                            provider_id: format!("llama_cpp:{port}"),
                            kind: crate::model::ProviderKind::LlamaCpp,
                            local_ref: path.to_string_lossy().into_owned(),
                            quantization: asset.quantization.clone(),
                        });
                        assets.push(asset);
                    }
                    // Parse failure degrades to a minimal asset — never a crash.
                    else if let Ok(meta) = std::fs::metadata(&path) {
                        let mut asset = minimal_asset(&path, meta.len());
                        asset.provider_refs.push(crate::model::ProviderRef {
                            provider_id: format!("llama_cpp:{port}"),
                            kind: crate::model::ProviderKind::LlamaCpp,
                            local_ref: path.to_string_lossy().into_owned(),
                            quantization: asset.quantization.clone(),
                        });
                        assets.push(asset);
                    }
                }
                loaded.push(inst);
            }
        }

        let status = if loaded.is_empty() {
            ProviderStatus::Stopped
        } else {
            ProviderStatus::Running
        };
        let provider = Provider {
            id: "llama_cpp".into(),
            kind: ProviderKind::LlamaCpp,
            status,
            version: None,
            pid: None,
            bind_addr: Some("127.0.0.1".into()),
            port: self.ports.first().copied(),
            base_urls: loaded
                .iter()
                .filter_map(|l| l.endpoint_url.clone())
                .collect(),
            api_dialects: vec![ApiDialect::Openai, ApiDialect::Anthropic],
            auth_enabled: None,
            capabilities: Capability::LIST_DISK
                .union(Capability::LIST_LIVE)
                .union(Capability::LOAD)
                .union(Capability::UNLOAD)
                .union(Capability::METRICS)
                .union(Capability::SLOTS),
        };

        Ok(ProviderScan {
            provider: Some(provider),
            assets,
            loaded,
        })
    }
}

/// Degrade gracefully: minimal asset from path + size when header parsing fails.
fn minimal_asset(path: &std::path::Path, bytes: u64) -> ModelAsset {
    let quantization = path
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(crate::ops::extract_quantization);
    ModelAsset {
        canonical_id: crate::model::canonical_id(
            crate::model::ModelFormat::Gguf,
            None,
            quantization.as_deref(),
            None,
        ),
        display_name: path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "unknown".into()),
        provider_refs: vec![],
        storage_paths: vec![path.to_path_buf()],
        family: None,
        architecture: None,
        param_count_b: None,
        format: crate::model::ModelFormat::Gguf,
        quantization,
        apparent_bytes: bytes,
        unique_bytes: bytes,
        content_hash: None,
        dedupe_group_id: None,
        context_max: None,
        modalities: vec![crate::model::Modality::Text],
        capabilities: vec![],
        companion_files: vec![],
        license: None,
        integrity_status: crate::model::IntegrityStatus::Ok,
        last_modified: None,
        last_used_at: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_ports_when_unconfigured() {
        let cfg = Config::default();
        let a = LlamaCppAdapter::new(&cfg);
        assert_eq!(a.ports, vec![9931, 8080]);
    }

    #[test]
    fn config_ports_override_defaults() {
        let mut cfg = Config::default();
        cfg.providers.insert(
            "llama_cpp".into(),
            crate::config::ProviderConfig {
                enabled: true,
                host: None,
                ports: vec![9042],
                extra_model_dirs: vec![],
            },
        );
        let a = LlamaCppAdapter::new(&cfg);
        assert_eq!(a.ports, vec![9042]);
    }

    #[test]
    fn instance_id_uses_path_when_known() {
        let a = LlamaCppAdapter::new(&Config::default());
        let inst = a.instance(
            "http://127.0.0.1:9931".into(),
            9931,
            InstanceState::Ready,
            Some("/models/q.gguf".into()),
            Some(16384),
            Some((4, 2)),
            Some(4242),
        );
        assert_eq!(inst.instance_id, "path:/models/q.gguf");
        assert_eq!(inst.slots_total, Some(4));
        assert_eq!(inst.slots_busy, Some(2));
        assert_eq!(inst.ctx_configured, Some(16384));
    }

    #[test]
    fn instance_id_falls_back_to_port() {
        let a = LlamaCppAdapter::new(&Config::default());
        let inst = a.instance(
            "http://127.0.0.1:8080".into(),
            8080,
            InstanceState::Ready,
            None,
            None,
            None,
            Some(4243),
        );
        assert_eq!(inst.instance_id, "llama_cpp:8080");
    }

    #[test]
    fn ollama_blobs_are_filtered() {
        // Real ollama blob layout (observed phantom: sha256-5d89fb9600b8ffa8…)
        assert!(is_ollama_blob(
            "/usr/share/ollama/.ollama/models/blobs/sha256-5d89fb9600b8ffa82a5291abcdef0123456789abcdef0123456789abcdef0123"
        ));
        assert!(is_ollama_blob("/root/.ollama/models/blobs/sha256-a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2"));
        // Real GGUF files never carry the content-addressed blob name.
        assert!(!is_ollama_blob(
            "/home/daemonizer/models/bonsai-4b/Ternary-Bonsai-2-4B-Q2_0.gguf"
        ));
        assert!(!is_ollama_blob("sha256-short"));
        assert!(!is_ollama_blob("/models/sha256-notallhex1234567890123456789012345678901234567890123456789012345678901234"));
    }
}
