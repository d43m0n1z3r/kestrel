//! Ollama adapter — `SPEC.md` §5.
//!
//! Live HTTP: `/api/version`, `/api/tags` (disk inventory + digests),
//! `/api/ps` (loaded instances with VRAM/TTL/context).
//! Disk (offline-first): manifest trees under `OLLAMA_MODELS` / `~/.ollama/models`
//! / `/usr/share/ollama/.ollama/models` — manifests + blob sizes, no weights loaded.
//!
//! instance_id convention: `ollama:<name>#<digest-hex>` → reconcile tier-1
//! matches `ModelAsset.content_hash` (digest with the `sha256:` prefix stripped).

use crate::config::Config;
use crate::error::KestrelResult;
use crate::model::{
    ApiDialect, Capability, InstanceState, IntegrityStatus, LoadedInstance, ModelAsset, ModelFormat,
    Provider, ProviderKind, ProviderRef, ProviderStatus,
};
use crate::providers::{ProviderScan, ProviderAdapter};
use std::path::{Path, PathBuf};
use std::time::Duration;

const DEFAULT_PORT: u16 = 11434;
const HTTP_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone)]
pub struct OllamaAdapter {
    host: String,
    disk_roots: Vec<PathBuf>,
}

impl OllamaAdapter {
    pub fn new(cfg: &Config) -> Self {
        let host = normalize_host(&resolve_host(cfg));
        let mut disk_roots = Vec::new();
        if let Ok(models) = std::env::var("OLLAMA_MODELS") {
            if !models.is_empty() {
                disk_roots.push(PathBuf::from(models));
            }
        }
        if let Some(h) = home_join(".ollama/models") {
            disk_roots.push(h);
        }
        disk_roots.push(PathBuf::from("/usr/share/ollama/.ollama/models"));
        Self { host, disk_roots }
    }

    fn client() -> KestrelResult<reqwest::Client> {
        reqwest::Client::builder()
            .timeout(HTTP_TIMEOUT)
            .connect_timeout(HTTP_TIMEOUT)
            .build()
            .map_err(|e| crate::error::KestrelError::Runtime(format!("http client: {e}")))
    }

    async fn scan_live(
        &self,
        client: &reqwest::Client,
    ) -> (Option<Provider>, Vec<LoadedInstance>, Vec<ModelAsset>) {
        // Version (optional — absence doesn't block the rest).
        let version = self.fetch_version(client).await;

        // Server unreachable → Unreachable, no live instances, disk assets still returned.
        let tags = client.get(format!("{}/api/tags", self.host)).send().await;
        let tags = match tags {
            Ok(r) if r.status().is_success() => r,
            Ok(r) if r.status() == reqwest::StatusCode::UNAUTHORIZED => {
                return (Some(self.provider(ProviderStatus::AuthRequired, version)), Vec::new(), Vec::new());
            }
            _ => {
                return (Some(self.provider(ProviderStatus::Unreachable, version)), Vec::new(), Vec::new());
            }
        };

        let mut assets = parse_tags_response(&tags.text().await.unwrap_or_default());

        // /api/show per tag: ollama's own capability report (tools / vision /
        // thinking), parameter count and native context — data the tags list
        // doesn't carry. Best-effort with a short per-call timeout; failures
        // leave the base asset untouched.
        enrich_with_show(client, &self.host, &mut assets).await;

        // /api/ps → live instances
        let ps = client.get(format!("{}/api/ps", self.host)).send().await;
        let loaded = match ps {
            Ok(r) if r.status().is_success() => {
                parse_ps_response(&r.text().await.unwrap_or_default())
            }
            _ => Vec::new(),
        };

        (Some(self.provider(ProviderStatus::Running, version)), loaded, assets)
    }

    async fn fetch_version(&self, client: &reqwest::Client) -> Option<String> {
        let r = client.get(format!("{}/api/version", self.host)).send().await.ok()?;
        if !r.status().is_success() {
            return None;
        }
        let v: serde_json::Value = r.json().await.ok()?;
        v.get("version").and_then(|x| x.as_str()).map(str::to_string)
    }

    fn provider(&self, status: ProviderStatus, version: Option<String>) -> Provider {
        Provider {
            id: "ollama".into(),
            kind: ProviderKind::Ollama,
            status,
            version,
            pid: None,
            bind_addr: Some("127.0.0.1".into()),
            port: Some(DEFAULT_PORT),
            base_urls: vec![self.host.clone()],
            api_dialects: vec![ApiDialect::Ollama, ApiDialect::Openai],
            auth_enabled: None,
            capabilities: Capability::LIST_DISK
                .union(Capability::LIST_LIVE)
                .union(Capability::LOAD)
                .union(Capability::UNLOAD)
                .union(Capability::PULL)
                .union(Capability::DELETE)
                .union(Capability::LOGS),
        }
    }

    /// Offline disk scan: parse manifests under each root.
    fn scan_disk_manifests(&self) -> Vec<ModelAsset> {
        let mut out = Vec::new();
        for root in &self.disk_roots {
            let manifests = root.join("manifests");
            if !manifests.is_dir() {
                continue;
            }
            for mf in walkdir::WalkDir::new(&manifests)
                .max_depth(5)
                .min_depth(3)
                .into_iter()
                .filter_map(Result::ok)
                .filter(|e| e.file_type().is_file())
            {
                if let Some(asset) = parse_manifest(root, mf.path()) {
                    out.push(asset);
                }
            }
        }
        out
    }
}

/// Host resolution precedence: config host > `OLLAMA_HOST` > default (SPEC §5).
fn resolve_host(cfg: &Config) -> String {
    if let Some(h) = cfg.providers.get("ollama").and_then(|p| p.host.clone()) {
        if !h.is_empty() {
            return h;
        }
    }
    if let Ok(h) = std::env::var("OLLAMA_HOST") {
        if !h.is_empty() {
            return h;
        }
    }
    format!("http://127.0.0.1:{DEFAULT_PORT}")
}

/// Normalize: add scheme and default port when missing (`:11435` → `http://127.0.0.1:11435`).
fn normalize_host(h: &str) -> String {
    let with_scheme = if h.starts_with("http://") || h.starts_with("https://") {
        h.to_string()
    } else {
        format!("http://{h}")
    };
    // If there's still no explicit port, add the default.
    let after_scheme = with_scheme
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    let has_port = after_scheme
        .split('/')
        .next()
        .is_some_and(|authority| authority.rsplit(':').next().is_some_and(|p| p.parse::<u16>().is_ok()));
    if has_port {
        with_scheme
    } else {
        let authority = after_scheme.split('/').next().unwrap_or(after_scheme);
        format!("http://{authority}:{DEFAULT_PORT}")
    }
}

fn home_join(rel: &str) -> Option<PathBuf> {
    std::env::var("HOME").ok().map(|h| Path::new(&h).join(rel))
}

/// `/api/tags` payload → disk assets with content_hash = digest hex.
fn parse_tags_response(body: &str) -> Vec<ModelAsset> {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(body) else {
        return Vec::new();
    };
    v.get("models")
        .and_then(|m| m.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| {
                    let name = m.get("name").and_then(|n| n.as_str())?;
                    let digest = m
                        .get("digest")
                        .and_then(|d| d.as_str())
                        .map(|d| d.trim_start_matches("sha256:").to_string());
                    let size = m.get("size").and_then(|s| s.as_u64()).unwrap_or(0);
                    let mut asset = build_asset(name, digest.as_deref(), size);
                    // /api/tags carries details.quantization_level — richer than
                    // filename sniffing (works for tags without a quant suffix).
                    if let Some(q) = m
                        .get("details")
                        .and_then(|d| d.get("quantization_level"))
                        .and_then(|q| q.as_str())
                    {
                        if !q.is_empty() && asset.quantization.is_none() {
                            asset.quantization = Some(q.to_string());
                        }
                    }
                    // Family for a complete canonical id.
                    if let Some(f) = m
                        .get("details")
                        .and_then(|d| d.get("family"))
                        .and_then(|f| f.as_str())
                    {
                        if !f.is_empty() {
                            asset.family = Some(f.to_string());
                            asset.architecture = Some(f.to_string());
                            asset.canonical_id = crate::model::canonical_id(
                                crate::model::ModelFormat::Gguf,
                                asset.family.as_deref(),
                                asset.quantization.as_deref(),
                                digest.as_deref(),
                            );
                        }
                    }
                    Some(asset)
                })
                .collect()
        })
        .unwrap_or_default()
}

/// POST `/api/show` for each asset — fills capabilities, modalities, parameter
/// count and native context from ollama's own model report. Sequential on
/// purpose (local server, ~1 ms per call); any failure skips that asset.
async fn enrich_with_show(client: &reqwest::Client, host: &str, assets: &mut [ModelAsset]) {
    for asset in assets.iter_mut() {
        let Some(name) = asset.provider_refs.first().map(|r| r.local_ref.clone()) else {
            continue;
        };
        let body = format!("{{\"model\":{}}}", serde_json::to_string(&name).unwrap_or_default());
        let Ok(resp) = client
            .post(format!("{host}/api/show"))
            .header("Content-Type", "application/json")
            .timeout(Duration::from_secs(2))
            .body(body)
            .send()
            .await
        else {
            continue;
        };
        if !resp.status().is_success() {
            continue;
        }
        if let Ok(v) = resp.json::<serde_json::Value>().await {
            apply_show_info(asset, &v);
        }
    }
}

/// Merge one `/api/show` payload into an asset (pure, unit-tested).
fn apply_show_info(asset: &mut ModelAsset, v: &serde_json::Value) {
    use crate::model::{ModelCapability as Cap, Modality, ModelFormat};

    // The FROM line names the weights blob: two tags built from the same
    // GGUF share it even though their manifest digests differ (observed:
    // qwen3-vl-4b:64k and :32k both FROM sha256-abababababababababababababababababababababababababababababababab…). Group by it —
    // same weights = one asset, aliases = refs. Custom Modelfiles with
    // `FROM <model-name>` don't carry a blob path and are left untouched.
    if let Some(mf) = v.get("modelfile").and_then(|m| m.as_str()) {
        if let Some(digest) = mf.lines().find_map(|l| {
            let rest = l.trim().strip_prefix("FROM ")?;
            let name = rest.rsplit('/').next()?;
            let hex = name.strip_prefix("sha256-")?;
            (hex.len() == 64 && hex.chars().all(|c| c.is_ascii_hexdigit())).then(|| hex.to_string())
        }) {
            asset.content_hash = Some(digest.clone());
            asset.canonical_id = crate::model::canonical_id(
                ModelFormat::Gguf,
                asset.family.as_deref(),
                asset.quantization.as_deref(),
                Some(&digest),
            );
        }
    }

    // capabilities: ["completion", "tools", "vision", "thinking", …]
    if let Some(caps) = v.get("capabilities").and_then(|c| c.as_array()) {
        for c in caps.iter().filter_map(|c| c.as_str()) {
            match c {
                "tools" => push_cap(asset, Cap::Tools),
                "thinking" => push_cap(asset, Cap::Thinking),
                "vision" => push_modality(asset, Modality::Vision),
                "audio" => push_modality(asset, Modality::AudioStt),
                _ => {}
            }
        }
    }
    // families containing "clip" indicate a vision projector.
    if let Some(fams) = v.get("details").and_then(|d| d.get("families")).and_then(|f| f.as_array()) {
        if fams.iter().filter_map(|f| f.as_str()).any(|f| f.eq_ignore_ascii_case("clip")) {
            push_modality(asset, Modality::Vision);
        }
    }
    // Parameter count, any of three shapes ollama versions expose:
    // details.parameter_count (number), model_info.general.parameter_count
    // (number), details.parameter_size ("4.3B" string).
    if asset.param_count_b.is_none() {
        let from_number = v
            .get("details")
            .and_then(|d| d.get("parameter_count"))
            .and_then(|p| p.as_f64())
            .or_else(|| {
                v.get("model_info")
                    .and_then(|m| m.get("general.parameter_count"))
                    .and_then(|p| p.as_f64())
            });
        if let Some(p) = from_number {
            if p > 0.0 {
                asset.param_count_b = Some(p / 1e9);
            }
        } else if let Some(size) = v
            .get("details")
            .and_then(|d| d.get("parameter_size"))
            .and_then(|p| p.as_str())
        {
            // "4.3B" / "640M" / "7B" → billions.
            let num: f64 = size.trim_end_matches(|c: char| c.is_ascii_alphabetic()).parse().unwrap_or(0.0);
            let billions = if size.to_lowercase().ends_with('m') { num / 1000.0 } else { num };
            if billions > 0.0 {
                asset.param_count_b = Some(billions);
            }
        }
    }
    // model_info: {"<arch>.context_length": N, "<arch>.embedding_length": …}
    if asset.context_max.is_none() {
        if let Some(info) = v.get("model_info").and_then(|m| m.as_object()) {
            for (k, val) in info {
                if k.ends_with(".context_length") {
                    if let Some(n) = val.as_u64() {
                        asset.context_max = Some(n);
                        break;
                    }
                }
            }
        }
    }
}

fn push_cap(asset: &mut ModelAsset, cap: crate::model::ModelCapability) {
    if !asset.capabilities.contains(&cap) {
        asset.capabilities.push(cap);
    }
}

fn push_modality(asset: &mut ModelAsset, m: crate::model::Modality) {
    if !asset.modalities.contains(&m) {
        asset.modalities.push(m);
    }
}

/// `/api/ps` payload → loaded instances (vram/ttl/context).
fn parse_ps_response(body: &str) -> Vec<LoadedInstance> {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(body) else {
        return Vec::new();
    };
    v.get("models")
        .and_then(|m| m.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| {
                    let name = m.get("name").and_then(|n| n.as_str())?;
                    let digest = m
                        .get("model")
                        .and_then(|d| d.as_str())
                        .map(|d| d.trim_start_matches("sha256:").to_string());
                    let size_vram = m.get("size_vram").and_then(|s| s.as_u64()).unwrap_or(0);
                    let state = if size_vram == 0 {
                        InstanceState::Loading
                    } else {
                        InstanceState::Ready
                    };
                    let keep_alive = m
                        .get("expires_at")
                        .and_then(|e| e.as_str())
                        .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                        .map(|d| d.with_timezone(&chrono::Utc));
                    let instance_id = match &digest {
                        Some(d) => format!("ollama:{name}#{d}"),
                        None => format!("ollama:{name}"),
                    };
                    Some(LoadedInstance {
                        instance_id,
                        provider_id: "ollama".into(),
                        model_asset_id: None, // reconcile tier-1 matches via #digest
                        pid: None,
                        state,
                        vram_bytes: size_vram,
                        ram_bytes: m.get("size").and_then(|s| s.as_u64()).unwrap_or(0),
                        gpu_split_pct: None,
                        gpu_indices: vec![],
                        ctx_configured: m.get("context_length").and_then(|c| c.as_u64()),
                        kv_cache_bytes: None,
                        slots_total: None,
                        slots_busy: None,
                        keep_alive_expires_at: keep_alive,
                        prompt_tps: None,
                        gen_tps: None,
                        ttft_ms: None,
                        queue_depth: None,
                        uptime_sec: None,
                        endpoint_url: None,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

fn build_asset(name: &str, digest: Option<&str>, size: u64) -> ModelAsset {
    let (_base_name, quant) = split_tag(name);
    let quant = quant.or_else(|| crate::ops::extract_quantization(name));
    ModelAsset {
        canonical_id: crate::model::canonical_id(
            ModelFormat::Gguf,
            None,
            quant.as_deref(),
            digest,
        ),
        display_name: name.to_string(),
        provider_refs: vec![ProviderRef {
            provider_id: "ollama".into(),
            kind: ProviderKind::Ollama,
            local_ref: name.to_string(),
            quantization: quant.clone(),
        }],
        storage_paths: vec![],
        family: None,
        architecture: None,
        param_count_b: None,
        format: ModelFormat::Gguf,
        quantization: quant,
        apparent_bytes: size,
        unique_bytes: size,
        content_hash: digest.map(str::to_string),
        dedupe_group_id: None,
        context_max: None,
        modalities: vec![crate::model::Modality::Text],
        capabilities: vec![],
        companion_files: vec![],
        license: None,
        integrity_status: IntegrityStatus::Ok,
        last_modified: None,
        last_used_at: None,
    }
}

/// `qwen3:14b-q4_K_M` → ("qwen3", Some("Q4_K_M")) via tag suffix.
fn split_tag(name: &str) -> (String, Option<String>) {
    match name.split_once(':') {
        Some((repo, tag)) => {
            let q = crate::ops::extract_quantization(tag);
            (repo.to_string(), q)
        }
        None => (name.to_string(), None),
    }
}

/// Parse one manifest file (`manifests/registry.ollama.ai/library/<name>/<tag>`)
/// into an asset. content_hash = config digest; apparent = Σ layer sizes + config.
fn parse_manifest(root: &Path, manifest_path: &Path) -> Option<ModelAsset> {
    let raw = std::fs::read_to_string(manifest_path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let config_digest = v
        .get("config")
        .and_then(|c| c.get("digest"))
        .and_then(|d| d.as_str())
        .map(|d| d.trim_start_matches("sha256:").to_string());
    let layers = v.get("layers").and_then(|l| l.as_array()).cloned().unwrap_or_default();
    let total: u64 = layers
        .iter()
        .filter_map(|l| l.get("size").and_then(|s| s.as_u64()))
        .sum::<u64>()
        + v.get("config")
            .and_then(|c| c.get("size"))
            .and_then(|s| s.as_u64())
            .unwrap_or(0);

    // Path layout: .../manifests/<registry>/<namespace>/<name>/<tag>
    let rel = manifest_path.strip_prefix(root.join("manifests")).ok()?;
    let comps: Vec<_> = rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    if comps.len() < 4 {
        return None;
    }
    let (namespace, name, tag) = (&comps[comps.len() - 4], &comps[comps.len() - 3], &comps[comps.len() - 2]);
    let full_name = if namespace == "library" {
        format!("{name}:{tag}")
    } else {
        format!("{namespace}/{name}:{tag}")
    };
    let digest = config_digest.as_deref();
    let mut asset = build_asset(&full_name, digest, total);
    // Blob paths: blobs/sha256-<hex> for each layer.
    let mut paths = vec![manifest_path.to_path_buf()];
    for l in &layers {
        if let Some(d) = l.get("digest").and_then(|d| d.as_str()) {
            let hex = d.trim_start_matches("sha256:");
            let blob = root.join("blobs").join(format!("sha256-{hex}"));
            if blob.exists() {
                paths.push(blob);
            }
        }
    }
    asset.storage_paths = paths;
    asset.last_modified = std::fs::metadata(manifest_path)
        .ok()
        .and_then(|m| m.modified().ok())
        .map(|t| t.into());
    Some(asset)
}

#[async_trait::async_trait]
impl ProviderAdapter for OllamaAdapter {
    fn id(&self) -> String {
        "ollama".to_string()
    }

    async fn scan(&self) -> KestrelResult<ProviderScan> {
        let client = Self::client()?;
        let (provider, loaded, mut assets) = self.scan_live(&client).await;
        let disk_assets = self.scan_disk_manifests();
        // Server tags win over manifest parsing when both report the same digest.
        let mut merged = disk_assets;
        for a in assets.drain(..) {
            let dup = merged.iter_mut().find(|m| {
                m.content_hash.is_some()
                    && m.content_hash == a.content_hash
                    && !m.content_hash.as_deref().unwrap_or("").is_empty()
            });
            match dup {
                Some(m) => {
                    m.provider_refs.extend(a.provider_refs.clone());
                    if m.display_name.is_empty() {
                        m.display_name = a.display_name.clone();
                    }
                }
                None => merged.push(a),
            }
        }
        assets = merged;
        Ok(ProviderScan {
            provider,
            assets,
            loaded,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_response_parses_digests_and_sizes() {
        let body = r#"{"models":[{"name":"qwen3:14b-q4_K_M","size":8500000000,"digest":"sha256:deadbeef1234567890"},{"name":"nomic-embed-text","size":274302450,"digest":"sha256:cafef00d"}]}"#;
        let assets = parse_tags_response(body);
        assert_eq!(assets.len(), 2);
        assert_eq!(assets[0].content_hash.as_deref(), Some("deadbeef1234567890"));
        assert_eq!(assets[0].apparent_bytes, 8_500_000_000);
        assert_eq!(assets[0].display_name, "qwen3:14b-q4_K_M");
        assert_eq!(assets[0].quantization.as_deref(), Some("Q4_K_M"));
    }

    #[test]
    fn show_info_fills_capabilities_params_and_ctx() {
        let mut a = build_asset("qwen3:14b", Some("sha256:aa11"), 8_500_000_000);
        let v: serde_json::Value = serde_json::json!({
            "capabilities": ["completion", "tools", "thinking"],
            "details": {
                "families": ["qwen3"],
                "parameter_count": 8_030_202_880.0,
                "quantization_level": "Q4_K_M"
            },
            "model_info": { "qwen3.context_length": 40_960 }
        });
        apply_show_info(&mut a, &v);
        assert!(a.capabilities.contains(&crate::model::ModelCapability::Tools));
        assert!(a.capabilities.contains(&crate::model::ModelCapability::Thinking));
        assert!(!a.modalities.contains(&crate::model::Modality::Vision));
        assert!((a.param_count_b.unwrap() - 8.030_202_880).abs() < 1e-6);
        assert_eq!(a.context_max, Some(40_960));
    }

    #[test]
    fn show_info_param_count_from_model_info_and_string() {
        // Newer ollama: model_info.general.parameter_count (raw total).
        let mut a = build_asset("nanbeige:4.3b", Some("sha256:dd44"), 3_700_000_000);
        let v: serde_json::Value = serde_json::json!({
            "model_info": {
                "general.parameter_count": 4_169_800_704.0,
                "nanbeige.context_length": 524_288
            }
        });
        apply_show_info(&mut a, &v);
        assert!((a.param_count_b.unwrap() - 4.169_800_704).abs() < 1e-6);

        // Older ollama: details.parameter_size as a string.
        let mut b = build_asset("gemma:4b", Some("sha256:ee55"), 4_600_000_000);
        let v2: serde_json::Value = serde_json::json!({ "details": { "parameter_size": "9.2B" } });
        apply_show_info(&mut b, &v2);
        assert!((b.param_count_b.unwrap() - 9.2).abs() < 1e-9);

        let mut c = build_asset("tiny:640m", Some("sha256:ff66"), 400_000_000);
        let v3: serde_json::Value = serde_json::json!({ "details": { "parameter_size": "640M" } });
        apply_show_info(&mut c, &v3);
        assert!((c.param_count_b.unwrap() - 0.64).abs() < 1e-9);
    }

    #[test]
    fn show_info_weights_digest_groups_aliases() {
        // Two tags of one model: both FROM the same weights blob → same
        // content hash → merge_assets unions them later.
        let blob_from = "\
# Modelfile generated by \"ollama show\"
# To build it run `ollama create -f Modelfile`
FROM /usr/share/ollama/.ollama/models/blobs/sha256-abababababababababababababababababababababababababababababababab";
        let mut a = build_asset("qwen3-vl-4b:64k", Some("sha256:manifest1"), 3_300_000_000);
        a.family = Some("qwen3vl".into());
        a.quantization = Some("Q4_K_M".into());
        let v: serde_json::Value = serde_json::json!({ "modelfile": blob_from });
        apply_show_info(&mut a, &v);
        assert_eq!(
            a.content_hash.as_deref(),
            Some("abababababababababababababababababababababababababababababababab")
        );
        assert!(a.canonical_id.starts_with("gguf:qwen3vl:Q4_K_M:abababab"));

        // `FROM <model-name>` (custom Modelfile) must NOT touch the identity.
        let mut b = build_asset("custom:8b", Some("sha256:manifest2"), 4_000_000_000);
        let v2: serde_json::Value =
            serde_json::json!({ "modelfile": "FROM llama3:8b\nTEMPLATE x" });
        apply_show_info(&mut b, &v2);
        assert_eq!(b.content_hash.as_deref(), Some("sha256:manifest2"));
    }

    #[test]
    fn show_info_clip_family_and_vision_cap() {
        let mut a = build_asset("qwen3-vl:4b", Some("sha256:bb22"), 4_000_000_000);
        let v: serde_json::Value = serde_json::json!({
            "capabilities": ["completion", "vision"],
            "details": { "families": ["qwen3", "clip"] }
        });
        apply_show_info(&mut a, &v);
        assert!(a.modalities.contains(&crate::model::Modality::Vision));
        // vision capability but no tools
        assert!(a.capabilities.is_empty());
    }

    #[test]
    fn show_info_never_overwrites_richer_fields() {
        let mut a = build_asset("m:1b", Some("sha256:cc33"), 1_000_000_000);
        a.param_count_b = Some(1.1);
        a.context_max = Some(8192);
        let v: serde_json::Value = serde_json::json!({
            "details": { "parameter_count": 999 },
            "model_info": { "llama.context_length": 4096 }
        });
        apply_show_info(&mut a, &v);
        assert_eq!(a.param_count_b, Some(1.1), "existing param count kept");
        assert_eq!(a.context_max, Some(8192), "existing ctx kept");
    }

    #[test]
    fn malformed_tags_response_is_empty_not_panic() {
        assert!(parse_tags_response("garbage").is_empty());
        assert!(parse_tags_response("{}").is_empty());
    }

    #[test]
    fn ps_response_parses_vram_ttl_context() {
        let body = r#"{"models":[{"name":"qwen3:14b-q4_K_M","model":"deadbeef1234567890","size":8500000000,"size_vram":6100000000,"expires_at":"2099-01-01T00:00:00Z","context_length":32768}]}"#;
        let loaded = parse_ps_response(body);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].vram_bytes, 6_100_000_000);
        assert_eq!(loaded[0].ctx_configured, Some(32768));
        assert_eq!(loaded[0].state, InstanceState::Ready);
        assert!(loaded[0].instance_id.contains("#deadbeef1234567890"));
        assert!(loaded[0].keep_alive_expires_at.is_some());
    }

    #[test]
    fn zero_vram_means_loading() {
        let body = r#"{"models":[{"name":"m","model":"abc","size":1,"size_vram":0}]}"#;
        let loaded = parse_ps_response(body);
        assert_eq!(loaded[0].state, InstanceState::Loading);
    }

    #[test]
    fn host_precedence_config_over_env_over_default() {
        let mut cfg = Config::default();
        cfg.providers.insert(
            "ollama".into(),
            crate::config::ProviderConfig {
                enabled: true,
                host: Some("http://10.0.0.9:1234".into()),
                ports: vec![],
                extra_model_dirs: vec![],
            },
        );
        assert_eq!(resolve_host(&cfg), "http://10.0.0.9:1234");
        cfg.providers.get_mut("ollama").unwrap().host = None;
        // env fallback depends on test process env; just assert no panic + default form
        let h = resolve_host(&cfg);
        assert!(h.starts_with("http://"));
    }

    #[test]
    fn normalizes_bare_hosts() {
        assert_eq!(normalize_host("localhost:11435"), "http://localhost:11435");
        assert_eq!(
            normalize_host("127.0.0.1"),
            format!("http://127.0.0.1:{DEFAULT_PORT}")
        );
        assert_eq!(
            normalize_host("http://127.0.0.1:11434"),
            "http://127.0.0.1:11434"
        );
    }

    #[test]
    fn split_tag_extracts_quant() {
        assert_eq!(split_tag("qwen3:14b-q4_K_M").1.as_deref(), Some("Q4_K_M"));
        assert_eq!(split_tag("llama3").0, "llama3");
    }
}
