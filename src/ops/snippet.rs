//! Snippet — ready-to-export env vars and curl/Python snippets for a live
//! endpoint (`SPEC.md` §6.G `env` / `snippet`).
//!
//! Secret hygiene: API keys are referenced by env-var *name* only — never
//! printed, never embedded in a snippet.

use crate::config::Config;
use crate::error::{KestrelError, KestrelResult};
use crate::model::InstanceState;
use crate::ops::lifecycle::ollama_base;
use crate::providers::registry;

#[derive(Debug, Default, serde::Serialize)]
pub struct SnippetReport {
    pub summary: String,
    /// `env` / `curl` / `python` → rendered snippet.
    pub fields: std::collections::BTreeMap<String, String>,
}

// ---------------------------------------------------------------------------
// Endpoint helpers
// ---------------------------------------------------------------------------

/// Strip a trailing `/v1` (and trailing slashes) so `{base}/v1/...` paths can
/// be built without doubling. `"http://h:11434/v1/"` → `"http://h:11434"`;
/// already-bare endpoints are returned unchanged.
pub fn derive_base(endpoint: &str) -> String {
    let mut s = endpoint.trim().trim_end_matches('/').to_string();
    if s.ends_with("/v1") {
        s.truncate(s.len() - 3);
        s = s.trim_end_matches('/').to_string();
    }
    s
}

// ---------------------------------------------------------------------------
// Snippet builders
// ---------------------------------------------------------------------------

/// Shell exports: OPENAI_BASE_URL (with `/v1`), MODEL_ID, and a key note that
/// never contains key material.
pub fn env_exports(endpoint: &str, model_id: &str) -> String {
    format!(
        "export OPENAI_BASE_URL={}/v1\nexport MODEL_ID={}\n# OPENAI_API_KEY: set from your key env var — never printed by kestrel",
        derive_base(endpoint),
        model_id
    )
}

/// Streaming curl one-liner against the OpenAI dialect.
pub fn curl_snippet(endpoint: &str, model_id: &str) -> String {
    format!(
        "curl -N -s -X POST {}/v1/chat/completions -H 'Content-Type: application/json' -d '{{\"model\":\"{}\",\"stream\":true,\"messages\":[{{\"role\":\"user\",\"content\":\"Hello\"}}]}}'",
        derive_base(endpoint),
        model_id
    )
}

/// Python (openai >= 1.x) streaming example; key read from the environment.
pub fn python_snippet(endpoint: &str, model_id: &str) -> String {
    format!(
        "import os\nfrom openai import OpenAI\n\nclient = OpenAI(\n    base_url=\"{}/v1\",\n    api_key=os.environ[\"OPENAI_API_KEY\"],\n)\n\nstream = client.chat.completions.create(\n    model=\"{}\",\n    messages=[{{\"role\": \"user\", \"content\": \"Hello\"}}],\n    stream=True,\n)\nfor chunk in stream:\n    delta = chunk.choices[0].delta\n    if delta.content:\n        print(delta.content, end=\"\", flush=True)",
        derive_base(endpoint),
        model_id
    )
}

/// Extract a provider-usable model id from a LoadedInstance: Ollama instances
/// carry `ollama:<tag>#<hash>` — the tag is what /v1 endpoints accept.
fn usable_model_id(instance: &crate::model::LoadedInstance) -> String {
    let id = &instance.instance_id;
    if let Some(rest) = id.strip_prefix("ollama:") {
        if let Some((tag, _hash)) = rest.split_once('#') {
            return tag.to_string();
        }
        return rest.to_string();
    }
    instance
        .model_asset_id
        .clone()
        .unwrap_or_else(|| id.clone())
}

/// Does this instance look like it serves `model`? (Substring match across
/// instance id, linked asset id, and endpoint URL.)
fn instance_matches(instance: &crate::model::LoadedInstance, model: &str) -> bool {
    let m = model.to_lowercase();
    instance.instance_id.to_lowercase().contains(&m)
        || instance
            .model_asset_id
            .as_deref()
            .is_some_and(|a| a.to_lowercase().contains(&m))
        || instance
            .endpoint_url
            .as_deref()
            .is_some_and(|e| e.to_lowercase().contains(&m))
}

/// `env <model>` / `snippet <model>`: find a Ready instance matching `model`
/// and render all three snippets against its real endpoint + usable model id.
pub async fn for_model(cfg: &Config, model: &str) -> KestrelResult<SnippetReport> {
    for adapter in registry(cfg) {
        let scan = match adapter.scan().await {
            Ok(s) => s,
            Err(_) => continue,
        };
        let Some(instance) = scan.loaded.iter().find(|i| {
            i.state == InstanceState::Ready && instance_matches(i, model)
        }) else {
            continue;
        };
        let endpoint = instance.endpoint_url.clone().or_else(|| {
            scan.provider.as_ref().and_then(|p| p.base_urls.first().cloned())
        });
        let Some(endpoint) = endpoint else { continue };
        let model_id = usable_model_id(instance);
        let mut fields = std::collections::BTreeMap::new();
        fields.insert("env".to_string(), env_exports(&endpoint, &model_id));
        fields.insert("curl".to_string(), curl_snippet(&endpoint, &model_id));
        fields.insert("python".to_string(), python_snippet(&endpoint, &model_id));
        return Ok(SnippetReport {
            summary: format!(
                "snippets for {model_id} at {endpoint} (OPENAI_API_KEY read from env, never printed)"
            ),
            fields,
        });
    }
    // Not loaded anywhere: an installed ollama tag is still servable — the
    // server loads it on the first request. Render against the base URL.
    for adapter in registry(cfg) {
        let scan = match adapter.scan().await {
            Ok(s) => s,
            Err(_) => continue,
        };
        let Some(a) = scan.assets.iter().find(|a| {
            a.display_name.to_lowercase().contains(&model.to_lowercase())
                || a.provider_refs.iter().any(|r| {
                    r.local_ref.to_lowercase().contains(&model.to_lowercase())
                })
        }) else {
            continue;
        };
        let Some(r) = a.provider_refs.iter().find(|r| {
            r.kind == crate::model::ProviderKind::Ollama
        }) else {
            continue;
        };
        let endpoint = scan
            .provider
            .as_ref()
            .and_then(|p| p.base_urls.first().cloned())
            .unwrap_or_else(|| ollama_base(cfg));
        let mut fields = std::collections::BTreeMap::new();
        fields.insert("env".to_string(), env_exports(&endpoint, &r.local_ref));
        fields.insert("curl".to_string(), curl_snippet(&endpoint, &r.local_ref));
        fields.insert("python".to_string(), python_snippet(&endpoint, &r.local_ref));
        return Ok(SnippetReport {
            summary: format!(
                "snippets for {} at {endpoint} — NOT LOADED (ollama loads it on the first request; pre-warm with `kestrel load {}`); OPENAI_API_KEY read from env, never printed",
                r.local_ref, r.local_ref
            ),
            fields,
        });
    }
    Err(KestrelError::ProviderUnreachable(format!(
        "no installed or loaded model matching `{model}` — see `kestrel ls` (ollama-only fallback; load other providers first)"
    )))
}

// ---------------------------------------------------------------------------
// run()
// ---------------------------------------------------------------------------

pub fn run() -> KestrelResult<SnippetReport> {
    let cfg = Config::load();
    let rt = tokio::runtime::Runtime::new().map_err(|e| KestrelError::Runtime(e.to_string()))?;
    rt.block_on(async {
        for adapter in registry(&cfg) {
            let scan = match adapter.scan().await {
                Ok(s) => s,
                Err(_) => continue,
            };
            let Some(instance) = scan.loaded.iter().find(|i| {
                i.state == InstanceState::Ready && i.endpoint_url.is_some()
            }) else {
                continue;
            };
            let endpoint = instance.endpoint_url.clone().unwrap_or_default();
            let model_id = instance
                .model_asset_id
                .clone()
                .unwrap_or_else(|| instance.instance_id.clone());
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("env".to_string(), env_exports(&endpoint, &model_id));
            fields.insert("curl".to_string(), curl_snippet(&endpoint, &model_id));
            fields.insert("python".to_string(), python_snippet(&endpoint, &model_id));
            return Ok(SnippetReport {
                summary: format!(
                    "snippets for {model_id} at {endpoint} (OPENAI_API_KEY read from env, never printed)"
                ),
                fields,
            });
        }
        Ok(SnippetReport {
            summary: "no loaded model with a live endpoint — load one first (use: kestrel load <model>)"
                .to_string(),
            fields: std::collections::BTreeMap::new(),
        })
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const EP: &str = "http://127.0.0.1:11434";
    const MODEL: &str = "qwen3:4b";

    #[test]
    fn derive_base_strips_v1_and_slashes() {
        assert_eq!(derive_base("http://127.0.0.1:11434/v1/"), EP);
        assert_eq!(derive_base("http://127.0.0.1:11434/v1"), EP);
        assert_eq!(derive_base("http://127.0.0.1:11434/"), EP);
        assert_eq!(derive_base("http://127.0.0.1:11434"), EP);
    }

    #[test]
    fn env_exports_shape_and_no_secrets() {
        let s = env_exports(EP, MODEL);
        assert!(s.contains("export OPENAI_BASE_URL="));
        assert!(s.contains("/v1"));
        assert!(s.contains("MODEL_ID=qwen3:4b"));
        assert!(!s.contains("sk-"));
        assert!(!s.contains("Bearer"));
        assert!(s.contains("never printed by kestrel"));
    }

    #[test]
    fn curl_snippet_shape() {
        let s = curl_snippet(EP, MODEL);
        assert!(s.contains("-N"));
        assert!(s.contains("chat/completions"));
        assert!(s.contains(MODEL));
        assert!(s.contains("\"stream\":true"));
        assert!(s.starts_with("curl -N -s -X POST http://127.0.0.1:11434/v1/chat/completions"));
    }

    #[test]
    fn python_snippet_shape() {
        let s = python_snippet(EP, MODEL);
        assert!(s.contains("OpenAI("));
        assert!(s.contains("base_url="));
        assert!(s.contains(MODEL));
        assert!(s.contains("api_key=os.environ[\"OPENAI_API_KEY\"]"));
        assert!(!s.contains("sk-"));
    }

    #[test]
    fn snippets_survive_v1_suffixed_endpoints() {
        let s = env_exports("http://127.0.0.1:8080/v1/", MODEL);
        assert!(s.contains("OPENAI_BASE_URL=http://127.0.0.1:8080/v1"));
        assert!(!s.contains("/v1/v1"));
    }

    #[test]
    fn usable_model_id_extracts_ollama_tag() {
        use crate::model::{InstanceState, LoadedInstance};
        let inst = LoadedInstance {
            instance_id: "ollama:nanbeige-4.3-3b:64k#c1f89d20".into(),
            provider_id: "ollama".into(),
            model_asset_id: None,
            pid: None,
            state: InstanceState::Ready,
            vram_bytes: 0,
            ram_bytes: 0,
            gpu_split_pct: None,
            gpu_indices: vec![],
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
            endpoint_url: None,
        };
        assert_eq!(usable_model_id(&inst), "nanbeige-4.3-3b:64k");
        assert!(instance_matches(&inst, "nanbeige"));
        assert!(!instance_matches(&inst, "qwen3"));
    }
}
