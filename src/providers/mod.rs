//! `ProviderAdapter` trait + capability registry — `SPEC.md` §5.
//!
//! Every adapter returns `KestrelError::UnsupportedByProvider` for verbs it
//! cannot perform — never silent failure. Probes only loopback / configured endpoints.

use crate::config::Config;
use crate::error::KestrelResult;
use crate::model::{LoadedInstance, ModelAsset, Provider};
use async_trait::async_trait;

/// What one provider scan yields: provider info + disk assets + live instances.
#[derive(Debug, Default, Clone)]
pub struct ProviderScan {
    pub provider: Option<Provider>,
    pub assets: Vec<ModelAsset>,
    pub loaded: Vec<LoadedInstance>,
}

#[async_trait]
pub trait ProviderAdapter: Send + Sync {
    /// Stable instance id, e.g. `ollama` or `llama_cpp:9931`.
    fn id(&self) -> String;

    /// One combined scan pass (disk + live). Fast, header-only, never loads weights.
    async fn scan(&self) -> KestrelResult<ProviderScan>;
}

pub mod discover;
pub mod ollama;
pub mod lmstudio;
pub mod llama_cpp;
pub mod vllm;
pub mod sglang;
pub mod hf_cache;
pub mod localai;
pub mod jan;
pub mod gpt4all;
pub mod raw_dir;
pub mod custom;

use std::sync::Arc;

/// Build the ordered adapter registry for one scan pass.
/// Order matters only for stable output; each adapter is independent.
pub fn registry(cfg: &Config) -> Vec<Arc<dyn ProviderAdapter>> {
    let mut out: Vec<Arc<dyn ProviderAdapter>> = Vec::new();
    macro_rules! push {
        ($modname:ident, $ctor:expr) => {
            if enabled(cfg, stringify!($modname)) {
                out.push(Arc::new($ctor(cfg)));
            }
        };
    }
    push!(ollama, ollama::OllamaAdapter::new);
    push!(lmstudio, lmstudio::LmStudioAdapter::new);
    push!(llama_cpp, llama_cpp::LlamaCppAdapter::new);
    push!(vllm, vllm::VllmAdapter::new);
    push!(sglang, sglang::SglangAdapter::new);
    push!(hf_cache, hf_cache::HfCacheAdapter::new);
    push!(localai, localai::LocalaiAdapter::new);
    push!(jan, jan::JanAdapter::new);
    push!(gpt4all, gpt4all::Gpt4allAdapter::new);
    push!(raw_dir, raw_dir::RawDirAdapter::new);
    // Custom adapters always run (they are user-declared, no default disable).
    out.push(Arc::new(custom::CustomAdapterSet::new(cfg)));
    out
}

fn enabled(cfg: &Config, key: &str) -> bool {
    cfg.providers
        .get(key)
        .map(|p| p.enabled)
        .unwrap_or(true)
}
