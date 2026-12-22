//! `ProviderAdapter` trait + capability registry

use crate::config::Config;
use crate::error::KestrelResult;
use crate::model::{LoadedInstance, ModelAsset, Provider};
use async_trait::async_trait;

#[derive(Debug, Default, Clone)]
pub struct ProviderScan {
    pub provider: Option<Provider>,
    pub assets: Vec<ModelAsset>,
    pub loaded: Vec<LoadedInstance>,
}

#[async_trait]
pub trait ProviderAdapter: Send + Sync {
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
    out.push(Arc::new(custom::CustomAdapterSet::new(cfg)));
    out
}

fn enabled(cfg: &Config, key: &str) -> bool {
    cfg.providers
        .get(key)
        .map(|p| p.enabled)
        .unwrap_or(true)
}
