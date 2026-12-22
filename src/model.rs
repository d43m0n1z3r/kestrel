//! Canonical data model

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const SCHEMA_VERSION: &str = "1.0";

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    Ollama,
    LmStudio,
    LlamaCpp,
    Vllm,
    Sglang,
    Localai,
    Jan,
    Gpt4all,
    HfCache,
    RawDir,
    Custom,
}

impl ProviderKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ollama => "ollama",
            Self::LmStudio => "lmstudio",
            Self::LlamaCpp => "llama.cpp",
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
            Self::Localai => "localai",
            Self::Jan => "jan",
            Self::Gpt4all => "gpt4all",
            Self::HfCache => "hf",
            Self::RawDir => "raw",
            Self::Custom => "custom",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderStatus {
    Running,
    Stopped,
    Degraded,
    AuthRequired,
    Unreachable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiDialect {
    Openai,
    Anthropic,
    Ollama,
    Native,
}

/// Capability bitflags for a provider (`Provider.capabilities`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Capability(u32);

impl Capability {
    pub const LIST_DISK: Self = Self(1 << 0);
    pub const LIST_LIVE: Self = Self(1 << 1);
    pub const LOAD: Self = Self(1 << 2);
    pub const UNLOAD: Self = Self(1 << 3);
    pub const PULL: Self = Self(1 << 4);
    pub const DELETE: Self = Self(1 << 5);
    pub const METRICS: Self = Self(1 << 6);
    pub const SLOTS: Self = Self(1 << 7);
    pub const LOGS: Self = Self(1 << 8);

    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn bits(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    Gguf,
    Safetensors,
    Mlx,
    Onnx,
    Pth,
    Ckpt,
    Bin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Vision,
    Embed,
    Rerank,
    AudioStt,
    AudioTts,
    Image,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelCapability {
    Tools,
    Thinking,
    Fim,
    JsonSchema,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntegrityStatus {
    Ok,
    Incomplete,
    Corrupt,
    MissingShard,
    BrokenSymlink,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstanceState {
    Loading,
    Ready,
    Busy,
    Idle,
    Evicting,
    Error,
}

impl InstanceState {
    pub fn glyph(self) -> &'static str {
        match self {
            Self::Loading => "◐",
            Self::Ready => "●",
            Self::Busy => "▲",
            Self::Idle => "○",
            Self::Evicting => "◌",
            Self::Error => "✕",
        }
    }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompanionKind {
    Mmproj,
    Lora,
    Tokenizer,
    Config,
    Shard,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Companion {
    pub kind: CompanionKind,
    pub path: PathBuf,
    pub bytes: u64,
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderRef {
    pub provider_id: String,
    pub kind: ProviderKind,
    pub local_ref: String,
    pub quantization: Option<String>,
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelAsset {
    pub canonical_id: String,
    pub display_name: String,
    pub provider_refs: Vec<ProviderRef>,
    pub storage_paths: Vec<PathBuf>,
    pub family: Option<String>,
    pub architecture: Option<String>,
    pub param_count_b: Option<f64>,
    pub format: ModelFormat,
    pub quantization: Option<String>,
    pub apparent_bytes: u64,
    pub unique_bytes: u64,
    pub content_hash: Option<String>,
    pub dedupe_group_id: Option<String>,
    pub context_max: Option<u64>,
    pub modalities: Vec<Modality>,
    pub capabilities: Vec<ModelCapability>,
    pub companion_files: Vec<Companion>,
    pub license: Option<String>,
    pub integrity_status: IntegrityStatus,
    pub last_modified: Option<DateTime<Utc>>,
    pub last_used_at: Option<DateTime<Utc>>,
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedInstance {
    pub instance_id: String,
    pub provider_id: String,
    /// Linked `ModelAsset.canonical_id` — `None` = external/unmapped (never a ghost dupe).
    pub model_asset_id: Option<String>,
    pub pid: Option<u32>,
    pub state: InstanceState,
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    pub gpu_split_pct: Option<f32>,
    pub gpu_indices: Vec<u32>,
    pub ctx_configured: Option<u64>,
    pub kv_cache_bytes: Option<u64>,
    pub slots_total: Option<u32>,
    pub slots_busy: Option<u32>,
    pub keep_alive_expires_at: Option<DateTime<Utc>>,
    pub prompt_tps: Option<f64>,
    pub gen_tps: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub queue_depth: Option<u32>,
    pub uptime_sec: Option<u64>,
    pub endpoint_url: Option<String>,
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Provider {
    pub id: String,
    pub kind: ProviderKind,
    pub status: ProviderStatus,
    pub version: Option<String>,
    pub pid: Option<u32>,
    pub bind_addr: Option<String>,
    pub port: Option<u16>,
    pub base_urls: Vec<String>,
    pub api_dialects: Vec<ApiDialect>,
    pub auth_enabled: Option<bool>,
    pub capabilities: Capability,
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gpu {
    pub index: u32,
    pub name: String,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub temperature_c: Option<u32>,
    pub power_watts: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HostInfo {
    pub os: String,
    pub gpus: Vec<Gpu>,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
    #[serde(default)]
    pub cpu_usage_pct: f32,
    #[serde(default)]
    pub cpu_model: String,
    #[serde(default)]
    pub os_name: String,
    #[serde(default)]
    pub hostname: String,
    #[serde(default)]
    pub kernel: String,
    /// path on FUSE/NTFS mounts and must not ride the 1 s TUI tick).
    #[serde(default)]
    pub disk_used_bytes: u64,
    #[serde(default)]
    pub disk_total_bytes: u64,
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub schema_version: String,
    pub generated_at: DateTime<Utc>,
    pub host: HostInfo,
    pub providers: Vec<Provider>,
    pub models: Vec<ModelAsset>,
    pub loaded: Vec<LoadedInstance>,
    pub warnings: Vec<String>,
}

impl Snapshot {
    pub fn empty(host: HostInfo) -> Self {
        Self {
            schema_version: SCHEMA_VERSION.to_string(),
            generated_at: Utc::now(),
            host,
            providers: Vec::new(),
            models: Vec::new(),
            loaded: Vec::new(),
            warnings: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

pub fn canonical_id(
    format: ModelFormat,
    family: Option<&str>,
    quantization: Option<&str>,
    content_hash: Option<&str>,
) -> String {
    let hash8 = content_hash
        .map(|h| h.chars().take(8).collect::<String>())
        .unwrap_or_else(|| "unknown".into());
    format!(
        "{}:{}:{}:{}",
        format_label(format),
        family.unwrap_or("unknown"),
        quantization.unwrap_or("unknown"),
        hash8
    )
}

pub fn format_label(f: ModelFormat) -> &'static str {
    match f {
        ModelFormat::Gguf => "gguf",
        ModelFormat::Safetensors => "safetensors",
        ModelFormat::Mlx => "mlx",
        ModelFormat::Onnx => "onnx",
        ModelFormat::Pth => "pth",
        ModelFormat::Ckpt => "ckpt",
        ModelFormat::Bin => "bin",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_id_is_deterministic() {
        let a = canonical_id(ModelFormat::Gguf, Some("llama"), Some("Q4_K_M"), Some("abcdef123456"));
        let b = canonical_id(ModelFormat::Gguf, Some("llama"), Some("Q4_K_M"), Some("abcdef123456"));
        assert_eq!(a, b);
        assert_eq!(a, "gguf:llama:Q4_K_M:abcdef12");
    }

    #[test]
    fn snapshot_serializes_with_schema_version() {
        let snap = Snapshot::empty(HostInfo::default());
        let json = serde_json::to_string(&snap).unwrap();
        assert!(json.contains("\"schema_version\":\"1.0\""));
    }

    #[test]
    fn capability_bitflags() {
        let caps = Capability::LIST_DISK.union(Capability::LIST_LIVE);
        assert!(caps.contains(Capability::LIST_DISK));
        assert!(caps.contains(Capability::LIST_LIVE));
        assert!(!caps.contains(Capability::LOAD));
    }
}
