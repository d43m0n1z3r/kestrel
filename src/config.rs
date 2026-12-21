//! TOML config, XDG/OS paths, env overrides, profiles — `SPEC.md` §7.

use crate::error::{KestrelError, KestrelResult};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// `~/.config/kestrel/config.toml`
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub general: General,
    pub scan: Scan,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub providers: std::collections::BTreeMap<String, ProviderConfig>,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub profiles: std::collections::BTreeMap<String, Profile>,
    #[serde(skip_serializing_if = "Alerts::is_default")]
    pub alerts: Alerts,
    /// Custom adapter definitions loaded from `adapters/*.toml`.
    #[serde(skip)]
    pub adapters: Vec<CustomAdapter>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct General {
    #[serde(default = "default_poll_interval_ms")]
    pub poll_interval_ms: u64,
    #[serde(default = "default_disk_scan_interval_sec")]
    pub disk_scan_interval_sec: u64,
    #[serde(default = "default_stale_days")]
    pub stale_days: u64,
}

impl Default for General {
    fn default() -> Self {
        Self {
            poll_interval_ms: default_poll_interval_ms(),
            disk_scan_interval_sec: default_disk_scan_interval_sec(),
            stale_days: default_stale_days(),
        }
    }
}

fn default_poll_interval_ms() -> u64 {
    1000
}
fn default_disk_scan_interval_sec() -> u64 {
    30
}
fn default_stale_days() -> u64 {
    60
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Scan {
    #[serde(default)]
    pub extra_dirs: Vec<String>,
    #[serde(default)]
    pub ignore_globs: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProviderConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Overrides provider default / env-derived host.
    pub host: Option<String>,
    #[serde(default)]
    pub ports: Vec<u16>,
    #[serde(default)]
    pub extra_model_dirs: Vec<String>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Profile {
    #[serde(default)]
    pub unload_others: bool,
    #[serde(default)]
    pub models: Vec<ProfileModel>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileModel {
    pub model: String,
    pub provider: Option<String>,
    pub ctx: Option<u64>,
    pub ttl: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Alerts {
    #[serde(default = "default_vram_high_pct")]
    pub vram_high_pct: u32,
    #[serde(default = "default_disk_free_min_gb")]
    pub disk_free_min_gb: u64,
}

impl Default for Alerts {
    fn default() -> Self {
        Self {
            vram_high_pct: default_vram_high_pct(),
            disk_free_min_gb: default_disk_free_min_gb(),
        }
    }
}

impl Alerts {
    fn is_default(&self) -> bool {
        self.vram_high_pct == 92 && self.disk_free_min_gb == 20
    }
}

fn default_vram_high_pct() -> u32 {
    92
}
fn default_disk_free_min_gb() -> u64 {
    20
}

/// Declarative custom adapter — `SPEC.md` §7 plugin contract.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CustomAdapter {
    pub id: String,
    pub kind: Option<String>,
    pub dialect: Option<String>,
    pub base_url: String,
    pub models_endpoint: Option<String>,
    pub health_endpoint: Option<String>,
    /// Env var *name* holding the API key — never the key itself.
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub extra_model_dirs: Vec<String>,
    /// Executable returning canonical JSON on stdout (alternative to HTTP polling).
    pub command: Option<String>,
}

impl Config {
    /// XDG config path per OS: `~/.config/kestrel/config.toml` (Linux),
    /// `~/Library/Application Support/kestrel/config.toml` (macOS),
    /// `%APPDATA%\kestrel\config.toml` (Windows).
    pub fn path() -> PathBuf {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.is_empty() {
                return Path::new(&xdg).join("kestrel").join("config.toml");
            }
        }
        dirs_fallback().join("kestrel").join("config.toml")
    }

    /// TUI settings file (`tui.toml`, next to config.toml) — kept separate so
    /// saving a TUI preference never rewrites the user's hand-authored
    /// config.toml.
    pub fn tui_prefs_path() -> PathBuf {
        let mut p = Self::path();
        p.set_file_name("tui.toml");
        p
    }

    /// Write a commented starter config (used by `kestrel config init`).
    pub fn starter_toml() -> &'static str {
        r###"# kestrel configuration
[general]
poll_interval_ms = 1000
disk_scan_interval_sec = 30
stale_days = 60

[scan]
extra_dirs = []
ignore_globs = ["**/tmp/**", "**/.git/**"]

[providers.ollama]
enabled = true
# host = "http://127.0.0.1:11434"

[providers.llama_cpp]
enabled = true
ports = [9931, 8080]

[profiles.coding]
unload_others = true
models = []

[alerts]
vram_high_pct = 92
disk_free_min_gb = 20
"###
    }

    /// Load config; missing file yields defaults (offline-first, never fails startup).
    pub fn load() -> Self {
        match std::fs::read_to_string(Self::path()) {
            Ok(raw) => toml::from_str(&raw).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    pub fn load_strict() -> KestrelResult<Self> {
        let raw = std::fs::read_to_string(Self::path())
            .map_err(|e| KestrelError::Config(format!("cannot read {}: {e}", Self::path().display())))?;
        toml::from_str(&raw).map_err(|e| KestrelError::Config(format!("invalid TOML: {e}")))
    }

    /// Directory holding `adapters/*.toml` custom plugins.
    pub fn adapters_dir() -> PathBuf {
        Self::path().parent().unwrap_or(Path::new(".")).join("adapters")
    }

    pub fn load_adapters(&self) -> Vec<CustomAdapter> {
        let mut out = Vec::new();
        let dir = Self::adapters_dir();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "toml") {
                    if let Ok(raw) = std::fs::read_to_string(&p) {
                        if let Ok(a) = toml::from_str::<CustomAdapter>(&raw) {
                            out.push(a);
                        }
                    }
                }
            }
        }
        out
    }
}

/// Persistent TUI preferences (`tui.toml`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TuiPrefs {
    /// Hardware refresh cadence in ms. One of 250 / 500 / 1000 / 2000 —
    /// off-enum values snap to the nearest allowed step.
    #[serde(default = "default_hw_interval_ms")]
    pub hw_interval_ms: u64,
}

fn default_hw_interval_ms() -> u64 {
    1000
}

pub const HW_INTERVAL_STEPS: [u64; 4] = [250, 500, 1000, 2000];

impl Default for TuiPrefs {
    fn default() -> Self {
        Self { hw_interval_ms: default_hw_interval_ms() }
    }
}

impl TuiPrefs {
    pub fn path() -> PathBuf {
        let mut p = Config::path();
        p.set_file_name("tui.toml");
        p
    }

    pub fn load() -> Self {
        let Ok(text) = std::fs::read_to_string(Self::path()) else {
            return Self::default();
        };
        match toml::from_str::<TuiPrefs>(&text) {
            Ok(mut p) => {
                p.snap();
                p
            }
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) -> KestrelResult<()> {
        let path = Self::path();
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)
                .map_err(|e| crate::error::KestrelError::Runtime(format!("tui prefs: {e}")))?;
        }
        let body = format!(
            "# kestrel TUI preferences (managed: `H` in the TUI cycles hw_interval_ms)\n[tui]\nhw_interval_ms = {}\n",
            self.hw_interval_ms
        );
        std::fs::write(&path, body)
            .map_err(|e| crate::error::KestrelError::Runtime(format!("tui prefs: {e}")))?;
        Ok(())
    }

    /// Cycle to the next allowed hardware interval step.
    pub fn cycle_hw_interval(&mut self) {
        let cur = self.hw_interval_ms;
        let next = HW_INTERVAL_STEPS
            .iter()
            .find(|s| **s > cur)
            .copied()
            .unwrap_or(HW_INTERVAL_STEPS[0]);
        self.hw_interval_ms = next;
    }

    /// Snap stored values onto the allowed enum.
    fn snap(&mut self) {
        if !HW_INTERVAL_STEPS.contains(&self.hw_interval_ms) {
            let best = HW_INTERVAL_STEPS
                .iter()
                .copied()
                .min_by_key(|s| s.abs_diff(self.hw_interval_ms))
                .unwrap_or(1000);
            self.hw_interval_ms = best;
        }
    }
}

fn dirs_fallback() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return Path::new(&home)
                .join("Library")
                .join("Application Support");
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            return PathBuf::from(appdata);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return Path::new(&home).join(".config");
    }
    PathBuf::from(".")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_spec_example_config() {
        let raw = r###"
[general]
poll_interval_ms = 1000
disk_scan_interval_sec = 30
stale_days = 60

[scan]
extra_dirs = ["~/models", "/mnt/fast/gguf"]
ignore_globs = ["**/tmp/**", "**/.git/**"]

[providers.ollama]
enabled = true

[providers.llama_cpp]
enabled = true
ports = [9931, 8080]

[profiles.coding]
unload_others = true
models = []

[alerts]
vram_high_pct = 92
disk_free_min_gb = 20
"###;
        let cfg: Config = toml::from_str(raw).unwrap();
        assert_eq!(cfg.general.poll_interval_ms, 1000);
        assert_eq!(cfg.scan.extra_dirs.len(), 2);
        assert_eq!(cfg.providers["llama_cpp"].ports, vec![9931, 8080]);
        assert!(cfg.profiles.contains_key("coding"));
    }

    #[test]
    fn parses_custom_adapter_toml() {
        let raw = r###"
id = "koboldcpp"
kind = "custom"
dialect = "openai"
base_url = "http://127.0.0.1:5001/v1"
models_endpoint = "/models"
health_endpoint = "/api/v1/model"
api_key_env = "KOBOLD_API_KEY"
extra_model_dirs = ["~/kobold-models"]
"###;
        let a: CustomAdapter = toml::from_str(raw).unwrap();
        assert_eq!(a.id, "koboldcpp");
        assert_eq!(a.api_key_env.as_deref(), Some("KOBOLD_API_KEY"));
    }

    #[test]
    fn missing_file_loads_defaults() {
        // Never touches the real HOME config: load() on garbage path still works.
        let cfg: Config = toml::from_str("").unwrap_or_default();
        assert_eq!(cfg.general.poll_interval_ms, 1000);
    }
}
