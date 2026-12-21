//! Loose weights & multimodal folders — adapter implementing `ProviderAdapter`.
//!
//! Scans configured dirs (`[scan] extra_dirs` + `[providers.raw_dir]
//! extra_model_dirs`) header-only. Files with a weights extension that fail
//! to parse become `IntegrityStatus::Corrupt` synthetic assets — a scan never
//! crashes and never loads tensor weights. `ignore_globs` are applied
//! minimally: the literal fragments of each glob (e.g. `**/tmp/**` →
//! `/tmp/`) must all appear in the path to skip it.

use crate::config::Config;
use crate::error::KestrelResult;
use crate::model::{Capability, ModelAsset, Provider, ProviderKind, ProviderRef, ProviderStatus};
use crate::providers::localai::{corrupt_asset, expand_tilde};
use crate::providers::{ProviderAdapter, ProviderScan};
use std::path::{Path, PathBuf};

const MAX_FILES: usize = 2000;

#[derive(Debug, Clone)]
pub struct RawDirAdapter {
    dirs: Vec<String>,
    ignore_globs: Vec<String>,
}

impl RawDirAdapter {
    pub fn new(cfg: &Config) -> Self {
        let mut dirs = cfg.scan.extra_dirs.clone();
        dirs.extend(
            cfg.providers
                .get("raw_dir")
                .map(|p| p.extra_model_dirs.clone())
                .unwrap_or_default(),
        );
        Self {
            dirs,
            ignore_globs: cfg.scan.ignore_globs.clone(),
        }
    }
}

/// Literal fragments of a glob: `**/tmp/**` → ["/tmp/"], `**/.git/**` → ["/.git/"].
pub fn glob_literal_parts(glob: &str) -> Vec<String> {
    glob.split('*')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// A path is ignored when every literal fragment of the glob occurs in it.
pub fn is_ignored(path: &Path, ignore_globs: &[String]) -> bool {
    let s = path.to_string_lossy();
    ignore_globs
        .iter()
        .any(|glob| glob_literal_parts(glob).iter().all(|part| s.contains(part.as_str())))
}

/// Walk one dir (no symlink following), skipping ignored paths, capped by budget.
fn scan_dir_filtered(
    dir: &Path,
    ignore_globs: &[String],
    assets: &mut Vec<ModelAsset>,
    budget: &mut usize,
) {
    let walker = walkdir::WalkDir::new(dir)
        .follow_links(false)
        .max_depth(12)
        .into_iter()
        .filter_map(Result::ok);
    for entry in walker {
        if *budget == 0 {
            return;
        }
        let path = entry.path();
        if is_ignored(path, ignore_globs) {
            continue;
        }
        if !entry.file_type().is_file() {
            continue;
        }
        if crate::parsers::format_from_extension(path).is_none() {
            continue;
        }
        *budget -= 1;
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let asset = match crate::parsers::parse_any(path) {
            Ok(mut a) => {
                a.provider_refs.push(ProviderRef {
                    provider_id: "raw_dir".to_string(),
                    kind: ProviderKind::RawDir,
                    local_ref: name.clone(),
                    quantization: crate::ops::extract_quantization(&name),
                });
                a
            }
            // Parse failure → minimal Corrupt asset; the scan never crashes.
            Err(_) => corrupt_asset(path, "raw_dir", ProviderKind::RawDir),
        };
        assets.push(asset);
    }
}

#[async_trait::async_trait]
impl ProviderAdapter for RawDirAdapter {
    fn id(&self) -> String {
        "raw_dir".to_string()
    }

    async fn scan(&self) -> KestrelResult<ProviderScan> {
        // No dirs configured → no provider row (no cwd fallback, per SPEC §5).
        if self.dirs.is_empty() {
            return Ok(ProviderScan::default());
        }

        let mut assets = Vec::new();
        let mut budget = MAX_FILES;
        for d in &self.dirs {
            let dir: PathBuf = expand_tilde(d);
            if !dir.is_dir() {
                continue;
            }
            scan_dir_filtered(&dir, &self.ignore_globs, &mut assets, &mut budget);
            if budget == 0 {
                break;
            }
        }

        let status = if assets.is_empty() {
            ProviderStatus::Stopped
        } else {
            ProviderStatus::Running
        };
        Ok(ProviderScan {
            provider: Some(Provider {
                id: "raw_dir".to_string(),
                kind: ProviderKind::RawDir,
                status,
                version: None,
                pid: None,
                bind_addr: None,
                port: None,
                base_urls: Vec::new(),
                api_dialects: Vec::new(),
                auth_enabled: None,
                capabilities: Capability::LIST_DISK,
            }),
            assets,
            loaded: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{IntegrityStatus, ModelFormat};

    fn valid_safetensors_bytes() -> Vec<u8> {
        let json = br#"{"weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let mut file = Vec::new();
        file.extend_from_slice(&(json.len() as u64).to_le_bytes());
        file.extend_from_slice(json);
        file.extend_from_slice(&[0u8; 16]);
        file
    }

    #[test]
    fn glob_literal_parts_split_on_stars() {
        assert_eq!(glob_literal_parts("**/tmp/**"), vec!["/tmp/".to_string()]);
        assert_eq!(glob_literal_parts("**/.git/**"), vec!["/.git/".to_string()]);
        assert_eq!(glob_literal_parts("a*b*c"), vec!["a".to_string(), "b".to_string(), "c".to_string()]);
        assert!(glob_literal_parts("***").is_empty());
    }

    #[test]
    fn is_ignored_matches_all_fragments() {
        let globs = vec!["**/tmp/**".to_string(), "**/.git/**".to_string()];
        assert!(is_ignored(Path::new("/data/tmp/cache/model.gguf"), &globs));
        assert!(is_ignored(Path::new("/data/repo/.git/x.gguf"), &globs));
        assert!(!is_ignored(Path::new("/data/models/model.gguf"), &globs));
        // /data/tmpx/ does NOT contain the literal "/tmp/".
        assert!(!is_ignored(Path::new("/data/tmpx/model.gguf"), &globs));
    }

    #[test]
    fn scans_valid_and_corrupt_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("good.safetensors"), valid_safetensors_bytes()).unwrap();
        std::fs::write(dir.path().join("garbage.gguf"), b"definitely not GGUF").unwrap();
        std::fs::write(dir.path().join("notes.txt"), "ignored, unknown extension").unwrap();

        let mut assets = Vec::new();
        let mut budget = MAX_FILES;
        scan_dir_filtered(dir.path(), &[], &mut assets, &mut budget);

        assert_eq!(assets.len(), 2, "unknown extensions are skipped, not counted");
        let ok = assets.iter().find(|a| a.format == ModelFormat::Safetensors).unwrap();
        assert_eq!(ok.integrity_status, IntegrityStatus::Ok);
        assert_eq!(ok.provider_refs[0].provider_id, "raw_dir");
        assert_eq!(ok.provider_refs[0].kind, ProviderKind::RawDir);
        let corrupt = assets.iter().find(|a| a.format == ModelFormat::Gguf).unwrap();
        assert_eq!(corrupt.integrity_status, IntegrityStatus::Corrupt);
    }

    #[test]
    fn ignore_globs_skip_matching_subtrees() {
        // NOTE: tempfile dirs live under /tmp on Linux, so a `**/tmp/**` glob
        // would match the tempdir root itself — use a neutral subdir name.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("good.safetensors"), valid_safetensors_bytes()).unwrap();
        let skip = dir.path().join("skipme");
        std::fs::create_dir_all(&skip).unwrap();
        std::fs::write(skip.join("skipped.gguf"), b"GGUF-not-really").unwrap();

        let mut assets = Vec::new();
        let mut budget = MAX_FILES;
        scan_dir_filtered(
            dir.path(),
            &["**/skipme/**".to_string()],
            &mut assets,
            &mut budget,
        );
        assert_eq!(assets.len(), 1, "ignored subtree excluded");
        assert_eq!(assets[0].format, ModelFormat::Safetensors);
    }

    #[test]
    fn no_dirs_configured_yields_no_provider() {
        let cfg = Config::default();
        let a = RawDirAdapter::new(&cfg);
        let scan = tokio::runtime::Runtime::new().unwrap().block_on(a.scan()).unwrap();
        assert!(scan.provider.is_none());
        assert!(scan.assets.is_empty());
    }

    #[test]
    fn configured_dirs_are_merged_from_scan_and_provider_sections() {
        let cfg: Config = toml::from_str(
            r#"
[scan]
extra_dirs = ["/a", "/b"]

[providers.raw_dir]
extra_model_dirs = ["/c"]
"#,
        )
        .unwrap();
        let a = RawDirAdapter::new(&cfg);
        assert_eq!(a.dirs.len(), 3);
    }
}
