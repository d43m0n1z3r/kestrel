//! Hugging Face Hub / Xet / Transformers / MLX caches — adapter implementing
//! `ProviderAdapter`. Disk-only (no HTTP).
//!
//! Cache-root precedence (SPEC §5, verified by unit tests):
//! `HF_HUB_CACHE` → `HUGGINGFACE_HUB_CACHE` → `$HF_HOME/hub` →
//! `$XDG_CACHE_HOME/huggingface/hub` → `~/.cache/huggingface/hub`.
//!
//! Layout: `hub/models--Org--Name/snapshots/<commit>/<files>` where files are
//! symlinks into `blobs/<sha>` (possibly xet-backed). Broken symlinks surface
//! as `IntegrityStatus::BrokenSymlink` assets and flip the provider to
//! `Degraded`. `unique_bytes` dedupes by resolved blob path within one scan
//! pass: the first link to a blob counts its full size, later links count 0.

use crate::config::Config;
use crate::error::KestrelResult;
use crate::model::{
    Capability, IntegrityStatus, ModelAsset, ModelFormat, Modality, Provider, ProviderKind,
    ProviderRef, ProviderStatus,
};
use crate::providers::{ProviderAdapter, ProviderScan};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const MODEL_EXTENSIONS: &[&str] = &["safetensors", "gguf", "bin", "onnx", "mlx"];
/// Hard cap so a gigantic cache can never stall the snapshot.
const MAX_FILES: usize = 4000;

#[derive(Debug, Clone)]
pub struct HfCacheAdapter {
    /// Additional cache dirs from `[providers.hf_cache] extra_model_dirs`.
    extra_model_dirs: Vec<String>,
}

impl HfCacheAdapter {
    pub fn new(cfg: &Config) -> Self {
        Self {
            extra_model_dirs: cfg
                .providers
                .get("hf_cache")
                .map(|p| p.extra_model_dirs.clone())
                .unwrap_or_default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Cache-root resolution
// ---------------------------------------------------------------------------

/// Resolve the HF hub cache root from the live process environment.
pub fn resolve_cache_root() -> PathBuf {
    resolve_cache_root_with(&|k| std::env::var(k).ok().filter(|v| !v.is_empty()))
}

/// Testable core: takes an env-var lookup override.
pub fn resolve_cache_root_with(env: &dyn Fn(&str) -> Option<String>) -> PathBuf {
    // Empty-string values are treated as unset (spec test contract).
    let get = |key: &str| env(key).filter(|v| !v.is_empty());
    if let Some(p) = get("HF_HUB_CACHE") {
        return PathBuf::from(p);
    }
    if let Some(p) = get("HUGGINGFACE_HUB_CACHE") {
        return PathBuf::from(p);
    }
    if let Some(hf_home) = get("HF_HOME") {
        return Path::new(&hf_home).join("hub");
    }
    if let Some(xdg) = get("XDG_CACHE_HOME") {
        return Path::new(&xdg).join("huggingface").join("hub");
    }
    let home = get("HOME")
        .or_else(|| get("USERPROFILE"))
        .unwrap_or_else(|| ".cache".to_string());
    Path::new(&home).join(".cache").join("huggingface").join("hub")
}

/// `models--Org--Name` → `Org/Name` (HF only encodes `/` as `--`).
fn repo_id_from(dir_name: &str) -> Option<String> {
    let rest = dir_name.strip_prefix("models--")?;
    if rest.is_empty() {
        return None;
    }
    Some(match rest.split_once("--") {
        Some((org, name)) if !org.is_empty() && !name.is_empty() => format!("{org}/{name}"),
        _ => rest.to_string(),
    })
}

// ---------------------------------------------------------------------------
// Scanning
// ---------------------------------------------------------------------------

fn provider_row(status: ProviderStatus) -> Provider {
    Provider {
        id: "hf_cache".to_string(),
        kind: ProviderKind::HfCache,
        status,
        version: None,
        pid: None,
        bind_addr: None,
        port: None,
        base_urls: Vec::new(),
        api_dialects: Vec::new(),
        auth_enabled: None,
        capabilities: Capability::LIST_DISK,
    }
}

/// One full disk pass over a hub root. Returns assets + broken-symlink count.
fn scan_tree(root: &Path) -> (Vec<ModelAsset>, usize) {
    let mut assets = Vec::new();
    let mut broken = 0usize;
    let mut seen_blobs: HashSet<PathBuf> = HashSet::new();
    let mut budget = MAX_FILES;

    let Ok(model_dirs) = std::fs::read_dir(root) else {
        return (assets, broken);
    };
    for repo in model_dirs.flatten() {
        let repo_path = repo.path();
        if !repo_path.is_dir() {
            continue;
        }
        let Some(repo_id) = repo_id_from(repo.file_name().to_string_lossy().as_ref()) else {
            continue;
        };
        let snapshots = repo_path.join("snapshots");
        let Ok(commits) = std::fs::read_dir(&snapshots) else {
            continue;
        };
        for commit in commits.flatten() {
            if !commit.path().is_dir() {
                continue;
            }
            scan_snapshot_dir(
                &commit.path(),
                &repo_id,
                &mut seen_blobs,
                &mut assets,
                &mut broken,
                &mut budget,
            );
            if budget == 0 {
                return (assets, broken);
            }
        }
    }
    (assets, broken)
}

fn is_model_file(name: &str) -> bool {
    Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| MODEL_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

#[allow(clippy::too_many_arguments)]
fn scan_snapshot_dir(
    dir: &Path,
    repo_id: &str,
    seen_blobs: &mut HashSet<PathBuf>,
    assets: &mut Vec<ModelAsset>,
    broken: &mut usize,
    budget: &mut usize,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    // Deterministic order (read_dir is arbitrary): sort by file name so
    // unique_bytes attribution and --json output are reproducible.
    let mut names: Vec<std::fs::DirEntry> = entries.flatten().collect();
    names.sort_by_key(|e| e.file_name());
    for entry in names {
        if *budget == 0 {
            return;
        }
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            // Nested snapshot layout (subfolders per architecture / onnx dirs).
            scan_snapshot_dir(&path, repo_id, seen_blobs, assets, broken, budget);
            continue;
        }
        if !is_model_file(&name) {
            continue;
        }
        *budget -= 1;

        // Symlink resolution: HF snapshot files are symlinks into blobs/.
        let meta_follow = std::fs::metadata(&path); // follows symlinks
        let is_symlink = std::fs::symlink_metadata(&path)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false);

        if is_symlink && meta_follow.is_err() {
            *broken += 1;
            assets.push(synthetic_asset(
                &path,
                repo_id,
                IntegrityStatus::BrokenSymlink,
                0,
                0,
            ));
            continue;
        }

        let apparent = meta_follow.as_ref().map(|m| m.len()).unwrap_or(0);
        let integrity = if name.contains(".incomplete") {
            IntegrityStatus::Incomplete
        } else {
            crate::parsers::integrity_of(&path)
        };

        // unique_bytes: dedupe by canonical (resolved) path within this scan pass.
        let canonical = std::fs::canonicalize(&path).ok();
        let already_counted = canonical
            .as_ref()
            .map(|c| !seen_blobs.insert(c.clone()))
            .unwrap_or(false);
        let unique = if already_counted { 0 } else { apparent };

        let asset = match crate::parsers::parse_any(&path) {
            Ok(mut a) => {
                a.integrity_status = integrity;
                a.provider_refs.push(ProviderRef {
                    provider_id: "hf_cache".to_string(),
                    kind: ProviderKind::HfCache,
                    local_ref: repo_id.to_string(),
                    quantization: crate::ops::extract_quantization(&name),
                });
                a.unique_bytes = unique;
                a
            }
            Err(_) => synthetic_asset(&path, repo_id, integrity, apparent, unique),
        };
        assets.push(asset);
    }
}

/// Minimal asset for files we cannot parse (or cannot even stat).
fn synthetic_asset(
    path: &Path,
    repo_id: &str,
    integrity: IntegrityStatus,
    apparent: u64,
    unique: u64,
) -> ModelAsset {
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let format = crate::parsers::format_from_extension(path).unwrap_or(ModelFormat::Bin);
    ModelAsset {
        canonical_id: format!("hf_cache:corrupt:{repo_id}:{name}"),
        display_name: name.clone(),
        provider_refs: vec![ProviderRef {
            provider_id: "hf_cache".to_string(),
            kind: ProviderKind::HfCache,
            local_ref: repo_id.to_string(),
            quantization: crate::ops::extract_quantization(&name),
        }],
        storage_paths: vec![path.to_path_buf()],
        family: None,
        architecture: None,
        param_count_b: None,
        format,
        quantization: None,
        apparent_bytes: apparent,
        unique_bytes: unique,
        content_hash: None,
        dedupe_group_id: None,
        context_max: None,
        modalities: vec![Modality::Text],
        capabilities: Vec::new(),
        companion_files: Vec::new(),
        license: None,
        integrity_status: integrity,
        last_modified: None,
        last_used_at: None,
    }
}

/// Scan extra configured dirs with the same snapshot-style rules (flat walk).
fn scan_extra_dirs(dirs: &[String], assets: &mut Vec<ModelAsset>) {
    let mut seen_blobs: HashSet<PathBuf> = HashSet::new();
    let mut broken = 0usize;
    let mut budget = MAX_FILES;
    for d in dirs {
        let path = expand_tilde(d);
        if !path.is_dir() {
            continue;
        }
        scan_snapshot_dir(&path, "extra", &mut seen_blobs, assets, &mut broken, &mut budget);
        if budget == 0 {
            return;
        }
    }
}

fn expand_tilde(p: &str) -> PathBuf {
    if p == "~" {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home);
        }
    }
    if let Some(rest) = p.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return Path::new(&home).join(rest);
        }
    }
    PathBuf::from(p)
}

#[async_trait::async_trait]
impl ProviderAdapter for HfCacheAdapter {
    fn id(&self) -> String {
        "hf_cache".to_string()
    }

    async fn scan(&self) -> KestrelResult<ProviderScan> {
        let root = resolve_cache_root();
        let mut assets = Vec::new();
        let mut broken = 0usize;
        let mut root_exists = false;

        if root.is_dir() {
            root_exists = true;
            let (mut tree_assets, tree_broken) = scan_tree(&root);
            assets.append(&mut tree_assets);
            broken += tree_broken;
        }
        scan_extra_dirs(&self.extra_model_dirs, &mut assets);

        if assets.is_empty() && broken == 0 && !root_exists && self.extra_model_dirs.is_empty() {
            // Nothing installed and nothing configured — no provider row.
            return Ok(ProviderScan::default());
        }

        let status = if broken > 0
            || assets
                .iter()
                .any(|a| a.integrity_status == IntegrityStatus::BrokenSymlink)
        {
            ProviderStatus::Degraded
        } else if assets.is_empty() {
            ProviderStatus::Stopped
        } else {
            ProviderStatus::Running
        };
        Ok(ProviderScan {
            provider: Some(provider_row(status)),
            assets,
            loaded: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- precedence ---------------------------------------------------------

    #[test]
    fn hf_hub_cache_wins_over_everything() {
        let env = |k: &str| -> Option<String> {
            match k {
                "HF_HUB_CACHE" => Some("/first".into()),
                "HUGGINGFACE_HUB_CACHE" => Some("/second".into()),
                "HF_HOME" => Some("/home/hf".into()),
                "XDG_CACHE_HOME" => Some("/home/xdg".into()),
                "HOME" => Some("/home".into()),
                _ => None,
            }
        };
        assert_eq!(resolve_cache_root_with(&env), PathBuf::from("/first"));
    }

    #[test]
    fn huggingface_hub_cache_beats_hf_home() {
        let env = |k: &str| -> Option<String> {
            match k {
                "HUGGINGFACE_HUB_CACHE" => Some("/second".into()),
                "HF_HOME" => Some("/home/hf".into()),
                "XDG_CACHE_HOME" => Some("/home/xdg".into()),
                "HOME" => Some("/home".into()),
                _ => None,
            }
        };
        assert_eq!(resolve_cache_root_with(&env), PathBuf::from("/second"));
    }

    #[test]
    fn hf_home_derives_hub_subdir() {
        let env = |k: &str| -> Option<String> {
            match k {
                "HF_HOME" => Some("/home/hf".into()),
                "XDG_CACHE_HOME" => Some("/home/xdg".into()),
                "HOME" => Some("/home".into()),
                _ => None,
            }
        };
        assert_eq!(resolve_cache_root_with(&env), PathBuf::from("/home/hf/hub"));
    }

    #[test]
    fn xdg_cache_home_derives_huggingface_hub() {
        let env = |k: &str| -> Option<String> {
            match k {
                "XDG_CACHE_HOME" => Some("/home/xdg".into()),
                "HOME" => Some("/home".into()),
                _ => None,
            }
        };
        assert_eq!(
            resolve_cache_root_with(&env),
            PathBuf::from("/home/xdg/huggingface/hub")
        );
    }

    #[test]
    fn home_fallback_is_default_cache_path() {
        let env = |k: &str| -> Option<String> {
            match k {
                "HOME" => Some("/home".into()),
                _ => None,
            }
        };
        assert_eq!(
            resolve_cache_root_with(&env),
            PathBuf::from("/home/.cache/huggingface/hub")
        );
    }

    #[test]
    fn empty_env_values_are_treated_as_unset() {
        let env = |k: &str| -> Option<String> {
            match k {
                "HF_HUB_CACHE" => Some(String::new()),
                "HF_HOME" => Some("/home/hf".into()),
                "HOME" => Some("/home".into()),
                _ => None,
            }
        };
        assert_eq!(resolve_cache_root_with(&env), PathBuf::from("/home/hf/hub"));
    }

    // -- repo id decoding ----------------------------------------------------

    #[test]
    fn repo_id_decodes_models_dash_dash() {
        assert_eq!(repo_id_from("models--Acme--TinyLM"), Some("Acme/TinyLM".into()));
        assert_eq!(repo_id_from("models--org--name--extra"), Some("org/name--extra".into()));
        assert_eq!(repo_id_from("not-a-model-dir"), None);
        assert_eq!(repo_id_from("models--"), None);
    }

    // -- synthetic tree scan ---------------------------------------------------

    fn valid_safetensors_bytes() -> Vec<u8> {
        let json = br#"{"weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let mut file = Vec::new();
        file.extend_from_slice(&(json.len() as u64).to_le_bytes());
        file.extend_from_slice(json);
        file.extend_from_slice(&[0u8; 16]);
        file
    }

    #[cfg(unix)]
    #[test]
    fn scans_synthetic_tree_with_symlinks_and_broken_links() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("hub");
        let repo = root.join("models--Acme--TinyLM");
        let blobs = repo.join("blobs");
        let snap = repo.join("snapshots").join("abc123commit");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snap).unwrap();

        let blob = valid_safetensors_bytes();
        std::fs::write(blobs.join("sha123"), &blob).unwrap();
        std::os::unix::fs::symlink("../../blobs/sha123", snap.join("model.safetensors")).unwrap();
        // Second link to the same blob: unique_bytes must be 0.
        std::os::unix::fs::symlink("../../blobs/sha123", snap.join("copy.safetensors")).unwrap();
        // Broken symlink: target does not exist.
        std::os::unix::fs::symlink("../../blobs/missing", snap.join("broken.safetensors")).unwrap();

        let (assets, broken) = scan_tree(&root);
        assert_eq!(broken, 1, "broken symlink counted");

        // Look up by physical file name — display_name semantics differ per parser.
        let by_name = |n: &str| {
            assets
                .iter()
                .find(|a| {
                    a.storage_paths
                        .first()
                        .and_then(|p| p.file_name())
                        .and_then(|s| s.to_str())
                        == Some(n)
                })
                .unwrap_or_else(|| panic!("asset {n} missing"))
        };
        let main = by_name("model.safetensors");
        assert_eq!(main.integrity_status, IntegrityStatus::Ok);
        assert_eq!(main.apparent_bytes, blob.len() as u64);
        assert_eq!(main.format, ModelFormat::Safetensors);

        // Invariant: the shared blob's size is attributed exactly once across
        // both links (scan order determines which link carries it).
        let copy = by_name("copy.safetensors");
        assert_eq!(
            main.unique_bytes + copy.unique_bytes,
            blob.len() as u64,
            "shared blob counted exactly once"
        );
        assert!(
            main.unique_bytes == 0 || copy.unique_bytes == 0,
            "one link must carry zero unique bytes"
        );

        let brk = by_name("broken.safetensors");
        assert_eq!(brk.integrity_status, IntegrityStatus::BrokenSymlink);
        assert_eq!(brk.apparent_bytes, 0);

        // Refs carry the decoded repo id and the commit lands in storage_paths.
        assert_eq!(main.provider_refs[0].local_ref, "Acme/TinyLM");
        assert_eq!(main.provider_refs[0].provider_id, "hf_cache");
        assert!(main.storage_paths[0].components().any(|c| c.as_os_str() == "abc123commit"));
    }
}
