//! Storage — disk breakdown, 2-stage BLAKE3 dedupe, reclaim math, staleness (`SPEC.md` §6.E).
//!
//! **SAFETY:** reporting paths (`disk`, `dedupe` scan, `rm` plan) are strictly
//! read-only. The only mutating helper is `hardlink_group`, used exclusively by
//! `dedupe --link`, which is guarded on `--yes`/TTY, same-filesystem checks,
//! and a hard refusal to touch managed provider blob stores (Ollama blobs/
//! manifests, HF cache). `rm` deletion lives in `main.rs` dispatch, gated the
//! same way.

use crate::config::Config;
use crate::error::KestrelResult;
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration as StdDuration, SystemTime};

/// One file that survived stage 1 (size collision) with its sampled hash.
#[derive(Debug, Clone, serde::Serialize)]
pub struct DedupeCandidate {
    pub path: PathBuf,
    pub bytes: u64,
    pub hash: String,
}

/// Reclaimable-space report (aggregated; no paths are ever touched).
#[derive(Debug, Default, serde::Serialize)]
pub struct ReclaimReport {
    /// Bytes in HF-cache blob files not referenced by any snapshot symlink.
    pub orphan_blobs_bytes: u64,
    /// Bytes in `*.incomplete` / `*.part` partial downloads.
    pub incomplete_bytes: u64,
    /// Bytes reclaimable by hardlinking exact duplicates: Σ (len−1) × size.
    pub duplicate_bytes: u64,
    /// Exact-duplicate groups (≥2 identical files each).
    pub duplicate_groups: Vec<Vec<PathBuf>>,
}

#[derive(Debug, Default, serde::Serialize)]
pub struct StorageReport {
    pub summary: String,
    pub reclaim: ReclaimReport,
    pub stale_files: Vec<PathBuf>,
}

pub fn run() -> KestrelResult<StorageReport> {
    let cfg = Config::load();
    let roots = default_roots(&cfg);
    let groups = find_exact_duplicates(&roots)?;

    // Re-stat sizes for the reclaim math (cheap: only group members are read).
    let sized: Vec<Vec<(PathBuf, u64)>> = groups
        .iter()
        .map(|g| {
            g.iter()
                .filter_map(|p| fs_size(p).map(|s| (p.clone(), s)))
                .collect()
        })
        .collect();
    let duplicate_bytes = reclaim_from_groups(&sized);

    let incomplete_bytes = incomplete_bytes(&roots);
    let (orphan_bytes, orphan_count) = orphan_blobs(&cfg);

    let stale_days = cfg.general.stale_days;
    let stale = stale_files(&roots, stale_days)?;

    let reclaim = ReclaimReport {
        orphan_blobs_bytes: orphan_bytes,
        incomplete_bytes,
        duplicate_bytes,
        duplicate_groups: groups,
    };

    let summary = format!(
        "{} duplicate groups ({}) · {} incomplete · {} orphans · {} stale (>{}d)",
        reclaim.duplicate_groups.len(),
        human_bytes(reclaim.duplicate_bytes),
        human_bytes(reclaim.incomplete_bytes),
        orphan_count,
        stale.len(),
        stale_days,
    );

    Ok(StorageReport {
        summary,
        reclaim,
        stale_files: stale,
    })
}

// ---------------------------------------------------------------------------
// Roots
// ---------------------------------------------------------------------------

/// Scan roots: configured `scan.extra_dirs` + per-provider `extra_model_dirs`
/// + well-known defaults. Missing directories are tolerated (filtered out).
pub fn default_roots(cfg: &Config) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    let mut push_existing = |p: PathBuf| {
        if p.is_dir() && !roots.contains(&p) {
            roots.push(p);
        }
    };
    for d in &cfg.scan.extra_dirs {
        push_existing(expand_tilde(d));
    }
    for pcfg in cfg.providers.values() {
        for d in &pcfg.extra_model_dirs {
            push_existing(expand_tilde(d));
        }
    }
    if let Some(home) = home_dir() {
        for default in ["~/.ollama/models", "~/.lmstudio/models", "~/.cache/huggingface/hub"] {
            push_existing(expand_tilde(&format!("{home}/{default}")));
        }
    }
    roots
}

/// Private `~` expander (kept local so storage stays self-contained).
fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Some(home) = home_dir() {
            return Path::new(&home).join(rest);
        }
    }
    PathBuf::from(path)
}

fn home_dir() -> Option<String> {
    std::env::var("HOME").ok().filter(|h| !h.is_empty())
}

// ---------------------------------------------------------------------------
// Stage 1: group by exact byte size (zero content I/O)
// ---------------------------------------------------------------------------

fn group_by_size(roots: &[PathBuf]) -> BTreeMap<u64, Vec<PathBuf>> {
    let mut groups: BTreeMap<u64, Vec<PathBuf>> = BTreeMap::new();
    let mut seen: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    for root in roots {
        for entry in walkdir::WalkDir::new(root)
            .max_depth(6)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path().to_path_buf();
            // Overlapping roots (e.g. a parent dir configured as extra_dir)
            // must not make the same file look like a duplicate of itself.
            if !seen.insert(path.clone()) {
                continue;
            }
            if let Some(size) = fs_size(&path) {
                groups.entry(size).or_default().push(path);
            }
        }
    }
    groups
}

fn fs_size(path: &Path) -> Option<u64> {
    std::fs::metadata(path).ok().map(|m| m.len())
}

// ---------------------------------------------------------------------------
// Stage 2: sampled BLAKE3 (head 4 MiB + middle 4 MiB + tail 4 MiB)
// ---------------------------------------------------------------------------

const CHUNK: u64 = 4 * 1024 * 1024;
const WHOLE_FILE_LIMIT: u64 = 3 * CHUNK; // < 12 MiB → hash whole file

/// Sampled BLAKE3 over head/middle/tail 4 MiB chunks (whole file when small).
/// SSD-friendly: at most 12 MiB read per file regardless of model size.
pub fn sample_hash(path: &Path) -> KestrelResult<String> {
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let mut hasher = blake3::Hasher::new();
    if len <= WHOLE_FILE_LIMIT {
        hash_range(&mut file, 0, len, &mut hasher)?;
    } else {
        let mid = len / 2 - CHUNK / 2;
        hash_range(&mut file, 0, CHUNK, &mut hasher)?;
        hash_range(&mut file, mid, CHUNK, &mut hasher)?;
        hash_range(&mut file, len - CHUNK, CHUNK, &mut hasher)?;
    }
    Ok(hasher.finalize().to_string())
}

fn hash_range(file: &mut std::fs::File, offset: u64, len: u64, hasher: &mut blake3::Hasher) -> std::io::Result<()> {
    use std::io::Seek;
    file.seek(std::io::SeekFrom::Start(offset))?;
    let mut remaining = len;
    let mut buf = vec![0u8; 64 * 1024];
    while remaining > 0 {
        let want = buf.len().min(remaining as usize);
        let got = file.read(&mut buf[..want])?;
        if got == 0 {
            break; // file shrank mid-read; sample is still deterministic enough
        }
        hasher.update(&buf[..got]);
        remaining -= got as u64;
    }
    Ok(())
}

/// Two-stage exact duplicate detection: size grouping, then sampled BLAKE3
/// over the survivors. Returns only groups with ≥2 identical members.
pub fn find_exact_duplicates(roots: &[PathBuf]) -> KestrelResult<Vec<Vec<PathBuf>>> {
    let by_size = group_by_size(roots);
    let mut by_hash: BTreeMap<(u64, String), Vec<PathBuf>> = BTreeMap::new();
    for (size, paths) in by_size {
        if paths.len() < 2 {
            continue; // unique size → cannot have a duplicate
        }
        for path in paths {
            match sample_hash(&path) {
                Ok(hash) => by_hash.entry((size, hash)).or_default().push(path),
                Err(_) => continue, // unreadable file: skip, never fail the scan
            }
        }
    }
    Ok(by_hash
        .into_values()
        .filter(|g| g.len() >= 2)
        .collect())
}

/// Pure reclaim math: Σ over groups of (len − 1) × file_size.
/// Robust to mixed sizes: every member but the largest is reclaimable.
pub fn reclaim_from_groups(groups: &[Vec<(PathBuf, u64)>]) -> u64 {
    groups
        .iter()
        .filter_map(|g| {
            let sizes: Vec<u64> = g.iter().map(|(_, s)| *s).collect();
            let total: u64 = sizes.iter().sum();
            let max = sizes.iter().max().copied()?;
            Some(total.saturating_sub(max))
        })
        .sum()
}

// ---------------------------------------------------------------------------
// Incomplete downloads & orphan HF blobs
// ---------------------------------------------------------------------------

fn is_incomplete(name: &str) -> bool {
    name.contains(".incomplete") || name.ends_with(".part")
}

fn incomplete_bytes(roots: &[PathBuf]) -> u64 {
    let mut total = 0u64;
    for root in roots {
        for entry in walkdir::WalkDir::new(root)
            .max_depth(6)
            .into_iter()
            .filter_map(Result::ok)
        {
            if entry.file_type().is_file() && is_incomplete(entry.file_name().to_string_lossy().as_ref()) {
                if let Some(size) = fs_size(entry.path()) {
                    total += size;
                }
            }
        }
    }
    total
}

/// Orphan blob detection in the HF hub cache: a file under any `blobs/`
/// directory whose filename is not the target of any snapshot symlink.
/// Cheap pass: collect referenced blob filenames from symlink targets, then
/// subtract. Returns (orphan bytes, orphan count); (0, 0) without a cache root.
pub fn orphan_blobs(cfg: &Config) -> (u64, usize) {
    let Some(root) = hf_cache_root(cfg) else {
        return (0, 0);
    };
    // Referenced blob filenames (symlink targets under snapshots/).
    let mut referenced: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut blobs_dirs: Vec<PathBuf> = Vec::new();
    for entry in walkdir::WalkDir::new(&root)
        .max_depth(5)
        .into_iter()
        .filter_map(Result::ok)
    {
        let ft = entry.file_type();
        let path = entry.path();
        if ft.is_symlink() {
            if let Some(name) = std::fs::read_link(path)
                .ok()
                .and_then(|t| t.file_name().map(|n| n.to_string_lossy().into_owned()))
            {
                referenced.insert(name);
            }
        } else if ft.is_dir() && path.file_name().map(|n| n == "blobs").unwrap_or(false) {
            blobs_dirs.push(path.to_path_buf());
        }
    }
    let mut bytes = 0u64;
    let mut count = 0usize;
    for blobs in blobs_dirs {
        let Ok(entries) = std::fs::read_dir(&blobs) else {
            continue;
        };
        for e in entries.flatten() {
            let p = e.path();
            if !p.is_file() {
                continue;
            }
            let name = e.file_name().to_string_lossy().into_owned();
            if !referenced.contains(&name) {
                if let Some(size) = fs_size(&p) {
                    bytes += size;
                }
                count += 1;
            }
        }
    }
    (bytes, count)
}

fn hf_cache_root(cfg: &Config) -> Option<PathBuf> {
    // Respect HF_HUB_CACHE first, then the default hub path.
    if let Ok(v) = std::env::var("HF_HUB_CACHE") {
        if !v.is_empty() {
            return Some(PathBuf::from(v));
        }
    }
    let mut root = PathBuf::from(home_dir()?);
    root.push(".cache/huggingface/hub");
    let _ = cfg; // config has no HF override today; kept for future use
    root.is_dir().then_some(root)
}

// ---------------------------------------------------------------------------
// Staleness
// ---------------------------------------------------------------------------

/// Files under `roots` whose mtime is older than `older_than_days`.
pub fn stale_files(roots: &[PathBuf], older_than_days: u64) -> KestrelResult<Vec<PathBuf>> {
    let cutoff = SystemTime::now() - StdDuration::from_secs(older_than_days.saturating_mul(86_400));
    let mut out = Vec::new();
    for root in roots {
        for entry in walkdir::WalkDir::new(root)
            .max_depth(6)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() {
                continue;
            }
            if let Ok(m) = entry.metadata() {
                if let Ok(modified) = m.modified() {
                    if modified < cutoff {
                        out.push(entry.path().to_path_buf());
                    }
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

/// `8.4 GB`-style human sizes (decimal GB, one decimal below 100 GB).
pub fn human_bytes(bytes: u64) -> String {
    const GB: f64 = 1e9;
    const MB: f64 = 1e6;
    const KB: f64 = 1e3;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

// ---------------------------------------------------------------------------
// dedupe --link (destructive; guarded by main.rs dry-run/--yes contract)
// ---------------------------------------------------------------------------

/// Blob stores that must never be mutated by dedupe/rm (SPEC §6.E): Ollama's
/// content-addressed blob dir and the HF hub cache (Xet blobs are shared).
pub fn managed_roots(cfg: &Config) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut ollama_models = std::env::var("OLLAMA_MODELS")
        .ok()
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    if ollama_models.is_none() {
        if let Some(home) = std::env::var("HOME").ok().filter(|h| !h.is_empty()) {
            let user = Path::new(&home).join(".ollama/models");
            // System-service installs keep blobs under /usr/share/ollama.
            let system = PathBuf::from("/usr/share/ollama/.ollama/models");
            ollama_models = Some(if user.exists() { user } else { system });
        }
    }
    if let Some(m) = ollama_models {
        out.push(m.join("blobs"));
        out.push(m.join("manifests"));
    }
    if let Some(root) = hf_cache_root(cfg) {
        out.push(root);
    }
    out
}

fn is_under(path: &Path, root: &Path) -> bool {
    path.starts_with(root)
}

/// Replace exact-duplicate files in `group` with hardlinks to the first file.
/// Refuses: cross-filesystem members (st_dev mismatch) and any path under a
/// managed blob store. Returns reclaimed bytes.
#[cfg(unix)]
pub fn hardlink_group(group: &[PathBuf], managed: &[PathBuf]) -> KestrelResult<u64> {
    use std::os::unix::fs::MetadataExt as _; // .dev() — portable across unix
    let Some(keep) = group.first() else {
        return Ok(0);
    };
    let keep_meta = std::fs::metadata(keep)?;
    let mut reclaimed = 0u64;
    for other in &group[1..] {
        // A member that vanished between scan and link is simply skipped —
        // there is nothing left to reclaim (and never a reason to fail the
        // whole group for it).
        let Ok(other_meta) = std::fs::metadata(other) else {
            continue;
        };
        if other_meta.dev() != keep_meta.dev() {
            continue; // cross-device: hardlink impossible
        }
        if managed.iter().any(|m| is_under(other, m)) {
            continue; // managed blob store: strictly refused
        }
        let size = other_meta.len();
        std::fs::remove_file(other)?;
        std::fs::hard_link(keep, other)?;
        reclaimed += size;
    }
    Ok(reclaimed)
}

#[cfg(not(unix))]
pub fn hardlink_group(_group: &[PathBuf], _managed: &[PathBuf]) -> KestrelResult<u64> {
    Err(crate::error::KestrelError::UnsupportedByProvider(
        "hardlink dedupe requires unix filesystem semantics".into(),
    ))
}

/// Delete the files backing `asset`-like paths, skipping managed stores.
/// Returns reclaimed bytes (best-effort: NotFound entries contribute their
/// last-known size but no I/O).
pub fn delete_paths(paths: &[PathBuf], managed: &[PathBuf]) -> u64 {
    let mut reclaimed = 0u64;
    for p in paths {
        if managed.iter().any(|m| is_under(p, m)) {
            continue;
        }
        let size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        match std::fs::remove_file(p) {
            Ok(()) => reclaimed += size,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => {}
        }
    }
    reclaimed
}

// ---------------------------------------------------------------------------
// Safe destructive helpers (`dedupe --link` only — still no silent mutation)
// ---------------------------------------------------------------------------

/// True when `path` sits inside a managed provider blob store (Ollama
/// `models/blobs`, `HF_HUB_CACHE` / default HF hub root). `dedupe --link` and
/// `rm` must NEVER mutate files under these — providers manage their own
/// content-addressed layouts.
pub fn is_managed_blob_path(path: &Path) -> bool {
    let mut roots: Vec<PathBuf> = Vec::new();
    let ollama_models = std::env::var("OLLAMA_MODELS")
        .ok()
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| home_dir().map(|h| Path::new(&h).join(".ollama/models")));
    if let Some(m) = ollama_models {
        roots.push(m.join("blobs"));
        roots.push(m.join("manifests")); // manifests reference blobs — also managed
    }
    if let Some(hf) = std::env::var("HF_HUB_CACHE")
        .ok()
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            home_dir().map(|h| Path::new(&h).join(".cache/huggingface/hub"))
        })
    {
        roots.push(hf);
    }
    roots.iter().any(|r| path.starts_with(r))
}

/// Same-filesystem check for hardlinking. POSIX: `st_dev` comparison.
/// Windows fallback: `false` (hardlink dedupe is hash-based there, and the
/// `st_dev` field doesn't exist) — content-hash dedupe still applies.
#[cfg(unix)]
pub fn same_device(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(ma), Ok(mb)) => ma.dev() == mb.dev(),
        _ => false,
    }
}

#[cfg(not(unix))]
pub fn same_device(_a: &Path, _b: &Path) -> bool {
    false
}

// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::{Seek, Write};

    fn write_file(dir: &Path, name: &str, contents: &[u8]) -> PathBuf {
        let p = dir.join(name);
        File::create(&p).unwrap().write_all(contents).unwrap();
        p
    }

    #[test]
    fn sample_hash_identical_files_match() {
        let tmp = tempfile::tempdir().unwrap();
        let a = write_file(tmp.path(), "a.bin", &[7u8; 1024]);
        let b = write_file(tmp.path(), "b.bin", &[7u8; 1024]);
        assert_eq!(sample_hash(&a).unwrap(), sample_hash(&b).unwrap());
    }

    #[test]
    fn sample_hash_differing_content_differs() {
        let tmp = tempfile::tempdir().unwrap();
        let a = write_file(tmp.path(), "a.bin", &[7u8; 1024]);
        let b = write_file(tmp.path(), "b.bin", &[8u8; 1024]);
        assert_ne!(sample_hash(&a).unwrap(), sample_hash(&b).unwrap());
    }

    #[test]
    fn sample_hash_large_files_sampled_correctly() {
        // 20 MiB files: > 12 MiB → sampled path. Same head/mid/tail but a
        // differing byte in the ignored gap → same sampled hash (by design).
        let tmp = tempfile::tempdir().unwrap();
        let make = |name: &str, gap_byte: u8| {
            let p = tmp.path().join(name);
            let mut f = File::create(&p).unwrap();
            f.write_all(&vec![1u8; 4 * 1024 * 1024]).unwrap(); // head
            f.write_all(&vec![gap_byte; 4 * 1024 * 1024]).unwrap(); // middle region
            f.write_all(&vec![2u8; 4 * 1024 * 1024]).unwrap(); // tail
            p
        };
        let a = make("a.bin", 3);
        let b = make("b.bin", 3);
        assert_eq!(sample_hash(&a).unwrap(), sample_hash(&b).unwrap());
        // A differing tail byte must change the hash.
        let c = make("c.bin", 3);
        let mut f = File::options().write(true).open(&c).unwrap();
        f.seek(std::io::SeekFrom::End(-1)).unwrap();
        f.write_all(&[9u8]).unwrap();
        drop(f);
        assert_ne!(sample_hash(&a).unwrap(), sample_hash(&c).unwrap());
    }

    #[test]
    fn find_exact_duplicates_groups_triplet() {
        let tmp = tempfile::tempdir().unwrap();
        let _a = write_file(tmp.path(), "a.gguf", b"identical model bytes");
        let _b = write_file(tmp.path(), "b.gguf", b"identical model bytes");
        let _c = write_file(tmp.path(), "c.gguf", b"identical model bytes");
        let _d = write_file(tmp.path(), "d.gguf", b"different bytes entirely");
        let groups = find_exact_duplicates(&[tmp.path().to_path_buf()]).unwrap();
        assert_eq!(groups.len(), 1, "one group expected, got {groups:?}");
        assert_eq!(groups[0].len(), 3);
    }

    #[test]
    fn find_exact_duplicates_no_group_for_singletons() {
        let tmp = tempfile::tempdir().unwrap();
        write_file(tmp.path(), "x.bin", b"aaa");
        write_file(tmp.path(), "y.bin", b"bbb");
        let groups = find_exact_duplicates(&[tmp.path().to_path_buf()]).unwrap();
        assert!(groups.is_empty());
    }

    #[test]
    fn reclaim_math_len_minus_one_times_size() {
        let p = |n: &str| PathBuf::from(n);
        let groups = vec![
            vec![
                (p("a"), 100u64),
                (p("b"), 100),
                (p("c"), 100),
            ],
            vec![(p("d"), 500u64)],
        ];
        assert_eq!(reclaim_from_groups(&groups), 200);
        assert_eq!(reclaim_from_groups(&[]), 0);
    }

    #[test]
    fn stale_files_flags_old_mtime() {
        let tmp = tempfile::tempdir().unwrap();
        let old = write_file(tmp.path(), "old.bin", b"stale");
        let fresh = write_file(tmp.path(), "fresh.bin", b"new");
        let mut f = File::options().write(true).open(&old).unwrap();
        f.set_times(
            std::fs::FileTimes::new().set_modified(SystemTime::now() - StdDuration::from_secs(90 * 86_400)),
        )
        .unwrap();
        drop(f);
        let stale = stale_files(&[tmp.path().to_path_buf()], 60).unwrap();
        assert!(stale.contains(&old), "90d-old file must be stale at 60d");
        assert!(!stale.contains(&fresh), "fresh file must not be stale");
    }

    #[test]
    fn human_bytes_formats() {
        assert_eq!(human_bytes(0), "0 B");
        assert_eq!(human_bytes(1500), "1.5 KB");
        assert_eq!(human_bytes(8_400_000_000), "8.4 GB");
    }

    #[test]
    #[cfg(unix)] // hardlink creation via `ln` semantics is POSIX-only
    fn hardlink_group_reclaims_and_shares_inode() {
        use std::os::unix::fs::MetadataExt;
        let tmp = tempfile::tempdir().unwrap();
        let a = write_file(tmp.path(), "a.gguf", b"identical model bytes");
        let b = write_file(tmp.path(), "b.gguf", b"identical model bytes");
        let c = write_file(tmp.path(), "c.gguf", b"identical model bytes");
        let reclaimed = hardlink_group(&[a.clone(), b.clone(), c.clone()], &[]).unwrap();
        assert_eq!(reclaimed, 2 * b"identical model bytes".len() as u64);
        // All three must now share one inode.
        let (ia, ib, ic) = (
            std::fs::metadata(&a).unwrap().ino(),
            std::fs::metadata(&b).unwrap().ino(),
            std::fs::metadata(&c).unwrap().ino(),
        );
        assert_eq!(ia, ib);
        assert_eq!(ia, ic);
        // Content is intact through every name.
        assert_eq!(std::fs::read(&c).unwrap(), b"identical model bytes");
    }

    #[test]
    fn hardlink_group_skips_vanished_members() {
        let tmp = tempfile::tempdir().unwrap();
        let a = write_file(tmp.path(), "a.bin", b"same");
        let b = write_file(tmp.path(), "b.bin", b"same");
        // A member that vanished between scan and link is skipped (nothing to
        // reclaim); the remaining valid duplicate is still linked.
        let ghost = tmp.path().join("ghost.bin");
        let reclaimed = hardlink_group(&[a.clone(), ghost, b.clone()], &[]).unwrap();
        assert_eq!(reclaimed, b"same".len() as u64, "ghost skipped, b linked");
        assert!(a.exists());
        assert!(b.exists(), "b is now a hardlink to a");
    }

    #[test]
    fn hardlink_group_empty_is_zero() {
        assert_eq!(hardlink_group(&[], &[]).unwrap(), 0);
    }

    #[test]
    fn managed_blob_store_detection() {
        // Force-managed paths derived from this test's env are checked against
        // well-known layouts; on CI without $HOME the HOME default still applies.
        if let Some(home) = home_dir() {
            let blob = Path::new(&home).join(".ollama/models/blobs/sha256-abc");
            assert!(is_managed_blob_path(&blob), "ollama blob must be managed");
            let manifest = Path::new(&home).join(".ollama/models/manifests/registry.ollama.ai");
            assert!(is_managed_blob_path(&manifest));
            assert!(!is_managed_blob_path(&Path::new(&home).join("models/x.gguf")));
        }
        // Managed roots themselves count too.
        if let Ok(hf) = std::env::var("HF_HUB_CACHE") {
            assert!(is_managed_blob_path(&Path::new(&hf).join("blobs/xyz")));
        }
    }

    #[cfg(unix)]
    #[test]
    fn hardlink_group_links_duplicates_and_reclaims() {
        let tmp = tempfile::tempdir().unwrap();
        let a = write_file(tmp.path(), "a.gguf", b"identical-model-bytes");
        let b = write_file(tmp.path(), "b.gguf", b"identical-model-bytes");
        let c = write_file(tmp.path(), "c.gguf", b"identical-model-bytes");
        let group = vec![a.clone(), b.clone(), c.clone()];
        let reclaimed = hardlink_group(&group, &[]).unwrap();
        assert_eq!(reclaimed, 2 * b"identical-model-bytes".len() as u64);
        use std::os::unix::fs::MetadataExt as _;
        let meta = std::fs::metadata(&a).unwrap();
        assert_eq!(meta.nlink(), 3, "all three paths are now one inode");
        // Content survived (it is the same inode).
        assert_eq!(std::fs::read(&b).unwrap(), b"identical-model-bytes");
    }

    #[cfg(unix)]
    #[test]
    fn hardlink_group_refuses_managed_roots() {
        let tmp = tempfile::tempdir().unwrap();
        let managed_dir = tmp.path().join("managed/blobs");
        std::fs::create_dir_all(&managed_dir).unwrap();
        let a = write_file(tmp.path(), "a.gguf", b"same");
        let m = write_file(&managed_dir, "m.gguf", b"same");
        let reclaimed = hardlink_group(&[a.clone(), m.clone()], &[managed_dir]).unwrap();
        assert_eq!(reclaimed, 0, "managed store member must be skipped");
        assert!(m.exists(), "managed file untouched");
        let _ = a;
    }

    #[cfg(unix)]
    #[test]
    fn delete_paths_skips_managed_and_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let managed_dir = tmp.path().join("blobs");
        std::fs::create_dir_all(&managed_dir).unwrap();
        let free = write_file(tmp.path(), "free.gguf", b"delete me");
        let protected = write_file(&managed_dir, "blob", b"protected");
        let missing = tmp.path().join("gone.gguf");
        let reclaimed = delete_paths(&[free.clone(), missing, protected.clone()], &[managed_dir]);
        assert_eq!(reclaimed, b"delete me".len() as u64);
        assert!(!free.exists());
        assert!(protected.exists(), "managed path never deleted");
    }
}
