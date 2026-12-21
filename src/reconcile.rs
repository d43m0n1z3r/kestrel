//! Reconciliation engine — merges disk truth + live truth with **no ghost dupes**
//! (`SPEC.md` §3). Ranked matching strategy:
//! 1. content digest match
//! 2. canonical resolved file path / symlink target
//! 3. provider repo id + quantization
//! 4. configured alias
//! 5. fallback: unmapped external instance (`model_asset_id: None`)

use crate::model::{LoadedInstance, ModelAsset};
use std::collections::HashMap;

#[derive(Debug, Default)]
pub struct ReconcileReport {
    pub models: Vec<ModelAsset>,
    pub loaded: Vec<LoadedInstance>,
    /// Instances that matched no disk asset (labeled external/unmapped).
    pub unmapped: Vec<String>,
}

/// Link every `LoadedInstance` back to its exact `ModelAsset`.
pub fn reconcile(models: Vec<ModelAsset>, mut loaded: Vec<LoadedInstance>) -> ReconcileReport {
    // Multiple adapters see the same file (raw_dir scans ~/models; the running
    // llama-server re-parses its `-m` path) — without merging, every loaded
    // model produced a duplicate inventory row (observed live with
    // Ternary-Bonsai).
    let models = merge_assets(models);

    // Index disk assets for each matching tier.
    let mut by_hash: HashMap<String, usize> = HashMap::new();
    let mut by_path: HashMap<String, usize> = HashMap::new();
    let mut by_ref: HashMap<String, usize> = HashMap::new();

    for (i, m) in models.iter().enumerate() {
        if let Some(h) = &m.content_hash {
            by_hash.insert(h.clone(), i);
        }
        for p in &m.storage_paths {
            if let Some(canon) = p.canonicalize().ok() {
                by_path.insert(canon.to_string_lossy().into_owned(), i);
            }
            by_path.insert(p.to_string_lossy().into_owned(), i);
        }
        for r in &m.provider_refs {
            by_ref.insert(format!("{}:{}", r.provider_id, r.local_ref), i);
            by_ref.insert(format!("{}:{}", r.provider_id, r.local_ref).replace("::", ":"), i);
        }
    }

    let mut unmapped = Vec::new();
    for inst in &mut loaded {
        let matched = inst
            .model_asset_id
            .as_deref()
            .and_then(|id| models.iter().position(|m| m.canonical_id == id))
            .or_else(|| match_tier1_hash(inst, &by_hash, &models))
            .or_else(|| match_tier2_path(inst, &by_path))
            .or_else(|| match_tier3_ref(inst, &by_ref, &models));

        match matched {
            Some(idx) => {
                inst.model_asset_id = Some(models[idx].canonical_id.clone());
            }
            None => {
                // Tier 5 fallback: keep, clearly labeled external/unmapped.
                inst.model_asset_id = None;
                unmapped.push(inst.instance_id.clone());
            }
        }
    }

    ReconcileReport { models, loaded, unmapped }
}

/// Tier 1: instance carries a content digest key we can match.
fn match_tier1_hash(
    inst: &LoadedInstance,
    by_hash: &HashMap<String, usize>,
    models: &[ModelAsset],
) -> Option<usize> {
    // Endpoint url or instance id may embed a digest — providers set this
    // via LoadedInstance fields in phase 2; here we match on provider-side hash
    // recorded as instance_id suffix `#<hash>`.
    let hash = inst.instance_id.split('#').nth(1)?;
    by_hash.get(hash).copied().or_else(|| {
        models
            .iter()
            .position(|m| m.content_hash.as_deref().is_some_and(|h| h.starts_with(hash)))
    })
}

/// Tier 2: resolved path / symlink target match (llama-server -m, HF symlinks).
/// Convention: `instance_id = "path:<model path>"` (endpoint_url is optional
/// context — it must NOT gate path matching).
fn match_tier2_path(inst: &LoadedInstance, by_path: &HashMap<String, usize>) -> Option<usize> {
    let path = std::path::PathBuf::from(inst.instance_id.strip_prefix("path:")?);
    if let Ok(canon) = path.canonicalize() {
        return by_path.get(&canon.to_string_lossy().into_owned()).copied();
    }
    by_path.get(&path.to_string_lossy().into_owned()).copied()
}

/// Tier 3: provider id + local ref (repo id / quantization) match.
fn match_tier3_ref(
    inst: &LoadedInstance,
    by_ref: &HashMap<String, usize>,
    _models: &[ModelAsset],
) -> Option<usize> {
    // instance_id convention: `<provider_id>:<local_ref>`
    if let Some(idx) = by_ref.get(&inst.instance_id) {
        return Some(*idx);
    }
    // Ollama instance ids carry a digest/tag suffix (`ollama:tag#x`) while
    // refs are bare `ollama:tag` — observed live: the running instance stayed
    // unmapped because of the suffix.
    if let Some((base, _)) = inst.instance_id.split_once('#') {
        if let Some(idx) = by_ref.get(base) {
            return Some(*idx);
        }
    }
    // Last resort within tier 3: display-name containment is NOT used (too loose).
    // Providers set provider_ref on instance_id in phase 2; fall through.
    None
}

/// Merge duplicate assets describing the SAME underlying model file.
/// Matching keys, strongest first: canonical id, content hash, canonicalized
/// storage path. Merged assets keep the richer metadata (content-hashed
/// fields win) and union their storage paths + provider refs.
pub fn merge_assets(models: Vec<ModelAsset>) -> Vec<ModelAsset> {
    let mut merged: Vec<ModelAsset> = Vec::with_capacity(models.len());
    let mut by_id: HashMap<String, usize> = HashMap::new();
    let mut by_hash: HashMap<String, usize> = HashMap::new();
    let mut by_path: HashMap<String, usize> = HashMap::new();

    for m in models {
        let mut target: Option<usize> = None;
        // `:unknown` ids are not content-derived (parse failed / no hash) —
        // two distinct files can collide on them, so they never merge by id.
        let id_key = if m.canonical_id.contains(":unknown") {
            None
        } else {
            Some(m.canonical_id.clone())
        };
        if let Some(id) = &id_key {
            if let Some(i) = by_id.get(id) {
                target = Some(*i);
            }
        }
        if target.is_none() {
            if let Some(h) = &m.content_hash {
                if let Some(i) = by_hash.get(h) {
                    target = Some(*i);
                }
            }
        }
        if target.is_none() {
            for p in &m.storage_paths {
                let canon = p.canonicalize().unwrap_or_else(|_| p.clone());
                if let Some(i) = by_path.get(&canon.to_string_lossy().into_owned()) {
                    target = Some(*i);
                    break;
                }
            }
        }

        match target {
            Some(i) => merge_into(&mut merged[i], m),
            None => {
                let i = merged.len();
                if let Some(h) = m.content_hash.clone() {
                    by_hash.insert(h, i);
                }
                for p in &m.storage_paths {
                    let canon = p.canonicalize().unwrap_or_else(|_| p.clone());
                    by_path.insert(canon.to_string_lossy().into_owned(), i);
                }
                if let Some(id) = id_key {
                    by_id.insert(id, i);
                }
                merged.push(m);
            }
        }
    }
    merged
}

/// Absorb `b` into `a`, keeping the richer value per field and unioning
/// storage paths + provider refs.
fn merge_into(a: &mut ModelAsset, b: ModelAsset) {
    if a.content_hash.is_none() {
        a.content_hash = b.content_hash.clone();
    }
    // A successful parse beats a corrupt-synthetic twin.
    if a.integrity_status != crate::model::IntegrityStatus::Ok {
        a.integrity_status = b.integrity_status;
    }
    if a.family.is_none() { a.family = b.family.clone(); }
    if a.architecture.is_none() { a.architecture = b.architecture.clone(); }
    if a.quantization.is_none() { a.quantization = b.quantization.clone(); }
    if a.param_count_b.is_none() { a.param_count_b = b.param_count_b; }
    if a.context_max.is_none() { a.context_max = b.context_max; }
    if a.license.is_none() { a.license = b.license.clone(); }
    if a.last_modified.is_none() { a.last_modified = b.last_modified; }
    if a.last_used_at.is_none() { a.last_used_at = b.last_used_at; }
    a.apparent_bytes = a.apparent_bytes.max(b.apparent_bytes);
    a.unique_bytes = a.unique_bytes.max(b.unique_bytes);
    if a.display_name.len() < b.display_name.len() {
        a.display_name = b.display_name.clone();
    }
    for p in b.storage_paths {
        if !a.storage_paths.contains(&p) {
            a.storage_paths.push(p);
        }
    }
    for r in b.provider_refs {
        if !a
            .provider_refs
            .iter()
            .any(|e| e.provider_id == r.provider_id && e.local_ref == r.local_ref)
        {
            a.provider_refs.push(r);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{IntegrityStatus, ModelFormat, ProviderRef, ProviderKind};

    fn asset(id: &str, hash: Option<&str>) -> ModelAsset {
        ModelAsset {
            canonical_id: id.into(),
            display_name: id.into(),
            provider_refs: vec![ProviderRef {
                provider_id: "ollama".into(),
                kind: ProviderKind::Ollama,
                local_ref: id.into(),
                quantization: None,
            }],
            storage_paths: vec![],
            family: None,
            architecture: None,
            param_count_b: None,
            format: ModelFormat::Gguf,
            quantization: None,
            apparent_bytes: 0,
            unique_bytes: 0,
            content_hash: hash.map(str::to_string),
            dedupe_group_id: None,
            context_max: None,
            modalities: vec![],
            capabilities: vec![],
            companion_files: vec![],
            license: None,
            integrity_status: IntegrityStatus::Ok,
            last_modified: None,
            last_used_at: None,
        }
    }

    fn instance(id: &str) -> LoadedInstance {
        LoadedInstance {
            instance_id: id.into(),
            provider_id: "ollama".into(),
            model_asset_id: None,
            pid: Some(42),
            state: crate::model::InstanceState::Ready,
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
        }
    }

    #[test]
    fn tier1_hash_match_links_without_ghosts() {
        let models = vec![asset("m1", Some("deadbeef1234"))];
        let mut inst = instance("ollama:qwen3#deadbeef1234");
        let report = reconcile(models, vec![inst.clone()]);
        assert_eq!(report.loaded[0].model_asset_id.as_deref(), Some("m1"));
        assert!(report.unmapped.is_empty());
        let _ = &mut inst;
    }

    #[test]
    fn unmatched_instance_stays_unmapped_not_duplicated() {
        let models = vec![asset("m1", Some("deadbeef1234"))];
        let report = reconcile(models, vec![instance("llama_cpp:9931/external-model")]);
        assert_eq!(report.loaded.len(), 1, "no ghost duplicate rows");
        assert_eq!(report.loaded[0].model_asset_id, None, "clearly labeled unmapped");
        assert_eq!(report.unmapped, vec!["llama_cpp:9931/external-model".to_string()]);
    }

    #[test]
    fn same_canonical_id_merges_into_one_asset() {
        // raw_dir scan + running-server scan both produce this asset.
        let a = asset("gguf:qwen35:Q2_0:abc12345", Some("abc12345"));
        let mut b = asset("gguf:qwen35:Q2_0:abc12345", Some("abc12345"));
        b.provider_refs.clear();
        b.provider_refs.push(ProviderRef {
            provider_id: "llama_cpp:9931".into(),
            kind: ProviderKind::LlamaCpp,
            local_ref: "/models/x.gguf".into(),
            quantization: None,
        });
        let report = reconcile(vec![a, b], vec![]);
        assert_eq!(report.models.len(), 1, "duplicate inventory row merged");
        assert_eq!(report.models[0].provider_refs.len(), 2, "refs unioned");
    }

    #[test]
    fn same_storage_path_merges_even_with_unknown_ids() {
        let mut a = asset("gguf:unknown:Q2_0:unknown", None);
        a.storage_paths = vec!["/models/dupe.gguf".into()];
        let mut b = asset("gguf:qwen35:Q2_0:abc12345", Some("abc12345"));
        b.storage_paths = vec!["/models/dupe.gguf".into()];
        let report = reconcile(vec![a, b], vec![]);
        assert_eq!(report.models.len(), 1, "path-keyed merge");
        // Richer metadata survives the merge.
        assert_eq!(report.models[0].content_hash.as_deref(), Some("abc12345"));
    }

    #[test]
    fn distinct_models_are_never_merged() {
        let a = asset("gguf:a:Q4:11111111", Some("11111111"));
        let b = asset("gguf:b:Q4:22222222", Some("22222222"));
        let report = reconcile(vec![a, b], vec![]);
        assert_eq!(report.models.len(), 2);
    }
}
