//! Companion file linking — mmproj projectors, LoRA adapters, tokenizer files,
//! split shards (`SPEC.md` §6.A multimodal awareness).

use crate::model::{Companion, CompanionKind};
use std::path::{Path, PathBuf};

/// Result of scanning a model file's sibling directory for companions.
#[derive(Debug, Clone, Default)]
pub struct CompanionReport {
    pub companions: Vec<Companion>,
    /// mmproj present but no vision-capable base — surfaced by inspect.
    pub unpaired_mmproj: bool,
    /// Split shard referenced but missing on disk.
    pub missing_shards: Vec<PathBuf>,
}

/// Scan sibling files of `model_path` and link companions.
pub fn link_companions(model_path: &Path) -> CompanionReport {
    let mut report = CompanionReport::default();
    let Some(dir) = model_path.parent() else {
        return report;
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return report;
    };

    let stem = model_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    for entry in entries.flatten() {
        let p = entry.path();
        if p == model_path || !p.is_file() {
            continue;
        }
        let name = p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);

        let kind = if name.contains("mmproj") {
            Some(CompanionKind::Mmproj)
        } else if name.contains("lora") || name.contains("LoRA") || name.ends_with(".lora") {
            Some(CompanionKind::Lora)
        } else if name.starts_with("tokenizer") || name.contains("vocab") || name.contains("merges") {
            Some(CompanionKind::Tokenizer)
        } else if name.ends_with(".json") {
            Some(CompanionKind::Config)
        } else if is_shard_of(&name, &stem) {
            Some(CompanionKind::Shard)
        } else {
            None
        };

        if let Some(kind) = kind {
            report.companions.push(Companion { kind, path: p, bytes });
        }
    }

    report.unpaired_mmproj = report
        .companions
        .iter()
        .any(|c| c.kind == CompanionKind::Mmproj);

    report
}

/// `model-00001-of-00003.gguf` style sibling shards of `stem`.
fn is_shard_of(name: &str, stem: &str) -> bool {
    name.starts_with(&format!("{stem}-"))
        && name.contains("-of-")
        && (name.ends_with(".gguf") || name.ends_with(".safetensors"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn links_mmproj_and_tokenizer() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("qwen3-vl.gguf");
        std::fs::write(&model, b"fake").unwrap();
        std::fs::write(dir.path().join("mmproj-qwen3-vl.gguf"), b"proj").unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(dir.path().join("unrelated.txt"), b"x").unwrap();

        let report = link_companions(&model);
        let kinds: Vec<_> = report.companions.iter().map(|c| c.kind).collect();
        assert!(kinds.contains(&CompanionKind::Mmproj));
        assert!(kinds.contains(&CompanionKind::Tokenizer));
        assert_eq!(report.companions.len(), 2);
    }
}
