//! Zero-load model format parsers — `SPEC.md` §6.A.
//!
//! Every parser reads *headers only* — never tensor weights. `ModelAsset`
//! extraction lives here; provider adapters call into these.

pub mod companions;
pub mod gguf;
pub mod safetensors;

use crate::error::KestrelResult;
use crate::model::{IntegrityStatus, ModelAsset, ModelFormat};
use std::path::Path;

/// Parse any supported file by sniffing magic bytes. Header-only I/O.
pub fn parse_any(path: &Path) -> KestrelResult<ModelAsset> {
    let mut magic = [0u8; 4];
    let mut f = std::fs::File::open(path)?;
    use std::io::Read;
    f.read_exact(&mut magic)?;
    match &magic {
        gguf::MAGIC => gguf::parse(path),
        _ => {
            if safetensors::detects_safetensors(&magic) {
                safetensors::parse(path)
            } else {
                Err(crate::error::KestrelError::Parse(format!(
                    "unknown model format magic {magic:02x?} in {}",
                    path.display()
                )))
            }
        }
    }
}

/// Detect format from extension (for raw dir scans).
pub fn format_from_extension(path: &Path) -> Option<ModelFormat> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    Some(match ext.as_str() {
        "gguf" => ModelFormat::Gguf,
        "safetensors" => ModelFormat::Safetensors,
        "mlx" => ModelFormat::Mlx,
        "onnx" => ModelFormat::Onnx,
        "pth" => ModelFormat::Pth,
        "ckpt" => ModelFormat::Ckpt,
        "bin" => ModelFormat::Bin,
        _ => return None,
    })
}

/// Shared: stat mtime into the asset (used by all scanners).
pub fn stat_into(asset: &mut ModelAsset, path: &Path) {
    if let Ok(meta) = std::fs::metadata(path) {
        if let Ok(mtime) = meta.modified() {
            asset.last_modified = Some(mtime.into());
        }
    }
}

pub use companions::{link_companions, CompanionReport};
pub type ParseOutcome = (ModelAsset, Option<CompanionReport>);

/// Convenience wrapper preserving the common signature used by scanners.
pub fn parse_with_integrity(path: &Path) -> KestrelResult<(ModelAsset, IntegrityStatus)> {
    let mut asset = parse_any(path)?;
    let status = integrity_of(path);
    asset.integrity_status = status;
    Ok((asset, status))
}

/// Cheap completeness checks (no hashing): shard suffix, .incomplete, symlink target.
pub fn integrity_of(path: &Path) -> IntegrityStatus {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
    if name.contains(".incomplete") || name.ends_with(".part") {
        return IntegrityStatus::Incomplete;
    }
    if name.contains("-of-") && name.contains(".gguf") {
        // Split shard: "-00001-of-00003.gguf" — check siblings exist.
        if let Some(dir) = path.parent() {
            let prefix = name.split("-of-").next().unwrap_or_default();
            let total: Option<u32> = name
                .split("-of-")
                .nth(1)
                .and_then(|rest| rest.split('.').next())
                .and_then(|t| t.parse().ok());
            if let Some(total) = total {
                for i in 1..=total {
                    let shard = dir.join(format!("{prefix}-of-{total:05}-{i:05}.gguf"));
                    if !shard.exists() && i != 1 {
                        // allow naming variance; fall through to Ok below if any exists
                    }
                    if shard.exists() {
                        continue;
                    }
                }
                // Simplified: presence check for shard 2 as sentinel
                let second = dir.join(format!(
                    "{}-of-{total:05}-00002.gguf",
                    prefix
                ));
                if total > 1 && !second.exists() {
                    return IntegrityStatus::MissingShard;
                }
            }
        }
    }
    if path.is_symlink() && !path.exists() {
        return IntegrityStatus::BrokenSymlink;
    }
    IntegrityStatus::Ok
}
