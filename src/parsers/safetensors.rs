//! Safetensors parser — reads the 8-byte length + JSON header (tensor count,
//! dtypes, byte offsets) plus sibling `config.json` / `generation_config.json`.
//! Detects AWQ/GPTQ/FP8/EXL2 quantization metadata. **Never loads tensor data.**
//!
//! Format: https://huggingface.co/docs/safetensors/index

use crate::error::{KestrelError, KestrelResult};
use crate::model::{ModelAsset, ModelFormat};
use std::collections::BTreeMap;
use std::path::Path;

/// Check magic (safetensors has no magic; identified by valid 8-byte header length
/// followed by `{`). Exported so `parsers::parse_any` can sniff.
pub fn detects_safetensors(magic: &[u8; 4]) -> bool {
    // First 4 bytes of the u64le header length for real files are typically
    // small (< 256 MB header); bytes 0..=3 are the low 32 bits. Heuristic only;
    // real validation happens in read_header.
    u32::from_le_bytes(*magic) < 256 * 1024 * 1024
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct SafetensorsHeader {
    #[serde(flatten)]
    pub tensors: BTreeMap<String, TensorInfo>,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data_offsets: (u64, u64),
    #[serde(default)]
    pub __metadata__: Option<BTreeMap<String, String>>,
}

/// Read + validate the JSON header of a safetensors file (header-only).
pub fn read_header(path: &Path) -> KestrelResult<(SafetensorsHeader, u64)> {
    let mut f = std::fs::File::open(path)?;
    use std::io::Read;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > 256 * 1024 * 1024 {
        return Err(KestrelError::Parse(format!(
            "{}: implausible safetensors header length {header_len}",
            path.display()
        )));
    }
    let mut buf = vec![0u8; header_len as usize];
    f.read_exact(&mut buf)?;
    let header: SafetensorsHeader = serde_json::from_slice(&buf)
        .map_err(|e| KestrelError::Parse(format!("{}: bad safetensors header: {e}", path.display())))?;
    Ok((header, header_len))
}

/// Parse a `.safetensors` file (single or first shard) into a `ModelAsset`.
pub fn parse(path: &Path) -> KestrelResult<ModelAsset> {
    let (header, _) = read_header(path)?;
    let tensor_count = header.tensors.len();
    let total_params: u64 = header
        .tensors
        .values()
        .map(|t| t.shape.iter().product::<u64>())
        .sum();

    let config = sibling_json(path, "config.json");
    let family = config
        .as_ref()
        .and_then(|c| c.get("model_type").and_then(|v| v.as_str()).map(str::to_string));
    let quantization = detect_quant(&config);

    let ctx = config.as_ref().and_then(|c| {
        c.get("max_position_embeddings")
            .or_else(|| c.get("n_ctx"))
            .and_then(|v| v.as_u64())
    });

    let apparent_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let display_name = path
        .parent()
        .and_then(|p| p.file_name())
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "unnamed".into());

    let mut asset = ModelAsset {
        canonical_id: crate::model::canonical_id(
            ModelFormat::Safetensors,
            family.as_deref(),
            quantization.as_deref(),
            None,
        ),
        display_name,
        provider_refs: Vec::new(),
        storage_paths: vec![path.to_path_buf()],
        architecture: family.clone(),
        family,
        param_count_b: if total_params > 0 { Some(total_params as f64 / 1e9) } else { None },
        format: ModelFormat::Safetensors,
        quantization,
        apparent_bytes,
        unique_bytes: apparent_bytes,
        content_hash: None,
        dedupe_group_id: None,
        context_max: ctx,
        modalities: vec![crate::model::Modality::Text],
        capabilities: Vec::new(),
        companion_files: Vec::new(),
        license: config
            .as_ref()
            .and_then(|c| c.get("license").and_then(|v| v.as_str()).map(str::to_string)),
        integrity_status: crate::model::IntegrityStatus::Ok,
        last_modified: None,
        last_used_at: None,
    };
    let _ = tensor_count;
    crate::parsers::stat_into(&mut asset, path);
    Ok(asset)
}

/// Detect AWQ / GPTQ / FP8 / EXL2 / bits-and-bytes quant from config.json.
fn detect_quant(config: &Option<serde_json::Value>) -> Option<String> {
    let c = config.as_ref()?;
    let qconf = c.get("quantization_config")?;
    if let Some(bits) = qconf.get("bits").and_then(|v| v.as_u64()) {
        if qconf.get("quant_method").and_then(|v| v.as_str()) == Some("awq") {
            return Some(format!("AWQ-{bits}"));
        }
        if qconf.get("quant_method").and_then(|v| v.as_str()) == Some("gptq") {
            return Some(format!("GPTQ-{bits}"));
        }
    }
    if qconf.get("quant_method").and_then(|v| v.as_str()) == Some("fp8") {
        return Some("FP8".into());
    }
    // EXL2 leaves a marker in config
    if let Some(exl2) = qconf.get("exl2").and_then(|v| v.get("bits").and_then(|b| b.as_f64())) {
        return Some(format!("EXL2-{:.1}", exl2));
    }
    // GPTQ legacy top-level keys
    if c.get("bits").is_some() && c.get("group_size").is_some() {
        return Some("GPTQ".into());
    }
    None
}

fn sibling_json(path: &Path, name: &str) -> Option<serde_json::Value> {
    let cfg_path = path.parent()?.join(name);
    let raw = std::fs::read_to_string(cfg_path).ok()?;
    serde_json::from_str(&raw).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_synthetic_safetensors() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("model.safetensors");
        // header: {"weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}
        let json = br#"{"weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let mut file = Vec::new();
        file.extend_from_slice(&(json.len() as u64).to_le_bytes());
        file.extend_from_slice(json);
        file.extend_from_slice(&[0u8; 16]);
        std::fs::write(&p, &file).unwrap();

        let asset = parse(&p).unwrap();
        assert_eq!(asset.format, ModelFormat::Safetensors);
        assert_eq!(asset.param_count_b, Some(4f64 / 1e9));
    }

    #[test]
    fn rejects_garbage_header() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("bad.safetensors");
        std::fs::write(&p, [0u8; 64]).unwrap();
        assert!(read_header(&p).is_err());
    }
}
