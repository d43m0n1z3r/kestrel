//! GGUF header parser — reads magic/version/architecture/metadata KV pairs,
//! tensor count and types, parameter count, context length, RoPE, head counts
//! (for KV-cache estimation), chat template, tokenizer type, license.
//! **Never loads tensor weights.**
//!
//! Format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

use crate::error::{KestrelError, KestrelResult};
use crate::model::{ModelAsset, ModelFormat};
use std::io::Read;
use std::path::Path;

/// "GGUF" magic in little-endian file order.
pub const MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone, Default)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata: Vec<(String, GgufValue)>,
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<GgufValue>),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(*v as u64),
            Self::U16(v) => Some(*v as u64),
            Self::U32(v) => Some(*v as u64),
            Self::U64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

struct Cursor<R> {
    inner: R,
}

impl<R: Read> Cursor<R> {
    fn u32le(&mut self) -> KestrelResult<u32> {
        let mut b = [0u8; 4];
        self.inner.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64le(&mut self) -> KestrelResult<u64> {
        let mut b = [0u8; 8];
        self.inner.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn byte(&mut self) -> KestrelResult<u8> {
        let mut b = [0u8; 1];
        self.inner.read_exact(&mut b)?;
        Ok(b[0])
    }    fn string(&mut self) -> KestrelResult<String> {
        let len = self.u64le()? as usize;
        // Sanity bound: metadata strings are small; refuse absurd reads.
        if len > 64 * 1024 * 1024 {
            return Err(KestrelError::Parse(format!("GGUF string length {len} too large")));
        }
        let mut buf = vec![0u8; len];
        self.inner.read_exact(&mut buf)?;
        String::from_utf8(buf).map_err(|e| KestrelError::Parse(format!("non-utf8 GGUF string: {e}")))
    }
}

/// Parse the GGUF header of `path` (header-only).
pub fn read_header(path: &Path) -> KestrelResult<GgufHeader> {
    let f = std::fs::File::open(path)?;
    let mut c = Cursor { inner: std::io::BufReader::new(f) };
    let mut magic = [0u8; 4];
    c.inner.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(KestrelError::Parse(format!(
            "{}: not a GGUF file (magic {:02x?})",
            path.display(),
            magic
        )));
    }
    let version = c.u32le()?;
    if version < 2 {
        return Err(KestrelError::Parse(format!("GGUF version {version} unsupported")));
    }
    let tensor_count = c.u64le()?;
    let kv_count = c.u64le()?;
    let mut metadata = Vec::new();
    for _ in 0..kv_count.min(100_000) {
        let key = c.string()?;
        let vtype = c.u32le()?;
        // None = huge array (vocab tail) → stop; later KV pairs are not needed.
        let Some(value) = read_value(&mut c, vtype)? else { break };
        metadata.push((key, value));
    }
    Ok(GgufHeader { version, tensor_count, metadata })
}

fn read_value<R: Read>(c: &mut Cursor<R>, vtype: u32) -> KestrelResult<Option<GgufValue>> {
    Ok(Some(match vtype {
        0 => GgufValue::U8(c.byte()?),
        1 => GgufValue::I8(c.byte()? as i8),
        2 => GgufValue::U16(le_u16(c)?),
        3 => GgufValue::I16(le_u16(c)? as i16),
        4 => GgufValue::U32(c.u32le()?),
        5 => GgufValue::I32(c.u32le()? as i32),
        6 => GgufValue::F32(f32::from_bits(c.u32le()?)),
        7 => GgufValue::Bool(c.byte()? != 0),
        8 => GgufValue::Str(c.string()?),
        9 => {
            let elem_type = c.u32le()?;
            let count = c.u64le()?;
            if count > 100_000_000 {
                return Err(KestrelError::Parse(format!("GGUF array too long: {count}")));
            }
            const MAX_DECODED: u64 = 1024;
            if count <= MAX_DECODED {
                // Bounded arrays decode fully (rope sections, expert counts…).
                let mut arr = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    arr.push(read_value(c, elem_type)?.expect("bounded array cannot abandon"));
                }
                GgufValue::Arr(arr)
            } else {
                // Tokenizer vocabs are 100k+ element string arrays sitting at
                // the tail of the KV section. Decoding/skipping them costs
                // 100s of ms for data we never use, so decode a small prefix
                // and abandon the rest of the header (everything after a
                // vocab array is tensor info / tokenizer tail — not needed).
                let mut arr = Vec::with_capacity(32);
                for _ in 0..32 {
                    arr.push(read_value(c, elem_type)?.expect("bounded prefix cannot abandon"));
                }
                return Ok(None); // signal: stop reading the header here
            }
        }
        10 => GgufValue::U64(c.u64le()?),
        11 => GgufValue::I64(c.u64le()? as i64),
        12 => GgufValue::F64(f64::from_bits(c.u64le()?)),
        other => return Err(KestrelError::Parse(format!("unsupported GGUF value type {other}"))),
    }))
}

fn le_u16<R: Read>(c: &mut Cursor<R>) -> KestrelResult<u16> {
    let mut b = [0u8; 2];
    c.inner.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

/// `general.size_label` → billions of params: `"4B"` → 4.0, `"4.3B"` → 4.3,
/// `"0.6B"` → 0.6, `"8x7B"` (experts × size) → 56.0. `None` when unparseable.
fn size_label_params(label: &str) -> Option<f64> {
    let lower = label.trim().to_lowercase();
    let num = |s: &str| s.trim().parse::<f64>().ok();
    if let Some(rest) = lower.strip_suffix('b') {
        if let Some((a, b)) = rest.split_once('x') {
            return num(a).zip(num(b)).map(|(a, b)| a * b);
        }
        return num(rest);
    }
    None
}

/// Parse a `.gguf` file into a `ModelAsset` (header + metadata only).
pub fn parse(path: &Path) -> KestrelResult<ModelAsset> {
    let header = read_header(path)?;
    let md = |k: &str| {
        header
            .metadata
            .iter()
            .find(|(key, _)| key == k)
            .and_then(|(_, v)| match v {
                GgufValue::Arr(a) => a.first().and_then(|v| v.as_str().map(str::to_string)),
                other => other.as_str().map(str::to_string),
            })
    };
    let mdu = |k: &str| {
        header
            .metadata
            .iter()
            .find(|(key, _)| key == k)
            .and_then(|(_, v)| v.as_u64())
    };

    let family = md("general.architecture");
    let name = md("general.name").or_else(|| {
        path.file_stem()
            .map(|s| s.to_string_lossy().into_owned())
    });
    let quantization = path
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(|n| crate::ops::extract_quantization(n));
    let param_count_b = mdu("general.parameter_count")
        .map(|p| p as f64 / 1e9)
        .or_else(|| {
            // Parameter count sometimes split hi/lo u32 pair
            let hi = mdu("general.parameter_count.hi").unwrap_or(0) as u64;
            let lo = mdu("general.parameter_count.lo").unwrap_or(0) as u64;
            let v = (hi << 32) | lo;
            if v > 0 { Some(v as f64 / 1e9) } else { None }
        })
        .or_else(|| {
            // Many quantized exports only carry the size label ("4B",
            // "4.3B", "8x7B" — observed on Ternary-Bonsai Q2_0).
            md("general.size_label").and_then(|s| size_label_params(&s))
        });

    let apparent_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let (caps, modalities) = detect_capabilities(&header);
    let mut asset = ModelAsset {
        canonical_id: crate::model::canonical_id(
            ModelFormat::Gguf,
            family.as_deref(),
            quantization.as_deref(),
            None, // hash filled in later by storage layer (sampled BLAKE3)
        ),
        display_name: name.unwrap_or_else(|| "unnamed".into()),
        provider_refs: Vec::new(),
        storage_paths: vec![path.to_path_buf()],
        family: family.clone(),
        architecture: family,
        param_count_b,
        format: ModelFormat::Gguf,
        quantization,
        apparent_bytes,
        unique_bytes: apparent_bytes,
        content_hash: None,
        dedupe_group_id: None,
        context_max: mdu("*.context_length").or_else(|| {
            header.metadata.iter().find_map(|(k, v)| {
                k.ends_with(".context_length").then_some(()).and_then(|_| v.as_u64())
            })
        }),
        modalities,
        capabilities: caps,
        companion_files: Vec::new(),
        license: md("general.license"),
        integrity_status: crate::model::IntegrityStatus::Ok,
        last_modified: None,
        last_used_at: None,
    };
    crate::parsers::stat_into(&mut asset, path);
    Ok(asset)
}

/// Capabilities + modalities from GGUF metadata — header-only, no model load.
///
/// - Modalities come from encoder metadata keys (`clip.has_vision_encoder`,
///   `<arch>.vision_*`, `<arch>.audio_*`): multimodal GGUFs carry these even
///   when the projector ships as a separate mmproj file.
/// - Capabilities are inferred from the chat template (`tokenizer.chat_template`
///   and siblings — tool loops, reasoning markers, FIM tokens, JSON-schema
///   mentions). Template text lives BEFORE the tokenizer vocab array, so the
///   header reader still has it after the vocab cutoff.
fn detect_capabilities(
    header: &GgufHeader,
) -> (Vec<crate::model::ModelCapability>, Vec<crate::model::Modality>) {
    use crate::model::{ModelCapability as Cap, Modality};

    let key_haystack = |needle: &str| {
        header
            .metadata
            .iter()
            .any(|(k, _)| k.to_lowercase().contains(needle))
    };
    let mut modalities = vec![Modality::Text];
    if key_haystack("vision") || key_haystack("clip.") {
        modalities.push(Modality::Vision);
    }
    if key_haystack("audio") {
        modalities.push(Modality::AudioStt);
    }

    // All chat-template-ish metadata (some models store separate tool/system
    // templates under keys like `tokenizer.chat_template.tool_use`).
    let mut template = String::new();
    for (k, v) in &header.metadata {
        if k.contains("chat_template") {
            match v {
                GgufValue::Str(s) => template.push_str(s),
                GgufValue::Arr(a) => {
                    for item in a {
                        if let GgufValue::Str(s) = item {
                            template.push_str(s);
                            template.push('\n');
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let t = template.to_lowercase();
    let mut caps = Vec::new();
    let has_any = |needles: &[&str]| needles.iter().any(|n| t.contains(n));
    if has_any(&[
        "tool_call", "tool_start", "tool_end", "tool_response", "tool_output",
        "tool_result", "tool_use", "<tool", "tools %}", "tools}", "{% if tools",
    ]) {
        caps.push(Cap::Tools);
    }
    if has_any(&["蜜蜂", "thinking", "reasoning", "<|reasoning"]) {
        caps.push(Cap::Thinking);
    }
    if has_any(&["<|fim", "<fim_", "<pre>", "<suf>", "<mid>", "fill_in_the_middle", "<|repo_name"]) {
        caps.push(Cap::Fim);
    }
    if has_any(&["json_schema", "response_format", "structured_output"]) {
        caps.push(Cap::JsonSchema);
    }
    (caps, modalities)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_gguf_magic() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("fake.gguf");
        std::fs::write(&p, b"NOPE").unwrap();
        assert!(read_header(&p).is_err());
    }

    /// Minimal valid GGUF encoder for capability-detection tests.
    fn gguf_bytes(kvs: &[(&str, GgufValue)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes()); // version
        out.extend_from_slice(&0u64.to_le_bytes()); // tensor count
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (key, val) in kvs {
            let kb = key.as_bytes();
            out.extend_from_slice(&(kb.len() as u64).to_le_bytes());
            out.extend_from_slice(kb);
            match val {
                GgufValue::Str(s) => {
                    out.extend_from_slice(&8u32.to_le_bytes()); // type 8 = string
                    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
                    out.extend_from_slice(s.as_bytes());
                }
                GgufValue::U32(n) => {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&n.to_le_bytes());
                }
                other => panic!("encoder: unsupported value {other:?}"),
            }
        }
        out
    }

    #[test]
    fn chat_template_drives_capabilities() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("tooler.gguf");
        let bytes = gguf_bytes(&[(
            "tokenizer.chat_template",
            GgufValue::Str(
                "{%- if tools %}{% for tool in tools %}{{ tool }} and tool_calls here".into(),
            ),
        )]);
        std::fs::write(&p, bytes).unwrap();
        let a = parse(&p).unwrap();
        assert!(a.capabilities.contains(&crate::model::ModelCapability::Tools));
        assert_eq!(a.modalities, vec![crate::model::Modality::Text]);
    }

    #[test]
    fn vision_and_audio_metadata_set_modalities() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("vl.gguf");
        let bytes = gguf_bytes(&[
            ("clip.has_vision_encoder", GgufValue::U32(1)),
            ("qwen3v.audio_encoder_count", GgufValue::U32(32)),
        ]);
        std::fs::write(&p, bytes).unwrap();
        let a = parse(&p).unwrap();
        assert!(a.modalities.contains(&crate::model::Modality::Vision));
        assert!(a.modalities.contains(&crate::model::Modality::AudioStt));
    }

    #[test]
    fn plain_template_has_no_capabilities() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("plain.gguf");
        let bytes = gguf_bytes(&[(
            "tokenizer.chat_template",
            GgufValue::Str("{{ messages | last }}".into()),
        )]);
        std::fs::write(&p, bytes).unwrap();
        let a = parse(&p).unwrap();
        assert!(a.capabilities.is_empty());
        assert!(a.modalities.contains(&crate::model::Modality::Text));
    }

    #[test]
    fn size_label_fallback_gives_param_count() {
        assert_eq!(size_label_params("4B"), Some(4.0));
        assert_eq!(size_label_params("4.3B"), Some(4.3));
        assert_eq!(size_label_params("0.6b"), Some(0.6));
        assert_eq!(size_label_params("8x7B"), Some(56.0));
        assert_eq!(size_label_params("medium"), None);
    }
}
