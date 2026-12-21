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
        });

    let apparent_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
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
        modalities: vec![crate::model::Modality::Text],
        capabilities: Vec::new(),
        companion_files: Vec::new(),
        license: md("general.license"),
        integrity_status: crate::model::IntegrityStatus::Ok,
        last_modified: None,
        last_used_at: None,
    };
    crate::parsers::stat_into(&mut asset, path);
    Ok(asset)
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
}
