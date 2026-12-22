//! Pre-load fit calculator
use crate::error::{KestrelError, KestrelResult};
use crate::model::{CompanionKind, ModelAsset};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvQuant { F16, Q8_0, Q4_0 }

impl KvQuant {
    pub fn bytes_per_elem(self) -> f64 {
        match self { Self::F16 => 2.0, Self::Q8_0 => 1.0, Self::Q4_0 => 0.5625 }
    }
    pub fn parse(s: &str) -> KestrelResult<Self> {
        match s { "f16" => Ok(Self::F16), "q8_0" => Ok(Self::Q8_0), "q4_0" => Ok(Self::Q4_0),
            other => Err(KestrelError::InvalidArgument(format!("unknown kv-quant `{other}`")))}
    }
}

const COMPUTE_BUFFER_BYTES_PER_SLOT: u64 = 512 * 1024 * 1024;
const EST_HEAD_DIM: u64 = 128;
const EST_KV_HEADS: u64 = 8;
const KV_K_V: u64 = 2;
const FALLBACK_LAYERS: u64 = 24;
const KV_BYTES_PER_WEIGHT_FRACTION: f64 = 0.12;
const KV_REF_CTX: f64 = 8192.0;

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub enum FitVerdict {
    FullGpu,
    PartialOffload { recommended_ngl: u32 },
    CpuOnly,
    OomRisk,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FitReport {
    pub verdict: FitVerdict,
    pub total_estimate_bytes: u64,
    pub kv_cache_bytes: u64,
    pub free_vram_bytes: u64,
    pub free_ram_bytes: u64,
    pub max_safe_ctx: Option<u64>,
}

fn f64_to_u64_sat(v: f64) -> u64 {
    if v.is_nan() || v <= 0.0 { 0 } else { v.min(u64::MAX as f64) as u64 }
}

pub fn estimate_layers(param_count_b: Option<f64>) -> u64 {
    match param_count_b {
        Some(b) if b.is_finite() && b > 0.0 => {
            ((b.sqrt() * 8.0).round() as u64).max(4)
        }
        _ => FALLBACK_LAYERS,
    }
}

fn kv_bytes_per_ctx_token(asset: &ModelAsset, kv: KvQuant, layers: u64, parallel: u64) -> f64 {
    let parallel = parallel.max(1) as f64;
    match asset.param_count_b {
        Some(b) if b.is_finite() && b > 0.0 => {
            (KV_K_V * EST_KV_HEADS * EST_HEAD_DIM) as f64
                * layers as f64
                * kv.bytes_per_elem()
                * parallel
        }
        _ => {
            asset.apparent_bytes as f64
                * KV_BYTES_PER_WEIGHT_FRACTION
                / KV_REF_CTX
                * parallel
        }
    }
}

fn projector_bytes(asset: &ModelAsset) -> u64 {
    asset.companion_files.iter()
        .filter(|c| c.kind == CompanionKind::Mmproj)
        .map(|c| c.bytes)
        .sum()
}

pub fn evaluate(asset: &ModelAsset, ctx: u64, kv: KvQuant, parallel: u32,
                free_vram: u64, free_ram: u64) -> KestrelResult<FitReport> {
    if ctx == 0 {
        return Err(KestrelError::InvalidArgument("ctx must be > 0".into()));
    }
    let parallel = parallel.max(1) as u64;

    let layers = estimate_layers(asset.param_count_b);
    let weights = asset.apparent_bytes;
    let kv_per_token = kv_bytes_per_ctx_token(asset, kv, layers, parallel);
    let kv_bytes = f64_to_u64_sat(kv_per_token * ctx as f64);
    let compute = COMPUTE_BUFFER_BYTES_PER_SLOT.saturating_mul(parallel);
    let projector = projector_bytes(asset);

    let total = weights
        .saturating_add(kv_bytes)
        .saturating_add(compute)
        .saturating_add(projector);

    let fraction = if total == 0 {
        1.0
    } else {
        (free_vram as f64 / total as f64).clamp(0.0, 1.0)
    };
    // Truncation keeps ngl < layers whenever fraction < 1.
    let ngl = (layers as f64 * fraction) as u32;

    let verdict = if total <= free_vram {
        FitVerdict::FullGpu
    } else if free_vram > 0
        && ngl > 0
        && total <= free_ram.saturating_add(free_vram)
    {
        // Weights+KV+compute must at least fit across VRAM+RAM to be loadable
        FitVerdict::PartialOffload { recommended_ngl: ngl }
    } else if total <= free_ram {
        FitVerdict::CpuOnly
    } else {
        FitVerdict::OomRisk
    };

    let fixed = weights.saturating_add(compute).saturating_add(projector);
    let max_safe_ctx = if fixed >= free_vram {
        None
    } else {
        let headroom = free_vram - fixed;
        let computed = if kv_per_token <= 0.0 {
            u64::MAX
        } else {
            f64_to_u64_sat(headroom as f64 / kv_per_token)
        };
        // The model can never exceed its native context window.
        let bounded = match asset.context_max {
            Some(native) => computed.min(native),
            None => computed,
        };
        (bounded > 0).then_some(bounded)
    };

    Ok(FitReport {
        verdict,
        total_estimate_bytes: total,
        kv_cache_bytes: kv_bytes,
        free_vram_bytes: free_vram,
        free_ram_bytes: free_ram,
        max_safe_ctx,
    })
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct SpeedEstimate {
    pub gpu_tok_s: Option<f64>,
    pub cpu_tok_s: f64,
    pub bytes_per_token: f64,
}

fn gpu_bandwidth_bytes_s(name: &str) -> f64 {
    let n = name.to_lowercase();
    const GB: f64 = 1e9;
    if n.contains("laptop") {
        if n.contains("4060") || n.contains("4070") {
            return 256.0 * GB;
        }
    }
    const TABLE: &[(&str, f64)] = &[
        ("4090", 1008.0), ("4080", 736.0), ("4070", 504.0), ("4060", 272.0), ("4050", 192.0),
        ("3090", 936.0), ("3080", 760.0), ("3070", 448.0), ("3060", 360.0), ("3050", 224.0),
        ("5090", 1792.0), ("5080", 960.0), ("5070", 672.0), ("5060", 416.0),
        ("h100", 3350.0), ("a100", 1555.0), ("a10 ", 600.0), ("t4", 300.0), ("v100", 900.0),
        ("apple m4", 120.0), ("apple m3", 102.0), ("apple m2", 100.0), ("apple m1", 68.0),
    ];
    for (needle, gbs) in TABLE {
        if n.contains(needle) {
            return gbs * GB;
        }
    }
    UNKNOWN_GPU_BANDWIDTH_GB_S * GB
}

const UNKNOWN_GPU_BANDWIDTH_GB_S: f64 = 200.0;
const BANDWIDTH_EFFICIENCY: f64 = 0.7;
const CPU_EFFECTIVE_BANDWIDTH_BYTES_S: f64 = 25.0e9;

pub fn estimate_speed(asset: &ModelAsset, gpu: Option<&crate::model::Gpu>) -> SpeedEstimate {
    let layers = estimate_layers(asset.param_count_b);
    let kv_per_token = kv_bytes_per_ctx_token(asset, KvQuant::F16, layers, 1);
    let bytes_per_token = asset.apparent_bytes as f64 + kv_per_token.max(0.0);

    let cpu_tok_s = if bytes_per_token > 0.0 {
        CPU_EFFECTIVE_BANDWIDTH_BYTES_S / bytes_per_token
    } else {
        0.0
    };
    let gpu_tok_s = gpu.map(|g| {
        let bw = gpu_bandwidth_bytes_s(&g.name) * BANDWIDTH_EFFICIENCY;
        if bytes_per_token > 0.0 { bw / bytes_per_token } else { 0.0 }
    });
    SpeedEstimate { gpu_tok_s, cpu_tok_s, bytes_per_token }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Companion, ModelFormat};

    fn asset(param_b: Option<f64>, apparent: u64, context_max: Option<u64>) -> ModelAsset {
        ModelAsset {
            canonical_id: "test:asset".into(),
            display_name: "test".into(),
            provider_refs: Vec::new(),
            storage_paths: Vec::new(),
            family: None,
            architecture: None,
            param_count_b: param_b,
            format: ModelFormat::Gguf,
            quantization: Some("Q8_0".into()),
            apparent_bytes: apparent,
            unique_bytes: apparent,
            content_hash: None,
            dedupe_group_id: None,
            context_max,
            modalities: Vec::new(),
            capabilities: Vec::new(),
            companion_files: Vec::new(),
            license: None,
            integrity_status: crate::model::IntegrityStatus::Ok,
            last_modified: None,
            last_used_at: None,
        }
    }

    const GB: u64 = 1_000_000_000;

    #[test]
    fn kv_quant_parse_and_invalid() {
        assert_eq!(KvQuant::parse("f16").unwrap(), KvQuant::F16);
        assert_eq!(KvQuant::parse("q8_0").unwrap(), KvQuant::Q8_0);
        assert_eq!(KvQuant::parse("q4_0").unwrap(), KvQuant::Q4_0);
        assert!(KvQuant::parse("q5_k").is_err());
    }

    #[test]
    fn kv_cache_sizes_for_fixed_config() {
        let a = asset(Some(16.0), 4 * GB, None);
        let (ctx, par) = (8192u64, 1u32);
        let f16 = evaluate(&a, ctx, KvQuant::F16, par, u64::MAX / 2, u64::MAX / 2).unwrap().kv_cache_bytes;
        let q8 = evaluate(&a, ctx, KvQuant::Q8_0, par, u64::MAX / 2, u64::MAX / 2).unwrap().kv_cache_bytes;
        let q4 = evaluate(&a, ctx, KvQuant::Q4_0, par, u64::MAX / 2, u64::MAX / 2).unwrap().kv_cache_bytes;
        assert_eq!(f16, 1_073_741_824);
        assert_eq!(q8, 536_870_912);
        assert_eq!(q4, 301_989_888);
        assert_eq!(q8, f16 / 2);
        assert_eq!(q4, f16 * 9 / 32);
    }

    #[test]
    fn kv_layers_approximation_monotonic() {
        let small = estimate_layers(Some(0.5));
        let mid = estimate_layers(Some(7.0));
        let large = estimate_layers(Some(70.0));
        assert!(small >= 4);
        assert!(small < mid && mid < large);
        assert_eq!(estimate_layers(None), FALLBACK_LAYERS);
    }

    #[test]
    fn full_gpu_when_plenty_free() {
        let a = asset(Some(7.0), 4 * GB, None);
        let r = evaluate(&a, 8192, KvQuant::F16, 1, 24 * GB, 32 * GB).unwrap();
        assert_eq!(r.verdict, FitVerdict::FullGpu);
        assert!(r.total_estimate_bytes > 4 * GB);
        assert!(r.total_estimate_bytes < 6 * GB);
        assert!(r.max_safe_ctx.is_some());
    }

    #[test]
    fn partial_offload_recommends_sane_ngl() {
        let a = asset(Some(7.0), 4 * GB, None);
        let r = evaluate(&a, 8192, KvQuant::F16, 1, 3 * GB, 32 * GB).unwrap();
        let layers = estimate_layers(Some(7.0));
        match r.verdict {
            FitVerdict::PartialOffload { recommended_ngl } => {
                assert!(recommended_ngl > 0 && (recommended_ngl as u64) < layers);
            }
            other => panic!("expected PartialOffload, got {other:?}"),
        }
    }

    #[test]
    fn cpu_only_when_no_vram_but_ram_fits() {
        let a = asset(Some(7.0), 4 * GB, None);
        let r = evaluate(&a, 8192, KvQuant::F16, 1, 0, 32 * GB).unwrap();
        assert_eq!(r.verdict, FitVerdict::CpuOnly);
        assert_eq!(r.max_safe_ctx, None);
    }

    #[test]
    fn oom_risk_when_never_fits() {
        let a = asset(Some(40.0), 24 * GB, None);
        let r = evaluate(&a, 8192, KvQuant::F16, 1, 0, 4 * GB).unwrap();
        assert_eq!(r.verdict, FitVerdict::OomRisk);
    }

    #[test]
    fn parallel_scales_kv_and_compute() {
        let a = asset(Some(7.0), 4 * GB, None);
        let one = evaluate(&a, 4096, KvQuant::Q8_0, 1, u64::MAX / 2, u64::MAX / 2).unwrap();
        let two = evaluate(&a, 4096, KvQuant::Q8_0, 2, u64::MAX / 2, u64::MAX / 2).unwrap();
        assert_eq!(two.kv_cache_bytes, one.kv_cache_bytes * 2);
        assert_eq!(
            two.total_estimate_bytes - one.total_estimate_bytes,
            one.kv_cache_bytes + COMPUTE_BUFFER_BYTES_PER_SLOT
        );
    }

    #[test]
    fn max_safe_ctx_closed_form_and_native_cap() {
        let a = asset(Some(7.0), 4 * GB, None);
        let r = evaluate(&a, 8192, KvQuant::F16, 1, 8 * GB, 32 * GB).unwrap();
        let ctx = r.max_safe_ctx.expect("safe ctx should exist");
        assert!(ctx > 8192, "8192 must fit; got {ctx}");
        assert!(ctx < 45_000);

        let a_capped = asset(Some(7.0), 4 * GB, Some(4096));
        let r = evaluate(&a_capped, 8192, KvQuant::F16, 1, 8 * GB, 32 * GB).unwrap();
        assert_eq!(r.max_safe_ctx, Some(4096));

        let r = evaluate(&a, 8192, KvQuant::F16, 1, 2 * GB, 32 * GB).unwrap();
        assert_eq!(r.max_safe_ctx, None);
    }

    #[test]
    fn weights_fallback_kv_when_param_count_unknown() {
        let a = asset(None, 4 * GB, None);
        let r = evaluate(&a, 8192, KvQuant::F16, 1, u64::MAX / 2, u64::MAX / 2).unwrap();
        let expected = 4.0 * KV_BYTES_PER_WEIGHT_FRACTION * GB as f64;
        assert!((r.kv_cache_bytes as f64 - expected).abs() / expected < 1e-6);

        let r16k = evaluate(&a, 16_384, KvQuant::F16, 1, u64::MAX / 2, u64::MAX / 2).unwrap();
        assert_eq!(r16k.kv_cache_bytes, r.kv_cache_bytes * 2);
    }

    #[test]
    fn mmproj_projector_counts_toward_total() {
        let mut a = asset(Some(7.0), 4 * GB, None);
        a.companion_files.push(Companion {
            kind: CompanionKind::Mmproj,
            path: "/models/proj.mmproj".into(),
            bytes: 500 * 1024 * 1024,
        });
        // Non-mmproj companions must not count.
        a.companion_files.push(Companion {
            kind: CompanionKind::Tokenizer,
            path: "/models/tokenizer".into(),
            bytes: 10 * 1024 * 1024,
        });
        let plain = asset(Some(7.0), 4 * GB, None);
        let with = evaluate(&a, 4096, KvQuant::F16, 1, u64::MAX / 2, u64::MAX / 2).unwrap();
        let without = evaluate(&plain, 4096, KvQuant::F16, 1, u64::MAX / 2, u64::MAX / 2).unwrap();
        assert_eq!(with.total_estimate_bytes, without.total_estimate_bytes + 500 * 1024 * 1024);
    }

    #[test]
    fn zero_ctx_is_invalid_argument() {
        let a = asset(Some(7.0), 4 * GB, None);
        let err = evaluate(&a, 0, KvQuant::F16, 1, GB, GB).unwrap_err();
        assert!(matches!(err, KestrelError::InvalidArgument(_)));
    }

    #[test]
    fn speed_estimate_scales_with_weights_and_hardware() {
        let mut a = asset(Some(9.0), 2_600_000_000, None);
        let gpu4050 = crate::model::Gpu {
            index: 0,
            name: "NVIDIA GeForce RTX 4050 Laptop GPU".into(),
            vram_used_bytes: 0,
            vram_total_bytes: 6_141_000_000,
            temperature_c: None,
            power_watts: None,
        };
        let est = estimate_speed(&a, Some(&gpu4050));
        let gpu = est.gpu_tok_s.expect("gpu present");
        assert!(gpu > 40.0 && gpu < 60.0, "gpu estimate {gpu}");
        assert!(est.cpu_tok_s > 7.0 && est.cpu_tok_s < 12.0, "cpu estimate {}", est.cpu_tok_s);

        a.apparent_bytes = 5_200_000_000;
        let half = estimate_speed(&a, Some(&gpu4050));
        assert!((half.cpu_tok_s * 2.0 - est.cpu_tok_s).abs() < 0.2, "2× weights ≈ half speed");

        let no_gpu = estimate_speed(&a, None);
        assert!(no_gpu.gpu_tok_s.is_none());

        let mystery = crate::model::Gpu { name: "ZeroRacer 9000".into(), ..gpu4050 };
        let m = estimate_speed(&a, Some(&mystery)).gpu_tok_s.unwrap();
        assert!(m > 0.0 && m < gpu, "unknown card uses conservative default");
    }
}
