//! Operational layers (phase-2 swarm target).
pub mod bench;
pub mod doctor;
pub mod hub;
pub mod lifecycle;
pub mod logs;
pub mod service;
pub mod snippet;
pub mod storage;

/// Extract quantization tag from a filename: `model-Q4_K_M.gguf` → `Q4_K_M`.
pub fn extract_quantization(name: &str) -> Option<String> {
    const KNOWN: &[&str] = &[
        "Q2_K", "Q2_K_S", "Q2_0", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_0", "Q4_1", "Q4_K", "Q4_K_S",
        "Q4_K_M", "Q5_0", "Q5_1", "Q5_K", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0", "F16", "BF16",
        "F32", "FP8", "AWQ", "GPTQ", "EXL2", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S",
        "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M", "IQ4_NL", "IQ4_XS",
    ];
    let upper = name.to_uppercase();
    // longest match wins so Q4_K_M beats Q4_K
    KNOWN.iter()
        .filter(|k| upper.contains(*k))
        .max_by_key(|k| k.len())
        .map(|k| k.to_string())
}
