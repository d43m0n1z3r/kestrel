//! Bench — standardized TTFT/tok/s micro-benchmark, OpenAI dialect (`SPEC.md` §6.F).
//!
//! One fixed prompt, streaming (`stream: true`) over `POST {base}/v1/chat/
//! completions`; tokens are approximated as one per non-empty
//! `choices[0].delta.content` chunk. Three runs; warm TTFT median, generation
//! tok/s mean + p95. Cold-load and VRAM delta need orchestration beyond this
//! pass and stay `None` until the daemon tracks them.

use crate::config::Config;
use crate::error::{KestrelError, KestrelResult};
use crate::model::InstanceState;
use crate::ops::snippet::derive_base;
use crate::providers::registry;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct BenchResult {
    pub model: String,
    pub cold_load_sec: Option<f64>,
    pub warm_ttft_ms: Option<f64>,
    pub prompt_tps: Option<f64>,
    pub gen_tps_mean: Option<f64>,
    pub gen_tps_p95: Option<f64>,
    pub peak_vram_delta_bytes: Option<u64>,
}

#[derive(Debug, Default, serde::Serialize)]
pub struct BenchReport {
    pub summary: String,
    pub results: Vec<BenchResult>,
}

/// Nearest-rank percentile: sort, index = ceil(p/100·n) − 1 clamped into
/// `0..n`. Empty input → `None`. (Mutates + sorts the slice.)
pub fn percentiles(vals: &mut [f64], p: f64) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = vals.len();
    let rank = ((p / 100.0) * n as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(n - 1);
    Some(vals[idx])
}

/// Aggregate tok/s: Σtokens / Σelapsed over samples with positive elapsed.
/// Empty (or all-nonpositive-elapsed) → `None`.
pub fn compute_gen_tps(samples: &[(u64, f64)]) -> Option<f64> {
    let (tokens, elapsed): (u64, f64) = samples
        .iter()
        .filter(|(_, e)| *e > 0.0)
        .fold((0u64, 0.0f64), |(t, e), (dt, de)| (t + dt, e + de));
    if elapsed <= 0.0 {
        return None;
    }
    Some(tokens as f64 / elapsed)
}

/// One streaming chat-completion run. Returns (tokens_after_first_chunk, ttft_ms, total_elapsed_sec).
async fn stream_once(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
) -> KestrelResult<(u64, f64, f64)> {
    let url = format!("{}/v1/chat/completions", derive_base(base_url));
    let started = Instant::now();
    let resp = client
        .post(&url)
        .json(&serde_json::json!({
            "model": model,
            "stream": true,
            "max_tokens": 128,
            "messages": [{ "role": "user", "content": "Hello" }]
        }))
        .send()
        .await?;
    if !resp.status().is_success() {
        return Err(KestrelError::ProviderUnreachable(format!(
            "bench POST {url} → HTTP {}",
            resp.status()
        )));
    }

    let mut ttft_ms: Option<f64> = None;
    let mut all_text = String::new();
    let mut body_buf: Vec<u8> = Vec::new();
    let mut resp = resp;
    // Chunked read (available without reqwest's `stream` feature) so TTFT can
    // be timed to the first complete SSE data line.
    while let Some(chunk) = resp.chunk().await? {
        let now_ms = started.elapsed().as_secs_f64() * 1000.0;
        body_buf.extend_from_slice(&chunk);
        // Drain complete lines out of the buffer.
        loop {
            let Some(nl) = body_buf.iter().position(|&b| b == b'\n') else {
                break;
            };
            let line_bytes: Vec<u8> = body_buf.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&line_bytes).into_owned();
            if ttft_ms.is_none() && is_token_line(line.trim_end_matches(['\r', '\n'])) {
                ttft_ms = Some(now_ms);
            }
            all_text.push_str(&line);
        }
    }
    // Remaining partial line (SSE always ends with \n, but be safe).
    if !body_buf.is_empty() {
        let rest = String::from_utf8_lossy(&body_buf).into_owned();
        if ttft_ms.is_none() && is_token_line(rest.trim_end_matches(['\r', '\n'])) {
            ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
        }
        all_text.push_str(&rest);
    }

    let tokens = count_token_lines(&all_text);
    let total_elapsed_sec = started.elapsed().as_secs_f64();
    Ok((
        tokens,
        ttft_ms.unwrap_or(total_elapsed_sec * 1000.0),
        total_elapsed_sec,
    ))
}

/// Does this SSE line carry a non-empty content delta?
fn is_token_line(line: &str) -> bool {
    let Some(data) = line.strip_prefix("data:") else {
        return false;
    };
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        return false;
    }
    serde_json::from_str::<serde_json::Value>(data)
        .ok()
        .and_then(|v| {
            v["choices"][0]["delta"]["content"]
                .as_str()
                .map(|c| !c.is_empty())
        })
        .unwrap_or(false)
}

/// Count non-empty content-delta lines in a complete SSE body (≈ tokens).
fn count_token_lines(body: &str) -> u64 {
    body.lines()
        .filter(|l| is_token_line(l))
        .count() as u64
}

/// Full 3-run bench of one model at `base_url`.
pub async fn bench_once(base_url: &str, model: &str) -> KestrelResult<BenchResult> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()?;
    let mut runs: Vec<(u64, f64, f64)> = Vec::new();
    for _ in 0..3 {
        runs.push(stream_once(&client, base_url, model).await?);
    }
    let ttfts: Vec<f64> = runs.iter().map(|(_, t, _)| *t).collect();
    let warm_ttft_ms = {
        let mut sorted = ttfts.clone();
        percentiles(&mut sorted, 50.0)
    };
    let gen_tps_samples: Vec<(u64, f64)> =
        runs.iter().map(|(tokens, _, e)| (*tokens, *e)).collect();
    let gen_tps_mean = compute_gen_tps(&gen_tps_samples);
    let gen_tps_p95 = {
        let mut per_run: Vec<f64> = runs
            .iter()
            .filter_map(|(tokens, _, e)| {
                if *e > 0.0 {
                    Some(*tokens as f64 / e)
                } else {
                    None
                }
            })
            .collect();
        percentiles(&mut per_run, 95.0)
    };
    Ok(BenchResult {
        model: model.to_string(),
        cold_load_sec: None,
        warm_ttft_ms,
        prompt_tps: None,
        gen_tps_mean,
        gen_tps_p95,
        peak_vram_delta_bytes: None,
    })
}

pub fn run() -> KestrelResult<BenchReport> {
    let cfg = Config::load();
    let rt = tokio::runtime::Runtime::new().map_err(|e| KestrelError::Runtime(e.to_string()))?;
    rt.block_on(async {
        // First Ready loaded instance with a live endpoint is the bench target.
        for adapter in registry(&cfg) {
            let scan = match adapter.scan().await {
                Ok(s) => s,
                Err(_) => continue,
            };
            let Some(instance) = scan.loaded.iter().find(|i| {
                i.state == InstanceState::Ready && i.endpoint_url.is_some()
            }) else {
                continue;
            };
            let (endpoint, model) = match (instance.endpoint_url.clone(), instance.model_asset_id.clone()) {
                (Some(e), Some(m)) => (e, m),
                (Some(e), None) => (e, instance.instance_id.clone()),
                _ => continue,
            };
            let mut result = bench_once(&endpoint, &model).await?;
            result.model = model.clone();
            let summary = format!(
                "benched {model} at {endpoint}: warm TTFT {} ms · gen {} tok/s (p95 {})",
                result
                    .warm_ttft_ms
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "n/a".into()),
                result
                    .gen_tps_mean
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "n/a".into()),
                result
                    .gen_tps_p95
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "n/a".into()),
            );
            return Ok(BenchReport {
                summary,
                results: vec![result],
            });
        }
        Ok(BenchReport {
            summary: "no loaded model with a live endpoint to bench (use: kestrel load <model> first)"
                .to_string(),
            results: Vec::new(),
        })
    })
}

// ---------------------------------------------------------------------------
// Baselines (save/load for `bench` regression tracking + `compare`)
// ---------------------------------------------------------------------------

/// Default baseline dir: `~/.config/kestrel/bench/` (next to `config.toml`).
pub fn baselines_dir(_cfg: &Config) -> PathBuf {
    crate::config::Config::path()
        .parent()
        .unwrap_or(std::path::Path::new("."))
        .join("bench")
}

fn sanitize_model_key(model: &str) -> String {
    model
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' })
        .collect()
}

/// Persist one bench result as pretty JSON under `dir/<model-key>.json`.
pub fn save_baseline_in(dir: &std::path::Path, res: &BenchResult) -> KestrelResult<std::path::PathBuf> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!("{}.json", sanitize_model_key(&res.model)));
    std::fs::write(&path, serde_json::to_string_pretty(res)?)?;
    Ok(path)
}

/// Load the saved baseline for `model` (matched by its sanitized key).
/// Missing file → `Ok(None)`; corrupt file → parse error surfaced.
pub fn load_baseline_in(dir: &std::path::Path, model: &str) -> KestrelResult<Option<BenchResult>> {
    let path = dir.join(format!("{}.json", sanitize_model_key(model)));
    if !path.exists() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(path)?;
    Ok(Some(serde_json::from_str(&raw)?))
}

/// Thin wrappers using the default config dir.
pub fn save_baseline(cfg: &Config, res: &BenchResult) -> KestrelResult<std::path::PathBuf> {
    save_baseline_in(&baselines_dir(cfg), res)
}

pub fn load_baseline(cfg: &Config, model: &str) -> KestrelResult<Option<BenchResult>> {
    load_baseline_in(&baselines_dir(cfg), model)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_exact_values() {
        let mut v = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(percentiles(&mut v, 50.0), Some(2.0)); // ceil(2)−1 = 1
        let mut v = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(percentiles(&mut v, 95.0), Some(4.0)); // ceil(3.8)−1 = 3
        let mut v = vec![10.0];
        assert_eq!(percentiles(&mut v, 50.0), Some(10.0));
        assert_eq!(percentiles(&mut v, 95.0), Some(10.0));
        assert_eq!(percentiles(&mut [], 50.0), None);
        // Unsorted input is sorted first.
        let mut v = vec![30.0, 10.0, 20.0];
        assert_eq!(percentiles(&mut v, 50.0), Some(20.0));
    }

    #[test]
    fn gen_tps_sums_tokens_over_elapsed() {
        let samples = vec![(100u64, 10.0f64), (50, 5.0)];
        assert!((compute_gen_tps(&samples).unwrap() - 10.0).abs() < 1e-9);
        assert_eq!(compute_gen_tps(&[]), None);
        // Zero / negative elapsed filtered out.
        assert_eq!(compute_gen_tps(&[(100, 0.0)]), None);
        assert_eq!(compute_gen_tps(&[(100, -1.0)]), None);
    }

    #[test]
    fn token_line_parsing() {
        assert!(is_token_line(
            r#"data: {"choices":[{"delta":{"content":"Hi"}}]}"#
        ));
        assert!(!is_token_line(r#"data: {"choices":[{"delta":{}}]}"#)); // empty content
        assert!(!is_token_line("data: [DONE]"));
        assert!(!is_token_line(": keepalive"));
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\
                    data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\
                    data: [DONE]\n";
        assert_eq!(count_token_lines(body), 2);
    }

    #[test]
    fn baseline_roundtrip_and_sanitize() {
        let dir = tempfile::tempdir().unwrap();
        let res = BenchResult {
            model: "qwen3:14b-q4_K_M".into(),
            warm_ttft_ms: Some(120.5),
            gen_tps_mean: Some(41.8),
            gen_tps_p95: Some(38.9),
            ..Default::default()
        };
        let path = save_baseline_in(dir.path(), &res).unwrap();
        assert!(path.to_string_lossy().ends_with("qwen3_14b-q4_K_M.json"));
        let loaded = load_baseline_in(dir.path(), "qwen3:14b-q4_K_M").unwrap();
        assert!(loaded.is_some());
        assert_eq!(loaded.unwrap().gen_tps_mean, Some(41.8));
        assert!(load_baseline_in(dir.path(), "never-benched").unwrap().is_none());
    }
}
