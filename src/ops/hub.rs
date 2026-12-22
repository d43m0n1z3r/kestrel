//! Hub — browse and search models available from the connected registry
//! (ollama.com's server-rendered directory), plus machine-based suggestions.
//!
//! - `search()`        → `https://ollama.com/search?q=<query>` / `/library`
//! - `model_page()`    → `https://ollama.com/library/<name>`: description,
//!   capability chips, and every tag with size / context / modalities.
//! - `evaluate_suggestions()` → scores catalog tags against this machine
//!   (GPU / CPU / RAM / disk) with (est) tok/s, %VRAM and a composite score.
//!
//! No regex dependency — plain string scanning. All network calls are
//! best-effort with short timeouts; failures degrade to the curated list.

use crate::error::KestrelResult;
use crate::model::HostInfo;
use std::sync::Arc;

const SEARCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(6);
const SEARCH_CACHE_TTL: std::time::Duration = std::time::Duration::from_secs(600);
const TAGS_TTL: std::time::Duration = std::time::Duration::from_secs(600);

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Ollama,
    HuggingFace,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Source::Ollama => "ollama",
            Source::HuggingFace => "hf",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct HubEntry {
    /// Registry name, e.g. `gemma3` (ollama) or `author/repo` (HF).
    pub name: String,
    /// One-line description from the directory page (may be empty).
    pub desc: String,
    pub source: Source,
}

/// One catalog page: (query it answers, entries, fetched from live registry).
#[derive(Debug, Clone, serde::Serialize)]
pub struct HubCatalog {
    pub query: String,
    pub entries: Vec<HubEntry>,
    pub live: bool,
}

/// One tag variant of a model page.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct TagInfo {
    /// Tag without the model name, e.g. `4b`.
    pub tag: String,
    /// Download size in bytes (from the page's `3.4GB` label).
    pub size_bytes: u64,
    /// Native context window parsed from the page (`128K` → 131072).
    pub ctx: Option<u64>,
    /// Modalities text from the page (`Text, Image`).
    pub modalities: String,
}

/// A full model directory page: description, capability chips, tag variants.
#[derive(Debug, Clone, Default)]
pub struct ModelPage {
    pub name: String,
    pub desc: String,
    /// Capability chips shown on the page (`tools`, `vision`, `thinking`…).
    pub caps: Vec<String>,
    pub tags: Vec<TagInfo>,
}

// ---------------------------------------------------------------------------
// Scrapers
// ---------------------------------------------------------------------------

/// Extract `href="/library/<name>"` targets from an HTML page.
fn extract_library_hrefs(html: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut rest = html;
    while let Some(pos) = rest.find("href=\"/library/") {
        rest = &rest[pos + "href=\"/library/".len()..];
        if let Some(end) = rest.find('"') {
            let target = &rest[..end];
            // Model hrefs are bare names (tags carry a ':' — those belong to
            // the per-model page scrape).
            if !target.is_empty()
                && !target.contains(':')
                && !target.contains('/')
                && !out.iter().any(|e| e == target)
            {
                out.push(target.to_string());
            }
            rest = &rest[end..];
        } else {
            break;
        }
    }
    out
}

/// Extract `href="/library/<name>:<tag>"` targets (deduped, order kept).
#[cfg(test)]
fn extract_tag_hrefs(html: &str, name: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut rest = html;
    let prefix = format!("href=\"/library/{name}:");
    while let Some(pos) = rest.find(&prefix) {
        rest = &rest[pos + prefix.len()..];
        if let Some(end) = rest.find('"') {
            let tag = &rest[..end];
            if !tag.is_empty() && !out.iter().any(|t| t == tag) {
                out.push(tag.to_string());
            }
            rest = &rest[end..];
        } else {
            break;
        }
    }
    out
}

/// Search the live directory. Names only — details live on the model page.
/// Search the live directory. Names only — details live on the model page.
pub async fn search(query: &str, source: Source) -> KestrelResult<HubCatalog> {
    match source {
        Source::Ollama => ollama_search(query).await,
        Source::HuggingFace => hf_search(query).await,
    }
}

async fn ollama_search(query: &str) -> KestrelResult<HubCatalog> {
    let q = query.trim();
    let url = if q.is_empty() {
        "https://ollama.com/library".to_string()
    } else {
        format!("https://ollama.com/search?q={}", urlencode(q))
    };
    let client = reqwest::Client::builder()
        .timeout(SEARCH_TIMEOUT)
        .user_agent("kestrel/0.1")
        .build()?;
    let body = client.get(&url).send().await?.text().await?;
    let names = extract_library_hrefs(&body);
    if names.is_empty() {
        return Err(crate::error::KestrelError::Runtime(
            "hub: directory page returned no models".into(),
        ));
    }
    let entries = names
        .into_iter()
        .take(200)
        .map(|name| HubEntry { name, desc: String::new(), source: Source::Ollama })
        .collect();
    Ok(HubCatalog { query: q.to_string(), entries, live: true })
}

/// Hugging Face model search (public API, no key). GGUF-carrying repos only
/// (`filter=gguf`), ranked by downloads. Desc carries popularity.
async fn hf_search(query: &str) -> KestrelResult<HubCatalog> {
    let q = query.trim();
    let mut url = "https://huggingface.co/api/models?filter=gguf&limit=50&sort=downloads&direction=-1".to_string();
    if !q.is_empty() {
        url.push_str(&format!("&search={}", urlencode(q)));
    }
    let client = reqwest::Client::builder()
        .timeout(SEARCH_TIMEOUT)
        .user_agent("kestrel/0.1")
        .build()?;
    let body = client.get(&url).send().await?.text().await?;
    let entries = parse_hf_search(&body)?;
    if entries.is_empty() {
        return Err(crate::error::KestrelError::Runtime(
            "hub: huggingface search returned no models".into(),
        ));
    }
    Ok(HubCatalog { query: q.to_string(), entries, live: true })
}

pub(crate) fn parse_hf_search(body: &str) -> KestrelResult<Vec<HubEntry>> {
    let arr: Vec<serde_json::Value> = serde_json::from_str(body)
        .map_err(|e| crate::error::KestrelError::Runtime(format!("hf search: {e}")))?;
    Ok(arr
        .iter()
        .filter_map(|m| {
            let name = m.get("id")?.as_str()?.to_string();
            let downloads = m.get("downloads").and_then(|d| d.as_u64()).unwrap_or(0);
            let likes = m.get("likes").and_then(|l| l.as_u64()).unwrap_or(0);
            Some(HubEntry {
                name,
                desc: format!("{} dl · {} likes", fmt_count(downloads), fmt_count(likes)),
                source: Source::HuggingFace,
            })
        })
        .collect())
}

/// 1234567 → "1.2M" (compact counts for the HF popularity blurb).
fn fmt_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.0}k", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

/// HF repo file tree → the `.gguf` weights, as tag-like entries with sizes.
/// `ollama pull hf.co/<repo>:<file>` consumes exactly these.
pub async fn hf_files(repo: &str) -> KestrelResult<Vec<TagInfo>> {
    let client = reqwest::Client::builder()
        .timeout(SEARCH_TIMEOUT)
        .user_agent("kestrel/0.1")
        .build()?;
    let url = format!(
        "https://huggingface.co/api/models/{}/tree/main?recursive=true",
        urlencode(repo)
    );
    let body = client.get(&url).send().await?.text().await?;
    parse_hf_tree(&body, repo)
}

pub(crate) fn parse_hf_tree(body: &str, repo: &str) -> KestrelResult<Vec<TagInfo>> {
    let v: serde_json::Value = serde_json::from_str(body)
        .map_err(|e| crate::error::KestrelError::Runtime(format!("hf tree: {e}")))?;
    let arr = match v {
        serde_json::Value::Array(a) => a,
        serde_json::Value::Object(o) => {
            // Diagnose: HF occasionally answers objects (errors/shape changes).
            // 401 "Invalid username or password" is HF's answer for a missing
            // or private repo, not an auth prompt — say so plainly.
            let preview: String = body.chars().take(180).collect();
            let err = o
                .get("error")
                .and_then(|e| e.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| preview);
            if err.contains("Invalid username or password") || err.contains("Access restricted") {
                return Err(crate::error::KestrelError::Runtime(format!(
                    "hf.co/{repo}: repo not found, private, or gated (401)"
                )));
            }
            return Err(crate::error::KestrelError::Runtime(format!(
                "hf tree: unexpected response: {err}"
            )));
        }
        _ => {
            return Err(crate::error::KestrelError::Runtime(
                "hf tree: unexpected response type".into(),
            ))
        }
    };
    let mut out: Vec<TagInfo> = Vec::new();
    for f in &arr {
        let path = f.get("path").and_then(|p| p.as_str()).unwrap_or("");
        if !path.to_lowercase().ends_with(".gguf") {
            continue;
        }
        // Repos split huge models into multi-part files (-00001-of-00003);
        // `ollama pull` needs every part, so treat part N of M as the full
        // size (each part reports its own bytes — summed they overcount, but
        // listing per-part is the honest view).
        let size = f
            .get("lfs")
            .and_then(|l| l.get("size"))
            .and_then(|s| s.as_u64())
            .or_else(|| f.get("size").and_then(|s| s.as_u64()))
            .unwrap_or(0);
        out.push(TagInfo {
            tag: path.to_string(),
            size_bytes: size,
            ctx: None,
            modalities: String::new(),
        });
    }
    let _ = repo;
    Ok(out)
}

/// Parse the size/context/modality row that follows a tag link
/// (`3.4GB · 128K context window · Text, Image · 2 months ago`).
fn parse_size_row(html: &str) -> Option<(u64, Option<u64>, String)> {
    let bytes_idx = html.find('·')?;
    let start = html[..bytes_idx]
        .rfind('>')
        .map(|i| i + 1)
        .unwrap_or(0);
    let seg: String = html[start..].chars().take(120).collect();
    let mut parts = seg.split('·');
    let size_part = parts.next()?.trim();
    let (num, unit) = size_part.split_at(size_part.len().saturating_sub(2));
    let value: f64 = num.trim().parse().ok()?;
    let mult = match unit.trim() {
        "GB" => 1e9,
        "MB" => 1e6,
        "TB" => 1e12,
        _ => return None,
    };
    let size = (value * mult) as u64;
    let ctx_part = parts.next().unwrap_or("").trim();
    let ctx = ctx_part.trim_end_matches("context window").trim().parse_ctx_label();
    let mods = parts.next().unwrap_or("").trim().to_string();
    Some((size, ctx, mods))
}

trait CtxParse {
    fn parse_ctx_label(&self) -> Option<u64>;
}
impl CtxParse for str {
    fn parse_ctx_label(&self) -> Option<u64> {
        let s = self.trim();
        if s.is_empty() {
            return None;
        }
        let (num, unit) = s.split_at(s.len().saturating_sub(1));
        let n: u64 = num.parse().ok()?;
        match unit {
            "K" => Some(n * 1024),
            "M" => Some(n * 1_048_576),
            _ => s.parse().ok(),
        }
    }
}

pub(crate) fn parse_model_page(html: &str, name: &str) -> KestrelResult<ModelPage> {
    let desc = html
        .find("<meta name=\"description\" content=\"")
        .and_then(|i| {
            let rest = &html[i + "<meta name=\"description\" content=\"".len()..];
            rest.find('"').map(|e| rest[..e].to_string())
        })
        .unwrap_or_default();
    let caps = ["tools", "vision", "thinking", "audio", "code", "embedding"]
        .iter()
        .filter(|c| html.contains(&format!(">{c}<")))
        .map(|c| c.to_string())
        .collect();

    let mut tags: Vec<TagInfo> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut rest = html;
    let prefix = format!("href=\"/library/{name}:");
    while let Some(pos) = rest.find(&prefix) {
        rest = &rest[pos + prefix.len()..];
        let Some(end) = rest.find('"') else { break };
        let tag = rest[..end].to_string();
        // The size row follows within ~900 bytes of the tag link.
        let tail: String = rest[end..].chars().take(900).collect();
        rest = &rest[end..];
        if tag.is_empty() || !seen.insert(tag.clone()) {
            continue;
        }
        if let Some((size, ctx, mods)) = parse_size_row(&tail) {
            tags.push(TagInfo { tag, size_bytes: size, ctx, modalities: mods });
        }
    }
    Ok(ModelPage { name: name.to_string(), desc, caps, tags })
}

pub async fn model_page(name: &str) -> KestrelResult<ModelPage> {
    let client = reqwest::Client::builder()
        .timeout(SEARCH_TIMEOUT)
        .user_agent("kestrel/0.1")
        .build()?;
    let url = format!("https://ollama.com/library/{}", urlencode(name));
    let body = client.get(&url).send().await?.text().await?;
    let page = parse_model_page(&body, name)?;
    if page.tags.is_empty() {
        return Err(crate::error::KestrelError::Runtime(format!(
            "hub: no tags found for `{name}`"
        )));
    }
    Ok(page)
}

/// Pages cache (10-min TTL) — auto-fetching on selection change must not
/// re-hit the registry every time the user arrows back to a model.
pub async fn model_page_cached(name: &str) -> KestrelResult<ModelPage> {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static CACHE: Mutex<Option<HashMap<String, (std::time::Instant, ModelPage)>>> =
        Mutex::new(None);
    if let Ok(guard) = CACHE.lock() {
        if let Some((at, page)) = guard.as_ref().and_then(|m| m.get(name)) {
            if at.elapsed() < TAGS_TTL {
                return Ok(page.clone());
            }
        }
    }
    let page = model_page(name).await?;
    if let Ok(mut guard) = CACHE.lock() {
        guard
            .get_or_insert_with(HashMap::new)
            .insert(name.to_string(), (std::time::Instant::now(), page.clone()));
    }
    Ok(page)
}

fn urlencode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '_' | '.' | '~' | ':' | '/' => out.push(c),
            other => out.push_str(&format!("%{:02X}", other as u32)),
        }
    }
    out
}

/// Offline curated fallback (a slice of the directory, good enough to browse
/// and pull from when the network is down). (name, description).
pub const CURATED: &[(&str, &str)] = &[
    ("gemma3", "Google Gemma 3 (1B–27B, multimodal)"),
    ("llama3.2", "Meta Llama 3.2 (1B/3B, multilingual)"),
    ("llama3.1", "Meta Llama 3.1 (8B–405B)"),
    ("qwen3", "Alibaba Qwen 3 (0.6B–235B, thinking)"),
    ("qwen2.5-coder", "Qwen 2.5 code model (0.5B–32B)"),
    ("qwen2.5vl", "Qwen 2.5 vision-language (3B–72B)"),
    ("deepseek-r1", "DeepSeek R1 reasoning models (1.5B–671B)"),
    ("mistral", "Mistral 7B + variants"),
    ("phi4", "Microsoft Phi-4 (14B)"),
    ("phi3", "Microsoft Phi-3 (3.8B/14B)"),
    ("gemma2", "Google Gemma 2 (2B–27B)"),
    ("nomic-embed-text", "Text embedding model (embeddings)"),
    ("mxbai-embed-large", "Large text embedding model"),
    ("codellama", "Meta Code Llama (7B–70B)"),
    ("starcoder2", "BigCode StarCoder2 (3B–15B)"),
    ("command-r", "Cohere Command-R (35B)"),
    ("mixtral", "Mixtral 8x7B MoE"),
    ("tinyllama", "TinyLlama 1.1B"),
    ("smollm2", "SmolLM2 (135M–1.7B)"),
    ("deepseek-coder-v2", "DeepSeek Coder v2 (16B MoE)"),
];

/// Fallback catalog when the live directory is unreachable.
pub fn curated_catalog() -> HubCatalog {
    HubCatalog {
        query: String::new(),
        entries: CURATED
            .iter()
            .map(|(n, d)| HubEntry {
                name: (*n).to_string(),
                desc: (*d).to_string(),
                source: Source::Ollama,
            })
            .collect(),
        live: false,
    }
}

/// HF tree cache (same TTL as pages).
pub async fn hf_files_cached(repo: &str) -> KestrelResult<Vec<TagInfo>> {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static CACHE: Mutex<Option<HashMap<String, (std::time::Instant, Vec<TagInfo>)>>> =
        Mutex::new(None);
    if let Ok(guard) = CACHE.lock() {
        if let Some((at, files)) = guard.as_ref().and_then(|m| m.get(repo)) {
            if at.elapsed() < TAGS_TTL {
                return Ok(files.clone());
            }
        }
    }
    let files = hf_files(repo).await?;
    if let Ok(mut guard) = CACHE.lock() {
        guard
            .get_or_insert_with(HashMap::new)
            .insert(repo.to_string(), (std::time::Instant::now(), files.clone()));
    }
    Ok(files)
}

/// Cached live search: same query within the TTL returns the cached page.
pub async fn search_cached(query: &str, source: Source) -> KestrelResult<HubCatalog> {
    use std::sync::Mutex;
    static CACHE: Mutex<Option<(String, Source, HubCatalog, std::time::Instant)>> = Mutex::new(None);
    let q = query.trim().to_string();
    if let Ok(guard) = CACHE.lock() {
        if let Some((cq, cs, cat, at)) = guard.as_ref() {
            if *cq == q && *cs == source && at.elapsed() < SEARCH_CACHE_TTL {
                return Ok(cat.clone());
            }
        }
    }
    let cat = match search(&q, source).await {
        Ok(c) => c,
        Err(e) => {
            if q.is_empty() && source == Source::Ollama {
                // Only the fallback is usable offline with no query.
                return Ok(curated_catalog());
            }
            return Err(e);
        }
    };
    if let Ok(mut guard) = CACHE.lock() {
        *guard = Some((q, source, cat.clone(), std::time::Instant::now()));
    }
    Ok(cat)
}

// ---------------------------------------------------------------------------
// Machine-based suggestions
// ---------------------------------------------------------------------------

/// Where a candidate tag would run on this machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Fit {
    Gpu,
    Mixed,
    Cpu,
    No,
}

impl Fit {
    pub fn label(self) -> &'static str {
        match self {
            Fit::Gpu => "GPU",
            Fit::Mixed => "MIXED",
            Fit::Cpu => "CPU",
            Fit::No => "NO",
        }
    }
    fn points(self) -> f64 {
        match self {
            Fit::Gpu => 50.0,
            Fit::Mixed => 28.0,
            Fit::Cpu => 12.0,
            Fit::No => 0.0,
        }
    }
}

/// One scored `model:tag` candidate.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Suggestion {
    pub model: String,
    pub size_bytes: u64,
    /// Parameter count guessed from the quantized size (~Q4 bits/weight).
    pub params_est_b: f64,
    pub ctx: Option<u64>,
    pub gpu_tok_s: Option<f64>,
    pub cpu_tok_s: f64,
    /// Weights as a share of total VRAM (0..=100+).
    pub vram_pct: f64,
    pub fit: Fit,
    pub score: f64,
}

/// The saved machine evaluation: what was measured + the ranked suggestions.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SuggestReport {
    pub evaluated_at: chrono::DateTime<chrono::Utc>,
    /// One-line machine summary the evaluation was based on.
    pub machine: String,
    pub items: Vec<Suggestion>,
}

/// Assumed bytes-per-parameter for a typical Q4-class quant (used only to
/// guess parameter counts for remote models — always labeled `est`).
const EST_BYTES_PER_PARAM: f64 = 0.6;

fn classify(size_bytes: u64, host: &HostInfo) -> Fit {
    let vram = host.gpus.iter().map(|g| g.vram_total_bytes).sum::<u64>();
    let compute_buffer: u64 = 600 * 1024 * 1024;
    let disk_ok = {
        let free = host.disk_total_bytes.saturating_sub(host.disk_used_bytes);
        free == 0 || free > size_bytes
    };
    if !disk_ok {
        return Fit::No;
    }
    if vram > 0 && size_bytes + compute_buffer <= vram {
        Fit::Gpu
    } else if size_bytes * 10 <= host.ram_total_bytes * 7 {
        Fit::Mixed
    } else if size_bytes * 10 <= host.ram_total_bytes * 9 {
        Fit::Cpu
    } else {
        Fit::No
    }
}

/// Score one tag against the machine.
fn score_tag(model: &str, tag: &TagInfo, host: &HostInfo) -> Suggestion {
    let params_est_b = tag.size_bytes as f64 / (EST_BYTES_PER_PARAM * 1e9);
    let asset = crate::model::ModelAsset {
        canonical_id: format!("{}:{}", model, tag.tag),
        display_name: format!("{}:{}", model, tag.tag),
        provider_refs: vec![],
        storage_paths: vec![],
        family: None,
        architecture: None,
        param_count_b: Some(params_est_b),
        format: crate::model::ModelFormat::Gguf,
        quantization: None,
        apparent_bytes: tag.size_bytes,
        unique_bytes: tag.size_bytes,
        content_hash: None,
        dedupe_group_id: None,
        context_max: tag.ctx,
        modalities: vec![],
        capabilities: vec![],
        companion_files: vec![],
        license: None,
        integrity_status: crate::model::IntegrityStatus::Ok,
        last_modified: None,
        last_used_at: None,
    };
    let gpu = host.gpus.first();
    let speed = crate::hw::fit::estimate_speed(&asset, gpu);
    let vram_total: u64 = host.gpus.iter().map(|g| g.vram_total_bytes).sum();
    let vram_pct = if vram_total > 0 {
        tag.size_bytes as f64 / vram_total as f64 * 100.0
    } else {
        100.0
    };
    let fit = classify(tag.size_bytes, host);
    let params_score = (params_est_b.min(70.0) / 70.0) * 30.0;
    let speed_score = (speed.gpu_tok_s.unwrap_or(0.0).min(60.0) / 60.0) * 20.0;
    let ctx_score = tag.ctx.map(|c| (c >= 32_768).then_some(5.0).unwrap_or(0.0)).unwrap_or(0.0);
    let score = fit.points() + params_score + speed_score + ctx_score;
    Suggestion {
        model: format!("{}:{}", model, tag.tag),
        size_bytes: tag.size_bytes,
        params_est_b,
        ctx: tag.ctx,
        gpu_tok_s: speed.gpu_tok_s,
        cpu_tok_s: speed.cpu_tok_s,
        vram_pct,
        fit,
        score,
    }
}

/// Resolve a model reference (ollama tag/name, HF-cache repo, canonical id,
/// or display name) into the best matching inventory asset. Exact matches
/// win; case-insensitive contains is the fallback. `None` = nothing found.
pub async fn resolve_by_name(
    cfg: &crate::config::Config,
    model: &str,
) -> KestrelResult<Option<crate::model::ModelAsset>> {
    let needle = model.trim().to_lowercase();
    if needle.is_empty() {
        return Ok(None);
    }
    for adapter in crate::providers::registry(cfg) {
        let Ok(scan) = adapter.scan().await else { continue };
        // Pass 1: exact (tag/local-ref/canonical id/display name).
        for a in &scan.assets {
            if a.display_name.to_lowercase() == needle
                || a.canonical_id.to_lowercase() == needle
                || a
                    .provider_refs
                    .iter()
                    .any(|r| r.local_ref.to_lowercase() == needle)
            {
                return Ok(Some(a.clone()));
            }
        }
        // Pass 2: case-insensitive contains ("phi3" → "phi3:latest").
        for a in &scan.assets {
            if a.display_name.to_lowercase().contains(&needle)
                || a
                    .provider_refs
                    .iter()
                    .any(|r| r.local_ref.to_lowercase().contains(&needle))
            {
                return Ok(Some(a.clone()));
            }
        }
    }
    Ok(None)
}

/// Resolve a **possibly-not-installed** model reference from the Hub
/// catalogs — ollama.com library pages (per-tag size + native ctx) or HF
/// file trees (per-file size) — as a synthetic asset for the fit calculator.
/// This is what lets `kestrel fit llama3.1:8b` score a model that was never
/// pulled.
pub async fn resolve_remote(model: &str) -> KestrelResult<crate::model::ModelAsset> {
    let model = model.trim();
    let miss = |what: String| crate::error::KestrelError::Runtime(what);

    // HF form: hf.co/<repo>[:<file>]
    if let Some(rest) = model.strip_prefix("hf.co/") {
        let (repo, file) = match rest.split_once(':') {
            Some((r, f)) => (r.to_string(), Some(f.to_string())),
            None => (rest.to_string(), None),
        };
        let files = hf_files_cached(&repo).await?;
        let pick = match &file {
            Some(f) => files
                .iter()
                .find(|t| &t.tag == f)
                .ok_or_else(|| miss(format!("hf.co/{repo}: file `{f}` not found")))?,
            None => files
                .iter()
                .max_by_key(|t| t.size_bytes)
                .ok_or_else(|| miss(format!("hf.co/{repo}: no gguf files on the page")))?,
        };
        return Ok(synthetic_asset(&format!("hf.co/{repo}"), pick));
    }

    // Ollama form: name[:tag]
    let (name, tag) = match model.split_once(':') {
        Some((n, t)) => (n.to_string(), Some(t.to_string())),
        None => (model.to_string(), None),
    };
    let page = model_page_cached(&name).await?;
    let ti = match &tag {
        Some(t) => page
            .tags
            .iter()
            .find(|x| x.tag == *t)
            .ok_or_else(|| {
                miss(format!(
                    "hub: tag `{t}` not found for `{name}` (available: {})",
                    page.tags.iter().map(|x| x.tag.as_str()).collect::<Vec<_>>().join(", ")
                ))
            })?,
        None => page
            .tags
            .iter()
            .find(|x| x.tag == "latest")
            .or_else(|| page.tags.first())
            .ok_or_else(|| miss(format!("hub: no tags for `{name}`")))?,
    };
    Ok(synthetic_asset(&name, ti))
}

/// Build a fit-calculator-ready asset from registry metadata alone.
fn synthetic_asset(name: &str, t: &TagInfo) -> crate::model::ModelAsset {
    // ~Q4-class quant: ≈0.6 bytes per parameter (labeled est downstream).
    let params_est_b = t.size_bytes as f64 / 6.0e8;
    crate::model::ModelAsset {
        canonical_id: format!("{}:{}", name, t.tag),
        display_name: format!("{}:{}", name, t.tag),
        provider_refs: vec![],
        storage_paths: vec![],
        family: None,
        architecture: None,
        param_count_b: Some(params_est_b),
        format: crate::model::ModelFormat::Gguf,
        quantization: None,
        apparent_bytes: t.size_bytes,
        unique_bytes: t.size_bytes,
        content_hash: None,
        dedupe_group_id: None,
        context_max: t.ctx,
        modalities: vec![],
        capabilities: vec![],
        companion_files: vec![],
        license: None,
        integrity_status: crate::model::IntegrityStatus::Ok,
        last_modified: None,
        last_used_at: None,
    }
}

/// Evaluate catalog entries against this machine: fetch each model page or
/// HF file tree (cached), score every tag/gguf, keep the best per model,
/// rank. Both ollama and huggingface entries participate.
pub async fn evaluate_suggestions(
    entries: &[HubEntry],
    host: &HostInfo,
    limit_per_source: usize,
) -> KestrelResult<SuggestReport> {
    // Fetch candidate pages/trees concurrently (8 in flight) — the old
    // sequential loop made For You take ~60 s; this lands it in ~8-12 s.
    let host = Arc::new(host.clone());
    let sem = Arc::new(tokio::sync::Semaphore::new(8));
    let mut set: tokio::task::JoinSet<(String, Vec<TagInfo>)> = tokio::task::JoinSet::new();
    let mut ollama_taken = 0usize;
    let mut hf_taken = 0usize;
    for entry in entries {
        let (taken, limit) = match entry.source {
            Source::Ollama => (&mut ollama_taken, limit_per_source),
            Source::HuggingFace => (&mut hf_taken, 40), // deeper reach: top-downloads skew large
        };
        if *taken >= limit {
            continue;
        }
        *taken += 1;
        let name = entry.name.clone();
        let source = entry.source;
        let sem = sem.clone();
        set.spawn(async move {
            let _permit = sem.acquire().await;
            let tags = match source {
                Source::Ollama => match model_page_cached(&name).await {
                    Ok(p) => p.tags,
                    Err(_) => Vec::new(),
                },
                Source::HuggingFace => match hf_files_cached(&name).await {
                    Ok(f) => f,
                    Err(_) => Vec::new(),
                },
            };
            (name, tags)
        });
    }

    // Score every candidate tag/gguf as its fetch lands.
    let mut items: Vec<Suggestion> = Vec::new();
    while let Some(joined) = set.join_next().await {
        let (name, tags) = match joined {
            Ok(t) => t,
            Err(_) => continue,
        };
        for tag in &tags {
            // Skip sub-0.2GB toy variants and HF repo-dump monsters (>80 GB).
            if tag.size_bytes < 200 * 1024 * 1024 || tag.size_bytes > 80_000_000_000 {
                continue;
            }
            let s = score_tag(&name, tag, &host);
            if s.fit != Fit::No {
                items.push(s);
            }
        }
    }

    // Keep the best candidate per model family (ollama tags + HF files alike).
    items.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let mut seen = std::collections::HashSet::new();
    items.retain(|s| {
        seen.insert(s.model.split(':').next().unwrap_or(&s.model).to_string())
    });
    items.truncate(40);
    let machine = if let Some(g) = host.gpus.first() {
        format!(
            "{} · GPU {}/{} GB · RAM {}/{} GB · disk {} GB free",
            host.cpu_model,
            g.vram_used_bytes / 1_000_000_000,
            g.vram_total_bytes / 1_000_000_000,
            host.ram_used_bytes / 1_000_000_000,
            host.ram_total_bytes / 1_000_000_000,
            host.disk_total_bytes.saturating_sub(host.disk_used_bytes) / 1_000_000_000,
        )
    } else {
        format!(
            "{} · RAM {}/{} GB · disk {} GB free",
            host.cpu_model,
            host.ram_used_bytes / 1_000_000_000,
            host.ram_total_bytes / 1_000_000_000,
            host.disk_total_bytes.saturating_sub(host.disk_used_bytes) / 1_000_000_000,
        )
    };
    Ok(SuggestReport {
        evaluated_at: chrono::Utc::now(),
        machine,
        items,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_model_hrefs_without_tags() {
        let html = r#"<li><a href="/library/gemma3">gemma3</a></li>
            <a href="/library/gemma3:4b">4b</a>
            <a href="/library/llama3.2">llama3.2</a>
            <a href="/blog/x">x</a>"#;
        let names = extract_library_hrefs(html);
        assert_eq!(names, vec!["gemma3".to_string(), "llama3.2".to_string()]);
    }

    #[test]
    fn extracts_tag_variants_deduped() {
        let html = r#"<a href="/library/gemma3:latest">latest</a>
            <a href="/library/gemma3:latest">dup</a>
            <a href="/library/gemma3:4b">4b</a>
            <a href="/library/gemma3:12b-it-qat">12b-it-qat</a>"#;
        let tags = extract_tag_hrefs(html, "gemma3");
        assert_eq!(tags, vec!["latest", "4b", "12b-it-qat"]);
    }

    #[test]
    fn parses_model_page_with_sizes_ctx_and_caps() {
        let html = r#"<html><head><meta name="description" content="A test model."></head><body>
            <span>vision</span>
            <a href="/library/gemma3:4b">4b</a>
            <div>3.4GB · 128K context window · Text, Image · 2 months ago</div>
            <a href="/library/gemma3:270m">270m</a>
            <div>292MB · 32K context window · Text · 2 months ago</div>
        </body></html>"#;
        let page = parse_model_page(html, "gemma3").unwrap();
        assert_eq!(page.desc, "A test model.");
        assert!(page.caps.contains(&"vision".to_string()));
        assert_eq!(page.tags.len(), 2);
        let t4 = page.tags.iter().find(|t| t.tag == "4b").unwrap();
        assert_eq!(t4.size_bytes, 3_400_000_000);
        assert_eq!(t4.ctx, Some(131_072));
        assert_eq!(t4.modalities, "Text, Image");
        let t270 = page.tags.iter().find(|t| t.tag == "270m").unwrap();
        assert_eq!(t270.size_bytes, 292_000_000);
        assert_eq!(t270.ctx, Some(32_768));
    }

    #[test]
    fn urlencodes_query_but_keeps_colon() {
        assert_eq!(urlencode("code llama"), "code%20llama");
        assert_eq!(urlencode("gemma3:12b"), "gemma3:12b");
        assert_eq!(urlencode("a&b/c"), "a%26b/c");
    }

    #[test]
    fn curated_has_well_known_entries() {
        let cat = curated_catalog();
        assert!(cat.entries.iter().any(|e| e.name == "gemma3"));
        assert!(!cat.live);
    }

    fn host(vram: u64, ram: u64, disk_free: u64) -> HostInfo {
        HostInfo {
            os: "linux".into(),
            gpus: vec![crate::model::Gpu {
                index: 0,
                name: "Test GPU".into(),
                vram_used_bytes: 0,
                vram_total_bytes: vram,
                temperature_c: None,
                power_watts: None,
            }],
            ram_used_bytes: 0,
            ram_total_bytes: ram,
            disk_used_bytes: 0,
            disk_total_bytes: disk_free + 1_000_000_000,
            ..Default::default()
        }
    }

    #[test]
    fn scoring_prefers_full_gpu_fit_and_speed() {
        let h = host(8_000_000_000, 16_000_000_000, 100_000_000_000);
        let small = score_tag("m", &TagInfo {
            tag: "2b".into(),
            size_bytes: 1_600_000_000,
            ctx: Some(32_768),
            modalities: "Text".into(),
        }, &h);
        let medium = score_tag("m", &TagInfo {
            tag: "13b".into(),
            size_bytes: 10_000_000_000,
            ctx: Some(32_768),
            modalities: "Text".into(),
        }, &h);
        let huge = score_tag("m", &TagInfo {
            tag: "70b".into(),
            size_bytes: 40_000_000_000,
            ctx: Some(32_768),
            modalities: "Text".into(),
        }, &h);
        assert_eq!(small.fit, Fit::Gpu);
        assert!(small.vram_pct < 100.0);
        assert_eq!(medium.fit, Fit::Mixed, "10 GB on 8 GB VRAM / 16 GB RAM");
        assert_eq!(huge.fit, Fit::No, "40 GB cannot fit 16 GB RAM");
        assert!(small.score > medium.score && medium.score > huge.score);
    }

    #[test]
    fn no_fit_when_disk_cannot_hold_the_model() {
        let h = host(8_000_000_000, 16_000_000_000, 1_000_000_000);
        let s = score_tag("m", &TagInfo {
            tag: "27b".into(),
            size_bytes: 17_000_000_000,
            ctx: Some(32_768),
            modalities: "Text".into(),
        }, &h);
        assert_eq!(s.fit, Fit::No);
    }
}
