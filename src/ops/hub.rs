//! Hub — browse and search models available from the connected registry
//! (ollama.com's server-rendered directory). Two scrapers + an offline
//! curated fallback:
//!
//! - `search()` → `https://ollama.com/search?q=<query>` (model name + blurb)
//! - `tags()`   → `https://ollama.com/library/<name>` (every `name:tag` href)
//!
//! No regex dependency — plain href scanning. All network calls are
//! best-effort with short timeouts; failures degrade to the curated list.

use crate::error::KestrelResult;

const SEARCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(6);
const SEARCH_CACHE_TTL: std::time::Duration = std::time::Duration::from_secs(600);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubEntry {
    /// Registry name, e.g. `gemma3` (no tag).
    pub name: String,
    /// One-line description from the directory page (may be empty).
    pub desc: String,
}

/// One catalog page: (query it answers, entries, fetched from live registry).
#[derive(Debug, Clone)]
pub struct HubCatalog {
    pub query: String,
    pub entries: Vec<HubEntry>,
    pub live: bool,
}

/// Extract `href="/library/<name>"` targets from an HTML page.
fn extract_library_hrefs(html: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut rest = html;
    while let Some(pos) = rest.find("href=\"/library/") {
        rest = &rest[pos + "href=\"/library/".len()..];
        if let Some(end) = rest.find('"') {
            let target = &rest[..end];
            // Model hrefs are bare names (tags carry a ':' — those belong to
            // the per-model tag scrape).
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

/// Search the live directory. Names only — descriptions come from the same
/// page's link text when present (best-effort, empty allowed).
pub async fn search(query: &str) -> KestrelResult<HubCatalog> {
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
        .map(|name| HubEntry { name, desc: String::new() })
        .collect();
    Ok(HubCatalog { query: q.to_string(), entries, live: true })
}

/// Fetch the tag list for one model (e.g. `gemma3` → [latest, 1b, 4b, …]).
pub async fn tags(name: &str) -> KestrelResult<Vec<String>> {
    let client = reqwest::Client::builder()
        .timeout(SEARCH_TIMEOUT)
        .user_agent("kestrel/0.1")
        .build()?;
    let url = format!("https://ollama.com/library/{}", urlencode(name));
    let body = client.get(&url).send().await?.text().await?;
    let tags = extract_tag_hrefs(&body, name);
    if tags.is_empty() {
        return Err(crate::error::KestrelError::Runtime(format!(
            "hub: no tags found for `{name}`"
        )));
    }
    Ok(tags)
}

/// Tags cache (10-min TTL) — auto-fetching on selection change must not
/// re-hit the registry every time the user arrows back to a model.
const TAGS_TTL: std::time::Duration = std::time::Duration::from_secs(600);

pub async fn tags_cached(name: &str) -> KestrelResult<Vec<String>> {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static CACHE: Mutex<Option<HashMap<String, (std::time::Instant, Vec<String>)>>> =
        Mutex::new(None);
    if let Ok(guard) = CACHE.lock() {
        if let Some((at, tags)) = guard.as_ref().and_then(|m| m.get(name)) {
            if at.elapsed() < TAGS_TTL {
                return Ok(tags.clone());
            }
        }
    }
    let tags = tags(name).await?;
    if let Ok(mut guard) = CACHE.lock() {
        guard
            .get_or_insert_with(HashMap::new)
            .insert(name.to_string(), (std::time::Instant::now(), tags.clone()));
    }
    Ok(tags)
}

fn urlencode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '_' | '.' | '~' | ':' => out.push(c),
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
            .map(|(n, d)| HubEntry { name: (*n).to_string(), desc: (*d).to_string() })
            .collect(),
        live: false,
    }
}

/// Cached live search: same query within the TTL returns the cached page.
pub async fn search_cached(query: &str) -> KestrelResult<HubCatalog> {
    use std::sync::Mutex;
    static CACHE: Mutex<Option<(String, HubCatalog, std::time::Instant)>> = Mutex::new(None);
    let q = query.trim().to_string();
    if let Ok(guard) = CACHE.lock() {
        if let Some((cq, cat, at)) = guard.as_ref() {
            if *cq == q && at.elapsed() < SEARCH_CACHE_TTL {
                return Ok(cat.clone());
            }
        }
    }
    let cat = match search(&q).await {
        Ok(c) => c,
        Err(e) => {
            if q.is_empty() {
                // Only the fallback is usable offline with no query.
                return Ok(curated_catalog());
            }
            return Err(e);
        }
    };
    if let Ok(mut guard) = CACHE.lock() {
        *guard = Some((q, cat.clone(), std::time::Instant::now()));
    }
    Ok(cat)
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
    fn urlencodes_query_but_keeps_colon() {
        assert_eq!(urlencode("code llama"), "code%20llama");
        assert_eq!(urlencode("gemma3:12b"), "gemma3:12b");
        assert_eq!(urlencode("a&b/c"), "a%26b%2Fc");
    }

    #[test]
    fn curated_has_well_known_entries() {
        let cat = curated_catalog();
        assert!(cat.entries.iter().any(|e| e.name == "gemma3"));
        assert!(!cat.live);
    }
}
