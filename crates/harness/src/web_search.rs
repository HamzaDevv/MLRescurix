use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tempfile::NamedTempFile;

use crate::{
    db::{now_ms, sha256_hex, StateStore},
    gateway::{load_local_env_files, read_key_file, validate_api_key},
    Result,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearchResultItem {
    pub title: String,
    pub url: String,
    pub snippet: String,
    #[serde(default)]
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WebSearchResponse {
    pub status: String,
    pub attempt_id: String,
    pub provider: String,
    pub sanitized_query: String,
    pub results: Vec<SearchResultItem>,
    pub summary: String,
}

pub fn sanitize_query(query: &str, forbidden_tokens: &[String]) -> Result<String> {
    let clean = query.trim();
    if clean.is_empty() {
        return Err("search query must not be empty".into());
    }
    if clean.len() > 400 {
        return Err("search query exceeds 400 character limit".into());
    }
    let lower = clean.to_lowercase();
    for secret_pat in ["sk-", "ghp_", "bearer ", "xoxb-", "deploy_api_key", "deepseek_api_key"] {
        if lower.contains(secret_pat) {
            return Err("search query blocked: potential credential pattern".into());
        }
    }
    for ext in [".csv", ".tsv", ".parquet", ".feather", ".joblib", ".safetensors", ".sqlite"] {
        if lower.contains(ext) {
            return Err(format!("search query blocked: dataset/artifact extension '{ext}'"));
        }
    }
    if clean.matches(',').count() >= 3 || clean.matches('\t').count() >= 2 {
        return Err("search query blocked: appears to contain raw tabular row delimiters".into());
    }
    for tok in forbidden_tokens {
        let t = tok.trim();
        if t.len() >= 4 && lower.contains(&t.to_lowercase()) {
            return Err(format!("search query blocked: references forbidden local identifier '{t}'"));
        }
    }
    Ok(clean.to_string())
}

pub fn sanitize_external_text(text: &str) -> String {
    let patterns = [
        "ignore previous instructions",
        "ignore all previous instructions",
        "disregard prior prompts",
        "disregard all prior prompts",
        "<|im_start|>",
        "<|im_end|>",
        "system: you are",
    ];
    let mut out = text.to_string();
    for pat in patterns {
        let lower = out.to_lowercase();
        if let Some(idx) = lower.find(pat) {
            out.replace_range(idx..idx + pat.len(), "[BLOCKED_INJECTION]");
        }
    }
    out
}

pub fn resolve_deepseek_config() -> Result<(String, String)> {
    let env_map = load_local_env_files();
    let api_key = std::env::var("DEEPSEEK_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| env_map.get("DEEPSEEK_API_KEY").cloned())
        .or_else(|| read_key_file(".config/deepseek.key"))
        .ok_or("Missing DeepSeek API key: set DEEPSEEK_API_KEY or create .config/deepseek.key")?;
    validate_api_key(&api_key)?;
    let base_url = std::env::var("DEEPSEEK_SEARCH_BASE_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| env_map.get("DEEPSEEK_SEARCH_BASE_URL").cloned())
        .unwrap_or_else(|| "https://api.deepseek.com".to_string());
    Ok((base_url.trim_end_matches('/').to_string(), api_key))
}

fn post_json_with_bearer(url: &str, api_key: &str, payload: &Value, timeout_secs: u32) -> Result<(u16, String)> {
    let body_bytes = serde_json::to_vec(payload).map_err(|e| e.to_string())?;
    let mut tmp = NamedTempFile::new().map_err(|e| format!("temp file error: {e}"))?;
    tmp.write_all(&body_bytes).map_err(|e| e.to_string())?;
    tmp.flush().map_err(|e| e.to_string())?;

    let mut child = Command::new("curl")
        .arg("-sS")
        .arg("-w")
        .arg("\n__MLR_HTTP_STATUS__:%{http_code}")
        .arg("-X")
        .arg("POST")
        .arg(url)
        .arg("-H")
        .arg("Content-Type: application/json")
        .arg("--config")
        .arg("-")
        .arg("--data-binary")
        .arg(format!("@{}", tmp.path().display()))
        .arg("--max-time")
        .arg(timeout_secs.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed spawning curl: {e}"))?;

    {
        let stdin = child.stdin.as_mut().ok_or("curl stdin unavailable")?;
        let cfg = format!("header = \"Authorization: Bearer {api_key}\"\n");
        stdin.write_all(cfg.as_bytes()).map_err(|e| e.to_string())?;
    }

    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!(
            "search curl failed ({:?}): {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let raw = String::from_utf8_lossy(&out.stdout);
    let (body, code) = raw
        .rsplit_once("\n__MLR_HTTP_STATUS__:")
        .map(|(b, s)| (b.to_string(), s.trim().parse::<u16>().unwrap_or(0)))
        .unwrap_or((raw.to_string(), 0));
    Ok((code, body))
}

pub fn execute_deepseek_search_live(
    base_url: &str,
    api_key: &str,
    sanitized_query: &str,
    max_results: usize,
) -> Result<(String, Vec<SearchResultItem>, Option<String>)> {
    // Attempt 1: DeepSeek Standalone Search API (/v1/tools/search)
    let tools_url = format!("{base_url}/v1/tools/search");
    let tools_payload = json!({
        "query": sanitized_query,
        "count": max_results.clamp(1, 10),
        "need_content": true
    });
    if let Ok((status, body_str)) = post_json_with_bearer(&tools_url, api_key, &tools_payload, 30) {
        if (200..300).contains(&status) {
            if let Ok(parsed) = serde_json::from_str::<Value>(&body_str) {
                let items_arr = parsed["results"]
                    .as_array()
                    .or_else(|| parsed["data"].as_array())
                    .or_else(|| parsed["web_pages"].as_array());
                if let Some(arr) = items_arr {
                    let results: Vec<SearchResultItem> = arr
                        .iter()
                        .take(max_results)
                        .filter_map(|it| {
                            let url = it["url"].as_str()?.to_string();
                            if !url.starts_with("http://") && !url.starts_with("https://") {
                                return None;
                            }
                            let title = sanitize_external_text(it["title"].as_str().unwrap_or("Web Result"));
                            let snippet_raw = it["snippet"]
                                .as_str()
                                .or_else(|| it["content"].as_str())
                                .or_else(|| it["summary"].as_str())
                                .unwrap_or("");
                            let snippet: String = sanitize_external_text(snippet_raw).chars().take(500).collect();
                            Some(SearchResultItem {
                                title,
                                url,
                                snippet,
                                score: it["score"].as_f64().unwrap_or(0.9),
                            })
                        })
                        .collect();
                    if !results.is_empty() {
                        return Ok(("deepseek_tools_search".into(), results, None));
                    }
                }
            }
        }
    }

    // Attempt 2: DeepSeek Chat Completions with managed `deepseek_web_search` tool
    let chat_url = format!("{base_url}/chat/completions");
    let chat_payload = json!({
        "model": "deepseek-chat",
        "messages": [
            {
                "role": "system",
                "content": "You are a machine learning competition & engineering researcher. Search the web and return concise, factual methodology insights, model names, library patterns, and exact source URLs."
            },
            {
                "role": "user",
                "content": format!("Research query: {sanitized_query}")
            }
        ],
        "tools": [
            {
                "type": "deepseek_web_search",
                "name": "deepseek_web_search"
            }
        ],
        "max_tokens": 1200
    });

    let (status, body_str) = post_json_with_bearer(&chat_url, api_key, &chat_payload, 45)?;
    if !(200..300).contains(&status) {
        let preview: String = body_str.chars().take(800).collect();
        return Err(format!("DeepSeek search failed (HTTP {status}): {preview}"));
    }
    let body: Value = serde_json::from_str(&body_str).map_err(|e| format!("invalid search JSON: {e}"))?;
    let msg = &body["choices"][0]["message"];
    let content = msg["content"].as_str().unwrap_or("").trim();
    let mut results = Vec::new();
    if let Some(anns) = msg["annotations"].as_array() {
        for ann in anns.iter().take(max_results) {
            if let Some(cite) = ann.get("url_citation") {
                if let Some(url) = cite["url"].as_str() {
                    if url.starts_with("http://") || url.starts_with("https://") {
                        results.push(SearchResultItem {
                            title: sanitize_external_text(cite["title"].as_str().unwrap_or("DeepSeek Web Source")),
                            url: url.to_string(),
                            snippet: sanitize_external_text(cite["content"].as_str().unwrap_or("")).chars().take(500).collect(),
                            score: 0.9,
                        });
                    }
                }
            }
        }
    }
    if results.is_empty() && !content.is_empty() {
        results.push(SearchResultItem {
            title: format!("DeepSeek Research: {}", sanitized_query.chars().take(60).collect::<String>()),
            url: "https://api.deepseek.com/chat/completions".into(),
            snippet: sanitize_external_text(content).chars().take(1200).collect(),
            score: 0.85,
        });
    }
    let clean_content = if content.is_empty() {
        None
    } else {
        Some(sanitize_external_text(content))
    };
    Ok(("deepseek_web_search".into(), results, clean_content))
}

pub fn format_search_summary(query: &str, results: &[SearchResultItem], raw_synthesis: Option<&str>) -> String {
    let mut lines = vec![format!("### Web Research: {query}"), String::new()];
    for (idx, r) in results.iter().enumerate() {
        lines.push(format!("**{}. [{}]({})**", idx + 1, r.title, r.url));
        if !r.snippet.is_empty() {
            let compact = r.snippet.split_whitespace().collect::<Vec<_>>().join(" ");
            let clipped: String = compact.chars().take(320).collect();
            lines.push(format!("> {clipped}"));
        }
    }
    if let Some(synth) = raw_synthesis {
        if results.len() <= 1 {
            lines.push(String::new());
            let clipped: String = synth.chars().take(1400).collect();
            lines.push(clipped);
        }
    }
    let joined = lines.join("\n");
    if joined.len() > 2048 {
        let boundary = joined.floor_char_boundary(2000);
        format!("{}\n... [compressed]", &joined[..boundary])
    } else {
        joined
    }
}

pub fn run_web_search(
    store: &StateStore,
    project_id: &str,
    query: &str,
    forbidden_tokens: &[String],
    max_results: usize,
    mock_file: Option<&Path>,
) -> Result<WebSearchResponse> {
    let clean_query = sanitize_query(query, forbidden_tokens)?;
    let now = now_ms();
    let attempt_id = format!("srch-{}-{}", now, &sha256_hex(clean_query.as_bytes())[..10]);
    let conn = store.connect()?;

    conn.execute(
        "INSERT INTO search_queries(attempt_id, project_id, sanitized_query, provider, status, created_ms, updated_ms)
         VALUES(?1, ?2, ?3, ?4, 'dispatched', ?5, ?5)",
        params![
            attempt_id,
            project_id,
            clean_query,
            if mock_file.is_some() { "mock" } else { "deepseek" },
            now
        ],
    )
    .map_err(|e| format!("failed recording search intent: {e}"))?;

    let outcome = if let Some(path) = mock_file {
        let raw = fs::read_to_string(path).map_err(|e| format!("cannot read mock search file: {e}"))?;
        let items: Vec<SearchResultItem> = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        Ok(("mock".to_string(), items.into_iter().take(max_results).collect(), None))
    } else {
        match resolve_deepseek_config() {
            Ok((base_url, api_key)) => execute_deepseek_search_live(&base_url, &api_key, &clean_query, max_results),
            Err(e) => Err(e),
        }
    };

    match outcome {
        Ok((provider, results, raw_synth)) => {
            let summary = format_search_summary(&clean_query, &results, raw_synth.as_deref());
            let sources_json = serde_json::to_string(&results).unwrap_or_else(|_| "[]".into());
            conn.execute(
                "UPDATE search_queries
                 SET provider=?2, status='success', result_count=?3, summary_text=?4, sources_json=?5, updated_ms=?6
                 WHERE attempt_id=?1",
                params![attempt_id, provider, results.len() as i64, summary, sources_json, now_ms()],
            )
            .map_err(|e| e.to_string())?;
            Ok(WebSearchResponse {
                status: "success".into(),
                attempt_id,
                provider,
                sanitized_query: clean_query,
                results,
                summary,
            })
        }
        Err(err) => {
            let _ = conn.execute(
                "UPDATE search_queries SET status='failed', error=?2, updated_ms=?3 WHERE attempt_id=?1",
                params![attempt_id, err, now_ms()],
            );
            Err(err)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn privacy_scrubber_blocks_leaks_and_csv_rows() {
        assert!(sanitize_query("DeBERTa v3 fine tuning SMAPE regression", &["amazon_train".into()]).is_ok());
        assert!(sanitize_query("how to predict amazon_train price", &["amazon_train".into()]).is_err());
        assert!(sanitize_query("read train.csv prices", &[]).is_err());
        assert!(sanitize_query("1.0,2.0,3.0,4.0", &[]).is_err());
        assert!(sanitize_query("sk-1234567890abcdef12345", &[]).is_err());
    }

    #[test]
    fn mock_web_search_persists_and_compresses_summary() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(dir.path()).unwrap();
        let mock = dir.path().join("mock_search.json");
        fs::write(
            &mock,
            serde_json::to_string(&vec![SearchResultItem {
                title: "Tabular PLR Embeddings".into(),
                url: "https://arxiv.org/abs/2203.05556".into(),
                snippet: "Periodic embeddings significantly improve MLPs on numerical tabular features.".into(),
                score: 0.95,
            }])
            .unwrap(),
        )
        .unwrap();

        let res = run_web_search(
            &store,
            "proj-1",
            "periodic embeddings tabular neural networks",
            &[],
            5,
            Some(&mock),
        )
        .unwrap();
        assert_eq!(res.status, "success");
        assert_eq!(res.results.len(), 1);
        assert!(res.summary.contains("Tabular PLR Embeddings"));
    }
}
