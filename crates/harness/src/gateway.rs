use std::{
    collections::HashMap,
    fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tempfile::NamedTempFile;

use crate::{
    db::{now_ms, sha256_hex, StateStore},
    Result,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolFunction {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: ToolFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct TokenUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(default)]
    pub cached_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDefinition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatResponse {
    pub id: String,
    pub model: String,
    pub provider: String,
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub truncated: bool,
    pub usage: TokenUsage,
    pub latency_ms: u64,
    #[serde(default)]
    pub replayed: bool,
    #[serde(default)]
    pub request_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub provider: String,
    pub base_url: String,
    pub model: String,
    pub requests_per_second: f64,
    pub api_key: String,
    pub access_key_id: Option<String>,
    pub send_access_key_header: bool,
    pub timeout_seconds: u32,
}

impl ProviderConfig {
    pub fn endpoint_url(&self) -> String {
        normalize_chat_endpoint(&self.base_url)
    }

    pub fn from_env_and_files(
        provider_override: Option<String>,
        base_url_override: Option<String>,
        model_override: Option<String>,
        api_key_override: Option<String>,
        rps_override: Option<f64>,
    ) -> Result<Self> {
        let env_map = load_local_env_files();
        let get_var = |key: &str| -> Option<String> {
            std::env::var(key)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .or_else(|| env_map.get(key).cloned().filter(|s| !s.is_empty()))
        };

        let provider = provider_override
            .or_else(|| get_var("M2_PROVIDER"))
            .unwrap_or_else(|| "deploy".to_string())
            .to_lowercase();

        let (default_base, default_model, default_key_var) = match provider.as_str() {
            "deploy" => (
                "https://api-cdn.deploy.com/api/v1",
                "deepseek-ai/deepseek-v4.1-flash-1017",
                "DEPLOY_API_KEY",
            ),
            "deepseek" => ("https://api.deepseek.com", "deepseek-chat", "DEEPSEEK_API_KEY"),
            "openrouter" => (
                "https://openrouter.ai/api/v1",
                "deepseek/deepseek-v4.1-flash-1017",
                "OPENROUTER_API_KEY",
            ),
            _ => (
                "https://api-cdn.deploy.com/api/v1",
                "deepseek-ai/deepseek-v4.1-flash-1017",
                "DEPLOY_API_KEY",
            ),
        };

        let base_url = base_url_override
            .or_else(|| get_var("M2_BASE_URL"))
            .unwrap_or_else(|| default_base.to_string());

        let model = model_override
            .or_else(|| get_var("M2_MODEL_NAME"))
            .unwrap_or_else(|| default_model.to_string());

        let rps = rps_override
            .or_else(|| get_var("M2_REQUESTS_PER_SECOND").and_then(|v| v.parse::<f64>().ok()))
            .unwrap_or(5.0)
            .clamp(0.1, 100.0);

        let api_key = api_key_override
            .or_else(|| get_var(default_key_var))
            .or_else(|| match provider.as_str() {
                "deepseek" => read_key_file(".config/deepseek.key"),
                "openrouter" => read_key_file(".config/openrouter.key"),
                _ => None,
            })
            .ok_or_else(|| {
                format!(
                    "Missing API key for provider '{provider}': set {default_key_var} in environment or .config/deploy.env"
                )
            })?;

        validate_api_key(&api_key)?;

        let access_key_id = get_var("DEPLOY_ACCESS_KEY_ID");
        let send_access_key_header = get_var("DEPLOY_SEND_ACCESS_KEY_HEADER")
            .is_some_and(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes"));

        Ok(Self {
            provider,
            base_url,
            model,
            requests_per_second: rps,
            api_key,
            access_key_id,
            send_access_key_header,
            timeout_seconds: 90,
        })
    }
}

pub fn normalize_chat_endpoint(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    if trimmed.is_empty() || trimmed.starts_with("fixture://") {
        return trimmed.to_string();
    }
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/chat/completions")
    }
}

pub fn validate_api_key(key: &str) -> Result<()> {
    if key.is_empty() {
        return Err("API key must not be empty".into());
    }
    // Accept standard tokens and base64 keys (which include '=', '+', '/') while rejecting
    // control characters, whitespace, quotes, and backslashes that break curl stdin config.
    let valid = key
        .bytes()
        .all(|b| b.is_ascii_graphic() && b != b'"' && b != b'\\');
    if !valid {
        return Err("API key contains forbidden whitespace, quotes, or control characters".into());
    }
    Ok(())
}

pub fn read_key_file(rel_path: &str) -> Option<String> {
    let mut candidates = vec![Path::new(rel_path).to_path_buf()];
    if let Ok(home) = std::env::var("HOME") {
        let fname = Path::new(rel_path).file_name()?;
        candidates.push(Path::new(&home).join(".config/mlrescurix").join(fname));
    }
    for path in candidates {
        if let Ok(content) = fs::read_to_string(&path) {
            let trimmed = content.trim().to_string();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    None
}

pub fn load_local_env_files() -> HashMap<String, String> {
    let mut map = HashMap::new();
    for candidate in [".config/deploy.env", ".env"] {
        if let Ok(raw) = fs::read_to_string(candidate) {
            for line in raw.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if let Some((k, v)) = trimmed.split_once('=') {
                    let key = k.trim();
                    let val = v.trim().trim_matches('"').trim_matches('\'');
                    if !key.is_empty() && !val.is_empty() {
                        map.entry(key.to_string()).or_insert_with(|| val.to_string());
                    }
                }
            }
        }
    }
    map
}

pub struct OutboundFilter;

fn is_raw_tabular_row(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('{')
        || trimmed.starts_with('}')
        || trimmed.starts_with('[')
        || trimmed.starts_with(']')
        || trimmed.starts_with('#')
        || trimmed.starts_with("- ")
        || trimmed.starts_with("* ")
        || trimmed.ends_with('.')
        || trimmed.ends_with(':')
    {
        return false;
    }
    let commas = trimmed.matches(',').count();
    let comma_spaces = trimmed.matches(", ").count();
    let tabs = trimmed.matches('\t').count();
    let pipes = trimmed.matches('|').count();
    (commas >= 3 && comma_spaces == 0) || tabs >= 2 || (pipes >= 3 && !trimmed.contains("||"))
}

impl OutboundFilter {
    pub fn sanitize_content(text: &str, secret_values: &[&str]) -> String {
        let mut scrubbed = text.to_string();
        for secret in secret_values {
            if secret.len() >= 8 && scrubbed.contains(secret) {
                scrubbed = scrubbed.replace(secret, "[REDACTED_SECRET]");
            }
        }

        // Redact raw JSON record arrays (> 5 objects with >= 2 fields)
        if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&scrubbed) {
            if items.len() > 5 && items.iter().all(|v| v.is_object()) {
                let sample_cols = items[0].as_object().map(|o| o.len()).unwrap_or(0);
                if sample_cols >= 2 {
                    let keys: Vec<String> = items[0]
                        .as_object()
                        .map(|o| o.keys().cloned().collect())
                        .unwrap_or_default();
                    return json!({
                        "schema_columns": keys,
                        "redacted_record_count": items.len(),
                        "notice": "[REDACTED_RAW_RECORDS: raw tabular records stripped by OutboundFilter]"
                    })
                    .to_string();
                }
            }
        }

        // Redact runs of > 5 consecutive raw CSV/TSV/pipe lines
        let mut out_lines: Vec<String> = Vec::new();
        let mut raw_run: Vec<String> = Vec::new();
        let flush_run = |out: &mut Vec<String>, run: &mut Vec<String>| {
            if run.len() > 5 {
                out.push(run[0].clone());
                out.push(format!(
                    "[REDACTED_RAW_ROWS: {} consecutive raw tabular lines omitted]",
                    run.len() - 1
                ));
            } else {
                out.extend(run.drain(..));
            }
            run.clear();
        };

        for line in scrubbed.lines() {
            if is_raw_tabular_row(line) {
                raw_run.push(line.to_string());
            } else {
                if !raw_run.is_empty() {
                    flush_run(&mut out_lines, &mut raw_run);
                }
                out_lines.push(line.to_string());
            }
        }
        if !raw_run.is_empty() {
            flush_run(&mut out_lines, &mut raw_run);
        }

        let joined = out_lines.join("\n");
        const MAX_MSG_BYTES: usize = 65_536;
        if joined.len() > MAX_MSG_BYTES {
            let boundary = joined.floor_char_boundary(MAX_MSG_BYTES);
            format!("{}\n... [TRUNCATED_BY_OUTBOUND_FILTER]", &joined[..boundary])
        } else {
            joined
        }
    }

    pub fn sanitize_request(req: &ChatRequest, secret_values: &[&str]) -> ChatRequest {
        let mut clean = req.clone();
        for msg in &mut clean.messages {
            if let Some(c) = &msg.content {
                msg.content = Some(Self::sanitize_content(c, secret_values));
            }
            if let Some(calls) = &mut msg.tool_calls {
                for call in calls {
                    call.function.arguments =
                        Self::sanitize_content(&call.function.arguments, secret_values);
                }
            }
        }
        clean
    }
}

/// Sliding-window rate limiter persisted in SQLite so parallel workers respect M2_REQUESTS_PER_SECOND.
pub fn acquire_rate_limit_slot(conn: &Connection, provider_key: &str, max_rps: f64) -> Result<()> {
    let window_ms: i64 = 1000;
    let max_in_window = (max_rps.ceil() as i64).max(1);
    loop {
        let now = now_ms();
        let window_start = now - window_ms;
        conn.execute_batch("BEGIN IMMEDIATE")
            .map_err(|e| format!("rate limit begin failed: {e}"))?;
        let res: Result<Option<i64>> = (|| {
            conn.execute(
                "DELETE FROM rate_limit_events WHERE provider_key=?1 AND timestamp_ms < ?2",
                params![provider_key, now - 10_000],
            )
            .map_err(|e| e.to_string())?;
            let count: i64 = conn
                .query_row(
                    "SELECT count(*) FROM rate_limit_events WHERE provider_key=?1 AND timestamp_ms >= ?2",
                    params![provider_key, window_start],
                    |r| r.get(0),
                )
                .map_err(|e| e.to_string())?;
            if count < max_in_window {
                conn.execute(
                    "INSERT INTO rate_limit_events(provider_key, timestamp_ms) VALUES(?1, ?2)",
                    params![provider_key, now],
                )
                .map_err(|e| e.to_string())?;
                Ok(None)
            } else {
                let oldest: i64 = conn
                    .query_row(
                        "SELECT min(timestamp_ms) FROM rate_limit_events WHERE provider_key=?1 AND timestamp_ms >= ?2",
                        params![provider_key, window_start],
                        |r| r.get(0),
                    )
                    .map_err(|e| e.to_string())?;
                let wait_ms = ((oldest + window_ms + 10) - now).max(10);
                Ok(Some(wait_ms))
            }
        })();
        match res {
            Ok(None) => {
                conn.execute_batch("COMMIT")
                    .map_err(|e| format!("rate limit commit failed: {e}"))?;
                return Ok(());
            }
            Ok(Some(wait_ms)) => {
                let _ = conn.execute_batch("ROLLBACK");
                thread::sleep(Duration::from_millis(wait_ms as u64));
            }
            Err(e) => {
                let _ = conn.execute_batch("ROLLBACK");
                return Err(e);
            }
        }
    }
}

pub trait ProviderTransport: Send + Sync {
    fn provider_name(&self) -> &str;
    fn requests_per_second(&self) -> f64 {
        5.0
    }
    fn secret_values(&self) -> Vec<String> {
        Vec::new()
    }
    fn send_chat(&self, request: &ChatRequest) -> Result<ChatResponse>;
}

pub struct CurlOpenAiTransport {
    pub config: ProviderConfig,
}

impl CurlOpenAiTransport {
    pub fn new(config: ProviderConfig) -> Self {
        Self { config }
    }
}

impl ProviderTransport for CurlOpenAiTransport {
    fn provider_name(&self) -> &str {
        &self.config.provider
    }

    fn requests_per_second(&self) -> f64 {
        self.config.requests_per_second
    }

    fn secret_values(&self) -> Vec<String> {
        let mut secrets = vec![self.config.api_key.clone()];
        if let Some(id) = &self.config.access_key_id {
            secrets.push(id.clone());
        }
        secrets
    }

    fn send_chat(&self, request: &ChatRequest) -> Result<ChatResponse> {
        let mut effective_req = request.clone();
        if effective_req.model.trim().is_empty() {
            effective_req.model = self.config.model.clone();
        }
        let body_bytes = serde_json::to_vec(&effective_req).map_err(|e| e.to_string())?;

        // Write JSON body into a private 0600 temporary file so arbitrarily large code/tool
        // payloads are transmitted verbatim without curl --config quoting edge cases.
        let mut payload_file = NamedTempFile::new().map_err(|e| format!("temp file error: {e}"))?;
        payload_file
            .write_all(&body_bytes)
            .map_err(|e| format!("temp write error: {e}"))?;
        payload_file.flush().map_err(|e| e.to_string())?;

        let endpoint = self.config.endpoint_url();
        let start = Instant::now();
        let mut child = Command::new("curl")
            .arg("-sS")
            .arg("-w")
            .arg("\n__MLR_HTTP_STATUS__:%{http_code}")
            .arg("-X")
            .arg("POST")
            .arg(&endpoint)
            .arg("-H")
            .arg("Content-Type: application/json")
            .arg("--config")
            .arg("-")
            .arg("--data-binary")
            .arg(format!("@{}", payload_file.path().display()))
            .arg("--max-time")
            .arg(self.config.timeout_seconds.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed spawning curl: {e}"))?;

        {
            let stdin = child.stdin.as_mut().ok_or("curl stdin unavailable")?;
            let mut cfg = format!("header = \"Authorization: Bearer {}\"\n", self.config.api_key);
            if self.config.send_access_key_header {
                if let Some(access_id) = &self.config.access_key_id {
                    validate_api_key(access_id)?;
                    cfg.push_str(&format!("header = \"X-Access-Key-Id: {access_id}\"\n"));
                }
            }
            if self.config.provider == "openrouter" {
                cfg.push_str("header = \"HTTP-Referer: https://github.com/HamzaDevv/MLRescurix\"\n");
                cfg.push_str("header = \"X-Title: MLRescurix v4\"\n");
            }
            stdin
                .write_all(cfg.as_bytes())
                .map_err(|e| format!("failed writing curl config: {e}"))?;
        }

        let output = child
            .wait_with_output()
            .map_err(|e| format!("curl wait failed: {e}"))?;
        let latency_ms = start.elapsed().as_millis() as u64;

        if !output.status.success() {
            return Err(format!(
                "curl failed ({:?}): {}",
                output.status.code(),
                String::from_utf8_lossy(&output.stderr)
            ));
        }

        let raw_stdout = String::from_utf8_lossy(&output.stdout);
        let (body_str, status_code) = raw_stdout
            .rsplit_once("\n__MLR_HTTP_STATUS__:")
            .map(|(b, s)| (b, s.trim().parse::<u16>().unwrap_or(0)))
            .unwrap_or((raw_stdout.as_ref(), 0));

        if status_code >= 400 || status_code == 0 {
            let preview: String = body_str.chars().take(1200).collect();
            return Err(format!("HTTP {status_code} from {endpoint}: {preview}"));
        }

        let body: Value = serde_json::from_str(body_str)
            .map_err(|e| format!("invalid JSON from provider: {e} - body: {}", &body_str[..body_str.len().min(600)]))?;

        if let Some(err) = body.get("error") {
            return Err(format!("provider API error: {err}"));
        }

        let choices = body["choices"]
            .as_array()
            .ok_or("provider response missing choices array")?;
        let first = choices.first().ok_or("provider choices array is empty")?;
        let finish_reason = first["finish_reason"].as_str().map(str::to_string);
        let truncated = finish_reason.as_deref() == Some("length");
        let message = &first["message"];

        let content = message["content"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let reasoning_content = message["reasoning_content"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let mut tool_calls = Vec::new();
        if let Some(calls) = message["tool_calls"].as_array() {
            for call in calls {
                tool_calls.push(ToolCall {
                    id: call["id"].as_str().unwrap_or("").to_string(),
                    call_type: call["type"].as_str().unwrap_or("function").to_string(),
                    function: FunctionCall {
                        name: call["function"]["name"].as_str().unwrap_or("").to_string(),
                        arguments: call["function"]["arguments"]
                            .as_str()
                            .unwrap_or("{}")
                            .to_string(),
                    },
                });
            }
        }

        if content.is_none() && tool_calls.is_empty() {
            return Err(format!(
                "provider returned empty content and no tool_calls (finish_reason={finish_reason:?})"
            ));
        }

        let usage = TokenUsage {
            prompt_tokens: body["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as u32,
            completion_tokens: body["usage"]["completion_tokens"].as_u64().unwrap_or(0) as u32,
            total_tokens: body["usage"]["total_tokens"].as_u64().unwrap_or(0) as u32,
            cached_tokens: body["usage"]["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap_or(0) as u32,
        };

        Ok(ChatResponse {
            id: body["id"].as_str().unwrap_or("resp-unknown").to_string(),
            model: body["model"]
                .as_str()
                .unwrap_or(&effective_req.model)
                .to_string(),
            provider: self.config.provider.clone(),
            content,
            reasoning_content,
            tool_calls,
            finish_reason,
            truncated,
            usage,
            latency_ms,
            replayed: false,
            request_sha256: sha256_hex(&body_bytes),
        })
    }
}

pub struct ScriptedFixtureTransport {
    responses: Mutex<Vec<ChatResponse>>,
    recorded: Mutex<Vec<ChatRequest>>,
    rps: f64,
}

impl ScriptedFixtureTransport {
    pub fn new(responses: Vec<ChatResponse>) -> Self {
        Self {
            responses: Mutex::new(responses),
            recorded: Mutex::new(Vec::new()),
            rps: 100.0,
        }
    }

    pub fn recorded_requests(&self) -> Vec<ChatRequest> {
        self.recorded.lock().unwrap().clone()
    }
}

impl ProviderTransport for ScriptedFixtureTransport {
    fn provider_name(&self) -> &str {
        "fixture"
    }

    fn requests_per_second(&self) -> f64 {
        self.rps
    }

    fn send_chat(&self, request: &ChatRequest) -> Result<ChatResponse> {
        self.recorded.lock().unwrap().push(request.clone());
        let mut guard = self.responses.lock().unwrap();
        if guard.is_empty() {
            return Err("ScriptedFixtureTransport has no remaining queued responses".into());
        }
        Ok(guard.remove(0))
    }
}

/// Dispatch an outbound LLM request through OutboundFilter, SQLite idempotency fencing,
/// and the sliding-window rate limiter.
pub fn dispatch_chat(
    store: &StateStore,
    project_id: &str,
    role: &str,
    request_id: &str,
    request: &ChatRequest,
    transport: &dyn ProviderTransport,
) -> Result<ChatResponse> {
    if request_id.trim().is_empty() || request_id.len() > 256 {
        return Err("request_id must be a non-empty identifier <= 256 chars".into());
    }
    let secrets = transport.secret_values();
    let secret_refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
    let sanitized = OutboundFilter::sanitize_request(request, &secret_refs);
    let sanitized_bytes = serde_json::to_vec(&sanitized).map_err(|e| e.to_string())?;
    let req_sha = sha256_hex(&sanitized_bytes);

    let conn = store.connect()?;
    // Check idempotency / replay protection
    if let Some((existing_sha, status, resp_json)) = conn
        .query_row(
            "SELECT request_sha256, status, response_json FROM provider_requests WHERE request_id=?1",
            params![request_id],
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<String>>(2)?)),
        )
        .optional()
        .map_err(|e| e.to_string())?
    {
        if existing_sha != req_sha {
            return Err(format!(
                "request_id '{request_id}' reused with altered payload (replay fence)"
            ));
        }
        if status == "completed" {
            if let Some(raw) = resp_json {
                let mut cached: ChatResponse = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
                cached.replayed = true;
                return Ok(cached);
            }
        }
        return Err(format!(
            "request_id '{request_id}' already exists in state '{status}'; use a fresh request_id after reconciliation"
        ));
    }

    let now = now_ms();
    conn.execute(
        "INSERT INTO provider_requests(request_id, project_id, role, provider, model, request_sha256, status, created_ms, updated_ms)
         VALUES(?1, ?2, ?3, ?4, ?5, ?6, 'dispatching', ?7, ?7)",
        params![
            request_id,
            project_id,
            role,
            transport.provider_name(),
            sanitized.model,
            req_sha,
            now
        ],
    )
    .map_err(|e| format!("failed recording provider intent: {e}"))?;

    if !matches!(transport.provider_name(), "fixture") {
        acquire_rate_limit_slot(&conn, transport.provider_name(), transport.requests_per_second())?;
    }

    match transport.send_chat(&sanitized) {
        Ok(mut resp) => {
            resp.request_sha256 = req_sha;
            let resp_json = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
            conn.execute(
                "UPDATE provider_requests
                 SET status='completed', model=?2, prompt_tokens=?3, completion_tokens=?4, cached_tokens=?5, latency_ms=?6, response_json=?7, updated_ms=?8
                 WHERE request_id=?1",
                params![
                    request_id,
                    resp.model,
                    resp.usage.prompt_tokens,
                    resp.usage.completion_tokens,
                    resp.usage.cached_tokens,
                    resp.latency_ms as i64,
                    resp_json,
                    now_ms(),
                ],
            )
            .map_err(|e| format!("failed settling provider response: {e}"))?;
            Ok(resp)
        }
        Err(err) => {
            let _ = conn.execute(
                "UPDATE provider_requests SET status='failed', error=?2, updated_ms=?3 WHERE request_id=?1",
                params![request_id, err, now_ms()],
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
    fn validates_base64_deploy_keys_and_rejects_control_chars() {
        assert!(validate_api_key("VKfteSyoZ88bE4TGDcLKDw==").is_ok());
        assert!(validate_api_key("sk-abc+123/xyz=").is_ok());
        assert!(validate_api_key("").is_err());
        assert!(validate_api_key("bad\nkey").is_err());
        assert!(validate_api_key("bad\"key").is_err());
    }

    #[test]
    fn outbound_filter_redacts_raw_csv_and_secrets() {
        let mut msg = String::from("Here is summary.\ncol1,col2,col3,col4\n");
        for i in 0..8 {
            msg.push_str(&format!("{i},a,b,c\n"));
        }
        msg.push_str("secret=SUPERSECRET12345");
        let clean = OutboundFilter::sanitize_content(&msg, &["SUPERSECRET12345"]);
        assert!(clean.contains("REDACTED_RAW_ROWS"));
        assert!(clean.contains("[REDACTED_SECRET]"));
        assert!(!clean.contains("SUPERSECRET12345"));
    }

    #[test]
    fn dispatch_chat_enforces_idempotent_replay_and_fences_mutation() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(dir.path()).unwrap();
        let fixture = ScriptedFixtureTransport::new(vec![ChatResponse {
            id: "resp-1".into(),
            model: "deepseek-ai/deepseek-v4.1-flash-1017".into(),
            provider: "fixture".into(),
            content: Some("ok".into()),
            reasoning_content: None,
            tool_calls: vec![],
            finish_reason: Some("stop".into()),
            truncated: false,
            usage: TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 2,
                total_tokens: 12,
                cached_tokens: 0,
            },
            latency_ms: 5,
            replayed: false,
            request_sha256: String::new(),
        }]);

        let req = ChatRequest {
            model: "deepseek-ai/deepseek-v4.1-flash-1017".into(),
            messages: vec![ChatMessage::user("hello")],
            tools: vec![],
            tool_choice: None,
            temperature: Some(0.1),
            max_tokens: Some(64),
            response_format: None,
            reasoning: None,
        };

        let first = dispatch_chat(&store, "proj-1", "director", "req-1", &req, &fixture).unwrap();
        assert!(!first.replayed);
        assert_eq!(first.content.as_deref(), Some("ok"));

        let second = dispatch_chat(&store, "proj-1", "director", "req-1", &req, &fixture).unwrap();
        assert!(second.replayed);
        assert_eq!(fixture.recorded_requests().len(), 1);

        let mut altered = req.clone();
        altered.messages = vec![ChatMessage::user("different")];
        assert!(dispatch_chat(&store, "proj-1", "director", "req-1", &altered, &fixture).is_err());
    }

    #[test]
    fn rate_limiter_enforces_window() {
        let dir = TempDir::new().unwrap();
        let store = StateStore::init(dir.path()).unwrap();
        let conn = store.connect().unwrap();
        let t0 = Instant::now();
        for _ in 0..3 {
            acquire_rate_limit_slot(&conn, "test-prov", 2.0).unwrap();
        }
        assert!(t0.elapsed() >= Duration::from_millis(900));
    }
}
