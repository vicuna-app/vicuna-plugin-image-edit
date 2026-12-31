use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, watch};

const SERVER_NAME: &str = "vicuna-mcp-image-edit";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";
const DEFAULT_GEMINI_MODEL: &str = "gemini-2.5-flash-image";
const DEFAULT_OPENAI_MODEL: &str = "gpt-image-2.6-sunburst";
const DEFAULT_GEMINI_BASE: &str = "https://generativelanguage.googleapis.com";
const DEFAULT_OPENAI_BASE: &str = "https://api.openai.com";

const MISSING_KEY_MESSAGE: &str =
    "No image API key is configured. Add a Gemini API key (free tier available at https://aistudio.google.com/apikey) or an OpenAI API key in Vicuna Settings -> Plugins -> Image Studio -> Keys.";

/// How long one tool call may wait for an image. MCP clients cut calls off
/// (Codex after 60 s by default, Antigravity after a fixed 3 minutes) while a
/// detailed OpenAI edit can take longer, so slower work continues as a job that
/// `get_image_result` collects.
const CALL_WAIT: Duration = Duration::from_secs(50);
/// Upper bound for one provider request, so a stalled one ends with an error.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(15 * 60);
/// Finished jobs kept in memory (each holds its image) for a repeated collect.
const KEEP_FINISHED: usize = 8;

static FILENAME_COUNTER: AtomicU32 = AtomicU32::new(1);

#[derive(Clone, Debug)]
struct Config {
    gemini_api_key: Option<String>,
    openai_api_key: Option<String>,
    gemini_api_base: String,
    openai_api_base: String,
}

impl Config {
    fn from_env() -> Self {
        let non_empty = |name: &str| {
            std::env::var(name)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        };
        let gemini_api_base = non_empty("GEMINI_API_BASE")
            .unwrap_or_else(|| DEFAULT_GEMINI_BASE.to_string())
            .trim_end_matches('/')
            .to_string();
        let openai_api_base = non_empty("OPENAI_API_BASE")
            .unwrap_or_else(|| DEFAULT_OPENAI_BASE.to_string())
            .trim_end_matches('/')
            .to_string();

        Self {
            gemini_api_key: non_empty("GEMINI_API_KEY"),
            openai_api_key: non_empty("OPENAI_API_KEY"),
            gemini_api_base,
            openai_api_base,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Provider {
    Gemini,
    OpenAI,
}

impl Provider {
    fn as_str(self) -> &'static str {
        match self {
            Provider::Gemini => "gemini",
            Provider::OpenAI => "openai",
        }
    }

    fn default_model(self) -> &'static str {
        match self {
            Provider::Gemini => DEFAULT_GEMINI_MODEL,
            Provider::OpenAI => DEFAULT_OPENAI_MODEL,
        }
    }
}

struct ImageOutput {
    bytes: Vec<u8>,
    base64: String,
    mime_type: String,
    note: String,
}

type JobResult = Result<Arc<Value>, String>;

#[derive(Clone)]
struct Job {
    id: String,
    tool: String,
    args: Value,
    started: Instant,
    /// A call already returned "still running" for this job, so an identical
    /// call is a retry and joins it instead of paying for a second image.
    parked: bool,
    result: watch::Receiver<Option<JobResult>>,
}

/// Image jobs of this server process, oldest first.
struct Jobs {
    list: Mutex<Vec<Job>>,
    next_id: AtomicU32,
    wait: Duration,
}

impl Default for Jobs {
    fn default() -> Self {
        Self::with_wait(CALL_WAIT)
    }
}

impl Jobs {
    fn with_wait(wait: Duration) -> Self {
        Self {
            list: Mutex::new(Vec::new()),
            next_id: AtomicU32::new(1),
            wait,
        }
    }

    async fn run(
        &self,
        tool: &str,
        args: &Value,
        client: &reqwest::Client,
        cfg: &Config,
    ) -> Result<Value, String> {
        let job = {
            let mut list = self.list.lock().unwrap();
            let retry = list.iter().find(|j| {
                j.parked && j.tool == tool && j.args == *args && j.result.borrow().is_none()
            });
            match retry {
                Some(job) => job.clone(),
                None => {
                    let job = self.start(tool, args, client, cfg);
                    let finished = list.iter().filter(|j| j.result.borrow().is_some()).count();
                    if finished >= KEEP_FINISHED {
                        if let Some(i) = list.iter().position(|j| j.result.borrow().is_some()) {
                            list.remove(i);
                        }
                    }
                    list.push(job.clone());
                    job
                }
            }
        };
        self.wait_for(job).await
    }

    fn start(&self, tool: &str, args: &Value, client: &reqwest::Client, cfg: &Config) -> Job {
        let (tx, result) = watch::channel(None);
        let job = Job {
            id: format!("img-{}", self.next_id.fetch_add(1, Ordering::Relaxed)),
            tool: tool.to_string(),
            args: args.clone(),
            started: Instant::now(),
            parked: false,
            result,
        };
        let (edit, args, client, cfg) = (
            tool == "edit_image",
            args.clone(),
            client.clone(),
            cfg.clone(),
        );
        tokio::spawn(async move {
            let outcome = if edit {
                handle_edit_image(&args, &client, &cfg).await
            } else {
                handle_generate_image(&args, &client, &cfg).await
            };
            let _ = tx.send(Some(outcome.map(Arc::new)));
        });
        job
    }

    async fn collect(&self, args: &Value) -> Result<Value, String> {
        let id = args
            .get("job_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Missing required argument: job_id")?;
        let job = self
            .list
            .lock()
            .unwrap()
            .iter()
            .find(|j| j.id == id)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "Unknown job \"{id}\". The image server may have restarted; finished images are saved in the output folder (~/vicuna/cache/image-edit/ by default)."
                )
            })?;
        self.wait_for(job).await
    }

    async fn wait_for(&self, mut job: Job) -> Result<Value, String> {
        match tokio::time::timeout(self.wait, job.result.wait_for(Option::is_some)).await {
            Ok(Ok(done)) => match done.as_ref() {
                Some(Ok(value)) => return Ok(value.as_ref().clone()),
                Some(Err(msg)) => return Err(msg.clone()),
                None => {}
            },
            Ok(Err(_)) => return Err("The image job stopped unexpectedly.".to_string()),
            Err(_) => {}
        }
        for listed in self.list.lock().unwrap().iter_mut() {
            if listed.id == job.id {
                listed.parked = true;
            }
        }
        let (id, secs) = (&job.id, job.started.elapsed().as_secs());
        Ok(json!({
            "content": [{ "type": "text", "text": format!(
                "The image is still being made ({secs}s so far). This is normal, not an error; detailed images can take several minutes.\n\
                 Job: {id}\n\n\
                 Next step: call get_image_result with job_id \"{id}\" now, and repeat until it returns the image. Do not start the same image again and do not end your turn before then."
            ) }]
        }))
    }
}

fn tools_schema() -> Value {
    json!([
        {
            "name": "edit_image",
            "description": "Edit or restyle an existing image on disk (for example, converting a photo into Studio Ghibli watercolor anime art) using Google Gemini (gemini-2.5-flash-image) or OpenAI (gpt-image-2.6-sunburst). Saves the result to disk and returns both the saved path and an inline image. Slow images return a job id instead: call get_image_result with it until the image is ready.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "Path to the source image file (PNG, JPEG, WebP, or GIF)."
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Editing instruction describing how to transform the image (e.g. 'Convert this photo into Studio Ghibli watercolor anime art')."
                    },
                    "provider": {
                        "type": "string",
                        "enum": ["auto", "gemini", "openai"],
                        "default": "auto",
                        "description": "Image provider to use. 'auto' prefers Gemini when GEMINI_API_KEY is set, otherwise OpenAI when OPENAI_API_KEY is set."
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Optional file path where the edited image should be saved. Defaults to ~/vicuna/cache/image-edit/ with a timestamped filename."
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model override (defaults: 'gemini-2.5-flash-image' for Gemini, 'gpt-image-2.6-sunburst' for OpenAI)."
                    },
                    "size": {
                        "type": "string",
                        "description": "Optional output size for OpenAI (e.g. '1024x1024', '1536x1024', '1024x1536', 'auto')."
                    }
                },
                "required": ["image_path", "prompt"],
                "additionalProperties": false
            }
        },
        {
            "name": "generate_image",
            "description": "Generate a new image from a text prompt using Google Gemini (gemini-2.5-flash-image) or OpenAI (gpt-image-2.6-sunburst). Saves the result to disk and returns both the saved path and an inline image. Slow images return a job id instead: call get_image_result with it until the image is ready.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Text prompt describing the image to generate."
                    },
                    "provider": {
                        "type": "string",
                        "enum": ["auto", "gemini", "openai"],
                        "default": "auto",
                        "description": "Image provider to use. 'auto' prefers Gemini when GEMINI_API_KEY is set, otherwise OpenAI when OPENAI_API_KEY is set."
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Optional file path where the generated image should be saved. Defaults to ~/vicuna/cache/image-edit/ with a timestamped filename."
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model override (defaults: 'gemini-2.5-flash-image' for Gemini, 'gpt-image-2.6-sunburst' for OpenAI)."
                    },
                    "size": {
                        "type": "string",
                        "description": "Optional output size for OpenAI (e.g. '1024x1024', '1536x1024', '1024x1536', 'auto')."
                    }
                },
                "required": ["prompt"],
                "additionalProperties": false
            }
        },
        {
            "name": "get_image_result",
            "description": "Collect an image that edit_image or generate_image is still making. Waits up to 50 seconds, then returns the finished image, or says it is still running: call it again until the image is ready.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "Job id returned by edit_image or generate_image (e.g. 'img-1')."
                    }
                },
                "required": ["job_id"],
                "additionalProperties": false
            }
        }
    ])
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn expand_home(path: &str) -> PathBuf {
    if path == "~" {
        if let Some(home) = home_dir() {
            return home;
        }
    }
    if let Some(rest) = path.strip_prefix("~/").or_else(|| path.strip_prefix("~\\")) {
        if let Some(home) = home_dir() {
            return home.join(rest);
        }
    }
    PathBuf::from(path)
}

fn resolve_path(path: &str) -> PathBuf {
    let expanded = expand_home(path);
    if expanded.is_absolute() {
        expanded
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(expanded)
    } else {
        expanded
    }
}

fn detect_mime_type(bytes: &[u8], file_path: Option<&Path>) -> Option<&'static str> {
    if bytes.len() >= 12 {
        if bytes[0] == 0x89 && bytes[1] == 0x50 && bytes[2] == 0x4e && bytes[3] == 0x47 {
            return Some("image/png");
        }
        if bytes[0] == 0xff && bytes[1] == 0xd8 && bytes[2] == 0xff {
            return Some("image/jpeg");
        }
        if &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            return Some("image/webp");
        }
        if &bytes[0..4] == b"GIF8" {
            return Some("image/gif");
        }
    }

    let ext = file_path
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("png") => Some("image/png"),
        Some("jpg") | Some("jpeg") => Some("image/jpeg"),
        Some("webp") => Some("image/webp"),
        Some("gif") => Some("image/gif"),
        _ => None,
    }
}

fn ext_for_mime(mime: &str) -> &'static str {
    match mime {
        "image/jpeg" => ".jpg",
        "image/webp" => ".webp",
        "image/gif" => ".gif",
        _ => ".png",
    }
}

fn sanitize_stem(name: &str) -> String {
    let mut out = String::with_capacity(name.len().min(48));
    let mut prev_dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
            prev_dash = false;
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    let truncated: String = trimmed.chars().take(48).collect();
    if truncated.is_empty() {
        "image".to_string()
    } else {
        truncated
    }
}

/// Convert days since 1970-01-01 to (year, month, day) in the Gregorian calendar.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

fn format_timestamp_and_suffix() -> (String, String) {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let secs_of_day = secs.rem_euclid(86_400) as u32;
    let (year, month, day) = civil_from_days(days);
    let hour = secs_of_day / 3600;
    let min = (secs_of_day % 3600) / 60;
    let sec = secs_of_day % 60;

    let count = FILENAME_COUNTER.fetch_add(1, Ordering::Relaxed);
    let suffix_val = ((dur.subsec_nanos() ^ count.wrapping_mul(2654435761)) & 0xffff) as u16;
    (
        format!("{year:04}{month:02}{day:02}-{hour:02}{min:02}{sec:02}"),
        format!("{suffix_val:04x}"),
    )
}

fn resolve_output_path(output_path: Option<&str>, prefix: &str, mime_type: &str) -> PathBuf {
    if let Some(p) = output_path.map(str::trim).filter(|s| !s.is_empty()) {
        return resolve_path(p);
    }
    let cache_dir = home_dir()
        .map(|h| h.join("vicuna").join("cache").join("image-edit"))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let (ts, suffix) = format_timestamp_and_suffix();
    let filename = format!(
        "{}-{}-{}{}",
        sanitize_stem(prefix),
        ts,
        suffix,
        ext_for_mime(mime_type)
    );
    cache_dir.join(filename)
}

fn resolve_provider<'a>(
    requested: Option<&str>,
    cfg: &'a Config,
) -> Result<(Provider, &'a str), String> {
    let provider = requested
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("auto");
    match provider {
        "auto" => {
            if let Some(key) = cfg.gemini_api_key.as_deref() {
                Ok((Provider::Gemini, key))
            } else if let Some(key) = cfg.openai_api_key.as_deref() {
                Ok((Provider::OpenAI, key))
            } else {
                Err(MISSING_KEY_MESSAGE.to_string())
            }
        }
        "gemini" => match cfg.gemini_api_key.as_deref() {
            Some(key) => Ok((Provider::Gemini, key)),
            None => Err(
                "GEMINI_API_KEY is not set. Add your Gemini API key in Vicuna Settings -> Plugins -> Image Studio -> Keys."
                    .to_string(),
            ),
        },
        "openai" => match cfg.openai_api_key.as_deref() {
            Some(key) => Ok((Provider::OpenAI, key)),
            None => Err(
                "OPENAI_API_KEY is not set. Add your OpenAI API key in Vicuna Settings -> Plugins -> Image Studio -> Keys."
                    .to_string(),
            ),
        },
        other => Err(format!(
            "Unsupported provider \"{other}\". Expected \"auto\", \"gemini\", or \"openai\"."
        )),
    }
}

fn redact_secret(text: &str, secret: &str) -> String {
    if secret.is_empty() {
        text.to_string()
    } else {
        text.replace(secret, "[REDACTED]")
    }
}

fn url_encode_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

async fn parse_error_response(res: reqwest::Response, secret: &str) -> String {
    let status = res.status();
    let status_label = match status.canonical_reason() {
        Some(reason) => format!("{} {}", status.as_u16(), reason),
        None => status.as_u16().to_string(),
    };
    let raw = res.text().await.unwrap_or_default();
    if let Ok(parsed) = serde_json::from_str::<Value>(&raw) {
        let msg = parsed
            .get("error")
            .and_then(|e| {
                e.get("message")
                    .and_then(Value::as_str)
                    .or_else(|| e.as_str())
            })
            .or_else(|| parsed.get("message").and_then(Value::as_str));
        if let Some(m) = msg {
            return redact_secret(&format!("{status_label}: {m}"), secret);
        }
    }
    let trimmed = raw.trim();
    let snippet: String = trimmed.chars().take(400).collect();
    if snippet.is_empty() {
        status_label
    } else {
        redact_secret(&format!("{status_label}: {snippet}"), secret)
    }
}

async fn call_gemini(
    client: &reqwest::Client,
    base_url: &str,
    api_key: &str,
    model: &str,
    parts: Value,
) -> Result<ImageOutput, String> {
    let url = format!(
        "{}/v1beta/models/{}:generateContent",
        base_url.trim_end_matches('/'),
        url_encode_segment(model)
    );
    let body = json!({
        "contents": [{ "parts": parts }],
        "generationConfig": {
            "responseModalities": ["IMAGE", "TEXT"]
        }
    });

    let res = client
        .post(&url)
        .header("x-goog-api-key", api_key)
        .json(&body)
        .send()
        .await
        .map_err(|e| {
            format!(
                "Gemini request failed: {}",
                redact_secret(&e.to_string(), api_key)
            )
        })?;

    if !res.status().is_success() {
        let detail = parse_error_response(res, api_key).await;
        return Err(format!("Gemini API error ({detail})"));
    }

    let json: Value = res
        .json()
        .await
        .map_err(|e| format!("Failed to parse Gemini response JSON: {e}"))?;

    let candidates = json
        .get("candidates")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let response_parts = candidates
        .first()
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut image_b64: Option<&str> = None;
    let mut image_mime = "image/png";
    let mut text_notes: Vec<&str> = Vec::new();

    for part in response_parts {
        let inline = part.get("inlineData").or_else(|| part.get("inline_data"));
        if image_b64.is_none() {
            if let Some(data) = inline.and_then(|i| i.get("data")).and_then(Value::as_str) {
                if !data.is_empty() {
                    image_b64 = Some(data);
                    image_mime = inline
                        .and_then(|i| {
                            i.get("mimeType")
                                .or_else(|| i.get("mime_type"))
                                .and_then(Value::as_str)
                        })
                        .unwrap_or("image/png");
                }
            }
        }
        if let Some(text) = part.get("text").and_then(Value::as_str) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                text_notes.push(trimmed);
            }
        }
    }

    let Some(encoded) = image_b64 else {
        let reason = candidates
            .first()
            .and_then(|c| c.get("finishReason"))
            .and_then(Value::as_str)
            .or_else(|| {
                json.get("promptFeedback")
                    .and_then(|p| p.get("blockReason"))
                    .and_then(Value::as_str)
            })
            .unwrap_or("");
        let mut details = Vec::new();
        if !reason.is_empty() {
            details.push(format!("reason: {reason}"));
        }
        if !text_notes.is_empty() {
            details.push(text_notes.join(" "));
        }
        return if details.is_empty() {
            Err("Gemini did not return an image.".to_string())
        } else {
            Err(format!(
                "Gemini did not return an image ({}).",
                details.join(" — ")
            ))
        };
    };

    let cleaned: String = encoded.chars().filter(|c| !c.is_whitespace()).collect();
    let bytes = BASE64
        .decode(&cleaned)
        .map_err(|e| format!("Failed to decode Gemini base64 image: {e}"))?;
    let detected_mime = detect_mime_type(&bytes, None)
        .unwrap_or(image_mime)
        .to_string();
    let canonical_b64 = BASE64.encode(&bytes);

    Ok(ImageOutput {
        bytes,
        base64: canonical_b64,
        mime_type: detected_mime,
        note: text_notes.join("\n"),
    })
}

async fn extract_openai_image(
    client: &reqwest::Client,
    json: Value,
    api_key: &str,
) -> Result<ImageOutput, String> {
    let item = json
        .get("data")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| "OpenAI did not return an image in data[0].".to_string())?;

    let bytes = if let Some(b64) = item
        .get("b64_json")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
        BASE64
            .decode(&cleaned)
            .map_err(|e| format!("Failed to decode OpenAI base64 image: {e}"))?
    } else if let Some(url) = item
        .get("url")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        let img_res = client.get(url).send().await.map_err(|e| {
            format!(
                "Failed to download OpenAI image URL: {}",
                redact_secret(&e.to_string(), api_key)
            )
        })?;
        if !img_res.status().is_success() {
            let status = img_res.status();
            return Err(format!("Failed to download OpenAI image URL ({}).", status));
        }
        img_res
            .bytes()
            .await
            .map_err(|e| format!("Failed to read OpenAI image URL bytes: {e}"))?
            .to_vec()
    } else {
        return Err("OpenAI response contained neither b64_json nor url.".to_string());
    };

    let format = json
        .get("output_format")
        .and_then(Value::as_str)
        .unwrap_or("");
    let format_mime = match format {
        "jpeg" | "jpg" => "image/jpeg",
        "webp" => "image/webp",
        _ => "image/png",
    };
    let mime_type = detect_mime_type(&bytes, None)
        .unwrap_or(format_mime)
        .to_string();
    let base64 = BASE64.encode(&bytes);
    let note = item
        .get("revised_prompt")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    Ok(ImageOutput {
        bytes,
        base64,
        mime_type,
        note,
    })
}

fn build_multipart_edit_body(
    boundary: &str,
    model: &str,
    prompt: &str,
    size: Option<&str>,
    filename: &str,
    input_mime: &str,
    input_bytes: &[u8],
) -> Vec<u8> {
    let mut body = Vec::with_capacity(input_bytes.len() + 512);
    let safe_filename = filename.replace(['"', '\r', '\n'], "_");

    let push_text_field = |buf: &mut Vec<u8>, name: &str, value: &str| {
        buf.extend_from_slice(b"--");
        buf.extend_from_slice(boundary.as_bytes());
        buf.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"");
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(b"\"\r\n\r\n");
        buf.extend_from_slice(value.as_bytes());
        buf.extend_from_slice(b"\r\n");
    };

    push_text_field(&mut body, "model", model);
    push_text_field(&mut body, "prompt", prompt);
    if let Some(sz) = size.map(str::trim).filter(|s| !s.is_empty()) {
        push_text_field(&mut body, "size", sz);
    }

    body.extend_from_slice(b"--");
    body.extend_from_slice(boundary.as_bytes());
    body.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"image\"; filename=\"");
    body.extend_from_slice(safe_filename.as_bytes());
    body.extend_from_slice(b"\"\r\nContent-Type: ");
    body.extend_from_slice(input_mime.as_bytes());
    body.extend_from_slice(b"\r\n\r\n");
    body.extend_from_slice(input_bytes);
    body.extend_from_slice(b"\r\n--");
    body.extend_from_slice(boundary.as_bytes());
    body.extend_from_slice(b"--\r\n");

    body
}

async fn call_openai_edit(
    client: &reqwest::Client,
    base_url: &str,
    api_key: &str,
    model: &str,
    prompt: &str,
    size: Option<&str>,
    filename: &str,
    input_mime: &str,
    input_bytes: &[u8],
) -> Result<ImageOutput, String> {
    let url = format!("{}/v1/images/edits", base_url.trim_end_matches('/'));
    let (_, suffix) = format_timestamp_and_suffix();
    let boundary = format!("----VicunaImageEditBoundary{suffix}");
    let body = build_multipart_edit_body(
        &boundary,
        model,
        prompt,
        size,
        filename,
        input_mime,
        input_bytes,
    );

    let res = client
        .post(&url)
        .header("Authorization", format!("Bearer {api_key}"))
        .header(
            "Content-Type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(body)
        .send()
        .await
        .map_err(|e| {
            format!(
                "OpenAI request failed: {}",
                redact_secret(&e.to_string(), api_key)
            )
        })?;

    if !res.status().is_success() {
        let detail = parse_error_response(res, api_key).await;
        return Err(format!("OpenAI API error ({detail})"));
    }

    let json: Value = res
        .json()
        .await
        .map_err(|e| format!("Failed to parse OpenAI response JSON: {e}"))?;
    extract_openai_image(client, json, api_key).await
}

async fn call_openai_generate(
    client: &reqwest::Client,
    base_url: &str,
    api_key: &str,
    model: &str,
    prompt: &str,
    size: Option<&str>,
) -> Result<ImageOutput, String> {
    let url = format!("{}/v1/images/generations", base_url.trim_end_matches('/'));
    let mut payload = serde_json::Map::new();
    payload.insert("model".to_string(), json!(model));
    payload.insert("prompt".to_string(), json!(prompt));
    if let Some(sz) = size.map(str::trim).filter(|s| !s.is_empty()) {
        payload.insert("size".to_string(), json!(sz));
    }

    let res = client
        .post(&url)
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&Value::Object(payload))
        .send()
        .await
        .map_err(|e| {
            format!(
                "OpenAI request failed: {}",
                redact_secret(&e.to_string(), api_key)
            )
        })?;

    if !res.status().is_success() {
        let detail = parse_error_response(res, api_key).await;
        return Err(format!("OpenAI API error ({detail})"));
    }

    let json: Value = res
        .json()
        .await
        .map_err(|e| format!("Failed to parse OpenAI response JSON: {e}"))?;
    extract_openai_image(client, json, api_key).await
}

async fn save_image(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| format!("Could not create directory \"{}\": {e}", parent.display()))?;
        }
    }
    tokio::fs::write(path, bytes)
        .await
        .map_err(|e| format!("Could not write output image \"{}\": {e}", path.display()))
}

fn build_success_result(
    action: &str,
    saved_path: &Path,
    provider: Provider,
    model: &str,
    output: &ImageOutput,
) -> Value {
    let saved_str = saved_path.display().to_string();
    let mut lines = vec![
        format!("Saved {action} image to: {saved_str}"),
        format!("Provider: {} ({model})", provider.as_str()),
        format!("MIME type: {}", output.mime_type),
    ];
    if !output.note.is_empty() {
        lines.push(format!("Model note: {}", output.note));
    }
    lines.push(String::new());
    lines.push(format!(
        "Next step: call vicuna-mcp show_image with path \"{saved_str}\" so the user sees the image in chat, Telegram, Slack, or Discord."
    ));

    json!({
        "content": [
            { "type": "text", "text": lines.join("\n") },
            { "type": "image", "data": output.base64, "mimeType": output.mime_type }
        ]
    })
}

async fn handle_edit_image(
    args: &Value,
    client: &reqwest::Client,
    cfg: &Config,
) -> Result<Value, String> {
    let image_path = args
        .get("image_path")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let prompt = args
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");

    if image_path.is_empty() {
        return Err("Missing required argument: image_path".to_string());
    }
    if prompt.is_empty() {
        return Err("Missing required argument: prompt".to_string());
    }

    let (provider, api_key) = resolve_provider(args.get("provider").and_then(Value::as_str), cfg)?;
    let resolved_input = resolve_path(image_path);

    let input_bytes = tokio::fs::read(&resolved_input).await.map_err(|e| {
        format!(
            "Could not read input image \"{}\": {e}",
            resolved_input.display()
        )
    })?;

    let input_mime = detect_mime_type(&input_bytes, Some(&resolved_input)).ok_or_else(|| {
        format!(
            "Unsupported image format for \"{}\". Supported formats: PNG, JPEG, WebP, GIF.",
            resolved_input.display()
        )
    })?;

    let model = args
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| provider.default_model());

    let output = match provider {
        Provider::Gemini => {
            let parts = json!([
                { "text": prompt },
                {
                    "inlineData": {
                        "mimeType": input_mime,
                        "data": BASE64.encode(&input_bytes)
                    }
                }
            ]);
            call_gemini(client, &cfg.gemini_api_base, api_key, model, parts).await?
        }
        Provider::OpenAI => {
            let filename = resolved_input
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("image.png");
            call_openai_edit(
                client,
                &cfg.openai_api_base,
                api_key,
                model,
                prompt,
                args.get("size").and_then(Value::as_str),
                filename,
                input_mime,
                &input_bytes,
            )
            .await?
        }
    };

    let stem = resolved_input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("image");
    let saved_path = resolve_output_path(
        args.get("output_path").and_then(Value::as_str),
        &format!("{stem}-edit"),
        &output.mime_type,
    );
    save_image(&saved_path, &output.bytes).await?;

    Ok(build_success_result(
        "edited",
        &saved_path,
        provider,
        model,
        &output,
    ))
}

async fn handle_generate_image(
    args: &Value,
    client: &reqwest::Client,
    cfg: &Config,
) -> Result<Value, String> {
    let prompt = args
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if prompt.is_empty() {
        return Err("Missing required argument: prompt".to_string());
    }

    let (provider, api_key) = resolve_provider(args.get("provider").and_then(Value::as_str), cfg)?;
    let model = args
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| provider.default_model());

    let output = match provider {
        Provider::Gemini => {
            let parts = json!([{ "text": prompt }]);
            call_gemini(client, &cfg.gemini_api_base, api_key, model, parts).await?
        }
        Provider::OpenAI => {
            call_openai_generate(
                client,
                &cfg.openai_api_base,
                api_key,
                model,
                prompt,
                args.get("size").and_then(Value::as_str),
            )
            .await?
        }
    };

    let saved_path = resolve_output_path(
        args.get("output_path").and_then(Value::as_str),
        "generated",
        &output.mime_type,
    );
    save_image(&saved_path, &output.bytes).await?;

    Ok(build_success_result(
        "generated",
        &saved_path,
        provider,
        model,
        &output,
    ))
}

async fn handle_request(
    req: Value,
    client: &reqwest::Client,
    cfg: &Config,
    jobs: &Jobs,
) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");

    if method == "notifications/initialized"
        || (id.is_none() && method.starts_with("notifications/"))
    {
        return None;
    }

    let id = id?;

    match method {
        "initialize" => {
            let protocol_version = req
                .get("params")
                .and_then(|p| p.get("protocolVersion"))
                .and_then(Value::as_str)
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": protocol_version,
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION
                    }
                }
            }))
        }
        "ping" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {}
        })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "tools": tools_schema()
            }
        })),
        "tools/call" => {
            let params = req.get("params");
            let name = params
                .and_then(|p| p.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let empty_args = json!({});
            let args = params
                .and_then(|p| p.get("arguments"))
                .unwrap_or(&empty_args);

            let outcome = match name {
                "edit_image" | "generate_image" => jobs.run(name, args, client, cfg).await,
                "get_image_result" => jobs.collect(args).await,
                _ => Err(format!("Unknown tool: {name}")),
            };

            let result = match outcome {
                Ok(val) => val,
                Err(msg) => json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": msg }]
                }),
            };

            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": result
            }))
        }
        _ => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("Method not found: {method}")
            }
        })),
    }
}

async fn handle_line(
    line: &str,
    client: &reqwest::Client,
    cfg: &Config,
    jobs: &Jobs,
) -> Option<Value> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parsed: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(_) => {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": "Parse error" }
            }));
        }
    };
    handle_request(parsed, client, cfg, jobs).await
}

#[tokio::main]
async fn main() {
    let cfg = Config::from_env();
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(REQUEST_TIMEOUT)
        .build()
        .expect("failed to build HTTP client");
    let jobs = Arc::new(Jobs::default());

    // Requests run concurrently: one slow image must not hold up a ping or a
    // second image until the client gives up on it.
    let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
    let writer = tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some(response) = rx.recv().await {
            let line = format!("{response}\n");
            if let Err(err) = stdout.write_all(line.as_bytes()).await {
                eprintln!("[{SERVER_NAME}] stdout write error: {err}");
                break;
            }
            let _ = stdout.flush().await;
        }
    });

    let mut reader = BufReader::new(tokio::io::stdin()).lines();
    while let Ok(Some(line)) = reader.next_line().await {
        if tx.is_closed() {
            break;
        }
        let (client, cfg, jobs, tx) = (client.clone(), cfg.clone(), jobs.clone(), tx.clone());
        tokio::spawn(async move {
            if let Some(response) = handle_line(&line, &client, &cfg, &jobs).await {
                let _ = tx.send(response);
            }
        });
    }
    // Answer what is still in flight, then exit.
    drop(tx);
    let _ = writer.await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::Mutex;

    const INPUT_PNG_B64: &str =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII=";
    const OUTPUT_PNG_B64: &str =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

    #[derive(Clone, Debug)]
    struct RecordedRequest {
        method: String,
        path: String,
        headers: HashMap<String, String>,
        body: Vec<u8>,
    }

    async fn start_mock_server() -> (String, Arc<Mutex<Vec<RecordedRequest>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::<RecordedRequest>::new()));
        let recorded_clone = recorded.clone();

        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let recorded = recorded_clone.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let header_end;
                    loop {
                        let n = match stream.read(&mut tmp).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = pos + 4;
                            break;
                        }
                    }

                    let header_str = String::from_utf8_lossy(&buf[..header_end]);
                    let mut lines = header_str.split("\r\n");
                    let request_line = lines.next().unwrap_or("");
                    let mut parts = request_line.split_whitespace();
                    let method = parts.next().unwrap_or("").to_string();
                    let path = parts.next().unwrap_or("").to_string();

                    let mut headers = HashMap::new();
                    let mut content_length: usize = 0;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':') {
                            let key = k.trim().to_ascii_lowercase();
                            let val = v.trim().to_string();
                            if key == "content-length" {
                                content_length = val.parse().unwrap_or(0);
                            }
                            headers.insert(key, val);
                        }
                    }

                    while buf.len() < header_end + content_length {
                        let n = match stream.read(&mut tmp).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&tmp[..n]);
                    }

                    let body = buf
                        [header_end..header_end + content_length.min(buf.len() - header_end)]
                        .to_vec();
                    recorded.lock().await.push(RecordedRequest {
                        method: method.clone(),
                        path: path.clone(),
                        headers,
                        body,
                    });

                    if String::from_utf8_lossy(&recorded.lock().await.last().unwrap().body)
                        .contains("slow-model")
                    {
                        tokio::time::sleep(Duration::from_millis(600)).await;
                    }

                    let (status, resp_body) = if method == "POST"
                        && path == "/v1beta/models/gemini-2.5-flash-image:generateContent"
                    {
                        (
                            "200 OK",
                            json!({
                                "candidates": [{
                                    "content": {
                                        "parts": [
                                            { "text": "Painted in Studio Ghibli watercolor style." },
                                            {
                                                "inlineData": {
                                                    "mimeType": "image/png",
                                                    "data": OUTPUT_PNG_B64
                                                }
                                            }
                                        ]
                                    }
                                }]
                            })
                            .to_string(),
                        )
                    } else if method == "POST" && path == "/v1/images/edits" {
                        (
                            "200 OK",
                            json!({
                                "output_format": "png",
                                "data": [{ "b64_json": OUTPUT_PNG_B64 }]
                            })
                            .to_string(),
                        )
                    } else if method == "POST" && path == "/v1/images/generations" {
                        (
                            "200 OK",
                            json!({
                                "output_format": "png",
                                "data": [{ "b64_json": OUTPUT_PNG_B64 }]
                            })
                            .to_string(),
                        )
                    } else if method == "POST"
                        && path == "/v1beta/models/error-model:generateContent"
                    {
                        (
                            "401 Unauthorized",
                            json!({
                                "error": { "message": "Invalid key test-secret-key" }
                            })
                            .to_string(),
                        )
                    } else {
                        (
                            "404 Not Found",
                            json!({ "error": { "message": format!("Not found: {path}") } })
                                .to_string(),
                        )
                    };

                    let response = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });

        (format!("http://127.0.0.1:{}", addr.port()), recorded)
    }

    fn temp_test_dir(label: &str) -> PathBuf {
        let (_, suffix) = format_timestamp_and_suffix();
        let dir = std::env::temp_dir().join(format!(
            "vicuna-mcp-image-edit-test-{label}-{}-{suffix}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn mcp_initialize_ping_and_tools_list() {
        let client = reqwest::Client::new();
        let cfg = Config {
            gemini_api_key: None,
            openai_api_key: None,
            gemini_api_base: DEFAULT_GEMINI_BASE.to_string(),
            openai_api_base: DEFAULT_OPENAI_BASE.to_string(),
        };

        let init = handle_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2024-11-05" }
            })
            .to_string(),
            &client,
            &cfg,
            &Jobs::default(),
        )
        .await
        .unwrap();

        assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(
            init["result"]["serverInfo"]["name"],
            "vicuna-mcp-image-edit"
        );
        assert_eq!(
            init["result"]["serverInfo"]["version"],
            env!("CARGO_PKG_VERSION")
        );
        assert!(init["result"]["capabilities"]["tools"].is_object());

        let notif = handle_line(
            &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string(),
            &client,
            &cfg,
            &Jobs::default(),
        )
        .await;
        assert!(notif.is_none());

        let ping = handle_line(
            &json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }).to_string(),
            &client,
            &cfg,
            &Jobs::default(),
        )
        .await
        .unwrap();
        assert_eq!(ping["result"], json!({}));

        let list = handle_line(
            &json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }).to_string(),
            &client,
            &cfg,
            &Jobs::default(),
        )
        .await
        .unwrap();
        let names: Vec<&str> = list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            vec!["edit_image", "generate_image", "get_image_result"]
        );
    }

    #[tokio::test]
    async fn missing_api_key_returns_friendly_error() {
        let client = reqwest::Client::new();
        let cfg = Config {
            gemini_api_key: None,
            openai_api_key: None,
            gemini_api_base: DEFAULT_GEMINI_BASE.to_string(),
            openai_api_base: DEFAULT_OPENAI_BASE.to_string(),
        };

        let dir = temp_test_dir("missing-key");
        let input_path = dir.join("photo.png");
        std::fs::write(&input_path, BASE64.decode(INPUT_PNG_B64).unwrap()).unwrap();

        let edit_res = handle_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "edit_image",
                    "arguments": {
                        "image_path": input_path.to_str().unwrap(),
                        "prompt": "Convert this photo into Studio Ghibli watercolor anime art"
                    }
                }
            })
            .to_string(),
            &client,
            &cfg,
            &Jobs::default(),
        )
        .await
        .unwrap();

        assert_eq!(edit_res["result"]["isError"], true);
        let msg = edit_res["result"]["content"][0]["text"].as_str().unwrap();
        assert!(msg.contains("Settings -> Plugins -> Image Studio -> Keys"));

        let gen_res = handle_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "generate_image",
                    "arguments": { "prompt": "A peaceful hillside cottage" }
                }
            })
            .to_string(),
            &client,
            &cfg,
            &Jobs::default(),
        )
        .await
        .unwrap();

        assert_eq!(gen_res["result"]["isError"], true);
        let msg = gen_res["result"]["content"][0]["text"].as_str().unwrap();
        assert!(msg.contains("Settings -> Plugins -> Image Studio -> Keys"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn gemini_edit_and_generate_save_png_and_return_blocks() {
        let (base_url, recorded) = start_mock_server().await;
        let client = reqwest::Client::new();
        let cfg = Config {
            gemini_api_key: Some("test-gemini-key".to_string()),
            openai_api_key: None,
            gemini_api_base: base_url,
            openai_api_base: DEFAULT_OPENAI_BASE.to_string(),
        };

        let dir = temp_test_dir("gemini");
        let input_path = dir.join("photo.png");
        let edit_out = dir.join("gemini-edited.png");
        let gen_out = dir.join("gemini-generated.png");
        std::fs::write(&input_path, BASE64.decode(INPUT_PNG_B64).unwrap()).unwrap();

        let edit_res = handle_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "edit_image",
                    "arguments": {
                        "image_path": input_path.to_str().unwrap(),
                        "prompt": "Convert this photo into Studio Ghibli watercolor anime art",
                        "output_path": edit_out.to_str().unwrap()
                    }
                }
            })
            .to_string(),
            &client,
            &cfg,
            &Jobs::default(),
        )
        .await
        .unwrap();

        assert_ne!(edit_res["result"]["isError"], true);
        let content = edit_res["result"]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "text");
        let text = content[0]["text"].as_str().unwrap();
        assert!(text.contains(edit_out.to_str().unwrap()));
        assert!(text.contains("show_image"));
        assert_eq!(content[1]["type"], "image");
        assert_eq!(content[1]["mimeType"], "image/png");
        assert_eq!(content[1]["data"], OUTPUT_PNG_B64);
        assert_eq!(
            std::fs::read(&edit_out).unwrap(),
            BASE64.decode(OUTPUT_PNG_B64).unwrap()
        );

        let gen_res = handle_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "generate_image",
                    "arguments": {
                        "prompt": "A cozy lakeside train station at sunset",
                        "output_path": gen_out.to_str().unwrap()
                    }
                }
            })
            .to_string(),
            &client,
            &cfg,
            &Jobs::default(),
        )
        .await
        .unwrap();

        assert_ne!(gen_res["result"]["isError"], true);
        assert_eq!(gen_res["result"]["content"][1]["data"], OUTPUT_PNG_B64);
        assert_eq!(
            std::fs::read(&gen_out).unwrap(),
            BASE64.decode(OUTPUT_PNG_B64).unwrap()
        );

        let reqs = recorded.lock().await;
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].method, "POST");
        assert_eq!(
            reqs[0].path,
            "/v1beta/models/gemini-2.5-flash-image:generateContent"
        );
        assert_eq!(
            reqs[0].headers.get("x-goog-api-key").map(String::as_str),
            Some("test-gemini-key")
        );
        let edit_body: Value = serde_json::from_slice(&reqs[0].body).unwrap();
        assert_eq!(
            edit_body["generationConfig"]["responseModalities"],
            json!(["IMAGE", "TEXT"])
        );
        assert_eq!(
            edit_body["contents"][0]["parts"][1]["inlineData"]["mimeType"],
            "image/png"
        );
        assert_eq!(
            edit_body["contents"][0]["parts"][1]["inlineData"]["data"],
            INPUT_PNG_B64
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn openai_edit_and_generate_save_png_and_return_blocks() {
        let (base_url, recorded) = start_mock_server().await;
        let client = reqwest::Client::new();
        let cfg = Config {
            gemini_api_key: None,
            openai_api_key: Some("test-openai-key".to_string()),
            gemini_api_base: DEFAULT_GEMINI_BASE.to_string(),
            openai_api_base: base_url,
        };

        let dir = temp_test_dir("openai");
        let input_path = dir.join("photo.png");
        let edit_out = dir.join("openai-edited.png");
        let gen_out = dir.join("openai-generated.png");
        std::fs::write(&input_path, BASE64.decode(INPUT_PNG_B64).unwrap()).unwrap();

        let edit_res = handle_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "edit_image",
                    "arguments": {
                        "image_path": input_path.to_str().unwrap(),
                        "prompt": "Convert this photo into Studio Ghibli watercolor anime art",
                        "output_path": edit_out.to_str().unwrap()
                    }
                }
            })
            .to_string(),
            &client,
            &cfg,
            &Jobs::default(),
        )
        .await
        .unwrap();

        assert_ne!(edit_res["result"]["isError"], true);
        assert_eq!(edit_res["result"]["content"][1]["data"], OUTPUT_PNG_B64);
        assert_eq!(
            std::fs::read(&edit_out).unwrap(),
            BASE64.decode(OUTPUT_PNG_B64).unwrap()
        );

        let gen_res = handle_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "generate_image",
                    "arguments": {
                        "prompt": "A misty mountain valley in watercolor",
                        "size": "1024x1024",
                        "output_path": gen_out.to_str().unwrap()
                    }
                }
            })
            .to_string(),
            &client,
            &cfg,
            &Jobs::default(),
        )
        .await
        .unwrap();

        assert_ne!(gen_res["result"]["isError"], true);
        assert_eq!(gen_res["result"]["content"][1]["data"], OUTPUT_PNG_B64);
        assert_eq!(
            std::fs::read(&gen_out).unwrap(),
            BASE64.decode(OUTPUT_PNG_B64).unwrap()
        );

        let reqs = recorded.lock().await;
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].method, "POST");
        assert_eq!(reqs[0].path, "/v1/images/edits");
        assert_eq!(
            reqs[0].headers.get("authorization").map(String::as_str),
            Some("Bearer test-openai-key")
        );
        let ct = reqs[0].headers.get("content-type").unwrap();
        assert!(ct.starts_with("multipart/form-data; boundary="));
        let multipart_str = String::from_utf8_lossy(&reqs[0].body);
        assert!(multipart_str.contains("name=\"model\"\r\n\r\ngpt-image-2.6-sunburst"));
        assert!(
            multipart_str.contains("name=\"prompt\"\r\n\r\nConvert this photo into Studio Ghibli")
        );
        assert!(multipart_str.contains("filename=\"photo.png\""));

        assert_eq!(reqs[1].method, "POST");
        assert_eq!(reqs[1].path, "/v1/images/generations");
        assert_eq!(
            reqs[1].headers.get("authorization").map(String::as_str),
            Some("Bearer test-openai-key")
        );
        let gen_body: Value = serde_json::from_slice(&reqs[1].body).unwrap();
        assert_eq!(
            gen_body,
            json!({
                "model": "gpt-image-2.6-sunburst",
                "prompt": "A misty mountain valley in watercolor",
                "size": "1024x1024"
            })
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn api_errors_return_is_error_and_redact_key() {
        let (base_url, _) = start_mock_server().await;
        let client = reqwest::Client::new();
        let cfg = Config {
            gemini_api_key: Some("test-secret-key".to_string()),
            openai_api_key: None,
            gemini_api_base: base_url,
            openai_api_base: DEFAULT_OPENAI_BASE.to_string(),
        };

        let res = handle_line(
            &json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "generate_image",
                    "arguments": {
                        "prompt": "test",
                        "model": "error-model"
                    }
                }
            })
            .to_string(),
            &client,
            &cfg,
            &Jobs::default(),
        )
        .await
        .unwrap();

        assert_eq!(res["result"]["isError"], true);
        let text = res["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("401 Unauthorized"));
        assert!(!text.contains("test-secret-key"));
        assert!(text.contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn slow_images_become_jobs_and_retries_do_not_pay_twice() {
        let (base_url, recorded) = start_mock_server().await;
        let client = reqwest::Client::new();
        let cfg = Config {
            gemini_api_key: None,
            openai_api_key: Some("test-openai-key".to_string()),
            gemini_api_base: DEFAULT_GEMINI_BASE.to_string(),
            openai_api_base: base_url,
        };
        let dir = temp_test_dir("slow");
        let out = dir.join("slow.png");
        let args = json!({
            "prompt": "A detailed city",
            "model": "slow-model",
            "output_path": out.to_str().unwrap()
        });
        let jobs = Jobs::with_wait(Duration::from_millis(100));

        for _ in 0..2 {
            let waiting = jobs
                .run("generate_image", &args, &client, &cfg)
                .await
                .unwrap();
            let text = waiting["content"][0]["text"].as_str().unwrap();
            assert!(text.contains("job_id \"img-1\""), "{text}");
            assert!(!out.exists());
        }

        let mut result = Value::Null;
        for _ in 0..50 {
            result = jobs.collect(&json!({ "job_id": "img-1" })).await.unwrap();
            if result["content"].as_array().unwrap().len() == 2 {
                break;
            }
        }
        assert_eq!(result["content"][1]["data"], OUTPUT_PNG_B64);
        assert!(out.exists());
        assert_eq!(recorded.lock().await.len(), 1);

        // Asking again once it is done makes a new image.
        let _ = jobs.run("generate_image", &args, &client, &cfg).await;
        assert_eq!(jobs.list.lock().unwrap().len(), 2);
        assert!(jobs.collect(&json!({ "job_id": "img-99" })).await.is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
