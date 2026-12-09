//! Minimal OpenAI-compatible `/v1/chat/completions` server over North-Mini,
//! so any client that speaks that API (opencode, Continue, curl) can drive
//! the real Inkwell decode loop instead of a REPL. One session, one request
//! at a time — see `inkwell_cli::northmini` for the shared model-loading and
//! decode-step logic this reuses from the REPL binary.
//!
//! Client conversation history is NOT replayed: `ChatSession` already keeps
//! its own turn history and KV cache, so only the latest `role: "user"`
//! message in the request is fed to it. Fine for a single interactive
//! client; a second concurrent client would corrupt the shared KV cache.

#[cfg(not(target_os = "macos"))]
compile_error!(
    "inkwell-server is Metal-only for now — `inkwell_cli::northmini` only exists on macOS, where `inkwell-backend-metal` is a dependency; CUDA/ROCm wiring for it isn't done yet"
);

use std::io::Write;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use inkwell_cli::northmini::{self, MAX_CONTEXT_TOKENS};
use serde::Deserialize;
use serde_json::json;
use tiny_http::{Header, Method, Response, Server};

const MODEL_NAME: &str = "north-mini";

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(default)]
    stream: bool,
    messages: Vec<ChatMessage>,
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    content: ContentField,
}

/// `OpenAI` allows `content` as a plain string or an array of `{type, text}`
/// blocks (multimodal shape) — only the text case is handled, matching what
/// text-only chat clients (opencode, curl, Continue) actually send.
#[derive(Deserialize)]
#[serde(untagged)]
enum ContentField {
    Text(String),
    Blocks(Vec<serde_json::Value>),
}

impl ContentField {
    fn as_text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Blocks(blocks) => blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join(""),
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn main() {
    let port = std::env::var("INKWELL_SERVER_PORT").unwrap_or_else(|_| "8787".to_string());
    // Loopback by default: the server has no authentication.
    let host = std::env::var("INKWELL_SERVER_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let path = northmini::default_gguf_path();
    println!("Loading North-Mini (49 layers + token_embd)...");
    let load_start = Instant::now();
    let mut session = northmini::boot(path);
    println!("  loaded in {:.2}s", load_start.elapsed().as_secs_f64());

    let server = Server::http(format!("{host}:{port}")).expect("bind HTTP server");
    println!("inkwell-server: listening on http://{host}:{port}/v1/chat/completions");

    for mut request in server.incoming_requests() {
        if request.method() != &Method::Post || request.url() != "/v1/chat/completions" {
            let _ = request.respond(Response::from_string("not found").with_status_code(404));
            continue;
        }

        let mut body = String::new();
        if std::io::Read::read_to_string(request.as_reader(), &mut body).is_err() {
            let _ = request.respond(Response::from_string("bad body").with_status_code(400));
            continue;
        }
        let parsed: Result<ChatRequest, _> = serde_json::from_str(&body);
        let chat_request = match parsed {
            Ok(r) => r,
            Err(e) => {
                let _ = request.respond(
                    Response::from_string(format!("bad request: {e}")).with_status_code(400),
                );
                continue;
            }
        };
        let Some(user_message) = chat_request
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content.as_text())
        else {
            let _ = request.respond(Response::from_string("no user message").with_status_code(400));
            continue;
        };

        let kv_position = session.kv_position();
        if kv_position >= MAX_CONTEXT_TOKENS {
            let _ = request.respond(
                Response::from_string(format!(
                    "context window full: {kv_position}/{MAX_CONTEXT_TOKENS} — restart the server for a new session"
                ))
                .with_status_code(400),
            );
            continue;
        }

        if chat_request.stream {
            stream_response(request, &mut session, &user_message);
        } else {
            let response_text = session
                .respond_streaming(&user_message, |_| {})
                .unwrap_or_else(|e| format!("[generation error: {e}]"));
            let payload = json!({
                "id": "chatcmpl-inkwell",
                "object": "chat.completion",
                "created": unix_now(),
                "model": MODEL_NAME,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": response_text},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            });
            let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..])
                .expect("static header");
            let _ = request.respond(Response::from_string(payload.to_string()).with_header(header));
        }
    }

    session.shutdown();
}

/// Writes an OpenAI-style SSE stream directly to the raw connection, one
/// chunk per generated token — reuses `ChatSession`'s existing per-token
/// callback instead of buffering the whole response first.
fn stream_response(
    request: tiny_http::Request,
    session: &mut northmini::NorthMiniSession,
    user_message: &str,
) {
    let mut writer = request.into_writer();
    let write_headers = || {
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n".to_vec()
    };
    if writer.write_all(&write_headers()).is_err() {
        return;
    }

    let send_chunk =
        |writer: &mut dyn Write, delta_json: serde_json::Value, finish_reason: Option<&str>| {
            let payload = json!({
                "id": "chatcmpl-inkwell",
                "object": "chat.completion.chunk",
                "created": unix_now(),
                "model": MODEL_NAME,
                "choices": [{"index": 0, "delta": delta_json, "finish_reason": finish_reason}],
            });
            let _ = write!(writer, "data: {payload}\n\n");
            let _ = writer.flush();
        };

    send_chunk(writer.as_mut(), json!({"role": "assistant"}), None);

    let result = session.respond_streaming(user_message, |delta| {
        send_chunk(writer.as_mut(), json!({"content": delta}), None);
    });

    if let Err(e) = result {
        send_chunk(
            writer.as_mut(),
            json!({"content": format!("\n[generation error: {e}]")}),
            None,
        );
    }
    send_chunk(writer.as_mut(), json!({}), Some("stop"));
    let _ = writer.write_all(b"data: [DONE]\n\n");
    let _ = writer.flush();
}
