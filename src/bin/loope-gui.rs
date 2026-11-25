use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::Instant;

use loope::chat::{ChatEngine, GenerateRequest};
use loope::knowledge::MERGED_DIMENSIONS;
use loope::merge::{DialogueAsset, load_merged_file, merge_databases};
use loope::vector_compiler::{ArticleCodec, ArticleDb};
use serde::{Deserialize, Serialize};

const INDEX_HTML: &str = include_str!("loope_gui.html");
const DEFAULT_FACT_PATH: &str = "/home/yuki/workspace/loope-assets/.loope/articles-sample.loope";
const DEFAULT_STYLE_PATH: &str = "/home/yuki/workspace/loope-assets/.loope/hf-tinychat_conversations-bfef7cdd567f/dialogue.loope";
const MAX_HTTP_BYTES: usize = 2 * 1024 * 1024;

struct AppState {
    mode: String,
    merged_path: String,
    fact_path: String,
    dialogue_path: String,
    engine: ChatEngine,
    load_ms: f64,
    merge_ms: f64,
    fallback_mode: bool,
}

#[derive(Serialize)]
struct StatusResponse {
    dimensions: usize,
    mode: String,
    merged_path: String,
    fact_path: String,
    dialogue_path: String,
    fact_count: usize,
    dialogue_count: usize,
    style_count: usize,
    total_count: usize,
    load_ms: f64,
    merge_ms: f64,
    fallback_mode: bool,
}

#[derive(Deserialize)]
struct LoadRequest {
    #[serde(default)]
    merged_path: String,
    #[serde(default)]
    fact_path: String,
    #[serde(default)]
    dialogue_path: String,
}

fn load_from_merged(merged_path: &str) -> Result<AppState, String> {
    let t0 = Instant::now();
    let (db, query_space) = load_merged_file(Path::new(merged_path))
        .map_err(|e| format!("failed to load merged DB '{merged_path}': {e}"))?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(AppState {
        mode: "merged-file".to_string(),
        merged_path: merged_path.to_string(),
        fact_path: String::new(),
        dialogue_path: String::new(),
        engine: ChatEngine::new(db, query_space),
        load_ms,
        merge_ms: 0.0,
        fallback_mode: false,
    })
}

fn load_and_merge(fact_path: &str, dialogue_path: &str) -> Result<AppState, String> {
    let t0 = Instant::now();
    let fact_db = ArticleDb::load(Path::new(fact_path), &ArticleCodec)
        .map_err(|e| format!("failed to load fact DB '{fact_path}': {e}"))?;
    let dialogue_asset = DialogueAsset::load(Path::new(dialogue_path))
        .map_err(|e| format!("failed to load dialogue DB '{dialogue_path}': {e}"))?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let (merged_db, query_space, _) = merge_databases(&fact_db, &dialogue_asset)
        .map_err(|e| format!("failed to merge 256+256 -> 512 DB: {e}"))?;
    let merge_ms = t1.elapsed().as_secs_f64() * 1000.0;

    Ok(AppState {
        mode: "live-merged".to_string(),
        merged_path: String::new(),
        fact_path: fact_path.to_string(),
        dialogue_path: dialogue_path.to_string(),
        engine: ChatEngine::new(merged_db, query_space),
        load_ms,
        merge_ms,
        fallback_mode: false,
    })
}

fn build_fallback_state() -> AppState {
    let t0 = Instant::now();
    let engine = ChatEngine::fallback();
    let merge_ms = t0.elapsed().as_secs_f64() * 1000.0;
    AppState {
        mode: "fallback".to_string(),
        merged_path: String::new(),
        fact_path: String::new(),
        dialogue_path: String::new(),
        engine,
        load_ms: 0.0,
        merge_ms,
        fallback_mode: true,
    }
}

fn status_from_state(state: &AppState) -> StatusResponse {
    let (fact_count, dialogue_count, style_count) = state.engine.counts();
    StatusResponse {
        dimensions: MERGED_DIMENSIONS,
        mode: state.mode.clone(),
        merged_path: state.merged_path.clone(),
        fact_path: state.fact_path.clone(),
        dialogue_path: state.dialogue_path.clone(),
        fact_count,
        dialogue_count,
        style_count,
        total_count: fact_count + dialogue_count + style_count,
        load_ms: state.load_ms,
        merge_ms: state.merge_ms,
        fallback_mode: state.fallback_mode,
    }
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> io::Result<Option<HttpRequest>> {
    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            if buffer.is_empty() {
                return Ok(None);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "incomplete HTTP header",
            ));
        }
        buffer.extend_from_slice(&chunk[..n]);
        if let Some(pos) = find_subsequence(&buffer, b"\r\n\r\n") {
            break pos + 4;
        }
        if buffer.len() > MAX_HTTP_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HTTP header too large",
            ));
        }
    };

    let header_text = String::from_utf8_lossy(&buffer[..header_end]);
    let mut lines = header_text.lines();
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_string();
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or("/").to_string();

    let mut content_length = 0_usize;
    for line in lines {
        if let Some((name, val)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = val.trim().parse().unwrap_or(0);
        }
    }
    if content_length > MAX_HTTP_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "HTTP body too large",
        ));
    }

    let mut body = buffer[header_end..].to_vec();
    while body.len() < content_length {
        let remaining = content_length - body.len();
        let to_read = remaining.min(chunk.len());
        let n = stream.read(&mut chunk[..to_read])?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(content_length);

    Ok(Some(HttpRequest { method, path, body }))
}

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_json<T: Serialize>(stream: &mut TcpStream, status: &str, value: &T) -> io::Result<()> {
    let body = serde_json::to_vec(value)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    write_http_response(stream, status, "application/json; charset=utf-8", &body)
}

fn handle_connection(mut stream: TcpStream, state: Arc<RwLock<AppState>>) {
    let Ok(Some(req)) = read_http_request(&mut stream) else {
        return;
    };

    let _ = match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => write_http_response(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            INDEX_HTML.as_bytes(),
        ),
        ("GET", "/api/status") => {
            let guard = state.read().expect("state lock");
            write_json(&mut stream, "200 OK", &status_from_state(&guard))
        }
        ("POST", "/api/load") => match serde_json::from_slice::<LoadRequest>(&req.body) {
            Ok(load_req) => {
                let loaded = if !load_req.merged_path.trim().is_empty() {
                    load_from_merged(load_req.merged_path.trim())
                } else {
                    load_and_merge(load_req.fact_path.trim(), load_req.dialogue_path.trim())
                };
                match loaded {
                    Ok(new_state) => {
                        let resp = status_from_state(&new_state);
                        *state.write().expect("state lock") = new_state;
                        write_json(&mut stream, "200 OK", &resp)
                    }
                    Err(err) => write_json(
                        &mut stream,
                        "400 Bad Request",
                        &serde_json::json!({ "error": err }),
                    ),
                }
            }
            Err(err) => write_json(
                &mut stream,
                "400 Bad Request",
                &serde_json::json!({ "error": err.to_string() }),
            ),
        },
        ("POST", "/api/generate") => match serde_json::from_slice::<GenerateRequest>(&req.body) {
            Ok(gen_req) => {
                let guard = state.read().expect("state lock");
                match guard.engine.generate(&gen_req) {
                    Ok(resp) => write_json(&mut stream, "200 OK", &resp),
                    Err(err) => write_json(
                        &mut stream,
                        "400 Bad Request",
                        &serde_json::json!({ "error": err }),
                    ),
                }
            }
            Err(err) => write_json(
                &mut stream,
                "400 Bad Request",
                &serde_json::json!({ "error": err.to_string() }),
            ),
        },
        _ => write_json(
            &mut stream,
            "404 Not Found",
            &serde_json::json!({ "error": "not found" }),
        ),
    };
}

enum CliTarget {
    Auto,
    Merged(String),
    Pair(String, String),
}

fn parse_cli() -> Result<(u16, CliTarget), String> {
    let mut port = 8787_u16;
    let mut positional = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--port" {
            let val = args
                .next()
                .ok_or_else(|| "missing value for --port".to_string())?;
            port = val
                .parse()
                .map_err(|_| format!("invalid port number: {val}"))?;
        } else {
            positional.push(arg);
        }
    }
    match positional.as_slice() {
        [] => Ok((port, CliTarget::Auto)),
        [merged] => Ok((port, CliTarget::Merged(merged.clone()))),
        [fact, dialogue] => Ok((port, CliTarget::Pair(fact.clone(), dialogue.clone()))),
        _ => Err(
            "usage: loope-gui [--port PORT] [MERGED_512.loope | FACT.loope DIALOGUE.loope]"
                .to_string(),
        ),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (port, target) = parse_cli()?;

    let initial_state = match target {
        CliTarget::Merged(path) => load_from_merged(&path)?,
        CliTarget::Pair(fact, dialogue) => load_and_merge(&fact, &dialogue)?,
        CliTarget::Auto
            if Path::new(DEFAULT_FACT_PATH).exists() && Path::new(DEFAULT_STYLE_PATH).exists() =>
        {
            load_and_merge(DEFAULT_FACT_PATH, DEFAULT_STYLE_PATH)?
        }
        CliTarget::Auto => build_fallback_state(),
    };

    let status = status_from_state(&initial_state);
    println!(
        "LoopE Studio GUI listening on http://127.0.0.1:{port} (512-dim LoopeDb: {} total = {} Fact + {} Dialogue + {} Style, mode={})",
        status.total_count,
        status.fact_count,
        status.dialogue_count,
        status.style_count,
        status.mode
    );

    let shared = Arc::new(RwLock::new(initial_state));
    let listener = TcpListener::bind(("127.0.0.1", port))?;

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let state = Arc::clone(&shared);
                thread::spawn(move || handle_connection(stream, state));
            }
            Err(err) => eprintln!("connection error: {err}"),
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_512_fallback_handles_dialogue_fact_epar_and_break() {
        let state = build_fallback_state();

        // Conversational query hits Dialogue subspace [256..512], not Fact records.
        let who = state
            .engine
            .generate(&GenerateRequest {
                query: "Who are you?".into(),
                emotion_milli: 3_500,
                gyro: 8.5,
                lpar: "10".into(),
                min_similarity_threshold: 0.25,
                max_anchor_weight: 0.85,
                style_weight: 0.50,
                top_k: 8,
                allow_drift_candidate: true,
            })
            .unwrap();
        assert_eq!(who.outcome, "Output");
        assert_eq!(who.winning_lane, "Dialogue");
        assert!(who.generated_text.contains("LoopE"));

        // Fact query hits Fact subspace [0..256] and reflects E-par style.
        let calm = state
            .engine
            .generate(&GenerateRequest {
                query: "Japanese currency sen coin yen".into(),
                emotion_milli: 1_000,
                gyro: 9.0,
                lpar: "10".into(),
                min_similarity_threshold: 0.25,
                max_anchor_weight: 0.85,
                style_weight: 0.50,
                top_k: 8,
                allow_drift_candidate: true,
            })
            .unwrap();
        assert_eq!(calm.outcome, "Output");
        assert_eq!(calm.winning_lane, "Fact");
        assert!(calm.generated_text.starts_with("Certainly."));
        assert!(calm.generated_text.contains("1 sen coin"));

        // Unknown query triggers Break.
        let broke = state
            .engine
            .generate(&GenerateRequest {
                query: "What is Android in smartphone?".into(),
                emotion_milli: 5_000,
                gyro: 7.0,
                lpar: "10".into(),
                min_similarity_threshold: 0.25,
                max_anchor_weight: 0.85,
                style_weight: 0.50,
                top_k: 8,
                allow_drift_candidate: true,
            })
            .unwrap();
        assert_eq!(broke.outcome, "Break");
        assert_eq!(broke.winning_lane, "Break");
    }
}
