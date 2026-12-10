#[path = "loope-gui/chat.rs"]
mod chat;
#[path = "loope-compile/session_file.rs"]
mod session_file;

use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use loope::compiler::{
    CrossLink, MemoryBank, MountedDbInfo, NodeKind, OverlayPostLearner, PostLearnInput,
};
use loope::drip::ReevaluationPolicy;
use loope::graph_engine::{
    DripSession, GraphEngine, GraphOutcome, GraphQueryConfig, make_parameters,
};
use loope::knowledge::DEFAULT_DIMENSIONS;
use loope::learning::PostLearning;
use loope::parameters::LPar;
use serde::{Deserialize, Serialize};

const INDEX_HTML: &str = include_str!("loope_gui.html");
const MAX_HTTP_BYTES: usize = 2 * 1024 * 1024;

struct AppState {
    bank: MemoryBank,
    mount_ms: f64,
    demo_mode: bool,
}

#[derive(Serialize)]
struct StatusResponse {
    dimensions: usize,
    total_nodes: usize,
    mount_ms: f64,
    demo_mode: bool,
    dbs: Vec<MountedDbInfo>,
    golden_archives: Vec<(&'static str, usize)>,
    chat_lexicon: Option<(usize, usize)>,
}

#[derive(Deserialize)]
struct MountRequest {
    #[serde(default)]
    dimensions: Option<usize>,
    #[serde(default)]
    base_paths: Vec<String>,
    #[serde(default)]
    overlay_path: String,
}

#[derive(Deserialize)]
struct QueryRequest {
    query: String,
    emotion_milli: u16,
    gyro: f64,
    lpar: String,
    min_similarity_threshold: f32,
    max_anchor_weight: f32,
    style_weight: f32,
    max_hops: usize,
    locality_radius: u32,
}

#[derive(Deserialize)]
struct InjectRequest {
    title: String,
    body: String,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    kind: String,
    #[serde(default)]
    local_links: Vec<u32>,
    #[serde(default)]
    cross_links: Vec<CrossLink>,
}

fn db_name_from_path(path: &Path, fallback: &str) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback)
        .to_string()
}

fn mount_bank(
    dimensions: Option<usize>,
    base_paths: &[String],
    overlay_path: &str,
) -> Result<AppState, String> {
    let t0 = Instant::now();
    let mut bank = if base_paths.is_empty() && overlay_path.trim().is_empty() {
        MemoryBank::with_dimensions(dimensions.unwrap_or(DEFAULT_DIMENSIONS))
            .map_err(|e| e.to_string())?
    } else if let Some(d) = dimensions {
        MemoryBank::with_dimensions(d).map_err(|e| e.to_string())?
    } else {
        MemoryBank::default()
    };

    for spec in base_paths.iter().filter(|s| !s.trim().is_empty()) {
        bank.mount_base_spec(spec)
            .map_err(|e| format!("failed to mount base DB '{spec}': {e}"))?;
    }

    let ov = overlay_path.trim();
    if !ov.is_empty() {
        let name = db_name_from_path(Path::new(ov), "overlay");
        bank.mount_overlay_file(name, Path::new(ov))
            .map_err(|e| format!("failed to mount overlay DB '{ov}': {e}"))?;
    } else {
        bank.mount_overlay_memory("overlay")
            .map_err(|e| e.to_string())?;
    }

    let mount_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(AppState {
        bank,
        mount_ms,
        demo_mode: false,
    })
}

fn build_demo_state(dimensions: usize) -> Result<AppState, String> {
    let t0 = Instant::now();
    let mut bank = MemoryBank::with_dimensions(dimensions).map_err(|e| e.to_string())?;
    bank.mount_overlay_memory("overlay")
        .map_err(|e| e.to_string())?;
    let mut post = OverlayPostLearner::default();
    let _ = post.post_learn(
        &mut bank,
        PostLearnInput {
            title: "LoopE".into(),
            body: "LoopE は非Top-K 特徴索引・関連エッジ・物理近接配置と複数 `.loope` マウント（既存記憶DB＋追加記憶DB）で推論する省メモリ・省電力アーキテクチャです。".into(),
            prompt: "LoopE とは何ですか？".into(),
            kind: NodeKind::Concept,
            local_links: Vec::new(),
            cross_links: Vec::new(),
        },
    );
    let _ = post.post_learn(
        &mut bank,
        PostLearnInput {
            title: "追加記憶DB (PostLearning / INJECT)".into(),
            body: "既存記憶DBを書き換えず、同じ次元数 D の追加記憶DBへ新規ノードとクロスリンクを即時追記して横断参照できます。".into(),
            prompt: "追加記憶DB の仕組み".into(),
            kind: NodeKind::Injected,
            local_links: vec![0],
            cross_links: Vec::new(),
        },
    );
    Ok(AppState {
        bank,
        mount_ms: t0.elapsed().as_secs_f64() * 1000.0,
        demo_mode: true,
    })
}

fn status_from_state(state: &AppState) -> StatusResponse {
    StatusResponse {
        dimensions: state.bank.dimensions(),
        total_nodes: state.bank.total_nodes(),
        mount_ms: state.mount_ms,
        demo_mode: state.demo_mode,
        dbs: state.bank.summary(),
        golden_archives: loope::golden_chat::mounted().unwrap_or_default(),
        chat_lexicon: loope::chat_lexicon::dimensions_and_terms().unwrap_or_default(),
    }
}

struct HttpRequest {
    method: String,
    path: String,
    host: Option<String>,
    origin: Option<String>,
    content_type: Option<String>,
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
    let (mut host, mut origin, mut content_type) = (None, None, None);
    for line in lines {
        let Some((name, val)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim();
        let val = val.trim();
        if name.eq_ignore_ascii_case("content-length") {
            content_length = val.parse::<usize>().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid Content-Length header")
            })?;
        } else if name.eq_ignore_ascii_case("host") {
            host = Some(val.to_ascii_lowercase());
        } else if name.eq_ignore_ascii_case("origin") {
            origin = Some(val.to_ascii_lowercase());
        } else if name.eq_ignore_ascii_case("content-type") {
            content_type = Some(val.to_ascii_lowercase());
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
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated HTTP request body",
            ));
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(content_length);

    Ok(Some(HttpRequest {
        method,
        path,
        host,
        origin,
        content_type,
        body,
    }))
}

/// ブラウザ上の別サイトからの要求を拒否する（GUI は 127.0.0.1 で待ち受けるが、
/// 任意の Web ページが `fetch` でローカルの API を呼べるため）。
/// - Host はこのサーバ自身（DNS リバインディング対策）
/// - Origin があればこのサーバ自身
/// - POST は `application/json` のみ（別サイトからはプリフライトが必要になり、
///   このサーバは CORS を許可しないので送れない）
fn check_request_origin(req: &HttpRequest, port: u16) -> Result<(), &'static str> {
    let own = [format!("127.0.0.1:{port}"), format!("localhost:{port}")];
    match req.host.as_deref() {
        Some(host) if own.iter().any(|o| o == host) => {}
        _ => return Err("forbidden host"),
    }
    if let Some(origin) = req.origin.as_deref() {
        let ok = own.iter().any(|o| origin == format!("http://{o}"));
        if !ok {
            return Err("cross-origin request rejected");
        }
    }
    if req.method == "POST"
        && !req
            .content_type
            .as_deref()
            .is_some_and(|ct| ct.split(';').next().map(str::trim) == Some("application/json"))
    {
        return Err("POST requires Content-Type: application/json");
    }
    Ok(())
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

fn execute_query(bank: &MemoryBank, req: &QueryRequest) -> Result<serde_json::Value, String> {
    serde_json::to_value(run_query(bank, req, None)?).map_err(|e| e.to_string())
}

fn run_query(
    bank: &MemoryBank,
    req: &QueryRequest,
    session: Option<&mut DripSession>,
) -> Result<GraphOutcome, String> {
    let params = make_parameters(req.emotion_milli, req.gyro)?;
    let lpar: LPar = req.lpar.parse().map_err(|e| format!("{e}"))?;
    let threshold = if req.min_similarity_threshold.is_finite() {
        req.min_similarity_threshold.clamp(0.0, 1.0)
    } else {
        0.25
    };
    let anchor_w = if req.max_anchor_weight.is_finite() {
        req.max_anchor_weight.clamp(0.0, 1.0)
    } else {
        0.75
    };
    let style_w = if req.style_weight.is_finite() {
        req.style_weight.clamp(0.0, 2.0)
    } else {
        0.25
    };
    let config = GraphQueryConfig {
        locality_radius: req.locality_radius.clamp(0, 8),
        candidate_count: 16,
        policy: ReevaluationPolicy {
            min_similarity_threshold: threshold,
            max_anchor_weight: anchor_w,
            style_weight: style_w,
        },
        max_hops: req.max_hops.min(32),
        vector_advance_blend: 0.25,
    };
    let engine = GraphEngine::new(bank);
    Ok(match session {
        Some(session) => session.ask(&engine, &req.query, &lpar, params, config),
        None => engine.run(&req.query, &lpar, params, config),
    })
}

fn chat_json(stream: &mut TcpStream, result: anyhow::Result<serde_json::Value>) -> io::Result<()> {
    match result {
        Ok(value) => write_json(stream, "200 OK", &value),
        Err(err) => write_json(
            stream,
            "400 Bad Request",
            &serde_json::json!({"error": err.to_string()}),
        ),
    }
}

fn handle_connection(
    mut stream: TcpStream,
    state: Arc<RwLock<AppState>>,
    chats: Arc<Mutex<chat::Chats>>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let Ok(Some(req)) = read_http_request(&mut stream) else {
        return;
    };
    let port = stream.local_addr().map(|a| a.port()).unwrap_or(0);
    if let Err(reason) = check_request_origin(&req, port) {
        let _ = write_json(
            &mut stream,
            "403 Forbidden",
            &serde_json::json!({ "error": reason }),
        );
        return;
    }

    let _ = match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/chat" | "/chat/") => write_http_response(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            include_bytes!("loope_chat.html"),
        ),
        ("GET", "/api/chats") => chat_json(
            &mut stream,
            chats.lock().unwrap_or_else(|e| e.into_inner()).list(),
        ),
        ("GET", path) if path.starts_with("/api/chats/") => chat_json(
            &mut stream,
            chats
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .history(&path["/api/chats/".len()..]),
        ),
        ("POST", "/api/chat") => {
            let result = serde_json::from_slice::<chat::Message>(&req.body)
                .map_err(anyhow::Error::from)
                .and_then(|msg| {
                    let guard = state.read().unwrap_or_else(|e| e.into_inner());
                    chats
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .ask(&guard.bank, msg)
                });
            chat_json(&mut stream, result)
        }
        ("GET", "/") => write_http_response(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            INDEX_HTML.as_bytes(),
        ),
        ("GET", "/api/status") => {
            let guard = state.read().unwrap_or_else(|e| e.into_inner());
            write_json(&mut stream, "200 OK", &status_from_state(&guard))
        }
        ("POST", "/api/mount") => match serde_json::from_slice::<MountRequest>(&req.body) {
            Ok(mount_req) => match mount_bank(
                mount_req.dimensions,
                &mount_req.base_paths,
                &mount_req.overlay_path,
            ) {
                Ok(new_state) => {
                    let resp = status_from_state(&new_state);
                    let mut app = state.write().unwrap_or_else(|e| e.into_inner());
                    *app = new_state;
                    chats
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .forget_runtime();
                    drop(app);
                    write_json(&mut stream, "200 OK", &resp)
                }
                Err(err) => write_json(
                    &mut stream,
                    "400 Bad Request",
                    &serde_json::json!({ "error": err }),
                ),
            },
            Err(err) => write_json(
                &mut stream,
                "400 Bad Request",
                &serde_json::json!({ "error": err.to_string() }),
            ),
        },
        ("POST", "/api/query") => match serde_json::from_slice::<QueryRequest>(&req.body) {
            Ok(q_req) => {
                let guard = state.read().unwrap_or_else(|e| e.into_inner());
                match execute_query(&guard.bank, &q_req) {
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
        ("POST", "/api/inject") => match serde_json::from_slice::<InjectRequest>(&req.body) {
            Ok(inj) => {
                let kind = match inj.kind.as_str() {
                    "concept" => NodeKind::Concept,
                    "dialogue" => NodeKind::Dialogue,
                    _ => NodeKind::Injected,
                };
                let mut guard = state.write().unwrap_or_else(|e| e.into_inner());
                let mut post = OverlayPostLearner::default();
                let res = post.post_learn(
                    &mut guard.bank,
                    PostLearnInput {
                        title: inj.title,
                        body: inj.body,
                        prompt: inj.prompt,
                        kind,
                        local_links: inj.local_links,
                        cross_links: inj.cross_links,
                    },
                );
                match res {
                    Ok(()) => write_json(
                        &mut stream,
                        "200 OK",
                        &serde_json::json!({
                            "injected_node_id": post.last_node_id,
                            "status": status_from_state(&guard),
                        }),
                    ),
                    Err(err) => write_json(
                        &mut stream,
                        "400 Bad Request",
                        &serde_json::json!({ "error": err.to_string() }),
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

struct CliConfig {
    chat_dir: PathBuf,
    port: u16,
    dimensions: Option<usize>,
    base_paths: Vec<String>,
    overlay_path: String,
}

fn parse_cli() -> Result<CliConfig, String> {
    let mut chat_dir = PathBuf::from("loope-chats");
    let mut port = 8787_u16;
    let mut dimensions: Option<usize> = None;
    let mut base_paths = Vec::new();
    let mut overlay_path = String::new();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--chat-dir" => chat_dir = PathBuf::from(args.next().ok_or("missing --chat-dir path")?),
            "--port" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing value for --port".to_string())?;
                port = val
                    .parse()
                    .map_err(|_| format!("invalid port number: {val}"))?;
            }
            "--dim" | "-d" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing value for --dim".to_string())?;
                dimensions = Some(val.parse().map_err(|_| format!("invalid dim: {val}"))?);
            }
            "--db" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing value for --db".to_string())?;
                base_paths.push(val);
            }
            "--overlay" => {
                overlay_path = args
                    .next()
                    .ok_or_else(|| "missing value for --overlay".to_string())?;
            }
            other => base_paths.push(other.to_string()),
        }
    }

    Ok(CliConfig {
        chat_dir,
        port,
        dimensions,
        base_paths,
        overlay_path,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_cli()?;
    let started = Instant::now();
    let golden = loope::golden_chat::mounted()?;
    loope::chat_lexicon::dimensions_and_terms()?;
    let mut initial_state = if golden.is_empty() && cli.base_paths.is_empty() && cli.overlay_path.is_empty() {
        build_demo_state(cli.dimensions.unwrap_or(DEFAULT_DIMENSIONS))?
    } else {
        mount_bank(cli.dimensions, &cli.base_paths, &cli.overlay_path)?
    };

    initial_state.mount_ms = started.elapsed().as_secs_f64() * 1000.0;
    let status = status_from_state(&initial_state);
    println!(
        "LoopE Studio GUI listening on http://127.0.0.1:{} ({}D f32, {} mounted DBs, {} total nodes, mount={:.2}ms)",
        cli.port,
        status.dimensions,
        status.dbs.len() + golden.len(),
        status.total_nodes,
        status.mount_ms
    );

    let chats = Arc::new(Mutex::new(chat::Chats::new(cli.chat_dir)));
    let shared = Arc::new(RwLock::new(initial_state));
    let listener = TcpListener::bind(("127.0.0.1", cli.port))?;

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let state = Arc::clone(&shared);
                let chats = Arc::clone(&chats);
                thread::spawn(move || handle_connection(stream, state, chats));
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
    fn demo_bank_queries_and_live_injects_into_overlay() {
        let mut state = build_demo_state(DEFAULT_DIMENSIONS).unwrap();
        let res = execute_query(
            &state.bank,
            &QueryRequest {
                query: "LoopE とは何ですか？".into(),
                emotion_milli: 3_000,
                gyro: 7.5,
                lpar: "6".into(),
                min_similarity_threshold: 0.20,
                max_anchor_weight: 0.70,
                style_weight: 0.25,
                max_hops: 3,
                locality_radius: 2,
            },
        )
        .unwrap();
        assert_eq!(res["status"], "Output");

        let mut post = OverlayPostLearner::default();
        post.post_learn(
            &mut state.bank,
            PostLearnInput {
                title: "富士山".into(),
                body: "標高3776メートルの活火山。".into(),
                prompt: String::new(),
                kind: NodeKind::Injected,
                local_links: Vec::new(),
                cross_links: Vec::new(),
            },
        )
        .unwrap();

        let fuji = execute_query(
            &state.bank,
            &QueryRequest {
                query: "富士山 活火山".into(),
                emotion_milli: 2_500,
                gyro: 8.0,
                lpar: "6".into(),
                min_similarity_threshold: 0.20,
                max_anchor_weight: 0.70,
                style_weight: 0.25,
                max_hops: 2,
                locality_radius: 2,
            },
        )
        .unwrap();
        assert_eq!(fuji["status"], "Output");
        assert!(fuji["assembled_text"].as_str().unwrap().contains("富士山"));
    }
}
