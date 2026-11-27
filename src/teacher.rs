//! ローカル LLM（LM Studio / OpenAI 互換 API、例: `openai/gpt-oss-20b`）を用いた
//! 純粋 Rust・レジューム対応の「教師ありコンパイル」モジュール。
//!
//! 外部 HTTP クレートや Python を一切使わず、`std::net::TcpStream` のみで
//! `127.0.0.1:1234/v1/chat/completions` と通信し、各レコードに対して:
//! - 教師カテゴリ（`supervised_category`）
//! - 抽象概念・関連語（`concepts`）
//! - 文脈ベースの感情・表現強度（`emotion_milli`: 0..=10_000）
//! - 品質スコア（`quality`: 1..=5、ノイズ排除用）
//! - 簡潔な要点（`summary`、任意）
//!
//! を付与した中間 `.jsqnl` を1件ずつフラッシュ追記保存する。

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::compiler::{
    CompileOptions, CompileReport, CompilerProfile, ConceptRule, MemoryBank, MountLang, NodeKind,
    SourceItem, collect_source_items_limited, compile_paths_to_binary_with_profile,
    detect_query_language, sample_representative_items,
};
use crate::graph_engine::{GraphEngine, GraphOutcome, GraphQueryConfig, make_parameters};
use crate::parameters::LPar;

/// 教師ありコンパイルの設定。
#[derive(Debug, Clone)]
pub struct SuperviseConfig {
    /// LM Studio 等のローカル HTTP エンドポイント（例: `"127.0.0.1:1234"`）。
    pub endpoint: String,
    /// 使用するモデル ID（例: `"openai/gpt-oss-20b"`）。
    pub model: String,
    /// 処理件数上限（`None` でソース全件）。
    pub limit: Option<usize>,
    /// 並列リクエスト数（LM Studio の `--parallel` に合わせる、既定: 2）。
    pub concurrency: usize,
    /// 応答生成の最大トークン数。
    pub max_tokens: u32,
    /// 1リクエストあたりのタイムアウト秒数。
    pub timeout_secs: u64,
}

impl Default for SuperviseConfig {
    fn default() -> Self {
        Self {
            endpoint: "127.0.0.1:1234".to_string(),
            model: "openai/gpt-oss-20b".to_string(),
            limit: Some(100),
            concurrency: 2,
            max_tokens: 384,
            timeout_secs: 120,
        }
    }
}

/// 教師モデルが1レコードに付与する構造化ラベル。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeacherLabel {
    pub category: String,
    #[serde(default)]
    pub concepts: Vec<String>,
    #[serde(default = "default_emotion_milli")]
    pub emotion_milli: u16,
    #[serde(default = "default_quality")]
    pub quality: u8,
    #[serde(default)]
    pub summary: String,
}

fn default_emotion_milli() -> u16 {
    2_500
}

fn default_quality() -> u8 {
    3
}

/// 教師済み `.jsqnl`（1行1JSON）として永続化するレコード形式。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupervisedJsqnlRow {
    pub supervised_v1: bool,
    pub external_id: u64,
    pub kind: NodeKind,
    pub title: String,
    #[serde(default)]
    pub prompt: String,
    pub body: String,
    #[serde(default)]
    pub entity_keys: Vec<String>,
    #[serde(default)]
    pub link_keys: Vec<String>,
    #[serde(default)]
    pub sequence_group: Option<String>,
    pub supervised_category: String,
    #[serde(default)]
    pub concepts: Vec<String>,
    pub emotion_milli: u16,
    pub quality: u8,
}

/// 教師ありアノテーション工程の統計レポート。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuperviseReport {
    pub model: String,
    pub endpoint: String,
    pub total_candidates: usize,
    pub skipped_already_done: usize,
    pub newly_supervised: usize,
    pub failed: usize,
    pub elapsed_ms: f64,
    pub avg_ms_per_item: f64,
}

/// 入力ソース群を読み込み、ローカル GPT-OSS 20B で教師ラベルを付与しながら
/// レジューム可能な `.jsqnl` ファイルへ追記保存する。
pub fn supervise_sources_to_jsqnl(
    inputs: &[&Path],
    supervised_jsqnl_path: &Path,
    config: &SuperviseConfig,
) -> io::Result<SuperviseReport> {
    let t0 = Instant::now();

    // 1. 既存の教師済み .jsqnl から処理済み external_id を読み込む（レジューム対応）
    let mut done_ids = HashSet::<u64>::new();
    let file_existed = supervised_jsqnl_path.exists();
    if file_existed {
        let file = File::open(supervised_jsqnl_path)?;
        let reader = BufReader::new(file);
        for line in reader.lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("--") || !trimmed.starts_with('{') {
                continue;
            }
            if let Ok(row) = serde_json::from_str::<SupervisedJsqnlRow>(trimmed) {
                done_ids.insert(row.external_id);
            }
        }
    }

    // 2. 入力ソースから対象アイテムを読み出す
    let mut all_items = Vec::new();
    for &path in inputs {
        collect_source_items_limited(path, config.limit, true, &mut all_items)?;
    }
    let total_candidates = all_items.len();

    let mut pending = Vec::new();
    let mut skipped_already_done = 0_usize;
    for item in all_items {
        if done_ids.contains(&item.external_id) {
            skipped_already_done += 1;
        } else {
            pending.push(item);
        }
    }

    let mut out_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(supervised_jsqnl_path)?;
    if !file_existed || out_file.metadata()?.len() == 0 {
        writeln!(out_file, "-- JSQNL: 1")?;
        writeln!(
            out_file,
            "-- SCHEMA: supervised (external_id INT PRIMARY KEY, kind TEXT, title TEXT, prompt TEXT, body TEXT, supervised_category TEXT, concepts JSON, emotion_milli INT, quality INT)"
        )?;
        out_file.flush()?;
    }

    let writer = Arc::new(Mutex::new(out_file));
    let queue = Arc::new(Mutex::new(pending.into_iter()));
    let stats = Arc::new(Mutex::new((0_usize, 0_usize))); // (ok, fail)
    let workers = config.concurrency.clamp(1, 8);

    thread::scope(|scope| {
        for worker_id in 0..workers {
            let writer = Arc::clone(&writer);
            let queue = Arc::clone(&queue);
            let stats = Arc::clone(&stats);
            let cfg = config.clone();

            scope.spawn(move || {
                loop {
                    let next_item = {
                        let mut guard = queue.lock().unwrap_or_else(|e| e.into_inner());
                        guard.next()
                    };
                    let Some(item) = next_item else {
                        break;
                    };

                    match label_single_item(&cfg, &item) {
                        Ok(label) => {
                            let final_body =
                                if item.kind == NodeKind::Concept && !label.summary.is_empty() {
                                    // 元の本文を保ちつつ要点も参照できるよう本文はそのまま維持
                                    item.body.clone()
                                } else {
                                    item.body.clone()
                                };
                            let row = SupervisedJsqnlRow {
                                supervised_v1: true,
                                external_id: item.external_id,
                                kind: item.kind,
                                title: item.title,
                                prompt: item.prompt,
                                body: final_body,
                                entity_keys: item.entity_keys,
                                link_keys: item.link_keys,
                                sequence_group: item.sequence_group,
                                supervised_category: label.category,
                                concepts: label.concepts,
                                emotion_milli: label.emotion_milli.min(10_000),
                                quality: label.quality.clamp(1, 5),
                            };
                            if let Ok(line) = serde_json::to_string(&row) {
                                let mut w = writer.lock().unwrap_or_else(|e| e.into_inner());
                                let _ = writeln!(w, "{line}");
                                let _ = w.flush();
                            }
                            let mut st = stats.lock().unwrap_or_else(|e| e.into_inner());
                            st.0 += 1;
                            let done = st.0;
                            if done.is_multiple_of(10) {
                                eprintln!(
                                    "[loope-supervise] worker={worker_id} supervised {done} items ({:.1}s elapsed)...",
                                    t0.elapsed().as_secs_f64()
                                );
                            }
                        }
                        Err(err) => {
                            eprintln!(
                                "[loope-supervise] worker={worker_id} item {} failed: {err}",
                                item.external_id
                            );
                            let mut st = stats.lock().unwrap_or_else(|e| e.into_inner());
                            st.1 += 1;
                        }
                    }
                }
            });
        }
    });

    let (newly_supervised, failed) = *stats.lock().unwrap_or_else(|e| e.into_inner());
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let avg_ms_per_item = if newly_supervised > 0 {
        elapsed_ms / newly_supervised as f64
    } else {
        0.0
    };

    Ok(SuperviseReport {
        model: config.model.clone(),
        endpoint: config.endpoint.clone(),
        total_candidates,
        skipped_already_done,
        newly_supervised,
        failed,
        elapsed_ms,
        avg_ms_per_item,
    })
}

fn label_single_item(config: &SuperviseConfig, item: &SourceItem) -> io::Result<TeacherLabel> {
    let kind_str = match item.kind {
        NodeKind::Concept => "knowledge_article",
        NodeKind::Dialogue => "dialogue_turn",
        NodeKind::Injected => "injected_note",
    };
    let clipped_body = clip_chars(&item.body, 700);
    let clipped_prompt = clip_chars(&item.prompt, 240);

    let system_prompt = "You are a strict structured-data compiler for the LoopE knowledge graph. \
Return ONLY a single compact JSON object with keys: \
\"category\" (short hierarchical category in the same language as the input, e.g. \"地理/山岳\" or \"日常/挨拶\" or \"Science/Physics\"), \
\"concepts\" (array of 3 to 6 concise related concept keywords in the input's language), \
\"emotion_milli\" (integer 0 to 10000: 1000=dry/factual, 3000=polite/neutral, 6000=friendly/warm, 9000=excited/emotional), \
\"quality\" (integer 1 to 5: 1=empty/nonsense/broken, 2=too vague like 'そうですね...', 3=usable, 4=good, 5=clear and informative). \
Output valid JSON only, no markdown fences, no commentary.";

    let user_prompt = if item.prompt.is_empty() {
        format!(
            "kind: {kind_str}\ntitle: {}\nbody: {}",
            item.title, clipped_body
        )
    } else {
        format!("kind: {kind_str}\nprompt: {clipped_prompt}\nresponse: {clipped_body}")
    };

    let req_body = serde_json::json!({
        "model": config.model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ],
        "temperature": 0.1,
        "max_tokens": config.max_tokens,
        "reasoning_effort": "low",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "loope_teacher_label",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "category": { "type": "string" },
                        "concepts": {
                            "type": "array",
                            "items": { "type": "string" }
                        },
                        "emotion_milli": { "type": "integer", "minimum": 0, "maximum": 10000 },
                        "quality": { "type": "integer", "minimum": 1, "maximum": 5 }
                    },
                    "required": ["category", "concepts", "emotion_milli", "quality"],
                    "additionalProperties": false
                }
            }
        }
    });

    let response_json = post_json_http(
        &config.endpoint,
        "/v1/chat/completions",
        &req_body,
        Duration::from_secs(config.timeout_secs),
    )?;

    let content = response_json
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("missing choices[0].message.content in response: {response_json}"),
            )
        })?;

    parse_teacher_label(content)
}

/// モデル出力から JSON オブジェクトを取り出して `TeacherLabel` を復元する。
pub fn parse_teacher_label(raw: &str) -> io::Result<TeacherLabel> {
    let trimmed = raw.trim();
    if let Ok(label) = serde_json::from_str::<TeacherLabel>(trimmed) {
        return Ok(sanitize_label(label));
    }
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && start < end
        && let Ok(label) = serde_json::from_str::<TeacherLabel>(&trimmed[start..=end])
    {
        return Ok(sanitize_label(label));
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!("failed to parse teacher JSON: {}", clip_chars(trimmed, 240)),
    ))
}

fn sanitize_label(mut label: TeacherLabel) -> TeacherLabel {
    label.category = label.category.trim().to_string();
    if label.category.is_empty() {
        label.category = "general".to_string();
    }
    label.concepts = label
        .concepts
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .take(8)
        .collect();
    label.emotion_milli = label.emotion_milli.min(10_000);
    label.quality = label.quality.clamp(1, 5);
    label
}

/// 標準ライブラリ `TcpStream` のみで HTTP/1.1 POST JSON を送信し応答 JSON を読む。
fn post_json_http(
    endpoint: &str,
    path: &str,
    payload: &Value,
    timeout: Duration,
) -> io::Result<Value> {
    let body_bytes = serde_json::to_vec(payload)?;
    let mut stream = TcpStream::connect(endpoint)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;

    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {endpoint}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    );
    stream.write_all(req.as_bytes())?;
    stream.write_all(&body_bytes)?;
    stream.flush()?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;

    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "malformed HTTP response"))?;
    let header_str = String::from_utf8_lossy(&raw[..header_end]);
    let status_line = header_str.lines().next().unwrap_or("");
    let resp_body = &raw[header_end + 4..];

    let is_chunked = header_str.lines().any(|line| {
        line.split_once(':').is_some_and(|(k, v)| {
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
        })
    });
    let decoded = if is_chunked {
        decode_chunked_body(resp_body)?
    } else {
        resp_body.to_vec()
    };

    if !status_line.contains(" 200 ") {
        return Err(io::Error::other(format!(
            "HTTP error ({status_line}): {}",
            String::from_utf8_lossy(&decoded)
        )));
    }

    serde_json::from_slice(&decoded).map_err(io::Error::from)
}

fn decode_chunked_body(mut input: &[u8]) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    while let Some(pos) = input.windows(2).position(|w| w == b"\r\n") {
        let size_str = std::str::from_utf8(&input[..pos])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        input = &input[pos + 2..];
        if size == 0 {
            break;
        }
        if input.len() < size {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated chunked HTTP body",
            ));
        }
        out.extend_from_slice(&input[..size]);
        input = &input[size..];
        if input.starts_with(b"\r\n") {
            input = &input[2..];
        }
    }
    Ok(out)
}

fn clip_chars(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in text.chars().enumerate() {
        if idx >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

// ============================================================================
// 1 + 3 複合＋周回: 教師ありコンパイラ反復校正エンジン (Iterative Teacher Calibration)
// ============================================================================

/// 1+3 反復校正ループの設定。
#[derive(Debug, Clone)]
pub struct CalibrationConfig {
    /// ローカル LLM エンドポイント（例: `"127.0.0.1:1234"`）。
    pub endpoint: String,
    /// 教師モデル ID（例: `"openai/gpt-oss-20b"`）。
    pub model: String,
    /// 校正の周回数（既定: 3。Round 0 の教師なしベースラインに加えて 1..=rounds を実行）。
    pub rounds: usize,
    /// Phase 1 で教師（Architect）に見せるコーパス代表サンプル数（既定: 24）。
    pub sample_size: usize,
    /// 固定コア評価ベンチマークの目標クエリ数（既定: 12）。
    pub eval_queries_count: usize,
    /// 対象言語（`"ja"` / `"en"` / `"auto"`）。
    pub language: String,
    /// 教師応答の最大トークン数（既定: 1536）。
    pub max_tokens: u32,
    /// 1リクエストあたりのタイムアウト秒数（既定: 180）。
    pub timeout_secs: u64,
    /// 全件コンパイル用の `CompileOptions`。
    pub compile_options: CompileOptions,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            endpoint: "127.0.0.1:1234".to_string(),
            model: "openai/gpt-oss-20b".to_string(),
            rounds: 3,
            sample_size: 24,
            eval_queries_count: 12,
            language: "auto".to_string(),
            max_tokens: 1536,
            timeout_secs: 180,
            compile_options: CompileOptions::default(),
        }
    }
}

/// 教師が設計した評価クエリ（固定コアベンチマーク＋追加難問）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalQuery {
    pub query: String,
    pub expected_topic: String,
    /// `true` の場合は知識外クエリとして `Break` を返すことが正解。
    #[serde(default)]
    pub expect_break: bool,
    /// 元になった代表サンプルのヒント（`false_break` 発生時の Critic 診断用）。
    #[serde(default)]
    pub source_hint: String,
}

/// 教師 Critic による1クエリ単位の採点結果。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryGrade {
    pub query: String,
    pub expect_break: bool,
    pub actual_status: String,
    pub score: u8,
    pub verdict: String,
    pub reason: String,
    pub top_hit: String,
}

/// 教師 Critic が提案するコンパイラプロファイルへの差分パッチ。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TeacherPatch {
    #[serde(default)]
    pub add_concept_rules: Vec<ConceptRule>,
    #[serde(default)]
    pub add_stop_terms: Vec<String>,
    #[serde(default)]
    pub term_weights: Vec<TermWeightPatch>,
    #[serde(default)]
    pub add_noise_phrases: Vec<String>,
    #[serde(default)]
    pub add_emotion_markers: Vec<EmotionMarkerPatch>,
    #[serde(default)]
    pub neighbor_smooth_delta: f64,
    #[serde(default)]
    pub concept_alias_scale_delta: f64,
    #[serde(default)]
    pub title_term_boost_delta: f64,
    #[serde(default)]
    pub max_text_df_ratio_delta: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TermWeightPatch {
    pub term: String,
    pub multiplier: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmotionMarkerPatch {
    pub marker: String,
    pub delta: i16,
}

/// 各周回の実測レポート。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoundReport {
    pub round: usize,
    pub label: String,
    pub compile_ms: f64,
    pub eval_ms: f64,
    pub llm_calls: usize,
    pub core_avg_score: f64,
    pub pass_rate: f64,
    pub break_accuracy: f64,
    pub kept_as_best: bool,
    pub rolled_back: bool,
    pub concept_rules_count: usize,
    pub stop_terms_count: usize,
    pub term_weights_count: usize,
    pub noise_phrases_count: usize,
    pub emotion_markers_count: usize,
    pub compile_report: CompileReport,
    pub verdicts: BTreeMap<String, usize>,
    pub grades: Vec<QueryGrade>,
}

/// 1+3 反復校正ループ全体の最終レポート。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub model: String,
    pub endpoint: String,
    pub language: String,
    pub sample_size: usize,
    pub eval_queries_count: usize,
    pub total_llm_calls: usize,
    pub total_elapsed_ms: f64,
    pub baseline_score: f64,
    pub best_round: usize,
    pub best_score: f64,
    pub score_gain: f64,
    pub profile_path: String,
    pub output_path: String,
    pub rounds: Vec<RoundReport>,
}

#[derive(Debug, Deserialize)]
struct ArchitectBatchOutput {
    #[serde(default)]
    concept_rules: Vec<ConceptRule>,
    #[serde(default)]
    stop_terms: Vec<String>,
    #[serde(default)]
    noise_phrases: Vec<String>,
    #[serde(default)]
    emotion_markers: Vec<EmotionMarkerPatch>,
    #[serde(default)]
    eval_queries: Vec<ArchitectEvalQuery>,
}

#[derive(Debug, Deserialize)]
struct ArchitectEvalQuery {
    query: String,
    expected_topic: String,
    #[serde(default)]
    expect_break: bool,
    #[serde(default)]
    source_hint: String,
}

#[derive(Debug, Deserialize)]
struct CriticBatchOutput {
    #[serde(default)]
    grades: Vec<CriticGradeItem>,
    #[serde(default)]
    patch: TeacherPatch,
}

#[derive(Debug, Deserialize)]
struct CriticGradeItem {
    query_index: usize,
    score: u8,
    verdict: String,
    reason: String,
}

/// `TeacherPatch` を `CompilerProfile` へ安全に適用しサニタイズする。
pub fn apply_teacher_patch(profile: &mut CompilerProfile, patch: &TeacherPatch) {
    profile
        .concept_rules
        .extend(patch.add_concept_rules.iter().cloned());
    profile
        .stop_terms
        .extend(patch.add_stop_terms.iter().cloned());
    for tw in &patch.term_weights {
        let key = tw.term.trim().to_lowercase();
        if key.chars().count() >= 2 && tw.multiplier.is_finite() {
            profile
                .term_weights
                .insert(key, tw.multiplier.clamp(0.1, 4.0));
        }
    }
    profile
        .noise_phrases
        .extend(patch.add_noise_phrases.iter().cloned());
    for em in &patch.add_emotion_markers {
        let key = em.marker.trim().to_lowercase();
        if !key.is_empty() && em.delta != 0 {
            profile
                .emotion_lexicon
                .insert(key, em.delta.clamp(-4_000, 5_000));
        }
    }
    let clean_delta = |d: f64, lo: f64, hi: f64| if d.is_finite() { d.clamp(lo, hi) } else { 0.0 };
    profile.hyperparams.neighbor_smooth_scale +=
        clean_delta(patch.neighbor_smooth_delta, -0.08, 0.08);
    profile.hyperparams.concept_alias_scale +=
        clean_delta(patch.concept_alias_scale_delta, -0.15, 0.15);
    profile.hyperparams.title_term_boost += clean_delta(patch.title_term_boost_delta, -2.0, 2.0);
    profile.hyperparams.max_text_df_ratio +=
        clean_delta(patch.max_text_df_ratio_delta, -0.05, 0.05);
    profile.sanitize();
}

/// **1 + 3 複合＋周回（Iterative Teacher-Supervised Compiler Calibration）** を実行する。
///
/// 1. コーパス全体から少数の代表サンプルだけを抽出（全件を LLM に投げない）。
/// 2. **Phase 1 (Architect)**: 教師モデルに代表サンプルを見せ、初期 `CompilerProfile`（概念・同義語ルール、
///    ストップ語、ノイズ応答、感情語辞書）と固定評価ベンチマーク（言い換え・直接・知識外 Break）を設計させる。
/// 3. **Round 0 (Baseline)**: 教師なし素のコンパイル結果でベンチマークを実測し、比較基準を作る。
/// 4. **Round 1..=R (Compile → Eval → Teacher Critic → Patch → Re-compile 周回)**:
///    - 現在の `CompilerProfile` で **コーパス全件** を純粋 Rust 高速コンパイル
///    - 実機 `GraphEngine` でベンチマーク全クエリを実行
///    - 教師 Critic に実測トレースを見せて採点・原因診断・`TeacherPatch` を生成させる
///    - スコア最良のプロファイル＆ `.loope` を自動保持（劣化時はロールバック保護）
pub fn run_teacher_calibration_loop(
    inputs: &[&Path],
    output_path: &Path,
    profile_path: &Path,
    config: &CalibrationConfig,
) -> io::Result<CalibrationReport> {
    let t_total = Instant::now();
    let mut total_llm_calls = 0_usize;

    // 0. コーパス全体から代表サンプルを均等抽出
    let samples = sample_representative_items(
        inputs,
        config.sample_size.max(8),
        config.compile_options.skip_disambiguation,
    )?;
    if samples.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "no source items found in inputs",
        ));
    }

    let language = if config.language == "auto" {
        let probe: String = samples
            .iter()
            .take(6)
            .map(|s| format!("{} {} ", s.title, s.body))
            .collect();
        match detect_query_language(&probe) {
            MountLang::Ja => "ja".to_string(),
            MountLang::En => "en".to_string(),
            MountLang::Any => "ja".to_string(),
        }
    } else {
        config.language.clone()
    };
    let mount_lang = match language.as_str() {
        "ja" => MountLang::Ja,
        "en" => MountLang::En,
        _ => MountLang::Any,
    };

    eprintln!(
        "[loope-calibrate] Phase 1/3 (Architect): sampled {} representative items (lang={language}), synthesizing initial CompilerProfile & eval suite via {}...",
        samples.len(),
        config.model
    );

    // 既存プロファイルがあれば初期ベースとして引き継ぐ（継続周回に対応）
    let mut profile = if profile_path.exists() {
        CompilerProfile::load_from_path(profile_path).unwrap_or_default()
    } else {
        CompilerProfile::default()
    };
    profile.language = language.clone();

    // 1. Phase 1: Architect に代表サンプルを 8件ずつ見せて初期プロファイル＆評価クエリを設計
    let mut eval_suite: Vec<EvalQuery> = Vec::new();
    let mut seen_queries: HashSet<String> = HashSet::new();
    for (batch_idx, chunk) in samples.chunks(8).enumerate() {
        match architect_batch(config, &language, chunk) {
            Ok(batch_out) => {
                total_llm_calls += 1;
                profile.concept_rules.extend(batch_out.concept_rules);
                profile.stop_terms.extend(batch_out.stop_terms);
                profile.noise_phrases.extend(batch_out.noise_phrases);
                for em in batch_out.emotion_markers {
                    let key = em.marker.trim().to_lowercase();
                    if !key.is_empty() && em.delta != 0 {
                        profile
                            .emotion_lexicon
                            .insert(key, em.delta.clamp(-4_000, 5_000));
                    }
                }
                for eq in batch_out.eval_queries {
                    let q = eq.query.trim().to_string();
                    let norm = q.to_lowercase();
                    if q.chars().count() >= 2 && seen_queries.insert(norm) {
                        eval_suite.push(EvalQuery {
                            query: q,
                            expected_topic: eq.expected_topic.trim().to_string(),
                            expect_break: eq.expect_break,
                            source_hint: eq.source_hint.trim().to_string(),
                        });
                    }
                }
                eprintln!(
                    "[loope-calibrate] Architect batch {} done (rules={}, stops={}, queries={})",
                    batch_idx + 1,
                    profile.concept_rules.len(),
                    profile.stop_terms.len(),
                    eval_suite.len()
                );
            }
            Err(err) => {
                eprintln!(
                    "[loope-calibrate] Architect batch {} warning: {err}",
                    batch_idx + 1
                );
            }
        }
    }
    profile.sanitize();

    // 評価ベンチマークに最低2件の知識外 Break テストを保証し、目標件数に整形
    let mut positives: Vec<EvalQuery> = eval_suite
        .iter()
        .filter(|q| !q.expect_break)
        .cloned()
        .collect();
    let mut negatives: Vec<EvalQuery> = eval_suite.into_iter().filter(|q| q.expect_break).collect();
    if negatives.len() < 2 {
        let defaults = if language == "en" {
            vec![
                EvalQuery {
                    query: "zxqvkj plmnbq hyperflux".to_string(),
                    expected_topic: "unknown nonsense -> must Break".to_string(),
                    expect_break: true,
                    source_hint: String::new(),
                },
                EvalQuery {
                    query: "qwrtyz blorgon antimatter toaster".to_string(),
                    expected_topic: "unknown nonsense -> must Break".to_string(),
                    expect_break: true,
                    source_hint: String::new(),
                },
            ]
        } else {
            vec![
                EvalQuery {
                    query: "未定義概念 量子ワープ装置".to_string(),
                    expected_topic: "知識外の造語 -> Break必須".to_string(),
                    expect_break: true,
                    source_hint: String::new(),
                },
                EvalQuery {
                    query: "架空用語 超空間エネルギー炉".to_string(),
                    expected_topic: "知識外の造語 -> Break必須".to_string(),
                    expect_break: true,
                    source_hint: String::new(),
                },
            ]
        };
        for d in defaults {
            if negatives.len() < 2 {
                negatives.push(d);
            }
        }
    }
    let target_neg = negatives.len().min(3);
    let target_pos = config.eval_queries_count.saturating_sub(target_neg).max(4);
    positives.truncate(target_pos);
    negatives.truncate(target_neg);
    let mut core_eval_suite = positives;
    core_eval_suite.extend(negatives);

    if core_eval_suite.is_empty() {
        return Err(io::Error::other(
            "teacher failed to generate any evaluation queries",
        ));
    }

    let candidate_path = make_candidate_path(output_path);
    let mut round_reports = Vec::new();

    // 2. Round 0: 教師なしベースラインを全件コンパイル＆実測
    eprintln!(
        "[loope-calibrate] Round 0 (Unsupervised Baseline): compiling full corpus & evaluating {} queries...",
        core_eval_suite.len()
    );
    let baseline_profile = CompilerProfile {
        language: language.clone(),
        ..CompilerProfile::default()
    };
    let (base_report, base_patch, base_llm_calls) = evaluate_round(
        0,
        "baseline_unsupervised",
        inputs,
        &candidate_path,
        mount_lang,
        &baseline_profile,
        &core_eval_suite,
        config,
    )?;
    total_llm_calls += base_llm_calls;
    let baseline_score = base_report.core_avg_score;
    eprintln!(
        "[loope-calibrate] Round 0 baseline score = {:.2}/5.00 (pass={:.0}%, break_acc={:.0}%, compile={:.0}ms)",
        base_report.core_avg_score,
        base_report.pass_rate * 100.0,
        base_report.break_accuracy * 100.0,
        base_report.compile_ms
    );

    // ベースライン診断で見つかった改善パッチも初期プロファイルへ合流させる
    apply_teacher_patch(&mut profile, &base_patch);
    profile.round = 1;

    let mut best_profile = baseline_profile;
    let mut best_score = baseline_score;
    let mut best_round = 0_usize;
    fs::copy(&candidate_path, output_path)?;
    best_profile.save_to_path(profile_path)?;
    round_reports.push(base_report);

    // 3. Round 1..=R: Compile → GraphEngine 実測 → Teacher Critic 診断 → Patch → 周回
    let total_rounds = config.rounds.max(1);
    let mut current_profile = profile;
    for r in 1..=total_rounds {
        current_profile.round = r;
        eprintln!(
            "[loope-calibrate] Round {r}/{total_rounds}: compiling full corpus (rules={}, stops={}, weights={}, noises={}, emo={})...",
            current_profile.concept_rules.len(),
            current_profile.stop_terms.len(),
            current_profile.term_weights.len(),
            current_profile.noise_phrases.len(),
            current_profile.emotion_lexicon.len(),
        );

        let (mut report, patch, llm_calls) = evaluate_round(
            r,
            &format!("calibrated_round_{r}"),
            inputs,
            &candidate_path,
            mount_lang,
            &current_profile,
            &core_eval_suite,
            config,
        )?;
        total_llm_calls += llm_calls;

        if report.core_avg_score >= best_score {
            best_score = report.core_avg_score;
            best_round = r;
            best_profile = current_profile.clone();
            report.kept_as_best = true;
            fs::copy(&candidate_path, output_path)?;
            best_profile.save_to_path(profile_path)?;
        } else {
            // スコア劣化時はベストプロファイルへ巻き戻してから次ラウンドのパッチを適用
            report.rolled_back = true;
            current_profile = best_profile.clone();
        }

        eprintln!(
            "[loope-calibrate] Round {r}/{total_rounds} score = {:.2}/5.00 (pass={:.0}%, break_acc={:.0}%, best={:.2}@R{}, kept={}, compile={:.0}ms)",
            report.core_avg_score,
            report.pass_rate * 100.0,
            report.break_accuracy * 100.0,
            best_score,
            best_round,
            report.kept_as_best,
            report.compile_ms
        );

        round_reports.push(report);

        if r < total_rounds {
            apply_teacher_patch(&mut current_profile, &patch);
        }
    }

    let _ = fs::remove_file(&candidate_path);

    Ok(CalibrationReport {
        model: config.model.clone(),
        endpoint: config.endpoint.clone(),
        language,
        sample_size: samples.len(),
        eval_queries_count: core_eval_suite.len(),
        total_llm_calls,
        total_elapsed_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        baseline_score,
        best_round,
        best_score,
        score_gain: best_score - baseline_score,
        profile_path: profile_path.display().to_string(),
        output_path: output_path.display().to_string(),
        rounds: round_reports,
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_round(
    round: usize,
    label: &str,
    inputs: &[&Path],
    candidate_path: &Path,
    mount_lang: MountLang,
    profile: &CompilerProfile,
    eval_suite: &[EvalQuery],
    config: &CalibrationConfig,
) -> io::Result<(RoundReport, TeacherPatch, usize)> {
    let t_compile = Instant::now();
    let compile_report = compile_paths_to_binary_with_profile(
        inputs,
        candidate_path,
        config.compile_options,
        Some(profile),
    )?;
    let compile_ms = t_compile.elapsed().as_secs_f64() * 1000.0;

    let t_eval = Instant::now();
    let mut bank = MemoryBank::default();
    bank.mount_base_file_with_lang("calibrated", candidate_path, mount_lang)?;
    let engine = GraphEngine::new(&bank);
    let params = make_parameters(3_500, 7.5).map_err(io::Error::other)?;
    let qcfg = GraphQueryConfig::default();

    let lpar: LPar = "6"
        .parse()
        .map_err(|e| io::Error::other(format!("invalid L-par: {e}")))?;
    let mut outcomes: Vec<GraphOutcome> = Vec::with_capacity(eval_suite.len());
    for eq in eval_suite {
        outcomes.push(engine.run(&eq.query, &lpar, params, qcfg));
    }
    let eval_ms = t_eval.elapsed().as_secs_f64() * 1000.0;

    // 教師 Critic に実測結果をバッチ送信して採点＋プロファイルパッチを取得
    let mut all_grades: Vec<QueryGrade> = Vec::with_capacity(eval_suite.len());
    let mut combined_patch = TeacherPatch::default();
    let mut llm_calls = 0_usize;

    // まず確定的に判定できる Break 正解は LLM 呼び出しを節約し、
    // positive クエリおよび Break 失敗（missed_break）のみ Critic に見せて原因診断させる
    let mut critic_indices: Vec<usize> = Vec::new();
    let mut pre_grades: BTreeMap<usize, QueryGrade> = BTreeMap::new();
    for (idx, (eq, out)) in eval_suite.iter().zip(outcomes.iter()).enumerate() {
        let top_hit = out
            .visited
            .first()
            .map(|v| clip_chars(&format!("{}: {}", v.payload.title, v.payload.body), 90))
            .unwrap_or_else(|| "<Break>".to_string());
        if eq.expect_break && out.status == "Break" {
            pre_grades.insert(
                idx,
                QueryGrade {
                    query: eq.query.clone(),
                    expect_break: true,
                    actual_status: out.status.clone(),
                    score: 5,
                    verdict: "pass".to_string(),
                    reason: "correctly returned Break for out-of-domain query".to_string(),
                    top_hit,
                },
            );
        } else {
            critic_indices.push(idx);
        }
    }

    for chunk in critic_indices.chunks(6) {
        match critic_batch(config, &profile.language, eval_suite, &outcomes, chunk) {
            Ok(batch_out) => {
                llm_calls += 1;
                for g in batch_out.grades {
                    if let Some(&global_idx) = chunk.get(g.query_index) {
                        let eq = &eval_suite[global_idx];
                        let out = &outcomes[global_idx];
                        let top_hit = out
                            .visited
                            .first()
                            .map(|v| {
                                clip_chars(&format!("{}: {}", v.payload.title, v.payload.body), 90)
                            })
                            .unwrap_or_else(|| "<Break>".to_string());
                        // expect_break なのに Output になった場合は確実に 0 点扱い
                        let (score, verdict) = if eq.expect_break && out.status != "Break" {
                            (0, "missed_break".to_string())
                        } else if !eq.expect_break && out.status == "Break" {
                            (g.score.min(1), "false_break".to_string())
                        } else {
                            (g.score.min(5), g.verdict)
                        };
                        pre_grades.insert(
                            global_idx,
                            QueryGrade {
                                query: eq.query.clone(),
                                expect_break: eq.expect_break,
                                actual_status: out.status.clone(),
                                score,
                                verdict,
                                reason: g.reason,
                                top_hit,
                            },
                        );
                    }
                }
                merge_patch(&mut combined_patch, batch_out.patch);
            }
            Err(err) => {
                eprintln!("[loope-calibrate] Round {round} critic batch warning: {err}");
            }
        }
    }

    // Critic が万一返さなかったクエリがあれば安全フォールバック採点
    for (idx, (eq, out)) in eval_suite.iter().zip(outcomes.iter()).enumerate() {
        let grade = pre_grades.remove(&idx).unwrap_or_else(|| {
            let (score, verdict) = match (eq.expect_break, out.status.as_str()) {
                (true, "Break") => (5, "pass"),
                (true, _) => (0, "missed_break"),
                (false, "Break") => (0, "false_break"),
                (false, _) => (3, "fallback"),
            };
            let top_hit = out
                .visited
                .first()
                .map(|v| clip_chars(&format!("{}: {}", v.payload.title, v.payload.body), 90))
                .unwrap_or_else(|| "<Break>".to_string());
            QueryGrade {
                query: eq.query.clone(),
                expect_break: eq.expect_break,
                actual_status: out.status.clone(),
                score,
                verdict: verdict.to_string(),
                reason: "fallback score".to_string(),
                top_hit,
            }
        });
        all_grades.push(grade);
    }

    let mut verdicts: BTreeMap<String, usize> = BTreeMap::new();
    let mut score_sum = 0.0_f64;
    let mut pass_count = 0_usize;
    let mut neg_total = 0_usize;
    let mut neg_ok = 0_usize;

    for g in &all_grades {
        *verdicts.entry(g.verdict.clone()).or_default() += 1;
        score_sum += f64::from(g.score);
        if g.score >= 4 {
            pass_count += 1;
        }
        if g.expect_break {
            neg_total += 1;
            if g.actual_status == "Break" {
                neg_ok += 1;
            }
        }
    }

    let core_avg_score = if all_grades.is_empty() {
        0.0
    } else {
        score_sum / all_grades.len() as f64
    };
    let pass_rate = if all_grades.is_empty() {
        0.0
    } else {
        pass_count as f64 / all_grades.len() as f64
    };
    let break_accuracy = if neg_total == 0 {
        1.0
    } else {
        neg_ok as f64 / neg_total as f64
    };

    let report = RoundReport {
        round,
        label: label.to_string(),
        compile_ms,
        eval_ms,
        llm_calls,
        core_avg_score,
        pass_rate,
        break_accuracy,
        kept_as_best: false,
        rolled_back: false,
        concept_rules_count: profile.concept_rules.len(),
        stop_terms_count: profile.stop_terms.len(),
        term_weights_count: profile.term_weights.len(),
        noise_phrases_count: profile.noise_phrases.len(),
        emotion_markers_count: profile.emotion_lexicon.len(),
        compile_report,
        verdicts,
        grades: all_grades,
    };

    Ok((report, combined_patch, llm_calls))
}

fn merge_patch(dst: &mut TeacherPatch, src: TeacherPatch) {
    let add_delta = |cur: f64, inc: f64, lo: f64, hi: f64| {
        let base = if cur.is_finite() { cur } else { 0.0 };
        let step = if inc.is_finite() { inc } else { 0.0 };
        (base + step).clamp(lo, hi)
    };
    dst.add_concept_rules.extend(src.add_concept_rules);
    dst.add_stop_terms.extend(src.add_stop_terms);
    dst.term_weights.extend(src.term_weights);
    dst.add_noise_phrases.extend(src.add_noise_phrases);
    dst.add_emotion_markers.extend(src.add_emotion_markers);
    dst.neighbor_smooth_delta = add_delta(
        dst.neighbor_smooth_delta,
        src.neighbor_smooth_delta,
        -0.08,
        0.08,
    );
    dst.concept_alias_scale_delta = add_delta(
        dst.concept_alias_scale_delta,
        src.concept_alias_scale_delta,
        -0.15,
        0.15,
    );
    dst.title_term_boost_delta = add_delta(
        dst.title_term_boost_delta,
        src.title_term_boost_delta,
        -2.0,
        2.0,
    );
    dst.max_text_df_ratio_delta = add_delta(
        dst.max_text_df_ratio_delta,
        src.max_text_df_ratio_delta,
        -0.05,
        0.05,
    );
}

fn architect_batch(
    config: &CalibrationConfig,
    language: &str,
    samples: &[SourceItem],
) -> io::Result<ArchitectBatchOutput> {
    let mut sample_text = String::new();
    for (idx, item) in samples.iter().enumerate() {
        let prompt_part = if item.prompt.is_empty() {
            String::new()
        } else {
            format!(" | prompt: {}", clip_chars(&item.prompt, 100))
        };
        sample_text.push_str(&format!(
            "[{}] title: {}{} | body: {}\n",
            idx,
            clip_chars(&item.title, 80),
            prompt_part,
            clip_chars(&item.body, 140)
        ));
    }

    let system_prompt = format!(
        "You are the Teacher Compiler Architect for LoopE (a non-Top-K graph memory compiler). \
Language of corpus: {language}. \
You do NOT annotate every item in the dataset. Instead, from these representative samples, design REUSABLE compiler rules that generalize to the entire corpus:\n\
1. concept_rules (3 to 6 rules): group domain keywords with their natural synonyms/hypernyms in {language} (each rule has canonical name like '金融/仮想通貨' or 'Sports/Soccer', triggers: 4-8 words including BOTH words seen in samples AND synonyms users query, weight: 6.0-10.0).\n\
2. stop_terms (2 to 6 terms): generic filler/bridge words in {language} that should NOT connect unrelated records.\n\
3. noise_phrases (0 to 4 short filler replies): low-value generic replies like 'そうですね' or 'はい' to filter out.\n\
4. emotion_markers (2 to 5 markers): short tokens/words with delta (-3000..4000) for E-par emotional energy.\n\
5. eval_queries (3 to 4 queries): test queries grounded in these samples! At least 2 MUST be paraphrase/concept queries (using synonyms or hypernyms NOT literally repeated from the sample, expect_break=false, with short source_hint naming the exact key noun in the sample), and at most 1 clearly out-of-domain / sci-fi nonsense query that cannot exist in this corpus (expect_break=true, NEVER pick everyday topics like weather for expect_break=true).\n\
Return strict valid JSON matching the schema."
    );

    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "concept_rules": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "canonical": { "type": "string" },
                        "triggers": { "type": "array", "items": { "type": "string" } },
                        "weight": { "type": "number" }
                    },
                    "required": ["canonical", "triggers", "weight"],
                    "additionalProperties": false
                }
            },
            "stop_terms": { "type": "array", "items": { "type": "string" } },
            "noise_phrases": { "type": "array", "items": { "type": "string" } },
            "emotion_markers": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "marker": { "type": "string" },
                        "delta": { "type": "integer" }
                    },
                    "required": ["marker", "delta"],
                    "additionalProperties": false
                }
            },
            "eval_queries": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "expected_topic": { "type": "string" },
                        "expect_break": { "type": "boolean" },
                        "source_hint": { "type": "string" }
                    },
                    "required": ["query", "expected_topic", "expect_break", "source_hint"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["concept_rules", "stop_terms", "noise_phrases", "emotion_markers", "eval_queries"],
        "additionalProperties": false
    });

    let val = chat_json_schema(
        &config.endpoint,
        &config.model,
        &system_prompt,
        &sample_text,
        "loope_architect_batch",
        schema,
        config.max_tokens.max(1536),
        Duration::from_secs(config.timeout_secs),
    )?;
    serde_json::from_value(val).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn critic_batch(
    config: &CalibrationConfig,
    language: &str,
    eval_suite: &[EvalQuery],
    outcomes: &[GraphOutcome],
    indices: &[usize],
) -> io::Result<CriticBatchOutput> {
    let mut user_prompt = String::new();
    for (local_idx, &global_idx) in indices.iter().enumerate() {
        let eq = &eval_suite[global_idx];
        let out = &outcomes[global_idx];
        user_prompt.push_str(&format!(
            "=== Query [{local_idx}] ===\nquery: {}\nexpected_topic: {}\nexpect_break: {}\nsource_hint: {}\nactual_status: {} (entry_act={:.3}, final_anchor_sim={:.3})\n",
            eq.query,
            eq.expected_topic,
            eq.expect_break,
            eq.source_hint,
            out.status,
            out.entry_activation,
            out.final_anchor_similarity
        ));
        if out.visited.is_empty() {
            user_prompt.push_str("visited: <none / Break>\n\n");
        } else {
            for v in out.visited.iter().take(3) {
                user_prompt.push_str(&format!(
                    "  step {} [cat={}, emo={}, via={}, sim={:.2}] title: {} | body: {}\n",
                    v.step,
                    v.category,
                    v.energy_milli,
                    v.via,
                    v.anchor_similarity,
                    clip_chars(&v.payload.title, 70),
                    clip_chars(&v.payload.body, 110)
                ));
            }
            user_prompt.push('\n');
        }
    }

    let system_prompt = format!(
        "You are the Teacher Compiler Critic for LoopE (language={language}). \
Grade each query result (0..5) and propose CONCRETE CompilerProfile patches to fix every failure in the next compilation round!\n\
Scoring:\n\
- 5: highly relevant hit(s) on topic (or exact Break when expect_break=true).\n\
- 4: relevant hit with minor imperfection.\n\
- 2-3: partially related or drifted on later hops.\n\
- 0-1: false_break (returned Break when Output was expected), wrong_hit (unrelated topic), noise_leak (generic filler reply), or missed_break (returned Output when expect_break=true).\n\
Patch rules (VERY IMPORTANT):\n\
- For EVERY false_break or wrong_hit on a POSITIVE query (expect_break=false): add a concept_rule with weight 9.0 to 12.0 whose triggers INCLUDE BOTH the query's content nouns AND the source_hint / expected_topic nouns so the compiler links them into the same concept cluster!\n\
- NEVER add a concept_rule for an expect_break=true query! For missed_break (expect_break=true that wrongly returned Output), ONLY add the spurious common/generic word that caused the false hit to add_stop_terms or set its term_weights multiplier to 0.2.\n\
- For wrong_hit / bad_hop: add misleading generic words (like polite boilerplate '教えてください', '詳しい内容', '必要') to add_stop_terms OR lower them in term_weights (multiplier 0.2..0.4), and boost true topic nouns (multiplier 1.8..2.8).\n\
- For generic filler replies leaking in: add them to add_noise_phrases.\n\
- Keep hyperparam deltas tiny (0.0 if unsure).\n\
Return strict valid JSON matching the schema."
    );

    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "grades": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "query_index": { "type": "integer" },
                        "score": { "type": "integer", "minimum": 0, "maximum": 5 },
                        "verdict": { "type": "string" },
                        "reason": { "type": "string" }
                    },
                    "required": ["query_index", "score", "verdict", "reason"],
                    "additionalProperties": false
                }
            },
            "patch": {
                "type": "object",
                "properties": {
                    "add_concept_rules": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "canonical": { "type": "string" },
                                "triggers": { "type": "array", "items": { "type": "string" } },
                                "weight": { "type": "number" }
                            },
                            "required": ["canonical", "triggers", "weight"],
                            "additionalProperties": false
                        }
                    },
                    "add_stop_terms": { "type": "array", "items": { "type": "string" } },
                    "term_weights": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "term": { "type": "string" },
                                "multiplier": { "type": "number" }
                            },
                            "required": ["term", "multiplier"],
                            "additionalProperties": false
                        }
                    },
                    "add_noise_phrases": { "type": "array", "items": { "type": "string" } },
                    "add_emotion_markers": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "marker": { "type": "string" },
                                "delta": { "type": "integer" }
                            },
                            "required": ["marker", "delta"],
                            "additionalProperties": false
                        }
                    },
                    "neighbor_smooth_delta": { "type": "number" },
                    "concept_alias_scale_delta": { "type": "number" },
                    "title_term_boost_delta": { "type": "number" },
                    "max_text_df_ratio_delta": { "type": "number" }
                },
                "required": [
                    "add_concept_rules",
                    "add_stop_terms",
                    "term_weights",
                    "add_noise_phrases",
                    "add_emotion_markers",
                    "neighbor_smooth_delta",
                    "concept_alias_scale_delta",
                    "title_term_boost_delta",
                    "max_text_df_ratio_delta"
                ],
                "additionalProperties": false
            }
        },
        "required": ["grades", "patch"],
        "additionalProperties": false
    });

    let val = chat_json_schema(
        &config.endpoint,
        &config.model,
        &system_prompt,
        &user_prompt,
        "loope_critic_batch",
        schema,
        config.max_tokens.max(1536),
        Duration::from_secs(config.timeout_secs),
    )?;
    serde_json::from_value(val).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

#[allow(clippy::too_many_arguments)]
fn chat_json_schema(
    endpoint: &str,
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    schema_name: &str,
    schema: Value,
    max_tokens: u32,
    timeout: Duration,
) -> io::Result<Value> {
    let req_body = serde_json::json!({
        "model": model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ],
        "temperature": 0.15,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": true,
                "schema": schema
            }
        }
    });

    let mut last_err = None;
    for _attempt in 0..2 {
        match post_json_http(endpoint, "/v1/chat/completions", &req_body, timeout) {
            Ok(resp) => {
                let Some(content) = resp
                    .get("choices")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(|c| c.get("message"))
                    .and_then(|m| m.get("content"))
                    .and_then(Value::as_str)
                else {
                    last_err = Some(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("missing message.content in LLM response: {resp}"),
                    ));
                    continue;
                };
                match extract_json_value(content) {
                    Ok(v) => return Ok(v),
                    Err(err) => last_err = Some(err),
                }
            }
            Err(err) => last_err = Some(err),
        }
    }

    Err(last_err.unwrap_or_else(|| io::Error::other("LLM call failed")))
}

fn extract_json_value(raw: &str) -> io::Result<Value> {
    let trimmed = raw.trim();
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        return Ok(val);
    }
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && start < end
        && let Ok(val) = serde_json::from_str::<Value>(&trimmed[start..=end])
    {
        return Ok(val);
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!("invalid JSON from teacher: {}", clip_chars(trimmed, 240)),
    ))
}

fn make_candidate_path(output_path: &Path) -> PathBuf {
    let parent = output_path.parent().unwrap_or_else(|| Path::new("."));
    let stem = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("loope");
    parent.join(format!(".{stem}.cal_candidate.loope"))
}
