#[path = "loope-compile/golden.rs"]
mod golden;
#[path = "loope-compile/session_file.rs"]
mod session_file;

use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

use loope::compiler::{
    BinaryGraphDb, BinaryPreLearner, CompileOptions, CompilerProfile, CrossLink, MemoryBank,
    NodeKind, OverlayPostLearner, PostLearnInput, PreLearnInput,
};
use loope::drip::ReevaluationPolicy;
use loope::graph_engine::{GraphEngine, GraphQueryConfig, make_parameters};
use loope::learning::{PostLearning, PreLearning};
use loope::parameters::LPar;
use loope::teacher::{
    CalibrationConfig, SuperviseConfig, run_teacher_calibration_loop, supervise_sources_to_jsqnl,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return Err("missing subcommand".into());
    };

    match cmd {
        "help" | "--help" | "-h" => { print_usage(); Ok(()) }
        "build" => cmd_build(&args[1..]),
        "distill-bamboo" => cmd_distill_bamboo(&args[1..]),
        "import" | "import-mit" => cmd_import_mit(&args[1..]),
        "calibrate" => cmd_calibrate(&args[1..]),
        "supervise" => cmd_supervise(&args[1..]),
        "inject" => cmd_inject(&args[1..]),
        "query" => cmd_query(&args[1..]),
        "chat" => cmd_chat(&args[1..]),
        "golden-build" | "golden-pack" | "golden-verify" | "golden-query" => {
            let report = golden::command(cmd, &args[1..])?;
            serde_json::to_writer_pretty(io::stdout().lock(), &report)?;
            println!();
            Ok(())
        }
        "info" => cmd_info(&args[1..]),
        _ => {
            print_usage();
            Err(format!("unknown subcommand: {cmd}").into())
        }
    }
}

fn print_usage() {
    eprintln!(
        "usage:\n  \
         loope-compile build --output OUT.loope [--format v3|v4] [--profile PROFILE.json] [--dim 256] [--limit N] [--min-quality 2] [--max-edges 8] [--keep-disambiguation] <INPUT1> [INPUT2 ...]\n  \
         loope-compile distill-bamboo --output OUT.jsqnl [--gsm8k PATH.jsonl] [--no-seed] [--limit N]\n  \
         loope-compile import --format simpleqa|gsm8k|mmmlu|bpo|deepsearchqa|aqua|frontierscience|wmt24pp|longwriter --output OUT.jsqnl <INPUT>\n  \
         loope-compile calibrate --output OUT.loope --profile PROFILE.json [--dim 256] [--rounds 3] [--samples 24] [--eval-queries 12] [--lang auto|ja|en] [--model openai/gpt-oss-20b] [--endpoint 127.0.0.1:1234] [--limit N] <INPUT1> [INPUT2 ...]\n  \
         loope-compile supervise --supervised-jsqnl TEACHER.jsqnl [--output OUT.loope] [--dim 256] [--model openai/gpt-oss-20b] [--endpoint 127.0.0.1:1234] [--limit N] [--concurrency 2] [--min-quality 2] <INPUT1> [INPUT2 ...]\n  \
         loope-compile inject <OVERLAY.loope> [--dim 256] --title TITLE --body BODY [--prompt TEXT] [--kind concept|dialogue|injected] [--link NODE_ID] [--cross-link DB:NODE_ID]\n  \
         loope-compile query [--db [LANG:][NAME=]BASE.loope ...] [--overlay OVERLAY.loope] [--epar 3.5] [--gpar 8.0] [--lpar 6] [--hops 4] [--threshold 0.25] <QUERY>\n  \
         loope-compile chat [--db [LANG:][NAME=]BASE.loope ...] [--overlay OVERLAY.loope] [--epar 3.5] [--gpar 8.0] [--lpar 6] [--hops 4] [--threshold 0.25] [--raw] [--session-in SESSION.jsqnl] [--session-out NEW.jsqnl]\n  \
         loope-compile info <DB.loope>\n  \
         loope-compile golden-build code|lex|unified ATOMS.jsonl RAW.loope\n  \
         loope-compile golden-pack RAW.loope COMPRESSED.loope [fast|balanced|dense|ultra]\n  \
         loope-compile golden-verify COMPRESSED.loope\n  \
         loope-compile golden-query DB.loope X,Y,Z [--di AXIS:SIGN ...] [--radius N] [--limit N]"
    );
}

fn cmd_distill_bamboo(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut output: Option<PathBuf> = None;
    let mut gsm8k: Option<PathBuf> = None;
    let mut include_seed = true;
    let mut limit: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--output" | "-o" => {
                i += 1;
                output = Some(PathBuf::from(args.get(i).ok_or("missing --output")?));
            }
            "--gsm8k" => {
                i += 1;
                gsm8k = Some(PathBuf::from(args.get(i).ok_or("missing --gsm8k")?));
            }
            "--no-seed" => include_seed = false,
            "--limit" => {
                i += 1;
                limit = Some(args.get(i).ok_or("missing --limit")?.parse()?);
            }
            other => {
                if gsm8k.is_none() {
                    gsm8k = Some(PathBuf::from(other));
                }
            }
        }
        i += 1;
    }

    let output = output.ok_or("missing --output OUT.jsqnl")?;
    let t0 = Instant::now();
    let report = loope::bamboo_drip::build_bamboo_jsqnl(
        gsm8k.as_deref(),
        &output,
        include_seed,
        limit,
    )?;
    let summary = serde_json::json!({
        "output": output.display().to_string(),
        "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
        "report": report,
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &summary)?;
    println!();
    Ok(())
}

fn cmd_build(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut output: Option<String> = None;
    let mut profile_path: Option<String> = None;
    let mut options = CompileOptions::default();
    let mut requested_format = None;
    let mut inputs: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--output" | "-o" => {
                i += 1;
                output = Some(args.get(i).ok_or("missing value for --output")?.clone());
            }
            "--profile" => {
                i += 1;
                profile_path = Some(args.get(i).ok_or("missing value for --profile")?.clone());
            }
            "--dim" | "-d" => {
                i += 1;
                options.dimensions = args.get(i).ok_or("missing value for --dim")?.parse()?;
            }
            "--limit" => {
                i += 1;
                let n: usize = args.get(i).ok_or("missing value for --limit")?.parse()?;
                options.max_records_per_source = Some(n);
            }
            "--max-edges" => {
                i += 1;
                options.max_edges_per_node = args
                    .get(i)
                    .ok_or("missing value for --max-edges")?
                    .parse()?;
            }
            "--min-quality" => {
                i += 1;
                options.min_quality = args
                    .get(i)
                    .ok_or("missing value for --min-quality")?
                    .parse()?;
            }
            "--keep-disambiguation" => {
                options.skip_disambiguation = false;
            }
            "--format" => {
                i += 1;
                let fmt = args.get(i).ok_or("missing value for --format")?;
                requested_format = Some(fmt.as_str());
                match fmt.as_str() {
                    "v3" | "LOOPEB03" => options.format_v4 = false,
                    "v4" | "LOOPEB04" => options.format_v4 = true,
                    other => return Err(format!("unsupported --format {other} (use v3 or v4)").into()),
                }
            }
            other => inputs.push(PathBuf::from(other)),
        }
        i += 1;
    }

    let output = output.ok_or("missing --output OUT.loope")?;
    if inputs.is_empty() {
        return Err("provide at least one input (.jsqnl or .loope)".into());
    }
    if matches!(requested_format, Some("v3" | "LOOPEB03"))
        && loope::learn_opt::LearningOptConfig::from_env().format_v4
    {
        return Err("--format v3 conflicts with a v4 setting in LOOPE_DB_FORMAT or LOOPE_LEARN_OPT".into());
    }
    let profile = match &profile_path {
        Some(p) => Some(CompilerProfile::load_from_path(Path::new(p))?),
        None => None,
    };

    let mut out_path = PathBuf::from(&output);
    let mut learner = BinaryPreLearner::default();
    let t0 = Instant::now();
    learner.pre_learn(
        &mut out_path,
        PreLearnInput {
            sources: inputs.clone(),
            options,
            profile,
        },
    )?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let summary = serde_json::json!({
        "output": output,
        "profile": profile_path,
        "inputs": inputs.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
        "elapsed_ms": elapsed_ms,
        "report": learner.last_report,
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &summary)?;
    println!();
    Ok(())
}

fn cmd_import_mit(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use std::fs;

    let mut format: Option<String> = None;
    let mut output: Option<String> = None;
    let mut input: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--format" | "-f" => {
                i += 1;
                format = Some(args.get(i).ok_or("missing --format")?.clone());
            }
            "--output" | "-o" => {
                i += 1;
                output = Some(args.get(i).ok_or("missing --output")?.clone());
            }
            other => input = Some(other.to_string()),
        }
        i += 1;
    }

    let format = format.ok_or("missing --format simpleqa|gsm8k|mmmlu")?;
    let output = output.ok_or("missing --output OUT.jsqnl")?;
    let input = input.ok_or("missing INPUT file")?;

    // 入力を開く前に既存出力を切り詰めないよう、同一ディレクトリの一時ファイルへ書いてから
    // 変換・flush 完了後にだけアトミック置換する（エラー時は一時ファイルを掃除し既存出力を保護）。
    let output_path = PathBuf::from(&output);
    let tmp_path = make_atomic_temp_path(&output_path, "import");
    let write_res = run_import_mit_to_file(&format, &input, &tmp_path);
    let written = match write_res {
        Ok(n) => {
            if let Err(e) = fs::rename(&tmp_path, &output_path) {
                let _ = fs::remove_file(&tmp_path);
                return Err(e.into());
            }
            n
        }
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
    };

    let summary = serde_json::json!({
        "format": format,
        "input": input,
        "output": output,
        "records": written,
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &summary)?;
    println!();
    Ok(())
}

fn make_atomic_temp_path(target: &Path, tag: &str) -> PathBuf {
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pid = std::process::id();
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    parent.join(format!(".{fname}.{tag}.{pid}.{seq}.tmp"))
}

fn run_import_mit_to_file(
    format: &str,
    input: &str,
    tmp_path: &Path,
) -> Result<u64, Box<dyn std::error::Error>> {
    use std::fs::{self, File};
    use std::io::{BufRead, BufReader, BufWriter, Write};

    // 入力ファイルの存在・可読性を先に検証してから一時出力ファイルを作成する
    let _probe = File::open(input)?;
    let mut writer = BufWriter::new(File::create(tmp_path)?);
    writeln!(writer, "-- JSQNL: 1")?;
    writeln!(
        writer,
        "-- SCHEMA: qa (external_id INT PRIMARY KEY, kind TEXT, category TEXT, title TEXT, prompt TEXT, body TEXT, source TEXT, license TEXT)"
    )?;

    let mut written = 0_u64;
    match format {
        "simpleqa" => {
            let content = fs::read_to_string(&input)?;
            let rows = parse_csv_rows(&content);
            for (idx, cols) in rows.into_iter().skip(1).enumerate() {
                if cols.len() < 4 {
                    continue;
                }
                let problem = cols[1].trim();
                let answer = cols[2].trim();
                let topic = cols[3].trim();
                if problem.is_empty() || answer.is_empty() {
                    continue;
                }
                let category = if topic.is_empty() {
                    "simpleqa/General".to_string()
                } else {
                    format!("simpleqa/{topic}")
                };
                let rec = serde_json::json!({
                    "external_id": 10_000_000_u64 + idx as u64,
                    "kind": "Concept",
                    "category": category,
                    "title": problem,
                    "prompt": problem,
                    "body": answer,
                    "source": "google/simpleqa-verified",
                    "license": "MIT",
                });
                writeln!(writer, "{}", serde_json::to_string(&rec)?)?;
                written += 1;
            }
        }
        "mmmlu" => {
            let content = fs::read_to_string(&input)?;
            let rows = parse_csv_rows(&content);
            for (idx, cols) in rows.into_iter().skip(1).enumerate() {
                if cols.len() < 8 {
                    continue;
                }
                let question = cols[1].trim();
                let choice_a = cols[2].trim();
                let choice_b = cols[3].trim();
                let choice_c = cols[4].trim();
                let choice_d = cols[5].trim();
                let ans_letter = cols[6].trim();
                let subject = cols[7].trim();
                let ans_text = match ans_letter {
                    "A" => choice_a,
                    "B" => choice_b,
                    "C" => choice_c,
                    "D" => choice_d,
                    _ => "",
                };
                if question.is_empty() || ans_text.is_empty() {
                    continue;
                }
                let category = if subject.is_empty() {
                    "mmmlu/general".to_string()
                } else {
                    format!("mmmlu/{subject}")
                };
                let rec = serde_json::json!({
                    "external_id": 20_000_000_u64 + idx as u64,
                    "kind": "Concept",
                    "category": category,
                    "title": question,
                    "prompt": question,
                    "body": ans_text,
                    "source": "openai/MMMLU",
                    "license": "MIT",
                });
                writeln!(writer, "{}", serde_json::to_string(&rec)?)?;
                written += 1;
            }
        }
        "gsm8k" => {
            let reader = BufReader::new(File::open(input)?);
            for (idx, line_res) in reader.lines().enumerate() {
                let line = line_res.map_err(|e| {
                    format!("{input}: line {}: failed to read JSONL line: {e}", idx + 1)
                })?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                    continue;
                };
                let q = val
                    .get("question")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                let raw_a = val
                    .get("answer")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                if q.is_empty() || raw_a.is_empty() {
                    continue;
                }
                let clean_a = strip_gsm8k_calc_tags(raw_a);
                let rec = serde_json::json!({
                    "external_id": 30_000_000_u64 + idx as u64,
                    "kind": "Concept",
                    "title": q,
                    "prompt": q,
                    "body": clean_a,
                    "source": "openai/gsm8k",
                    "license": "MIT",
                });
                writeln!(writer, "{}", serde_json::to_string(&rec)?)?;
                written += 1;
            }
        }
        "bpo" => {
            let bytes = fs::read(&input)?;
            let arr: Vec<serde_json::Value> = serde_json::from_slice(&bytes)?;
            for (idx, val) in arr.into_iter().enumerate() {
                let prompt = val
                    .get("prompt")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                let opt_prompt = val
                    .get("optimized_prompt")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                let good = val
                    .get("good_res")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                let q = if !prompt.is_empty() {
                    prompt
                } else {
                    opt_prompt
                };
                if q.is_empty() || good.is_empty() {
                    continue;
                }
                let rec = serde_json::json!({
                    "external_id": 40_000_000_u64 + idx as u64,
                    "kind": "Dialogue",
                    "title": q,
                    "prompt": q,
                    "body": good,
                    "source": "zai-org/BPO",
                    "license": "Apache-2.0",
                });
                writeln!(writer, "{}", serde_json::to_string(&rec)?)?;
                written += 1;
            }
        }
        "deepsearchqa" => {
            let content = fs::read_to_string(&input)?;
            let rows = parse_csv_rows(&content);
            for (idx, cols) in rows.into_iter().skip(1).enumerate() {
                if cols.len() < 3 {
                    continue;
                }
                let problem = cols[0].trim();
                let cat = cols[1].trim();
                let answer = cols[2].trim();
                if problem.is_empty() || answer.is_empty() {
                    continue;
                }
                let category = if cat.is_empty() {
                    "deepsearchqa/General".to_string()
                } else {
                    format!("deepsearchqa/{cat}")
                };
                let rec = serde_json::json!({
                    "external_id": 50_000_000_u64 + idx as u64,
                    "kind": "Concept",
                    "category": category,
                    "title": problem,
                    "prompt": problem,
                    "body": answer,
                    "source": "google/deepsearchqa",
                    "license": "Apache-2.0",
                });
                writeln!(writer, "{}", serde_json::to_string(&rec)?)?;
                written += 1;
            }
        }
        "aqua" => {
            let reader = BufReader::new(File::open(input)?);
            for (idx, line_res) in reader.lines().enumerate() {
                let line = line_res.map_err(|e| {
                    format!("{input}: line {}: failed to read JSONL line: {e}", idx + 1)
                })?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                    continue;
                };
                let q = val
                    .get("question")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                let rationale = val
                    .get("rationale")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                let correct = val
                    .get("correct")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                if q.is_empty() || rationale.is_empty() {
                    continue;
                }
                let body = if correct.is_empty() {
                    rationale.to_string()
                } else {
                    format!("{rationale}\nAnswer: {correct}")
                };
                let rec = serde_json::json!({
                    "external_id": 60_000_000_u64 + idx as u64,
                    "kind": "Concept",
                    "title": q,
                    "prompt": q,
                    "body": body,
                    "source": "google-deepmind/AQuA",
                    "license": "Apache-2.0",
                });
                writeln!(writer, "{}", serde_json::to_string(&rec)?)?;
                written += 1;
            }
        }
        "frontierscience" => {
            let reader = BufReader::new(File::open(input)?);
            for (idx, line_res) in reader.lines().enumerate() {
                let line = line_res.map_err(|e| {
                    format!("{input}: line {}: failed to read JSONL line: {e}", idx + 1)
                })?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                    continue;
                };
                let problem = val
                    .get("problem")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                let answer = val
                    .get("answer")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                let subject = val
                    .get("subject")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("science")
                    .trim();
                if problem.is_empty() || answer.is_empty() {
                    continue;
                }
                let rec = serde_json::json!({
                    "external_id": 70_000_000_u64 + idx as u64,
                    "kind": "Concept",
                    "category": format!("frontierscience/{subject}"),
                    "title": problem,
                    "prompt": problem,
                    "body": answer,
                    "source": "openai/frontierscience",
                    "license": "Apache-2.0",
                });
                writeln!(writer, "{}", serde_json::to_string(&rec)?)?;
                written += 1;
            }
        }
        "wmt24pp" => {
            let reader = BufReader::new(File::open(input)?);
            for (idx, line_res) in reader.lines().enumerate() {
                let line = line_res.map_err(|e| {
                    format!("{input}: line {}: failed to read JSONL line: {e}", idx + 1)
                })?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                    continue;
                };
                if val
                    .get("is_bad_source")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false)
                {
                    continue;
                }
                let domain = val
                    .get("domain")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("general")
                    .trim();
                if domain.eq_ignore_ascii_case("canary") {
                    continue;
                }
                let src = val
                    .get("source")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                let tgt = val
                    .get("target")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                if src.is_empty() || tgt.is_empty() {
                    continue;
                }
                let rec = serde_json::json!({
                    "external_id": 80_000_000_u64 + idx as u64,
                    "kind": "Concept",
                    "category": format!("wmt24pp/{domain}"),
                    "title": tgt,
                    "prompt": tgt,
                    "body": format!("{tgt} ({src})"),
                    "source": "google/wmt24pp",
                    "license": "Apache-2.0",
                });
                writeln!(writer, "{}", serde_json::to_string(&rec)?)?;
                written += 1;
            }
        }
        "longwriter" => {
            let reader = BufReader::new(File::open(input)?);
            for (idx, line_res) in reader.lines().enumerate() {
                let line = line_res.map_err(|e| {
                    format!("{input}: line {}: failed to read JSONL line: {e}", idx + 1)
                })?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                    continue;
                };
                let Some(msgs) = val.get("messages").and_then(serde_json::Value::as_array) else {
                    continue;
                };
                if msgs.len() < 2 {
                    continue;
                }
                let prompt = msgs[0]
                    .get("content")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                let answer = msgs[1]
                    .get("content")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim();
                if prompt.is_empty() || answer.is_empty() {
                    continue;
                }
                // 英語DBの純度を保つため ASCII 比率の高い英語レコードのみ抽出
                let total_chars = prompt.chars().count().max(1);
                let ascii_chars = prompt.chars().filter(char::is_ascii).count();
                if ascii_chars * 100 / total_chars < 80 {
                    continue;
                }
                let title: String = prompt.chars().take(160).collect();
                let body: String = answer.chars().take(2400).collect();
                let rec = serde_json::json!({
                    "external_id": 90_000_000_u64 + idx as u64,
                    "kind": "Dialogue",
                    "title": title,
                    "prompt": prompt,
                    "body": body,
                    "source": "zai-org/LongWriter-6k",
                    "license": "Apache-2.0",
                });
                writeln!(writer, "{}", serde_json::to_string(&rec)?)?;
                written += 1;
            }
        }
        other => return Err(format!("unsupported --format: {other}").into()),
    }
    writer.flush()?;
    Ok(written)
}

fn parse_csv_rows(content: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = content.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
        } else {
            match ch {
                '"' => in_quotes = true,
                ',' => {
                    row.push(std::mem::take(&mut field));
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    row.push(std::mem::take(&mut field));
                    rows.push(std::mem::take(&mut row));
                }
                '\n' => {
                    row.push(std::mem::take(&mut field));
                    rows.push(std::mem::take(&mut row));
                }
                _ => field.push(ch),
            }
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows
}

fn strip_gsm8k_calc_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("<<") {
        out.push_str(&rest[..start]);
        if let Some(end) = rest[start + 2..].find(">>") {
            rest = &rest[start + 2 + end + 2..];
        } else {
            rest = &rest[start + 2..];
        }
    }
    out.push_str(rest);
    out.replace("####", "Answer:")
}

fn cmd_calibrate(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut output: Option<String> = None;
    let mut profile: Option<String> = None;
    let mut cfg = CalibrationConfig::default();
    let mut inputs: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--output" | "-o" => {
                i += 1;
                output = Some(args.get(i).ok_or("missing value for --output")?.clone());
            }
            "--profile" => {
                i += 1;
                profile = Some(args.get(i).ok_or("missing value for --profile")?.clone());
            }
            "--dim" | "-d" => {
                i += 1;
                cfg.compile_options.dimensions = args.get(i).ok_or("missing --dim")?.parse()?;
            }
            "--rounds" => {
                i += 1;
                cfg.rounds = args.get(i).ok_or("missing --rounds")?.parse()?;
            }
            "--samples" => {
                i += 1;
                cfg.sample_size = args.get(i).ok_or("missing --samples")?.parse()?;
            }
            "--eval-queries" => {
                i += 1;
                cfg.eval_queries_count = args.get(i).ok_or("missing --eval-queries")?.parse()?;
            }
            "--lang" => {
                i += 1;
                cfg.language = args.get(i).ok_or("missing --lang")?.clone();
            }
            "--model" => {
                i += 1;
                cfg.model = args.get(i).ok_or("missing --model")?.clone();
            }
            "--endpoint" => {
                i += 1;
                cfg.endpoint = args.get(i).ok_or("missing --endpoint")?.clone();
            }
            "--max-tokens" => {
                i += 1;
                cfg.max_tokens = args.get(i).ok_or("missing --max-tokens")?.parse()?;
            }
            "--limit" => {
                i += 1;
                cfg.compile_options.max_records_per_source =
                    Some(args.get(i).ok_or("missing --limit")?.parse()?);
            }
            "--max-edges" => {
                i += 1;
                cfg.compile_options.max_edges_per_node =
                    args.get(i).ok_or("missing --max-edges")?.parse()?;
            }
            other => inputs.push(PathBuf::from(other)),
        }
        i += 1;
    }

    let output = output.ok_or("missing --output OUT.loope")?;
    let profile = profile.ok_or("missing --profile PROFILE.json")?;
    if inputs.is_empty() {
        return Err("provide at least one input source".into());
    }

    let input_refs: Vec<&Path> = inputs.iter().map(PathBuf::as_path).collect();
    let report =
        run_teacher_calibration_loop(&input_refs, Path::new(&output), Path::new(&profile), &cfg)?;

    serde_json::to_writer_pretty(io::stdout().lock(), &report)?;
    println!();
    Ok(())
}

fn cmd_supervise(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut supervised_jsqnl: Option<String> = None;
    let mut output: Option<String> = None;
    let mut compile_opts = CompileOptions::default();
    let mut sup_cfg = SuperviseConfig {
        limit: None,
        ..SuperviseConfig::default()
    };
    let mut inputs: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--supervised-jsqnl" => {
                i += 1;
                supervised_jsqnl = Some(
                    args.get(i)
                        .ok_or("missing value for --supervised-jsqnl")?
                        .clone(),
                );
            }
            "--output" | "-o" => {
                i += 1;
                output = Some(args.get(i).ok_or("missing value for --output")?.clone());
            }
            "--dim" | "-d" => {
                i += 1;
                compile_opts.dimensions = args.get(i).ok_or("missing --dim")?.parse()?;
            }
            "--model" => {
                i += 1;
                sup_cfg.model = args.get(i).ok_or("missing --model")?.clone();
            }
            "--endpoint" => {
                i += 1;
                sup_cfg.endpoint = args.get(i).ok_or("missing --endpoint")?.clone();
            }
            "--limit" => {
                i += 1;
                sup_cfg.limit = Some(args.get(i).ok_or("missing --limit")?.parse()?);
            }
            "--concurrency" => {
                i += 1;
                sup_cfg.concurrency = args.get(i).ok_or("missing --concurrency")?.parse()?;
            }
            "--max-tokens" => {
                i += 1;
                sup_cfg.max_tokens = args.get(i).ok_or("missing --max-tokens")?.parse()?;
            }
            "--min-quality" => {
                i += 1;
                compile_opts.min_quality = args.get(i).ok_or("missing --min-quality")?.parse()?;
            }
            other => inputs.push(PathBuf::from(other)),
        }
        i += 1;
    }

    let jsqnl_path = supervised_jsqnl.ok_or("missing --supervised-jsqnl TEACHER.jsqnl")?;
    if inputs.is_empty() {
        return Err("provide at least one input source".into());
    }

    let input_refs: Vec<&Path> = inputs.iter().map(PathBuf::as_path).collect();
    let sup_report = supervise_sources_to_jsqnl(&input_refs, Path::new(&jsqnl_path), &sup_cfg)?;

    let mut compile_report = None;
    if let Some(out_str) = &output {
        let mut out_path = PathBuf::from(out_str);
        let mut learner = BinaryPreLearner::default();
        learner.pre_learn(
            &mut out_path,
            PreLearnInput {
                sources: vec![PathBuf::from(&jsqnl_path)],
                options: compile_opts,
                profile: None,
            },
        )?;
        compile_report = learner.last_report;
    }

    let summary = serde_json::json!({
        "supervised_jsqnl": jsqnl_path,
        "output": output,
        "supervise_report": sup_report,
        "compile_report": compile_report,
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &summary)?;
    println!();
    Ok(())
}

fn cmd_inject(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let db_path = args.first().ok_or("missing OVERLAY.loope")?;
    let mut dim: Option<usize> = None;
    let mut title = String::new();
    let mut body = String::new();
    let mut prompt = String::new();
    let mut kind = NodeKind::Injected;
    let mut local_links: Vec<u32> = Vec::new();
    let mut cross_links: Vec<CrossLink> = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dim" | "-d" => {
                i += 1;
                dim = Some(args.get(i).ok_or("missing --dim value")?.parse()?);
            }
            "--title" => {
                i += 1;
                title = args.get(i).ok_or("missing --title value")?.clone();
            }
            "--body" => {
                i += 1;
                body = args.get(i).ok_or("missing --body value")?.clone();
            }
            "--prompt" => {
                i += 1;
                prompt = args.get(i).ok_or("missing --prompt value")?.clone();
            }
            "--kind" => {
                i += 1;
                kind = match args.get(i).map(String::as_str) {
                    Some("concept") => NodeKind::Concept,
                    Some("dialogue") => NodeKind::Dialogue,
                    Some("injected") => NodeKind::Injected,
                    _ => return Err("expected --kind concept|dialogue|injected".into()),
                };
            }
            "--link" => {
                i += 1;
                let id: u32 = args.get(i).ok_or("missing --link value")?.parse()?;
                local_links.push(id);
            }
            "--cross-link" => {
                i += 1;
                let spec = args.get(i).ok_or("missing --cross-link DB:NODE_ID")?;
                let (db_name, node_str) = spec
                    .split_once(':')
                    .ok_or("expected --cross-link DB_NAME:NODE_ID")?;
                let target_node_id: u32 = node_str.parse()?;
                cross_links.push(CrossLink {
                    target_db: db_name.to_string(),
                    target_node_id,
                });
            }
            other => return Err(format!("unknown inject flag: {other}").into()),
        }
        i += 1;
    }

    if title.trim().is_empty() || body.trim().is_empty() {
        return Err("inject requires non-empty --title and --body".into());
    }
    let path = Path::new(db_path);
    let mut bank = match dim {
        Some(d) => MemoryBank::with_dimensions(d)?,
        None => MemoryBank::default(),
    };
    let name = db_display_name(path, "overlay");
    bank.mount_overlay_file(name, path)?;

    let mut post = OverlayPostLearner::default();
    post.post_learn(
        &mut bank,
        PostLearnInput {
            title,
            body,
            prompt,
            kind,
            local_links,
            cross_links,
        },
    )?;

    let out = serde_json::json!({
        "injected_node_id": post.last_node_id,
        "dimensions": bank.dimensions(),
        "mounted": bank.summary(),
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &out)?;
    println!();
    Ok(())
}

fn cmd_query(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t_open = Instant::now();
    let golden_archives = loope::golden_chat::mounted()?;
    loope::chat_lexicon::dimensions_and_terms()?;
    let mut base_paths: Vec<String> = Vec::new();
    let mut overlay_path: Option<String> = None;
    let mut epar_val = 3.5_f64;
    let mut gpar_val = 8.0_f64;
    let mut lpar_str = "6".to_string();
    let mut max_hops = 4_usize;
    let mut threshold = 0.25_f32;
    let mut query_parts = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--db" => {
                i += 1;
                base_paths.push(args.get(i).ok_or("missing --db path")?.clone());
            }
            "--overlay" => {
                i += 1;
                overlay_path = Some(args.get(i).ok_or("missing --overlay path")?.clone());
            }
            "--epar" => {
                i += 1;
                epar_val = args.get(i).ok_or("missing --epar")?.parse()?;
            }
            "--gpar" => {
                i += 1;
                gpar_val = args.get(i).ok_or("missing --gpar")?.parse()?;
            }
            "--lpar" => {
                i += 1;
                lpar_str = args.get(i).ok_or("missing --lpar")?.clone();
            }
            "--hops" => {
                i += 1;
                max_hops = args.get(i).ok_or("missing --hops")?.parse()?;
            }
            "--threshold" => {
                i += 1;
                threshold = args.get(i).ok_or("missing --threshold")?.parse()?;
            }
            "--" => {
                query_parts.extend_from_slice(&args[i + 1..]);
                break;
            }
            flag if flag.starts_with("--") => return Err(format!("unknown query option: {flag}").into()),
            other => {
                // 後方互換: 最初の位置引数が .loope なら --db として扱う
                if base_paths.is_empty()
                    && overlay_path.is_none()
                    && query_parts.is_empty()
                    && other.ends_with(".loope")
                {
                    base_paths.push(other.to_string());
                } else {
                    query_parts.push(other.to_string());
                }
            }
        }
        i += 1;
    }

    if base_paths.is_empty() && overlay_path.is_none() && golden_archives.is_empty() {
        return Err("provide at least one --db BASE.loope or --overlay OVERLAY.loope".into());
    }
    let query = query_parts.join(" ");
    if query.trim().is_empty() {
        return Err("missing query text".into());
    }

    let (params, lpar, config) =
        build_validated_query_runtime(epar_val, gpar_val, &lpar_str, max_hops, threshold)?;

    let bank = open_query_bank(&base_paths, overlay_path.as_deref())?;
    let mount_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let outcome = GraphEngine::new(&bank).run(&query, &lpar, params, config);
    let out = serde_json::json!({
        "mount_ms": mount_ms,
        "dimensions": bank.dimensions(),
        "mounted": bank.summary(),
        "golden_archives": golden_archives,
        "query": query,
        "outcome": outcome,
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &out)?;
    println!();
    Ok(())
}

fn open_query_bank(base_paths: &[String], overlay: Option<&str>) -> io::Result<MemoryBank> {
    let mut bank = MemoryBank::default();
    for spec in base_paths {
        bank.mount_base_spec(spec)?;
    }
    if let Some(ov) = overlay {
        let path = Path::new(ov);
        bank.mount_overlay_file(db_display_name(path, "overlay"), path)?;
    }
    Ok(bank)
}

fn build_validated_query_runtime(
    epar_val: f64,
    gpar_val: f64,
    lpar_str: &str,
    max_hops: usize,
    threshold: f32,
) -> Result<
    (
        loope::parameters::JudgmentParameters,
        LPar,
        GraphQueryConfig,
    ),
    Box<dyn std::error::Error>,
> {
    if !epar_val.is_finite() || !(0.0..=10.0).contains(&epar_val) {
        return Err(format!("--epar must be in 0.0..=10.0, got {epar_val}").into());
    }
    if !gpar_val.is_finite() {
        return Err(format!("--gpar must be finite, got {gpar_val}").into());
    }
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(format!("--threshold must be in 0.0..=1.0, got {threshold}").into());
    }
    let emotion_milli = (epar_val * 1000.0).round() as u16;
    let params = make_parameters(emotion_milli, gpar_val)?;
    let lpar: LPar = lpar_str.parse()?;
    let config = GraphQueryConfig {
        max_hops,
        policy: ReevaluationPolicy {
            min_similarity_threshold: threshold,
            max_anchor_weight: 0.75,
            style_weight: 0.25,
        },
        ..GraphQueryConfig::default()
    };
    Ok((params, lpar, config))
}

fn cmd_chat(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t_open = Instant::now();
    let golden_archives = loope::golden_chat::mounted()?;
    loope::chat_lexicon::dimensions_and_terms()?;
    use std::io::{BufRead, Write};

    let mut session_input: Option<PathBuf> = None;
    let mut session_path: Option<PathBuf> = None;
    let mut raw = false;
    let mut base_paths: Vec<String> = Vec::new();
    let mut overlay_path: Option<String> = None;
    let mut epar_val = 3.5_f64;
    let mut gpar_val = 8.0_f64;
    let mut lpar_str = "6".to_string();
    let mut max_hops = 4_usize;
    let mut threshold = 0.25_f32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--db" => {
                i += 1;
                base_paths.push(args.get(i).ok_or("missing --db path")?.clone());
            }
            "--overlay" => {
                i += 1;
                overlay_path = Some(args.get(i).ok_or("missing --overlay path")?.clone());
            }
            "--epar" => {
                i += 1;
                epar_val = args.get(i).ok_or("missing --epar")?.parse()?;
            }
            "--gpar" => {
                i += 1;
                gpar_val = args.get(i).ok_or("missing --gpar")?.parse()?;
            }
            "--lpar" => {
                i += 1;
                lpar_str = args.get(i).ok_or("missing --lpar")?.clone();
            }
            "--hops" => {
                i += 1;
                max_hops = args.get(i).ok_or("missing --hops")?.parse()?;
            }
            "--threshold" => {
                i += 1;
                threshold = args.get(i).ok_or("missing --threshold")?.parse()?;
            }
            "--session-in" => {
                i += 1;
                session_input = Some(PathBuf::from(args.get(i).ok_or("missing session input path")?));
            }
            "--session-out" => {
                i += 1;
                session_path = Some(PathBuf::from(args.get(i).ok_or("missing session output path")?));
            }
            "--raw" => raw = true,
            flag if flag.starts_with("--") => return Err(format!("unknown chat option: {flag}").into()),
            other => base_paths.push(other.to_string()),
        }
        i += 1;
    }

    if base_paths.is_empty() && overlay_path.is_none() && session_input.is_none() && golden_archives.is_empty() {
        return Err("provide --db BASE.loope, --overlay OVERLAY.loope or --session-in SESSION.jsqnl".into());
    }
    // DB マウント前に --epar / --gpar / --lpar / --threshold を query と同一基準で厳格検証する
    let (params, lpar, config) =
        build_validated_query_runtime(epar_val, gpar_val, &lpar_str, max_hops, threshold)?;

    let bank = open_query_bank(&base_paths, overlay_path.as_deref())?;
    let mount_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "LoopE Interactive Chat (Attention-Drip v2 + Bamboo-Drip + Espresso-Drip) | {} DBs mounted in {:.2}ms | commands: /reset, /exit",
        bank.summary().len() + golden_archives.len(),
        mount_ms
    );

    // Publish a complete JSQNL base on normal exit. A concurrent chat using
    // the same destination cannot replace a session that was published first.
    let mut transcript = if let Some(path) = session_path.as_deref() {
        if path.try_exists()? {
            return Err(format!("session output already exists: {}", path.display()).into());
        }
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let mut file = tempfile::NamedTempFile::new_in(parent)?;
        writeln!(file, "-- JSQNL: 1")?;
        writeln!(file, "{}", session_file::SCHEMA)?;
        Some(file)
    } else {
        None
    };
    let mut session = loope::graph_engine::DripSession::default();
    let (mut turn, mut segment) = match session_input.as_deref() {
        Some(path) => session_file::restore(
            path, &mut session, transcript.as_mut().map(|file| file.as_file_mut()), &bank,
        )?,
        None => (0_i64, 1_i64),
    };
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    loop {
        if !raw {
            print!("\n> ");
            stdout.flush()?;
        }
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let q = line.trim();
        if q.is_empty() {
            continue;
        }
        if matches!(q, "/exit" | "/quit" | "exit" | "quit") {
            break;
        }
        if q == "/reset" {
            session.reset();
            segment = segment.checked_add(1).ok_or("segment overflow")?;
            if let Some(file) = &mut transcript {
                writeln!(file, "{}", session_file::RESET)?;
            }
            if raw { eprintln!("[session reset]"); } else { println!("[session reset]"); }
            continue;
        }
        let engine = GraphEngine::new(&bank);
        let outcome = session.ask(&engine, q, &lpar, params, config);
        if let Some(file) = &mut transcript {
            turn = turn.checked_add(1).ok_or("turn overflow")?;
            let row = serde_json::json!({
                "turn": turn, "segment": segment, "prompt": q,
                "response": outcome.assembled_text, "status": outcome.status,
            });
            session_file::write_turn(file, &session, &row)?;
        }
        if raw {
            serde_json::to_writer(&mut stdout, &outcome)?;
            writeln!(stdout)?;
            stdout.flush()?;
            continue;
        }
        let total_ms = outcome.entry_lookup_ms + outcome.drip_ms + outcome.payload_seek_ms;
        let trace: Vec<String> = outcome
            .steps
            .iter()
            .map(|s| format!("{}({})", s.decision, s.via))
            .collect();
        if outcome.status == "Output" {
            println!("{}", outcome.assembled_text);
        } else if outcome.status == "DripCountExhausted" {
            println!("[DripCountExhausted: 反復上限に達しました]");
        } else {
            println!("[Break: 根拠または必須条件が不足しているため回答を保留しました]");
        }
        eprintln!(
            "  [{:.2}ms | {} | {}]",
            total_ms,
            outcome.status,
            trace.join(" -> ")
        );
    }
    if let (Some(mut file), Some(path)) = (transcript, session_path) {
        file.flush()?;
        file.persist_noclobber(path)?;
    }
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let db_path = args.first().ok_or("missing DB.loope")?;
    let t0 = Instant::now();
    let path = Path::new(db_path);
    let info = match loope::golden_ratio::compressed_flag(path)? {
        Some(compressed) => golden::info(path, compressed)?,
        None => serde_json::to_value(BinaryGraphDb::inspect_header(path)?)?,
    };
    let inspect_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let out = serde_json::json!({
        "path": db_path,
        "inspect_ms": inspect_ms,
        "header": info,
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &out)?;
    println!();
    Ok(())
}

fn db_display_name(path: &Path, fallback: &str) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback)
        .to_string()
}
