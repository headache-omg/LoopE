use std::io;
use std::path::Path;
use std::time::Instant;

use loope::compiler::{BinaryGraphDb, CompileOptions, NodeKind, compile_paths_to_binary};
use loope::drip::ReevaluationPolicy;
use loope::graph_engine::{GraphEngine, GraphQueryConfig, make_parameters};
use loope::parameters::LPar;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return Err("missing subcommand".into());
    };

    match cmd {
        "build" => cmd_build(&args[1..]),
        "inject" => cmd_inject(&args[1..]),
        "query" => cmd_query(&args[1..]),
        _ => {
            print_usage();
            Err(format!("unknown subcommand: {cmd}").into())
        }
    }
}

fn print_usage() {
    eprintln!(
        "usage:\n  \
         loope-compile build --output OUT.loope [--limit N] <INPUT1> [INPUT2 ...]\n  \
         loope-compile inject <DB.loope> --title TITLE --body BODY [--prompt TEXT] [--kind concept|dialogue|injected] [--link NODE_ID]\n  \
         loope-compile query <DB.loope> [--epar 3.5] [--gpar 8.0] [--lpar 6] [--hops 4] [--threshold 0.30] <QUERY>"
    );
}

fn cmd_build(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut output: Option<String> = None;
    let mut options = CompileOptions::default();
    let mut inputs: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--output" | "-o" => {
                i += 1;
                output = Some(args.get(i).ok_or("missing value for --output")?.clone());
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
            "--keep-disambiguation" => {
                options.skip_disambiguation = false;
            }
            other => inputs.push(other.to_string()),
        }
        i += 1;
    }

    let output = output.ok_or("missing --output OUT.loope")?;
    if inputs.is_empty() {
        return Err("provide at least one input (.jsqnl or .loope)".into());
    }

    let input_paths: Vec<&Path> = inputs.iter().map(Path::new).collect();
    let t0 = Instant::now();
    let report = compile_paths_to_binary(&input_paths, Path::new(&output), options)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let summary = serde_json::json!({
        "output": output,
        "inputs": inputs,
        "elapsed_ms": elapsed_ms,
        "report": report,
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &summary)?;
    println!();
    Ok(())
}

fn cmd_inject(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let db_path = args.first().ok_or("missing DB.loope")?;
    let mut title = String::new();
    let mut body = String::new();
    let mut prompt = String::new();
    let mut kind = NodeKind::Injected;
    let mut links: Vec<u32> = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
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
                    _ => NodeKind::Injected,
                };
            }
            "--link" => {
                i += 1;
                let id: u32 = args.get(i).ok_or("missing --link value")?.parse()?;
                links.push(id);
            }
            other => return Err(format!("unknown inject flag: {other}").into()),
        }
        i += 1;
    }

    let path = Path::new(db_path);
    let mut db = BinaryGraphDb::open(path)?;
    let new_id = db.inject_node(title, body, prompt, kind, &links)?;
    db.save(path)?;

    let out = serde_json::json!({
        "injected_node_id": new_id,
        "total_nodes": db.node_count(),
        "total_edges": db.edge_count(),
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &out)?;
    println!();
    Ok(())
}

fn cmd_query(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let db_path = args.first().ok_or("missing DB.loope")?;
    let mut epar_val = 3.5_f64;
    let mut gpar_val = 8.0_f64;
    let mut lpar_str = "6".to_string();
    let mut max_hops = 4_usize;
    let mut threshold = 0.25_f32;
    let mut query_parts = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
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
            other => query_parts.push(other.to_string()),
        }
        i += 1;
    }

    let query = query_parts.join(" ");
    if query.is_empty() {
        return Err("missing query text".into());
    }

    let t_open = Instant::now();
    let db = BinaryGraphDb::open(Path::new(db_path))?;
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    let emotion_milli = (epar_val.clamp(0.0, 10.0) * 1000.0).round() as u16;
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

    let outcome = GraphEngine::new(&db).run(&query, &lpar, params, config);
    let out = serde_json::json!({
        "db_open_ms": open_ms,
        "nodes": db.node_count(),
        "edges": db.edge_count(),
        "query": query,
        "outcome": outcome,
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &out)?;
    println!();
    Ok(())
}
