use std::path::Path;
use std::time::Instant;

use loope::chat::{ChatEngine, GenerateRequest};
use loope::merge::{DialogueAsset, load_merged_file, merge_databases};
use loope::vector_compiler::{ArticleCodec, ArticleDb};

fn run_case(engine: &ChatEngine, label: &str, query: &str, emotion_milli: u16, gyro: f64) {
    let req = GenerateRequest {
        query: query.to_string(),
        emotion_milli,
        gyro,
        lpar: "10".to_string(),
        min_similarity_threshold: 0.28,
        max_anchor_weight: 0.85,
        style_weight: 0.50,
        top_k: 16,
        allow_drift_candidate: true,
    };
    let resp = engine.generate(&req).expect("generation failed");

    println!("\n=== {label} ===");
    println!(
        "Query: {:?} | E-par={:.3}, G-par={:.1} | Lane={} Outcome={}",
        query,
        f64::from(emotion_milli) / 1000.0,
        gyro,
        resp.winning_lane,
        resp.outcome
    );
    for step in &resp.steps {
        println!(
            "  step {}: {} {:?} {:?} (anchor_sim={:.3})",
            step.step, step.phase, step.decision, step.text, step.anchor_similarity
        );
    }
    println!("  Generated: {}", resp.generated_text);
    println!(
        "  Timing: vectorize={:.3} ms, inference(512d Top-K + Drip)={:.3} ms, final_anchor={:.3}",
        resp.vectorize_ms, resp.inference_ms, resp.final_anchor_similarity
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let engine = match args.as_slice() {
        [merged_path] => {
            let t0 = Instant::now();
            let (db, space) = load_merged_file(Path::new(merged_path))?;
            let engine = ChatEngine::new(db, space);
            let (f, d, s) = engine.counts();
            println!(
                "[Loaded Merged 512d LoopeDb] {merged_path} ({f} Fact + {d} Dialogue + {s} Style) in {:.2} ms",
                t0.elapsed().as_secs_f64() * 1000.0
            );
            engine
        }
        [fact_path, dialogue_path] => {
            let t0 = Instant::now();
            let fact_db = ArticleDb::load(Path::new(fact_path), &ArticleCodec)?;
            let dlg = DialogueAsset::load(Path::new(dialogue_path))?;
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let (db, space, report) = merge_databases(&fact_db, &dlg)?;
            let merge_ms = t1.elapsed().as_secs_f64() * 1000.0;
            println!(
                "[Merged 256+256 -> 512d LoopeDb] {} total ({} Fact + {} Dialogue + {} Style) | load={load_ms:.2} ms, merge={merge_ms:.2} ms",
                report.total_records,
                report.fact_records,
                report.dialogue_records,
                report.style_records
            );
            ChatEngine::new(db, space)
        }
        _ => {
            println!(
                "[Fallback 512d Mode] pass <MERGED_512.loope> or <FACT.loope> <DIALOGUE.loope>"
            );
            ChatEngine::fallback()
        }
    };

    run_case(
        &engine,
        "Case 1: Self-intro (Dialogue Subspace [256..512])",
        "Who are you?",
        3_500,
        8.5,
    );
    run_case(
        &engine,
        "Case 2: 1 sen coin / Calm (E-par=1.000, G-par=9.0)",
        "Japanese currency sen coin yen",
        1_000,
        9.0,
    );
    run_case(
        &engine,
        "Case 3: 1 sen coin / Enthusiastic (E-par=9.500, G-par=9.0)",
        "Japanese currency sen coin yen",
        9_500,
        9.0,
    );
    run_case(
        &engine,
        "Case 4: 1 sen coin / Drift comparison (G-par=0.0)",
        "Japanese currency sen coin yen",
        5_000,
        0.0,
    );
    run_case(
        &engine,
        "Case 5: Shusha spring (Fact Subspace [0..256])",
        "Shusha Azerbaijan spring palace Natavan water",
        2_000,
        8.5,
    );
    run_case(
        &engine,
        "Case 6: Missing topic -> Break",
        "What is Android in smartphone?",
        5_000,
        7.0,
    );

    Ok(())
}
