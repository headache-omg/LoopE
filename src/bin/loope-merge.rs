use std::io;
use std::path::Path;
use std::time::Instant;

use loope::merge::{DialogueAsset, merge_databases, save_merged_file};
use loope::vector_compiler::{ArticleCodec, ArticleDb};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [fact_path, dialogue_path, output_path] = args.as_slice() else {
        return Err("usage: loope-merge FACT.loope DIALOGUE.loope OUTPUT_512.loope".into());
    };

    let t0 = Instant::now();
    let fact_db = ArticleDb::load(Path::new(fact_path), &ArticleCodec)?;
    let fact_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let dialogue_asset = DialogueAsset::load(Path::new(dialogue_path))?;
    let dlg_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let (merged_db, query_space, report) = merge_databases(&fact_db, &dialogue_asset)?;
    let merge_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = Instant::now();
    save_merged_file(Path::new(output_path), &merged_db, &query_space)?;
    let save_ms = t3.elapsed().as_secs_f64() * 1000.0;

    let summary = serde_json::json!({
        "output": output_path,
        "report": report,
        "timing_ms": {
            "load_fact": fact_ms,
            "load_dialogue": dlg_ms,
            "merge_512": merge_ms,
            "save_merged": save_ms,
        }
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &summary)?;
    println!();
    Ok(())
}
