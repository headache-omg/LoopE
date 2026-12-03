use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use loope::compiler::{
    CompileOptions, MemoryBank, MountLang, NodeKind, SourceItem, compile_items_to_binary,
};
use loope::graph_engine::{GraphEngine, GraphQueryConfig, make_parameters};
use loope::parameters::LPar;

const WARMUP_ROUNDS: usize = 50;
const MEASURED_ROUNDS: usize = 1_000;
const CASES: [(&str, Option<u64>); 3] = [
    ("Who are you", Some(2)),
    ("タイのテレビドラマ", Some(1)),
    ("quasar nebula", None),
];

fn benchmark(directory: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut bank = MemoryBank::default();
    for (name, lang, item) in [
        (
            "ja",
            MountLang::Ja,
            SourceItem {
                external_id: 1,
                kind: NodeKind::Concept,
                title: "Who Are You (テレビドラマ)".into(),
                body: "タイのテレビドラマ。".into(),
                prompt: String::new(),
                entity_keys: Vec::new(),
                link_keys: vec!["Who Are You".into()],
                sequence_group: None,
            },
        ),
        (
            "en",
            MountLang::En,
            SourceItem {
                external_id: 2,
                kind: NodeKind::Dialogue,
                title: "Who are you?".into(),
                body: "I am an English dialogue assistant.".into(),
                prompt: "Who are you?".into(),
                entity_keys: Vec::new(),
                link_keys: Vec::new(),
                sequence_group: None,
            },
        ),
    ] {
        let path = directory.join(format!("{name}.loope"));
        compile_items_to_binary(vec![item], &path, CompileOptions::default())?;
        bank.mount_base_file_with_lang(name, &path, lang)?;
    }

    let engine = GraphEngine::new(&bank);
    let limit: LPar = "4".parse().expect("valid benchmark limit");
    let params = make_parameters(3_000, 7.0)?;
    let config = GraphQueryConfig::default();
    let mut samples = Vec::with_capacity(MEASURED_ROUNDS * CASES.len());

    for round in 0..(WARMUP_ROUNDS + MEASURED_ROUNDS) {
        for (query, expected) in CASES {
            let start = Instant::now();
            let outcome = engine.run(black_box(query), &limit, params, config);
            let elapsed = start.elapsed();
            let first_id = outcome.visited.first().map(|node| node.external_id);
            let expected_status = if expected.is_some() { "Output" } else { "Break" };
            assert_eq!(
                (outcome.status.as_str(), first_id),
                (expected_status, expected),
                "query: {query}"
            );
            if round >= WARMUP_ROUNDS {
                samples.push(elapsed);
            }
        }
    }

    samples.sort_unstable();
    let percentile_us = |percent: usize| {
        let rank = (samples.len() * percent).div_ceil(100);
        samples[rank - 1].as_secs_f64() * 1_000_000.0
    };
    println!(
        "{} fixtures passed; {} timed queries; p50 {:.2} µs; p95 {:.2} µs",
        CASES.len(),
        samples.len(),
        percentile_us(50),
        percentile_us(95)
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = std::env::temp_dir().join(format!("loope-graph-query-{}", std::process::id()));
    fs::create_dir(&directory)?;
    let result = benchmark(&directory);
    let cleanup = fs::remove_dir_all(directory);
    result.and_then(|()| cleanup.map_err(Into::into))
}
