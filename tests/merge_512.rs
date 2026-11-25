use loope::chat::{ChatEngine, GenerateRequest};
use loope::knowledge::{
    DIMENSIONS, FixedVector, MERGED_DIMENSIONS, VectorKnowledgeDb, VectorSearchError,
};
use loope::merge::{
    DialogueAsset, MergedLane, RawDialogueData, RawDialogueMessage, RawDialogueRecord,
    load_merged_file, merge_databases, save_merged_file,
};
use loope::vector_compiler::{Article, Row, compile};
use serde_json::Value;

fn sample_fact_and_dialogue() -> (loope::vector_compiler::ArticleDb, DialogueAsset) {
    let rows = [
        (
            1,
            "William Howard Taft III",
            "American diplomat",
            "William Howard Taft III was an American diplomat who served as Ambassador to Ireland.",
        ),
        (
            2,
            "1 sen coin",
            "Former unit of Japanese currency",
            "The one sen coin was a Japanese coin worth one-hundredth of a Japanese yen, as 100 sen equalled 1 yen.",
        ),
    ]
    .into_iter()
    .map(|(id, name, desc, summary)| {
        Ok(Row {
            archive_row: id,
            article: Article {
                name: Some(name.into()),
                description: Some(desc.into()),
                summary: Some(summary.into()),
            },
            additional_entities: Value::Null,
            main_entity: Value::Null,
            url: None,
            license: Value::Null,
            in_language: Value::String("en".into()),
        })
    });
    let (fact_db, _) = compile(rows, "test.jsqnl", 2).unwrap();

    let mut dlg_vec = vec![0.0; DIMENSIONS];
    dlg_vec[0] = 1.0;
    let dialogue_asset = DialogueAsset {
        format: "loope-dialogues-v1".into(),
        idf: vec![1.0; DIMENSIONS],
        records: vec![
            (
                "chat/1".into(),
                RawDialogueRecord {
                    data: RawDialogueData {
                        messages: vec![
                            RawDialogueMessage {
                                role: "user".into(),
                                content: "Who are you?".into(),
                            },
                            RawDialogueMessage {
                                role: "assistant".into(),
                                content: "I am a friendly conversational assistant. Glad to help."
                                    .into(),
                            },
                        ],
                    },
                    vector: dlg_vec.clone(),
                    category: 0,
                },
            ),
            (
                "chat/2".into(),
                RawDialogueRecord {
                    data: RawDialogueData {
                        messages: vec![
                            RawDialogueMessage {
                                role: "user".into(),
                                content: "Can you help me?".into(),
                            },
                            RawDialogueMessage {
                                role: "assistant".into(),
                                content: "Certainly. Glad to help.".into(),
                            },
                        ],
                    },
                    vector: dlg_vec.clone(),
                    category: 0,
                },
            ),
            (
                "chat/3".into(),
                RawDialogueRecord {
                    data: RawDialogueData {
                        messages: vec![
                            RawDialogueMessage {
                                role: "user".into(),
                                content: "Tell me something cool!".into(),
                            },
                            RawDialogueMessage {
                                role: "assistant".into(),
                                content: "Great question! I hope this helps!".into(),
                            },
                        ],
                    },
                    vector: dlg_vec,
                    category: 1,
                },
            ),
        ],
    };

    (fact_db, dialogue_asset)
}

#[test]
fn merge_produces_512_dim_loope_db_and_round_trips() {
    let (fact_db, dialogue_asset) = sample_fact_and_dialogue();
    let (merged_db, query_space, report) = merge_databases(&fact_db, &dialogue_asset).unwrap();

    assert_eq!(report.dimensions, MERGED_DIMENSIONS);
    assert_eq!(report.fact_records, 2);
    assert!(report.dialogue_records >= 2);
    assert!(report.style_records >= 2);

    // 512-dim LoopeDb rejects 256-dim queries and accepts 512-dim queries.
    assert_eq!(
        merged_db.search_top_k(&[0.0; DIMENSIONS], None, 1),
        Err(VectorSearchError::InvalidQueryDimension {
            expected: MERGED_DIMENSIONS,
            actual: DIMENSIONS,
        })
    );
    let q512 = query_space.vectorize_query("Japanese currency sen coin yen");
    let hits = merged_db.search_top_k(&q512, None, 3).unwrap();
    assert!(!hits.is_empty());
    assert_eq!(hits[0].0.category.lane, MergedLane::Fact);

    // Fact vectors occupy [0..256]; Dialogue vectors occupy [256..512].
    for (_, rec) in merged_db.iter() {
        let v = rec.vector.as_slice();
        assert_eq!(v.len(), MERGED_DIMENSIONS);
        match rec.category.lane {
            MergedLane::Fact => assert!(v[DIMENSIONS..].iter().all(|&x| x == 0.0)),
            MergedLane::Dialogue | MergedLane::Style => {
                assert!(v[..DIMENSIONS].iter().all(|&x| x == 0.0))
            }
        }
    }

    // Round-trip save & load as a single .loope file.
    let path = std::env::temp_dir().join(format!(
        "loope-merged-512-{}-{}.loope",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    save_merged_file(&path, &merged_db, &query_space).unwrap();
    let (reloaded_db, reloaded_space) = load_merged_file(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(reloaded_db, merged_db);
    assert_eq!(reloaded_space.dialogue_idf.len(), DIMENSIONS);
}

#[test]
fn merged_512_engine_routes_who_are_you_to_dialogue_not_fact() {
    let (fact_db, dialogue_asset) = sample_fact_and_dialogue();
    let (merged_db, query_space, _) = merge_databases(&fact_db, &dialogue_asset).unwrap();
    let engine = ChatEngine::new(merged_db, query_space);

    // "Who are you?" must NOT match "William Howard Taft III" via stopword "who"!
    let who = engine
        .generate(&GenerateRequest {
            query: "Who are you?".into(),
            emotion_milli: 2_000,
            gyro: 9.0,
            lpar: "10".into(),
            min_similarity_threshold: 0.25,
            max_anchor_weight: 0.85,
            style_weight: 0.50,
            top_k: 12,
            allow_drift_candidate: true,
        })
        .unwrap();
    assert_eq!(who.outcome, "Output");
    assert_eq!(who.winning_lane, "Dialogue");
    assert!(who.generated_text.contains("assistant"));
    assert!(!who.generated_text.contains("Taft"));

    // Factual query still routes to Fact and respects E-par style selection.
    let fact = engine
        .generate(&GenerateRequest {
            query: "Japanese currency sen coin yen".into(),
            emotion_milli: 9_500,
            gyro: 9.0,
            lpar: "10".into(),
            min_similarity_threshold: 0.25,
            max_anchor_weight: 0.85,
            style_weight: 0.50,
            top_k: 12,
            allow_drift_candidate: true,
        })
        .unwrap();
    assert_eq!(fact.outcome, "Output");
    assert_eq!(fact.winning_lane, "Fact");
    assert!(fact.generated_text.starts_with("Great question!"));
    assert!(fact.generated_text.contains("1 sen coin"));

    // Out-of-domain query returns Break.
    let broke = engine
        .generate(&GenerateRequest {
            query: "What is Android in smartphone?".into(),
            emotion_milli: 5_000,
            gyro: 7.0,
            lpar: "10".into(),
            min_similarity_threshold: 0.28,
            max_anchor_weight: 0.85,
            style_weight: 0.50,
            top_k: 12,
            allow_drift_candidate: true,
        })
        .unwrap();
    assert_eq!(broke.outcome, "Break");
    assert_eq!(broke.winning_lane, "Break");

    // FixedVector enforces dimension at construction.
    assert!(FixedVector::<MERGED_DIMENSIONS>::new(vec![0.0; DIMENSIONS]).is_err());
}
