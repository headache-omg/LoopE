use std::cell::Cell;
use std::convert::Infallible;

use loope::core::LoopDecision;
use loope::drip::{CandidateSignal, DripStages, ReevaluationPolicy, emotion_alignment};
use loope::inference::{
    DripState, DualInferenceError, Inference, InferenceOutcome, RetrievalConfig,
};
use loope::knowledge::{
    DIMENSIONS, DialoguePair, KnowledgeRecord, LanguageCategoryDb, LoopeDb, VectorKnowledgeDb,
    VectorSearchError, cosine_similarity,
};
use loope::parameters::{EPar, GPar, JudgmentParameters, LPar};
use loope::vector_compiler::{Article, Row, compile};

type FactRecord = KnowledgeRecord<String, [f32; DIMENSIONS], usize, Vec<u32>, ()>;
type FactDb = LoopeDb<u32, FactRecord>;
type StyleRecord = KnowledgeRecord<DialoguePair, [f32; DIMENSIONS], usize, (), ()>;
type StyleDb = LoopeDb<u32, StyleRecord>;

fn basis_vector(axis: usize) -> [f32; DIMENSIONS] {
    let mut vec = [0.0; DIMENSIONS];
    vec[axis] = 1.0;
    vec
}

fn normalized_mix(axis_a: usize, weight_a: f32, axis_b: usize, weight_b: f32) -> [f32; DIMENSIONS] {
    let mut vec = [0.0; DIMENSIONS];
    vec[axis_a] = weight_a;
    vec[axis_b] = weight_b;
    let norm = (f64::from(weight_a).powi(2) + f64::from(weight_b).powi(2)).sqrt();
    if norm > 0.0 {
        vec[axis_a] = (f64::from(vec[axis_a]) / norm) as f32;
        vec[axis_b] = (f64::from(vec[axis_b]) / norm) as f32;
    }
    vec
}

fn build_fact_db() -> FactDb {
    let mut db = FactDb::default();
    db.insert(
        1,
        FactRecord {
            data: "volcano_eruption".into(),
            vector: basis_vector(0),
            category: 0,
            relations: vec![100, 101],
            metadata: (),
        },
    );
    db.insert(
        2,
        FactRecord {
            data: "magma_chamber".into(),
            vector: normalized_mix(0, 0.8, 1, 0.6),
            category: 0,
            relations: vec![102, 103],
            metadata: (),
        },
    );
    db.insert(
        3,
        FactRecord {
            data: "orchestra_violin".into(),
            vector: basis_vector(2),
            category: 1,
            relations: vec![200, 201],
            metadata: (),
        },
    );
    db.insert(
        4,
        FactRecord {
            data: "volcano_concert_hybrid".into(),
            vector: normalized_mix(0, 0.9, 2, 0.4),
            category: 1,
            relations: vec![202, 203],
            metadata: (),
        },
    );
    db
}

fn build_style_db() -> StyleDb {
    let mut db = StyleDb::default();
    db.insert(
        10,
        StyleRecord {
            data: DialoguePair {
                prompt: "教えて".into(),
                response: "説明しますです。".into(),
                response_tokens: vec![900],
                emotion_milli: 1_000,
                ending: "です。".into(),
            },
            vector: basis_vector(0),
            category: 0,
            relations: (),
            metadata: (),
        },
    );
    db.insert(
        11,
        StyleRecord {
            data: DialoguePair {
                prompt: "教えて！".into(),
                response: "説明するよ！".into(),
                response_tokens: vec![901],
                emotion_milli: 9_000,
                ending: "だよ！".into(),
            },
            vector: basis_vector(0),
            category: 0,
            relations: (),
            metadata: (),
        },
    );
    db
}

#[test]
fn vector_knowledge_db_top_k_cluster_hint_and_determinism() {
    let db = build_fact_db();
    let query = basis_vector(0);

    // Without cluster hint: searches all clusters, ranked by cosine similarity descending.
    let global = db.search_top_k(&query, None, 3).unwrap();
    let names: Vec<_> = global.iter().map(|(r, _)| r.data.as_str()).collect();
    assert_eq!(
        names,
        [
            "volcano_eruption",
            "volcano_concert_hybrid",
            "magma_chamber"
        ]
    );
    assert!((global[0].1 - 1.0).abs() < 1e-6);
    assert!(global[0].1 > global[1].1 && global[1].1 > global[2].1);

    // With cluster_hint = Some(0): restricts strictly to cluster 0.
    let cluster0 = db.search_top_k(&query, Some(0), 5).unwrap();
    let names0: Vec<_> = cluster0.iter().map(|(r, _)| r.data.as_str()).collect();
    assert_eq!(names0, ["volcano_eruption", "magma_chamber"]);

    // With cluster_hint for non-existent cluster: returns empty Vec.
    assert!(db.search_top_k(&query, Some(99), 3).unwrap().is_empty());

    // top_k == 0 returns empty Vec after validating query.
    assert!(db.search_top_k(&query, None, 0).unwrap().is_empty());

    // Zero vector yields deterministic 0.0 similarities broken by ascending Key order.
    let zero = [0.0; DIMENSIONS];
    let zero_res = db.search_top_k(&zero, None, 2).unwrap();
    assert_eq!(zero_res.len(), 2);
    assert_eq!(zero_res[0].0.data, "volcano_eruption");
    assert_eq!(zero_res[1].0.data, "magma_chamber");
    assert_eq!(zero_res[0].1, 0.0);
}

#[test]
fn vector_knowledge_db_validates_dimensions_and_finiteness() {
    let mut db = LoopeDb::<u32, KnowledgeRecord<(), Vec<f32>, usize, (), ()>>::default();
    db.insert(
        1,
        KnowledgeRecord {
            data: (),
            vector: vec![1.0; DIMENSIONS],
            category: 0,
            relations: (),
            metadata: (),
        },
    );

    // Wrong query dimension.
    assert_eq!(
        db.search_top_k(&[0.0; 128], None, 1),
        Err(VectorSearchError::InvalidQueryDimension {
            expected: DIMENSIONS,
            actual: 128,
        })
    );

    // Non-finite query.
    let mut nan_query = [0.0; DIMENSIONS];
    nan_query[5] = f32::NAN;
    assert_eq!(
        db.search_top_k(&nan_query, None, 1),
        Err(VectorSearchError::NonFiniteQuery)
    );

    // Invalid record dimension.
    db.insert(
        2,
        KnowledgeRecord {
            data: (),
            vector: vec![1.0; 10],
            category: 0,
            relations: (),
            metadata: (),
        },
    );
    assert_eq!(
        db.search_top_k(&[0.0; DIMENSIONS], None, 1),
        Err(VectorSearchError::InvalidRecordDimension {
            expected: DIMENSIONS,
            actual: 10,
        })
    );

    // Non-finite record vector.
    let mut inf_vec = vec![0.0; DIMENSIONS];
    inf_vec[0] = f32::INFINITY;
    db.insert(
        2,
        KnowledgeRecord {
            data: (),
            vector: inf_vec,
            category: 0,
            relations: (),
            metadata: (),
        },
    );
    assert_eq!(
        db.search_top_k(&[0.0; DIMENSIONS], None, 1),
        Err(VectorSearchError::NonFiniteRecord)
    );
}

#[test]
fn article_db_from_vector_compiler_supports_vector_knowledge_db() {
    let rows = [
        "volcano lava magma eruption",
        "violin cello orchestra concert",
        "lava volcano magma eruptions",
        "orchestra violin cello concertos",
    ]
    .into_iter()
    .enumerate()
    .map(|(id, words)| {
        Ok(Row {
            archive_row: id as i64,
            article: Article {
                name: Some(words.into()),
                description: None,
                summary: None,
            },
            additional_entities: serde_json::Value::Null,
            main_entity: serde_json::Value::Null,
            url: None,
            license: serde_json::Value::Null,
            in_language: serde_json::Value::Null,
        })
    });
    let (db, _) = compile(rows, "fixture.jsqnl", 2).unwrap();
    let (_, seed) = db.iter().find(|(key, _)| **key == 0).unwrap();
    let top = db
        .search_top_k(&seed.vector, Some(seed.category), 2)
        .unwrap();
    assert_eq!(top.len(), 2);
    assert!(top[0].1 >= top[1].1);
    assert!(top[0].1 > 0.99);
}

struct StaticAnalysis {
    calls: Cell<usize>,
    selection: Option<Option<usize>>,
}

impl LanguageCategoryDb for StaticAnalysis {
    type Selection = Option<usize>;
    type Error = Infallible;

    fn lookup(&self, _context: &[u32]) -> Result<Option<Option<usize>>, Infallible> {
        self.calls.set(self.calls.get() + 1);
        Ok(self.selection)
    }
}

/// 2レーン推論用の Drip 実装:
/// - Step 0: 知識DBと `GPar` により話題維持しつつ内容トークン候補を評価・確定 (`Emit`)
/// - Step 1: 会話DBと `EPar` により出力スタイル・語尾トークン候補を評価・確定 (`Emit`)
/// - Step 2: 発話完了 (`Finish`)
/// - 根拠類似度または話題適合度が閾値未満の場合は即座に `LoopDecision::Break`
struct ConversationDrip {
    policy: ReevaluationPolicy,
    on_topic_vec: [f32; DIMENSIONS],
    drift_vec: [f32; DIMENSIONS],
    evaluations: usize,
    observed_anchor_vectors: Vec<[f32; DIMENSIONS]>,
    observed_current_vectors: Vec<[f32; DIMENSIONS]>,
}

struct StepComparison {
    evidence_similarity: f32,
    phase: usize,
    style_candidates: Vec<(u32, u16, f32)>,
}

impl DripStages<DripState<FactRecord, StyleRecord>> for ConversationDrip {
    type Comparison = StepComparison;

    fn compare(&mut self, state: &DripState<FactRecord, StyleRecord>) -> Self::Comparison {
        self.observed_anchor_vectors.push(*state.anchor_vector());
        self.observed_current_vectors.push(state.current_vector);
        let style_candidates = state
            .style_records
            .iter()
            .filter_map(|(rec, sim)| {
                rec.data
                    .response_tokens
                    .first()
                    .map(|&tok| (tok, rec.data.emotion_milli, *sim))
            })
            .collect();
        StepComparison {
            evidence_similarity: state.max_fact_similarity().unwrap_or(0.0),
            phase: state.generated_tokens.len(),
            style_candidates,
        }
    }

    fn generate_candidates(&mut self, comparison: &Self::Comparison, count: usize) -> Vec<u32> {
        match comparison.phase {
            0 => [100, 200].into_iter().take(count).collect(),
            1 => comparison
                .style_candidates
                .iter()
                .map(|(tok, _, _)| *tok)
                .take(count)
                .collect(),
            _ => Vec::new(),
        }
    }

    fn reevaluate(
        &mut self,
        state: &DripState<FactRecord, StyleRecord>,
        comparison: &Self::Comparison,
        candidates: &[u32],
    ) -> LoopDecision {
        self.evaluations += 1;
        match comparison.phase {
            0 => {
                // Token 100: on-topic (high anchor similarity), slightly lower base similarity.
                // Token 200: drifted off-topic (low anchor similarity), higher local base similarity.
                let signals: Vec<CandidateSignal> = candidates
                    .iter()
                    .map(|&token| {
                        if token == 100 {
                            CandidateSignal {
                                token,
                                base_similarity: 0.70,
                                anchor_similarity: state
                                    .candidate_anchor_similarity(&self.on_topic_vec),
                                style_emotion_milli: None,
                            }
                        } else {
                            CandidateSignal {
                                token,
                                base_similarity: 0.85,
                                anchor_similarity: state
                                    .candidate_anchor_similarity(&self.drift_vec),
                                style_emotion_milli: None,
                            }
                        }
                    })
                    .collect();
                self.policy
                    .decide(comparison.evidence_similarity, &signals, state.parameters)
            }
            1 => {
                let signals: Vec<CandidateSignal> = comparison
                    .style_candidates
                    .iter()
                    .filter(|(tok, _, _)| candidates.contains(tok))
                    .map(|&(token, emotion_milli, style_sim)| CandidateSignal {
                        token,
                        base_similarity: style_sim,
                        anchor_similarity: state.anchor_similarity(),
                        style_emotion_milli: Some(emotion_milli),
                    })
                    .collect();
                self.policy
                    .decide(comparison.evidence_similarity, &signals, state.parameters)
            }
            _ => LoopDecision::Finish,
        }
    }

    fn on_emit(&mut self, state: &mut DripState<FactRecord, StyleRecord>, token: u32) {
        let step_vec = if token == 200 {
            self.drift_vec
        } else {
            normalized_mix(0, 0.9, 1, 0.435_89)
        };
        state.advance_vector(&step_vec, 0.5);
    }
}

#[test]
fn dual_lane_inference_applies_gpar_drift_control_and_epar_style_selection() {
    let fact_db = build_fact_db();
    let style_db = build_style_db();
    let anchor = basis_vector(0);
    let config = RetrievalConfig {
        fact_top_k: 2,
        style_top_k: 2,
        candidate_count: 2,
        filter_style_by_cluster: false,
    };
    let lpar: LPar = "8".parse().unwrap();

    // Case 1: High GPar (9.0) prevents topic drift -> chooses token 100;
    //         Low EPar (1.000) selects calm ending style -> token 900 ("です。").
    let analysis_high_g = StaticAnalysis {
        calls: Cell::new(0),
        selection: Some(Some(0)),
    };
    let mut drip_high_g = ConversationDrip {
        policy: ReevaluationPolicy {
            min_similarity_threshold: 0.4,
            max_anchor_weight: 0.8,
            style_weight: 0.3,
        },
        on_topic_vec: basis_vector(0),
        drift_vec: basis_vector(2),
        evaluations: 0,
        observed_anchor_vectors: Vec::new(),
        observed_current_vectors: Vec::new(),
    };
    let params_calm = JudgmentParameters {
        emotion: EPar::from_milli(1_000).unwrap(),
        gyro: GPar::new(9.0).unwrap(),
    };
    let outcome = Inference {
        analysis: &analysis_high_g,
        database: &fact_db,
        drip: &mut drip_high_g,
    }
    .with_style_database(&style_db)
    .run(
        &[1, 2],
        anchor,
        config,
        &lpar,
        &params_calm,
        |tokens, state| {
            assert_eq!(state.prompt_tokens, [1, 2]);
            assert_eq!(state.anchor_vector(), &anchor);
            assert_ne!(state.current_vector, anchor);
            assert_eq!(state.fact_records.len(), 2);
            assert_eq!(state.style_records.len(), 2);
            let style_idx = ReevaluationPolicy::default()
                .select_best_style(&state.style_records, state.parameters.emotion, |r| {
                    r.data.emotion_milli
                })
                .unwrap();
            (
                tokens.to_vec(),
                state.style_records[style_idx].0.data.ending.clone(),
            )
        },
    )
    .unwrap();

    assert_eq!(
        outcome,
        InferenceOutcome::Output((vec![100, 900], "です。".to_string()))
    );
    assert_eq!(drip_high_g.evaluations, 3);
    // anchor_vector stayed invariant across every iteration while current_vector progressed.
    assert!(
        drip_high_g
            .observed_anchor_vectors
            .iter()
            .all(|v| v == &anchor)
    );
    assert_eq!(drip_high_g.observed_current_vectors[0], anchor);
    assert_ne!(drip_high_g.observed_current_vectors[1], anchor);

    // Case 2: Low GPar (0.0) allows local candidate (200);
    //         High EPar (9.000) selects expressive ending style -> token 901 ("だよ！").
    let analysis_low_g = StaticAnalysis {
        calls: Cell::new(0),
        selection: Some(Some(0)),
    };
    let mut drip_low_g = ConversationDrip {
        policy: ReevaluationPolicy {
            min_similarity_threshold: 0.4,
            max_anchor_weight: 0.8,
            style_weight: 0.3,
        },
        on_topic_vec: basis_vector(0),
        drift_vec: basis_vector(2),
        evaluations: 0,
        observed_anchor_vectors: Vec::new(),
        observed_current_vectors: Vec::new(),
    };
    let params_expressive = JudgmentParameters {
        emotion: EPar::from_milli(9_000).unwrap(),
        gyro: GPar::new(0.0).unwrap(),
    };
    let outcome_low_g = Inference {
        analysis: &analysis_low_g,
        database: &fact_db,
        drip: &mut drip_low_g,
    }
    .with_style_database(&style_db)
    .run(
        &[1, 2],
        anchor,
        config,
        &lpar,
        &params_expressive,
        |tokens, state| {
            let style_idx = ReevaluationPolicy::default()
                .select_best_style(&state.style_records, state.parameters.emotion, |r| {
                    r.data.emotion_milli
                })
                .unwrap();
            (
                tokens.to_vec(),
                state.style_records[style_idx].0.data.ending.clone(),
            )
        },
    )
    .unwrap();

    assert_eq!(
        outcome_low_g,
        InferenceOutcome::Output((vec![200, 901], "だよ！".to_string()))
    );
    // DBs remain completely unmodified.
    assert_eq!(fact_db, build_fact_db());
    assert_eq!(style_db, build_style_db());
}

#[test]
fn dual_lane_inference_breaks_when_evidence_similarity_is_below_threshold() {
    let fact_db = build_fact_db();
    let style_db = build_style_db();
    // Query on axis 50 is orthogonal to all fact records -> similarity 0.0 < threshold.
    let unknown_topic = basis_vector(50);
    let analysis = StaticAnalysis {
        calls: Cell::new(0),
        selection: Some(None),
    };
    let mut drip = ConversationDrip {
        policy: ReevaluationPolicy {
            min_similarity_threshold: 0.5,
            max_anchor_weight: 0.8,
            style_weight: 0.25,
        },
        on_topic_vec: basis_vector(50),
        drift_vec: basis_vector(2),
        evaluations: 0,
        observed_anchor_vectors: Vec::new(),
        observed_current_vectors: Vec::new(),
    };
    let params = JudgmentParameters {
        emotion: EPar::from_milli(5_000).unwrap(),
        gyro: GPar::new(5.0).unwrap(),
    };

    let outcome = Inference {
        analysis: &analysis,
        database: &fact_db,
        drip: &mut drip,
    }
    .with_style_database(&style_db)
    .run(
        &[99],
        unknown_topic,
        RetrievalConfig::default(),
        &"5".parse().unwrap(),
        &params,
        |tokens, _| tokens.to_vec(),
    )
    .unwrap();

    assert_eq!(outcome, InferenceOutcome::Break);
    assert_eq!(drip.evaluations, 1);
}

#[test]
fn dual_lane_inference_respects_lpar_and_missing_selection_or_knowledge() {
    let fact_db = build_fact_db();
    let style_db = build_style_db();
    let anchor = basis_vector(0);
    let params = JudgmentParameters {
        emotion: EPar::from_milli(1_000).unwrap(),
        gyro: GPar::new(5.0).unwrap(),
    };

    let make_drip = || ConversationDrip {
        policy: ReevaluationPolicy::default(),
        on_topic_vec: basis_vector(0),
        drift_vec: basis_vector(2),
        evaluations: 0,
        observed_anchor_vectors: Vec::new(),
        observed_current_vectors: Vec::new(),
    };

    // LPar = 0 skips analysis, DB lookup, and Drip.
    let analysis_zero = StaticAnalysis {
        calls: Cell::new(0),
        selection: Some(Some(0)),
    };
    let mut drip_zero = make_drip();
    let res = Inference {
        analysis: &analysis_zero,
        database: &fact_db,
        drip: &mut drip_zero,
    }
    .with_style_database(&style_db)
    .run(
        &[1],
        anchor,
        RetrievalConfig::default(),
        &"0".parse().unwrap(),
        &params,
        |tokens, _| tokens.to_vec(),
    )
    .unwrap();
    assert_eq!(res, InferenceOutcome::DripCountExhausted);
    assert_eq!(analysis_zero.calls.get(), 0);
    assert_eq!(drip_zero.evaluations, 0);

    // NoSelection skips DB and Drip.
    let analysis_none = StaticAnalysis {
        calls: Cell::new(0),
        selection: None,
    };
    let mut drip_none = make_drip();
    let res = Inference {
        analysis: &analysis_none,
        database: &fact_db,
        drip: &mut drip_none,
    }
    .with_style_database(&style_db)
    .run(
        &[1],
        anchor,
        RetrievalConfig::default(),
        &"4".parse().unwrap(),
        &params,
        |tokens, _| tokens.to_vec(),
    )
    .unwrap();
    assert_eq!(res, InferenceOutcome::NoSelection);
    assert_eq!(analysis_none.calls.get(), 1);
    assert_eq!(drip_none.evaluations, 0);

    // Cluster hint with no matching fact records returns NoKnowledge.
    let analysis_empty = StaticAnalysis {
        calls: Cell::new(0),
        selection: Some(Some(77)),
    };
    let mut drip_empty = make_drip();
    let res = Inference {
        analysis: &analysis_empty,
        database: &fact_db,
        drip: &mut drip_empty,
    }
    .with_style_database(&style_db)
    .run(
        &[1],
        anchor,
        RetrievalConfig::default(),
        &"4".parse().unwrap(),
        &params,
        |tokens, _| tokens.to_vec(),
    )
    .unwrap();
    assert_eq!(res, InferenceOutcome::NoKnowledge);
    assert_eq!(drip_empty.evaluations, 0);

    // Tight LPar (2) runs out before Finish on step 3.
    let analysis_tight = StaticAnalysis {
        calls: Cell::new(0),
        selection: Some(Some(0)),
    };
    let mut drip_tight = make_drip();
    let res = Inference {
        analysis: &analysis_tight,
        database: &fact_db,
        drip: &mut drip_tight,
    }
    .with_style_database(&style_db)
    .run(
        &[1],
        anchor,
        RetrievalConfig::default(),
        &"2".parse().unwrap(),
        &params,
        |tokens, _| tokens.to_vec(),
    )
    .unwrap();
    assert_eq!(res, InferenceOutcome::DripCountExhausted);
    assert_eq!(drip_tight.evaluations, 2);

    // Non-finite anchor vector propagates FactKnowledge error.
    let mut bad_anchor = basis_vector(0);
    bad_anchor[3] = f32::NAN;
    let analysis_err = StaticAnalysis {
        calls: Cell::new(0),
        selection: Some(Some(0)),
    };
    let mut drip_err = make_drip();
    let err = Inference {
        analysis: &analysis_err,
        database: &fact_db,
        drip: &mut drip_err,
    }
    .with_style_database(&style_db)
    .run(
        &[1],
        bad_anchor,
        RetrievalConfig::default(),
        &"4".parse().unwrap(),
        &params,
        |tokens, _| tokens.to_vec(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        DualInferenceError::FactKnowledge(VectorSearchError::NonFiniteQuery)
    );
}

#[test]
fn emotion_alignment_preserves_milli_precision_and_cosine_handles_edge_cases() {
    let target = EPar::from_milli(4_125).unwrap();
    assert_eq!(emotion_alignment(target, 4_125), 1.0);
    assert!(emotion_alignment(target, 4_126) < 1.0);
    assert!(emotion_alignment(target, 4_126) > emotion_alignment(target, 4_127));
    assert_eq!(emotion_alignment(EPar::from_milli(0).unwrap(), 10_000), 0.0);

    assert_eq!(cosine_similarity(&[], &[]), 0.0);
    assert_eq!(cosine_similarity(&[1.0, 0.0], &[1.0]), 0.0);
    assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    assert_eq!(cosine_similarity(&[f32::NAN, 0.0], &[1.0, 0.0]), 0.0);
    assert!((cosine_similarity(&[1.0, 0.0], &[-1.0, 0.0]) + 1.0).abs() < 1e-6);
}
