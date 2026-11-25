//! 512次元マージ済み単一 `LoopeDb` 上で動作する共通会話ランタイム。
//!
//! CLI（`examples/dialogue_demo.rs`）および Web GUI（`src/bin/loope-gui.rs`）の双方から
//! 同じ推論エンジン・トレース構造を共有する。

use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::core::LoopDecision;
use crate::drip::{CandidateSignal, DripStages, ReevaluationPolicy, emotion_alignment};
use crate::inference::{DripState, Inference, InferenceOutcome, UnifiedRetrievalConfig};
use crate::knowledge::{
    DIMENSIONS, DialoguePair, FixedVector, LanguageCategoryDb, MERGED_DIMENSIONS, cosine_similarity,
};
use crate::merge::{
    MergedCategory, MergedDb, MergedLane, MergedPayload, MergedQuerySpace, MergedRecord,
    article_content_terms, lift_dialogue_vector, lift_fact_vector, tokenize_dialogue_terms,
    tokenize_fact_terms,
};
use crate::parameters::{EPar, GPar, JudgmentParameters, LPar};
use crate::vector_compiler::{Article, Row, compile};

#[derive(Debug, Clone, Deserialize)]
pub struct GenerateRequest {
    pub query: String,
    pub emotion_milli: u16,
    pub gyro: f64,
    pub lpar: String,
    pub min_similarity_threshold: f32,
    pub max_anchor_weight: f32,
    pub style_weight: f32,
    pub top_k: usize,
    pub allow_drift_candidate: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct StepTrace {
    pub step: usize,
    pub phase: String,
    pub decision: String,
    pub token: Option<u32>,
    pub text: String,
    pub anchor_similarity: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct RetrievedView {
    pub lane: String,
    pub title: String,
    pub detail: Option<String>,
    pub category: usize,
    pub similarity: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct StyleView {
    pub opener: String,
    pub ending: String,
    pub emotion_milli: u16,
    pub similarity: f32,
    pub emotion_alignment: f32,
    pub selected: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerateResponse {
    pub outcome: String,
    pub winning_lane: String,
    pub generated_text: String,
    pub tokens: Vec<u32>,
    pub final_anchor_similarity: f32,
    pub evidence_similarity: f32,
    pub raw_top_similarity: f32,
    pub lexical_overlap: f32,
    pub vectorize_ms: f64,
    pub inference_ms: f64,
    pub steps: Vec<StepTrace>,
    pub retrieved: Vec<RetrievedView>,
    pub styles: Vec<StyleView>,
}

/// 単一の 512次元 `MergedDb` を保持して推論を実行するエンジン。
pub struct ChatEngine {
    pub db: MergedDb,
    pub query_space: MergedQuerySpace,
    style_records: Vec<(DialoguePair, [f32; MERGED_DIMENSIONS])>,
}

impl ChatEngine {
    pub fn new(db: MergedDb, query_space: MergedQuerySpace) -> Self {
        let style_records = db
            .iter()
            .filter_map(|(_, rec)| match &rec.data {
                MergedPayload::Style(pair) => Some((pair.clone(), rec.vector.to_array())),
                _ => None,
            })
            .collect();
        Self {
            db,
            query_space,
            style_records,
        }
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        let mut facts = 0;
        let mut dialogues = 0;
        let mut styles = 0;
        for (_, rec) in self.db.iter() {
            match rec.category.lane {
                MergedLane::Fact => facts += 1,
                MergedLane::Dialogue => dialogues += 1,
                MergedLane::Style => styles += 1,
            }
        }
        (facts, dialogues, styles)
    }

    /// 外部アセットが無い環境でも動作する組み込み 512次元フォールバックDBを構築する。
    pub fn fallback() -> Self {
        let rows = [
            (
                1,
                "1 sen coin",
                "Former unit of Japanese currency",
                "The one sen coin was a Japanese coin worth one-hundredth of a Japanese yen, as 100 sen equalled 1 yen.",
            ),
            (
                2,
                "\"Khan gizi\" spring",
                "Spring in Shusha, Azerbaijan",
                "Khan gizi spring is a historic spring located next to Natavan's palace in Shusha.",
            ),
            (
                3,
                "18th Infantry Division (France)",
                "French Army formation",
                "The 18th Infantry Division was a French Army formation during World War I and World War II.",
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
        let (fact_db, _) = compile(rows, "builtin-fallback.jsqnl", 3).expect("fallback compile");
        let query_space = MergedQuerySpace::from_sources(&fact_db, vec![1.0; DIMENSIONS]);
        let mut db = MergedDb::default();
        for (id, rec) in fact_db.iter() {
            db.insert(
                format!("fact:{id}"),
                MergedRecord {
                    data: MergedPayload::Fact(rec.data.clone()),
                    vector: lift_fact_vector(&rec.vector).expect("valid 256-dim fact vector"),
                    category: MergedCategory {
                        lane: MergedLane::Fact,
                        cluster: rec.category,
                    },
                    relations: Value::Null,
                    metadata: Value::Null,
                },
            );
        }

        // 組み込み会話レコード（Who are you? 等）を [256..512] に配置
        let who_vec = query_space.vectorize_dialogue("Who are you?");
        db.insert(
            "dialogue:fallback:who".into(),
            MergedRecord {
                data: MergedPayload::Dialogue(DialoguePair {
                    prompt: "Who are you?".into(),
                    response: "I am LoopE, a grounded Attention-Drip assistant running on a 512-dimensional merged knowledge database.".into(),
                    response_tokens: vec![50_000],
                    emotion_milli: 3_500,
                    ending: String::new(),
                }),
                vector: lift_dialogue_vector(&who_vec).expect("valid 256-dim dialogue vector"),
                category: MergedCategory {
                    lane: MergedLane::Dialogue,
                    cluster: 0,
                },
                relations: Value::Null,
                metadata: Value::Null,
            },
        );

        for (idx, (opener, ending, emo)) in [
            ("Certainly.", "Glad to help.", 1_000_u16),
            (
                "Good question.",
                "Do you have any more questions?",
                4_500_u16,
            ),
            ("Great question!", "I'd be happy to help you!", 9_500_u16),
        ]
        .into_iter()
        .enumerate()
        {
            let tok = 10_000 + (idx as u32) * 2;
            db.insert(
                format!("style:{idx}"),
                MergedRecord {
                    data: MergedPayload::Style(DialoguePair {
                        prompt: String::new(),
                        response: opener.into(),
                        response_tokens: vec![tok, tok + 1],
                        emotion_milli: emo,
                        ending: ending.into(),
                    }),
                    vector: FixedVector::from_array([0.0; MERGED_DIMENSIONS]),
                    category: MergedCategory {
                        lane: MergedLane::Style,
                        cluster: 0,
                    },
                    relations: Value::Null,
                    metadata: Value::Null,
                },
            );
        }

        Self::new(db, query_space)
    }

    pub fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse, String> {
        let emotion = EPar::from_milli(req.emotion_milli).map_err(|e| e.to_string())?;
        let gyro = GPar::new(req.gyro).map_err(|e| e.to_string())?;
        let lpar: LPar = req.lpar.parse().map_err(|e| format!("{e}"))?;
        let params = JudgmentParameters { emotion, gyro };

        let t_vec = Instant::now();
        let anchor = self.query_space.vectorize_query(&req.query);
        let fact_norm = l2_norm(&anchor[..DIMENSIONS]);
        let dialogue_norm = l2_norm(&anchor[DIMENSIONS..]);
        let fact_scale = if fact_norm > 1e-6 {
            1.0 / fact_norm
        } else {
            1.0
        };
        let dialogue_scale = if dialogue_norm > 1e-6 {
            1.0 / dialogue_norm
        } else {
            1.0
        };
        let vectorize_ms = t_vec.elapsed().as_secs_f64() * 1000.0;

        let analysis = GlobalAnalysis;
        let mut drip = UnifiedDrip {
            policy: ReevaluationPolicy {
                min_similarity_threshold: req.min_similarity_threshold,
                max_anchor_weight: req.max_anchor_weight,
                style_weight: req.style_weight,
            },
            query_fact_terms: tokenize_fact_terms(&req.query).collect(),
            query_dialogue_terms: tokenize_dialogue_terms(&req.query).collect(),
            query_space: &self.query_space,
            style_records: &self.style_records,
            fact_scale,
            dialogue_scale,
            allow_drift_candidate: req.allow_drift_candidate,
            vocab: Vocab::new(),
            steps: Vec::new(),
            winning_lane: "None".to_string(),
            last_raw_sim: 0.0,
            last_lexical_overlap: 0.0,
            last_evidence_sim: 0.0,
            last_anchor_sim: 1.0,
            retrieved: Vec::new(),
            styles: Vec::new(),
            selected_open_token: None,
        };

        let top_k = req.top_k.clamp(1, 64).max(24);
        let config = UnifiedRetrievalConfig {
            top_k,
            candidate_count: top_k.max(16),
        };

        let t_inf = Instant::now();
        let outcome = Inference {
            analysis: &analysis,
            database: &self.db,
            drip: &mut drip,
        }
        .run_vector(&[1], anchor, config, &lpar, &params, |tokens, state| {
            (
                tokens.to_vec(),
                cosine_similarity(state.anchor_vector(), &state.current_vector),
            )
        })
        .map_err(|e| format!("inference error: {e:?}"))?;
        let inference_ms = t_inf.elapsed().as_secs_f64() * 1000.0;

        if let Some(open_tok) = drip.selected_open_token
            && let Some(selected_opener) = drip.vocab.phrases.get(&open_tok)
        {
            for style in &mut drip.styles {
                if &style.opener == selected_opener {
                    style.selected = true;
                    break;
                }
            }
        }
        drip.styles.sort_by(|a, b| {
            b.selected
                .cmp(&a.selected)
                .then_with(|| b.emotion_alignment.total_cmp(&a.emotion_alignment))
        });

        let (outcome_name, generated_text, tokens, final_anchor_similarity) = match outcome {
            InferenceOutcome::Output((tokens, final_sim)) => (
                "Output".to_string(),
                drip.vocab.decode(&tokens),
                tokens,
                final_sim,
            ),
            InferenceOutcome::Break => (
                "Break".to_string(),
                "I don't have enough grounded evidence in the merged 512-dim knowledge base to answer that reliably. Could you share more context?".to_string(),
                Vec::new(),
                drip.last_anchor_sim,
            ),
            InferenceOutcome::NoKnowledge => (
                "NoKnowledge".to_string(),
                "No matching records found in the merged 512-dim knowledge base.".to_string(),
                Vec::new(),
                0.0,
            ),
            InferenceOutcome::NoSelection => (
                "NoSelection".to_string(),
                "Language/category analysis returned no selection.".to_string(),
                Vec::new(),
                0.0,
            ),
            InferenceOutcome::DripCountExhausted => (
                "DripCountExhausted".to_string(),
                "L-par drip budget was exhausted before Finish.".to_string(),
                Vec::new(),
                drip.last_anchor_sim,
            ),
        };

        Ok(GenerateResponse {
            outcome: outcome_name,
            winning_lane: drip.winning_lane,
            generated_text,
            tokens,
            final_anchor_similarity,
            evidence_similarity: drip.last_evidence_sim,
            raw_top_similarity: drip.last_raw_sim,
            lexical_overlap: drip.last_lexical_overlap,
            vectorize_ms,
            inference_ms,
            steps: drip.steps,
            retrieved: drip.retrieved,
            styles: drip.styles,
        })
    }
}

struct GlobalAnalysis;

impl LanguageCategoryDb for GlobalAnalysis {
    type Selection = Option<usize>;
    type Error = Infallible;

    fn lookup(&self, _context: &[u32]) -> Result<Option<Option<usize>>, Infallible> {
        Ok(Some(None))
    }
}

struct Vocab {
    phrases: BTreeMap<u32, String>,
    vectors: BTreeMap<u32, [f32; MERGED_DIMENSIONS]>,
}

impl Vocab {
    fn new() -> Self {
        Self {
            phrases: BTreeMap::new(),
            vectors: BTreeMap::new(),
        }
    }

    fn insert(&mut self, token: u32, text: String, vector: [f32; MERGED_DIMENSIONS]) {
        self.phrases.insert(token, text);
        self.vectors.insert(token, vector);
    }

    fn decode(&self, tokens: &[u32]) -> String {
        tokens
            .iter()
            .filter_map(|tok| self.phrases.get(tok))
            .cloned()
            .collect::<Vec<_>>()
            .join(" ")
    }
}

const TOKEN_FACT_LEAD: u32 = 100;
const TOKEN_FACT_DETAIL: u32 = 200;
const TOKEN_ALT_FACT: u32 = 201;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveMode {
    Fact,
    Dialogue,
    Insufficient,
}

struct UnifiedDrip<'a> {
    policy: ReevaluationPolicy,
    query_fact_terms: BTreeSet<String>,
    query_dialogue_terms: BTreeSet<String>,
    query_space: &'a MergedQuerySpace,
    style_records: &'a [(DialoguePair, [f32; MERGED_DIMENSIONS])],
    fact_scale: f32,
    dialogue_scale: f32,
    allow_drift_candidate: bool,
    vocab: Vocab,
    steps: Vec<StepTrace>,
    winning_lane: String,
    last_raw_sim: f32,
    last_lexical_overlap: f32,
    last_evidence_sim: f32,
    last_anchor_sim: f32,
    retrieved: Vec<RetrievedView>,
    styles: Vec<StyleView>,
    selected_open_token: Option<u32>,
}

struct StepComparison {
    mode: ActiveMode,
    phase: usize,
    evidence_similarity: f32,
    style_candidates: Vec<(u32, u32, u16, f32)>,
    fact_lead_token: Option<(u32, f32, [f32; MERGED_DIMENSIONS])>,
    detail_candidates: Vec<(u32, f32, [f32; MERGED_DIMENSIONS])>,
    dialogue_candidates: Vec<(u32, f32, u16, [f32; MERGED_DIMENSIONS])>,
}

impl DripStages<DripState<MergedRecord, (), MERGED_DIMENSIONS>> for UnifiedDrip<'_> {
    type Comparison = StepComparison;

    fn compare(
        &mut self,
        state: &DripState<MergedRecord, (), MERGED_DIMENSIONS>,
    ) -> Self::Comparison {
        // 統合512次元 Top-K の結果を Fact / Dialogue に振り分けて根拠強度を評価
        let mut best_fact: Option<(&MergedRecord, f32, f32, f32)> = None;
        let mut alt_fact: Option<(&MergedRecord, f32)> = None;
        let mut dialogue_candidates = Vec::new();
        let mut best_dialogue_score = 0.0_f32;
        let mut best_dialogue_raw = 0.0_f32;
        let mut best_dialogue_overlap = 0.0_f32;

        if self.retrieved.is_empty() {
            for (rec, raw_sim) in state.fact_records.iter().take(8) {
                let (lane, title, detail, scale) = match &rec.data {
                    MergedPayload::Fact(art) => (
                        "Fact".to_string(),
                        art.name.clone().unwrap_or_else(|| "(untitled)".into()),
                        art.description.clone(),
                        self.fact_scale,
                    ),
                    MergedPayload::Dialogue(pair) => (
                        "Dialogue".to_string(),
                        pair.prompt.clone(),
                        Some(truncate_chars(&pair.response, 90)),
                        self.dialogue_scale,
                    ),
                    MergedPayload::Style(pair) => (
                        "Style".to_string(),
                        pair.response.clone(),
                        Some(pair.ending.clone()),
                        self.dialogue_scale,
                    ),
                };
                self.retrieved.push(RetrievedView {
                    lane,
                    title,
                    detail,
                    category: rec.category.cluster,
                    similarity: (*raw_sim * scale).min(1.0),
                });
            }
        }

        for (rec, raw_sim) in &state.fact_records {
            match &rec.data {
                MergedPayload::Fact(article) => {
                    let scaled_sim = (*raw_sim * self.fact_scale).min(1.0);
                    let overlap = compute_overlap(
                        &self.query_fact_terms,
                        &article_content_terms(article).collect(),
                    );
                    let score = if overlap == 0.0 {
                        0.0
                    } else {
                        scaled_sim * (0.5 + 0.5 * overlap)
                    };
                    if best_fact.is_none_or(|(_, best_s, _, _)| score > best_s) {
                        if let Some((prev, _, prev_raw, _)) = best_fact {
                            alt_fact = Some((prev, prev_raw));
                        }
                        best_fact = Some((rec, score, scaled_sim, overlap));
                    } else {
                        alt_fact = Some((rec, scaled_sim));
                    }
                }
                MergedPayload::Dialogue(pair) => {
                    let scaled_sim = (*raw_sim * self.dialogue_scale).min(1.0);
                    let prompt_terms: BTreeSet<String> =
                        tokenize_dialogue_terms(&pair.prompt).collect();
                    let overlap = compute_overlap(&self.query_dialogue_terms, &prompt_terms);
                    // 内容語（非ストップワード）を含むクエリでは、その内容語が会話プロンプト側にも
                    // 含まれていることを必須にし、ストップワード一致による誤爆を防ぐ。
                    let content_ok = if self.query_fact_terms.is_empty() {
                        overlap >= 0.65
                    } else {
                        let prompt_content: BTreeSet<String> =
                            tokenize_fact_terms(&pair.prompt).collect();
                        compute_overlap(&self.query_fact_terms, &prompt_content) >= 0.50
                    };
                    let score = if !content_ok {
                        0.0
                    } else {
                        scaled_sim * (0.4 + 0.6 * overlap)
                    };
                    if score > best_dialogue_score {
                        best_dialogue_score = score;
                        best_dialogue_raw = scaled_sim;
                        best_dialogue_overlap = overlap;
                    }
                    if let Some(&tok) = pair.response_tokens.first()
                        && score > 0.0
                    {
                        let vec = rec.vector.to_array();
                        self.vocab.insert(tok, pair.response.clone(), vec);
                        dialogue_candidates.push((tok, score, pair.emotion_milli, vec));
                    }
                }
                MergedPayload::Style(_) => {}
            }
        }

        // Style 候補を登録（Fact 回答の E-par 語調調整用）
        let mut style_candidates = Vec::new();
        let build_style_views = self.styles.is_empty();
        for (pair, vec) in self.style_records {
            if let [open_tok, end_tok] = pair.response_tokens.as_slice() {
                self.vocab.insert(*open_tok, pair.response.clone(), *vec);
                self.vocab.insert(*end_tok, pair.ending.clone(), *vec);
                let sim = cosine_similarity(state.anchor_vector(), vec);
                style_candidates.push((*open_tok, *end_tok, pair.emotion_milli, sim));
                if build_style_views {
                    self.styles.push(StyleView {
                        opener: pair.response.clone(),
                        ending: pair.ending.clone(),
                        emotion_milli: pair.emotion_milli,
                        similarity: sim,
                        emotion_alignment: emotion_alignment(
                            state.parameters.emotion,
                            pair.emotion_milli,
                        ),
                        selected: false,
                    });
                }
            }
        }

        let best_fact_score = best_fact.map_or(0.0, |(_, s, _, _)| s);
        let threshold = self.policy.min_similarity_threshold;

        let (mode, evidence_similarity, raw_sim, overlap) =
            if best_fact_score >= best_dialogue_score && best_fact_score >= threshold {
                let (_, s, r, ov) = best_fact.unwrap();
                self.winning_lane = "Fact".to_string();
                (ActiveMode::Fact, s, r, ov)
            } else if best_dialogue_score >= threshold {
                self.winning_lane = "Dialogue".to_string();
                (
                    ActiveMode::Dialogue,
                    best_dialogue_score,
                    best_dialogue_raw,
                    best_dialogue_overlap,
                )
            } else {
                self.winning_lane = "Break".to_string();
                if best_fact_score >= best_dialogue_score {
                    let (_, s, r, ov) = best_fact.unwrap_or((
                        &state.fact_records[0].0,
                        0.0,
                        state.fact_records.first().map_or(0.0, |(_, s)| *s),
                        0.0,
                    ));
                    (ActiveMode::Insufficient, s, r, ov)
                } else {
                    (
                        ActiveMode::Insufficient,
                        best_dialogue_score,
                        best_dialogue_raw,
                        best_dialogue_overlap,
                    )
                }
            };

        self.last_raw_sim = raw_sim;
        self.last_lexical_overlap = overlap;
        self.last_evidence_sim = evidence_similarity;
        self.last_anchor_sim = state.anchor_similarity();

        let mut fact_lead_token = None;
        let mut detail_candidates = Vec::new();
        if mode == ActiveMode::Fact
            && let Some((top_fact, _, scaled_sim, _)) = best_fact
            && let MergedPayload::Fact(article) = &top_fact.data
        {
            let sentences = split_fact_sentences(article);
            if let Some(lead) = sentences.first() {
                let lead_vec = top_fact.vector.to_array();
                self.vocab.insert(TOKEN_FACT_LEAD, lead.clone(), lead_vec);
                fact_lead_token = Some((TOKEN_FACT_LEAD, scaled_sim, lead_vec));
            }
            let detail_text = sentences
                .get(1)
                .or_else(|| sentences.first())
                .cloned()
                .unwrap_or_default();
            if !detail_text.is_empty() {
                let detail_fact = self.query_space.vectorize_fact(&detail_text);
                let detail_vec = lift_fact_vector(&detail_fact)
                    .map(|v| v.to_array())
                    .unwrap_or_else(|_| top_fact.vector.to_array());
                self.vocab
                    .insert(TOKEN_FACT_DETAIL, detail_text, detail_vec);
                detail_candidates.push((TOKEN_FACT_DETAIL, scaled_sim * 0.80, detail_vec));
            }
            if self.allow_drift_candidate
                && let Some((other_rec, _)) = alt_fact
                && let MergedPayload::Fact(other_art) = &other_rec.data
            {
                let other_sents = split_fact_sentences(other_art);
                if let Some(alt_text) = other_sents.first() {
                    let alt_vec = other_rec.vector.to_array();
                    self.vocab
                        .insert(TOKEN_ALT_FACT, format!("[Related: {alt_text}]"), alt_vec);
                    detail_candidates.push((TOKEN_ALT_FACT, 0.90, alt_vec));
                }
            }
        }

        StepComparison {
            mode,
            phase: state.generated_tokens.len(),
            evidence_similarity,
            style_candidates,
            fact_lead_token,
            detail_candidates,
            dialogue_candidates,
        }
    }

    fn generate_candidates(&mut self, comparison: &Self::Comparison, count: usize) -> Vec<u32> {
        match comparison.mode {
            ActiveMode::Insufficient => Vec::new(),
            ActiveMode::Dialogue => match comparison.phase {
                0 => comparison
                    .dialogue_candidates
                    .iter()
                    .map(|(tok, _, _, _)| *tok)
                    .take(count)
                    .collect(),
                _ => Vec::new(),
            },
            ActiveMode::Fact => match comparison.phase {
                0 => comparison
                    .style_candidates
                    .iter()
                    .map(|(open, _, _, _)| *open)
                    .take(count)
                    .collect(),
                1 => comparison
                    .fact_lead_token
                    .map(|(tok, _, _)| vec![tok])
                    .unwrap_or_default(),
                2 => comparison
                    .detail_candidates
                    .iter()
                    .map(|(tok, _, _)| *tok)
                    .take(count)
                    .collect(),
                3 => comparison
                    .style_candidates
                    .iter()
                    .map(|(_, end, _, _)| *end)
                    .take(count)
                    .collect(),
                _ => Vec::new(),
            },
        }
    }

    fn reevaluate(
        &mut self,
        state: &DripState<MergedRecord, (), MERGED_DIMENSIONS>,
        comparison: &Self::Comparison,
        candidates: &[u32],
    ) -> LoopDecision {
        let (phase_label, decision) = match comparison.mode {
            ActiveMode::Insufficient => ("Evidence Check (512-dim)", LoopDecision::Break),
            ActiveMode::Dialogue => match comparison.phase {
                0 => {
                    let signals: Vec<_> = comparison
                        .dialogue_candidates
                        .iter()
                        .filter(|(tok, _, _, _)| candidates.contains(tok))
                        .map(|&(tok, score, emo, vec)| CandidateSignal {
                            token: tok,
                            base_similarity: score,
                            anchor_similarity: (state.candidate_anchor_similarity(&vec)
                                * self.dialogue_scale)
                                .min(1.0),
                            style_emotion_milli: Some(emo),
                        })
                        .collect();
                    (
                        "Dialogue Match (512-dim)",
                        self.policy.decide(
                            comparison.evidence_similarity,
                            &signals,
                            state.parameters,
                        ),
                    )
                }
                _ => ("Complete", LoopDecision::Finish),
            },
            ActiveMode::Fact => match comparison.phase {
                0 => {
                    let signals: Vec<_> = comparison
                        .style_candidates
                        .iter()
                        .filter(|(open, _, _, _)| candidates.contains(open))
                        .map(|&(open, _, emotion_milli, _)| CandidateSignal {
                            token: open,
                            base_similarity: comparison.evidence_similarity,
                            anchor_similarity: state.anchor_similarity(),
                            style_emotion_milli: Some(emotion_milli),
                        })
                        .collect();
                    let d = self.policy.decide(
                        comparison.evidence_similarity,
                        &signals,
                        state.parameters,
                    );
                    if let LoopDecision::Emit(tok) = d {
                        self.selected_open_token = Some(tok);
                    }
                    ("Style Opener (E-par)", d)
                }
                1 => {
                    let signals: Vec<_> = comparison
                        .fact_lead_token
                        .into_iter()
                        .map(|(tok, sim, vec)| CandidateSignal {
                            token: tok,
                            base_similarity: sim,
                            anchor_similarity: (state.candidate_anchor_similarity(&vec)
                                * self.fact_scale)
                                .min(1.0),
                            style_emotion_milli: None,
                        })
                        .collect();
                    (
                        "Fact Lead (512-dim)",
                        self.policy.decide(
                            comparison.evidence_similarity,
                            &signals,
                            state.parameters,
                        ),
                    )
                }
                2 => {
                    let signals: Vec<_> = comparison
                        .detail_candidates
                        .iter()
                        .filter(|(tok, _, _)| candidates.contains(tok))
                        .map(|&(tok, base_sim, vec)| CandidateSignal {
                            token: tok,
                            base_similarity: base_sim,
                            anchor_similarity: (state.candidate_anchor_similarity(&vec)
                                * self.fact_scale)
                                .min(1.0),
                            style_emotion_milli: None,
                        })
                        .collect();
                    (
                        "Fact Detail (G-par)",
                        self.policy.decide(
                            comparison.evidence_similarity,
                            &signals,
                            state.parameters,
                        ),
                    )
                }
                3 => {
                    let signals: Vec<_> = comparison
                        .style_candidates
                        .iter()
                        .filter(|(_, end, _, _)| candidates.contains(end))
                        .map(|&(_, end, emotion_milli, _)| CandidateSignal {
                            token: end,
                            base_similarity: comparison.evidence_similarity,
                            anchor_similarity: state.anchor_similarity(),
                            style_emotion_milli: Some(emotion_milli),
                        })
                        .collect();
                    (
                        "Style Closer (E-par)",
                        self.policy.decide(
                            comparison.evidence_similarity,
                            &signals,
                            state.parameters,
                        ),
                    )
                }
                _ => ("Complete", LoopDecision::Finish),
            },
        };

        let (decision_name, token, text) = match decision {
            LoopDecision::Emit(tok) => (
                "Emit".to_string(),
                Some(tok),
                self.vocab.phrases.get(&tok).cloned().unwrap_or_default(),
            ),
            LoopDecision::Finish => ("Finish".to_string(), None, String::new()),
            LoopDecision::Break => (
                "Break".to_string(),
                None,
                format!(
                    "evidence {:.3} < threshold {:.2}",
                    comparison.evidence_similarity, self.policy.min_similarity_threshold
                ),
            ),
            LoopDecision::Continue => ("Continue".to_string(), None, String::new()),
            LoopDecision::Return(tok) => (
                "Return".to_string(),
                Some(tok),
                self.vocab.phrases.get(&tok).cloned().unwrap_or_default(),
            ),
        };

        self.steps.push(StepTrace {
            step: self.steps.len() + 1,
            phase: phase_label.to_string(),
            decision: decision_name,
            token,
            text,
            anchor_similarity: state.anchor_similarity(),
        });
        decision
    }

    fn on_emit(&mut self, state: &mut DripState<MergedRecord, (), MERGED_DIMENSIONS>, token: u32) {
        if let Some(vec) = self.vocab.vectors.get(&token) {
            state.advance_vector(vec, 0.25);
        }
        self.last_anchor_sim = state.anchor_similarity();
    }
}

fn l2_norm(slice: &[f32]) -> f32 {
    slice
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt() as f32
}

fn compute_overlap(query_terms: &BTreeSet<String>, target_terms: &BTreeSet<String>) -> f32 {
    if query_terms.is_empty() {
        return 0.0;
    }
    let hits = query_terms
        .iter()
        .filter(|term| target_terms.contains(*term))
        .count();
    hits as f32 / query_terms.len() as f32
}

fn split_fact_sentences(article: &Article) -> Vec<String> {
    let mut parts = Vec::new();
    if let Some(name) = article.name.as_deref().filter(|s| !s.trim().is_empty()) {
        if let Some(desc) = article
            .description
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            parts.push(format!("{name} ({desc})."));
        } else {
            parts.push(format!("{name}:"));
        }
    }
    if let Some(summary) = article.summary.as_deref() {
        for sentence in summary.split(". ") {
            let trimmed = sentence.trim().trim_end_matches('.');
            if !trimmed.is_empty() {
                parts.push(format!("{trimmed}."));
            }
        }
    }
    parts
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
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
