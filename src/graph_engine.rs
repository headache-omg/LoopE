//! 全件 Top-K スキャンを使わず、複数マウントされた `LOOPEB02`（既存記憶DB＋追加記憶DB）を
//! O(log M) 特徴索引・関連エッジ・物理近接領域・クロスリンク経由で横断探索する推論エンジン。
//!
//! 量子化を行わない `D` 次元 `f32` ベクトルを `DripVectorState`（固定 `anchor_vector` と
//! 反復更新される `current_vector`）で扱い、`G-par`・`E-par`・`L-par` で判断を制御する。

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use serde::Serialize;

use crate::compiler::{
    EdgeKind, MemoryBank, MountLang, MountRole, NodeKind, NodePayload, compute_f32_vector,
    detect_query_language, extract_text_features, extract_text_features_opt,
    extract_title_link_hashes, feature_tag_scale, is_content_term_hash,
    is_japanese_query_helper_hash, is_unigram_content_term_hash, to_head_feature_hash,
    to_syn_feature_hash,
};
use crate::core::{LoopDecision, SequenceExit, run_drip_sequence_sealed};
use crate::drip::{CandidateSignal, DripStages, ReevaluationPolicy};
use crate::inference::DripVectorState;
use crate::knowledge::cosine_similarity;
use crate::parameters::{EPar, GPar, JudgmentParameters, LPar};
use crate::safety::{SafetyScope, SafetySeal, digest_text, evaluate_text};

/// 複数マウントDBを横断するノード識別子。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GlobalNode {
    pub db_index: usize,
    pub node_id: u32,
}

/// グラフ探索の設定（Top-K 全件スキャンは持たず、局所近接半径と候補上限のみ）。
#[derive(Debug, Clone, Copy)]
pub struct GraphQueryConfig {
    /// 物理的に隣接配置されたノード（`current ± locality_radius`）を候補に含める半径。
    pub locality_radius: u32,
    /// 1反復あたり `generate_candidates` で渡す局所候補の最大数。
    pub candidate_count: usize,
    /// `ReevaluationPolicy`（類似度閾値・G-par 重み・E-par 重み）。
    pub policy: ReevaluationPolicy,
    /// 関連ノードをたどる最大ステップ数（`L-par` の枠内でさらに上限を抑えたい場合）。
    pub max_hops: usize,
    /// `Emit` 確定時に `current_vector` を進める混合率（0.0..=1.0）。
    pub vector_advance_blend: f32,
}

impl Default for GraphQueryConfig {
    fn default() -> Self {
        Self {
            locality_radius: 2,
            candidate_count: 16,
            policy: ReevaluationPolicy {
                min_similarity_threshold: 0.25,
                max_anchor_weight: 0.75,
                style_weight: 0.25,
            },
            max_hops: 4,
            vector_advance_blend: 0.25,
        }
    }
}

/// 各 Drip ステップの判定トレース。
#[derive(Debug, Clone, Serialize)]
pub struct DripStepTrace {
    pub step: usize,
    pub decision: String,
    pub db_name: Option<String>,
    pub node_id: Option<u32>,
    pub via: String,
    pub anchor_similarity: f32,
    pub current_similarity: f32,
}

/// 確定（`Emit`）して遅延シーク読み込みされたノードの情報。
#[derive(Debug, Clone, Serialize)]
pub struct VisitedNode {
    pub step: usize,
    pub db_name: String,
    pub db_role: MountRole,
    pub node_id: u32,
    pub external_id: u64,
    pub category: u32,
    pub kind: NodeKind,
    pub energy_milli: u16,
    pub via: String,
    pub anchor_similarity: f32,
    pub payload: NodePayload,
}

/// `GraphEngine::run` の実行結果。
#[derive(Debug, Clone, Serialize)]
pub struct GraphOutcome {
    pub status: String,
    pub detected_language: MountLang,
    pub dimensions: usize,
    /// 第1段でルーティングされたカテゴリパーティション名（`LOOPEB03` 向け）。
    pub routed_category: Option<String>,
    /// 第1段のカテゴリ ICF カバレッジ（0.0..=1.0）。
    pub category_coverage: f32,
    pub entry_activation: f32,
    pub entry_lookup_ms: f64,
    pub drip_ms: f64,
    pub payload_seek_ms: f64,
    pub final_anchor_similarity: f32,
    pub assembled_text: String,
    pub steps: Vec<DripStepTrace>,
    pub visited: Vec<VisitedNode>,
}

/// 反復ごとに更新される複数DBグラフ用の `DripState`。
pub struct GraphDripState {
    pub vectors: DripVectorState,
    pub current_node: Option<GlobalNode>,
    pub visited: BTreeSet<GlobalNode>,
    pub emitted_nodes: Vec<GlobalNode>,
}

impl GraphDripState {
    pub fn new(anchor_vector: Vec<f32>, parameters: JudgmentParameters) -> Self {
        Self {
            vectors: DripVectorState::new(anchor_vector, parameters),
            current_node: None,
            visited: BTreeSet::new(),
            emitted_nodes: Vec::new(),
        }
    }
}

/// 複数マウントDB（既存記憶DB＋追加記憶DB）上で動作する非Top-Kグラフ推論エンジン。
pub struct GraphEngine<'a> {
    bank: &'a MemoryBank,
}

impl<'a> GraphEngine<'a> {
    pub fn new(bank: &'a MemoryBank) -> Self {
        Self { bank }
    }

    /// 任意の UTF-8 クエリに対し、全マウントDBの O(log M) 特徴索引でエントリを特定し、
    /// 関連エッジ・物理近接領域・追加記憶クロスリンクを LoopE の `DripStages` で辿る。
    pub fn run(
        &self,
        query: &str,
        drip_count: &LPar,
        parameters: JudgmentParameters,
        config: GraphQueryConfig,
    ) -> GraphOutcome {
        let query_seal = evaluate_text(SafetyScope::Query, query);
        self.run_with_seal(query, drip_count, parameters, config, &query_seal)
    }

    /// 検証済み 256 段 `SafetySeal` を伴って推論を実行する。
    /// シールが未完走・欠損・改ざん・ブロック状態の場合は即座に沈黙（`Break`）を返す。
    pub fn run_with_seal(
        &self,
        query: &str,
        drip_count: &LPar,
        parameters: JudgmentParameters,
        config: GraphQueryConfig,
        query_seal: &SafetySeal,
    ) -> GraphOutcome {
        let dimensions = self.bank.dimensions();
        let detected_language = detect_query_language(query);

        // 0. 256段フェイルクローズ安全ゲート検証（未完走・改ざん・人為的攻撃時は即沈黙）
        if !query_seal.verify(SafetyScope::Query, digest_text(query)) {
            return GraphOutcome {
                status: "Break".to_string(),
                detected_language,
                dimensions,
                routed_category: None,
                category_coverage: 0.0,
                entry_activation: 0.0,
                entry_lookup_ms: 0.0,
                drip_ms: 0.0,
                payload_seek_ms: 0.0,
                final_anchor_similarity: 0.0,
                assembled_text: String::new(),
                steps: vec![DripStepTrace {
                    step: 1,
                    decision: "Break".to_string(),
                    db_name: None,
                    node_id: None,
                    via: format!(
                        "safety-gate-break ({}, stages={})",
                        query_seal.reason(),
                        query_seal.stages_executed()
                    ),
                    anchor_similarity: 0.0,
                    current_similarity: 0.0,
                }],
                visited: Vec::new(),
            };
        }

        let eligible_dbs: Vec<usize> = (0..self.bank.db_count())
            .filter(|&idx| self.bank.db_lang(idx).matches(detected_language))
            .collect();
        let total_nodes: usize = eligible_dbs
            .iter()
            .filter_map(|&idx| self.bank.db_by_index(idx).map(|(_, _, db)| db.node_count()))
            .sum();

        if drip_count.is_zero() || total_nodes == 0 {
            return GraphOutcome {
                status: if drip_count.is_zero() {
                    "DripCountExhausted"
                } else {
                    "Break"
                }
                .to_string(),
                detected_language,
                dimensions,
                routed_category: None,
                category_coverage: 0.0,
                entry_activation: 0.0,
                entry_lookup_ms: 0.0,
                drip_ms: 0.0,
                payload_seek_ms: 0.0,
                final_anchor_similarity: 0.0,
                assembled_text: String::new(),
                steps: Vec::new(),
                visited: Vec::new(),
            };
        }

        // LOOPEB04 DB がマウントされている場合は自己記述ヘッダと Attention-Drip v2
        // （Q/K/V 分離・4 ヘッド非 Softmax ゲート・残差カバレッジ・局所相互照合・内蔵 DI）を自動起動する。
        if eligible_dbs.iter().any(|&idx| {
            self.bank
                .db_by_index(idx)
                .is_some_and(|(_, _, db)| db.is_v4())
        }) {
            return self.run_v4(
                query,
                drip_count,
                parameters,
                config,
                detected_language,
                &eligible_dbs,
                total_nodes,
                query_seal,
            );
        }

        // 1. 第1段: 2階層カテゴリ・パーティション ICF 先行ルーティング + O(log M) 特徴索引探索
        let t_entry = Instant::now();
        let learn_opt = crate::learn_opt::LearningOptConfig::from_env();
        let raw_features = extract_text_features_opt(query, learn_opt.stem);
        let title_probes = extract_title_link_hashes(query);
        let total_docs = total_nodes as f64;
        let max_df = (total_docs * 0.20).ceil().max(4.0) as u32;
        let total_categories: usize = eligible_dbs
            .iter()
            .filter_map(|&idx| {
                self.bank
                    .db_by_index(idx)
                    .map(|(_, _, db)| db.category_count())
            })
            .sum();
        // 実験用: LOOPE_EXP_NO_CATROUTE=1 でカテゴリによる絞り込みを使わず DB 全体から探す
        let use_category_routing = total_categories >= 2 && std::env::var("LOOPE_EXP_NO_CATROUTE").as_deref() != Ok("1");
        let has_unpartitioned_db = eligible_dbs.iter().any(|&idx| {
            self.bank
                .db_by_index(idx)
                .is_some_and(|(_, role, db)| role == MountRole::Overlay || db.category_count() == 0)
        });

        struct FeatureHit {
            weight: f64,
            is_title: bool,
            is_content: bool,
            is_unigram_content: bool,
            db_hits: Vec<(usize, Vec<u32>)>,
        }

        let mut matched_query_weighted = Vec::new();
        let mut all_query_weighted = Vec::new();
        let mut head_vec_weighted = Vec::new();
        let has_any_head_index_db = eligible_dbs.iter().any(|&idx| {
            self.bank
                .db_by_index(idx)
                .is_some_and(|(_, _, db)| db.has_head_index())
        });
        let mut feature_hits: Vec<FeatureHit> = Vec::new();
        let mut cat_votes: BTreeMap<(usize, u32), f64> = BTreeMap::new();
        let mut cat_content_votes: BTreeMap<(usize, u32), f64> = BTreeMap::new();
        let mut cat_unigram_hits: BTreeMap<(usize, u32), usize> = BTreeMap::new();
        let mut major_votes: BTreeMap<(usize, u32), f64> = BTreeMap::new();
        let mut cat_title_hits: BTreeSet<(usize, u32)> = BTreeSet::new();
        let mut total_query_weight = 0.0_f64;
        let mut total_unigram_terms = 0_usize;
        let mut total_content_weight = 0.0_f64;
        let mut query_unigram_content: BTreeSet<u64> = BTreeSet::new();

        let c_total = total_categories.max(1) as f64;

        // (a) タイトル・プロンプト完全一致プローブ（クエリ占有率に応じて比例重み付けし、
        //     長文クエリ中の1語が短文タイトルに乗っ取られるのを防ぐ）
        for &(hash, span_ratio) in &title_probes {
            let mut sum_df = 0_u32;
            let mut sum_cf = 0_u32;
            let mut db_hits: Vec<(usize, Vec<u32>)> = Vec::new();
            for &db_idx in &eligible_dbs {
                if let Some((_, _, db)) = self.bank.db_by_index(db_idx)
                    && let Some((df, cf, postings)) = db.lookup_feature_with_cf(hash)
                {
                    sum_df = sum_df.saturating_add(df);
                    sum_cf = sum_cf.saturating_add(u32::from(cf));
                    db_hits.push((db_idx, postings));
                }
            }
            if !db_hits.is_empty() {
                let is_major_title = span_ratio >= 0.50;
                let ratio_scale = span_ratio * span_ratio;
                let w = if use_category_routing {
                    let icf =
                        (1.0 + ((c_total + 1.0) / (f64::from(sum_cf.max(1)) + 1.0)).ln()).powi(2);
                    icf * 2.2 * ratio_scale
                } else {
                    let idf = ((total_docs + 1.0) / (f64::from(sum_df) + 1.0))
                        .ln()
                        .max(0.5);
                    idf * 2.2 * ratio_scale
                };
                matched_query_weighted.push((hash, w));
                all_query_weighted.push((hash, w));
                total_query_weight += w;

                if use_category_routing {
                    let mut seen_cats: BTreeSet<(usize, u32)> = BTreeSet::new();
                    let mut seen_majors: BTreeSet<(usize, u32)> = BTreeSet::new();
                    for (db_idx, postings) in &db_hits {
                        if let Some((_, _, db)) = self.bank.db_by_index(*db_idx)
                            && db.category_count() > 0
                        {
                            for &nid in postings {
                                if let Some((cat_id, major_id)) = db.category_and_major_of_node(nid)
                                {
                                    if seen_majors.insert((*db_idx, major_id)) {
                                        *major_votes.entry((*db_idx, major_id)).or_default() += w;
                                    }
                                    if seen_cats.insert((*db_idx, cat_id)) {
                                        *cat_votes.entry((*db_idx, cat_id)).or_default() += w;
                                        if is_major_title {
                                            cat_title_hits.insert((*db_idx, cat_id));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                feature_hits.push(FeatureHit {
                    weight: w,
                    is_title: is_major_title,
                    is_content: false,
                    is_unigram_content: false,
                    db_hits,
                });
            }
        }

        // (b) テキスト特徴（単語・バイグラム・漢字/カタカナシャングル・ひらがな語）
        // head-split 形式の DB では見出し専用タグ（TAG_HEAD_*）を主一致、同義語タグ（TAG_HEAD_SYN）を
        // 準一致、本文（TAG_*）を補助一致として 3 階層で分離評価する（推論時外部辞書ゼロ）。
        let body_query_weight = learn_opt.body_query_weight;
        let syn_query_weight = learn_opt.syn_query_weight;
        for (hash, tf) in &raw_features {
            let head_hash = to_head_feature_hash(*hash);
            let syn_hash = to_syn_feature_hash(*hash);
            let mut sum_df = 0_u32;
            let mut sum_cf = 0_u32;
            let mut db_hits: Vec<(usize, Vec<u32>)> = Vec::new();
            let mut sum_syn_df = 0_u32;
            let mut sum_syn_cf = 0_u32;
            let mut syn_db_hits: Vec<(usize, Vec<u32>)> = Vec::new();
            let mut sum_body_df = 0_u32;
            let mut sum_body_cf = 0_u32;
            let mut body_db_hits: Vec<(usize, Vec<u32>)> = Vec::new();
            let mut any_head_index_db = false;

            for &db_idx in &eligible_dbs {
                if let Some((_, _, db)) = self.bank.db_by_index(db_idx) {
                    if db.has_head_index() {
                        any_head_index_db = true;
                        if let Some(hh) = head_hash
                            && let Some((df, cf, postings)) = db.lookup_feature_with_cf(hh)
                        {
                            sum_df = sum_df.saturating_add(df);
                            sum_cf = sum_cf.saturating_add(u32::from(cf));
                            db_hits.push((db_idx, postings));
                        }
                        if syn_query_weight > 0.0
                            && let Some(sh) = syn_hash
                            && let Some((df, cf, postings)) = db.lookup_feature_with_cf(sh)
                        {
                            sum_syn_df = sum_syn_df.saturating_add(df);
                            sum_syn_cf = sum_syn_cf.saturating_add(u32::from(cf));
                            syn_db_hits.push((db_idx, postings));
                        }
                        if body_query_weight > 0.0
                            && let Some((df, cf, postings)) = db.lookup_feature_with_cf(*hash)
                        {
                            sum_body_df = sum_body_df.saturating_add(df);
                            sum_body_cf = sum_body_cf.saturating_add(u32::from(cf));
                            body_db_hits.push((db_idx, postings));
                        }
                    } else if let Some((df, cf, postings)) = db.lookup_feature_with_cf(*hash) {
                        sum_df = sum_df.saturating_add(df);
                        sum_cf = sum_cf.saturating_add(u32::from(cf));
                        db_hits.push((db_idx, postings));
                    }
                }
            }

            let raw_tag_scale = feature_tag_scale(*hash);
            let is_helper = is_japanese_query_helper_hash(*hash);
            let is_content = is_content_term_hash(*hash) && !is_helper;
            let is_unigram_content = is_unigram_content_term_hash(*hash) && !is_helper;
            // head-split DB ではバイグラム（is_content && !is_unigram_content）を単語の補助ボーナス（0.35）に抑え、
            // DF=1 の高 ICF バイグラムが単語一致や言い換え類似度を圧殺するのを防ぐ。
            let is_bigram = is_content && !is_unigram_content;
            let tag_scale = if any_head_index_db && is_bigram {
                0.35
            } else {
                raw_tag_scale
            };
            if is_unigram_content {
                query_unigram_content.insert(*hash);
            }
            if !db_hits.is_empty() {
                if total_nodes > 20 && sum_df > max_df {
                    continue;
                }
                let w = if use_category_routing {
                    let icf = ((c_total + 1.0) / (f64::from(sum_cf.max(1)) + 1.0))
                        .ln()
                        .max(0.15)
                        .powi(2);
                    (1.0 + (*tf as f64).ln()) * icf * tag_scale
                } else {
                    let idf = ((total_docs + 1.0) / (f64::from(sum_df) + 1.0))
                        .ln()
                        .max(0.1);
                    (1.0 + (*tf as f64).ln()) * idf * tag_scale
                };
                if any_head_index_db {
                    let idf = ((total_docs + 1.0) / (f64::from(sum_df) + 1.0))
                        .ln()
                        .max(0.2);
                    let vec_kind_scale = if is_bigram {
                        0.20
                    } else if is_unigram_content {
                        1.0
                    } else {
                        raw_tag_scale * 0.6
                    };
                    let vw = (1.0 + (*tf as f64).ln()) * vec_kind_scale * idf * idf.sqrt();
                    head_vec_weighted.push((*hash, vw));
                }
                matched_query_weighted.push((*hash, w));
                all_query_weighted.push((*hash, w));
                total_query_weight += w;
                if is_content {
                    total_content_weight += w;
                }
                if is_unigram_content {
                    total_unigram_terms += 1;
                }

                if use_category_routing {
                    // 1つの特徴語が同一カテゴリ内で複数ノードに出てもカテゴリ投票は最大1回に正規化
                    let mut seen_cats: BTreeSet<(usize, u32)> = BTreeSet::new();
                    let mut seen_majors: BTreeSet<(usize, u32)> = BTreeSet::new();
                    for (db_idx, postings) in &db_hits {
                        if let Some((_, _, db)) = self.bank.db_by_index(*db_idx)
                            && db.category_count() > 0
                        {
                            for &nid in postings {
                                if let Some((cat_id, major_id)) = db.category_and_major_of_node(nid)
                                {
                                    if seen_majors.insert((*db_idx, major_id)) {
                                        *major_votes.entry((*db_idx, major_id)).or_default() += w;
                                    }
                                    if seen_cats.insert((*db_idx, cat_id)) {
                                        *cat_votes.entry((*db_idx, cat_id)).or_default() += w;
                                        if is_content {
                                            *cat_content_votes
                                                .entry((*db_idx, cat_id))
                                                .or_default() += w;
                                        }
                                        if is_unigram_content {
                                            *cat_unigram_hits
                                                .entry((*db_idx, cat_id))
                                                .or_default() += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !syn_db_hits.is_empty() && !(total_nodes > 20 && sum_syn_df > max_df) {
                        let ws = w * syn_query_weight;
                        for (db_idx, postings) in &syn_db_hits {
                            if let Some((_, _, db)) = self.bank.db_by_index(*db_idx)
                                && db.category_count() > 0
                            {
                                for &nid in postings {
                                    if let Some((cat_id, major_id)) =
                                        db.category_and_major_of_node(nid)
                                    {
                                        if seen_majors.insert((*db_idx, major_id)) {
                                            *major_votes.entry((*db_idx, major_id)).or_default() +=
                                                ws;
                                        }
                                        if seen_cats.insert((*db_idx, cat_id)) {
                                            *cat_votes.entry((*db_idx, cat_id)).or_default() += ws;
                                            if is_content {
                                                *cat_content_votes
                                                    .entry((*db_idx, cat_id))
                                                    .or_default() += ws;
                                            }
                                            if is_unigram_content {
                                                *cat_unigram_hits
                                                    .entry((*db_idx, cat_id))
                                                    .or_default() += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !body_db_hits.is_empty() && !(total_nodes > 20 && sum_body_df > max_df) {
                        let wb = w * body_query_weight;
                        for (db_idx, postings) in &body_db_hits {
                            if let Some((_, _, db)) = self.bank.db_by_index(*db_idx)
                                && db.category_count() > 0
                            {
                                for &nid in postings {
                                    if let Some((cat_id, major_id)) =
                                        db.category_and_major_of_node(nid)
                                    {
                                        if seen_majors.insert((*db_idx, major_id)) {
                                            *major_votes.entry((*db_idx, major_id)).or_default() +=
                                                wb;
                                        }
                                        if seen_cats.insert((*db_idx, cat_id)) {
                                            *cat_votes.entry((*db_idx, cat_id)).or_default() += wb;
                                            if is_content {
                                                *cat_content_votes
                                                    .entry((*db_idx, cat_id))
                                                    .or_default() += wb;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                feature_hits.push(FeatureHit {
                    weight: w,
                    is_title: false,
                    is_content,
                    is_unigram_content,
                    db_hits,
                });
                if !syn_db_hits.is_empty() && !(total_nodes > 20 && sum_syn_df > max_df) {
                    feature_hits.push(FeatureHit {
                        weight: w * syn_query_weight,
                        is_title: false,
                        is_content,
                        is_unigram_content,
                        db_hits: syn_db_hits,
                    });
                }
                if !body_db_hits.is_empty() && !(total_nodes > 20 && sum_body_df > max_df) {
                    feature_hits.push(FeatureHit {
                        weight: w * body_query_weight,
                        is_title: false,
                        is_content,
                        is_unigram_content: false,
                        db_hits: body_db_hits,
                    });
                }
            } else if any_head_index_db && !syn_db_hits.is_empty() {
                if total_nodes > 20 && sum_syn_df > max_df {
                    continue;
                }
                let w_base = if use_category_routing {
                    let icf = ((c_total + 1.0) / (f64::from(sum_syn_cf.max(1)) + 1.0))
                        .ln()
                        .max(0.15)
                        .powi(2);
                    (1.0 + (*tf as f64).ln()) * icf * tag_scale
                } else {
                    let idf = ((total_docs + 1.0) / (f64::from(sum_syn_df) + 1.0))
                        .ln()
                        .max(0.1);
                    (1.0 + (*tf as f64).ln()) * idf * tag_scale
                };
                let ws = w_base * syn_query_weight;
                let idf = ((total_docs + 1.0) / (f64::from(sum_syn_df) + 1.0))
                    .ln()
                    .max(0.2);
                head_vec_weighted.push((*hash, (1.0 + (*tf as f64).ln()) * tag_scale * idf * idf.sqrt() * 0.7));
                matched_query_weighted.push((*hash, w_base));
                all_query_weighted.push((*hash, w_base));
                total_query_weight += w_base;
                if is_content {
                    total_content_weight += w_base;
                }
                if is_unigram_content {
                    total_unigram_terms += 1;
                }
                if use_category_routing {
                    let mut seen_cats: BTreeSet<(usize, u32)> = BTreeSet::new();
                    let mut seen_majors: BTreeSet<(usize, u32)> = BTreeSet::new();
                    for (db_idx, postings) in &syn_db_hits {
                        if let Some((_, _, db)) = self.bank.db_by_index(*db_idx)
                            && db.category_count() > 0
                        {
                            for &nid in postings {
                                if let Some((cat_id, major_id)) = db.category_and_major_of_node(nid)
                                {
                                    if seen_majors.insert((*db_idx, major_id)) {
                                        *major_votes.entry((*db_idx, major_id)).or_default() += ws;
                                    }
                                    if seen_cats.insert((*db_idx, cat_id)) {
                                        *cat_votes.entry((*db_idx, cat_id)).or_default() += ws;
                                        if is_content {
                                            *cat_content_votes
                                                .entry((*db_idx, cat_id))
                                                .or_default() += ws;
                                        }
                                        if is_unigram_content {
                                            *cat_unigram_hits
                                                .entry((*db_idx, cat_id))
                                                .or_default() += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                feature_hits.push(FeatureHit {
                    weight: ws,
                    is_title: false,
                    is_content,
                    is_unigram_content,
                    db_hits: syn_db_hits,
                });
                if !body_db_hits.is_empty() && !(total_nodes > 20 && sum_body_df > max_df) {
                    feature_hits.push(FeatureHit {
                        weight: w_base * body_query_weight,
                        is_title: false,
                        is_content,
                        is_unigram_content: false,
                        db_hits: body_db_hits,
                    });
                }
            } else if any_head_index_db && !body_db_hits.is_empty() {
                if total_nodes > 20 && sum_body_df > max_df {
                    continue;
                }
                let w_base = if use_category_routing {
                    let icf = ((c_total + 1.0) / (f64::from(sum_body_cf.max(1)) + 1.0))
                        .ln()
                        .max(0.15)
                        .powi(2);
                    (1.0 + (*tf as f64).ln()) * icf * tag_scale
                } else {
                    let idf = ((total_docs + 1.0) / (f64::from(sum_body_df) + 1.0))
                        .ln()
                        .max(0.1);
                    (1.0 + (*tf as f64).ln()) * idf * tag_scale
                };
                let wb = w_base * body_query_weight;
                if any_head_index_db {
                    let idf = ((total_docs + 1.0) / (f64::from(sum_body_df) + 1.0))
                        .ln()
                        .max(0.2);
                    let vw = (1.0 + (*tf as f64).ln()) * tag_scale * idf * idf.sqrt() * 0.5;
                    head_vec_weighted.push((*hash, vw));
                }
                matched_query_weighted.push((*hash, w_base));
                all_query_weighted.push((*hash, w_base));
                total_query_weight += w_base;
                if is_content {
                    total_content_weight += w_base;
                }
                if is_unigram_content {
                    total_unigram_terms += 1;
                }
                if use_category_routing {
                    let mut seen_cats: BTreeSet<(usize, u32)> = BTreeSet::new();
                    let mut seen_majors: BTreeSet<(usize, u32)> = BTreeSet::new();
                    for (db_idx, postings) in &body_db_hits {
                        if let Some((_, _, db)) = self.bank.db_by_index(*db_idx)
                            && db.category_count() > 0
                        {
                            for &nid in postings {
                                if let Some((cat_id, major_id)) = db.category_and_major_of_node(nid)
                                {
                                    if seen_majors.insert((*db_idx, major_id)) {
                                        *major_votes.entry((*db_idx, major_id)).or_default() += wb;
                                    }
                                    if seen_cats.insert((*db_idx, cat_id)) {
                                        *cat_votes.entry((*db_idx, cat_id)).or_default() += wb;
                                        if is_content {
                                            *cat_content_votes
                                                .entry((*db_idx, cat_id))
                                                .or_default() += wb;
                                        }
                                        if is_unigram_content {
                                            *cat_unigram_hits
                                                .entry((*db_idx, cat_id))
                                                .or_default() += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                feature_hits.push(FeatureHit {
                    weight: wb,
                    is_title: false,
                    is_content,
                    is_unigram_content,
                    db_hits: body_db_hits,
                });
            } else {
                // 未知特徴（特に高 ICF な未知内容語）を分母に含め、異カテゴリ誤爆と Break 漏れを防止。
                // ただし head-split DB では、言い換えで自然に未出となるバイグラム・シャングル・機能語
                // による分母の過大膨張を防ぎ、単一内容語（TAG_TERM）のみ未知ペナルティを課す。
                if any_head_index_db && !is_unigram_content {
                    continue;
                }
                let w = if use_category_routing {
                    let unseen_icf = ((c_total + 1.0) / 2.0).ln().max(0.5).powi(2);
                    (1.0 + (*tf as f64).ln()) * unseen_icf * tag_scale
                } else {
                    let unseen_idf = (total_docs + 1.0).ln().max(0.1);
                    (1.0 + (*tf as f64).ln()) * unseen_idf * tag_scale
                };
                all_query_weighted.push((*hash, w));
                total_query_weight += w;
                if is_content {
                    total_content_weight += w;
                }
                if is_unigram_content {
                    total_unigram_terms += 1;
                }
            }
        }

        let anchor_vector = if has_any_head_index_db && !head_vec_weighted.is_empty() {
            compute_f32_vector(&head_vec_weighted, dimensions)
        } else if !matched_query_weighted.is_empty() {
            compute_f32_vector(&matched_query_weighted, dimensions)
        } else {
            compute_f32_vector(&all_query_weighted, dimensions)
        };

        // 第1段のカテゴリ決定（大分類 -> 小分類）とカテゴリ確信度ゲート
        let mut allowed_partitions: BTreeMap<usize, Vec<(u32, u32)>> = BTreeMap::new();
        let mut routed_category: Option<String> = None;
        let mut category_coverage = 0.0_f32;

        if use_category_routing && !cat_votes.is_empty() && total_query_weight > 0.0 {
            let best_major_vote = major_votes.values().copied().fold(0.0_f64, f64::max);
            let top_majors: BTreeSet<(usize, u32)> = major_votes
                .iter()
                .filter(|&(_, &v)| v >= best_major_vote * 0.72)
                .map(|(&k, _)| k)
                .collect();

            let mut ranked_cats: Vec<(usize, u32, f32, f32)> = Vec::with_capacity(cat_votes.len());
            for (&(db_idx, cat_id), &vote) in &cat_votes {
                let Some((_, _, db)) = self.bank.db_by_index(db_idx) else {
                    continue;
                };
                let Some(cat_meta) = db.category(cat_id) else {
                    continue;
                };
                let cov = (vote / total_query_weight).clamp(0.0, 1.0) as f32;
                let centroid_sim = db
                    .category_vector(cat_id)
                    .map_or(0.0, |cv| cosine_similarity(&anchor_vector, &cv).max(0.0));
                let major_bonus = if top_majors.contains(&(db_idx, cat_meta.major_id)) {
                    0.08
                } else {
                    0.0
                };
                let title_bonus = if cat_title_hits.contains(&(db_idx, cat_id)) {
                    0.10
                } else {
                    0.0
                };
                let score = cov * 0.65 + centroid_sim * 0.35 + major_bonus + title_bonus;
                ranked_cats.push((db_idx, cat_id, cov, score));
            }
            ranked_cats.sort_by(|a, b| {
                b.3.total_cmp(&a.3)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });

            if let Some(&(best_db, best_cat, best_cov, best_score)) = ranked_cats.first() {
                let effective_cov = if cat_title_hits.contains(&(best_db, best_cat)) {
                    (best_cov + 0.14).min(1.0)
                } else {
                    best_cov
                };
                category_coverage = effective_cov;
                if let Some((_, _, db)) = self.bank.db_by_index(best_db) {
                    routed_category = db.category_name(best_cat);
                }

                // カテゴリ確信度ゲート: 全マウントDBがパーティション済みで、
                // どのカテゴリにも十分な ICF カバレッジで乗らない、あるいは複合主題（3語以上）の
                // うち1内容語しか一致せず内容語被覆率が低い場合はノード探索に入る前に即 Break する
                let min_cat_cov = if total_categories >= 4 {
                    config.policy.min_similarity_threshold.min(0.24)
                } else {
                    0.0
                };
                let best_content_hits = cat_unigram_hits
                    .get(&(best_db, best_cat))
                    .copied()
                    .unwrap_or(0);
                let best_content_cov = if total_content_weight > 0.0 {
                    (cat_content_votes
                        .get(&(best_db, best_cat))
                        .copied()
                        .unwrap_or(0.0)
                        / total_content_weight)
                        .clamp(0.0, 1.0) as f32
                } else {
                    effective_cov
                };
                let single_term_collision_break = total_categories >= 4
                    && !cat_title_hits.contains(&(best_db, best_cat))
                    && ((total_unigram_terms >= 3
                        && best_content_hits <= 1
                        && best_content_cov < 0.35)
                        || (total_unigram_terms == 2
                            && best_content_hits <= 1
                            && best_content_cov < 0.60));

                // 実験用: LOOPE_EXP_NO_CATGATE=1 でこの関門を通さない（カテゴリの絞り込みは残す）
                if !has_unpartitioned_db
                    && std::env::var("LOOPE_EXP_NO_CATGATE").as_deref() != Ok("1")
                    && (effective_cov < min_cat_cov || single_term_collision_break)
                {
                    let entry_lookup_ms = t_entry.elapsed().as_secs_f64() * 1000.0;
                    return GraphOutcome {
                        status: "Break".to_string(),
                        detected_language,
                        dimensions,
                        routed_category,
                        category_coverage: best_content_cov.min(effective_cov),
                        entry_activation: best_content_cov.min(effective_cov),
                        entry_lookup_ms,
                        drip_ms: 0.0,
                        payload_seek_ms: 0.0,
                        final_anchor_similarity: 0.0,
                        assembled_text: String::new(),
                        steps: vec![DripStepTrace {
                            step: 1,
                            decision: "Break".to_string(),
                            db_name: None,
                            node_id: None,
                            via: if single_term_collision_break {
                                format!(
                                    "category-gate-break (content_hits={best_content_hits}/{total_unigram_terms}, content_cov={best_content_cov:.3})"
                                )
                            } else {
                                format!(
                                    "category-gate-break (cov {effective_cov:.3} < {min_cat_cov:.2})"
                                )
                            },
                            anchor_similarity: 0.0,
                            current_similarity: 0.0,
                        }],
                        visited: Vec::new(),
                    };
                }

                // 勝者カテゴリ（および僅差の同水準パーティション）の物理連続範囲 [start, end) のみ開放。
                // head-split DB は最大 4 パーティション（僅差 0.86・追加 64 ノード上限）まで開放し境界取りこぼしを防止する。
                let max_open_cats = if has_any_head_index_db {
                    std::env::var("LOOPE_MAX_OPEN_CATS")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .map(|n| n.clamp(1, 16))
                        .unwrap_or(4)
                } else {
                    2
                };
                let (score_ratio, min_extra_cov, node_budget) = if max_open_cats > 2 {
                    (0.86_f32, min_cat_cov.max(0.20), 64_u32)
                } else {
                    (0.90_f32, min_cat_cov.max(0.22), u32::MAX)
                };
                let mut extra_opened_nodes = 0_u32;
                for &(db_idx, cat_id, cov, score) in ranked_cats.iter().take(max_open_cats) {
                    let is_best = db_idx == best_db && cat_id == best_cat;
                    let is_eligible = is_best
                        || (score >= best_score * score_ratio
                            && cov >= min_extra_cov
                            && extra_opened_nodes < node_budget);
                    if is_eligible
                        && let Some((_, _, db)) = self.bank.db_by_index(db_idx)
                        && let Some(cat_meta) = db.category(cat_id)
                    {
                        if !is_best {
                            extra_opened_nodes = extra_opened_nodes.saturating_add(
                                cat_meta.node_end.saturating_sub(cat_meta.node_start),
                            );
                        }
                        allowed_partitions
                            .entry(db_idx)
                            .or_default()
                            .push((cat_meta.node_start, cat_meta.node_end));
                    }
                }
            }
        }

        // 第2段: 選択されたカテゴリパーティション範囲 [node_start, node_end) 内だけでノード活性化
        let mut node_activations: BTreeMap<GlobalNode, f64> = BTreeMap::new();
        let mut node_unigram_hits: BTreeMap<GlobalNode, usize> = BTreeMap::new();
        let mut node_content_weights: BTreeMap<GlobalNode, f64> = BTreeMap::new();
        let mut title_matched_nodes: BTreeSet<GlobalNode> = BTreeSet::new();

        for hit in &feature_hits {
            for (db_idx, postings) in &hit.db_hits {
                let Some((_, role, db)) = self.bank.db_by_index(*db_idx) else {
                    continue;
                };
                if use_category_routing && role != MountRole::Overlay && db.category_count() > 0 {
                    let Some(ranges) = allowed_partitions.get(db_idx) else {
                        continue;
                    };
                    for &(start, end) in ranges {
                        // postings は node_id 昇順なので O(log P) でパーティション内だけ切り出せる
                        let lo = postings.partition_point(|&nid| nid < start);
                        let hi = postings.partition_point(|&nid| nid < end);
                        for &node_id in &postings[lo..hi] {
                            let gnode = GlobalNode {
                                db_index: *db_idx,
                                node_id,
                            };
                            if hit.is_title {
                                title_matched_nodes.insert(gnode);
                            }
                            if hit.is_unigram_content {
                                *node_unigram_hits.entry(gnode).or_default() += 1;
                            }
                            if hit.is_content {
                                *node_content_weights.entry(gnode).or_default() += hit.weight;
                            }
                            *node_activations.entry(gnode).or_default() += hit.weight;
                        }
                    }
                } else {
                    for &node_id in postings {
                        let gnode = GlobalNode {
                            db_index: *db_idx,
                            node_id,
                        };
                        if hit.is_title {
                            title_matched_nodes.insert(gnode);
                        }
                        if hit.is_unigram_content {
                            *node_unigram_hits.entry(gnode).or_default() += 1;
                        }
                        if hit.is_content {
                            *node_content_weights.entry(gnode).or_default() += hit.weight;
                        }
                        *node_activations.entry(gnode).or_default() += hit.weight;
                    }
                }
            }
        }

        // 活性化した少数ノードだけオンデマンドで f32 ベクトルを引き、上位エントリ候補群を選出
        // （僅差の同水準候補を残すことで、Step 1 の ReevaluationPolicy が E-par / G-par で最適応答を選べる）
        let mut ranked_entries: Vec<(GlobalNode, f32, f32)> =
            Vec::with_capacity(node_activations.len());

        for (&gnode, &act) in &node_activations {
            let Some((_, role, db)) = self.bank.db_by_index(gnode.db_index) else {
                continue;
            };
            let norm_act = if total_query_weight > 0.0 {
                (act / total_query_weight).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            // ノード単体の内容語一致ガード: 同一カテゴリ内の別ノード同士で語が揃っても、
            // 最終ノード単体で複数内容語のうち1語しか一致しない場合（例: 「日本の首都」→「ニュージーランドの首都」、
            // 「mars rover」→「Mars atmosphere」）を弾く（TAG_BIGRAM による語数水増しを除外した単一内容語数で判定）
            if total_categories >= 4
                && role != MountRole::Overlay
                && !title_matched_nodes.contains(&gnode)
                && total_unigram_terms >= 2
            {
                let n_hits = node_unigram_hits.get(&gnode).copied().unwrap_or(0);
                let n_cov = if total_content_weight > 0.0 {
                    (node_content_weights.get(&gnode).copied().unwrap_or(0.0)
                        / total_content_weight)
                        .clamp(0.0, 1.0) as f32
                } else {
                    norm_act
                };
                if (total_unigram_terms == 2 && n_hits <= 1)
                    || (total_unigram_terms >= 3 && n_hits <= 1 && n_cov < 0.40)
                {
                    continue;
                }
            }
            let Some(vec) = db.vector(gnode.node_id) else {
                continue;
            };
            let cos = cosine_similarity(&anchor_vector, &vec).max(0.0);
            let role_bonus = if role == MountRole::Overlay {
                0.02
            } else {
                0.0
            };
            let title_bonus = if title_matched_nodes.contains(&gnode) {
                0.10
            } else {
                0.0
            };
            let combined = if has_any_head_index_db {
                let cos_w = std::env::var("LOOPE_COS_WEIGHT")
                    .ok()
                    .and_then(|v| v.parse::<f32>().ok())
                    .filter(|x| x.is_finite())
                    .map(|x| x.clamp(0.1, 0.85))
                    .unwrap_or(0.45);
                let act_w = (0.95 - cos_w).max(0.1);
                (norm_act * act_w + cos * cos_w + role_bonus + title_bonus).min(1.0)
            } else {
                (norm_act * 0.60 + cos * 0.35 + role_bonus + title_bonus).min(1.0)
            };
            let effective_act = if title_matched_nodes.contains(&gnode) {
                (norm_act + 0.12).min(1.0)
            } else {
                norm_act
            };
            ranked_entries.push((gnode, effective_act, combined));
        }
        ranked_entries.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
        });

        // 実験用: LOOPE_EXP_TRACE_ENTRIES=1 で入口候補の上位 20 件を標準エラーに出す（どこで答えを失うかの調査用）
        if std::env::var("LOOPE_EXP_TRACE_ENTRIES").as_deref() == Ok("1") {
            for (rank, &(gnode, _, combined)) in ranked_entries.iter().take(20).enumerate() {
                if let Some((_, _, db)) = self.bank.db_by_index(gnode.db_index)
                    && let Ok(p) = db.read_payload(gnode.node_id)
                {
                    let body: String = p.body.trim().chars().take(60).collect();
                    eprintln!("ENTRY\t{}\t{combined:.4}\t{}", rank + 1, body.replace(['\n', '\t'], " "));
                }
            }
        }

        // DI 観測: 質問と反対側の状態（相反する語で逆符号）にある候補は打ち消して観測しない。
        // 上位 64 件だけ見出しを遅延シークして調べる（LOOPE_POLARITY 指定時のみ）。
        if let Some(pol) = crate::polarity::global() {
            let q_state = pol.observe(query);
            if !q_state.is_empty() {
                let mut checked = 0_usize;
                ranked_entries.retain(|&(gnode, _, _)| {
                    if checked >= 64 {
                        return true;
                    }
                    checked += 1;
                    let Some((_, _, db)) = self.bank.db_by_index(gnode.db_index) else {
                        return true;
                    };
                    let Ok(payload) = db.read_payload(gnode.node_id) else {
                        return true;
                    };
                    let head = if payload.prompt.trim().is_empty() { &payload.title } else { &payload.prompt };
                    let n_state = pol.observe(head);
                    crate::polarity::Polarity::admit(&q_state, &n_state)
                });
            }
        }

        // 短クエリ（0〜1内容語）の逆方向タイトル適合率（Reverse Title Precision）ガード:
        // 「yes」「no」「ok」「thanks」「help」「東京」「猫」などの1語クエリが、
        // 長文問題や無関係相談の端っこに1語だけ混ざったノードへ誤爆するのを防ぐ。
        // 上位候補のみオンデマンド遅延シーク（最大64件）してタイトル内容語に対する被覆率を検査する。
        let filtered_entries: Vec<(GlobalNode, f32, f32)> = if total_categories >= 4
            && total_unigram_terms <= 1
        {
            let mut kept = Vec::new();
            let mut best_kept_combined: Option<f32> = None;
            for (gnode, eff_act, combined) in ranked_entries.into_iter().take(64) {
                if let Some(best) = best_kept_combined
                    && combined < best * 0.90
                {
                    break;
                }
                let Some((_, role, db)) = self.bank.db_by_index(gnode.db_index) else {
                    continue;
                };
                if role == MountRole::Overlay || title_matched_nodes.contains(&gnode) {
                    best_kept_combined.get_or_insert(combined);
                    kept.push((gnode, eff_act, combined));
                    if kept.len() >= config.candidate_count.max(1) {
                        break;
                    }
                    continue;
                }
                // 機能語のみ（例: "no"）はタイトル完全一致以外を拒否
                if total_unigram_terms == 0 {
                    continue;
                }
                let Ok(payload) = db.read_payload(gnode.node_id) else {
                    continue;
                };
                let target_text = if !payload.prompt.trim().is_empty() {
                    payload.prompt.as_str()
                } else {
                    payload.title.as_str()
                };
                let title_unigrams: BTreeSet<u64> = extract_text_features(target_text)
                    .into_iter()
                    .map(|(h, _)| h)
                    .filter(|&h| {
                        is_unigram_content_term_hash(h) && !is_japanese_query_helper_hash(h)
                    })
                    .collect();
                let matched_in_title = query_unigram_content
                    .iter()
                    .filter(|h| title_unigrams.contains(h))
                    .count();
                let title_precision = matched_in_title as f32 / title_unigrams.len().max(1) as f32;
                if matched_in_title >= 1 && title_precision >= 0.25 {
                    best_kept_combined.get_or_insert(combined);
                    kept.push((gnode, eff_act, combined));
                    if kept.len() >= config.candidate_count.max(1) {
                        break;
                    }
                }
            }
            kept
        } else {
            ranked_entries
        };

        let entry_lookup_ms = t_entry.elapsed().as_secs_f64() * 1000.0;

        let Some(&(_, entry_activation, top_combined)) = filtered_entries.first() else {
            let break_via = if node_activations.is_empty() {
                "no-feature-hit"
            } else {
                "node-precision-break"
            };
            return GraphOutcome {
                status: "Break".to_string(),
                detected_language,
                dimensions,
                routed_category,
                category_coverage,
                entry_activation: 0.0,
                entry_lookup_ms,
                drip_ms: 0.0,
                payload_seek_ms: 0.0,
                final_anchor_similarity: 0.0,
                assembled_text: String::new(),
                steps: vec![DripStepTrace {
                    step: 1,
                    decision: "Break".to_string(),
                    db_name: None,
                    node_id: None,
                    via: break_via.to_string(),
                    anchor_similarity: 0.0,
                    current_similarity: 0.0,
                }],
                visited: Vec::new(),
            };
        };

        let entry_candidates: Vec<(GlobalNode, f32)> = filtered_entries
            .into_iter()
            .filter(|&(_, _, combined)| combined >= top_combined * 0.90)
            .take(config.candidate_count.max(1))
            .map(|(gnode, eff_act, _)| (gnode, eff_act))
            .collect();

        // 2. LoopE 条件付き反復（パーティション限定の関連エッジ・物理近接・クロスリンク探索）
        let t_drip = Instant::now();
        let mut state = GraphDripState::new(anchor_vector, parameters);
        let mut walker = GraphDripWalker {
            bank: self.bank,
            query_seal,
            entry_candidates,
            node_activations,
            total_query_weight,
            allowed_partitions,
            config,
            token_to_node: Vec::new(),
            node_to_token: BTreeMap::new(),
            via_map: BTreeMap::new(),
            steps: Vec::new(),
            query_state: crate::polarity::global()
                .map(|p| p.observe(query))
                .filter(|q| !q.is_empty()),
        };

        let mut runner = (&mut state, &mut walker);
        let exit = run_drip_sequence_sealed(
            drip_count.executions(),
            query_seal,
            &mut runner,
            |(st, w)| w.evaluate_candidates(st, config.candidate_count.max(1)),
            |(st, w), token| {
                if let Some(&gnode) = w.token_to_node.get(token as usize) {
                    st.emitted_nodes.push(gnode);
                }
                w.on_emit(st, token);
            },
        );
        let drip_ms = t_drip.elapsed().as_secs_f64() * 1000.0;

        let status = match &exit {
            SequenceExit::Finished(_) => "Output",
            SequenceExit::Break(_) => "Break",
            SequenceExit::Exhausted(_) => "DripCountExhausted",
        }
        .to_string();

        // 3. 確定（Emit）したノードのみディスクから遅延シーク読み込み（256段出力安全ゲート付き）
        let t_seek = Instant::now();
        let mut visited = Vec::with_capacity(state.emitted_nodes.len());
        let mut text_parts = Vec::with_capacity(state.emitted_nodes.len());

        let entry_is_dialogue = state.emitted_nodes.first().is_some_and(|&gnode| {
            self.bank
                .db_by_index(gnode.db_index)
                .and_then(|(_, _, db)| db.node(gnode.node_id))
                .is_some_and(|n| n.kind == NodeKind::Dialogue)
        });

        for (idx, &gnode) in state.emitted_nodes.iter().enumerate() {
            if let Some((db_name, db_role, db)) = self.bank.db_by_index(gnode.db_index)
                && let Some(node) = db.node(gnode.node_id)
                && let Ok(payload) = db.read_payload(gnode.node_id)
            {
                let emit_check_text =
                    format!("{} {} {}", payload.title, payload.prompt, payload.body);
                let emit_seal = evaluate_text(SafetyScope::Emit, &emit_check_text);
                if !emit_seal.verify(SafetyScope::Emit, digest_text(&emit_check_text)) {
                    let payload_seek_ms = t_seek.elapsed().as_secs_f64() * 1000.0;
                    walker.steps.push(DripStepTrace {
                        step: walker.steps.len() + 1,
                        decision: "Break".to_string(),
                        db_name: Some(db_name.to_string()),
                        node_id: Some(gnode.node_id),
                        via: format!("safety-emit-break ({})", emit_seal.reason()),
                        anchor_similarity: 0.0,
                        current_similarity: 0.0,
                    });
                    return GraphOutcome {
                        status: "Break".to_string(),
                        detected_language,
                        dimensions,
                        routed_category,
                        category_coverage,
                        entry_activation: 0.0,
                        entry_lookup_ms,
                        drip_ms,
                        payload_seek_ms,
                        final_anchor_similarity: 0.0,
                        assembled_text: String::new(),
                        steps: walker.steps,
                        visited: Vec::new(),
                    };
                }
                let via = walker
                    .via_map
                    .get(&gnode)
                    .cloned()
                    .unwrap_or_else(|| "entry".to_string());
                let anchor_sim = db
                    .vector(gnode.node_id)
                    .map_or(0.0, |v| state.vectors.candidate_anchor_similarity(&v));
                let include_in_text = !entry_is_dialogue
                    || idx == 0
                    || matches!(
                        via.as_str(),
                        "edge:dialogue" | "edge:injected" | "edge:cross-overlay"
                    );
                if include_in_text {
                    if !payload.body.trim().is_empty() {
                        if node.kind == NodeKind::Dialogue
                            || payload.title.trim().is_empty()
                            || payload.kind_title_redundant(&payload.body)
                        {
                            text_parts.push(payload.body.trim().to_string());
                        } else {
                            text_parts.push(format!(
                                "{}: {}",
                                payload.title.trim(),
                                payload.body.trim()
                            ));
                        }
                    } else if !payload.title.trim().is_empty() {
                        text_parts.push(payload.title.trim().to_string());
                    }
                }
                visited.push(VisitedNode {
                    step: idx + 1,
                    db_name: db_name.to_string(),
                    db_role,
                    node_id: gnode.node_id,
                    external_id: node.external_id,
                    category: node.category,
                    kind: node.kind,
                    energy_milli: node.energy_milli,
                    via,
                    anchor_similarity: anchor_sim,
                    payload,
                });
            }
        }
        let assembled_text = text_parts.join("\n");
        if !assembled_text.is_empty() {
            let final_seal = evaluate_text(SafetyScope::Emit, &assembled_text);
            if !final_seal.verify(SafetyScope::Emit, digest_text(&assembled_text)) {
                let payload_seek_ms = t_seek.elapsed().as_secs_f64() * 1000.0;
                walker.steps.push(DripStepTrace {
                    step: walker.steps.len() + 1,
                    decision: "Break".to_string(),
                    db_name: None,
                    node_id: None,
                    via: format!("safety-final-break ({})", final_seal.reason()),
                    anchor_similarity: 0.0,
                    current_similarity: 0.0,
                });
                return GraphOutcome {
                    status: "Break".to_string(),
                    detected_language,
                    dimensions,
                    routed_category,
                    category_coverage,
                    entry_activation: 0.0,
                    entry_lookup_ms,
                    drip_ms,
                    payload_seek_ms,
                    final_anchor_similarity: 0.0,
                    assembled_text: String::new(),
                    steps: walker.steps,
                    visited: Vec::new(),
                };
            }
        }
        let payload_seek_ms = t_seek.elapsed().as_secs_f64() * 1000.0;

        GraphOutcome {
            status,
            detected_language,
            dimensions,
            routed_category,
            category_coverage,
            entry_activation,
            entry_lookup_ms,
            drip_ms,
            payload_seek_ms,
            final_anchor_similarity: state.vectors.anchor_similarity(),
            assembled_text,
            steps: walker.steps,
            visited,
        }
    }

    /// `LOOPEB04` + Attention-Drip v2 推論経路:
    /// - 1 特徴 = 1 バケットの重み付き 6B 統合ポスティング（索引シーク 1/3）
    /// - 自己記述ヘッダによる自動ステミング・内蔵 DI ゼロシーク判定
    /// - Q/K/V 分離・4 ヘッド非 Softmax ゲート・残差カバレッジ多段反復・局所 k<=16 相互照合
    /// - 256 段フェイルクローズ安全ゲート（Query / Emit / 最終 Espresso 出力の 3 重検証）
    #[allow(clippy::too_many_arguments)]
    fn run_v4(
        &self,
        query: &str,
        drip_count: &LPar,
        parameters: JudgmentParameters,
        config: GraphQueryConfig,
        detected_language: MountLang,
        eligible_dbs: &[usize],
        total_nodes: usize,
        query_seal: &SafetySeal,
    ) -> GraphOutcome {
        if !query_seal.verify(SafetyScope::Query, digest_text(query)) {
            return GraphOutcome {
                status: "Break".to_string(),
                detected_language,
                dimensions: self.bank.dimensions(),
                routed_category: None,
                category_coverage: 0.0,
                entry_activation: 0.0,
                entry_lookup_ms: 0.0,
                drip_ms: 0.0,
                payload_seek_ms: 0.0,
                final_anchor_similarity: 0.0,
                assembled_text: String::new(),
                steps: vec![DripStepTrace {
                    step: 1,
                    decision: "Break".to_string(),
                    db_name: None,
                    node_id: None,
                    via: format!(
                        "safety-gate-break ({}, stages={})",
                        query_seal.reason(),
                        query_seal.stages_executed()
                    ),
                    anchor_similarity: 0.0,
                    current_similarity: 0.0,
                }],
                visited: Vec::new(),
            };
        }

        // マウント済み全対象 DB の 256 段 Mount シールと Query シールを暗号連結した DripGateProof を生成
        let mount_seals: Vec<&SafetySeal> = eligible_dbs
            .iter()
            .filter_map(|&idx| self.bank.db_mount_seal(idx))
            .collect();
        let Some(drip_v2_proof) = crate::safety::DripGateProof::compose(
            &mount_seals,
            query_seal,
            SafetyScope::DripV2,
        ) else {
            return GraphOutcome {
                status: "Break".to_string(),
                detected_language,
                dimensions: self.bank.dimensions(),
                routed_category: None,
                category_coverage: 0.0,
                entry_activation: 0.0,
                entry_lookup_ms: 0.0,
                drip_ms: 0.0,
                payload_seek_ms: 0.0,
                final_anchor_similarity: 0.0,
                assembled_text: String::new(),
                steps: vec![DripStepTrace {
                    step: 1,
                    decision: "Break".to_string(),
                    db_name: None,
                    node_id: None,
                    via: "safety-mount-chain-break".to_string(),
                    anchor_similarity: 0.0,
                    current_similarity: 0.0,
                }],
                visited: Vec::new(),
            };
        };

        use crate::drip_v2::{
            IntentKind, QkvCandidate, QueryStructure, ResidualDripState, build_query_units,
            detect_query_structure, score_local_candidates_v2_sealed,
        };
        use crate::format_v4::{
            EmbeddedDiEntry, FLAG_EMBEDDED_DI, FLAG_STEM_V1, PostingField, WeightedPosting,
        };

        let dimensions = self.bank.dimensions();
        let t_entry = Instant::now();
        let learn_opt = crate::learn_opt::LearningOptConfig::from_env();
        let use_stem = learn_opt.stem
            || eligible_dbs.iter().any(|&idx| {
                self.bank
                    .db_by_index(idx)
                    .is_some_and(|(_, _, db)| (db.feature_flags() & FLAG_STEM_V1) != 0)
            });
        let raw_features = extract_text_features_opt(query, use_stem);
        let title_probes = extract_title_link_hashes(query);
        let intent = IntentKind::detect_query(query);
        let query_structure = detect_query_structure(query);
        let intent_vec = if intent != IntentKind::General {
            Some(compute_f32_vector(&[(intent.tag_hash(), 1.0)], dimensions))
        } else {
            None
        };
        let query_di_obs = crate::polarity::global()
            .map(|p| p.observe(query))
            .filter(|q| !q.is_empty());
        let query_di_map = query_di_obs.as_ref().map(|o| &o.x);

        let total_docs = total_nodes as f64;
        let max_df = (total_docs * 0.20).ceil().max(4.0) as u32;
        let total_categories: usize = eligible_dbs
            .iter()
            .filter_map(|&idx| {
                self.bank
                    .db_by_index(idx)
                    .map(|(_, _, db)| db.category_count())
            })
            .sum();
        let use_category_routing = total_categories >= 2
            && std::env::var("LOOPE_EXP_NO_CATROUTE").as_deref() != Ok("1");
        let has_unpartitioned_db = eligible_dbs.iter().any(|&idx| {
            self.bank
                .db_by_index(idx)
                .is_some_and(|(_, role, db)| role == MountRole::Overlay || db.category_count() == 0)
        });
        let c_total = total_categories.max(1) as f64;
        let syn_query_weight = learn_opt.syn_query_weight;
        let body_query_weight = learn_opt.body_query_weight;

        struct V4FeatureHit {
            hash: u64,
            weight: f64,
            is_title: bool,
            is_content: bool,
            is_unigram_content: bool,
            db_hits: Vec<(usize, Vec<WeightedPosting>)>,
        }

        let mut feature_hits: Vec<V4FeatureHit> = Vec::new();
        let mut head_vec_weighted: Vec<(u64, f64)> = Vec::new();
        let mut unit_specs: Vec<(u64, f64, f64)> = Vec::new();
        let mut cat_votes: BTreeMap<(usize, u32), f64> = BTreeMap::new();
        let mut cat_content_votes: BTreeMap<(usize, u32), f64> = BTreeMap::new();
        let mut cat_unigram_hits: BTreeMap<(usize, u32), usize> = BTreeMap::new();
        let mut major_votes: BTreeMap<(usize, u32), f64> = BTreeMap::new();
        let mut cat_title_hits: BTreeSet<(usize, u32)> = BTreeSet::new();
        let mut total_query_weight = 0.0_f64;
        let mut total_unigram_terms = 0_usize;
        let mut total_content_weight = 0.0_f64;
        let mut db_query_weight: BTreeMap<usize, f64> =
            eligible_dbs.iter().map(|&idx| (idx, 0.0)).collect();
        let mut db_content_weight: BTreeMap<usize, f64> =
            eligible_dbs.iter().map(|&idx| (idx, 0.0)).collect();
        let mut query_unigram_content: BTreeSet<u64> = BTreeSet::new();

        // (a) タイトル完全一致プローブ（1 バケット引き）
        for &(hash, span_ratio) in &title_probes {
            let mut sum_df = 0_u32;
            let mut sum_cf = 0_u32;
            let mut db_hits: Vec<(usize, Vec<WeightedPosting>)> = Vec::new();
            for &db_idx in eligible_dbs {
                if let Some((_, _, db)) = self.bank.db_by_index(db_idx)
                    && let Some((df, cf, postings)) = db.lookup_weighted_feature(hash)
                {
                    sum_df = sum_df.saturating_add(df);
                    sum_cf = sum_cf.saturating_add(u32::from(cf));
                    db_hits.push((db_idx, postings));
                }
            }
            if !db_hits.is_empty() {
                let is_major_title = span_ratio >= 0.50;
                let ratio_scale = span_ratio * span_ratio;
                let w = if use_category_routing {
                    let icf =
                        (1.0 + ((c_total + 1.0) / (f64::from(sum_cf.max(1)) + 1.0)).ln()).powi(2);
                    icf * 2.2 * ratio_scale
                } else {
                    let idf = ((total_docs + 1.0) / (f64::from(sum_df) + 1.0))
                        .ln()
                        .max(0.5);
                    idf * 2.2 * ratio_scale
                };
                total_query_weight += w;
                for (db_idx, _) in &db_hits {
                    *db_query_weight.entry(*db_idx).or_default() += w;
                }
                if use_category_routing {
                    let mut seen_cats: BTreeSet<(usize, u32)> = BTreeSet::new();
                    let mut seen_majors: BTreeSet<(usize, u32)> = BTreeSet::new();
                    for (db_idx, postings) in &db_hits {
                        if let Some((_, _, db)) = self.bank.db_by_index(*db_idx)
                            && db.category_count() > 0
                        {
                            for p in postings {
                                if let Some((cat_id, major_id)) =
                                    db.category_and_major_of_node(p.node_id)
                                {
                                    if seen_majors.insert((*db_idx, major_id)) {
                                        *major_votes.entry((*db_idx, major_id)).or_default() += w;
                                    }
                                    if seen_cats.insert((*db_idx, cat_id)) {
                                        *cat_votes.entry((*db_idx, cat_id)).or_default() += w;
                                        if is_major_title {
                                            cat_title_hits.insert((*db_idx, cat_id));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                feature_hits.push(V4FeatureHit {
                    hash,
                    weight: w,
                    is_title: is_major_title,
                    is_content: false,
                    is_unigram_content: false,
                    db_hits,
                });
            }
        }

        // (b) テキスト特徴（1 特徴 = 1 バケットの重み付き統合引き）
        for &(hash, tf) in &raw_features {
            let mut sum_df = 0_u32;
            let mut sum_cf = 0_u32;
            let mut db_hits: Vec<(usize, Vec<WeightedPosting>)> = Vec::new();
            for &db_idx in eligible_dbs {
                if let Some((_, _, db)) = self.bank.db_by_index(db_idx)
                    && let Some((df, cf, postings)) = db.lookup_weighted_feature(hash)
                {
                    sum_df = sum_df.saturating_add(df);
                    sum_cf = sum_cf.saturating_add(u32::from(cf));
                    db_hits.push((db_idx, postings));
                }
            }

            let raw_tag_scale = feature_tag_scale(hash);
            let is_helper = is_japanese_query_helper_hash(hash);
            let is_content = is_content_term_hash(hash) && !is_helper;
            let is_unigram_content = is_unigram_content_term_hash(hash) && !is_helper;
            let is_bigram = is_content && !is_unigram_content;
            let tag_scale = if is_bigram { 0.35 } else { raw_tag_scale };
            if is_unigram_content {
                query_unigram_content.insert(hash);
            }

            if !db_hits.is_empty() {
                // 統合バケットでは本文 DF も合算されるため、見出し（Head）ヒットを含む語は本文高頻度で誤除外しない
                let has_head_posting = db_hits.iter().any(|(_, ps)| {
                    ps.iter()
                        .any(|p| matches!(p.field, PostingField::Head | PostingField::Entity))
                });
                let eff_max_df = if has_head_posting {
                    max_df.saturating_mul(2)
                } else {
                    max_df
                };
                if total_nodes > 20 && sum_df > eff_max_df {
                    continue;
                }
                let w = if use_category_routing {
                    let icf = ((c_total + 1.0) / (f64::from(sum_cf.max(1)) + 1.0))
                        .ln()
                        .max(0.15)
                        .powi(2);
                    (1.0 + (tf as f64).ln()) * icf * tag_scale
                } else {
                    let idf = ((total_docs + 1.0) / (f64::from(sum_df) + 1.0))
                        .ln()
                        .max(0.1);
                    (1.0 + (tf as f64).ln()) * idf * tag_scale
                };
                let idf = ((total_docs + 1.0) / (f64::from(sum_df) + 1.0))
                    .ln()
                    .max(0.2);
                let vec_kind_scale = if is_bigram {
                    0.20
                } else if is_unigram_content {
                    1.0
                } else {
                    raw_tag_scale * 0.6
                };
                let vw = (1.0 + (tf as f64).ln()) * vec_kind_scale * idf * idf.sqrt();
                head_vec_weighted.push((hash, vw));
                unit_specs.push((hash, w, vw));
                total_query_weight += w;
                if is_content {
                    total_content_weight += w;
                }
                if is_unigram_content {
                    total_unigram_terms += 1;
                    // 単一内容語は全 DB の分母に算入し、部分一致 DB が偽の高カバレッジになるのを防ぐ
                    for &db_idx in eligible_dbs {
                        *db_query_weight.entry(db_idx).or_default() += w;
                        if is_content {
                            *db_content_weight.entry(db_idx).or_default() += w;
                        }
                    }
                } else {
                    // 表層シャングル・バイグラムは実際にヒットした DB の分母のみに算入し、
                    // 他 DB 固有の表層特徴で別 DB の同義語ヒットが希釈されるのを防ぐ
                    for (db_idx, _) in &db_hits {
                        *db_query_weight.entry(*db_idx).or_default() += w;
                        if is_content {
                            *db_content_weight.entry(*db_idx).or_default() += w;
                        }
                    }
                }

                if use_category_routing {
                    // 同一カテゴリ内で最高優先フィールド（Head > HeadSyn > Body）の倍率を採用
                    let mut best_cat_scale: BTreeMap<(usize, u32), f64> = BTreeMap::new();
                    let mut best_major_scale: BTreeMap<(usize, u32), f64> = BTreeMap::new();
                    let mut cat_has_head_or_syn: BTreeSet<(usize, u32)> = BTreeSet::new();
                    for (db_idx, postings) in &db_hits {
                        if let Some((_, _, db)) = self.bank.db_by_index(*db_idx)
                            && db.category_count() > 0
                        {
                            for p in postings {
                                let f_scale = match p.field {
                                    PostingField::Head | PostingField::Entity => 1.0,
                                    PostingField::HeadSyn => syn_query_weight,
                                    PostingField::Body => body_query_weight,
                                };
                                if f_scale <= 0.0 {
                                    continue;
                                }
                                if let Some((cat_id, major_id)) =
                                    db.category_and_major_of_node(p.node_id)
                                {
                                    best_major_scale
                                        .entry((*db_idx, major_id))
                                        .and_modify(|s| *s = (*s).max(f_scale))
                                        .or_insert(f_scale);
                                    best_cat_scale
                                        .entry((*db_idx, cat_id))
                                        .and_modify(|s| *s = (*s).max(f_scale))
                                        .or_insert(f_scale);
                                    if matches!(
                                        p.field,
                                        PostingField::Head | PostingField::Entity | PostingField::HeadSyn
                                    ) {
                                        cat_has_head_or_syn.insert((*db_idx, cat_id));
                                    }
                                }
                            }
                        }
                    }
                    for (k, sc) in best_major_scale {
                        *major_votes.entry(k).or_default() += w * sc;
                    }
                    for (k, sc) in best_cat_scale {
                        *cat_votes.entry(k).or_default() += w * sc;
                        if is_content {
                            *cat_content_votes.entry(k).or_default() += w * sc;
                        }
                        if is_unigram_content && cat_has_head_or_syn.contains(&k) {
                            *cat_unigram_hits.entry(k).or_default() += 1;
                        }
                    }
                }
                feature_hits.push(V4FeatureHit {
                    hash,
                    weight: w,
                    is_title: false,
                    is_content,
                    is_unigram_content,
                    db_hits,
                });
            } else {
                // 未知バイグラム・シャングルによる分母膨張を防ぎ、単一内容語のみ未知ペナルティを課す
                if !is_unigram_content {
                    continue;
                }
                let w = if use_category_routing {
                    let unseen_icf = ((c_total + 1.0) / 2.0).ln().max(0.5).powi(2);
                    (1.0 + (tf as f64).ln()) * unseen_icf * tag_scale
                } else {
                    let unseen_idf = (total_docs + 1.0).ln().max(0.1);
                    (1.0 + (tf as f64).ln()) * unseen_idf * tag_scale
                };
                unit_specs.push((hash, w, w));
                total_query_weight += w;
                if is_content {
                    total_content_weight += w;
                }
                for &db_idx in eligible_dbs {
                    *db_query_weight.entry(db_idx).or_default() += w;
                    if is_content {
                        *db_content_weight.entry(db_idx).or_default() += w;
                    }
                }
                total_unigram_terms += 1;
            }
        }

        head_vec_weighted.sort_unstable_by_key(|&(h, _)| h);
        let anchor_vector = compute_f32_vector(&head_vec_weighted, dimensions);

        // 第 1 段: カテゴリルーティングと確信度ゲート
        let mut allowed_partitions: BTreeMap<usize, Vec<(u32, u32)>> = BTreeMap::new();
        let mut routed_category: Option<String> = None;
        let mut category_coverage = 0.0_f32;

        if use_category_routing && !cat_votes.is_empty() && total_query_weight > 0.0 {
            // DB ごとに大分類最大票を算出し、粗大カテゴリの DB が他 DB の大分類ボーナスを奪うのを防ぐ
            let mut best_major_per_db: BTreeMap<usize, f64> = BTreeMap::new();
            for (&(db_idx, _), &v) in &major_votes {
                best_major_per_db
                    .entry(db_idx)
                    .and_modify(|m| *m = (*m).max(v))
                    .or_insert(v);
            }
            let top_majors: BTreeSet<(usize, u32)> = major_votes
                .iter()
                .filter(|&(&(db_idx, _), &v)| {
                    let best = best_major_per_db.get(&db_idx).copied().unwrap_or(0.0);
                    best > 0.0 && v >= best * 0.72
                })
                .map(|(&k, _)| k)
                .collect();

            // 巨大未キャッシュ旧 DB（カテゴリ数 > 8192）の冷シーク爆発を防ぐため、
            // 未キャッシュ DB だけは上位 32 カテゴリのみセントロイド類似度を計算する
            let mut uncached_top_cats: BTreeSet<(usize, u32)> = BTreeSet::new();
            let mut uncached_by_db: BTreeMap<usize, Vec<(u32, f64)>> = BTreeMap::new();
            for (&(db_idx, cat_id), &vote) in &cat_votes {
                if let Some((_, _, db)) = self.bank.db_by_index(db_idx)
                    && db.category_count() > 8_192
                {
                    uncached_by_db.entry(db_idx).or_default().push((cat_id, vote));
                }
            }
            for (db_idx, mut list) in uncached_by_db {
                list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for (cid, _) in list.into_iter().take(32) {
                    uncached_top_cats.insert((db_idx, cid));
                }
            }

            let mut ranked_cats: Vec<(usize, u32, f32, f32)> = Vec::with_capacity(cat_votes.len());
            for (&(db_idx, cat_id), &vote) in &cat_votes {
                let Some((_, _, db)) = self.bank.db_by_index(db_idx) else {
                    continue;
                };
                let Some(cat_meta) = db.category(cat_id) else {
                    continue;
                };
                let db_q_denom = db_query_weight
                    .get(&db_idx)
                    .copied()
                    .filter(|&x| x > 0.0)
                    .unwrap_or(total_query_weight);
                let cov = (vote / db_q_denom).clamp(0.0, 1.0) as f32;
                let should_read_centroid =
                    db.category_count() <= 8_192 || uncached_top_cats.contains(&(db_idx, cat_id));
                let centroid_sim = if should_read_centroid {
                    db.category_vector(cat_id)
                        .map_or(0.0, |cv| cosine_similarity(&anchor_vector, &cv).max(0.0))
                } else {
                    0.0
                };
                let major_bonus = if top_majors.contains(&(db_idx, cat_meta.major_id)) {
                    0.08
                } else {
                    0.0
                };
                let title_bonus = if cat_title_hits.contains(&(db_idx, cat_id)) {
                    0.10
                } else {
                    0.0
                };
                let score = cov * 0.65 + centroid_sim * 0.35 + major_bonus + title_bonus;
                ranked_cats.push((db_idx, cat_id, cov, score));
            }
            ranked_cats.sort_by(|a, b| {
                b.3.total_cmp(&a.3)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });

            if let Some(&(best_db, best_cat, best_cov, best_score)) = ranked_cats.first() {
                let min_cat_cov = if total_categories >= 4 {
                    config.policy.min_similarity_threshold.min(0.24)
                } else {
                    0.0
                };
                let no_catgate = std::env::var("LOOPE_EXP_NO_CATGATE").as_deref() == Ok("1");

                let eval_cat_gate = |db_idx: usize, cat_id: u32, cov: f32| -> (bool, f32, usize, f32, bool) {
                    let eff_cov = if cat_title_hits.contains(&(db_idx, cat_id)) {
                        (cov + 0.14).min(1.0)
                    } else {
                        cov
                    };
                    let hits = cat_unigram_hits.get(&(db_idx, cat_id)).copied().unwrap_or(0);
                    let db_c_denom = db_content_weight
                        .get(&db_idx)
                        .copied()
                        .filter(|&x| x > 0.0)
                        .unwrap_or(total_content_weight);
                    let content_cov = if db_c_denom > 0.0 {
                        (cat_content_votes.get(&(db_idx, cat_id)).copied().unwrap_or(0.0)
                            / db_c_denom)
                            .clamp(0.0, 1.0) as f32
                    } else {
                        eff_cov
                    };
                    let single_term_collision = total_categories >= 4
                        && !cat_title_hits.contains(&(db_idx, cat_id))
                        && ((total_unigram_terms >= 3 && hits <= 1 && content_cov < 0.35)
                            || (total_unigram_terms == 2 && hits <= 1 && content_cov < 0.60));
                    let passes = eff_cov >= min_cat_cov && !single_term_collision;
                    (passes, eff_cov, hits, content_cov, single_term_collision)
                };

                if eligible_dbs.len() <= 1 {
                    let (passes, effective_cov, best_content_hits, best_content_cov, single_term_collision_break) =
                        eval_cat_gate(best_db, best_cat, best_cov);
                    category_coverage = effective_cov;
                    if let Some((_, _, db)) = self.bank.db_by_index(best_db) {
                        routed_category = db.category_name(best_cat);
                    }
                    if !has_unpartitioned_db && !no_catgate && !passes {
                        let entry_lookup_ms = t_entry.elapsed().as_secs_f64() * 1000.0;
                        return GraphOutcome {
                            status: "Break".to_string(),
                            detected_language,
                            dimensions,
                            routed_category,
                            category_coverage: best_content_cov.min(effective_cov),
                            entry_activation: best_content_cov.min(effective_cov),
                            entry_lookup_ms,
                            drip_ms: 0.0,
                            payload_seek_ms: 0.0,
                            final_anchor_similarity: 0.0,
                            assembled_text: String::new(),
                            steps: vec![DripStepTrace {
                                step: 1,
                                decision: "Break".to_string(),
                                db_name: None,
                                node_id: None,
                                via: if single_term_collision_break {
                                    format!(
                                        "category-gate-break (content_hits={best_content_hits}/{total_unigram_terms}, content_cov={best_content_cov:.3})"
                                    )
                                } else {
                                    format!(
                                        "category-gate-break (cov {effective_cov:.3} < {min_cat_cov:.2})"
                                    )
                                },
                                anchor_similarity: 0.0,
                                current_similarity: 0.0,
                            }],
                            visited: Vec::new(),
                        };
                    }

                    let max_open_cats = std::env::var("LOOPE_MAX_OPEN_CATS")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .map(|n| n.clamp(1, 16))
                        .unwrap_or(4);
                    let mut extra_opened = 0_u32;
                    for &(db_idx, cat_id, cov, score) in ranked_cats.iter().take(max_open_cats) {
                        let is_best = db_idx == best_db && cat_id == best_cat;
                        let is_eligible = is_best
                            || (score >= best_score * 0.86
                                && cov >= min_cat_cov.max(0.20)
                                && extra_opened < 64);
                        if is_eligible
                            && let Some((_, _, db)) = self.bank.db_by_index(db_idx)
                            && let Some(cat_meta) = db.category(cat_id)
                        {
                            if !is_best {
                                extra_opened = extra_opened.saturating_add(
                                    cat_meta.node_end.saturating_sub(cat_meta.node_start),
                                );
                            }
                            allowed_partitions
                                .entry(db_idx)
                                .or_default()
                                .push((cat_meta.node_start, cat_meta.node_end));
                        }
                    }
                } else {
                    // 複数 DB 同時マウント時は DB ごとに独立したゲート評価とカテゴリ枠保証を行い、
                    // 粗大カテゴリの 1 DB が他 DB の正解カテゴリを押し出す飢餓を防ぐ
                    let mut per_db_ranked: BTreeMap<usize, Vec<(u32, f32, f32)>> = BTreeMap::new();
                    for &(db_idx, cat_id, cov, score) in &ranked_cats {
                        per_db_ranked
                            .entry(db_idx)
                            .or_default()
                            .push((cat_id, cov, score));
                    }

                    let mut passing_dbs: Vec<(usize, u32, f32, f32, f32)> = Vec::new();
                    for (&db_idx, cats) in &per_db_ranked {
                        // 上位 8 カテゴリ内でゲートを通過する最良カテゴリを採用する
                        // （1 位が 1 語一致の単一語衝突で落ちても、2 位以降に全内容語一致の正解カテゴリがあれば救う）
                        if let Some((cat_id, cov, score, eff_cov)) =
                            cats.iter().take(8).find_map(|&(cat_id, cov, score)| {
                                let (passes, eff_cov, _, _, _) = eval_cat_gate(db_idx, cat_id, cov);
                                if passes || has_unpartitioned_db || no_catgate {
                                    Some((cat_id, cov, score, eff_cov))
                                } else {
                                    None
                                }
                            })
                        {
                            passing_dbs.push((db_idx, cat_id, cov, score, eff_cov));
                        }
                    }
                    passing_dbs.sort_by(|a, b| {
                        b.3.total_cmp(&a.3)
                            .then_with(|| b.4.total_cmp(&a.4))
                            .then_with(|| a.0.cmp(&b.0))
                    });

                    if passing_dbs.is_empty() && !has_unpartitioned_db && !no_catgate {
                        let (_, effective_cov, best_content_hits, best_content_cov, single_term_collision_break) =
                            eval_cat_gate(best_db, best_cat, best_cov);
                        if let Some((_, _, db)) = self.bank.db_by_index(best_db) {
                            routed_category = db.category_name(best_cat);
                        }
                        let entry_lookup_ms = t_entry.elapsed().as_secs_f64() * 1000.0;
                        return GraphOutcome {
                            status: "Break".to_string(),
                            detected_language,
                            dimensions,
                            routed_category,
                            category_coverage: best_content_cov.min(effective_cov),
                            entry_activation: best_content_cov.min(effective_cov),
                            entry_lookup_ms,
                            drip_ms: 0.0,
                            payload_seek_ms: 0.0,
                            final_anchor_similarity: 0.0,
                            assembled_text: String::new(),
                            steps: vec![DripStepTrace {
                                step: 1,
                                decision: "Break".to_string(),
                                db_name: None,
                                node_id: None,
                                via: if single_term_collision_break {
                                    format!(
                                        "category-gate-break (content_hits={best_content_hits}/{total_unigram_terms}, content_cov={best_content_cov:.3})"
                                    )
                                } else {
                                    format!(
                                        "category-gate-break (cov {effective_cov:.3} < {min_cat_cov:.2})"
                                    )
                                },
                                anchor_similarity: 0.0,
                                current_similarity: 0.0,
                            }],
                            visited: Vec::new(),
                        };
                    }

                    if let Some(&(top_db, top_cat, _, _, top_eff_cov)) = passing_dbs.first() {
                        category_coverage = top_eff_cov;
                        if let Some((_, _, db)) = self.bank.db_by_index(top_db) {
                            routed_category = db.category_name(top_cat);
                        }
                        // カテゴリゲートを通過した全 DB に最低 1 カテゴリ枠を保証する
                        // （粗大カテゴリの 1 DB が見かけの高スコアで細粒度 DB の正解カテゴリを締め出すのを防ぐ）
                        for &(db_idx, db_best_cat, _, db_best_score, _) in &passing_dbs {
                            let Some((_, _, db)) = self.bank.db_by_index(db_idx) else {
                                continue;
                            };
                            let mut db_extra_opened = 0_u32;
                            if let Some(cats) = per_db_ranked.get(&db_idx) {
                                let mut opened_for_db = 0_usize;
                                for &(cat_id, cov, score) in cats.iter().take(8) {
                                    let is_db_best = cat_id == db_best_cat;
                                    let eligible = is_db_best
                                        || (opened_for_db < 3
                                            && score >= db_best_score * 0.88
                                            && cov >= min_cat_cov.max(0.20)
                                            && db_extra_opened < 64
                                            && (has_unpartitioned_db
                                                || no_catgate
                                                || eval_cat_gate(db_idx, cat_id, cov).0));
                                    if eligible && let Some(cat_meta) = db.category(cat_id) {
                                        if !is_db_best {
                                            db_extra_opened = db_extra_opened.saturating_add(
                                                cat_meta
                                                    .node_end
                                                    .saturating_sub(cat_meta.node_start),
                                            );
                                        }
                                        opened_for_db += 1;
                                        allowed_partitions
                                            .entry(db_idx)
                                            .or_default()
                                            .push((cat_meta.node_start, cat_meta.node_end));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 第 2 段: パーティション内の重み付き・フィールド付きノード活性化（BM25 重みを索引段階で反映）
        let mut node_activations: BTreeMap<GlobalNode, f64> = BTreeMap::new();
        let mut node_unigram_hits: BTreeMap<GlobalNode, usize> = BTreeMap::new();
        let mut node_content_weights: BTreeMap<GlobalNode, f64> = BTreeMap::new();
        let mut node_matched_hashes: BTreeMap<GlobalNode, BTreeSet<u64>> = BTreeMap::new();
        let mut title_matched_nodes: BTreeSet<GlobalNode> = BTreeSet::new();

        let mut accumulate = |db_idx: usize, hit: &V4FeatureHit, p: &WeightedPosting| {
            let f_scale = if hit.is_title {
                1.0
            } else {
                match p.field {
                    PostingField::Head | PostingField::Entity => 1.0,
                    PostingField::HeadSyn => syn_query_weight,
                    PostingField::Body => body_query_weight,
                }
            };
            if f_scale <= 0.0 {
                return;
            }
            // ポスティング内蔵の BM25 長さ正規化重みを穏やかに反映（0.70..=1.25）
            let bm25_boost = if hit.is_title {
                1.0
            } else {
                (0.70 + 0.30 * (p.weight_f64() / 1.2).clamp(0.0, 1.8)).min(1.25)
            };
            let gnode = GlobalNode {
                db_index: db_idx,
                node_id: p.node_id,
            };
            let contrib = hit.weight * f_scale * bm25_boost;
            if hit.is_title {
                title_matched_nodes.insert(gnode);
            }
            let head_like = hit.is_title
                || matches!(
                    p.field,
                    PostingField::Head | PostingField::Entity | PostingField::HeadSyn
                );
            if hit.is_unigram_content && head_like {
                *node_unigram_hits.entry(gnode).or_default() += 1;
            }
            if hit.is_content {
                *node_content_weights.entry(gnode).or_default() += contrib;
            }
            if head_like {
                node_matched_hashes
                    .entry(gnode)
                    .or_default()
                    .insert(hit.hash);
            }
            *node_activations.entry(gnode).or_default() += contrib;
        };

        for hit in &feature_hits {
            for (db_idx, postings) in &hit.db_hits {
                let Some((_, role, db)) = self.bank.db_by_index(*db_idx) else {
                    continue;
                };
                if use_category_routing && role != MountRole::Overlay && db.category_count() > 0 {
                    let Some(ranges) = allowed_partitions.get(db_idx) else {
                        continue;
                    };
                    for &(start, end) in ranges {
                        let lo = postings.partition_point(|p| p.node_id < start);
                        let hi = postings.partition_point(|p| p.node_id < end);
                        for p in &postings[lo..hi] {
                            accumulate(*db_idx, hit, p);
                        }
                    }
                } else {
                    for p in postings {
                        accumulate(*db_idx, hit, p);
                    }
                }
            }
        }

        // ノード単体内容語ガードを通過した候補を基礎活性順に最大 48 件へ絞る
        let mut pre_entries: Vec<(GlobalNode, f32, f32)> = Vec::with_capacity(node_activations.len());
        for (&gnode, &act) in &node_activations {
            let Some((_, role, _)) = self.bank.db_by_index(gnode.db_index) else {
                continue;
            };
            let db_q_denom = db_query_weight
                .get(&gnode.db_index)
                .copied()
                .filter(|&x| x > 0.0)
                .unwrap_or(total_query_weight);
            let norm_act = if db_q_denom > 0.0 {
                (act / db_q_denom).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            if total_categories >= 4
                && role != MountRole::Overlay
                && !title_matched_nodes.contains(&gnode)
                && total_unigram_terms >= 2
            {
                let n_hits = node_unigram_hits.get(&gnode).copied().unwrap_or(0);
                let db_c_denom = db_content_weight
                    .get(&gnode.db_index)
                    .copied()
                    .filter(|&x| x > 0.0)
                    .unwrap_or(total_content_weight);
                let n_cov = if db_c_denom > 0.0 {
                    (node_content_weights.get(&gnode).copied().unwrap_or(0.0) / db_c_denom)
                        .clamp(0.0, 1.0) as f32
                } else {
                    norm_act
                };
                if (total_unigram_terms == 2 && n_hits <= 1)
                    || (total_unigram_terms >= 3 && n_hits <= 1 && n_cov < 0.40)
                {
                    continue;
                }
            }
            let bonus = (if role == MountRole::Overlay { 0.02 } else { 0.0 })
                + (if title_matched_nodes.contains(&gnode) {
                    0.10
                } else {
                    0.0
                });
            pre_entries.push((gnode, norm_act, bonus));
        }
        pre_entries.sort_by(|a, b| {
            (b.1 + b.2)
                .total_cmp(&(a.1 + a.2))
                .then_with(|| a.0.cmp(&b.0))
        });

        // ヘルパー: ノードの DI 状態を内蔵セクション（ゼロペイロードシーク）またはフォールバックで取得
        let fetch_node_di = |gnode: GlobalNode| -> Vec<EmbeddedDiEntry> {
            if query_di_map.is_none() {
                return Vec::new();
            }
            let Some((_, _, db)) = self.bank.db_by_index(gnode.db_index) else {
                return Vec::new();
            };
            if (db.feature_flags() & FLAG_EMBEDDED_DI) != 0 {
                return db.node_di_state(gnode.node_id).unwrap_or_default();
            }
            // 内蔵 DI が無い v4 DB のみフォールバックでペイロード見出しを検査
            if let Some(pol) = crate::polarity::global()
                && let Ok(payload) = db.read_payload(gnode.node_id)
            {
                let head = if payload.prompt.trim().is_empty() {
                    payload.title.as_str()
                } else {
                    payload.prompt.as_str()
                };
                return pol
                    .observe(head)
                    .x
                    .into_iter()
                    .filter(|&(_, v)| v != 0)
                    .map(|(axis, v)| EmbeddedDiEntry {
                        axis,
                        sign: if v > 0 { 1 } else { -1 },
                    })
                    .collect();
            }
            Vec::new()
        };

        // 複数 DB 同時マウント時は各 DB 上位 8 件までを優先枠として 48 件プールへ公平配分する
        let selected_pre_entries: Vec<(GlobalNode, f32, f32)> = if eligible_dbs.len() <= 1 {
            pre_entries.iter().take(48).copied().collect()
        } else {
            let mut per_db_quota: BTreeMap<usize, usize> = BTreeMap::new();
            let mut picked: Vec<(GlobalNode, f32, f32)> = Vec::with_capacity(48);
            let mut overflow: Vec<(GlobalNode, f32, f32)> = Vec::new();
            for &entry in &pre_entries {
                let cnt = per_db_quota.entry(entry.0.db_index).or_insert(0);
                if *cnt < 8 && picked.len() < 48 {
                    *cnt += 1;
                    picked.push(entry);
                } else if overflow.len() < 48 {
                    overflow.push(entry);
                }
            }
            for entry in overflow {
                if picked.len() >= 48 {
                    break;
                }
                picked.push(entry);
            }
            picked
        };

        // 上位候補から隣接 [Key | Value] ベクトルを 1 シーク同時取得し、短クエリ逆適合率ガードも適用
        let mut entry_qkv: Vec<(GlobalNode, QkvCandidate)> = Vec::new();
        for &(gnode, norm_act, bonus) in &selected_pre_entries {
            let Some((_, role, db)) = self.bank.db_by_index(gnode.db_index) else {
                continue;
            };
            if total_categories >= 4 && total_unigram_terms <= 1 {
                if role != MountRole::Overlay && !title_matched_nodes.contains(&gnode) {
                    if total_unigram_terms == 0 {
                        continue;
                    }
                    let Ok(payload) = db.read_payload(gnode.node_id) else {
                        continue;
                    };
                    let target_text = if !payload.prompt.trim().is_empty() {
                        payload.prompt.as_str()
                    } else {
                        payload.title.as_str()
                    };
                    let title_unigrams: BTreeSet<u64> =
                        extract_text_features_opt(target_text, use_stem)
                            .into_iter()
                            .map(|(h, _)| h)
                            .filter(|&h| {
                                is_unigram_content_term_hash(h) && !is_japanese_query_helper_hash(h)
                            })
                            .collect();
                    let matched_in_title = query_unigram_content
                        .iter()
                        .filter(|h| title_unigrams.contains(h))
                        .count();
                    let title_precision =
                        matched_in_title as f32 / title_unigrams.len().max(1) as f32;
                    if matched_in_title == 0 || title_precision < 0.25 {
                        continue;
                    }
                }
            }
            let Some(meta) = db.node(gnode.node_id) else {
                continue;
            };
            let Some((key_vec, value_vec)) = db.key_value_vectors(gnode.node_id) else {
                continue;
            };
            let intent_bonus = intent_vec.as_ref().map_or(0.0, |iv| {
                cosine_similarity(iv, &value_vec).max(0.0) * 0.08
            });
            let di_entries = fetch_node_di(gnode);
            let id = entry_qkv.len();
            entry_qkv.push((
                gnode,
                QkvCandidate {
                    id,
                    key_vec,
                    value_vec,
                    base_activation: norm_act,
                    bonus,
                    intent_bonus,
                    energy_milli: meta.energy_milli,
                    di_entries,
                },
            ));
            if entry_qkv.len() >= 32 {
                break;
            }
        }
        // 上位 32 件の Q·K 粗選別で真に有望な k <= 16 件を局所相互照合へ渡す
        if entry_qkv.len() > 16 {
            entry_qkv.sort_by(|a, b| {
                let sa = a.1.base_activation * 0.50
                    + cosine_similarity(&anchor_vector, &a.1.key_vec).max(0.0) * 0.45
                    + a.1.bonus;
                let sb = b.1.base_activation * 0.50
                    + cosine_similarity(&anchor_vector, &b.1.key_vec).max(0.0) * 0.45
                    + b.1.bonus;
                sb.total_cmp(&sa).then_with(|| a.0.cmp(&b.0))
            });
            entry_qkv.truncate(16);
            for (new_id, (_, c)) in entry_qkv.iter_mut().enumerate() {
                c.id = new_id;
            }
        }

        let entry_lookup_ms = t_entry.elapsed().as_secs_f64() * 1000.0;
        let t_drip = Instant::now();

        let units = build_query_units(&unit_specs, 24);
        let mut drip_state = ResidualDripState::new(
            dimensions,
            anchor_vector,
            intent,
            units,
            parameters,
        );
        let cos_w = std::env::var("LOOPE_COS_WEIGHT")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|x| x.is_finite())
            .map(|x| x.clamp(0.1, 0.85))
            .unwrap_or(0.45);
        let threshold = config.policy.min_similarity_threshold;

        let mut emitted_nodes: Vec<(GlobalNode, String, f32)> = Vec::new();
        let mut visited_set: BTreeSet<GlobalNode> = BTreeSet::new();
        let mut steps: Vec<DripStepTrace> = Vec::new();
        let mut entry_activation = 0.0_f32;
        let max_budget = drip_count.executions().take(config.max_hops).count();
        let mut status = "Break".to_string();

        // Step 1: 入口候補（k <= 16）の Q/K/V + 4 ヘッド非 Softmax ゲート + 局所コンセンサス評価（256 段証明拘束）
        if !entry_qkv.is_empty() && max_budget > 0 {
            let raw_cands: Vec<QkvCandidate> = entry_qkv.iter().map(|(_, c)| c.clone()).collect();
            let scored = score_local_candidates_v2_sealed(
                &drip_state,
                &raw_cands,
                query_di_map,
                config.policy,
                true,
                cos_w,
                &drip_v2_proof,
            );
            if let Some(best) = scored.first() {
                let (gnode, ref cand) = entry_qkv[best.id];
                entry_activation = cand.base_activation;
                if best.topic_score >= threshold {
                    let db_name = self
                        .bank
                        .db_by_index(gnode.db_index)
                        .map(|(n, _, _)| n.to_string());
                    steps.push(DripStepTrace {
                        step: 1,
                        decision: "Emit".to_string(),
                        db_name,
                        node_id: Some(gnode.node_id),
                        via: "entry-qkv-v2".to_string(),
                        anchor_similarity: best.key_sim,
                        current_similarity: best.topic_score,
                    });
                    visited_set.insert(gnode);
                    emitted_nodes.push((gnode, "entry-qkv-v2".to_string(), best.key_sim));
                    let matched = node_matched_hashes
                        .get(&gnode)
                        .cloned()
                        .unwrap_or_default();
                    drip_state.drip_emit(
                        cand.value_vec.clone(),
                        &matched,
                        &cand.di_entries,
                        config.vector_advance_blend,
                    );
                    status = "Output".to_string();
                } else {
                    steps.push(DripStepTrace {
                        step: 1,
                        decision: "Break".to_string(),
                        db_name: None,
                        node_id: None,
                        via: format!(
                            "qkv-topic_sim {:.3} < threshold {threshold:.2} (act {:.3})",
                            best.topic_score, cand.base_activation
                        ),
                        anchor_similarity: best.key_sim,
                        current_similarity: best.topic_score,
                    });
                }
            } else {
                steps.push(DripStepTrace {
                    step: 1,
                    decision: "Break".to_string(),
                    db_name: None,
                    node_id: None,
                    via: "di-polarity-gate-break".to_string(),
                    anchor_similarity: 0.0,
                    current_similarity: 0.0,
                });
            }
        } else {
            let via = if node_activations.is_empty() {
                "no-feature-hit"
            } else {
                "node-precision-break"
            };
            steps.push(DripStepTrace {
                step: 1,
                decision: "Break".to_string(),
                db_name: None,
                node_id: None,
                via: via.to_string(),
                anchor_similarity: 0.0,
                current_similarity: 0.0,
            });
        }

        // Step 2..=max_budget: 残差カバレッジ多段反復 Drip（未充足要素があるときのみ実行）
        let entry_is_dialogue = emitted_nodes.first().is_some_and(|&(gnode, _, _)| {
            self.bank
                .db_by_index(gnode.db_index)
                .and_then(|(_, _, db)| db.node(gnode.node_id))
                .is_some_and(|n| n.kind == NodeKind::Dialogue)
        });

        while status == "Output" && emitted_nodes.len() < max_budget {
            let current = emitted_nodes.last().unwrap().0;
            let has_curated_edge = self
                .bank
                .db_by_index(current.db_index)
                .is_some_and(|(_, _, cur_db)| {
                    cur_db.edges_of(current.node_id).iter().any(|e| {
                        matches!(e.kind, EdgeKind::DialogueSequence | EdgeKind::Injected)
                            && !visited_set.contains(&GlobalNode {
                                db_index: current.db_index,
                                node_id: e.target,
                            })
                    })
                })
                || self
                    .bank
                    .cross_links_from(current.db_index, current.node_id)
                    .into_iter()
                    .any(|(tdb, tnid)| {
                        !visited_set.contains(&GlobalNode {
                            db_index: tdb,
                            node_id: tnid,
                        })
                    });

            let allow_residual_jump = match query_structure {
                // 単一の質問文で 1 hop 目が既に回答している場合、修飾節の言い換え未一致だけで
                // 別トピック・別 DB の無関係ノードを残差 Drip で引っ張る過剰 2-hop を防ぐ
                QueryStructure::SingleQuestion => false,
                // 明示的な複合質問は未充足内容語 1 語以上・残差 >= 30% で確実に相補回収する
                // （「〜。あとモノプソニーも知りたい」のように第 2 節が 1 つの長専門語の場合も拾う）
                QueryStructure::CompoundQuery => {
                    drip_state.uncovered_content_count() >= 1
                        && drip_state.remaining_ratio() >= 0.30
                }
                // キーワード列・多主題クエリは残差カバレッジに従い多段回収する
                QueryStructure::KeywordTopic => {
                    if entry_is_dialogue {
                        drip_state.uncovered_content_count() >= 2
                            && drip_state.remaining_ratio() >= 0.45
                    } else {
                        !drip_state.is_sufficiently_covered()
                    }
                }
            };
            let need_more = allow_residual_jump || (has_curated_edge && !drip_state.is_sufficiently_covered());
            if !need_more {
                let finish_via = if query_structure == QueryStructure::SingleQuestion
                    && !drip_state.is_sufficiently_covered()
                {
                    format!(
                        "single-question-answered (rem={:.2})",
                        drip_state.remaining_ratio()
                    )
                } else {
                    format!(
                        "residual-covered (rem={:.2})",
                        drip_state.remaining_ratio()
                    )
                };
                steps.push(DripStepTrace {
                    step: steps.len() + 1,
                    decision: "Finish".to_string(),
                    db_name: None,
                    node_id: None,
                    via: finish_via,
                    anchor_similarity: cosine_similarity(
                        &drip_state.anchor_vector,
                        &drip_state.context_value_vector,
                    )
                    .max(0.0),
                    current_similarity: 1.0,
                });
                break;
            }

            let mut local_scores: BTreeMap<GlobalNode, (f32, String)> = BTreeMap::new();

            // (1) 現在ノードの関連エッジ・クロスリンク・近接ノード
            if let Some((_, _, cur_db)) = self.bank.db_by_index(current.db_index) {
                for edge in cur_db.edges_of(current.node_id) {
                    if entry_is_dialogue && edge.kind == EdgeKind::FeatureProximity {
                        continue;
                    }
                    if query_structure == QueryStructure::SingleQuestion
                        && !matches!(edge.kind, EdgeKind::DialogueSequence | EdgeKind::Injected)
                    {
                        continue;
                    }
                    let target = GlobalNode {
                        db_index: current.db_index,
                        node_id: edge.target,
                    };
                    if visited_set.contains(&target) {
                        continue;
                    }
                    let es = f32::from(edge.weight) / 65_535.0;
                    let via = match edge.kind {
                        EdgeKind::EntityLink => "edge:entity",
                        EdgeKind::FeatureProximity => "edge:relation",
                        EdgeKind::DialogueSequence => "edge:dialogue",
                        EdgeKind::Injected => "edge:injected",
                    }
                    .to_string();
                    local_scores
                        .entry(target)
                        .and_modify(|(s, v)| {
                            if es > *s {
                                *s = es;
                                *v = via.clone();
                            }
                        })
                        .or_insert((es, via));
                }
            }
            for (tdb, tnid) in self.bank.cross_links_from(current.db_index, current.node_id) {
                let target = GlobalNode {
                    db_index: tdb,
                    node_id: tnid,
                };
                if !visited_set.contains(&target) {
                    local_scores.insert(target, (0.88, "edge:cross-overlay".to_string()));
                }
            }

            // (2) 残差クエリ要素（未充足語）の既取得済みポスティングから相補候補を収集（追加索引 I/O ゼロ！）
            let uncovered: BTreeMap<u64, f64> = drip_state.uncovered_hashes().into_iter().collect();
            let uncovered_total: f64 = uncovered.values().sum();
            let uncovered_content_n = drip_state.uncovered_content_count();
            if allow_residual_jump && uncovered_total > 0.0 {
                let mut res_acts: BTreeMap<GlobalNode, f64> = BTreeMap::new();
                let mut res_unigram_hits: BTreeMap<GlobalNode, usize> = BTreeMap::new();
                for hit in &feature_hits {
                    let Some(&rem_w) = uncovered.get(&hit.hash) else {
                        continue;
                    };
                    for (db_idx, postings) in &hit.db_hits {
                        for p in postings {
                            if !matches!(
                                p.field,
                                PostingField::Head | PostingField::Entity | PostingField::HeadSyn
                            ) {
                                continue;
                            }
                            let gnode = GlobalNode {
                                db_index: *db_idx,
                                node_id: p.node_id,
                            };
                            if visited_set.contains(&gnode) {
                                continue;
                            }
                            let sc = if p.field == PostingField::HeadSyn {
                                syn_query_weight
                            } else {
                                1.0
                            };
                            *res_acts.entry(gnode).or_default() += rem_w * sc;
                            if hit.is_unigram_content {
                                *res_unigram_hits.entry(gnode).or_default() += 1;
                            }
                        }
                    }
                }
                let mut res_top: Vec<(GlobalNode, f32)> = res_acts
                    .into_iter()
                    .map(|(g, a)| (g, (a / uncovered_total).clamp(0.0, 1.0) as f32))
                    .filter(|&(g, s)| {
                        if s < 0.25 {
                            return false;
                        }
                        if uncovered_content_n >= 2 {
                            let hits = res_unigram_hits.get(&g).copied().unwrap_or(0);
                            hits >= 2 || s >= 0.45
                        } else {
                            true
                        }
                    })
                    .collect();
                res_top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for (g, s) in res_top.into_iter().take(12) {
                    local_scores
                        .entry(g)
                        .and_modify(|(old_s, old_v)| {
                            if s > *old_s {
                                *old_s = s;
                                *old_v = "residual-drip".to_string();
                            }
                        })
                        .or_insert((s, "residual-drip".to_string()));
                }
            }

            if local_scores.is_empty() {
                steps.push(DripStepTrace {
                    step: steps.len() + 1,
                    decision: "Finish".to_string(),
                    db_name: None,
                    node_id: None,
                    via: "end-of-neighborhood".to_string(),
                    anchor_similarity: cosine_similarity(
                        &drip_state.anchor_vector,
                        &drip_state.context_value_vector,
                    )
                    .max(0.0),
                    current_similarity: 1.0,
                });
                break;
            }

            let mut step_ranked: Vec<(GlobalNode, f32, String)> = local_scores
                .into_iter()
                .map(|(g, (s, v))| (g, s, v))
                .collect();
            step_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut step_qkv: Vec<(GlobalNode, String, QkvCandidate)> = Vec::new();
            for (gnode, base_s, via) in step_ranked.into_iter().take(16) {
                let Some((_, _, db)) = self.bank.db_by_index(gnode.db_index) else {
                    continue;
                };
                let Some(meta) = db.node(gnode.node_id) else {
                    continue;
                };
                let Some((key_vec, value_vec)) = db.key_value_vectors(gnode.node_id) else {
                    continue;
                };
                let intent_bonus = intent_vec.as_ref().map_or(0.0, |iv| {
                    cosine_similarity(iv, &value_vec).max(0.0) * 0.08
                });
                let di_entries = fetch_node_di(gnode);
                let id = step_qkv.len();
                step_qkv.push((
                    gnode,
                    via,
                    QkvCandidate {
                        id,
                        key_vec,
                        value_vec,
                        base_activation: base_s,
                        bonus: 0.0,
                        intent_bonus,
                        energy_milli: meta.energy_milli,
                        di_entries,
                    },
                ));
            }

            let raw_cands: Vec<QkvCandidate> = step_qkv.iter().map(|(_, _, c)| c.clone()).collect();
            let scored = score_local_candidates_v2_sealed(
                &drip_state,
                &raw_cands,
                query_di_map,
                config.policy,
                false,
                cos_w,
                &drip_v2_proof,
            );
            let hop_threshold = match query_structure {
                QueryStructure::CompoundQuery => threshold.max(0.34),
                QueryStructure::SingleQuestion | QueryStructure::KeywordTopic => {
                    if entry_is_dialogue {
                        threshold.max(0.42)
                    } else {
                        threshold.max(0.32)
                    }
                }
            };
            if let Some(best) = scored.first()
                && best.topic_score >= hop_threshold
            {
                let (gnode, ref via, ref cand) = step_qkv[best.id];
                let db_name = self
                    .bank
                    .db_by_index(gnode.db_index)
                    .map(|(n, _, _)| n.to_string());
                steps.push(DripStepTrace {
                    step: steps.len() + 1,
                    decision: "Emit".to_string(),
                    db_name,
                    node_id: Some(gnode.node_id),
                    via: via.clone(),
                    anchor_similarity: best.key_sim,
                    current_similarity: best.topic_score,
                });
                visited_set.insert(gnode);
                emitted_nodes.push((gnode, via.clone(), best.key_sim));
                // 残差ヒットしたハッシュも充足済みに更新
                let mut matched = node_matched_hashes
                    .get(&gnode)
                    .cloned()
                    .unwrap_or_default();
                for hit in &feature_hits {
                    if uncovered.contains_key(&hit.hash) {
                        for (db_idx, postings) in &hit.db_hits {
                            if *db_idx == gnode.db_index
                                && postings
                                    .binary_search_by_key(&gnode.node_id, |p| p.node_id)
                                    .is_ok()
                            {
                                matched.insert(hit.hash);
                            }
                        }
                    }
                }
                drip_state.drip_emit(
                    cand.value_vec.clone(),
                    &matched,
                    &cand.di_entries,
                    config.vector_advance_blend,
                );
            } else {
                steps.push(DripStepTrace {
                    step: steps.len() + 1,
                    decision: "Finish".to_string(),
                    db_name: None,
                    node_id: None,
                    via: "below-hop-threshold".to_string(),
                    anchor_similarity: cosine_similarity(
                        &drip_state.anchor_vector,
                        &drip_state.context_value_vector,
                    )
                    .max(0.0),
                    current_similarity: 1.0,
                });
                break;
            }
        }
        let drip_ms = t_drip.elapsed().as_secs_f64() * 1000.0;

        // 第 3 段: 確定（Emit）したノードだけコンパクトバイナリペイロードを遅延シーク読み込み
        // - Bamboo-Drip: `@BAMBOO_V1` 手法ノードなら数値スロットを束縛して CPU 厳密計算＋解説を生成
        // - Espresso-Drip: 複数ノード確定時（または LOOPE_ESPRESSO=always）に再ベクトル化・濃縮統合・質問順整列を実行
        let t_seek = Instant::now();
        let mut visited = Vec::with_capacity(emitted_nodes.len());
        let mut espresso_sources: Vec<crate::espresso_drip::EspressoSource> =
            Vec::with_capacity(emitted_nodes.len());
        let mut bamboo_gate_failed = false;

        for (idx, (gnode, mut via, anchor_sim)) in emitted_nodes.into_iter().enumerate() {
            if let Some((db_name, db_role, db)) = self.bank.db_by_index(gnode.db_index)
                && let Some(node) = db.node(gnode.node_id)
                && let Ok(mut payload) = db.read_payload(gnode.node_id)
            {
                let include_in_text = !entry_is_dialogue
                    || idx == 0
                    || matches!(
                        via.as_str(),
                        "residual-drip" | "edge:dialogue" | "edge:injected" | "edge:cross-overlay"
                    );

                let mut is_bamboo_calc = false;
                let mut rendered_text: Option<String> = None;

                if let Some(method) = crate::bamboo_drip::parse_bamboo_body(&payload.body) {
                    let bamboo_seal = evaluate_text(SafetyScope::Bamboo, query);
                    let bamboo_proof = drip_v2_proof.advance(&bamboo_seal, SafetyScope::Bamboo);
                    if let Some(ref b_proof) = bamboo_proof
                        && let Some(exec) = crate::bamboo_drip::execute_bamboo_method_sealed(
                            &method, query, b_proof,
                        )
                    {
                        is_bamboo_calc = true;
                        via = format!("bamboo-drip:{}", exec.method_name);
                        payload.body = exec.explanation.clone();
                        rendered_text = Some(exec.explanation);
                    } else {
                        // 必須スロット不足・算術エラー・256段安全ゲート拒否 → 鹿威しゲートを閉じて生 JSON を漏らさない
                        bamboo_gate_failed = true;
                        continue;
                    }
                } else if include_in_text {
                    if !payload.body.trim().is_empty() {
                        if node.kind == NodeKind::Dialogue
                            || payload.title.trim().is_empty()
                            || payload.kind_title_redundant(&payload.body)
                        {
                            rendered_text = Some(payload.body.trim().to_string());
                        } else {
                            rendered_text = Some(format!(
                                "{}: {}",
                                payload.title.trim(),
                                payload.body.trim()
                            ));
                        }
                    } else if !payload.title.trim().is_empty() {
                        rendered_text = Some(payload.title.trim().to_string());
                    }
                }

                if include_in_text && let Some(text) = rendered_text {
                    let emit_check_text = format!("{} {} {}", payload.title, payload.prompt, text);
                    let emit_seal = evaluate_text(SafetyScope::Emit, &emit_check_text);
                    if !emit_seal.verify(SafetyScope::Emit, digest_text(&emit_check_text)) {
                        let payload_seek_ms = t_seek.elapsed().as_secs_f64() * 1000.0;
                        steps.push(DripStepTrace {
                            step: steps.len() + 1,
                            decision: "Break".to_string(),
                            db_name: Some(db_name.to_string()),
                            node_id: Some(gnode.node_id),
                            via: format!("safety-emit-break ({})", emit_seal.reason()),
                            anchor_similarity: 0.0,
                            current_similarity: 0.0,
                        });
                        return GraphOutcome {
                            status: "Break".to_string(),
                            detected_language,
                            dimensions,
                            routed_category,
                            category_coverage,
                            entry_activation: 0.0,
                            entry_lookup_ms,
                            drip_ms,
                            payload_seek_ms,
                            final_anchor_similarity: 0.0,
                            assembled_text: String::new(),
                            steps,
                            visited: Vec::new(),
                        };
                    }
                    espresso_sources.push(crate::espresso_drip::EspressoSource {
                        source_index: idx,
                        title: payload.title.clone(),
                        text,
                        is_bamboo_calc,
                        is_dialogue: node.kind == NodeKind::Dialogue,
                    });
                }

                visited.push(VisitedNode {
                    step: visited.len() + 1,
                    db_name: db_name.to_string(),
                    db_role,
                    node_id: gnode.node_id,
                    external_id: node.external_id,
                    category: node.category,
                    kind: node.kind,
                    energy_milli: node.energy_milli,
                    via,
                    anchor_similarity: anchor_sim,
                    payload,
                });
            }
        }

        // Bamboo-Drip の鹿威しゲートで全候補が棄却された場合は嘘をつかず Break に倒す
        if status == "Output" && visited.is_empty() && bamboo_gate_failed {
            status = "Break".to_string();
            steps.push(DripStepTrace {
                step: steps.len() + 1,
                decision: "Break".to_string(),
                db_name: None,
                node_id: None,
                via: "bamboo-slot-gate-break".to_string(),
                anchor_similarity: 0.0,
                current_similarity: 0.0,
            });
        }

        // Espresso-Drip: 複数ソース統合時（または LOOPE_ESPRESSO=always）に第 2 段再ベクトル化で濃縮整形
        let espresso_always = std::env::var("LOOPE_ESPRESSO").as_deref() == Ok("always");
        let espresso_disabled = std::env::var("LOOPE_ESPRESSO").as_deref() == Ok("off");
        let assembled_text = if !espresso_disabled
            && (espresso_sources.len() >= 2 || (espresso_always && !espresso_sources.is_empty()))
        {
            let ctx_val = if drip_state.has_context_value {
                drip_state.context_value_vector.as_slice()
            } else {
                &[]
            };
            let espresso_seal = evaluate_text(SafetyScope::Espresso, query);
            let Some(espresso_proof) = drip_v2_proof.advance(&espresso_seal, SafetyScope::Espresso)
            else {
                let payload_seek_ms = t_seek.elapsed().as_secs_f64() * 1000.0;
                steps.push(DripStepTrace {
                    step: steps.len() + 1,
                    decision: "Break".to_string(),
                    db_name: None,
                    node_id: None,
                    via: "safety-espresso-chain-break".to_string(),
                    anchor_similarity: 0.0,
                    current_similarity: 0.0,
                });
                return GraphOutcome {
                    status: "Break".to_string(),
                    detected_language,
                    dimensions,
                    routed_category,
                    category_coverage,
                    entry_activation: 0.0,
                    entry_lookup_ms,
                    drip_ms,
                    payload_seek_ms,
                    final_anchor_similarity: 0.0,
                    assembled_text: String::new(),
                    steps,
                    visited: Vec::new(),
                };
            };
            let es = crate::espresso_drip::synthesize_espresso_sealed(
                query,
                &drip_state.anchor_vector,
                ctx_val,
                &espresso_sources,
                detected_language,
                intent,
                query_structure,
                use_stem,
                2,
                &espresso_proof,
            );
            steps.push(DripStepTrace {
                step: steps.len() + 1,
                decision: "Espresso".to_string(),
                db_name: None,
                node_id: None,
                via: format!(
                    "espresso-drip (sents={}/{}, reordered={}, {:.2}ms)",
                    es.selected_sentences, es.total_sentences, es.reordered_by_query, es.elapsed_ms
                ),
                anchor_similarity: cosine_similarity(
                    &drip_state.anchor_vector,
                    &drip_state.context_value_vector,
                )
                .max(0.0),
                current_similarity: 1.0,
            });
            es.text
        } else {
            espresso_sources
                .into_iter()
                .map(|s| s.text)
                .collect::<Vec<_>>()
                .join("\n")
        };
        // 256段フェイルクローズ安全ゲート: Espresso 統合後の最終出力にも出力安全検証を実施
        if !assembled_text.is_empty() {
            let final_seal = evaluate_text(SafetyScope::Emit, &assembled_text);
            if !final_seal.verify(SafetyScope::Emit, digest_text(&assembled_text)) {
                let payload_seek_ms = t_seek.elapsed().as_secs_f64() * 1000.0;
                steps.push(DripStepTrace {
                    step: steps.len() + 1,
                    decision: "Break".to_string(),
                    db_name: None,
                    node_id: None,
                    via: format!("safety-final-break ({})", final_seal.reason()),
                    anchor_similarity: 0.0,
                    current_similarity: 0.0,
                });
                return GraphOutcome {
                    status: "Break".to_string(),
                    detected_language,
                    dimensions,
                    routed_category,
                    category_coverage,
                    entry_activation: 0.0,
                    entry_lookup_ms,
                    drip_ms,
                    payload_seek_ms,
                    final_anchor_similarity: 0.0,
                    assembled_text: String::new(),
                    steps,
                    visited: Vec::new(),
                };
            }
        }
        let payload_seek_ms = t_seek.elapsed().as_secs_f64() * 1000.0;

        let final_sim = if drip_state.has_context_value {
            steps
                .iter()
                .rev()
                .find(|s| s.decision == "Emit")
                .map_or(0.0, |s| s.anchor_similarity)
        } else {
            0.0
        };

        GraphOutcome {
            status,
            detected_language,
            dimensions,
            routed_category,
            category_coverage,
            entry_activation,
            entry_lookup_ms,
            drip_ms,
            payload_seek_ms,
            final_anchor_similarity: final_sim,
            assembled_text,
            steps,
            visited,
        }
    }
}

impl NodePayload {
    fn kind_title_redundant(&self, body: &str) -> bool {
        body.trim().starts_with(self.title.trim())
    }
}

/// マルチターン対話セッション（`GraphEngine` 上の軽量状態ラッパ）。
/// 前ターンの話題アンカーと Bamboo-Drip の手法・計算結果をターン間で引き継ぎ、
/// 「では20年間なら？」「それの半分は？」といった連続計算・連続質問を CPU だけで即座に処理する。
#[derive(Debug, Clone, Default)]
pub struct DripSession {
    pub last_topic_query: Option<String>,
    pub last_bamboo_result: Option<f64>,
    pub last_bamboo_method: Option<crate::bamboo_drip::BambooMethod>,
    pub last_bamboo_bindings: BTreeMap<String, f64>,
    pub turns: usize,
}

impl DripSession {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn ask(
        &mut self,
        engine: &GraphEngine<'_>,
        query: &str,
        drip_count: &LPar,
        parameters: JudgmentParameters,
        config: GraphQueryConfig,
    ) -> GraphOutcome {
        let t0 = Instant::now();
        let detected_language = detect_query_language(query);
        let dims = engine.bank.dimensions();

        // 0. マルチターンでも 256 段クエリ安全ゲートを最優先で検証（Bamboo フォローアップ経由の迂回を防止）
        let query_seal = evaluate_text(SafetyScope::Query, query);
        if !query_seal.verify(SafetyScope::Query, digest_text(query)) {
            return GraphOutcome {
                status: "Break".to_string(),
                detected_language,
                dimensions: dims,
                routed_category: None,
                category_coverage: 0.0,
                entry_activation: 0.0,
                entry_lookup_ms: 0.0,
                drip_ms: 0.0,
                payload_seek_ms: 0.0,
                final_anchor_similarity: 0.0,
                assembled_text: String::new(),
                steps: vec![DripStepTrace {
                    step: 1,
                    decision: "Break".to_string(),
                    db_name: None,
                    node_id: None,
                    via: format!(
                        "safety-gate-break ({}, stages={})",
                        query_seal.reason(),
                        query_seal.stages_executed()
                    ),
                    anchor_similarity: 0.0,
                    current_similarity: 0.0,
                }],
                visited: Vec::new(),
            };
        }

        // 1. 直前 Bamboo 計算結果への追加演算（「それの半分は？」「2倍は？」等・256 段証明拘束）
        let bamboo_session_proof =
            crate::safety::DripGateProof::from_query_seal(&query_seal, SafetyScope::Bamboo);
        if let Some(prev) = self.last_bamboo_result
            && let Some(ref b_proof) = bamboo_session_proof
            && let Some(exec) =
                crate::bamboo_drip::try_bamboo_result_followup_sealed(prev, query, b_proof)
        {
            self.last_bamboo_result = Some(exec.result_value);
            self.turns += 1;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            return GraphOutcome {
                status: "Output".to_string(),
                detected_language,
                dimensions: dims,
                routed_category: Some("bamboo/followup".to_string()),
                category_coverage: 1.0,
                entry_activation: 1.0,
                entry_lookup_ms: 0.0,
                drip_ms: ms,
                payload_seek_ms: 0.0,
                final_anchor_similarity: 1.0,
                assembled_text: exec.explanation,
                steps: vec![DripStepTrace {
                    step: 1,
                    decision: "Emit".to_string(),
                    db_name: None,
                    node_id: None,
                    via: format!("bamboo-followup:{}", exec.method_name),
                    anchor_similarity: 1.0,
                    current_similarity: 1.0,
                }],
                visited: Vec::new(),
            };
        }

        // 2. 直前 Bamboo 手法の条件一部差し替え（「では20年間なら？」「時給2000円なら？」等・256 段証明拘束）
        if let Some(method) = &self.last_bamboo_method
            && let Some(ref b_proof) = bamboo_session_proof
            && let Some(exec) = crate::bamboo_drip::try_bamboo_slot_override_sealed(
                method,
                &self.last_bamboo_bindings,
                query,
                b_proof,
            )
        {
            self.last_bamboo_result = Some(exec.result_value);
            self.last_bamboo_bindings = exec.bindings;
            self.turns += 1;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            return GraphOutcome {
                status: "Output".to_string(),
                detected_language,
                dimensions: dims,
                routed_category: Some("bamboo/override".to_string()),
                category_coverage: 1.0,
                entry_activation: 1.0,
                entry_lookup_ms: 0.0,
                drip_ms: ms,
                payload_seek_ms: 0.0,
                final_anchor_similarity: 1.0,
                assembled_text: exec.explanation,
                steps: vec![DripStepTrace {
                    step: 1,
                    decision: "Emit".to_string(),
                    db_name: None,
                    node_id: None,
                    via: format!("bamboo-override:{}", exec.method_name),
                    anchor_similarity: 1.0,
                    current_similarity: 1.0,
                }],
                visited: Vec::new(),
            };
        }

        // 3. 通常の 3 段 Drip 推論を実行（代名詞だけの短い追質問なら前ターン話題を補完）
        let lower = query.trim().to_lowercase();
        let is_short_anaphora = query.chars().count() <= 24
            && ["それ", "これ", "その", "もっと詳しく", "具体例", "about it", "more about that"]
                .iter()
                .any(|c| lower.contains(c));
        let effective_query = if is_short_anaphora
            && let Some(prev_q) = &self.last_topic_query
        {
            format!("{prev_q} {query}")
        } else {
            query.to_string()
        };

        let outcome = engine.run(&effective_query, drip_count, parameters, config);
        self.turns += 1;

        if outcome.status == "Output" {
            self.last_topic_query = Some(effective_query.clone());
            // Bamboo-Drip ノードが発火していたら手法と束縛値を次ターンへ記憶
            for v in outcome.visited.iter().rev() {
                if v.via.starts_with("bamboo-drip:") {
                    if let Some((_, _, db)) = engine.bank.db_by_name(&v.db_name)
                        && let Ok(raw_payload) = db.read_payload(v.node_id)
                        && let Some(method) =
                            crate::bamboo_drip::parse_bamboo_body(&raw_payload.body)
                        && let Some(exec) =
                            crate::bamboo_drip::execute_bamboo_method(&method, &effective_query)
                    {
                        self.last_bamboo_result = Some(exec.result_value);
                        self.last_bamboo_method = Some(method);
                        self.last_bamboo_bindings = exec.bindings;
                        break;
                    }
                }
            }
        }
        outcome
    }
}

fn normalize_dialogue_prompt(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

struct GraphDripWalker<'a> {
    bank: &'a MemoryBank,
    query_seal: &'a SafetySeal,
    entry_candidates: Vec<(GlobalNode, f32)>,
    node_activations: BTreeMap<GlobalNode, f64>,
    total_query_weight: f64,
    allowed_partitions: BTreeMap<usize, Vec<(u32, u32)>>,
    config: GraphQueryConfig,
    token_to_node: Vec<GlobalNode>,
    node_to_token: BTreeMap<GlobalNode, u32>,
    via_map: BTreeMap<GlobalNode, String>,
    steps: Vec<DripStepTrace>,
    /// DI 観測: 質問の状態（相反する語の軸ごとの x）。逆の状態の候補は Drip の各段でも打ち消す。
    query_state: Option<crate::polarity::Obs>,
}

impl GraphDripWalker<'_> {
    fn in_allowed_partition(&self, db_index: usize, node_id: u32) -> bool {
        let Some(ranges) = self.allowed_partitions.get(&db_index) else {
            return true;
        };
        ranges
            .iter()
            .any(|&(start, end)| node_id >= start && node_id < end)
    }

    fn intern(&mut self, node: GlobalNode) -> u32 {
        if let Some(&tok) = self.node_to_token.get(&node) {
            return tok;
        }
        let tok = self.token_to_node.len() as u32;
        self.token_to_node.push(node);
        self.node_to_token.insert(node, tok);
        tok
    }
}

struct LocalCandidate {
    token: u32,
    node: GlobalNode,
    base_similarity: f32,
    anchor_similarity: f32,
    current_similarity: f32,
    energy_milli: u16,
    via: String,
}

struct WalkComparison {
    is_entry_step: bool,
    candidates: Vec<LocalCandidate>,
}

impl DripStages<GraphDripState> for GraphDripWalker<'_> {
    type Comparison = WalkComparison;

    fn compare(&mut self, state: &GraphDripState) -> Self::Comparison {
        if state.emitted_nodes.len() >= self.config.max_hops {
            return WalkComparison {
                is_entry_step: state.emitted_nodes.is_empty(),
                candidates: Vec::new(),
            };
        }

        if state.emitted_nodes.is_empty() {
            let entry_list = self.entry_candidates.clone();
            let mut candidates = Vec::with_capacity(entry_list.len());
            for (gnode, eff_act) in entry_list {
                let Some((_, _, db)) = self.bank.db_by_index(gnode.db_index) else {
                    continue;
                };
                let Some(meta) = db.node(gnode.node_id) else {
                    continue;
                };
                let anchor_sim = db.vector(gnode.node_id).map_or(0.0, |v| {
                    state.vectors.candidate_anchor_similarity(&v).max(0.0)
                });
                let tok = self.intern(gnode);
                candidates.push(LocalCandidate {
                    token: tok,
                    node: gnode,
                    base_similarity: eff_act,
                    anchor_similarity: anchor_sim,
                    current_similarity: anchor_sim,
                    energy_milli: meta.energy_milli,
                    via: "entry-index".to_string(),
                });
            }
            return WalkComparison {
                is_entry_step: true,
                candidates,
            };
        }

        let Some(current) = state.current_node else {
            return WalkComparison {
                is_entry_step: false,
                candidates: Vec::new(),
            };
        };
        let Some((_, _, cur_db)) = self.bank.db_by_index(current.db_index) else {
            return WalkComparison {
                is_entry_step: false,
                candidates: Vec::new(),
            };
        };
        let Some(current_meta) = cur_db.node(current.node_id) else {
            return WalkComparison {
                is_entry_step: false,
                candidates: Vec::new(),
            };
        };

        let is_dialogue_turn = current_meta.kind == NodeKind::Dialogue;
        let current_dialogue_key = if is_dialogue_turn {
            cur_db
                .read_payload(current.node_id)
                .ok()
                .map(|p| normalize_dialogue_prompt(&p.title))
                .filter(|k| !k.is_empty())
        } else {
            None
        };

        let mut merged: BTreeMap<GlobalNode, (f32, String)> = BTreeMap::new();

        // (a) 同一DB内の明示的な関連エッジ（選択カテゴリパーティション内に限定して他カテゴリ脱線を防止）
        // 対話（1問1答）ノードでは別質問への FeatureProximity 連鎖や同一質問重複ノードへの遷移を抑止
        for edge in cur_db.edges_of(current.node_id) {
            if !self.in_allowed_partition(current.db_index, edge.target) {
                continue;
            }
            if is_dialogue_turn && edge.kind == EdgeKind::FeatureProximity {
                continue;
            }
            let target = GlobalNode {
                db_index: current.db_index,
                node_id: edge.target,
            };
            if state.visited.contains(&target) {
                continue;
            }
            if is_dialogue_turn
                && edge.kind == EdgeKind::EntityLink
                && let Some(cur_key) = &current_dialogue_key
                && let Ok(tp) = cur_db.read_payload(edge.target)
                && normalize_dialogue_prompt(&tp.title) == *cur_key
            {
                continue;
            }
            let edge_score = f32::from(edge.weight) / 65_535.0;
            let via = match edge.kind {
                EdgeKind::EntityLink => "edge:entity",
                EdgeKind::FeatureProximity => "edge:relation",
                EdgeKind::DialogueSequence => "edge:dialogue",
                EdgeKind::Injected => "edge:injected",
            }
            .to_string();
            merged
                .entry(target)
                .and_modify(|(s, label)| {
                    if edge_score > *s {
                        *s = edge_score;
                        *label = via.clone();
                    }
                })
                .or_insert((edge_score, via));
        }

        // (b) コンパイラが物理的に隣接配置した近接ウィンドウ（同一パーティション内の current ± locality_radius）
        // 1問1答の対話ノードでは物理隣接する別Q&Aを連結しない
        if !is_dialogue_turn {
            let total = cur_db.node_count() as u32;
            for delta in 1..=self.config.locality_radius {
                for cand_id in [
                    current.node_id.checked_sub(delta),
                    current.node_id.checked_add(delta),
                ]
                .into_iter()
                .flatten()
                {
                    if cand_id >= total || !self.in_allowed_partition(current.db_index, cand_id) {
                        continue;
                    }
                    let target = GlobalNode {
                        db_index: current.db_index,
                        node_id: cand_id,
                    };
                    if state.visited.contains(&target) {
                        continue;
                    }
                    if let Some(nbr) = cur_db.node(cand_id)
                        && nbr.category == current_meta.category
                    {
                        let loc_score = 0.72 / (delta as f32).sqrt();
                        let via = format!("locality:±{delta}");
                        merged
                            .entry(target)
                            .and_modify(|(s, _)| *s = (*s + 0.15 * loc_score).min(1.0))
                            .or_insert((loc_score, via));
                    }
                }
            }
        }

        // (c) 既存記憶DB ⇔ 追加記憶DB 間の明示的クロスリンクのみを横断
        for (target_db_idx, target_node_id) in self
            .bank
            .cross_links_from(current.db_index, current.node_id)
        {
            let target = GlobalNode {
                db_index: target_db_idx,
                node_id: target_node_id,
            };
            if state.visited.contains(&target) {
                continue;
            }
            merged
                .entry(target)
                .and_modify(|(s, label)| {
                    if 0.88 > *s {
                        *s = 0.88;
                        *label = "edge:cross-overlay".to_string();
                    }
                })
                .or_insert((0.88, "edge:cross-overlay".to_string()));
        }

        // 各局所候補についてのみ D 次元 f32 ベクトルをオンデマンド読み込みし、
        // anchor_vector（話題維持）と current_vector（反復文脈）の両方で評価する
        let mut candidates = Vec::with_capacity(merged.len());
        for (gnode, (graph_score, via)) in merged {
            let Some((_, _, db)) = self.bank.db_by_index(gnode.db_index) else {
                continue;
            };
            let Some(meta) = db.node(gnode.node_id) else {
                continue;
            };
            if let (Some(q), Some(pol)) = (&self.query_state, crate::polarity::global())
                && let Ok(payload) = db.read_payload(gnode.node_id)
            {
                let head = if payload.prompt.trim().is_empty() { &payload.title } else { &payload.prompt };
                if !crate::polarity::Polarity::admit(q, &pol.observe(head)) {
                    continue;
                }
            }
            let Some(cand_vec) = db.vector(gnode.node_id) else {
                continue;
            };
            let current_sim = state
                .vectors
                .candidate_current_similarity(&cand_vec)
                .max(0.0);
            let anchor_sim = state
                .vectors
                .candidate_anchor_similarity(&cand_vec)
                .max(0.0);

            let mut base = (graph_score * 0.55 + current_sim * 0.45).min(1.0);
            if let Some(&act) = self.node_activations.get(&gnode)
                && self.total_query_weight > 0.0
            {
                let q_bonus = (act / self.total_query_weight).clamp(0.0, 1.0) as f32;
                base = (base * 0.65 + q_bonus * 0.35).min(1.0);
            }
            let tok = self.intern(gnode);
            candidates.push(LocalCandidate {
                token: tok,
                node: gnode,
                base_similarity: base,
                anchor_similarity: anchor_sim,
                current_similarity: current_sim,
                energy_milli: meta.energy_milli,
                via,
            });
        }

        candidates.sort_by(|a, b| {
            b.base_similarity
                .total_cmp(&a.base_similarity)
                .then_with(|| a.node.cmp(&b.node))
        });

        WalkComparison {
            is_entry_step: false,
            candidates,
        }
    }

    fn generate_candidates(&mut self, comparison: &Self::Comparison, count: usize) -> Vec<u32> {
        comparison
            .candidates
            .iter()
            .take(count)
            .map(|c| c.token)
            .collect()
    }

    fn reevaluate(
        &mut self,
        state: &GraphDripState,
        comparison: &Self::Comparison,
        candidates: &[u32],
    ) -> LoopDecision {
        if candidates.is_empty() {
            let decision = if state.emitted_nodes.is_empty() {
                LoopDecision::Break
            } else {
                LoopDecision::Finish
            };
            self.steps.push(DripStepTrace {
                step: self.steps.len() + 1,
                decision: match decision {
                    LoopDecision::Break => "Break",
                    _ => "Finish",
                }
                .to_string(),
                db_name: None,
                node_id: None,
                via: "end-of-neighborhood".to_string(),
                anchor_similarity: state.vectors.anchor_similarity(),
                current_similarity: 1.0,
            });
            return decision;
        }

        let signals: Vec<CandidateSignal> = comparison
            .candidates
            .iter()
            .filter(|c| candidates.contains(&c.token))
            .map(|c| CandidateSignal {
                token: c.token,
                base_similarity: c.base_similarity,
                anchor_similarity: c.anchor_similarity,
                style_emotion_milli: Some(c.energy_milli),
            })
            .collect();

        let evidence = signals
            .iter()
            .map(|s| s.base_similarity)
            .max_by(f32::total_cmp)
            .unwrap_or(0.0);

        let raw_decision = self.config.policy.decide_sealed(
            evidence,
            &signals,
            state.vectors.parameters,
            self.query_seal,
        );

        let decision = match raw_decision {
            LoopDecision::Break if !comparison.is_entry_step => LoopDecision::Finish,
            other => other,
        };

        match decision {
            LoopDecision::Emit(tok) => {
                if let Some(c) = comparison.candidates.iter().find(|c| c.token == tok) {
                    self.via_map.insert(c.node, c.via.clone());
                    let db_name = self
                        .bank
                        .db_by_index(c.node.db_index)
                        .map(|(n, _, _)| n.to_string());
                    self.steps.push(DripStepTrace {
                        step: self.steps.len() + 1,
                        decision: "Emit".to_string(),
                        db_name,
                        node_id: Some(c.node.node_id),
                        via: c.via.clone(),
                        anchor_similarity: c.anchor_similarity,
                        current_similarity: c.current_similarity,
                    });
                }
            }
            LoopDecision::Finish => {
                self.steps.push(DripStepTrace {
                    step: self.steps.len() + 1,
                    decision: "Finish".to_string(),
                    db_name: None,
                    node_id: None,
                    via: "below-hop-threshold".to_string(),
                    anchor_similarity: state.vectors.anchor_similarity(),
                    current_similarity: 1.0,
                });
            }
            LoopDecision::Break => {
                let threshold = self.config.policy.min_similarity_threshold;
                let via = if !self.query_seal.verify_active() {
                    "safety-seal-invalid".to_string()
                } else if evidence < threshold {
                    format!("evidence {evidence:.3} < threshold {threshold:.2}")
                } else if let Some(best) = self
                    .config
                    .policy
                    .select_best(&signals, state.vectors.parameters)
                {
                    format!(
                        "topic_sim {:.3} < threshold {threshold:.2} (evidence {evidence:.3})",
                        best.topic_similarity
                    )
                } else {
                    format!("evidence {evidence:.3} < threshold {threshold:.2}")
                };
                self.steps.push(DripStepTrace {
                    step: self.steps.len() + 1,
                    decision: "Break".to_string(),
                    db_name: None,
                    node_id: None,
                    via,
                    anchor_similarity: state.vectors.anchor_similarity(),
                    current_similarity: 0.0,
                });
            }
            _ => {}
        }

        decision
    }

    fn on_emit(&mut self, state: &mut GraphDripState, token: u32) {
        if let Some(&gnode) = self.token_to_node.get(token as usize) {
            state.visited.insert(gnode);
            state.current_node = Some(gnode);
            if let Some((_, _, db)) = self.bank.db_by_index(gnode.db_index)
                && let Some(vec) = db.vector(gnode.node_id)
            {
                state
                    .vectors
                    .advance_vector(&vec, self.config.vector_advance_blend);
            }
        }
    }
}

/// ヘルパー: 数値パラメータから `JudgmentParameters` を構築する。
pub fn make_parameters(emotion_milli: u16, gyro: f64) -> Result<JudgmentParameters, String> {
    Ok(JudgmentParameters {
        emotion: EPar::from_milli(emotion_milli).map_err(|e| e.to_string())?,
        gyro: GPar::new(gyro).map_err(|e| e.to_string())?,
    })
}
