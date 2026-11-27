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
    detect_query_language, extract_text_features, extract_title_link_hashes, feature_tag_scale,
    is_content_term_hash, is_japanese_query_helper_hash, is_unigram_content_term_hash,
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

    /// 任意の UTF-8 クエリに対し、256段構造安全ゲートを完走したうえで全マウントDBの O(log M) 特徴索引で
    /// エントリを特定し、関連エッジ・物理近接領域・追加記憶クロスリンクを LoopE の `DripStages` で辿る。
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

        // 1. 第1段: 2階層カテゴリ・パーティション ICF 先行ルーティング + O(log M) 特徴索引探索
        let t_entry = Instant::now();
        let raw_features = extract_text_features(query);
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
        let use_category_routing = total_categories >= 2;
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
        for (hash, tf) in &raw_features {
            let mut sum_df = 0_u32;
            let mut sum_cf = 0_u32;
            let mut db_hits: Vec<(usize, Vec<u32>)> = Vec::new();
            for &db_idx in &eligible_dbs {
                if let Some((_, _, db)) = self.bank.db_by_index(db_idx)
                    && let Some((df, cf, postings)) = db.lookup_feature_with_cf(*hash)
                {
                    sum_df = sum_df.saturating_add(df);
                    sum_cf = sum_cf.saturating_add(u32::from(cf));
                    db_hits.push((db_idx, postings));
                }
            }

            let tag_scale = feature_tag_scale(*hash);
            let is_helper = is_japanese_query_helper_hash(*hash);
            let is_content = is_content_term_hash(*hash) && !is_helper;
            let is_unigram_content = is_unigram_content_term_hash(*hash) && !is_helper;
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
                }
                feature_hits.push(FeatureHit {
                    weight: w,
                    is_title: false,
                    is_content,
                    is_unigram_content,
                    db_hits,
                });
            } else {
                // 未知特徴（特に高 ICF な未知内容語）を分母に含め、異カテゴリ誤爆と Break 漏れを防止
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

        let anchor_vector = if !matched_query_weighted.is_empty() {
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

                if !has_unpartitioned_db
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

                // 勝者カテゴリ（および僅差の同水準パーティション最大1件）の物理連続範囲 [start, end) のみ開放
                for &(db_idx, cat_id, cov, score) in ranked_cats.iter().take(2) {
                    let is_eligible = (db_idx == best_db && cat_id == best_cat)
                        || (score >= best_score * 0.90 && cov >= min_cat_cov.max(0.22));
                    if is_eligible
                        && let Some((_, _, db)) = self.bank.db_by_index(db_idx)
                        && let Some(cat_meta) = db.category(cat_id)
                    {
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
            let combined = (norm_act * 0.60 + cos * 0.35 + role_bonus + title_bonus).min(1.0);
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

        // 3. 確定（Emit）したノードのみディスクから遅延シーク読み込み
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
}

impl NodePayload {
    fn kind_title_redundant(&self, body: &str) -> bool {
        body.trim().starts_with(self.title.trim())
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
