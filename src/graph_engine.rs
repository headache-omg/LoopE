//! 全件 Top-K スキャンを使わず、`LOOPEB01` 抽象化バイナリグラフの
//! エントリ索引（O(log M)）・関連エッジ・物理近接領域を LoopE の `DripStages` で辿る推論エンジン。
//!
//! 完全に言語非依存（日本語・英語・記号混在を同一アルゴリズムで処理）。

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use serde::Serialize;

use crate::compiler::{
    BinaryGraphDb, EdgeKind, NodeKind, NodePayload, compute_simhash, extract_text_features,
    hamming_similarity,
};
use crate::core::{LoopDecision, SequenceExit, run_drip_sequence};
use crate::drip::{CandidateSignal, DripStages, ReevaluationPolicy};
use crate::parameters::{EPar, GPar, JudgmentParameters, LPar};

/// グラフ探索の設定（Top-K は持たず、局所近接半径と候補上限のみ）。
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
}

impl Default for GraphQueryConfig {
    fn default() -> Self {
        Self {
            locality_radius: 2,
            candidate_count: 16,
            policy: ReevaluationPolicy {
                min_similarity_threshold: 0.35,
                max_anchor_weight: 0.75,
                style_weight: 0.25,
            },
            max_hops: 4,
        }
    }
}

/// 1回の反復で訪問・確定したノードの情報。
#[derive(Debug, Clone, Serialize)]
pub struct VisitedNode {
    pub step: usize,
    pub node_id: u32,
    pub external_id: u64,
    pub category: u32,
    pub kind: NodeKind,
    pub energy_milli: u16,
    pub via: String,
    pub anchor_hamming: f32,
    pub payload: NodePayload,
}

/// `GraphEngine::run` の実行結果。
#[derive(Debug, Clone, Serialize)]
pub struct GraphOutcome {
    pub status: String,
    pub entry_activation: f32,
    pub entry_lookup_ms: f64,
    pub drip_ms: f64,
    pub payload_seek_ms: f64,
    pub visited: Vec<VisitedNode>,
}

/// 反復ごとに更新されるバイナリグラフ用の `DripState`。
/// `anchor_sig`（256-bit 抽象化バイナリ）は開始時に固定され変更されない。
pub struct GraphDripState {
    anchor_sig: [u64; 4],
    pub current_sig: [u64; 4],
    pub current_node: Option<u32>,
    pub visited: BTreeSet<u32>,
    pub emitted_nodes: Vec<u32>,
    pub parameters: JudgmentParameters,
}

impl GraphDripState {
    pub fn new(anchor_sig: [u64; 4], parameters: JudgmentParameters) -> Self {
        Self {
            anchor_sig,
            current_sig: anchor_sig,
            current_node: None,
            visited: BTreeSet::new(),
            emitted_nodes: Vec::new(),
            parameters,
        }
    }

    pub fn anchor_sig(&self) -> &[u64; 4] {
        &self.anchor_sig
    }
}

/// 言語非依存のバイナリグラフ推論エンジン。
pub struct GraphEngine<'a> {
    db: &'a BinaryGraphDb,
}

impl<'a> GraphEngine<'a> {
    pub fn new(db: &'a BinaryGraphDb) -> Self {
        Self { db }
    }

    /// 任意の UTF-8 クエリに対し、Top-K 全件スキャンを使わずに
    /// O(log M) エントリ解決 → 関連エッジ＆近接領域の `DripStages` 反復を行う。
    pub fn run(
        &self,
        query: &str,
        drip_count: &LPar,
        parameters: JudgmentParameters,
        config: GraphQueryConfig,
    ) -> GraphOutcome {
        if drip_count.is_zero() || self.db.node_count() == 0 {
            return GraphOutcome {
                status: "DripCountExhausted".to_string(),
                entry_activation: 0.0,
                entry_lookup_ms: 0.0,
                drip_ms: 0.0,
                payload_seek_ms: 0.0,
                visited: Vec::new(),
            };
        }

        // 1. O(log M) 特徴索引によるエントリノード解決（全件 Top-K スキャンなし）
        let t_entry = Instant::now();
        let raw_features = extract_text_features(query);
        let total_docs = self.db.node_count() as f64;
        let max_df = ((total_docs) * 0.20).ceil().max(4.0) as u32;

        let mut query_weighted = Vec::new();
        let mut node_activations: BTreeMap<u32, f64> = BTreeMap::new();
        let mut total_query_weight = 0.0_f64;

        for (hash, tf) in &raw_features {
            if let Some((df, postings)) = self.db.lookup_feature(*hash) {
                if self.db.node_count() > 20 && df > max_df {
                    continue;
                }
                let idf = ((total_docs + 1.0) / (f64::from(df) + 1.0)).ln();
                let w = (1.0 + (*tf as f64).ln()) * idf;
                if w <= 0.0 {
                    continue;
                }
                query_weighted.push((*hash, w));
                total_query_weight += w;
                for &node_id in postings {
                    *node_activations.entry(node_id).or_default() += w;
                }
            } else {
                // DB に存在しない未知特徴も重み総和に含め、未知クエリの偽陽性を抑える
                let unseen_idf = (total_docs + 1.0).ln();
                let w = (1.0 + (*tf as f64).ln()) * unseen_idf;
                query_weighted.push((*hash, w));
                total_query_weight += w;
            }
        }

        let anchor_sig = compute_simhash(&query_weighted);
        let entry = node_activations
            .iter()
            .filter_map(|(&node_id, &act)| {
                let node = self.db.node(node_id)?;
                let norm_act = if total_query_weight > 0.0 {
                    (act / total_query_weight).clamp(0.0, 1.0) as f32
                } else {
                    0.0
                };
                let hamming = hamming_similarity(&anchor_sig, &node.signature);
                let combined = norm_act * 0.70 + hamming * 0.30;
                Some((node_id, norm_act, combined))
            })
            .max_by(|a, b| a.2.total_cmp(&b.2).then_with(|| b.0.cmp(&a.0)));
        let entry_lookup_ms = t_entry.elapsed().as_secs_f64() * 1000.0;

        let Some((entry_node, entry_activation, _)) = entry else {
            return GraphOutcome {
                status: "Break".to_string(),
                entry_activation: 0.0,
                entry_lookup_ms,
                drip_ms: 0.0,
                payload_seek_ms: 0.0,
                visited: Vec::new(),
            };
        };

        // 2. LoopE 条件付き反復（DripStages による関連エッジ＆物理近接探索）
        let t_drip = Instant::now();
        let mut state = GraphDripState::new(anchor_sig, parameters);
        let mut walker = GraphDripWalker {
            db: self.db,
            entry_node,
            entry_activation,
            node_activations,
            total_query_weight,
            config,
            via_map: BTreeMap::new(),
        };

        let mut runner = (&mut state, &mut walker);
        let exit = run_drip_sequence(
            drip_count.executions(),
            &mut runner,
            |(st, w)| w.evaluate_candidates(st, config.candidate_count),
            |(st, w), token| {
                st.emitted_nodes.push(token);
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
        for (idx, &node_id) in state.emitted_nodes.iter().enumerate() {
            if let Some(node) = self.db.node(node_id)
                && let Ok(payload) = self.db.read_payload(node_id)
            {
                let via = walker
                    .via_map
                    .get(&node_id)
                    .cloned()
                    .unwrap_or_else(|| "entry".to_string());
                visited.push(VisitedNode {
                    step: idx + 1,
                    node_id,
                    external_id: node.external_id,
                    category: node.category,
                    kind: node.kind,
                    energy_milli: node.energy_milli,
                    via,
                    anchor_hamming: hamming_similarity(state.anchor_sig(), &node.signature),
                    payload,
                });
            }
        }
        let payload_seek_ms = t_seek.elapsed().as_secs_f64() * 1000.0;

        GraphOutcome {
            status,
            entry_activation,
            entry_lookup_ms,
            drip_ms,
            payload_seek_ms,
            visited,
        }
    }
}

struct GraphDripWalker<'a> {
    db: &'a BinaryGraphDb,
    entry_node: u32,
    entry_activation: f32,
    node_activations: BTreeMap<u32, f64>,
    total_query_weight: f64,
    config: GraphQueryConfig,
    via_map: BTreeMap<u32, String>,
}

struct LocalCandidate {
    node_id: u32,
    base_similarity: f32,
    via: String,
}

struct WalkComparison {
    is_entry_step: bool,
    candidates: Vec<LocalCandidate>,
}

impl DripStages<GraphDripState> for GraphDripWalker<'_> {
    type Comparison = WalkComparison;

    fn compare(&mut self, state: &GraphDripState) -> Self::Comparison {
        if state.emitted_nodes.is_empty() {
            return WalkComparison {
                is_entry_step: true,
                candidates: vec![LocalCandidate {
                    node_id: self.entry_node,
                    base_similarity: self.entry_activation,
                    via: "entry-index".to_string(),
                }],
            };
        }

        if state.emitted_nodes.len() >= self.config.max_hops {
            return WalkComparison {
                is_entry_step: false,
                candidates: Vec::new(),
            };
        }

        let Some(current) = state.current_node else {
            return WalkComparison {
                is_entry_step: false,
                candidates: Vec::new(),
            };
        };
        let Some(current_meta) = self.db.node(current) else {
            return WalkComparison {
                is_entry_step: false,
                candidates: Vec::new(),
            };
        };

        let mut merged: BTreeMap<u32, (f32, String)> = BTreeMap::new();

        // (a) 明示的な関連エッジ（EntityLink / FeatureProximity / DialogueSequence / Injected）
        for edge in self.db.edges_of(current) {
            if state.visited.contains(&edge.target) {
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
                .entry(edge.target)
                .and_modify(|(s, label)| {
                    if edge_score > *s {
                        *s = edge_score;
                        *label = via.clone();
                    }
                })
                .or_insert((edge_score, via));
        }

        // (b) コンパイラが物理的に隣接配置した近接ウィンドウ（current ± locality_radius）
        let total = self.db.node_count() as u32;
        for delta in 1..=self.config.locality_radius {
            for cand in [current.checked_sub(delta), current.checked_add(delta)]
                .into_iter()
                .flatten()
            {
                if cand >= total || state.visited.contains(&cand) {
                    continue;
                }
                if let Some(nbr) = self.db.node(cand)
                    && nbr.category == current_meta.category
                {
                    let loc_score = 0.72 / (delta as f32).sqrt();
                    let via = format!("locality:±{delta}");
                    merged
                        .entry(cand)
                        .and_modify(|(s, _)| *s = (*s + 0.15 * loc_score).min(1.0))
                        .or_insert((loc_score, via));
                }
            }
        }

        // クエリ特徴と直接一致している近傍にはボーナスを加える
        let mut candidates: Vec<LocalCandidate> = merged
            .into_iter()
            .map(|(node_id, (mut base, via))| {
                if let Some(&act) = self.node_activations.get(&node_id)
                    && self.total_query_weight > 0.0
                {
                    let q_bonus = (act / self.total_query_weight).clamp(0.0, 1.0) as f32;
                    base = (base * 0.6 + q_bonus * 0.4).min(1.0);
                }
                LocalCandidate {
                    node_id,
                    base_similarity: base,
                    via,
                }
            })
            .collect();

        candidates.sort_by(|a, b| {
            b.base_similarity
                .total_cmp(&a.base_similarity)
                .then_with(|| a.node_id.cmp(&b.node_id))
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
            .map(|c| c.node_id)
            .collect()
    }

    fn reevaluate(
        &mut self,
        state: &GraphDripState,
        comparison: &Self::Comparison,
        candidates: &[u32],
    ) -> LoopDecision {
        if candidates.is_empty() {
            return if state.emitted_nodes.is_empty() {
                LoopDecision::Break
            } else {
                LoopDecision::Finish
            };
        }

        let signals: Vec<CandidateSignal> = comparison
            .candidates
            .iter()
            .filter(|c| candidates.contains(&c.node_id))
            .filter_map(|c| {
                let node = self.db.node(c.node_id)?;
                Some(CandidateSignal {
                    token: c.node_id,
                    base_similarity: c.base_similarity,
                    anchor_similarity: hamming_similarity(state.anchor_sig(), &node.signature),
                    style_emotion_milli: Some(node.energy_milli),
                })
            })
            .collect();

        let evidence = if comparison.is_entry_step {
            self.entry_activation
        } else {
            signals
                .iter()
                .map(|s| s.base_similarity)
                .max_by(f32::total_cmp)
                .unwrap_or(0.0)
        };

        // 初回エントリステップは根拠不足なら即 Break、2ホップ目以降で条件を満たす隣接が無ければ Finish
        match self
            .config
            .policy
            .decide(evidence, &signals, state.parameters)
        {
            LoopDecision::Emit(tok) => {
                if let Some(c) = comparison.candidates.iter().find(|c| c.node_id == tok) {
                    self.via_map.insert(tok, c.via.clone());
                }
                LoopDecision::Emit(tok)
            }
            LoopDecision::Break if !comparison.is_entry_step => LoopDecision::Finish,
            other => other,
        }
    }

    fn on_emit(&mut self, state: &mut GraphDripState, token: u32) {
        state.visited.insert(token);
        state.current_node = Some(token);
        if let Some(node) = self.db.node(token) {
            state.current_sig = node.signature;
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
