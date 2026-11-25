//! 言語・カテゴリー判定、知識参照、Attention-Drip、出力制御を接続する。

use std::borrow::Borrow;

use crate::core::{SequenceExit, run_drip_sequence};
use crate::drip::DripStages;
use crate::knowledge::{
    ClusterCategory, DIMENSIONS, KnowledgeDb, LanguageCategoryDb, VectorKnowledgeDb,
    cosine_similarity,
};
use crate::parameters::{GPar, JudgmentParameters, LPar};

pub struct DripContext<'a, Selection, Record> {
    pub tokens: &'a [u32],
    pub selection: &'a Selection,
    pub record: &'a Record,
    pub gyro: GPar,
}

/// 反復ごとに更新される推論状態（既定 256 次元、512 次元マージDBでは `DIM = 512`）。
///
/// `anchor_vector` は会話開始時に固定され、`generated_tokens` と `current_vector` が
/// `LoopDecision::Emit` の確定に伴って更新される。
#[derive(Debug, Clone, PartialEq)]
pub struct DripState<FactRecord, StyleRecord, const DIM: usize = DIMENSIONS> {
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    anchor_vector: [f32; DIM],
    pub current_vector: [f32; DIM],
    pub fact_records: Vec<(FactRecord, f32)>,
    pub style_records: Vec<(StyleRecord, f32)>,
    pub parameters: JudgmentParameters,
}

impl<FactRecord, StyleRecord, const DIM: usize> DripState<FactRecord, StyleRecord, DIM> {
    pub fn new(
        prompt_tokens: Vec<u32>,
        anchor_vector: [f32; DIM],
        fact_records: Vec<(FactRecord, f32)>,
        style_records: Vec<(StyleRecord, f32)>,
        parameters: JudgmentParameters,
    ) -> Self {
        Self {
            prompt_tokens,
            generated_tokens: Vec::new(),
            anchor_vector,
            current_vector: anchor_vector,
            fact_records,
            style_records,
            parameters,
        }
    }

    /// 会話開始時に固定された不変の主題ベクトルを返す。
    pub fn anchor_vector(&self) -> &[f32; DIM] {
        &self.anchor_vector
    }

    /// `anchor_vector` と `current_vector` のコサイン類似度を返す。
    pub fn anchor_similarity(&self) -> f32 {
        cosine_similarity(&self.anchor_vector, &self.current_vector)
    }

    /// 任意の候補ベクトルと `anchor_vector` のコサイン類似度を返す。
    pub fn candidate_anchor_similarity(&self, candidate_vector: &[f32]) -> f32 {
        cosine_similarity(&self.anchor_vector, candidate_vector)
    }

    /// 知識DB検索結果中の最大コサイン類似度を返す。
    pub fn max_fact_similarity(&self) -> Option<f32> {
        self.fact_records
            .iter()
            .map(|(_, similarity)| *similarity)
            .filter(|similarity| similarity.is_finite())
            .max_by(f32::total_cmp)
    }

    /// 会話DB検索結果中の最大コサイン類似度を返す。
    pub fn max_style_similarity(&self) -> Option<f32> {
        self.style_records
            .iter()
            .map(|(_, similarity)| *similarity)
            .filter(|similarity| similarity.is_finite())
            .max_by(f32::total_cmp)
    }

    /// `current_vector` を `step_vector` 方向へ `blend`（0.0..=1.0）だけ進めて正規化する。
    /// `anchor_vector` は変更されない。
    pub fn advance_vector(&mut self, step_vector: &[f32; DIM], blend: f32) {
        if !blend.is_finite() {
            return;
        }
        let alpha = blend.clamp(0.0, 1.0);
        let keep = 1.0 - alpha;
        for (current, &step) in self.current_vector.iter_mut().zip(step_vector.iter()) {
            if step.is_finite() {
                let base = if current.is_finite() { *current } else { 0.0 };
                *current = base * keep + step * alpha;
            }
        }
        normalize_fixed(&mut self.current_vector);
    }
}

fn normalize_fixed<const DIM: usize>(vector: &mut [f32; DIM]) {
    let norm = vector
        .iter()
        .map(|&value| {
            let v = f64::from(value);
            v * v
        })
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return;
    }
    for value in vector.iter_mut() {
        *value = (f64::from(*value) / norm) as f32;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InferenceOutcome<Output> {
    Output(Output),
    NoSelection,
    NoKnowledge,
    Break,
    DripCountExhausted,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InferenceError<Analysis, Knowledge> {
    Analysis(Analysis),
    Knowledge(Knowledge),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DualInferenceError<Analysis, FactKnowledge, StyleKnowledge> {
    Analysis(Analysis),
    FactKnowledge(FactKnowledge),
    StyleKnowledge(StyleKnowledge),
}

pub type DualInferenceResult<Output, Analysis, FactKnowledge, StyleKnowledge> =
    Result<InferenceOutcome<Output>, DualInferenceError<Analysis, FactKnowledge, StyleKnowledge>>;

/// 2レーン推論における Top-K 検索と候補生成の設定。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetrievalConfig {
    /// 知識DB（Fact）から取得する上位件数。
    pub fact_top_k: usize,
    /// 会話DB（Style/Dialogue）から取得する上位件数。
    pub style_top_k: usize,
    /// 一回の Drip 評価で生成する次トークン候補数。
    pub candidate_count: usize,
    /// 会話DB検索にもクラスタ番号ヒントを適用するか（既定: `false`）。
    pub filter_style_by_cluster: bool,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            fact_top_k: 5,
            style_top_k: 5,
            candidate_count: 4,
            filter_style_by_cluster: false,
        }
    }
}

pub struct Inference<'a, Analysis, Database, Drip> {
    pub analysis: &'a Analysis,
    pub database: &'a Database,
    pub drip: &'a mut Drip,
}

impl<'a, A, F, P> Inference<'a, A, F, P> {
    /// 会話DB（発話スタイル）を追加し、知識DB・会話DBの2レーン推論を構築する。
    pub fn with_style_database<S>(
        self,
        style_database: &'a S,
    ) -> DualLaneInference<'a, A, F, S, P> {
        DualLaneInference {
            analysis: self.analysis,
            fact_database: self.database,
            style_database,
            drip: self.drip,
        }
    }
}

impl<A, D, P> Inference<'_, A, D, P>
where
    A: LanguageCategoryDb,
    D: KnowledgeDb,
    A::Selection: Borrow<D::Key>,
    for<'a> P: DripStages<DripContext<'a, A::Selection, D::Record>>,
{
    /// 一回の評価につき L-par の枠を一件使い、分岐で早期終了できる（単一トークン互換API）。
    /// 候補数は一回の評価に渡す別の指定。
    pub fn run<Output>(
        &mut self,
        tokens: &[u32],
        candidate_count: usize,
        drip_count: &LPar,
        judgment: &JudgmentParameters,
        output: impl FnOnce(
            u32,
            &DripContext<'_, A::Selection, D::Record>,
            &JudgmentParameters,
        ) -> Output,
    ) -> Result<InferenceOutcome<Output>, InferenceError<A::Error, D::Error>> {
        if drip_count.is_zero() {
            return Ok(InferenceOutcome::DripCountExhausted);
        }
        let Some(selection) = self
            .analysis
            .lookup(tokens)
            .map_err(InferenceError::Analysis)?
        else {
            return Ok(InferenceOutcome::NoSelection);
        };
        let Some(record) = self
            .database
            .lookup(selection.borrow())
            .map_err(InferenceError::Knowledge)?
        else {
            return Ok(InferenceOutcome::NoKnowledge);
        };
        let context = DripContext {
            tokens,
            selection: &selection,
            record: &record,
            gyro: judgment.gyro,
        };

        Ok(
            match run_drip_sequence(
                drip_count.executions(),
                &mut (),
                |()| self.drip.evaluate_candidates(&context, candidate_count),
                |(), _| {},
            ) {
                SequenceExit::Finished(emitted) => match emitted.last().copied() {
                    Some(token) => InferenceOutcome::Output(output(token, &context, judgment)),
                    None => InferenceOutcome::Break,
                },
                SequenceExit::Break(_) => InferenceOutcome::Break,
                SequenceExit::Exhausted(_) => InferenceOutcome::DripCountExhausted,
            },
        )
    }

    /// 1回の推論サイクル内で `Emit(u32)` により複数トークンを段階的に確定させ、
    /// `Finish` または `Return(u32)` で発話全体を完了する。
    pub fn run_sequence<Output>(
        &mut self,
        tokens: &[u32],
        candidate_count: usize,
        drip_count: &LPar,
        judgment: &JudgmentParameters,
        output: impl FnOnce(
            &[u32],
            &DripContext<'_, A::Selection, D::Record>,
            &JudgmentParameters,
        ) -> Output,
    ) -> Result<InferenceOutcome<Output>, InferenceError<A::Error, D::Error>> {
        if drip_count.is_zero() {
            return Ok(InferenceOutcome::DripCountExhausted);
        }
        let Some(selection) = self
            .analysis
            .lookup(tokens)
            .map_err(InferenceError::Analysis)?
        else {
            return Ok(InferenceOutcome::NoSelection);
        };
        let Some(record) = self
            .database
            .lookup(selection.borrow())
            .map_err(InferenceError::Knowledge)?
        else {
            return Ok(InferenceOutcome::NoKnowledge);
        };
        let context = DripContext {
            tokens,
            selection: &selection,
            record: &record,
            gyro: judgment.gyro,
        };

        Ok(
            match run_drip_sequence(
                drip_count.executions(),
                &mut (),
                |()| self.drip.evaluate_candidates(&context, candidate_count),
                |(), _| {},
            ) {
                SequenceExit::Finished(emitted) => {
                    InferenceOutcome::Output(output(&emitted, &context, judgment))
                }
                SequenceExit::Break(_) => InferenceOutcome::Break,
                SequenceExit::Exhausted(_) => InferenceOutcome::DripCountExhausted,
            },
        )
    }
}

/// 単一の統合 `VectorKnowledgeDb`（例: 512次元マージDB）に対する検索・候補設定。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnifiedRetrievalConfig {
    /// 統合DBから取得する上位件数。
    pub top_k: usize,
    /// 一回の Drip 評価で生成する次トークン候補数。
    pub candidate_count: usize,
}

impl Default for UnifiedRetrievalConfig {
    fn default() -> Self {
        Self {
            top_k: 12,
            candidate_count: 8,
        }
    }
}

impl<A, D, P> Inference<'_, A, D, P>
where
    A: LanguageCategoryDb,
    A::Selection: ClusterCategory,
    D: VectorKnowledgeDb,
{
    /// 単一の `VectorKnowledgeDb`（256次元または512次元マージDB）に対して1回 Top-K 検索を行い、
    /// `DripState<D::Record, (), DIM>` を更新しながら `LPar` 枠内で反復生成する。
    pub fn run_vector<Output, const DIM: usize>(
        &mut self,
        prompt_tokens: &[u32],
        anchor_vector: [f32; DIM],
        config: UnifiedRetrievalConfig,
        drip_count: &LPar,
        judgment: &JudgmentParameters,
        output: impl FnOnce(&[u32], &DripState<D::Record, (), DIM>) -> Output,
    ) -> Result<InferenceOutcome<Output>, InferenceError<A::Error, D::Error>>
    where
        P: DripStages<DripState<D::Record, (), DIM>>,
    {
        if drip_count.is_zero() {
            return Ok(InferenceOutcome::DripCountExhausted);
        }
        let Some(selection) = self
            .analysis
            .lookup(prompt_tokens)
            .map_err(InferenceError::Analysis)?
        else {
            return Ok(InferenceOutcome::NoSelection);
        };
        let cluster_hint = selection.cluster_id();

        let records = self
            .database
            .search_top_k(&anchor_vector, cluster_hint, config.top_k)
            .map_err(InferenceError::Knowledge)?;
        if config.top_k > 0 && records.is_empty() {
            return Ok(InferenceOutcome::NoKnowledge);
        }

        let mut state = DripState::new(
            prompt_tokens.to_vec(),
            anchor_vector,
            records,
            Vec::new(),
            *judgment,
        );

        let mut runner = (&mut state, &mut *self.drip);
        let exit = run_drip_sequence(
            drip_count.executions(),
            &mut runner,
            |(state, drip)| drip.evaluate_candidates(state, config.candidate_count),
            |(state, drip), token| {
                state.generated_tokens.push(token);
                drip.on_emit(state, token);
            },
        );

        Ok(match exit {
            SequenceExit::Finished(_) => {
                InferenceOutcome::Output(output(&state.generated_tokens, &state))
            }
            SequenceExit::Break(_) => InferenceOutcome::Break,
            SequenceExit::Exhausted(_) => InferenceOutcome::DripCountExhausted,
        })
    }
}

/// 知識DB（Fact）と会話DB（Style/Dialogue）の2レーンを参照し、`DripState` を維持しながら
/// 反復生成を行う推論器。
pub struct DualLaneInference<'a, Analysis, FactDb, StyleDb, Drip> {
    pub analysis: &'a Analysis,
    pub fact_database: &'a FactDb,
    pub style_database: &'a StyleDb,
    pub drip: &'a mut Drip,
}

impl<A, F, S, P> DualLaneInference<'_, A, F, S, P>
where
    A: LanguageCategoryDb,
    A::Selection: ClusterCategory,
    F: VectorKnowledgeDb,
    S: VectorKnowledgeDb,
    P: DripStages<DripState<F::Record, S::Record>>,
{
    /// 知識DB・会話DBからそれぞれ Top-K 件を引き、`DripState` を更新しながら
    /// `LPar` 枠内でトークン列を段階的に確定する。
    pub fn run<Output>(
        &mut self,
        prompt_tokens: &[u32],
        anchor_vector: [f32; DIMENSIONS],
        config: RetrievalConfig,
        drip_count: &LPar,
        judgment: &JudgmentParameters,
        output: impl FnOnce(&[u32], &DripState<F::Record, S::Record>) -> Output,
    ) -> DualInferenceResult<Output, A::Error, F::Error, S::Error> {
        if drip_count.is_zero() {
            return Ok(InferenceOutcome::DripCountExhausted);
        }
        let Some(selection) = self
            .analysis
            .lookup(prompt_tokens)
            .map_err(DualInferenceError::Analysis)?
        else {
            return Ok(InferenceOutcome::NoSelection);
        };
        let cluster_hint = selection.cluster_id();

        let fact_records = self
            .fact_database
            .search_top_k(&anchor_vector, cluster_hint, config.fact_top_k)
            .map_err(DualInferenceError::FactKnowledge)?;
        if config.fact_top_k > 0 && fact_records.is_empty() {
            return Ok(InferenceOutcome::NoKnowledge);
        }

        let style_hint = if config.filter_style_by_cluster {
            cluster_hint
        } else {
            None
        };
        let style_records = self
            .style_database
            .search_top_k(&anchor_vector, style_hint, config.style_top_k)
            .map_err(DualInferenceError::StyleKnowledge)?;

        let mut state = DripState::new(
            prompt_tokens.to_vec(),
            anchor_vector,
            fact_records,
            style_records,
            *judgment,
        );

        let mut runner = (&mut state, &mut *self.drip);
        let exit = run_drip_sequence(
            drip_count.executions(),
            &mut runner,
            |(state, drip)| drip.evaluate_candidates(state, config.candidate_count),
            |(state, drip), token| {
                state.generated_tokens.push(token);
                drip.on_emit(state, token);
            },
        );

        Ok(match exit {
            SequenceExit::Finished(_) => {
                InferenceOutcome::Output(output(&state.generated_tokens, &state))
            }
            SequenceExit::Break(_) => InferenceOutcome::Break,
            SequenceExit::Exhausted(_) => InferenceOutcome::DripCountExhausted,
        })
    }
}
