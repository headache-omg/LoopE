//! 言語・カテゴリー判定、知識参照、Attention-Drip、出力制御を接続する。

use std::borrow::Borrow;

use crate::core::{SequenceExit, run_drip_sequence_sealed};
use crate::drip::DripStages;
use crate::knowledge::{KnowledgeDb, LanguageCategoryDb, cosine_similarity, normalize_f32};
use crate::parameters::{GPar, JudgmentParameters, LPar};
use crate::safety::{SafetyScope, digest_tokens, evaluate_tokens};

pub struct DripContext<'a, Selection, Record> {
    pub tokens: &'a [u32],
    pub selection: &'a Selection,
    pub record: &'a Record,
    pub gyro: GPar,
}

/// 反復ごとに更新される動的 `D` 次元 `f32` 推論状態。
///
/// `anchor_vector` は推論開始時に固定され、`current_vector` が `Emit` に伴って更新される。
#[derive(Debug, Clone, PartialEq)]
pub struct DripVectorState {
    anchor_vector: Vec<f32>,
    pub current_vector: Vec<f32>,
    pub parameters: JudgmentParameters,
}

impl DripVectorState {
    pub fn new(anchor_vector: Vec<f32>, parameters: JudgmentParameters) -> Self {
        let current_vector = anchor_vector.clone();
        Self {
            anchor_vector,
            current_vector,
            parameters,
        }
    }

    pub fn dimensions(&self) -> usize {
        self.anchor_vector.len()
    }

    /// 推論開始時に固定された不変の主題ベクトルを返す。
    pub fn anchor_vector(&self) -> &[f32] {
        &self.anchor_vector
    }

    /// `anchor_vector` と `current_vector` のコサイン類似度を返す。
    pub fn anchor_similarity(&self) -> f32 {
        cosine_similarity(&self.anchor_vector, &self.current_vector)
    }

    /// 候補ベクトルと `anchor_vector` のコサイン類似度を返す。
    pub fn candidate_anchor_similarity(&self, candidate_vector: &[f32]) -> f32 {
        cosine_similarity(&self.anchor_vector, candidate_vector)
    }

    /// 候補ベクトルと `current_vector` のコサイン類似度を返す。
    pub fn candidate_current_similarity(&self, candidate_vector: &[f32]) -> f32 {
        cosine_similarity(&self.current_vector, candidate_vector)
    }

    /// `current_vector` を `step_vector` 方向へ `blend`（0.0..=1.0）だけ進めて L2 正規化する。
    /// `anchor_vector` は変更されない。
    pub fn advance_vector(&mut self, step_vector: &[f32], blend: f32) {
        if !blend.is_finite() || step_vector.len() != self.current_vector.len() {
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
        normalize_f32(&mut self.current_vector);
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

pub struct Inference<'a, Analysis, Database, Drip> {
    pub analysis: &'a Analysis,
    pub database: &'a Database,
    pub drip: &'a mut Drip,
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

        let seal = evaluate_tokens(SafetyScope::CoreExecution, tokens);
        if !seal.verify(SafetyScope::CoreExecution, digest_tokens(tokens)) {
            return Ok(InferenceOutcome::Break);
        }

        Ok(
            match run_drip_sequence_sealed(
                drip_count.executions(),
                &seal,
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

    /// 1回の推論サイクル内で `Emit(u32)` により複数トークンを段階的に確定させながら、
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
        let seal = evaluate_tokens(SafetyScope::CoreExecution, tokens);
        if !seal.verify(SafetyScope::CoreExecution, digest_tokens(tokens)) {
            return Ok(InferenceOutcome::Break);
        }

        Ok(
            match run_drip_sequence_sealed(
                drip_count.executions(),
                &seal,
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
