//! Attention-Drip の演算インターフェース。

use crate::core::LoopDecision;
use crate::parameters::{EPar, GPar, JudgmentParameters};
use crate::safety::{SafetyScope, SafetySeal, evaluate_tokens};

/// LoopE が一反復ごとに呼ぶ演算器。
pub trait AttentionDrip {
    fn evaluate(&mut self, context: &[u32]) -> LoopDecision;
}

/// 類似度・文脈比較、候補生成、候補の再評価。
pub trait DripStages<Context: ?Sized = [u32]> {
    type Comparison;

    fn compare(&mut self, context: &Context) -> Self::Comparison;

    /// 指定された個数の次トークン候補を生成する。
    fn generate_candidates(&mut self, comparison: &Self::Comparison, count: usize) -> Vec<u32>;

    /// 候補を再比較し、実装側の条件に従って分岐を返す。
    fn reevaluate(
        &mut self,
        context: &Context,
        comparison: &Self::Comparison,
        candidates: &[u32],
    ) -> LoopDecision;

    /// `Emit(token)` 確定後に反復間状態（`current_vector` 等）を更新するフック。
    /// 既定実装は何も行わず、不変コンテキストとの互換性を保つ。
    fn on_emit(&mut self, _context: &mut Context, _token: u32) {}

    fn evaluate_candidates(&mut self, context: &Context, count: usize) -> LoopDecision {
        let comparison = self.compare(context);
        let candidates = self.generate_candidates(&comparison, count);
        self.reevaluate(context, &comparison, &candidates)
    }
}

/// `DripStages::reevaluate` で候補1件を評価するための特徴量。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidateSignal {
    /// 候補トークン ID。
    pub token: u32,
    /// 知識DB・直近文脈に対する基礎適合度（コサイン類似度等）。
    pub base_similarity: f32,
    /// 候補が表すベクトルと `anchor_vector` のコサイン類似度。
    pub anchor_similarity: f32,
    /// 候補の発話スタイルに対応する感情強度（E-par の 0..=10_000 スケール）。
    pub style_emotion_milli: Option<u16>,
}

/// 再評価後の候補スコア内訳。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoredCandidate {
    pub token: u32,
    /// `GPar` による `anchor_vector` 重み付け後の話題適合度。
    pub topic_similarity: f32,
    /// `EPar` との感情スタイル一致度（0.0..=1.0）。
    pub style_alignment: f32,
    /// 最終合成スコア。
    pub total_score: f32,
}

/// `DripStages::reevaluate` 内で話題ドリフト防止（`GPar`）、スタイル・語尾選択（`EPar`）、
/// 根拠不足分岐（`LoopDecision::Break`）を統一的に評価するためのポリシー。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReevaluationPolicy {
    /// 根拠類似度または最良候補の話題適合度がこの閾値未満なら `LoopDecision::Break` を返す。
    pub min_similarity_threshold: f32,
    /// `GPar = 10.0` のときに `anchor_similarity` へ割り当てる最大重み（0.0..=1.0）。
    pub max_anchor_weight: f32,
    /// `EPar` に基づくスタイル一致度を最終スコアへ反映する重み（0.0 以上）。
    pub style_weight: f32,
}

impl Default for ReevaluationPolicy {
    fn default() -> Self {
        Self {
            min_similarity_threshold: 0.25,
            max_anchor_weight: 0.75,
            style_weight: 0.25,
        }
    }
}

impl ReevaluationPolicy {
    /// `GPar`（0.0..=10.0）に応じた `anchor_vector` 類似度の実効重み（0.0..=max_anchor_weight）。
    pub fn anchor_weight(&self, gyro: GPar) -> f32 {
        let max_weight = if self.max_anchor_weight.is_finite() {
            self.max_anchor_weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        max_weight * (gyro.value() as f32 / 10.0)
    }

    /// 単一候補に対して `GPar`・`EPar` を反映したスコアを算出する。
    pub fn score_candidate(
        &self,
        signal: CandidateSignal,
        parameters: JudgmentParameters,
    ) -> ScoredCandidate {
        let style_alignment = signal
            .style_emotion_milli
            .map_or(0.0, |milli| emotion_alignment(parameters.emotion, milli));
        if !signal.base_similarity.is_finite() || !signal.anchor_similarity.is_finite() {
            return ScoredCandidate {
                token: signal.token,
                topic_similarity: f32::NEG_INFINITY,
                style_alignment,
                total_score: f32::NEG_INFINITY,
            };
        }
        let anchor_w = self.anchor_weight(parameters.gyro);
        let topic_similarity =
            (1.0 - anchor_w) * signal.base_similarity + anchor_w * signal.anchor_similarity;
        let style_w = if self.style_weight.is_finite() {
            self.style_weight.max(0.0)
        } else {
            0.0
        };
        let total_score = topic_similarity + style_w * style_alignment;
        ScoredCandidate {
            token: signal.token,
            topic_similarity,
            style_alignment,
            total_score,
        }
    }

    /// 候補群から最もスコアの高い候補を決定的に選択する。
    /// 同点時は `topic_similarity` の高い候補、さらに同点時は先頭側を優先する。
    pub fn select_best(
        &self,
        signals: &[CandidateSignal],
        parameters: JudgmentParameters,
    ) -> Option<ScoredCandidate> {
        let mut best: Option<ScoredCandidate> = None;
        for &signal in signals {
            let scored = self.score_candidate(signal, parameters);
            let is_better = match best {
                None => true,
                Some(current) => match scored.total_score.total_cmp(&current.total_score) {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Equal => {
                        scored.topic_similarity.total_cmp(&current.topic_similarity)
                            == std::cmp::Ordering::Greater
                    }
                    std::cmp::Ordering::Less => false,
                },
            };
            if is_better {
                best = Some(scored);
            }
        }
        best
    }

    /// 根拠類似度と候補群から `LoopDecision::Emit(token)` または `LoopDecision::Break` を判定する。
    pub fn decide(
        &self,
        evidence_similarity: f32,
        signals: &[CandidateSignal],
        parameters: JudgmentParameters,
    ) -> LoopDecision {
        let tokens: Vec<u32> = signals.iter().map(|s| s.token).collect();
        let seal = evaluate_tokens(SafetyScope::CoreExecution, &tokens);
        self.decide_sealed(evidence_similarity, signals, parameters, &seal)
    }

    /// 256段検証済み `SafetySeal` を要求するフェイルクローズ判定。シールが無効なら即 `Break` する。
    pub fn decide_sealed(
        &self,
        evidence_similarity: f32,
        signals: &[CandidateSignal],
        parameters: JudgmentParameters,
        seal: &SafetySeal,
    ) -> LoopDecision {
        if !seal.verify_active() {
            return LoopDecision::Break;
        }
        let threshold = if self.min_similarity_threshold.is_finite() {
            self.min_similarity_threshold
        } else {
            f32::INFINITY
        };
        if !evidence_similarity.is_finite() || evidence_similarity < threshold {
            return LoopDecision::Break;
        }
        let Some(best) = self.select_best(signals, parameters) else {
            return LoopDecision::Break;
        };
        if !best.topic_similarity.is_finite() || best.topic_similarity < threshold {
            return LoopDecision::Break;
        }
        LoopDecision::Emit(best.token)
    }

    /// 会話DBから取得した `style_records` の中から、検索類似度と `EPar` 一致度を
    /// 合成して最適なスタイル・語尾候補のインデックスを決定的に選ぶ。
    pub fn select_best_style<S>(
        &self,
        style_records: &[(S, f32)],
        emotion: EPar,
        mut style_emotion_milli: impl FnMut(&S) -> u16,
    ) -> Option<usize> {
        let style_w = if self.style_weight.is_finite() {
            self.style_weight.max(0.0)
        } else {
            0.0
        };
        let mut best: Option<(usize, f32)> = None;
        for (index, (record, similarity)) in style_records.iter().enumerate() {
            let sim = if similarity.is_finite() {
                *similarity
            } else {
                0.0
            };
            let alignment = emotion_alignment(emotion, style_emotion_milli(record));
            let score = sim + style_w * alignment;
            if best.is_none_or(|(_, best_score)| {
                score.total_cmp(&best_score) == std::cmp::Ordering::Greater
            }) {
                best = Some((index, score));
            }
        }
        best.map(|(index, _)| index)
    }
}

/// `EPar`（0.000..=10.000、0.001 刻み）と候補感情強度（0..=10_000）の一致度（0.0..=1.0）。
pub fn emotion_alignment(target: EPar, candidate_milli: u16) -> f32 {
    let diff = target.milli().abs_diff(candidate_milli.min(10_000));
    1.0 - (f32::from(diff) / 10_000.0)
}
