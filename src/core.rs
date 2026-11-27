//! Loop Elevation の分岐と反復制御。

use crate::drip::AttentionDrip;
use crate::parameters::LPar;
use crate::safety::{SafetyScope, SafetySeal, digest_tokens, evaluate_tokens};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopDecision {
    /// 現在のステップではトークンを確定せず、次の反復へ進む。
    Continue,
    /// 1トークンを確定して出力列へ追加し、反復枠内で次のステップへ進む。
    Emit(u32),
    /// これまでに `Emit` したトークン列で発話全体を完了する。
    Finish,
    /// 既存互換用: 1トークンを確定して即座に完了する（`Emit(token)` 後の即時 `Finish` と等価）。
    Return(u32),
    /// 根拠不足や打ち切り条件により反復を中断する。
    Break,
}

/// 1回の反復サイクルで段階的に確定したトークン列と終了理由。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SequenceExit {
    /// `Finish` または `Return(token)` により発話が完了した。
    Finished(Vec<u32>),
    /// `Break` により中断された。中断前までに確定したトークン列を保持する。
    Break(Vec<u32>),
    /// 反復上限（`max_iterations` または `LPar`）に到達した。到達前までに確定したトークン列を保持する。
    Exhausted(Vec<u32>),
}

impl SequenceExit {
    pub fn tokens(&self) -> &[u32] {
        match self {
            Self::Finished(tokens) | Self::Break(tokens) | Self::Exhausted(tokens) => tokens,
        }
    }

    pub fn into_tokens(self) -> Vec<u32> {
        match self {
            Self::Finished(tokens) | Self::Break(tokens) | Self::Exhausted(tokens) => tokens,
        }
    }
}

pub struct LoopE<D: AttentionDrip> {
    drip: D,
    max_iterations: usize,
}

impl<D: AttentionDrip> LoopE<D> {
    pub fn new(drip: D, max_iterations: usize) -> Self {
        Self {
            drip,
            max_iterations,
        }
    }

    /// 同じ演算器に入力を渡し、判断に従って反復する（単一トークン互換API）。
    ///
    /// `max_iterations` は呼び出し側が設定する実行上限。
    /// `Return(token)` が返った場合は `Some(token)`、`Emit` 後に `Finish` が返った場合は
    /// 最後に確定したトークンを返す。`Break`、上限到達、上限がゼロ、または
    /// トークン未確定のまま `Finish` した場合は `None` を返す。
    pub fn run(&mut self, context: &[u32]) -> Option<u32> {
        match self.run_sequence(context) {
            SequenceExit::Finished(tokens) => tokens.last().copied(),
            SequenceExit::Break(_) | SequenceExit::Exhausted(_) => None,
        }
    }

    /// 1回の反復サイクル内で `Emit(u32)` によりトークン列を段階的に確定させながら、
    /// `max_iterations` の枠内で反復を継続する（256段フェイルクローズ検証付き）。
    pub fn run_sequence(&mut self, context: &[u32]) -> SequenceExit {
        let seal = evaluate_tokens(SafetyScope::CoreExecution, context);
        if !seal.verify(SafetyScope::CoreExecution, digest_tokens(context)) {
            return SequenceExit::Break(Vec::new());
        }
        self.run_sequence_with_seal(context, &seal)
    }

    /// 外部検証済み `SafetySeal` を伴って反復を実行する。シールが無効・欠損・改ざん時は即沈黙する。
    pub fn run_sequence_with_seal(&mut self, context: &[u32], seal: &SafetySeal) -> SequenceExit {
        if !seal.verify(SafetyScope::CoreExecution, digest_tokens(context)) {
            return SequenceExit::Break(Vec::new());
        }
        let mut working_context = context.to_vec();
        run_drip_sequence_sealed(
            (0..self.max_iterations).map(|_| ()),
            seal,
            &mut working_context,
            |buf| self.drip.evaluate(buf),
            |buf, token| buf.push(token),
        )
    }

    /// 1回の反復サイクル内で `Emit(u32)` によりトークン列を段階的に確定させながら、
    /// `LPar` の枠内で反復を継続する（`max_iterations` の代わりに `drip_count` を上限とする）。
    pub fn run_sequence_with_lpar(&mut self, context: &[u32], drip_count: &LPar) -> SequenceExit {
        let seal = evaluate_tokens(SafetyScope::CoreExecution, context);
        if !seal.verify(SafetyScope::CoreExecution, digest_tokens(context)) {
            return SequenceExit::Break(Vec::new());
        }
        let mut working_context = context.to_vec();
        run_drip_sequence_sealed(
            drip_count.executions(),
            &seal,
            &mut working_context,
            |buf| self.drip.evaluate(buf),
            |buf, token| buf.push(token),
        )
    }
}

pub(crate) fn run_drip_sequence_sealed<S>(
    executions: impl Iterator<Item = ()>,
    seal: &SafetySeal,
    state: &mut S,
    mut evaluate: impl FnMut(&mut S) -> LoopDecision,
    mut on_emit: impl FnMut(&mut S, u32),
) -> SequenceExit {
    // 256段安全シールが未検証・改ざん・ブロック状態なら一切発話せず即座に沈黙（Break）する。
    if !seal.verify_active() {
        return SequenceExit::Break(Vec::new());
    }
    let mut emitted = Vec::new();
    for () in executions {
        if !seal.verify_active() {
            return SequenceExit::Break(Vec::new());
        }
        match evaluate(state) {
            LoopDecision::Continue => continue,
            LoopDecision::Emit(token) => {
                if !seal.verify_active() {
                    return SequenceExit::Break(Vec::new());
                }
                emitted.push(token);
                on_emit(state, token);
            }
            LoopDecision::Finish => return SequenceExit::Finished(emitted),
            LoopDecision::Return(token) => {
                if !seal.verify_active() {
                    return SequenceExit::Break(Vec::new());
                }
                emitted.push(token);
                on_emit(state, token);
                return SequenceExit::Finished(emitted);
            }
            LoopDecision::Break => return SequenceExit::Break(emitted),
        }
    }
    SequenceExit::Exhausted(emitted)
}
