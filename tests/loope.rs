use loope::core::{LoopDecision, LoopE};
use loope::drip::{AttentionDrip, DripStages};

struct ScriptedDrip<'a> {
    decisions: std::slice::Iter<'a, LoopDecision>,
    contexts: &'a mut Vec<Vec<u32>>,
}

impl AttentionDrip for ScriptedDrip<'_> {
    fn evaluate(&mut self, context: &[u32]) -> LoopDecision {
        self.contexts.push(context.to_vec());
        *self.decisions.next().expect("unexpected iteration")
    }
}

fn run_script(decisions: &[LoopDecision], max_iterations: usize) -> (Option<u32>, Vec<Vec<u32>>) {
    let mut contexts = Vec::new();
    let drip = ScriptedDrip {
        decisions: decisions.iter(),
        contexts: &mut contexts,
    };
    let result = LoopE::new(drip, max_iterations).run(&[10, 20]);
    (result, contexts)
}

#[test]
fn continue_reuses_the_same_evaluator_and_return_exits_immediately() {
    let (result, contexts) = run_script(&[LoopDecision::Continue, LoopDecision::Return(42)], 5);

    assert_eq!(result, Some(42));
    assert_eq!(contexts, [vec![10, 20], vec![10, 20]]);
}

#[test]
fn break_exits_without_a_token() {
    let (result, contexts) = run_script(&[LoopDecision::Break], 5);

    assert_eq!(result, None);
    assert_eq!(contexts.len(), 1);
}

#[test]
fn iteration_limit_bounds_repeated_continue() {
    let (result, contexts) = run_script(&[LoopDecision::Continue; 2], 2);

    assert_eq!(result, None);
    assert_eq!(contexts.len(), 2);
}

#[test]
fn zero_limit_skips_evaluation() {
    assert_eq!(run_script(&[], 0), (None, Vec::new()));
}

struct RecordingStages(Vec<&'static str>);

impl AttentionDrip for &mut RecordingStages {
    fn evaluate(&mut self, context: &[u32]) -> LoopDecision {
        self.evaluate_candidates(context, 2)
    }
}

impl DripStages for RecordingStages {
    type Comparison = Vec<u32>;

    fn compare(&mut self, context: &[u32]) -> Self::Comparison {
        self.0.push("compare");
        context.to_vec()
    }

    fn generate_candidates(&mut self, comparison: &Self::Comparison, count: usize) -> Vec<u32> {
        self.0.push("generate");
        assert_eq!(comparison, &[10, 20, 30]);
        assert_eq!(count, 2);
        vec![40, 50]
    }

    fn reevaluate(
        &mut self,
        context: &[u32],
        comparison: &Self::Comparison,
        candidates: &[u32],
    ) -> LoopDecision {
        self.0.push("reevaluate");
        assert_eq!(context, &[10, 20, 30]);
        assert_eq!(comparison, context);
        assert_eq!(candidates, &[40, 50]);
        LoopDecision::Return(50)
    }
}

#[test]
fn drip_passes_comparison_and_candidates_to_reevaluation_in_order() {
    let mut stages = RecordingStages(Vec::new());

    assert_eq!(LoopE::new(&mut stages, 1).run(&[10, 20, 30]), Some(50));
    assert_eq!(stages.0, ["compare", "generate", "reevaluate"]);
}

#[test]
fn emit_accumulates_tokens_across_iterations_until_finish() {
    use loope::core::SequenceExit;

    let mut contexts = Vec::new();
    let decisions = [
        LoopDecision::Emit(30),
        LoopDecision::Continue,
        LoopDecision::Emit(40),
        LoopDecision::Finish,
    ];
    let drip = ScriptedDrip {
        decisions: decisions.iter(),
        contexts: &mut contexts,
    };

    let exit = LoopE::new(drip, 6).run_sequence(&[10, 20]);
    assert_eq!(exit, SequenceExit::Finished(vec![30, 40]));
    assert_eq!(
        contexts,
        [
            vec![10, 20],
            vec![10, 20, 30],
            vec![10, 20, 30],
            vec![10, 20, 30, 40],
        ]
    );
}

#[test]
fn sequence_respects_lpar_and_return_compatibility() {
    use loope::core::SequenceExit;
    use loope::parameters::LPar;

    // Return(u32) works as emit-and-finish inside run_sequence_with_lpar.
    let mut contexts = Vec::new();
    let decisions = [LoopDecision::Emit(1), LoopDecision::Return(2)];
    let drip = ScriptedDrip {
        decisions: decisions.iter(),
        contexts: &mut contexts,
    };
    let lpar: LPar = "10".parse().unwrap();
    let exit = LoopE::new(drip, 0).run_sequence_with_lpar(&[0], &lpar);
    assert_eq!(exit, SequenceExit::Finished(vec![1, 2]));

    // LPar exhaustion preserves emitted tokens and reports Exhausted.
    let mut contexts = Vec::new();
    let decisions = [LoopDecision::Emit(7), LoopDecision::Emit(8)];
    let drip = ScriptedDrip {
        decisions: decisions.iter(),
        contexts: &mut contexts,
    };
    let tight: LPar = "2".parse().unwrap();
    let exit = LoopE::new(drip, 10).run_sequence_with_lpar(&[0], &tight);
    assert_eq!(exit, SequenceExit::Exhausted(vec![7, 8]));

    // Break mid-sequence preserves emitted tokens and stops immediately.
    let mut contexts = Vec::new();
    let decisions = [LoopDecision::Emit(9), LoopDecision::Break];
    let drip = ScriptedDrip {
        decisions: decisions.iter(),
        contexts: &mut contexts,
    };
    let exit = LoopE::new(drip, 5).run_sequence(&[0]);
    assert_eq!(exit, SequenceExit::Break(vec![9]));
    assert_eq!(contexts.len(), 2);

    // Legacy LoopE::run returns the last emitted token on Finish.
    let (legacy_result, _) = run_script(
        &[
            LoopDecision::Emit(11),
            LoopDecision::Emit(22),
            LoopDecision::Finish,
        ],
        5,
    );
    assert_eq!(legacy_result, Some(22));
}
