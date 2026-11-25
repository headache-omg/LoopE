use loope::core::{LoopDecision, LoopE};
use loope::drip::AttentionDrip;

const GOAL: u32 = 9;
const SINGLE_PASS: usize = 1;
const REPEATED: usize = 4;

struct Case {
    name: &'static str,
    edges: &'static [(u32, u32)],
    expected: Option<u32>,
}

const CASES: &[Case] = &[
    Case {
        name: "direct",
        edges: &[(0, GOAL)],
        expected: Some(GOAL),
    },
    Case {
        name: "three hops",
        edges: &[(0, 1), (1, 2), (2, GOAL)],
        expected: Some(GOAL),
    },
    Case {
        name: "dead end",
        edges: &[(0, 1)],
        expected: None,
    },
    Case {
        name: "cycle",
        edges: &[(0, 1), (1, 0)],
        expected: None,
    },
    Case {
        name: "beyond limit",
        edges: &[(0, 1), (1, 2), (2, 3), (3, 4), (4, GOAL)],
        expected: Some(GOAL),
    },
];

// Each fixture node has at most one outgoing edge.
struct Walk<'a> {
    edges: &'a [(u32, u32)],
    current: u32,
    evaluations: &'a mut usize,
}

impl AttentionDrip for Walk<'_> {
    fn evaluate(&mut self, context: &[u32]) -> LoopDecision {
        *self.evaluations += 1;
        let Some(&(_, next)) = self.edges.iter().find(|&&(from, _)| from == self.current) else {
            return LoopDecision::Break;
        };

        self.current = next;
        if context == [next] {
            return LoopDecision::Return(next);
        }
        LoopDecision::Continue
    }
}

fn run(case: &Case, limit: usize) -> (Option<u32>, usize) {
    let mut evaluations = 0;
    let walk = Walk {
        edges: case.edges,
        current: 0,
        evaluations: &mut evaluations,
    };
    let token = LoopE::new(walk, limit).run(&[GOAL]);
    (token, evaluations)
}

fn main() {
    println!(
        "{:<14} {:<10} {:<22} limit 4 (token, calls)",
        "case", "expected", "limit 1 (token, calls)"
    );
    for case in CASES {
        println!(
            "{:<14} {:<10} {:<22} {:?}",
            case.name,
            format!("{:?}", case.expected),
            format!("{:?}", run(case, SINGLE_PASS)),
            run(case, REPEATED)
        );
    }
}

#[test]
fn reports_results_and_evaluation_costs() {
    let results: Vec<_> = CASES
        .iter()
        .map(|case| (run(case, SINGLE_PASS), run(case, REPEATED)))
        .collect();

    assert_eq!(
        results,
        [
            ((Some(GOAL), 1), (Some(GOAL), 1)),
            ((None, 1), (Some(GOAL), 3)),
            ((None, 1), (None, 2)),
            ((None, 1), (None, 4)),
            ((None, 1), (None, 4)),
        ]
    );
}
