use std::cell::Cell;
use std::convert::Infallible;
use std::io;

use loope::core::LoopDecision;
use loope::drip::DripStages;
use loope::inference::{DripContext, Inference, InferenceOutcome};
use loope::knowledge::{KnowledgeDb, KnowledgeRecord, LanguageCategoryDb, LoopeCodec, LoopeDb};
use loope::parameters::{EPar, GPar, JudgmentParameters, LPar};

type Record = KnowledgeRecord<u8, u8, u8, u8, u8>;
type Database = LoopeDb<u8, Record>;

// Fixed fixture data for this test only.
struct FixtureCodec;

impl LoopeCodec<Database> for FixtureCodec {
    fn decode(&self, bytes: &[u8]) -> io::Result<Database> {
        let (records, tail) = bytes.as_chunks::<6>();
        if !tail.is_empty() {
            return Err(io::Error::from(io::ErrorKind::InvalidData));
        }
        let mut database = Database::default();
        for &[key, data, vector, category, relations, metadata] in records {
            database.insert(
                key,
                Record {
                    data,
                    vector,
                    category,
                    relations,
                    metadata,
                },
            );
        }
        Ok(database)
    }

    fn encode(&self, database: &Database) -> io::Result<Vec<u8>> {
        Ok(database
            .iter()
            .flat_map(|(&key, record)| {
                [
                    key,
                    record.data,
                    record.vector,
                    record.category,
                    record.relations,
                    record.metadata,
                ]
            })
            .collect())
    }
}

fn fixture() -> Database {
    let mut database = Database::default();
    database.insert(
        1,
        Record {
            data: 10,
            vector: 5,
            category: 1,
            relations: 0,
            metadata: 2,
        },
    );
    database
}

#[test]
fn loope_file_round_trips_insertions_and_updates() -> io::Result<()> {
    let path = std::env::temp_dir().join(format!(
        "loope-round-trip-{}-{}.loope",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));

    let database = fixture();
    database.save(&path, &FixtureCodec)?;
    let mut updated = Database::load(&path, &FixtureCodec)?;
    assert_eq!(updated, database);

    let record =
        Record::with_generated_vector(12, 2, 1, 3, |data| Ok::<_, Infallible>(*data / 2)).unwrap();
    updated.insert(2, record);
    updated.get_mut(&1).unwrap().relations = 2;
    updated.save(&path, &FixtureCodec)?;
    let loaded = Database::load(&path, &FixtureCodec)?;
    std::fs::remove_file(&path)?;

    assert_eq!(loaded, updated);
    assert_eq!(loaded.lookup(&2).unwrap().unwrap().vector, 6);
    assert_eq!(loaded.lookup(&1).unwrap().unwrap().relations, 2);
    assert_eq!(
        updated
            .save(&path.with_extension("db"), &FixtureCodec)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidInput
    );
    Ok(())
}

struct Analysis {
    calls: Cell<usize>,
    selection: Option<u8>,
}

impl LanguageCategoryDb for Analysis {
    type Selection = u8;
    type Error = Infallible;

    fn lookup(&self, tokens: &[u32]) -> Result<Option<u8>, Infallible> {
        self.calls.set(self.calls.get() + 1);
        assert_eq!(tokens, [10]);
        Ok(self.selection)
    }
}

struct Drip {
    evaluations: usize,
    stop: Option<(usize, LoopDecision)>,
}

impl DripStages<DripContext<'_, u8, Record>> for Drip {
    type Comparison = u8;

    fn compare(&mut self, context: &DripContext<'_, u8, Record>) -> u8 {
        assert_eq!(*context.selection, 1);
        assert_eq!(context.tokens, [10]);
        assert_eq!(context.record.data, 10);
        assert_eq!(context.gyro.value(), 4.125);
        context.record.vector
    }

    fn generate_candidates(&mut self, vector: &u8, count: usize) -> Vec<u32> {
        assert_eq!((*vector, count), (5, 2));
        vec![u32::from(*vector), 42]
    }

    fn reevaluate(
        &mut self,
        _: &DripContext<'_, u8, Record>,
        _: &u8,
        candidates: &[u32],
    ) -> LoopDecision {
        assert_eq!(candidates, [5, 42]);
        self.evaluations += 1;
        match self.stop {
            Some((number, decision)) if number == self.evaluations => decision,
            _ => LoopDecision::Continue,
        }
    }
}

#[test]
fn parameters_preserve_ranges_and_exact_emotion_steps() {
    for value in [0, 1, 4_125, 10_000] {
        assert_eq!(EPar::from_milli(value).unwrap().milli(), value);
    }
    assert!(EPar::from_milli(10_001).is_err());
    for value in [0.0, 0.000_001, 10.0] {
        assert_eq!(GPar::new(value).unwrap().value(), value);
    }
    for invalid in [-0.1, 10.001, f64::NAN, f64::INFINITY] {
        assert!(GPar::new(invalid).is_err());
    }
    for invalid in ["", "-1", "0.5", " 1"] {
        assert!(invalid.parse::<LPar>().is_err());
    }
    assert_eq!("000".parse::<LPar>().unwrap().to_string(), "0");
}

fn run_inference(
    selection: Option<u8>,
    limit: &str,
    stop: Option<(usize, LoopDecision)>,
) -> (InferenceOutcome<(u32, u16)>, usize, usize) {
    let database = fixture();
    let analysis = Analysis {
        calls: Cell::new(0),
        selection,
    };
    let mut drip = Drip {
        evaluations: 0,
        stop,
    };
    let parameters = JudgmentParameters {
        emotion: EPar::from_milli(1_234).unwrap(),
        gyro: GPar::new(4.125).unwrap(),
    };
    let outcome = Inference {
        analysis: &analysis,
        database: &database,
        drip: &mut drip,
    }
    .run(
        &[10],
        2,
        &limit.parse().unwrap(),
        &parameters,
        |token, context, judgment| {
            assert_eq!(context.record.vector, 5);
            (token, judgment.emotion.milli())
        },
    )
    .unwrap();
    assert_eq!(database, fixture());
    (outcome, analysis.calls.get(), drip.evaluations)
}

#[test]
fn inference_uses_drip_count_independently_of_candidate_count() {
    assert_eq!(
        run_inference(Some(1), "100", None),
        (InferenceOutcome::DripCountExhausted, 1, 100)
    );
    let huge = "1000000000000000000000000000000000000000";
    assert_eq!(huge.parse::<LPar>().unwrap().to_string(), huge);
    assert_eq!(
        run_inference(Some(1), huge, Some((3, LoopDecision::Return(42)))),
        (InferenceOutcome::Output((42, 1_234)), 1, 3)
    );
    assert_eq!(
        run_inference(Some(1), "10", Some((2, LoopDecision::Break))),
        (InferenceOutcome::Break, 1, 2)
    );
}

#[test]
fn inference_skips_drip_if_count_or_knowledge_is_missing() {
    assert_eq!(
        run_inference(Some(1), "0", None),
        (InferenceOutcome::DripCountExhausted, 0, 0)
    );
    assert_eq!(
        run_inference(None, "4", None),
        (InferenceOutcome::NoSelection, 1, 0)
    );
    assert_eq!(
        run_inference(Some(99), "4", None),
        (InferenceOutcome::NoKnowledge, 1, 0)
    );
}

#[test]
fn finish_without_emitted_tokens_is_break_in_both_inference_apis() {
    let database = fixture();
    let analysis = Analysis {
        calls: Cell::new(0),
        selection: Some(1),
    };
    let parameters = JudgmentParameters {
        emotion: EPar::from_milli(1_234).unwrap(),
        gyro: GPar::new(4.125).unwrap(),
    };
    let limit: LPar = "4".parse().unwrap();
    let mut drip = Drip {
        evaluations: 0,
        stop: Some((1, LoopDecision::Finish)),
    };
    let single = Inference {
        analysis: &analysis,
        database: &database,
        drip: &mut drip,
    }
    .run(&[10], 2, &limit, &parameters, |token, _, _| token)
    .unwrap();
    let mut drip = Drip {
        evaluations: 0,
        stop: Some((1, LoopDecision::Finish)),
    };
    let sequence = Inference {
        analysis: &analysis,
        database: &database,
        drip: &mut drip,
    }
    .run_sequence(&[10], 2, &limit, &parameters, |tokens, _, _| tokens.to_vec())
    .unwrap();
    assert_eq!(single, InferenceOutcome::Break);
    assert_eq!(sequence, InferenceOutcome::Break);
}
