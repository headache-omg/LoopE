use loope::compiler::{
    CompileOptions, MemoryBank, MountLang, NodeKind, SourceItem, compile_items_to_binary,
};
use loope::graph_engine::{GraphEngine, GraphQueryConfig, make_parameters};

fn item(id: u64, kind: NodeKind, head: &str, body: &str) -> SourceItem {
    SourceItem {
        external_id: id,
        kind,
        title: head.to_owned(),
        prompt: head.to_owned(),
        body: body.to_owned(),
        entity_keys: Vec::new(),
        link_keys: Vec::new(),
        sequence_group: None,
    }
}

fn with_engine(items: Vec<SourceItem>, check: impl FnOnce(GraphEngine<'_>)) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("evidence.loope");
    compile_items_to_binary(
        items,
        &path,
        CompileOptions {
            format_v4: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut bank = MemoryBank::default();
    bank.mount_base_file_with_lang("evidence", &path, MountLang::Any)
        .unwrap();
    check(GraphEngine::new(&bank));
}

#[test]
fn source_questions_must_support_the_requested_lookup() {
    let source = "果実コンピュータの製品に採用されなかった色はどれですか。";
    with_engine(
        vec![item(1, NodeKind::Concept, source, "キウイ")],
        |engine| {
            let lpar = "6".parse().unwrap();
            let par = make_parameters(3500, 7.0).unwrap();
            let config = GraphQueryConfig::default();
            let (out, trace) =
                engine.run_cancellation("果実コンピュータとは？", &lpar, par, config);
            assert_eq!(out.status, "Break", "{:?}", out.steps);
            assert!(out.assembled_text.is_empty() && !trace.solved);
            let (same, trace) = engine.run_cancellation(source, &lpar, par, config);
            assert!(trace.solved && same.assembled_text.contains("キウイ"));
        },
    );
}

#[test]
fn symbol_lookup_checks_literal_spelling_and_qualifier_in_the_same_record() {
    with_engine(
        vec![
            item(
                1,
                NodeKind::Concept,
                "Nearest shared branch",
                "A nearest shared branch of a tree.",
            ),
            item(
                2,
                NodeKind::Concept,
                "Rust helper",
                "File src/nearest_shared_branch.rs contains the implementation.",
            ),
            item(
                3,
                NodeKind::Concept,
                "Python helper",
                "File src/nearest_shared_branch.py contains the implementation.",
            ),
        ],
        |engine| {
            let lpar = "6".parse().unwrap();
            let par = make_parameters(3500, 7.0).unwrap();
            let config = GraphQueryConfig::default();
            let (out, _) =
                engine.run_cancellation("Rust nearest_shared_branch", &lpar, par, config);
            assert_eq!(
                out.visited
                    .iter()
                    .map(|v| v.external_id)
                    .collect::<Vec<_>>(),
                vec![2]
            );
            assert_eq!(out.visited[0].via, "entry-exact-identifier");
            assert!(out.assembled_text.contains("src/nearest_shared_branch.rs"));
            let (unknown, trace) =
                engine.run_cancellation("Java nearest_shared_branch", &lpar, par, config);
            assert!(unknown.assembled_text.is_empty() && !trace.solved);
        },
    );
}

#[test]
fn cancellation_preserves_the_original_dialogue_reply() {
    let reply = "My name is Aria. I can help with the museum tour.";
    with_engine(
        vec![item(1, NodeKind::Dialogue, "Who are you?", reply)],
        |engine| {
            let (out, trace) = engine.run_cancellation(
                "Who are you?",
                &"6".parse().unwrap(),
                make_parameters(3500, 7.0).unwrap(),
                GraphQueryConfig::default(),
            );
            assert_eq!(out.assembled_text, reply);
            assert_eq!(trace.conclusion_sentence, reply);
        },
    );
}

#[test]
fn bare_headword_does_not_choose_between_indistinguishable_senses() {
    with_engine(
        vec![
            item(
                1,
                NodeKind::Concept,
                "Mercury (planet)",
                "Mercury is a planet orbiting the sun.",
            ),
            item(
                2,
                NodeKind::Concept,
                "Mercury (element)",
                "Mercury is a metallic element.",
            ),
        ],
        |engine| {
            let lpar = "6".parse().unwrap();
            let par = make_parameters(3500, 7.0).unwrap();
            let config = GraphQueryConfig::default();
            let (out, _) = engine.run_cancellation("Mercury", &lpar, par, config);
            assert_eq!(out.status, "Break", "{:?}", out.steps);
            assert!(out.steps.iter().any(|s| s.via == "ambiguous-title"));
            let qualified = engine.run("Mercury element", &lpar, par, config);
            assert!(
                qualified.assembled_text.contains("metallic element"),
                "{:?}",
                qualified.steps
            );
        },
    );
}

#[test]
fn a_bare_headword_is_not_a_request_for_an_extended_title_in_v3_or_v4() {
    for format_v4 in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("encyclopedia.loope");
        let items = vec![
            item(
                1,
                NodeKind::Concept,
                "Think tank",
                "A think tank conducts research.",
            ),
            item(
                2,
                NodeKind::Concept,
                "根拠に基づく実践",
                "研究成果を現場で活かす方法。",
            ),
        ];
        compile_items_to_binary(
            items,
            &path,
            CompileOptions {
                format_v4,
                ..Default::default()
            },
        )
        .unwrap();
        let mut bank = MemoryBank::default();
        bank.mount_base_file_with_lang("reference", &path, MountLang::Any)
            .unwrap();
        let engine = GraphEngine::new(&bank);
        let lpar = "6".parse().unwrap();
        let par = make_parameters(3500, 7.0).unwrap();
        let config = GraphQueryConfig::default();
        for word in ["Think", "根拠"] {
            let (out, _) = engine.run_cancellation(word, &lpar, par, config);
            assert!(out.assembled_text.is_empty(), "{word}: {:?}", out.steps);
        }
        let (full, _) = engine.run_cancellation("Think tank", &lpar, par, config);
        assert!(full.assembled_text.contains("research"), "{:?}", full.steps);
    }
}
