use std::fs;
use std::path::PathBuf;

use loope::compiler::{
    BinaryGraphDb, CompileOptions, NodeKind, SourceItem, compile_items_to_binary,
    compile_paths_to_binary,
};
use loope::drip::ReevaluationPolicy;
use loope::graph_engine::{GraphEngine, GraphQueryConfig, make_parameters};
use loope::parameters::LPar;

fn temp_loope_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "loope-bin-{tag}-{}-{}.loope",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

#[test]
fn compiler_orders_related_nodes_locally_and_traverses_multilingually_without_top_k() {
    // 意図的に無関係な順番で日本語・英語・エンティティ共有アイテムを並べて渡す
    let items = vec![
        SourceItem {
            external_id: 1,
            kind: NodeKind::Concept,
            title: "火山".into(),
            body: "地下のマグマが噴火して溶岩を噴出する地形。".into(),
            prompt: String::new(),
            entity_keys: vec!["Q8072".into()],
            link_keys: vec!["マグマ".into(), "溶岩".into()],
            sequence_group: None,
        },
        SourceItem {
            external_id: 2,
            kind: NodeKind::Concept,
            title: "Violin Concerto".into(),
            body: "A classical concerto written for solo violin and symphony orchestra.".into(),
            prompt: String::new(),
            entity_keys: vec!["Q207628".into()],
            link_keys: vec!["Symphony Orchestra".into()],
            sequence_group: None,
        },
        SourceItem {
            external_id: 3,
            kind: NodeKind::Concept,
            title: "マグマ溜まり".into(),
            body: "火山の地下でマグマが蓄積する領域。噴火と溶岩の供給源。".into(),
            prompt: String::new(),
            entity_keys: vec!["Q8072".into(), "Q11457".into()],
            link_keys: vec!["火山".into()],
            sequence_group: None,
        },
        SourceItem {
            external_id: 4,
            kind: NodeKind::Concept,
            title: "Symphony Orchestra".into(),
            body: "An ensemble with violin, cello, woodwinds, and brass performing concertos."
                .into(),
            prompt: String::new(),
            entity_keys: vec!["Q207628".into(), "Q42998".into()],
            link_keys: vec!["Violin Concerto".into()],
            sequence_group: None,
        },
        SourceItem {
            external_id: 5,
            kind: NodeKind::Concept,
            title: "Volcano".into(),
            body: "Geological rupture where molten magma and lava erupt from beneath the crust."
                .into(),
            prompt: String::new(),
            // 日本語「火山」「マグマ溜まり」と同じ Wikidata Q-ID (Q8072) を共有！
            entity_keys: vec!["Q8072".into()],
            link_keys: vec!["Magma".into()],
            sequence_group: None,
        },
    ];

    let path = temp_loope_path("locality");
    let report = compile_items_to_binary(items, &path, CompileOptions::default()).unwrap();
    assert_eq!(report.format, "LOOPEB01");
    assert_eq!(report.nodes, 5);
    assert!(report.edges > 0);

    let db = BinaryGraphDb::open(&path).unwrap();
    assert_eq!(db.node_count(), 5);

    // 同じエンティティ Q8072 を共有する「火山」「マグマ溜まり」「Volcano」が
    // 言語を越えて同一カテゴリに集約され、物理的にも隣接（または近接）配置されることを確認
    let mut volcano_positions = Vec::new();
    let mut music_positions = Vec::new();
    for id in 0..db.node_count() as u32 {
        let node = db.node(id).unwrap();
        match node.external_id {
            1 | 3 | 5 => volcano_positions.push((id, node.category)),
            2 | 4 => music_positions.push((id, node.category)),
            _ => unreachable!(),
        }
    }
    assert_eq!(volcano_positions[0].1, volcano_positions[1].1);
    assert_eq!(volcano_positions[1].1, volcano_positions[2].1);
    assert_eq!(music_positions[0].1, music_positions[1].1);
    assert_ne!(volcano_positions[0].1, music_positions[0].1);

    // 物理配置の連続性チェック（火山グループ3件が連続インデックスに並んでいる）
    let mut v_ids: Vec<u32> = volcano_positions.iter().map(|(id, _)| *id).collect();
    v_ids.sort_unstable();
    assert_eq!(v_ids[2] - v_ids[0], 2);

    // 日本語クエリで「火山」に入り、関連エッジ・近接ウィンドウ経由で「マグマ溜まり」「Volcano」へ辿れる
    let engine = GraphEngine::new(&db);
    let params = make_parameters(3_000, 7.5).unwrap();
    let lpar: LPar = "6".parse().unwrap();
    let config = GraphQueryConfig {
        max_hops: 3,
        policy: ReevaluationPolicy {
            min_similarity_threshold: 0.25,
            max_anchor_weight: 0.65,
            style_weight: 0.20,
        },
        ..GraphQueryConfig::default()
    };

    let ja_out = engine.run("火山のマグマ噴火", &lpar, params, config);
    assert_eq!(ja_out.status, "Output");
    assert!(ja_out.visited.len() >= 2);
    let ja_titles: Vec<&str> = ja_out
        .visited
        .iter()
        .map(|v| v.payload.title.as_str())
        .collect();
    assert!(ja_titles.contains(&"火山") || ja_titles.contains(&"マグマ溜まり"));

    // 同じエンジン・同じバイナリDBで英語クエリもそのまま動作する
    let en_out = engine.run("violin symphony orchestra concerto", &lpar, params, config);
    assert_eq!(en_out.status, "Output");
    assert!(en_out.visited.len() >= 2);
    assert!(
        en_out
            .visited
            .iter()
            .all(|v| v.external_id == 2 || v.external_id == 4)
    );

    // 根拠のない未知語クエリは Break になる
    let unknown = engine.run("quantum unicorn hyperdrive nebula", &lpar, params, config);
    assert_eq!(unknown.status, "Break");
    assert!(unknown.visited.is_empty());

    fs::remove_file(&path).unwrap();
}

#[test]
fn compiler_reads_jsqnl_directly_and_supports_dynamic_inject() {
    let jsqnl_path = std::env::temp_dir().join(format!(
        "loope-fixture-{}-{}.jsqnl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let jsqnl_content = "\
-- JSQNL: 1
-- SCHEMA: wiki (archive_row INT PRIMARY KEY, name TEXT, description TEXT, abstract TEXT, main_entity JSON)
{\"archive_row\":9,\"name\":\"富士山 (曖昧さ回避)\",\"description\":\"ウィキメディアの曖昧さ回避ページ\",\"abstract\":\"富士山（ふじさん）。\",\"main_entity\":{\"identifier\":\"Q9999999\"}}
{\"archive_row\":10,\"name\":\"一銭硬貨\",\"description\":\"日本の旧通貨\",\"abstract\":\"一銭硬貨は1円の100分の1にあたる日本の補助貨幣である。\",\"main_entity\":{\"identifier\":\"Q11351979\"}}
{\"archive_row\":11,\"name\":\"日本銀行券\",\"description\":\"日本の紙幣\",\"abstract\":\"日本の法定通貨として発行される紙幣。\",\"main_entity\":{\"identifier\":\"Q11351979\"}}
";
    fs::write(&jsqnl_path, jsqnl_content).unwrap();

    let out_path = temp_loope_path("from-jsqnl");
    let report = compile_paths_to_binary(
        &[jsqnl_path.as_path()],
        &out_path,
        CompileOptions::default(),
    )
    .unwrap();
    assert_eq!(report.nodes, 2);
    assert_eq!(report.skipped_disambiguation, 1);

    // 動的 INJECT で新しいノードを追加し、ノード 0 と双方向リンクして再保存
    let mut db = BinaryGraphDb::open(&out_path).unwrap();
    let injected_id = db
        .inject_node(
            "LoopE自己紹介".into(),
            "私はLoopEです。関連グラフを辿って根拠のある応答を組み立てます。".into(),
            "あなたは誰ですか？".into(),
            NodeKind::Injected,
            &[0],
        )
        .unwrap();
    assert_eq!(injected_id, 2);
    db.save(&out_path).unwrap();

    // 再読み込みしても INJECT したノードが索引・関連エッジからそのまま引ける
    let reloaded = BinaryGraphDb::open(&out_path).unwrap();
    assert_eq!(reloaded.node_count(), 3);
    assert!(reloaded.edges_of(0).iter().any(|e| e.target == injected_id));

    let outcome = GraphEngine::new(&reloaded).run(
        "あなたは誰ですか？",
        &"4".parse().unwrap(),
        make_parameters(3_000, 7.0).unwrap(),
        GraphQueryConfig {
            max_hops: 2,
            policy: ReevaluationPolicy {
                min_similarity_threshold: 0.20,
                max_anchor_weight: 0.60,
                style_weight: 0.20,
            },
            ..GraphQueryConfig::default()
        },
    );
    assert_eq!(outcome.status, "Output");
    assert_eq!(outcome.visited[0].node_id, injected_id);
    assert_eq!(outcome.visited[0].payload.title, "LoopE自己紹介");

    fs::remove_file(&jsqnl_path).unwrap();
    fs::remove_file(&out_path).unwrap();
}
