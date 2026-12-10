use std::fs;
use std::path::PathBuf;

use loope::compiler::{
    BinaryGraphDb, BinaryPreLearner, CompileOptions, CrossLink, EdgeKind, MemoryBank, MountLang,
    MountRole, NodeKind, OverlayPostLearner, PostLearnInput, PreLearnInput, SourceItem,
    compile_items_to_binary,
};
use loope::drip::ReevaluationPolicy;
use loope::graph_engine::{GraphEngine, GraphQueryConfig, make_parameters};
use loope::learning::{PostLearning, PreLearning};
use loope::parameters::LPar;

fn temp_path(tag: &str, ext: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "loope-v2-{tag}-{}-{}.{ext}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

#[test]
fn compiler_supports_configurable_dimensions_locality_ordering_and_on_demand_reads() {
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
            entity_keys: vec!["Q8072".into()],
            link_keys: vec!["Magma".into()],
            sequence_group: None,
        },
    ];

    // 512D 非量子化 f32 でコンパイルし、オンデマンド読み込みで検証
    let path_512 = temp_path("512d", "loope");
    let opts_512 = CompileOptions {
        dimensions: 512,
        ..CompileOptions::default()
    };
    let report = compile_items_to_binary(items.clone(), &path_512, opts_512).unwrap();
    assert_eq!(report.format, "LOOPEB03");
    assert_eq!(report.dimensions, 512);
    assert_eq!(report.nodes, 5);
    assert!(report.categories >= 2);

    let header = BinaryGraphDb::inspect_header(&path_512).unwrap();
    assert_eq!(header.dimensions, 512);
    assert_eq!(header.node_count, 5);

    let db = BinaryGraphDb::open(&path_512).unwrap();
    assert!(!db.is_editable());
    assert_eq!(db.dimensions(), 512);
    assert_eq!(db.vector(0).unwrap().len(), 512);

    // 共有エンティティ Q8072 の3ノードが同一カテゴリ・連続 NodeId に物理配置されている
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
    let mut v_ids: Vec<u32> = volcano_positions.iter().map(|(id, _)| *id).collect();
    v_ids.sort_unstable();
    assert_eq!(v_ids[2] - v_ids[0], 2);

    // 次元数不一致（256D vs 512D）のマウントは拒否される
    let path_256 = temp_path("256d", "loope");
    compile_items_to_binary(items, &path_256, CompileOptions::default()).unwrap();
    let mut bank = MemoryBank::default();
    bank.mount_base_file("wiki512", &path_512).unwrap();
    assert!(bank.mount_base_file("wiki256", &path_256).is_err());

    // 非Top-K 探索（日本語・英語・未知語Break）
    let engine = GraphEngine::new(&bank);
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
    assert_eq!(ja_out.dimensions, 512);
    assert!(ja_out.visited.len() >= 2);
    assert!(ja_out.visited.iter().all(|v| v.db_role == MountRole::Base));

    let en_out = engine.run("violin symphony orchestra concerto", &lpar, params, config);
    assert_eq!(en_out.status, "Output");
    assert!(en_out.visited.len() >= 2);
    assert!(
        en_out
            .visited
            .iter()
            .all(|v| v.external_id == 2 || v.external_id == 4)
    );

    let unknown = engine.run("quantum unicorn hyperdrive nebula", &lpar, params, config);
    assert_eq!(unknown.status, "Break");
    assert!(unknown.visited.is_empty());

    fs::remove_file(&path_512).unwrap();
    fs::remove_file(&path_256).unwrap();
}

#[test]
fn pre_learning_base_and_post_learning_overlay_mount_and_traverse_together() {
    let jsqnl_path = temp_path("fixture", "jsqnl");
    let jsqnl_content = "\
-- JSQNL: 1
-- SCHEMA: wiki (archive_row INT PRIMARY KEY, name TEXT, description TEXT, abstract TEXT, main_entity JSON)
{\"archive_row\":9,\"name\":\"富士山 (曖昧さ回避)\",\"description\":\"ウィキメディアの曖昧さ回避ページ\",\"abstract\":\"富士山（ふじさん）。\",\"main_entity\":{\"identifier\":\"Q9999999\"}}
{\"archive_row\":10,\"name\":\"一銭硬貨\",\"description\":\"日本の旧通貨\",\"abstract\":\"一銭硬貨は1円の100分の1にあたる日本の補助貨幣である。\",\"main_entity\":{\"identifier\":\"Q11351979\"}}
{\"archive_row\":11,\"name\":\"日本銀行券\",\"description\":\"日本の紙幣\",\"abstract\":\"日本の法定通貨として発行される紙幣。\",\"main_entity\":{\"identifier\":\"Q11351979\"}}
";
    fs::write(&jsqnl_path, jsqnl_content).unwrap();

    // 1. PreLearning で読み取り専用の既存記憶DBを構築（曖昧さ回避を自動除外）
    let mut base_path = temp_path("base", "loope");
    let mut pre = BinaryPreLearner::default();
    pre.pre_learn(
        &mut base_path,
        PreLearnInput {
            sources: vec![jsqnl_path.clone()],
            options: CompileOptions::default(),
            profile: None,
        },
    )
    .unwrap();
    let report = pre.last_report.as_ref().unwrap();
    assert_eq!(report.nodes, 2);
    assert_eq!(report.skipped_disambiguation, 1);

    let base_bytes_before = fs::read(&base_path).unwrap();

    // 2. 既存記憶DB（read-only）＋ 追加記憶DB（overlay）を同時マウントし、PostLearning で追記
    let overlay_path = temp_path("overlay", "loope");
    let mut bank = MemoryBank::default();
    bank.mount_base_file("jawiki", &base_path).unwrap();
    bank.mount_overlay_file("user-memory", &overlay_path)
        .unwrap();

    let mut post = OverlayPostLearner::default();
    post.post_learn(
        &mut bank,
        PostLearnInput {
            title: "一銭硬貨の収集メモ".into(),
            body: "明治期の竜一銭銅貨は状態によって希少価値が高い。".into(),
            prompt: "一銭硬貨の収集について".into(),
            kind: NodeKind::Injected,
            local_links: Vec::new(),
            cross_links: vec![CrossLink {
                target_db: "jawiki".into(),
                target_node_id: 0,
            }],
        },
    )
    .unwrap();
    assert_eq!(post.last_node_id, Some(0));

    // 既存記憶DBは1バイトも書き換わっていないことを保証
    assert_eq!(fs::read(&base_path).unwrap(), base_bytes_before);
    assert!(overlay_path.exists());

    // 3. 再マウントしても既存記憶DBと追加記憶DBがクロスリンク経由で横断探索できる
    let mut reloaded_bank = MemoryBank::default();
    reloaded_bank.mount_base_file("jawiki", &base_path).unwrap();
    reloaded_bank
        .mount_overlay_file("user-memory", &overlay_path)
        .unwrap();

    let engine = GraphEngine::new(&reloaded_bank);
    let outcome = engine.run(
        "一銭硬貨 竜一銭銅貨 収集",
        &"6".parse().unwrap(),
        make_parameters(3_000, 5.0).unwrap(),
        GraphQueryConfig {
            max_hops: 3,
            policy: ReevaluationPolicy {
                min_similarity_threshold: 0.15,
                max_anchor_weight: 0.40,
                style_weight: 0.20,
            },
            ..GraphQueryConfig::default()
        },
    );
    assert_eq!(outcome.status, "Output");
    assert!(
        outcome
            .visited
            .iter()
            .any(|v| v.db_role == MountRole::Overlay)
    );
    assert!(outcome.visited.iter().any(|v| v.db_role == MountRole::Base));

    // L-par = 0 では即 DripCountExhausted
    let exhausted = engine.run(
        "一銭硬貨",
        &"0".parse().unwrap(),
        make_parameters(3_000, 7.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(exhausted.status, "DripCountExhausted");

    fs::remove_file(&jsqnl_path).unwrap();
    fs::remove_file(&base_path).unwrap();
    fs::remove_file(&overlay_path).unwrap();
}

#[test]
fn epar_selects_matching_energy_node_across_local_neighbors() {
    let mut bank = MemoryBank::with_dimensions(256).unwrap();
    bank.mount_overlay_memory("overlay").unwrap();
    let mut post = OverlayPostLearner::default();

    // ルートノード（0）に、落ち着いたノード（1）と高エネルギーノード（2）を両方リンク
    post.post_learn(
        &mut bank,
        PostLearnInput {
            title: "火山の基礎".into(),
            body: "火山の噴火とマグマの解説。".into(),
            prompt: String::new(),
            kind: NodeKind::Concept,
            local_links: Vec::new(),
            cross_links: Vec::new(),
        },
    )
    .unwrap();
    post.post_learn(
        &mut bank,
        PostLearnInput {
            title: "火山の静かな説明".into(),
            body: "火山のマグマ活動は地質学的に記録されている。".into(),
            prompt: String::new(),
            kind: NodeKind::Concept,
            local_links: vec![0],
            cross_links: Vec::new(),
        },
    )
    .unwrap();
    post.post_learn(
        &mut bank,
        PostLearnInput {
            title: "火山の大迫力！".into(),
            body: "火山のマグマ噴火は本当にすごい！！感動的だ！！！".into(),
            prompt: String::new(),
            kind: NodeKind::Concept,
            local_links: vec![0],
            cross_links: Vec::new(),
        },
    )
    .unwrap();

    let engine = GraphEngine::new(&bank);
    let config = GraphQueryConfig {
        max_hops: 2,
        policy: ReevaluationPolicy {
            min_similarity_threshold: 0.15,
            max_anchor_weight: 0.50,
            style_weight: 0.60,
        },
        ..GraphQueryConfig::default()
    };
    let lpar: LPar = "4".parse().unwrap();

    let calm = engine.run(
        "火山の基礎 マグマ",
        &lpar,
        make_parameters(1_500, 5.0).unwrap(),
        config,
    );
    let excited = engine.run(
        "火山の基礎 マグマ",
        &lpar,
        make_parameters(9_500, 5.0).unwrap(),
        config,
    );

    assert_eq!(calm.status, "Output");
    assert_eq!(excited.status, "Output");
    assert_eq!(calm.visited.len(), 2);
    assert_eq!(excited.visited.len(), 2);
    assert_eq!(calm.visited[1].payload.title, "火山の静かな説明");
    assert_eq!(excited.visited[1].payload.title, "火山の大迫力！");
}

#[test]
fn language_routing_separates_ja_and_en_mounted_dbs() {
    let ja_items = vec![SourceItem {
        external_id: 1,
        kind: NodeKind::Concept,
        title: "Who Are You (テレビドラマ)".into(),
        body: "タイのテレビドラマ。".into(),
        prompt: String::new(),
        entity_keys: Vec::new(),
        link_keys: vec!["Who Are You".into()],
        sequence_group: None,
    }];
    let en_items = vec![SourceItem {
        external_id: 2,
        kind: NodeKind::Dialogue,
        title: "Who are you?".into(),
        body: "I am an English dialogue assistant.".into(),
        prompt: "Who are you?".into(),
        entity_keys: Vec::new(),
        link_keys: Vec::new(),
        sequence_group: None,
    }];

    let ja_path = temp_path("lang-ja", "loope");
    let en_path = temp_path("lang-en", "loope");
    compile_items_to_binary(ja_items, &ja_path, CompileOptions::default()).unwrap();
    compile_items_to_binary(en_items, &en_path, CompileOptions::default()).unwrap();

    let mut bank = MemoryBank::default();
    bank.mount_base_file_with_lang("jawiki", &ja_path, MountLang::Ja)
        .unwrap();
    bank.mount_base_file_with_lang("en-dialogue", &en_path, MountLang::En)
        .unwrap();

    let engine = GraphEngine::new(&bank);
    let lpar: LPar = "4".parse().unwrap();
    let params = make_parameters(3_000, 7.0).unwrap();
    let config = GraphQueryConfig::default();

    // 英語クエリ "Who are you" は en-dialogue にのみルーティングされ、jawiki のドラマ記事に誤爆しない
    let en_res = engine.run("Who are you", &lpar, params, config);
    assert_eq!(en_res.status, "Output");
    assert_eq!(en_res.detected_language, MountLang::En);
    assert_eq!(en_res.visited[0].db_name, "en-dialogue");

    // 日本語クエリ "タイのテレビドラマ" は jawiki にのみルーティングされる
    let ja_res = engine.run("タイのテレビドラマ", &lpar, params, config);
    assert_eq!(ja_res.status, "Output");
    assert_eq!(ja_res.detected_language, MountLang::Ja);
    assert_eq!(ja_res.visited[0].db_name, "jawiki");

    fs::remove_file(&ja_path).unwrap();
    fs::remove_file(&en_path).unwrap();
}

#[test]
fn supervised_jsqnl_filters_low_quality_and_applies_teacher_category_and_emotion() {
    use loope::teacher::parse_teacher_label;

    let parsed = parse_teacher_label(
        r#"{"category":"地理/山岳","concepts":["活火山","標高3776m"],"emotion_milli":2100,"quality":5}"#,
    )
    .unwrap();
    assert_eq!(parsed.category, "地理/山岳");
    assert_eq!(parsed.emotion_milli, 2100);
    assert_eq!(parsed.quality, 5);

    let jsqnl_path = temp_path("supervised", "jsqnl");
    let content = "\
-- JSQNL: 1
{\"supervised_v1\":true,\"external_id\":1,\"kind\":\"Dialogue\",\"title\":\"こんにちは\",\"prompt\":\"こんにちは\",\"body\":\"そうですね...\",\"supervised_category\":\"日常/挨拶\",\"concepts\":[\"挨拶\"],\"emotion_milli\":2000,\"quality\":1}
{\"supervised_v1\":true,\"external_id\":2,\"kind\":\"Dialogue\",\"title\":\"こんにちは\",\"prompt\":\"こんにちは\",\"body\":\"こんにちは！今日もいい天気ですね！\",\"supervised_category\":\"日常/挨拶\",\"concepts\":[\"挨拶\",\"会話開始\"],\"emotion_milli\":7200,\"quality\":5}
";
    fs::write(&jsqnl_path, content).unwrap();

    let mut out_path = temp_path("supervised-out", "loope");
    let mut pre = BinaryPreLearner::default();
    pre.pre_learn(
        &mut out_path,
        PreLearnInput {
            sources: vec![jsqnl_path.clone()],
            options: CompileOptions {
                min_quality: 3,
                ..CompileOptions::default()
            },
            profile: None,
        },
    )
    .unwrap();

    let db = BinaryGraphDb::open(&out_path).unwrap();
    // quality=1 のノイズ行は除外され、quality=5 の行だけが教師の emotion_milli=7200 付きで残る
    assert_eq!(db.node_count(), 1);
    assert_eq!(db.node(0).unwrap().energy_milli, 7200);

    fs::remove_file(&jsqnl_path).unwrap();
    fs::remove_file(&out_path).unwrap();
}

#[test]
fn compiler_profile_and_teacher_patch_improve_paraphrase_recall_and_filter_noise() {
    use loope::compiler::{CompilerProfile, ConceptRule, compile_items_to_binary_with_profile};
    use loope::teacher::{EmotionMarkerPatch, TeacherPatch, TermWeightPatch, apply_teacher_patch};

    let items = vec![
        SourceItem {
            external_id: 101,
            kind: NodeKind::Dialogue,
            title: "ビットコインの話しよう".into(),
            prompt: "ビットコイン買っていますか？".into(),
            body: "ビットコインは持っていませんが興味はあります。".into(),
            entity_keys: Vec::new(),
            link_keys: Vec::new(),
            sequence_group: Some("s1".into()),
        },
        SourceItem {
            external_id: 102,
            kind: NodeKind::Dialogue,
            title: "暗号資産の仕組み".into(),
            prompt: "暗号資産について教えて".into(),
            body: "ブロックチェーンで取引履歴を分散管理します。".into(),
            entity_keys: Vec::new(),
            link_keys: Vec::new(),
            sequence_group: Some("s2".into()),
        },
        SourceItem {
            external_id: 103,
            kind: NodeKind::Dialogue,
            title: "低品質相槌".into(),
            prompt: "今日はいい天気ですね".into(),
            body: "そうですね...".into(),
            entity_keys: Vec::new(),
            link_keys: Vec::new(),
            sequence_group: Some("s3".into()),
        },
    ];

    // 1. 教師なしベースラインでは「仮想通貨」は原文に無いため Break、ノイズ相槌も残る
    let base_path = temp_path("profile-base", "loope");
    let base_rep = compile_items_to_binary_with_profile(
        items.clone(),
        &base_path,
        CompileOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(base_rep.nodes, 3);

    let mut base_bank = MemoryBank::default();
    base_bank
        .mount_base_file_with_lang("base", &base_path, MountLang::Ja)
        .unwrap();
    let base_engine = GraphEngine::new(&base_bank);
    let lpar: LPar = "6".parse().unwrap();
    let params = make_parameters(3_500, 7.5).unwrap();
    let base_res = base_engine.run("仮想通貨", &lpar, params, GraphQueryConfig::default());
    assert_eq!(base_res.status, "Break");

    // 2. 教師プロファイルへパッチを適用して再コンパイル（全件 Rust ネイティブ実行）
    let mut profile = CompilerProfile::default();
    let patch = TeacherPatch {
        add_concept_rules: vec![ConceptRule {
            canonical: "金融/仮想通貨".into(),
            triggers: vec![
                "ビットコイン".into(),
                "暗号資産".into(),
                "仮想通貨".into(),
                "ブロックチェーン".into(),
            ],
            weight: 8.5,
        }],
        add_stop_terms: vec!["話しよう".into()],
        term_weights: vec![TermWeightPatch {
            term: "ビットコイン".into(),
            multiplier: 1.8,
        }],
        add_noise_phrases: vec!["そうですね".into()],
        add_emotion_markers: vec![EmotionMarkerPatch {
            marker: "興味".into(),
            delta: 2_500,
        }],
        ..TeacherPatch::default()
    };
    apply_teacher_patch(&mut profile, &patch);

    let cal_path = temp_path("profile-cal", "loope");
    let cal_rep = compile_items_to_binary_with_profile(
        items,
        &cal_path,
        CompileOptions::default(),
        Some(&profile),
    )
    .unwrap();
    // ノイズ相槌「そうですね...」が除外され、2ノードのみ残る
    assert_eq!(cal_rep.nodes, 2);

    let mut cal_bank = MemoryBank::default();
    cal_bank
        .mount_base_file_with_lang("cal", &cal_path, MountLang::Ja)
        .unwrap();
    let cal_engine = GraphEngine::new(&cal_bank);
    let cal_res = cal_engine.run("仮想通貨", &lpar, params, GraphQueryConfig::default());
    assert_eq!(cal_res.status, "Output");
    assert_eq!(cal_res.visited.len(), 2);
    // 感情語辞書「興味」により energy_milli が底上げされている
    assert!(cal_res.visited.iter().any(|v| v.energy_milli >= 4_500));

    fs::remove_file(&base_path).unwrap();
    fs::remove_file(&cal_path).unwrap();
}

#[test]
fn two_level_category_partition_icf_routing_prevents_cross_category_collisions_and_breaks_unknowns()
{
    use loope::compiler::{CompilerProfile, ConceptRule, compile_items_to_binary_with_profile};

    let items = vec![
        SourceItem {
            external_id: 1,
            kind: NodeKind::Dialogue,
            title: "日本酒が好き".into(),
            prompt: "最近ハマってるお酒は何ですか？".into(),
            body: "最近は日本酒にハマってるんだ。香り豊かで美味しいよ。".into(),
            entity_keys: vec!["cat:飲食/酒類".into()],
            link_keys: Vec::new(),
            sequence_group: Some("g1".into()),
        },
        SourceItem {
            external_id: 2,
            kind: NodeKind::Dialogue,
            title: "焼酎と日本酒".into(),
            prompt: "焼酎も飲みますか？".into(),
            body: "焼酎や日本酒などのお酒を季節ごとに楽しむのが好きです。".into(),
            entity_keys: vec!["cat:飲食/酒類".into()],
            link_keys: Vec::new(),
            sequence_group: Some("g1".into()),
        },
        SourceItem {
            external_id: 3,
            kind: NodeKind::Dialogue,
            title: "宝塚歌劇団にハマってる".into(),
            prompt: "最近ハマってるのが宝塚歌劇団なんだけど".into(),
            body: "宝塚歌劇団の舞台は華やかでハマってる人が多いですよね。".into(),
            entity_keys: vec!["cat:エンタメ/演劇".into()],
            link_keys: Vec::new(),
            sequence_group: Some("g2".into()),
        },
        SourceItem {
            external_id: 4,
            kind: NodeKind::Dialogue,
            title: "書店の減少".into(),
            prompt: "書店が減少している原因は何ですか？".into(),
            body: "出版業界では電子書籍の普及で書店や本屋が減少しているのが原因です。".into(),
            entity_keys: vec!["cat:出版/書店".into()],
            link_keys: Vec::new(),
            sequence_group: Some("g3".into()),
        },
        SourceItem {
            external_id: 5,
            kind: NodeKind::Dialogue,
            title: "準暴力団の事件".into(),
            prompt: "何が原因だったのでしょうかね？".into(),
            body: "捜査関係者によると準暴力団グループが原因とみられています。".into(),
            entity_keys: vec!["cat:社会/事件".into()],
            link_keys: Vec::new(),
            sequence_group: Some("g4".into()),
        },
        SourceItem {
            external_id: 6,
            kind: NodeKind::Dialogue,
            title: "自動車の電動化とエンジン".into(),
            prompt: "日本の電動化が遅れている理由は？".into(),
            body: "自動車のエンジン製造に関わる雇用を守るためと言われています。".into(),
            entity_keys: vec!["cat:産業/自動車".into()],
            link_keys: Vec::new(),
            sequence_group: Some("g5".into()),
        },
    ];

    let mut profile = CompilerProfile::default();
    profile.concept_rules.push(ConceptRule {
        canonical: "飲食/酒類".into(),
        triggers: vec![
            "日本酒".into(),
            "焼酎".into(),
            "ワイン".into(),
            "お酒".into(),
        ],
        weight: 9.0,
    });
    profile.concept_rules.push(ConceptRule {
        canonical: "出版/書店".into(),
        triggers: vec!["書店".into(), "本屋".into(), "出版業界".into()],
        weight: 9.0,
    });
    profile.sanitize();

    let db_path = temp_path("cat-icf", "loope");
    let rep = compile_items_to_binary_with_profile(
        items,
        &db_path,
        CompileOptions::default(),
        Some(&profile),
    )
    .unwrap();
    assert_eq!(rep.format, "LOOPEB03");
    assert_eq!(rep.categories, 5);
    assert_eq!(rep.major_categories, 5);

    let db = BinaryGraphDb::open(&db_path).unwrap();
    assert_eq!(db.category_count(), 5);
    // 各カテゴリパーティションの [node_start, node_end) が厳密に連続していることを検証
    let mut covered = 0_u32;
    for cid in 0..db.category_count() as u32 {
        let cat = db.category(cid).unwrap();
        assert_eq!(cat.node_start, covered);
        assert!(cat.node_end > cat.node_start);
        for nid in cat.node_start..cat.node_end {
            assert_eq!(db.node(nid).unwrap().category, cid);
        }
        assert!(db.category_vector(cid).is_some());
        assert!(db.category_name(cid).is_some());
        covered = cat.node_end;
    }
    assert_eq!(covered as usize, db.node_count());

    let mut bank = MemoryBank::default();
    bank.mount_base_file_with_lang("dialogue", &db_path, MountLang::Ja)
        .unwrap();
    let engine = GraphEngine::new(&bank);
    let lpar: LPar = "6".parse().unwrap();
    let params = make_parameters(3_500, 7.5).unwrap();
    let cfg = GraphQueryConfig::default();

    // 1. 「焼酎にハマってる」は 飲食/酒類 にルーティングされ、エンタメ/演劇（宝塚）へ誤爆しない
    let sake = engine.run("最近、焼酎にハマってるんだ。どう思う？", &lpar, params, cfg);
    assert_eq!(sake.status, "Output");
    assert_eq!(sake.routed_category.as_deref(), Some("飲食/酒類"));
    assert!(
        sake.visited
            .iter()
            .all(|v| v.external_id == 1 || v.external_id == 2)
    );

    // 2. 「本屋が減少している原因」は 出版/書店 にルーティングされ、社会/事件（準暴力団）へ誤爆しない
    let books = engine.run("本屋が減少している原因は何ですか？", &lpar, params, cfg);
    assert_eq!(books.status, "Output");
    assert_eq!(books.routed_category.as_deref(), Some("出版/書店"));
    assert!(books.visited.iter().all(|v| v.external_id == 4));

    // 3. 「宇宙船のエンジンを修理する方法」は宇宙船・修理が未知の高ICF語のためカテゴリゲートで即 Break
    let space = engine.run("宇宙船のエンジンを修理する方法は？", &lpar, params, cfg);
    assert_eq!(space.status, "Break");
    assert!(space.visited.is_empty());

    fs::remove_file(&db_path).unwrap();
}

#[test]
fn dialogue_entry_uses_epar_and_returns_single_clean_reply_without_prompt_prefix() {
    let items = vec![
        SourceItem {
            external_id: 1,
            kind: NodeKind::Dialogue,
            title: "Hello!".into(),
            prompt: "Hello!".into(),
            body: "Hello there!! So awesome to see you!!!".into(),
            entity_keys: vec!["cat:greeting/hello".into()],
            link_keys: Vec::new(),
            sequence_group: None,
        },
        SourceItem {
            external_id: 2,
            kind: NodeKind::Dialogue,
            title: "Hello".into(),
            prompt: "Hello".into(),
            body: "Hi, how can I help you today?".into(),
            entity_keys: vec!["cat:greeting/hello".into()],
            link_keys: Vec::new(),
            sequence_group: None,
        },
    ];

    let db_path = temp_path("dialogue-epar", "loope");
    compile_items_to_binary(items, &db_path, CompileOptions::default()).unwrap();

    let mut bank = MemoryBank::default();
    bank.mount_base_file_with_lang("chat", &db_path, MountLang::En)
        .unwrap();
    let engine = GraphEngine::new(&bank);
    let lpar: LPar = "8".parse().unwrap();
    let cfg = GraphQueryConfig {
        max_hops: 4,
        locality_radius: 2,
        ..GraphQueryConfig::default()
    };

    let calm = engine.run("Hello.", &lpar, make_parameters(2_500, 7.5).unwrap(), cfg);
    assert_eq!(calm.status, "Output");
    assert_eq!(calm.visited.len(), 1);
    assert_eq!(calm.assembled_text, "Hi, how can I help you today?");

    let excited = engine.run("Hello.", &lpar, make_parameters(9_500, 7.5).unwrap(), cfg);
    assert_eq!(excited.status, "Output");
    assert_eq!(excited.visited.len(), 1);
    assert_eq!(
        excited.assembled_text,
        "Hello there!! So awesome to see you!!!"
    );

    fs::remove_file(&db_path).unwrap();
}

#[test]
fn node_level_content_guard_breaks_partial_entity_mismatch_within_same_category() {
    let items = vec![
        SourceItem {
            external_id: 1,
            kind: NodeKind::Concept,
            title: "ニュージーランドの首都はどこですか？".into(),
            body: "ウェリントン".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:trivia/misc".into()],
            link_keys: Vec::new(),
            sequence_group: None,
        },
        SourceItem {
            external_id: 2,
            kind: NodeKind::Concept,
            title: "日本の伝統文化".into(),
            body: "茶道と華道".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:trivia/misc".into()],
            link_keys: Vec::new(),
            sequence_group: None,
        },
        SourceItem {
            external_id: 3,
            kind: NodeKind::Concept,
            title: "光合成の仕組み".into(),
            body: "葉緑体で光エネルギーを利用する。".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:science/bio".into()],
            link_keys: Vec::new(),
            sequence_group: None,
        },
        SourceItem {
            external_id: 4,
            kind: NodeKind::Concept,
            title: "太陽系の惑星".into(),
            body: "木星は最大の惑星。".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:science/astro".into()],
            link_keys: Vec::new(),
            sequence_group: None,
        },
        SourceItem {
            external_id: 5,
            kind: NodeKind::Concept,
            title: "相対性理論".into(),
            body: "アインシュタインが提唱した物理学の理論。".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:science/phys".into()],
            link_keys: Vec::new(),
            sequence_group: None,
        },
    ];

    let db_path = temp_path("node-entity-guard", "loope");
    compile_items_to_binary(items, &db_path, CompileOptions::default()).unwrap();

    let mut bank = MemoryBank::default();
    bank.mount_base_file_with_lang("ja", &db_path, MountLang::Ja)
        .unwrap();
    let engine = GraphEngine::new(&bank);
    let lpar: LPar = "6".parse().unwrap();
    let params = make_parameters(3_000, 7.5).unwrap();
    let cfg = GraphQueryConfig::default();

    // 同一カテゴリ内に「日本」ノードと「首都」ノードが別々に存在しても、
    // どちらの単体ノードも1/2語しか一致しないため Break する
    let res = engine.run("日本の首都は？", &lpar, params, cfg);
    assert_eq!(res.status, "Break");
    assert!(res.visited.is_empty());

    // 1語クエリが長文タイトルの端っこや本文のみに偶然一致する誤爆（逆方向タイトル適合率不足）を Break する
    let long_hit = engine.run("木星", &lpar, params, cfg);
    assert_eq!(long_hit.status, "Break");
    assert!(long_hit.visited.is_empty());

    // 一方で「太陽系について教えて」（「教」は会話補助語幹扱い）はタイトル「太陽系の惑星」へ正常ヒットする
    let solar = engine.run("太陽系について教えて", &lpar, params, cfg);
    assert_eq!(solar.status, "Output");
    assert_eq!(solar.visited[0].external_id, 4);

    fs::remove_file(&db_path).unwrap();
}

#[test]
fn corrupted_loope_header_returns_error_without_panicking_or_oom() {
    let bad_path = temp_path("corrupt-dim", "loope");
    let mut raw = vec![0_u8; 128];
    raw[0..8].copy_from_slice(b"LOOPEB03");
    raw[8..12].copy_from_slice(&3_u32.to_le_bytes());
    // Absurd huge dimensions (u32::MAX) must be rejected cleanly with InvalidData
    raw[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    fs::write(&bad_path, &raw).unwrap();

    let err = BinaryGraphDb::open(&bad_path).err().expect("must reject");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // Header claiming huge node_count inside a tiny 128-byte file must also be rejected immediately
    let mut spoofed = vec![0_u8; 128];
    spoofed[0..8].copy_from_slice(b"LOOPEB03");
    spoofed[8..12].copy_from_slice(&3_u32.to_le_bytes());
    spoofed[12..16].copy_from_slice(&256_u32.to_le_bytes());
    spoofed[16..20].copy_from_slice(&1_000_000_u32.to_le_bytes());
    spoofed[40..48].copy_from_slice(&128_u64.to_le_bytes());
    fs::write(&bad_path, &spoofed).unwrap();
    assert_eq!(
        BinaryGraphDb::open(&bad_path).err().unwrap().kind(),
        std::io::ErrorKind::InvalidData
    );
    assert_eq!(
        BinaryGraphDb::open_editable(&bad_path)
            .err()
            .unwrap()
            .kind(),
        std::io::ErrorKind::InvalidData
    );
    assert!(BinaryGraphDb::create_empty(100_000).is_err());
    assert!(MemoryBank::with_dimensions(100_000).is_err());

    fs::remove_file(&bad_path).unwrap();
}

#[test]
fn two_word_ascii_query_bigram_does_not_bypass_unigram_entity_guard_and_nan_hyperparams_sanitize() {
    use loope::compiler::CompilerProfile;
    use loope::teacher::{TeacherPatch, apply_teacher_patch};

    // NaN / Infinity in TeacherPatch or CompilerProfile must sanitize to finite bounds
    let mut profile = CompilerProfile::default();
    profile.hyperparams.title_term_boost = f64::NAN;
    profile.hyperparams.max_text_df_ratio = f64::INFINITY;
    apply_teacher_patch(
        &mut profile,
        &TeacherPatch {
            neighbor_smooth_delta: f64::NAN,
            concept_alias_scale_delta: f64::NEG_INFINITY,
            title_term_boost_delta: f64::NAN,
            max_text_df_ratio_delta: f64::NAN,
            ..TeacherPatch::default()
        },
    );
    assert!(profile.hyperparams.title_term_boost.is_finite());
    assert!(profile.hyperparams.max_text_df_ratio.is_finite());
    assert!(profile.hyperparams.neighbor_smooth_scale.is_finite());
    assert!(profile.hyperparams.concept_alias_scale.is_finite());

    // 4+ categories where "mars" has higher ICF than "rover", and "mars" alone appears in a node
    let items = vec![
        SourceItem {
            external_id: 1,
            kind: NodeKind::Concept,
            title: "Mars atmosphere".into(),
            body: "Mars has a thin carbon dioxide atmosphere.".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:space/planets".into()],
            link_keys: Vec::new(),
            sequence_group: None,
        },
        SourceItem {
            external_id: 2,
            kind: NodeKind::Concept,
            title: "Lunar rover".into(),
            body: "A rover built to explore the surface.".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:space/planets".into()],
            link_keys: Vec::new(),
            sequence_group: None,
        },
        SourceItem {
            external_id: 3,
            kind: NodeKind::Concept,
            title: "Ocean rover".into(),
            body: "An underwater rover for deep sea exploration.".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:ocean/tech".into()],
            link_keys: Vec::new(),
            sequence_group: None,
        },
        SourceItem {
            external_id: 4,
            kind: NodeKind::Concept,
            title: "Arctic rover".into(),
            body: "An autonomous rover for polar ice research.".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:polar/tech".into()],
            link_keys: Vec::new(),
            sequence_group: None,
        },
        SourceItem {
            external_id: 5,
            kind: NodeKind::Concept,
            title: "Classical guitar".into(),
            body: "Acoustic musical instrument with nylon strings.".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:music/instruments".into()],
            link_keys: Vec::new(),
            sequence_group: None,
        },
    ];

    let db_path = temp_path("bigram-unigram-guard", "loope");
    compile_items_to_binary(items, &db_path, CompileOptions::default()).unwrap();

    let mut bank = MemoryBank::default();
    bank.mount_base_file_with_lang("en", &db_path, MountLang::En)
        .unwrap();
    let engine = GraphEngine::new(&bank);
    let lpar: LPar = "6".parse().unwrap();
    let params = make_parameters(3_000, 7.5).unwrap();

    // Neither node 1 ("Mars atmosphere") nor node 2 ("Lunar rover") has BOTH "mars" and "rover";
    // TAG_BIGRAM must not inflate total_unigram_terms from 2 to 3 and let a 1-word partial match slip through.
    let res = engine.run("mars rover", &lpar, params, GraphQueryConfig::default());
    assert_eq!(res.status, "Break");
    assert!(res.visited.is_empty());

    // Edge case: max_hops = 0 must Break cleanly with 0 visited nodes
    let zero_hops = engine.run(
        "Classical guitar",
        &lpar,
        params,
        GraphQueryConfig {
            max_hops: 0,
            candidate_count: 0,
            ..GraphQueryConfig::default()
        },
    );
    assert_eq!(zero_hops.status, "Break");
    assert!(zero_hops.visited.is_empty());

    fs::remove_file(&db_path).unwrap();
}

fn dialogue_item(id: u64, prompt: &str, body: &str, group: &str) -> SourceItem {
    SourceItem {
        external_id: id,
        kind: NodeKind::Dialogue,
        title: prompt.into(),
        body: body.into(),
        prompt: prompt.into(),
        entity_keys: Vec::new(),
        link_keys: Vec::new(),
        sequence_group: Some(group.into()),
    }
}

#[test]
fn dialogue_sequence_edge_kind_survives_shared_features() {
    // 同じ会話の 2 ターンが語（guitar / chords）を共有していても、次ターンへのエッジは
    // DialogueSequence のまま残る（特徴近接の種別で上書きされない）。
    let mut items = vec![
        dialogue_item(1, "How do I learn guitar chords?", "Start with three guitar chords.", "c1"),
        dialogue_item(2, "Which guitar chords come first?", "G, C and D guitar chords first.", "c1"),
    ];
    for i in 0..6_u64 {
        items.push(dialogue_item(
            10 + i,
            &format!("Tell me about topic {i} gardening soil"),
            &format!("Gardening soil fact number {i}."),
            &format!("g{i}"),
        ));
    }
    let path = temp_path("dialogue-seq-kind", "loope");
    compile_items_to_binary(items, &path, CompileOptions::default()).unwrap();
    let db = BinaryGraphDb::open(&path).unwrap();
    let node_of = |ext: u64| {
        (0..db.node_count() as u32)
            .find(|&n| db.node(n).unwrap().external_id == ext)
            .unwrap()
    };
    let (first, second) = (node_of(1), node_of(2));
    let edge = db
        .edges_of(first)
        .into_iter()
        .find(|e| e.target == second)
        .expect("first turn links to the next turn");
    assert_eq!(edge.kind, EdgeKind::DialogueSequence);
    fs::remove_file(&path).unwrap();
}

#[test]
fn mount_rejects_db_whose_index_does_not_match_the_feature_extractor() {
    let items: Vec<SourceItem> = (0..8_u64)
        .map(|i| SourceItem {
            external_id: i + 1,
            kind: NodeKind::Concept,
            title: format!("Sample title {i}"),
            body: format!("Body text for sample {i} about rivers and mountains."),
            prompt: String::new(),
            entity_keys: Vec::new(),
            link_keys: Vec::new(),
            sequence_group: None,
        })
        .collect();
    let path = temp_path("feature-self-check", "loope");
    compile_items_to_binary(items, &path, CompileOptions::default()).unwrap();
    let mut ok_bank = MemoryBank::default();
    ok_bank
        .mount_base_file_with_lang("ok", &path, MountLang::En)
        .expect("a freshly compiled DB passes the index self-check");

    // 索引のハッシュを書き換え、別の特徴抽出で作られた DB を模擬する
    let mut bytes = fs::read(&path).unwrap();
    let bucket_count = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
    let buckets_offset = u64::from_le_bytes(bytes[64..72].try_into().unwrap()) as usize;
    for b in 0..bucket_count {
        let at = buckets_offset + b * 20;
        for byte in &mut bytes[at..at + 8] {
            *byte ^= 0x5A;
        }
    }
    fs::write(&path, &bytes).unwrap();
    let mut bank = MemoryBank::default();
    let err = bank
        .mount_base_file_with_lang("stale", &path, MountLang::En)
        .expect_err("a DB built by another feature extractor must not mount silently");
    assert!(err.to_string().contains("incompatible"), "{err}");
    fs::remove_file(&path).unwrap();
}

#[test]
fn loopeb04_qkv_residual_multi_hop_and_reproducibility_end_to_end() {
    let make_items = || {
        vec![
            SourceItem {
                external_id: 1,
                kind: NodeKind::Concept,
                title: "富士山 標高 火山".into(),
                body: "富士山の標高は3776mで、日本の代表的な活火山です。".into(),
                prompt: String::new(),
                entity_keys: vec!["cat:地理/山岳".into()],
                link_keys: vec!["富士山".into()],
                sequence_group: None,
            },
            SourceItem {
                external_id: 2,
                kind: NodeKind::Concept,
                title: "量子コンピュータ 量子ビット 仕組み".into(),
                body: "量子コンピュータは量子ビットの重ね合わせと量子もつれを利用して並列計算を行います。".into(),
                prompt: String::new(),
                entity_keys: vec!["cat:科学/計算機".into()],
                link_keys: vec!["量子コンピュータ".into()],
                sequence_group: None,
            },
            SourceItem {
                external_id: 3,
                kind: NodeKind::Concept,
                title: "桜 開花 季節".into(),
                body: "日本の桜は春に開花し、花見の文化として親しまれています。".into(),
                prompt: String::new(),
                entity_keys: vec!["cat:自然/植物".into()],
                link_keys: vec!["桜".into()],
                sequence_group: None,
            },
            SourceItem {
                external_id: 4,
                kind: NodeKind::Concept,
                title: "太平洋 海洋 面積".into(),
                body: "太平洋は地球上で最大の海洋であり、約1.6億平方キロメートルの面積を持ちます。".into(),
                prompt: String::new(),
                entity_keys: vec!["cat:地理/海洋".into()],
                link_keys: vec!["太平洋".into()],
                sequence_group: None,
            },
        ]
    };

    let path1 = temp_path("v4-e2e-1", "loope");
    let path2 = temp_path("v4-e2e-2", "loope");
    let opts = CompileOptions {
        dimensions: 256,
        format_v4: true,
        ..CompileOptions::default()
    };
    let rep1 = compile_items_to_binary(make_items(), &path1, opts).unwrap();
    compile_items_to_binary(make_items(), &path2, opts).unwrap();
    assert_eq!(rep1.format, "LOOPEB04");
    assert_eq!(
        fs::read(&path1).unwrap(),
        fs::read(&path2).unwrap(),
        "LOOPEB04 builds must be bit-for-bit reproducible"
    );

    let db = BinaryGraphDb::open(&path1).unwrap();
    assert!(db.is_v4());
    assert!(db.v4_metadata().is_some());
    let (kv_k, kv_v) = db.key_value_vectors(0).unwrap();
    assert_eq!(kv_k.len(), 256);
    assert_eq!(kv_v.len(), 256);

    let mut bank = MemoryBank::with_dimensions(256).unwrap();
    bank.mount_base_file_with_lang("v4-ja", &path1, MountLang::Ja)
        .unwrap();
    let engine = GraphEngine::new(&bank);

    // 1. 単一質問: 1 ステップで富士山を Emit し残差充足で即終了
    let single = engine.run(
        "富士山 標高",
        &"6".parse().unwrap(),
        make_parameters(3_500, 7.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(single.status, "Output");
    assert!(single.assembled_text.contains("3776m"));
    assert_eq!(single.visited.len(), 1);

    // 2. 複合質問: Step 1 (entry-qkv-v2) -> Step 2 (residual-drip) で 2 つの相補知識を回収
    let multi = engine.run(
        "富士山 標高 量子コンピュータ 量子ビット",
        &"6".parse().unwrap(),
        make_parameters(3_500, 6.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(multi.status, "Output");
    assert!(multi.visited.len() >= 2, "expected multi-hop residual drip, got {:?}", multi.steps);
    assert!(multi.assembled_text.contains("3776m"));
    assert!(multi.assembled_text.contains("量子ビット"));

    // 3. 未知質問: 非 Softmax ゲートで Break
    let unknown = engine.run(
        "ゾルゲント星雲 大統領 2099",
        &"6".parse().unwrap(),
        make_parameters(3_500, 7.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(unknown.status, "Break");
    assert!(unknown.assembled_text.is_empty());

    fs::remove_file(&path1).unwrap();
    fs::remove_file(&path2).unwrap();
}

#[test]
fn loopeb04_multi_db_per_db_routing_and_single_question_residual_guard() {
    // 粗大カテゴリ DB: クエリ語が別々のノードに分散しており、さらに flight attendant ロールプレイを持つ
    let coarse_items = vec![
        SourceItem {
            external_id: 101,
            kind: NodeKind::Concept,
            title: "orbit gravity lunar crater astronomy".into(),
            body: "Lunar craters are formed by meteoroid impacts.".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:science/mixed".into()],
            link_keys: vec![],
            sequence_group: None,
        },
        SourceItem {
            external_id: 102,
            kind: NodeKind::Concept,
            title: "capacity geometry sphere equation".into(),
            body: "The capacity of a sphere scales with the cube of radius.".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:science/mixed".into()],
            link_keys: vec![],
            sequence_group: None,
        },
        SourceItem {
            external_id: 103,
            kind: NodeKind::Dialogue,
            title: "Can you pretend to be a flight attendant roleplay?".into(),
            body: "Sure, welcome aboard the cabin as your flight attendant!".into(),
            prompt: "Can you pretend to be a flight attendant roleplay?".into(),
            entity_keys: vec!["cat:chat/roleplay".into()],
            link_keys: vec![],
            sequence_group: None,
        },
        SourceItem {
            external_id: 104,
            kind: NodeKind::Dialogue,
            title: "How does active listening improve team communication?".into(),
            body: "Active listening builds trust by reflecting the speaker's words.".into(),
            prompt: "How does active listening improve team communication?".into(),
            entity_keys: vec!["cat:chat/skills".into()],
            link_keys: vec![],
            sequence_group: None,
        },
    ];

    // 細粒度 QA DB: 1 ノードに正解がまとまっている
    let fine_items = vec![
        SourceItem {
            external_id: 201,
            kind: NodeKind::Concept,
            title: "What is the name of the former Prime Minister of Iceland who worked as a cabin crew member?".into(),
            body: "Jóhanna Sigurðardóttir".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:qa/politics".into()],
            link_keys: vec![],
            sequence_group: None,
        },
        SourceItem {
            external_id: 202,
            kind: NodeKind::Concept,
            title: "What is the lunar capacity of Earth's moon?".into(),
            body: "2.1958e10 cubic kilometers".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:qa/astronomy".into()],
            link_keys: vec![],
            sequence_group: None,
        },
        SourceItem {
            external_id: 203,
            kind: NodeKind::Concept,
            title: "What is the capital of Norway?".into(),
            body: "Oslo".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:qa/geography".into()],
            link_keys: vec![],
            sequence_group: None,
        },
        SourceItem {
            external_id: 204,
            kind: NodeKind::Concept,
            title: "What is the boiling point of water?".into(),
            body: "100 degrees Celsius".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:qa/physics".into()],
            link_keys: vec![],
            sequence_group: None,
        },
    ];

    let coarse_path = temp_path("v4-multidb-coarse", "loope");
    let fine_path = temp_path("v4-multidb-fine", "loope");
    let opts = CompileOptions {
        dimensions: 256,
        format_v4: true,
        ..CompileOptions::default()
    };
    compile_items_to_binary(coarse_items, &coarse_path, opts.clone()).unwrap();
    compile_items_to_binary(fine_items, &fine_path, opts).unwrap();

    let mut bank = MemoryBank::with_dimensions(256).unwrap();
    bank.mount_base_file_with_lang("coarse", &coarse_path, MountLang::En)
        .unwrap();
    bank.mount_base_file_with_lang("fine", &fine_path, MountLang::En)
        .unwrap();
    let engine = GraphEngine::new(&bank);

    // 1. 粗大 DB 側で 2 語が別ノードに分散していても、細粒度 DB の正解カテゴリが飢餓にならず解決する
    let moon = engine.run(
        "What is the lunar capacity?",
        &"6".parse().unwrap(),
        make_parameters(3_500, 7.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(moon.status, "Output", "steps: {:?}", moon.steps);
    assert!(moon.assembled_text.contains("2.1958e10"));

    // 2. 単一質問の修飾節言い換え (cabin crew -> flight attendant) で別 DB のロールプレイを 2-hop 混入しない
    let iceland = engine.run(
        "Who was the former Prime Minister of Iceland who worked as a flight attendant?",
        &"6".parse().unwrap(),
        make_parameters(3_500, 7.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(iceland.status, "Output", "steps: {:?}", iceland.steps);
    assert_eq!(
        iceland.visited.len(),
        1,
        "single question must not over-fire hop 2: {:?}",
        iceland.steps
    );
    assert!(iceland.assembled_text.contains("Jóhanna Sigurðardóttir"));
    assert!(!iceland.assembled_text.contains("welcome aboard"));

    // 3. 明示的な複合質問ではクロス DB の 2-hop 残差 Drip が確実に動作する
    let compound = engine.run(
        "Who was the former Prime Minister of Iceland and how does active listening improve team communication?",
        &"6".parse().unwrap(),
        make_parameters(3_500, 6.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(compound.status, "Output", "steps: {:?}", compound.steps);
    assert!(
        compound.visited.len() >= 2,
        "compound query must trigger cross-DB residual drip: {:?}",
        compound.steps
    );
    assert!(compound.assembled_text.contains("Jóhanna Sigurðardóttir"));
    assert!(compound.assembled_text.contains("Active listening"));

    fs::remove_file(&coarse_path).unwrap();
    fs::remove_file(&fine_path).unwrap();
}

#[test]
fn bamboo_and_espresso_drip_three_stage_pipeline_end_to_end() {
    let bamboo_path = temp_path("v4-bamboo-methods", "loope");
    let know_path = temp_path("v4-bamboo-know", "loope");
    let opts = CompileOptions {
        dimensions: 256,
        format_v4: true,
        ..CompileOptions::default()
    };

    // 1. Bamboo-Drip 手法 DB（標準公式シード）
    compile_items_to_binary(
        loope::bamboo_drip::builtin_formula_seed_items(),
        &bamboo_path,
        opts.clone(),
    )
    .unwrap();

    // 2. 知識 DB（単一事実）
    let know_items = vec![
        SourceItem {
            external_id: 501,
            kind: NodeKind::Concept,
            title: "What is the name of the former Prime Minister of Iceland?".into(),
            body: "Jóhanna Sigurðardóttir was the former Prime Minister of Iceland.".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:qa/politics".into()],
            link_keys: vec![],
            sequence_group: None,
        },
        SourceItem {
            external_id: 502,
            kind: NodeKind::Concept,
            title: "What is the capital of Japan?".into(),
            body: "Tokyo is the capital of Japan.".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:qa/geography".into()],
            link_keys: vec![],
            sequence_group: None,
        },
    ];
    compile_items_to_binary(know_items, &know_path, opts).unwrap();

    let mut bank = MemoryBank::with_dimensions(256).unwrap();
    bank.mount_base_file_with_lang("bamboo", &bamboo_path, MountLang::Any)
        .unwrap();
    bank.mount_base_file_with_lang("know", &know_path, MountLang::En)
        .unwrap();
    let engine = GraphEngine::new(&bank);

    // (a) 日本語 Bamboo-Drip: 語順逆転でも単位ヒントで厳密計算
    let wage = engine.run(
        "45分働いて時給1800円のバイトはいくら稼げますか？",
        &"6".parse().unwrap(),
        make_parameters(3_500, 7.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(wage.status, "Output", "steps: {:?}", wage.steps);
    assert!(wage.assembled_text.contains("1350"), "got: {}", wage.assembled_text);
    assert!(wage.visited[0].via.starts_with("bamboo-drip:"));

    // (b) 鹿威しゲート: 必須スロット（分）欠損時は推測せず Break
    let missing = engine.run(
        "時給1800円のバイトはいくら稼げますか？",
        &"6".parse().unwrap(),
        make_parameters(3_500, 7.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(missing.status, "Break", "steps: {:?}", missing.steps);
    assert!(missing.assembled_text.is_empty());

    // (c) 3段連携: Attention-Drip (知識 + Bamboo) -> Bamboo-Drip (CPU計算) -> Espresso-Drip (質問順整列＋統合)
    let combo = engine.run(
        "Who was the former Prime Minister of Iceland and how much do you earn at $18 per hour for 40 minutes of work?",
        &"6".parse().unwrap(),
        make_parameters(3_500, 6.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(combo.status, "Output", "steps: {:?}", combo.steps);
    assert!(combo.assembled_text.contains("Jóhanna"), "got: {}", combo.assembled_text);
    assert!(combo.assembled_text.contains("12"), "got: {}", combo.assembled_text);
    assert!(
        combo.assembled_text.find("Jóhanna").unwrap() < combo.assembled_text.find("12").unwrap(),
        "Espresso-Drip should align output order to query order: {}",
        combo.assembled_text
    );
    assert!(combo.steps.iter().any(|s| s.decision == "Espresso"));

    // (d) DripSession マルチターン連続計算（条件差し替え ＋ 前結果への追加演算）
    let mut session = loope::graph_engine::DripSession::default();
    let t1 = session.ask(
        &engine,
        "元金100万円を年利5%で10年間複利運用するといくら？",
        &"6".parse().unwrap(),
        make_parameters(3_500, 7.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(t1.status, "Output");
    assert!(t1.assembled_text.contains("1628894"));

    let t2 = session.ask(
        &engine,
        "では20年間なら？",
        &"6".parse().unwrap(),
        make_parameters(3_500, 7.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(t2.status, "Output");
    assert!(t2.assembled_text.contains("2653297"), "got: {}", t2.assembled_text);

    let t3 = session.ask(
        &engine,
        "それの半分は？",
        &"6".parse().unwrap(),
        make_parameters(3_500, 7.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(t3.status, "Output");
    assert!(t3.assembled_text.contains("1326648"), "got: {}", t3.assembled_text);

    fs::remove_file(&bamboo_path).unwrap();
    fs::remove_file(&know_path).unwrap();
}

#[test]
fn regression_import_atomicity_utf8_errors_supervise_parity_overlay_rollback_and_chat_validation() {
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_loope-compile");
    let dir = std::env::temp_dir().join(format!(
        "loope_imp_reg5_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();

    // 1. import 失敗時の既存出力保護
    let out_jsqnl = dir.join("existing.jsqnl");
    let sentinel = "ORIGINAL_OUTPUT_MUST_SURVIVE\n";
    fs::write(&out_jsqnl, sentinel).unwrap();
    let bad_in = dir.join("missing_input.jsonl");
    let st_missing = Command::new(bin)
        .args([
            "import",
            "--format",
            "gsm8k",
            "--output",
            out_jsqnl.to_str().unwrap(),
            bad_in.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!st_missing.status.success());
    assert_eq!(fs::read_to_string(&out_jsqnl).unwrap(), sentinel);

    // 2. JSONL 不正 UTF-8 行エラー通知＋既存出力保護
    let bad_utf8_in = dir.join("bad_utf8.jsonl");
    let mut raw = Vec::new();
    raw.extend_from_slice(br#"{"question":"Q1?","answer":"A1 #### 1"}"#);
    raw.push(b'\n');
    raw.extend_from_slice(&[0xff, 0xfe, b'\n']);
    raw.extend_from_slice(br#"{"question":"Q2?","answer":"A2 #### 2"}"#);
    raw.push(b'\n');
    fs::write(&bad_utf8_in, &raw).unwrap();
    let st_utf8 = Command::new(bin)
        .args([
            "import",
            "--format",
            "gsm8k",
            "--output",
            out_jsqnl.to_str().unwrap(),
            bad_utf8_in.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!st_utf8.status.success());
    assert!(String::from_utf8_lossy(&st_utf8.stderr).contains("line 2"));
    assert_eq!(fs::read_to_string(&out_jsqnl).unwrap(), sentinel);

    // 3. import と supervise / build の入力形式一致
    let good_gsm8k = dir.join("good_gsm8k.jsonl");
    fs::write(
        &good_gsm8k,
        "{\"question\":\"If Alice buys 3 apples at 2 dollars each, how much?\",\"answer\":\"3 * 2 = 6 #### 6\"}\n",
    )
    .unwrap();
    let imported_jsqnl = dir.join("imported.jsqnl");
    let st_ok = Command::new(bin)
        .args([
            "import",
            "--format",
            "gsm8k",
            "--output",
            imported_jsqnl.to_str().unwrap(),
            good_gsm8k.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(st_ok.status.success());
    let mut supervised_items = Vec::new();
    loope::compiler::collect_source_items_limited(&imported_jsqnl, None, true, &mut supervised_items)
        .unwrap();
    assert_eq!(supervised_items.len(), 1);
    let built_db = dir.join("built.loope");
    let build_rep = loope::compiler::compile_paths_to_binary_with_profile(
        &[imported_jsqnl.as_path()],
        &built_db,
        CompileOptions {
            dimensions: 256,
            format_v4: true,
            min_quality: 1,
            ..CompileOptions::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(build_rep.nodes, 1);

    // 4. overlay 保存失敗時の巻き戻し
    let mut bank = MemoryBank::with_dimensions(256).unwrap();
    let missing_dir = dir.join("does_not_exist");
    let missing_overlay = missing_dir.join("overlay.loope");
    bank.mount_overlay_file("overlay", &missing_overlay).unwrap();
    assert!(
        bank.inject_into_overlay(PostLearnInput {
            title: "rollback test".into(),
            body: "must not remain in memory when save fails".into(),
            prompt: String::new(),
            kind: NodeKind::Injected,
            local_links: Vec::new(),
            cross_links: Vec::new(),
        })
        .is_err()
    );
    let ov_nodes_after_fail = bank
        .summary()
        .into_iter()
        .find(|m| m.role == loope::compiler::MountRole::Overlay)
        .map(|m| m.nodes)
        .unwrap_or(999);
    assert_eq!(ov_nodes_after_fail, 0);

    // 5. chat のパラメータ検証
    let st_chat_epar = Command::new(bin)
        .args(["chat", "--db", built_db.to_str().unwrap(), "--epar", "-1"])
        .output()
        .unwrap();
    assert!(!st_chat_epar.status.success());
    let st_chat_thr = Command::new(bin)
        .args(["chat", "--db", built_db.to_str().unwrap(), "--threshold", "2.5"])
        .output()
        .unwrap();
    assert!(!st_chat_thr.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cancellation_drip_multi_hop_deduction_and_broken_chain_guard() {
    let items = vec![
        SourceItem {
            external_id: 901,
            kind: NodeKind::Concept,
            title: "フランスの首都".into(),
            body: "フランスの首都はパリです。".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:geo/capital".into()],
            link_keys: vec![],
            sequence_group: None,
        },
        SourceItem {
            external_id: 902,
            kind: NodeKind::Concept,
            title: "パリの象徴".into(),
            body: "パリの象徴はエッフェル塔です。".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:geo/landmark".into()],
            link_keys: vec![],
            sequence_group: None,
        },
        SourceItem {
            external_id: 903,
            kind: NodeKind::Concept,
            title: "エッフェル塔の高さ".into(),
            body: "エッフェル塔の高さは330メートルです。".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:geo/height".into()],
            link_keys: vec![],
            sequence_group: None,
        },
        SourceItem {
            external_id: 904,
            kind: NodeKind::Concept,
            title: "ソクラテス".into(),
            body: "ソクラテスは人間である。".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:logic/person".into()],
            link_keys: vec![],
            sequence_group: None,
        },
        SourceItem {
            external_id: 905,
            kind: NodeKind::Concept,
            title: "人間の性質".into(),
            body: "すべての人間は必ず死ぬ。".into(),
            prompt: String::new(),
            entity_keys: vec!["cat:logic/rule".into()],
            link_keys: vec![],
            sequence_group: None,
        },
    ];
    let path = temp_path("v4-cancel-chain", "loope");
    compile_items_to_binary(
        items,
        &path,
        CompileOptions {
            dimensions: 256,
            format_v4: true,
            ..CompileOptions::default()
        },
    )
    .unwrap();

    let mut bank = MemoryBank::with_dimensions(256).unwrap();
    bank.mount_base_file_with_lang("facts", &path, MountLang::Ja)
        .unwrap();
    let engine = GraphEngine::new(&bank);

    // 3-hop 連鎖導出: フランス・首都 -> パリ -> エッフェル塔 -> 330メートル
    let (out3, cancel3) = engine.run_cancellation(
        "フランスの首都の象徴の高さは？",
        &"6".parse().unwrap(),
        make_parameters(3_500, 7.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(out3.status, "Output", "steps: {:?}", out3.steps);
    assert!(cancel3.solved);
    assert_eq!(cancel3.hops, 3);
    assert!(out3.assembled_text.contains("330メートル"), "got: {}", out3.assembled_text);

    // 2-hop 三段論法: ソクラテス -> 人間 -> 死ぬ
    let (out2, cancel2) = engine.run_cancellation(
        "ソクラテスは死ぬか？",
        &"6".parse().unwrap(),
        make_parameters(3_500, 7.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(out2.status, "Output", "steps: {:?}", out2.steps);
    assert!(cancel2.solved);
    assert_eq!(cancel2.hops, 2);
    assert!(out2.assembled_text.contains("必ず死ぬ"), "got: {}", out2.assembled_text);

    // 鎖切れ（火星基地の面積は未定義）-> 推測せず Break
    let (broken, cancel_broken) = engine.run_cancellation(
        "フランスの首都の火星基地の面積は？",
        &"6".parse().unwrap(),
        make_parameters(3_500, 7.0).unwrap(),
        GraphQueryConfig::default(),
    );
    assert_eq!(broken.status, "Break", "got: {}", broken.assembled_text);
    assert!(!cancel_broken.solved);

    fs::remove_file(&path).unwrap();
}

#[test]
fn mount_names_and_dimensions_remain_consistent_after_failed_mount() {
    let mut bank = MemoryBank::default();
    bank.mount_overlay_memory("notes").unwrap();
    let dim = bank.dimensions();
    let make = |d| BinaryGraphDb::create_empty(d).unwrap();
    assert!(bank.mount_base_db("different", make(dim + 1)).is_err());
    assert!(bank.mount_base_db("notes", make(dim)).is_err());
    bank.mount_base_db("facts", make(dim)).unwrap();
    assert!(bank.mount_base_db("facts", make(dim)).is_err());
    assert!(bank.mount_overlay_memory("facts").is_err());
    assert_eq!(bank.db_count(), 2);
    assert_eq!(bank.db_index_by_name("notes"), bank.overlay_index());
}

#[test]
fn zero_budget_preserves_dialogue_memory_and_skips_followups() {
    use loope::graph_engine::DripSession;
    let bank = MemoryBank::default();
    let engine = GraphEngine::new(&bank);
    let mut session = DripSession { last_bamboo_result: Some(8.0), ..DripSession::default() };
    for (lpar, hops, status) in [("0", 4, "DripCountExhausted"), ("6", 0, "Break")] {
        let config = GraphQueryConfig { max_hops: hops, ..Default::default() };
        let out = session.ask(&engine, "それの半分は？", &lpar.parse().unwrap(),
            make_parameters(3500, 8.0).unwrap(), config);
        assert_eq!(out.status, status);
        assert!(out.steps.is_empty() && out.assembled_text.is_empty());
        assert_eq!(session.turns, 0);
        assert_eq!(session.last_bamboo_result, Some(8.0));
    }
}

#[test]
fn v4_checks_dialogue_focus_before_emit_and_charges_retries_to_the_budget() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("festival.loope");
    let q = "星祭りの会場はどこ？";
    let source = dir.path().join("festival.jsqnl");
    fs::write(&source, r#"{"supervised_v1":true,"external_id":1,"kind":"Dialogue","title":"星祭りの会場はどこ？","prompt":"星祭りは楽しかったですか？","body":"とても楽しいお祭りでした。","supervised_category":"会話","quality":5}
{"supervised_v1":true,"external_id":2,"kind":"Dialogue","title":"星祭りの場所","prompt":"星祭りの会場を教えて","body":"星祭りの会場は青葉公園です。","supervised_category":"会話","quality":5}
"#).unwrap();
    loope::compiler::compile_paths_to_binary(&[&source], &path, CompileOptions {
        format_v4: true, ..Default::default()
    }).unwrap();
    let mut bank = MemoryBank::default();
    bank.mount_base_file_with_lang("festival", &path, MountLang::Ja).unwrap();
    let run = |budget: &str, hops| GraphEngine::new(&bank).run(
        q, &budget.parse().unwrap(), make_parameters(3500, 8.).unwrap(),
        GraphQueryConfig { max_hops: hops, ..Default::default() },
    );
    for (budget, hops) in [("1", 4), ("4", 1)] {
        let out = run(budget, hops);
        assert_eq!(out.status, "Break");
        assert!(out.visited.is_empty() && out.assembled_text.is_empty());
        assert_eq!(out.steps.len(), 1);
        assert_eq!(out.steps[0].via, "question-focus-mismatch");
    }
    let out = run("2", 4);
    assert_eq!(out.status, "Output");
    assert_eq!(out.assembled_text, "星祭りの会場は青葉公園です。");
    assert_eq!(out.visited.len(), 1);
    assert_eq!(out.visited[0].step, 2);
    assert_eq!(out.steps.iter().map(|s| s.decision.as_str()).collect::<Vec<_>>(), ["Continue", "Emit"]);
}
