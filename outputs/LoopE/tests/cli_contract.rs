use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

fn cli() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_loope-compile"));
    cmd.env_remove("LOOPE_DB_FORMAT")
        .env_remove("LOOPE_LEARN_OPT");
    cmd
}

#[test]
fn compiled_bases_are_read_only_and_raw_chat_emits_one_result_per_question() {
    let dir = std::env::temp_dir().join(format!("loope-cli-contract-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/facts.jsqnl");
    for format in ["v3", "v4"] {
        let path = dir.join(format!("{format}.loope"));
        let build = cli()
            .args(["build", "--format", format, "--output"])
            .arg(&path)
            .arg(&input)
            .output()
            .unwrap();
        assert!(
            build.status.success(),
            "{}",
            String::from_utf8_lossy(&build.stderr)
        );
        let original = std::fs::read(&path).unwrap();
        let inject = cli()
            .arg("inject")
            .arg(&path)
            .args(["--title", "new", "--body", "new"])
            .output()
            .unwrap();
        assert!(!inject.status.success());
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }
    let path = dir.join("v4.loope");
    let mut chat = cli()
        .args(["chat", "--raw", "--db"])
        .arg(format!("ja:mount={}", path.display()))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    chat.stdin
        .take()
        .unwrap()
        .write_all("富士山の標高\n/reset\n琵琶湖の位置\n/exit\n".as_bytes())
        .unwrap();
    let chat = chat.wait_with_output().unwrap();
    assert!(chat.status.success());
    let json: Vec<serde_json::Value> = std::str::from_utf8(&chat.stdout)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(json.len(), 2);
    assert_eq!(json[0]["visited"][0]["db_name"], "mount");
    assert_eq!(
        json[0]["assembled_text"],
        "富士山の標高は3776メートルです。"
    );
    assert_eq!(json[1]["visited"][0]["payload"]["body"], "琵琶湖は滋賀県にあります。");

    let conflict = cli()
        .env("LOOPE_DB_FORMAT", "v4")
        .args(["build", "--format", "v3", "--output"])
        .arg(dir.join("conflict.loope"))
        .arg(input)
        .output()
        .unwrap();
    assert!(!conflict.status.success());
    assert!(!dir.join("conflict.loope").exists());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn resumed_chat_reads_recorded_speakers_and_respects_reset() {
    let dir = tempfile::tempdir().unwrap();
    let original = dir.path().join("session.jsqnl");
    let continued = dir.path().join("continued.jsqnl");
    let header = "-- JSQNL: 1\n-- SCHEMA: turns (turn INT PRIMARY KEY, segment INT NOT NULL, prompt TEXT NOT NULL, response TEXT NOT NULL, status TEXT NOT NULL)\n";
    let saved = format!("{header}{}\n{}\n",
        serde_json::json!({"turn":1,"segment":1,"prompt":"庭で花を植えた。","response":"青い花ですね。","status":"Output"}),
        serde_json::json!({"turn":2,"segment":2,"prompt":"昨日、友達とカレーを作ったよ。","response":"辛さはどうだった？","status":"Output"}));
    std::fs::write(&original, &saved).unwrap();

    fn ask(input: &Path, output: Option<&Path>, questions: &str) -> Vec<serde_json::Value> {
        let mut cmd = cli();
        cmd.args(["chat", "--raw", "--session-in"]).arg(input);
        if let Some(output) = output {
            cmd.arg("--session-out").arg(output);
        }
        let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        child.stdin.take().unwrap().write_all(questions.as_bytes()).unwrap();
        let result = child.wait_with_output().unwrap();
        assert!(result.status.success());
        String::from_utf8(result.stdout).unwrap().lines().map(|line| serde_json::from_str(line).unwrap()).collect()
    }

    let r = ask(&original, Some(&continued), "前の回答は？\n何を作ったか覚えてる？\n花のこと覚えてる？\n/reset\n");
    assert_eq!(r[0]["assembled_text"], "辛さはどうだった？");
    assert_eq!(r[1]["assembled_text"], "昨日、友達とカレーを作ったよ。");
    assert_eq!(r[2]["status"], "Break");
    assert_eq!(ask(&continued, None, "何を作ったか覚えてる？\n")[0]["status"], "Break");
    assert_eq!(std::fs::read_to_string(original).unwrap(), saved);
    let text = std::fs::read_to_string(continued).unwrap();
    assert_eq!(text.lines().filter(|s| s.starts_with('{')).count(), 5);
}

#[test]
fn chat_uses_saved_topic_to_answer_a_new_question() {
    let temp = tempfile::tempdir().unwrap();
    let facts = temp.path().join("foods.jsqnl");
    let db = temp.path().join("foods.loope");
    let topics = [
        ("カレー", "じゃがいもと玉ねぎが合います。"),
        ("お好み焼き", "キャベツとねぎが合います。"),
    ];
    let rows: Vec<_> = topics.iter().map(|(name, body)| serde_json::json!({
        "title": format!("{name}の具材"), "body": body,
    }).to_string()).collect();
    std::fs::write(&facts, rows.join("\n")).unwrap();
    assert!(cli().args(["build", "--format", "v4", "--output"]).arg(&db).arg(&facts)
        .output().unwrap().status.success());

    for (name, body) in topics {
        let saved = temp.path().join(format!("{name}.jsqnl"));
        let mut first = cli().args(["chat", "--raw", "--db"]).arg(&db)
            .arg("--session-out").arg(&saved).stdin(Stdio::piped()).stdout(Stdio::null()).spawn().unwrap();
        writeln!(first.stdin.take().unwrap(), "昨日、友達と{name}を作ったよ。").unwrap();
        assert!(first.wait().unwrap().success());
        let transcript = std::fs::read_to_string(&saved).unwrap();
        let row: serde_json::Value = serde_json::from_str(transcript.lines().last().unwrap()).unwrap();
        assert_eq!(row["status"], "Output");
        assert!(!row["response"].as_str().unwrap().is_empty());
        assert!(!row["response"].as_str().unwrap().contains("合います"));

        let mut next = cli().args(["chat", "--raw", "--db"]).arg(&db)
            .arg("--session-in").arg(&saved).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        writeln!(next.stdin.take().unwrap(), "次はどんな具材が合う？\nお好み焼きの具材は？").unwrap();
        let result = next.wait_with_output().unwrap();
        assert!(result.status.success());
        let results: Vec<serde_json::Value> = std::str::from_utf8(&result.stdout).unwrap()
            .lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        assert_eq!(results[0]["status"], "Output");
        assert_eq!(results[0]["assembled_text"], body);
        assert!(results[1]["assembled_text"].as_str().unwrap().contains("キャベツ"));
    }
}

#[test]
fn resumed_chat_resolves_properties_after_feedback_and_drops_the_subject_on_reset() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("geography.loope");
    let input = dir.path().join("geography.jsqnl");
    let body = "夕霧湖は青谷県にある湖です。水深は52メートルです。";
    std::fs::write(
        &input,
        serde_json::json!({"title":"夕霧湖","body":body}).to_string(),
    )
    .unwrap();
    assert!(
        cli()
            .args(["build", "--format", "v3", "--output"])
            .arg(&db)
            .arg(input)
            .output()
            .unwrap()
            .status
            .success()
    );
    let transcript = dir.path().join("topic.jsqnl");
    fn run(db: &Path, flag: &str, session: &Path, input: &str) -> Vec<serde_json::Value> {
        let mut p = cli()
            .args(["chat", "--raw", "--lpar", "1", "--db"])
            .arg(db)
            .arg(flag)
            .arg(session)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        p.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
        let out = p.wait_with_output().unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
    run(
        &db,
        "--session-out",
        &transcript,
        "雑談しよう\n夕霧湖に行ってきたよ\nなるほど\n",
    );
    let saved = std::fs::read_to_string(&transcript).unwrap();
    // Also replay the snapshots created by older releases, which did not record active_topic.
    let legacy: String = saved
        .lines()
        .map(|line| {
            if let Some(json) = line.strip_prefix("-- LoopE state v2 ") {
                let mut v: serde_json::Value = serde_json::from_str(json).unwrap();
                v.as_object_mut().unwrap().remove("active_topic");
                format!("-- LoopE state v1 {v}\n")
            } else {
                format!("{line}\n")
            }
        })
        .collect();
    let old = dir.path().join("older.jsqnl");
    std::fs::write(&old, legacy).unwrap();
    for path in [&old, &transcript] {
        let r = run(
            &db,
            "--session-in",
            path,
            "それはどこにあるの？\nその製造番号は？\n/reset\nどこにあるの？\n",
        );
        assert_eq!(r[0]["assembled_text"], "夕霧湖は青谷県にある湖です。");
        assert_eq!(r[0]["visited"][0]["payload"]["title"], "夕霧湖");
        assert_eq!(r[0]["steps"].as_array().unwrap().len(), 1);
        assert_eq!(r[1]["status"], "Break");
        assert_eq!(r[2]["status"], "Break");
    }
}

#[test]
fn chat_scores_recorded_reactions_with_judgment_parameters() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("chat.jsqnl");
    let prompt = "昨日、友達と陶器を焼いたよ。";
    let choices = [("焼き上がりはどうだった？", 0), ("すごい！ どんな色に仕上がった？", 10_000)];
    let rows: Vec<_> = choices.iter().map(|(reply, energy)|
        serde_json::json!({"kind":"Dialogue", "title":prompt, "prompt":prompt, "body":reply, "emotion_milli":energy}).to_string()
    ).collect();
    std::fs::write(&source, rows.join("\n")).unwrap();
    for format in ["v3", "v4"] {
        let db = dir.path().join(format!("{format}.loope"));
        assert!(cli().args(["build", "--format", format, "--output"]).arg(&db).arg(&source).output().unwrap().status.success());
        let ask = |input: &str, emotion, gyro, budget| {
            let mut child = cli().args(["chat", "--raw", "--db"]).arg(&db)
                .args(["--epar", emotion, "--gpar", gyro, "--lpar", budget])
                .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
            writeln!(child.stdin.take().unwrap(), "{input}").unwrap();
            let output = child.wait_with_output().unwrap();
            assert!(output.status.success());
            serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap()
        };
        for ((text, energy), setting) in choices.iter().zip(["0", "10"]) {
            let reply = ask(prompt, setting, "8", "6");
            assert_eq!(reply["assembled_text"], *text);
            assert_eq!(reply["visited"][0]["energy_milli"], *energy);
        }
        assert_eq!(ask(prompt, "0", "8", "0")["status"], "DripCountExhausted");
        if format == "v4" {
            let variant = "友達と陶器を焼いたよ。";
            let low = ask(variant, "0", "0", "6");
            let high = ask(variant, "0", "10", "6");
            assert_eq!(low["status"], "Output");
            assert_eq!(high["status"], "Output");
            assert_ne!(low["steps"][0]["current_similarity"], high["steps"][0]["current_similarity"]);
        }
    }
}
