use serde_json::Value;
use std::{path::Path, process::Command};
fn run(dir: &Path, args: &[&str]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_loope-compile"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn raw_and_compressed_atoms_obey_the_same_signed_axis() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    std::fs::write(
        dir.join("atoms.jsonl"),
        include_bytes!("../examples/golden-lex.jsonl"),
    )
    .unwrap();
    run(dir, &["golden-build", "lex", "atoms.jsonl", "raw.loope"]);
    run(dir, &["golden-pack", "raw.loope", "db.loope", "fast"]);
    assert_eq!(run(dir, &["golden-verify", "db.loope"])["atom_count"], 2);
    for db in ["raw.loope", "db.loope"] {
        assert_eq!(
            run(dir, &["info", db])["header"]["compressed"],
            db == "db.loope"
        );
        for (axis, term) in [("1000:+1", "必要"), ("1000:-1", "不必要")] {
            let out = run(dir, &["golden-query", db, "100,80,40", "--di", axis]);
            assert_eq!(out["hits"][0]["payload"]["surface"], term);
            assert_eq!(out["di_rejected"], 1);
        }
    }
    // A radius of zero includes all atoms at the exact coordinate.
    let exact = run(
        dir,
        &[
            "golden-query",
            "db.loope",
            "100,80,40",
            "--radius",
            "0",
            "--di",
            "1000:+1",
        ],
    );
    assert_eq!(exact["examined"], 2);
    assert_eq!(exact["di_rejected"], 1);
    assert_eq!(exact["hits"][0]["payload"]["surface"], "必要");

    let single =
        r#"{"surface":"深海","definition":"深い海","coord":{"x":3,"y":4,"z":5},"di_axes":{"8":1}}"#;
    std::fs::write(dir.join("single.jsonl"), single).unwrap();
    run(
        dir,
        &["golden-build", "lex", "single.jsonl", "one-raw.loope"],
    );
    run(dir, &["golden-pack", "one-raw.loope", "one.loope", "fast"]);
    let rejected = run(
        dir,
        &[
            "golden-query",
            "one.loope",
            "3,4,5",
            "--radius",
            "0",
            "--di",
            "8:-1",
        ],
    );
    assert_eq!(rejected["status"], "Break");
    assert_eq!(rejected["blocks_decoded"], 0);

    for (budget, status) in [("1", "Output"), ("0", "DripCountExhausted")] {
        let output = Command::new(env!("CARGO_BIN_EXE_loope-compile"))
            .current_dir(dir)
            .env("LOOPE_CHAT_GOLDEN", dir.join("one.loope"))
            .args(["query", "--lpar", budget, "深海とは？"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(result["outcome"]["status"], status);
        if budget == "1" {
            assert_eq!(result["outcome"]["steps"][0]["db_name"], "one");
            assert_eq!(result["outcome"]["assembled_text"], "深海 — 深い海");
        }
    }
}
