use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use loope::graph_engine::DripSession;
use serde::Deserialize;

pub const SCHEMA: &str = "-- SCHEMA: turns (turn INT PRIMARY KEY, segment INT NOT NULL, prompt TEXT NOT NULL, response TEXT NOT NULL, status TEXT NOT NULL)";
pub const RESET: &str = "-- LoopE session reset";
const STATE_PREFIX: &str = "-- LoopE state v2 ";
const OLD_STATE_PREFIX: &str = "-- LoopE state v1 ";

#[derive(Deserialize)]
struct Row {
    turn: i64,
    segment: i64,
    prompt: String,
    response: String,
    status: String,
}

pub fn write_turn(
    out: impl Write,
    session: &DripSession,
    row: &impl serde::Serialize,
) -> Result<()> {
    let mut out = BufWriter::new(out);
    out.write_all(STATE_PREFIX.as_bytes())?;
    serde_json::to_writer(&mut out, session)?;
    writeln!(out)?;
    serde_json::to_writer(&mut out, row)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

pub fn check_journal(path: &Path) -> Result<()> {
    let mut journal = path.as_os_str().to_owned();
    journal.push(".log");
    match fs::metadata(journal) {
        Ok(m) => ensure!(
            m.len() == 0,
            "session has JSQNL journal changes; export the turns table first"
        ),
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

// Read the immutable base written by chat. Copy the accepted rows into a
// continuation so the original transcript stays independently usable.
pub fn restore(
    path: &Path,
    session: &mut DripSession,
    copy: Option<&mut File>,
    bank: &loope::compiler::MemoryBank,
) -> Result<(i64, i64)> {
    check_journal(path)?;
    let mut copy = copy.map(BufWriter::new);
    let mut turn = 0i64;
    let mut segment = 1i64;
    let mut schema_seen = false;
    let mut pending = None;
    let mut legacy_outputs = 0;
    for (i, line) in BufReader::new(File::open(path)?).lines().enumerate() {
        let line = line?;
        let line = line.trim();
        if i == 0 && line.trim_start_matches('\u{feff}') == "-- JSQNL: 1" {
            continue;
        }
        if line == SCHEMA && !schema_seen {
            schema_seen = true;
            continue;
        }
        if let Some((state, legacy)) = line
            .strip_prefix(STATE_PREFIX)
            .map(|s| (s, false))
            .or_else(|| line.strip_prefix(OLD_STATE_PREFIX).map(|s| (s, true)))
        {
            ensure!(
                schema_seen && pending.is_none(),
                "unexpected session state on line {}",
                i + 1
            );
            pending = Some((
                serde_json::from_str::<DripSession>(state)
                    .with_context(|| format!("invalid session state on line {}", i + 1))?,
                legacy,
            ));
        } else if line == RESET && schema_seen {
            ensure!(pending.is_none(), "missing turn before reset");
            session.reset();
            legacy_outputs = 0;
            segment = segment.checked_add(1).context("segment overflow")?;
        } else if line.starts_with("-- SCHEMA") || line.starts_with("-- JSQNL") {
            anyhow::bail!("unexpected session header on line {}", i + 1);
        } else if line.is_empty() || line.starts_with("--") {
            continue;
        } else {
            ensure!(schema_seen, "missing turns schema");
            let r: Row = serde_json::from_str(line)
                .with_context(|| format!("invalid turn on line {}", i + 1))?;
            ensure!(
                turn.checked_add(1) == Some(r.turn) && r.segment >= segment,
                "invalid turn or segment order"
            );
            if r.segment != segment {
                session.reset();
                legacy_outputs = 0;
            }
            if let Some((mut saved, legacy)) = pending.take() {
                legacy_outputs = 0;
                if legacy && saved.turns > session.turns {
                    session.restore_turn(&r.prompt, &r.response, &r.status);
                } else {
                    session.history.push((r.prompt, r.response));
                }
                if legacy {
                    saved.active_topic = session.active_topic.take();
                }
                saved.history = std::mem::take(&mut session.history);
                *session = saved;
            } else {
                if r.status == "Output" && !r.response.is_empty() {
                    legacy_outputs += 1;
                } else {
                    legacy_outputs = 0;
                }
                session.restore_turn(&r.prompt, &r.response, &r.status);
            }
            turn = r.turn;
            segment = r.segment;
        }
        if let Some(f) = &mut copy {
            writeln!(f, "{line}")?;
        }
    }
    ensure!(schema_seen, "missing turns schema");
    ensure!(pending.is_none(), "missing turn after session state");
    if let Some(mut copy) = copy {
        copy.flush()?;
    }
    if legacy_outputs > 0 {
        session.recover_legacy_calculation(bank, legacy_outputs);
    }
    Ok((turn, segment))
}
