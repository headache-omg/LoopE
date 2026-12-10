use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Result, ensure};
use loope::conversation::DripSession;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tempfile::NamedTempFile;

use super::{MemoryBank, QueryRequest, run_query, session_file};

#[derive(Deserialize)]
pub struct Message {
    id: String,
    revision: usize,
    #[serde(flatten)]
    request: QueryRequest,
}

#[derive(Serialize, Deserialize)]
struct Turn {
    turn: usize,
    segment: usize,
    prompt: String,
    response: String,
    status: String,
}

pub struct Chats {
    dir: PathBuf,
    live: VecDeque<LiveChat>,
}

#[derive(PartialEq)]
struct FileVersion {
    len: u64,
    modified: SystemTime,
    #[cfg(unix)]
    inode: u64,
}

impl FileVersion {
    fn read(file: &File) -> io::Result<Self> {
        let metadata = file.metadata()?;
        Ok(Self {
            len: metadata.len(),
            modified: metadata.modified()?,
            #[cfg(unix)]
            inode: std::os::unix::fs::MetadataExt::ino(&metadata),
        })
    }
}

struct LiveChat {
    id: String,
    revision: i64,
    segment: i64,
    version: FileVersion,
    session: DripSession,
}

impl Chats {
    pub fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            live: VecDeque::new(),
        }
    }

    pub fn forget_runtime(&mut self) {
        self.live.clear();
    }

    fn path(&self, id: &str) -> Result<PathBuf> {
        ensure!(
            id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()),
            "会話IDが無効です。"
        );
        Ok(self.dir.join(format!("{}.jsqnl", id)))
    }

    pub fn list(&self) -> Result<Value> {
        let mut entries = Vec::new();
        if !self.dir.try_exists()? {
            return Ok(json!([]));
        }
        for entry in fs::read_dir(&self.dir)? {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("jsqnl") {
                continue;
            }
            let Some(id) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if self.path(id).is_err() {
                continue;
            }
            if let Some(first) = read_turns(&path)?.next() {
                let first = first?;
                let modified = path
                    .metadata()?
                    .modified()?
                    .duration_since(UNIX_EPOCH)?
                    .as_millis();
                entries.push((
                    modified,
                    json!({"id": id, "title": first.prompt.chars().take(48).collect::<String>()}),
                ));
            }
        }
        entries.sort_by_key(|v| std::cmp::Reverse(v.0));
        Ok(Value::Array(entries.into_iter().map(|v| v.1).collect()))
    }

    pub fn history(&self, id: &str) -> Result<Value> {
        Ok(serde_json::to_value(
            read_turns(&self.path(id)?)?.collect::<Result<Vec<_>>>()?,
        )?)
    }

    pub fn ask(&mut self, bank: &MemoryBank, msg: Message) -> Result<Value> {
        ensure!(
            !msg.request.query.trim().is_empty(),
            "メッセージを入力してください。"
        );
        let path = self.path(&msg.id)?;
        fs::create_dir_all(&self.dir)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.dir.join(".lock"))?;
        lock.lock()?;
        let mut output = NamedTempFile::new_in(&self.dir)?;
        let mut session = DripSession::default();
        let source = match File::open(&path) {
            Ok(file) => Some(file),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        let cached = self
            .live
            .iter()
            .position(|c| c.id == msg.id)
            .and_then(|i| self.live.remove(i));
        let (revision, segment) = if let Some(mut file) = source {
            if let Some(chat) =
                cached.filter(|c| FileVersion::read(&file).ok().as_ref() == Some(&c.version))
            {
                session_file::check_journal(&path)?;
                ensure!(
                    msg.revision == chat.revision as usize,
                    "会話が更新されました。履歴を開き直してください。"
                );
                io::copy(&mut file, output.as_file_mut())?;
                session = chat.session;
                (chat.revision, chat.segment)
            } else {
                writeln!(output, "-- JSQNL: 1\n{}", session_file::SCHEMA)?;
                session_file::restore(&path, &mut session, Some(output.as_file_mut()), bank)?
            }
        } else {
            writeln!(output, "-- JSQNL: 1\n{}", session_file::SCHEMA)?;
            (0, 1)
        };
        ensure!(
            msg.revision == revision as usize,
            "会話が更新されました。履歴を開き直してください。"
        );
        let result =
            run_query(bank, &msg.request, Some(&mut session)).map_err(anyhow::Error::msg)?;
        let row = Turn {
            turn: msg.revision + 1,
            segment: segment as usize,
            prompt: msg.request.query,
            response: result.assembled_text,
            status: result.status,
        };
        session_file::write_turn(&mut output, &session, &row)?;
        let committed = output.persist(&path)?;
        if let Ok(version) = FileVersion::read(&committed) {
            self.live.push_front(LiveChat {
                id: msg.id,
                revision: row.turn as i64,
                segment,
                version,
                session,
            });
        }
        self.live.truncate(32);
        Ok(json!({"row": row}))
    }
}

fn read_turns(path: &Path) -> Result<impl Iterator<Item = Result<Turn>>> {
    Ok(BufReader::new(File::open(path)?)
        .lines()
        .filter_map(|line| match line {
            Ok(line) => {
                let line = line.trim_start_matches('\u{feff}').trim();
                if line.is_empty() || line.starts_with("--") {
                    None
                } else {
                    Some(serde_json::from_str(line).map_err(Into::into))
                }
            }
            Err(err) => Some(Err(err.into())),
        }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(id: &str, revision: usize, query: &str) -> Message {
        serde_json::from_value(json!({
            "id": id, "revision": revision, "query": query,
            "emotion_milli": 3500, "gyro": 8, "lpar": "6", "max_hops": 4,
            "min_similarity_threshold": 0.25, "max_anchor_weight": 0.75, "style_weight": 0.25, "locality_radius": 2
        })).unwrap()
    }

    #[test]
    fn conversation_survives_reopening_and_rejects_stale_writes() {
        let temp = tempfile::tempdir().unwrap();
        let bank = super::super::build_demo_state(256).unwrap().bank;
        let mut chats = Chats::new(temp.path().into());
        let id = "abcdef0123456789abcdef0123456789";
        let other = "00000000000000000000000000000000";
        let mut one_step = message(id, 0, "LoopE とは何ですか？");
        one_step.request.lpar = "1".into();
        let first = chats.ask(&bank, one_step).unwrap();
        assert_eq!(first["row"]["status"], "Output");
        assert!(!first["row"]["response"].as_str().unwrap().is_empty());
        assert!(chats.ask(&bank, message(id, 0, "別の発言")).is_err());
        let mut reopened = Chats::new(temp.path().into());
        let next = reopened.ask(&bank, message(id, 1, "前の回答は？")).unwrap();
        assert_eq!(next["row"]["response"], first["row"]["response"]);
        assert_eq!(reopened.history(id).unwrap().as_array().unwrap().len(), 2);
        assert_eq!(reopened.list().unwrap()[0]["id"], id);
        // A second writer advanced the file while the first process was open.
        let third = chats.ask(&bank, message(id, 2, "前の回答は？")).unwrap();
        assert_eq!(third["row"]["response"], first["row"]["response"]);
        assert_eq!(
            reopened
                .ask(&bank, message(other, 0, "前の回答は？"))
                .unwrap()["row"]["status"],
            "Break"
        );
    }

    #[test]
    fn reopening_restores_calculation_and_replacing_the_topic_releases_it() {
        use loope::compiler::{CompileOptions, compile_items_to_binary};
        let temp = tempfile::tempdir().unwrap();
        let db = temp.path().join("methods.loope");
        compile_items_to_binary(
            loope::bamboo_drip::builtin_formula_seed_items(),
            &db,
            CompileOptions {
                dimensions: 256,
                format_v4: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut bank = MemoryBank::with_dimensions(256).unwrap();
        bank.mount_base_file("methods", &db).unwrap();
        let id = "123456789abcdef0123456789abcdef0";
        let mut chats = Chats::new(temp.path().into());
        let first = chats
            .ask(
                &bank,
                message(id, 0, "45分働いて時給1800円のバイトはいくら稼げますか？"),
            )
            .unwrap();
        assert!(first["row"]["response"].as_str().unwrap().contains("1350"));
        let legacy = "11111111111111111111111111111111";
        let mut old_row = first["row"].clone();
        let old_base = format!("-- JSQNL: 1\n{}\n{old_row}\n", session_file::SCHEMA);
        fs::write(chats.path(legacy).unwrap(), old_base).unwrap();
        let half = chats
            .ask(&bank, message(legacy, 1, "それの半分は？"))
            .unwrap();
        assert!(half["row"]["response"].as_str().unwrap().contains("675"));
        old_row["response"] = "別の回答です。".into();
        fs::write(
            chats.path(legacy).unwrap(),
            format!("-- JSQNL: 1\n{}\n{old_row}\n", session_file::SCHEMA),
        )
        .unwrap();
        let mut unverified = DripSession::default();
        session_file::restore(&chats.path(legacy).unwrap(), &mut unverified, None, &bank).unwrap();
        assert!(unverified.last_bamboo_result.is_none());
        chats.forget_runtime();
        let next = chats.ask(&bank, message(id, 1, "それの半分は？")).unwrap();
        assert!(next["row"]["response"].as_str().unwrap().contains("675"));
        chats.forget_runtime();
        let changed = chats
            .ask(&bank, message(id, 2, "時給2000円なら？"))
            .unwrap();
        assert!(
            changed["row"]["response"]
                .as_str()
                .unwrap()
                .contains("1500")
        );
        chats
            .ask(&bank, message(id, 3, "琵琶湖はどこにありますか？"))
            .unwrap();
        let mut restored = DripSession::default();
        session_file::restore(&chats.path(id).unwrap(), &mut restored, None, &bank).unwrap();
        assert!(restored.last_bamboo_result.is_none());
        assert!(restored.last_bamboo_method.is_none());
        chats.forget_runtime();
        let last = chats.ask(&bank, message(id, 4, "それの半分は？")).unwrap();
        assert!(!last["row"]["response"].as_str().unwrap().contains("750"));
        assert_eq!(chats.history(id).unwrap().as_array().unwrap().len(), 5);
    }
}
