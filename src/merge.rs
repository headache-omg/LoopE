//! 256次元の知識DB（Fact）と会話DB（Dialogue/Style）を、単一の 512次元 `LoopeDb` へ統合する Merge 工程。
//!
//! 512次元ベクトルの空間配置:
//! - `[0..256]`   : 知識（Fact）サブ空間（ストップワード除外済み TF-IDF）
//! - `[256..512]` : 会話（Dialogue / Style）サブ空間（対話コーパス IDF）
//!
//! `LoopeDb` の構造自体は変更せず、`FixedVector<512>` を持つ単一 DB として検索・保存できる。

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::knowledge::{
    ClusterCategory, DIMENSIONS, DialoguePair, FixedVector, KnowledgeRecord, LOOPE_EXTENSION,
    LoopeCodec, LoopeDb, MERGED_DIMENSIONS, VectorSearchError,
};
use crate::vector_compiler::{Article, ArticleDb};

const MERGED_FORMAT: &str = "loope-merged-512-v1";
const DIALOGUE_FORMAT: &str = "loope-dialogues-v1";

/// 統合512次元 DB 内のレコード種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MergedLane {
    Fact,
    Dialogue,
    Style,
}

/// 統合512次元 DB のカテゴリー（種別と元クラスタ番号を保持）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergedCategory {
    pub lane: MergedLane,
    pub cluster: usize,
}

impl ClusterCategory for MergedCategory {
    fn cluster_id(&self) -> Option<usize> {
        Some(self.cluster)
    }
}

/// 統合512次元 `LoopeDb` のレコード本体。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MergedPayload {
    Fact(Article),
    Dialogue(DialoguePair),
    Style(DialoguePair),
}

pub type MergedRecord =
    KnowledgeRecord<MergedPayload, FixedVector<MERGED_DIMENSIONS>, MergedCategory, Value, Value>;

/// 知識・会話・スタイルを512次元ベクトル空間に統合した単一 `LoopeDb`。
pub type MergedDb = LoopeDb<String, MergedRecord>;

/// Merge 工程の統計レポート。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergeReport {
    pub dimensions: usize,
    pub fact_records: usize,
    pub dialogue_records: usize,
    pub style_records: usize,
    pub total_records: usize,
}

/// `loope-dialogues-v1` アセットの読み込み済み表現。
#[derive(Debug, Clone, Deserialize)]
pub struct DialogueAsset {
    pub format: String,
    pub idf: Vec<f32>,
    pub records: Vec<(String, RawDialogueRecord)>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawDialogueRecord {
    pub data: RawDialogueData,
    pub vector: Vec<f32>,
    pub category: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawDialogueData {
    pub messages: Vec<RawDialogueMessage>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawDialogueMessage {
    pub role: String,
    pub content: String,
}

impl DialogueAsset {
    pub fn load(path: &Path) -> io::Result<Self> {
        if path.extension().and_then(|e| e.to_str()) != Some(LOOPE_EXTENSION) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected a .loope dialogue file",
            ));
        }
        let bytes = fs::read(path)?;
        let asset: Self = serde_json::from_slice(&bytes)?;
        if asset.format != DIALOGUE_FORMAT {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported dialogue format: {}", asset.format),
            ));
        }
        if asset.idf.len() != DIMENSIONS || asset.idf.iter().any(|x| !x.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid 256-dim idf vector in dialogue asset",
            ));
        }
        Ok(asset)
    }
}

/// 512次元マージDB用のクエリベクトライザ（前半256: Fact空間、後半256: Dialogue空間）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergedQuerySpace {
    pub fact_document_count: f64,
    pub fact_frequencies: BTreeMap<String, usize>,
    pub dialogue_idf: Vec<f32>,
}

impl MergedQuerySpace {
    pub fn from_sources(fact_db: &ArticleDb, dialogue_idf: Vec<f32>) -> Self {
        let mut fact_frequencies = BTreeMap::<String, usize>::new();
        let mut fact_document_count = 0_usize;
        for (_, record) in fact_db.iter() {
            fact_document_count += 1;
            let unique: BTreeSet<String> = article_content_terms(&record.data).collect();
            for term in unique {
                *fact_frequencies.entry(term).or_default() += 1;
            }
        }
        let dialogue_idf = if dialogue_idf.len() == DIMENSIONS {
            dialogue_idf
        } else {
            vec![1.0; DIMENSIONS]
        };
        Self {
            fact_document_count: fact_document_count as f64,
            fact_frequencies,
            dialogue_idf,
        }
    }

    pub fn from_merged_db(db: &MergedDb, dialogue_idf: Vec<f32>) -> Self {
        let mut fact_frequencies = BTreeMap::<String, usize>::new();
        let mut fact_document_count = 0_usize;
        for (_, record) in db.iter() {
            if let MergedPayload::Fact(article) = &record.data {
                fact_document_count += 1;
                let unique: BTreeSet<String> = article_content_terms(article).collect();
                for term in unique {
                    *fact_frequencies.entry(term).or_default() += 1;
                }
            }
        }
        let dialogue_idf = if dialogue_idf.len() == DIMENSIONS {
            dialogue_idf
        } else {
            vec![1.0; DIMENSIONS]
        };
        Self {
            fact_document_count: fact_document_count as f64,
            fact_frequencies,
            dialogue_idf,
        }
    }

    /// テキストの Fact サブ空間（256次元、ストップワード除外）ベクトルを生成する。
    pub fn vectorize_fact(&self, text: &str) -> [f32; DIMENSIONS] {
        let mut vector = [0.0_f32; DIMENSIONS];
        let mut counts = BTreeMap::<String, usize>::new();
        for term in tokenize_fact_terms(text) {
            *counts.entry(term).or_default() += 1;
        }
        for (term, count) in counts {
            let df = self.fact_frequencies.get(&term).copied().unwrap_or(0);
            let hash = fnv1a_hash(&term);
            let bucket = (hash % DIMENSIONS as u64) as usize;
            let idf = ((self.fact_document_count + 1.0) / (df as f64 + 1.0)).ln();
            let weight = ((1.0 + (count as f64).ln()) * idf) as f32;
            vector[bucket] += if hash >> 63 == 0 { weight } else { -weight };
        }
        normalize_slice(&mut vector);
        vector
    }

    /// テキストの Dialogue サブ空間（256次元、会話語を保持）ベクトルを生成する。
    pub fn vectorize_dialogue(&self, text: &str) -> [f32; DIMENSIONS] {
        vectorize_dialogue_with_idf(text, &self.dialogue_idf)
    }

    /// クエリを 512 次元ベクトル `[fact_256 | dialogue_256]` に写像する。
    /// ストップワードのみの雑談クエリでは前半 256 次元が自動的にゼロになり、
    /// 会話サブ空間のみが活性化する。内容語がある場合は Fact サブ空間をやや優先しつつ
    /// 両サブ空間を1つの512次元クエリへ合成する。
    pub fn vectorize_query(&self, text: &str) -> [f32; MERGED_DIMENSIONS] {
        let fact_half = self.vectorize_fact(text);
        let dialogue_half = self.vectorize_dialogue(text);
        merge_query_halves(&fact_half, &dialogue_half, 1.0, 0.70)
    }
}

/// 256次元 Fact ベクトルを 512次元 `[fact | 0]` へリフトする。
pub fn lift_fact_vector(v256: &[f32]) -> Result<FixedVector<MERGED_DIMENSIONS>, VectorSearchError> {
    if v256.len() != DIMENSIONS {
        return Err(VectorSearchError::InvalidRecordDimension {
            expected: DIMENSIONS,
            actual: v256.len(),
        });
    }
    if v256.iter().any(|x| !x.is_finite()) {
        return Err(VectorSearchError::NonFiniteRecord);
    }
    let mut out = vec![0.0_f32; MERGED_DIMENSIONS];
    out[..DIMENSIONS].copy_from_slice(v256);
    normalize_slice(&mut out);
    FixedVector::new(out)
}

/// 256次元 Dialogue/Style ベクトルを 512次元 `[0 | dialogue]` へリフトする。
pub fn lift_dialogue_vector(
    v256: &[f32],
) -> Result<FixedVector<MERGED_DIMENSIONS>, VectorSearchError> {
    if v256.len() != DIMENSIONS {
        return Err(VectorSearchError::InvalidRecordDimension {
            expected: DIMENSIONS,
            actual: v256.len(),
        });
    }
    if v256.iter().any(|x| !x.is_finite()) {
        return Err(VectorSearchError::NonFiniteRecord);
    }
    let mut out = vec![0.0_f32; MERGED_DIMENSIONS];
    out[DIMENSIONS..].copy_from_slice(v256);
    normalize_slice(&mut out);
    FixedVector::new(out)
}

/// 2つの256次元サブベクトルを結合し、512次元単位ベクトルを合成する。
pub fn merge_query_halves(
    fact_256: &[f32; DIMENSIONS],
    dialogue_256: &[f32; DIMENSIONS],
    fact_weight: f32,
    dialogue_weight: f32,
) -> [f32; MERGED_DIMENSIONS] {
    let mut out = [0.0_f32; MERGED_DIMENSIONS];
    let fw = if fact_weight.is_finite() {
        fact_weight.max(0.0)
    } else {
        0.0
    };
    let dw = if dialogue_weight.is_finite() {
        dialogue_weight.max(0.0)
    } else {
        0.0
    };
    for (dst, &src) in out[..DIMENSIONS].iter_mut().zip(fact_256.iter()) {
        *dst = if src.is_finite() { src * fw } else { 0.0 };
    }
    for (dst, &src) in out[DIMENSIONS..].iter_mut().zip(dialogue_256.iter()) {
        *dst = if src.is_finite() { src * dw } else { 0.0 };
    }
    normalize_slice(&mut out);
    out
}

/// 256次元の `ArticleDb`（知識）と `DialogueAsset`（会話）を単一の 512次元 `MergedDb` へ統合する。
pub fn merge_databases(
    fact_db: &ArticleDb,
    dialogue_asset: &DialogueAsset,
) -> io::Result<(MergedDb, MergedQuerySpace, MergeReport)> {
    let mut merged = MergedDb::default();
    let mut fact_count = 0_usize;
    let mut dialogue_count = 0_usize;
    let mut style_count = 0_usize;

    // 1. Fact レコードを [0..256] へ統合
    for (id, rec) in fact_db.iter() {
        let vector = lift_fact_vector(&rec.vector).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid fact vector for id {id}: {e}"),
            )
        })?;
        merged.insert(
            format!("fact:{id}"),
            MergedRecord {
                data: MergedPayload::Fact(rec.data.clone()),
                vector,
                category: MergedCategory {
                    lane: MergedLane::Fact,
                    cluster: rec.category,
                },
                relations: rec.relations.clone(),
                metadata: serde_json::to_value(&rec.metadata).unwrap_or(Value::Null),
            },
        );
        fact_count += 1;
    }

    // 2. Dialogue レコード（ユーザー発話⇔応答ペア）と Style レコードを [256..512] へ統合
    let mut openers: Vec<(String, String, u16, Vec<f32>, usize)> = Vec::new();
    let mut closers: Vec<(String, u16)> = Vec::new();
    let mut seen_prompts = BTreeSet::<String>::new();

    for (rec_idx, (id, raw)) in dialogue_asset.records.iter().enumerate() {
        if raw.vector.len() != DIMENSIONS || raw.vector.iter().any(|x| !x.is_finite()) {
            continue;
        }

        // 各 user -> assistant ペアから会話レコードを抽出
        for (turn_idx, pair) in raw.data.messages.windows(2).enumerate() {
            if pair[0].role != "user" || pair[1].role != "assistant" {
                continue;
            }
            let prompt = pair[0].content.trim();
            let response = pair[1].content.trim();
            if prompt.is_empty() || response.is_empty() {
                continue;
            }
            let prompt_chars = prompt.chars().count();
            let response_chars = response.chars().count();
            if !(3..=240).contains(&prompt_chars) || !(4..=420).contains(&response_chars) {
                continue;
            }
            let dedup_key = prompt.to_ascii_lowercase();
            if !seen_prompts.insert(dedup_key) {
                continue;
            }

            // ユーザー発話プロンプト自体を対話 IDF で256次元化し、会話全体ベクトルと軽く合成して [256..512] へ配置
            let mut prompt_vec = vectorize_dialogue_with_idf(prompt, &dialogue_asset.idf);
            if prompt_vec.iter().all(|&v| v == 0.0) {
                prompt_vec.copy_from_slice(&raw.vector);
            } else {
                for (p, &conv) in prompt_vec.iter_mut().zip(raw.vector.iter()) {
                    *p = *p * 0.85 + conv * 0.15;
                }
                normalize_slice(&mut prompt_vec);
            }
            let Ok(vector) = lift_dialogue_vector(&prompt_vec) else {
                continue;
            };
            let emotion_milli = estimate_english_emotion_milli(response);
            let tok = 50_000_u32 + (dialogue_count as u32);
            merged.insert(
                format!("dialogue:{id}:{turn_idx}"),
                MergedRecord {
                    data: MergedPayload::Dialogue(DialoguePair {
                        prompt: prompt.to_string(),
                        response: response.to_string(),
                        response_tokens: vec![tok],
                        emotion_milli,
                        ending: String::new(),
                    }),
                    vector,
                    category: MergedCategory {
                        lane: MergedLane::Dialogue,
                        cluster: raw.category,
                    },
                    relations: Value::Null,
                    metadata: serde_json::json!({ "source_id": id, "turn": turn_idx }),
                },
            );
            dialogue_count += 1;
            // 1会話あたり先頭の代表ターンを中心に格納しつつ、自己紹介系ターンは優先保持
            if turn_idx >= 1 && !prompt.to_ascii_lowercase().contains("who are you") {
                break;
            }
        }

        // スタイル候補（導入・結びフレーズ）を収集
        for msg in &raw.data.messages {
            if msg.role != "assistant" {
                continue;
            }
            let sentences = split_sentences(&msg.content);
            if let Some(first) = sentences.first()
                && is_clean_english_opener(first)
            {
                let emo = estimate_english_emotion_milli(first);
                openers.push((
                    format!("{id}#{rec_idx}"),
                    first.clone(),
                    emo,
                    raw.vector.clone(),
                    raw.category,
                ));
            }
            if let Some(last) = sentences.last()
                && is_clean_english_closer(last)
            {
                let emo = estimate_english_emotion_milli(last);
                closers.push((last.clone(), emo));
            }
        }
    }

    let mut unique_closers = BTreeMap::<String, u16>::new();
    for (text, emo) in closers {
        unique_closers.entry(text).or_insert(emo);
    }
    let closer_list: Vec<(String, u16)> = unique_closers.into_iter().collect();

    let mut seen_openers = BTreeSet::<String>::new();
    let mut token_cursor = 10_000_u32;
    for (idx, (id, opener, opener_emo, raw_vec, category)) in openers.into_iter().enumerate() {
        if !seen_openers.insert(opener.clone()) {
            continue;
        }
        let ending = closer_list
            .iter()
            .min_by_key(|(_, closer_emo)| opener_emo.abs_diff(*closer_emo))
            .map(|(text, _)| text.clone())
            .unwrap_or_else(|| "Let me know if you have any more questions.".into());

        let Ok(vector) = lift_dialogue_vector(&raw_vec) else {
            continue;
        };
        let open_tok = token_cursor;
        let end_tok = token_cursor + 1;
        token_cursor += 2;
        merged.insert(
            format!("style:{idx}"),
            MergedRecord {
                data: MergedPayload::Style(DialoguePair {
                    prompt: String::new(),
                    response: opener,
                    response_tokens: vec![open_tok, end_tok],
                    emotion_milli: opener_emo,
                    ending,
                }),
                vector,
                category: MergedCategory {
                    lane: MergedLane::Style,
                    cluster: category,
                },
                relations: Value::Null,
                metadata: serde_json::json!({ "source_id": id }),
            },
        );
        style_count += 1;
    }

    let query_space = MergedQuerySpace::from_sources(fact_db, dialogue_asset.idf.clone());
    let report = MergeReport {
        dimensions: MERGED_DIMENSIONS,
        fact_records: fact_count,
        dialogue_records: dialogue_count,
        style_records: style_count,
        total_records: fact_count + dialogue_count + style_count,
    };

    Ok((merged, query_space, report))
}

#[derive(Serialize, Deserialize)]
struct MergedEnvelope<R> {
    format: String,
    dimensions: usize,
    dialogue_idf: Vec<f32>,
    records: Vec<R>,
}

/// 512次元 `MergedDb` を `.loope` ファイルとして読み書きするコーデック。
pub struct MergedCodec {
    pub dialogue_idf: Vec<f32>,
}

impl Default for MergedCodec {
    fn default() -> Self {
        Self {
            dialogue_idf: vec![1.0; DIMENSIONS],
        }
    }
}

impl LoopeCodec<MergedDb> for MergedCodec {
    fn decode(&self, bytes: &[u8]) -> io::Result<MergedDb> {
        let envelope: MergedEnvelope<(String, MergedRecord)> = serde_json::from_slice(bytes)?;
        if envelope.format != MERGED_FORMAT || envelope.dimensions != MERGED_DIMENSIONS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported merged .loope format or dimension",
            ));
        }
        let mut db = MergedDb::default();
        for (key, record) in envelope.records {
            if db.insert(key, record).is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "duplicate key in merged .loope file",
                ));
            }
        }
        Ok(db)
    }

    fn encode(&self, database: &MergedDb) -> io::Result<Vec<u8>> {
        let records: Vec<(&String, &MergedRecord)> = database.iter().collect();
        let envelope = MergedEnvelope {
            format: MERGED_FORMAT.to_string(),
            dimensions: MERGED_DIMENSIONS,
            dialogue_idf: if self.dialogue_idf.len() == DIMENSIONS {
                self.dialogue_idf.clone()
            } else {
                vec![1.0; DIMENSIONS]
            },
            records,
        };
        serde_json::to_vec(&envelope).map_err(io::Error::from)
    }
}

/// マージ済み 512次元 `.loope` ファイルから `MergedDb` と `MergedQuerySpace` を一括読み込みする。
pub fn load_merged_file(path: &Path) -> io::Result<(MergedDb, MergedQuerySpace)> {
    if path.extension().and_then(|e| e.to_str()) != Some(LOOPE_EXTENSION) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a .loope file",
        ));
    }
    let bytes = fs::read(path)?;
    let envelope: MergedEnvelope<(String, MergedRecord)> = serde_json::from_slice(&bytes)?;
    if envelope.format != MERGED_FORMAT || envelope.dimensions != MERGED_DIMENSIONS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported merged format: {}", envelope.format),
        ));
    }
    let mut db = MergedDb::default();
    for (key, record) in envelope.records {
        db.insert(key, record);
    }
    let query_space = MergedQuerySpace::from_merged_db(&db, envelope.dialogue_idf);
    Ok((db, query_space))
}

/// 512次元 `MergedDb` と `dialogue_idf` を単一の `.loope` ファイルへアトミック保存する。
pub fn save_merged_file(
    path: &Path,
    db: &MergedDb,
    query_space: &MergedQuerySpace,
) -> io::Result<()> {
    let codec = MergedCodec {
        dialogue_idf: query_space.dialogue_idf.clone(),
    };
    if path.extension().and_then(|e| e.to_str()) != Some(LOOPE_EXTENSION) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a .loope file",
        ));
    }
    let bytes = codec.encode(db)?;
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
    let (temp, mut file) = loop {
        let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let temp = path.with_extension(format!("loope.{}.{serial}.tmp", std::process::id()));
        match File::create_new(&temp) {
            Ok(file) => break (temp, file),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    };
    let written = file.write_all(&bytes).and_then(|()| file.sync_all());
    drop(file);
    let result = written.and_then(|()| fs::rename(&temp, path));
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

/// 英語ストップワードを除外した Fact 用トークン化。
pub fn tokenize_fact_terms(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| word.chars().count() >= 3)
        .map(str::to_lowercase)
        .filter(|word| !is_english_stopword(word))
}

/// 記事タイトル・説明・概要からストップワード除外済み語彙を取り出す。
pub fn article_content_terms(article: &Article) -> impl Iterator<Item = String> + '_ {
    [&article.name, &article.description, &article.summary]
        .into_iter()
        .filter_map(Option::as_deref)
        .flat_map(tokenize_fact_terms)
}

/// 会話検索用のトークン化（`who` / `are` / `you` / `hi` などの会話語を保持）。
pub fn tokenize_dialogue_terms(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| word.chars().count() >= 2)
        .map(str::to_lowercase)
}

fn is_english_stopword(word: &str) -> bool {
    matches!(
        word,
        "the"
            | "and"
            | "for"
            | "are"
            | "but"
            | "not"
            | "you"
            | "your"
            | "yours"
            | "who"
            | "whom"
            | "whose"
            | "what"
            | "which"
            | "where"
            | "when"
            | "why"
            | "how"
            | "this"
            | "that"
            | "these"
            | "those"
            | "with"
            | "from"
            | "into"
            | "onto"
            | "over"
            | "under"
            | "about"
            | "there"
            | "here"
            | "have"
            | "has"
            | "had"
            | "was"
            | "were"
            | "been"
            | "being"
            | "can"
            | "could"
            | "will"
            | "would"
            | "shall"
            | "should"
            | "may"
            | "might"
            | "must"
            | "did"
            | "does"
            | "doing"
            | "done"
            | "hello"
            | "hey"
            | "please"
            | "thanks"
            | "thank"
            | "tell"
            | "know"
            | "just"
            | "like"
            | "some"
            | "more"
            | "very"
            | "also"
            | "than"
            | "then"
            | "them"
            | "they"
            | "their"
            | "ours"
            | "our"
            | "his"
            | "her"
            | "its"
            | "she"
            | "him"
            | "out"
            | "all"
            | "any"
            | "one"
            | "two"
    )
}

fn fnv1a_hash(term: &str) -> u64 {
    term.bytes().fold(0xcbf29ce484222325_u64, |state, byte| {
        (state ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

fn vectorize_dialogue_with_idf(text: &str, idf: &[f32]) -> [f32; DIMENSIONS] {
    let mut vector = [0.0_f32; DIMENSIONS];
    let mut counts = BTreeMap::<String, usize>::new();
    for term in tokenize_dialogue_terms(text) {
        *counts.entry(term).or_default() += 1;
    }
    for (term, count) in counts {
        let hash = fnv1a_hash(&term);
        let bucket = (hash % DIMENSIONS as u64) as usize;
        let bucket_idf = idf.get(bucket).copied().unwrap_or(1.0);
        let weight = (1.0 + (count as f64).ln()) as f32 * bucket_idf;
        vector[bucket] += if hash >> 63 == 0 { weight } else { -weight };
    }
    normalize_slice(&mut vector);
    vector
}

pub(crate) fn normalize_slice(vector: &mut [f32]) {
    let norm = vector
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return;
    }
    for value in vector.iter_mut() {
        *value = (f64::from(*value) / norm) as f32;
    }
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch == '\n' {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                sentences.push(trimmed.to_string());
            }
            current.clear();
            continue;
        }
        current.push(ch);
        if matches!(ch, '.' | '!' | '?') {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                sentences.push(trimmed.to_string());
            }
            current.clear();
        }
    }
    let trimmed = current.trim();
    if !trimmed.is_empty() {
        sentences.push(trimmed.to_string());
    }
    sentences
}

fn is_clean_english_opener(sentence: &str) -> bool {
    let len = sentence.chars().count();
    if !(4..=24).contains(&len) || !sentence.is_ascii() {
        return false;
    }
    const ALLOWED: &[&str] = &[
        "Sure.",
        "Sure!",
        "Sure,",
        "Certainly.",
        "Certainly!",
        "Of course.",
        "Of course!",
        "Absolutely.",
        "Absolutely!",
        "Good question.",
        "Good question!",
        "Great question.",
        "Great question!",
        "Happy to help.",
        "Happy to help!",
        "Glad to help.",
        "Glad to help!",
        "Yes.",
        "Yes!",
    ];
    ALLOWED.contains(&sentence)
}

fn is_clean_english_closer(sentence: &str) -> bool {
    let len = sentence.chars().count();
    if !(10..=56).contains(&len) || !sentence.is_ascii() {
        return false;
    }
    let lower = sentence.to_ascii_lowercase();
    let has_cue = lower.contains("hope that helps")
        || lower.contains("hope this helps")
        || lower.contains("happy to help")
        || lower.contains("glad to help")
        || lower == "do you have any more questions?"
        || lower == "do you have any other questions?"
        || lower == "let me know if you have any more questions."
        || lower == "let me know if you have any more questions!"
        || lower == "let me know if you have any other questions."
        || lower == "let me know if you have any other questions!";
    let has_specific_topic = lower.contains("fruit")
        || lower.contains("artist")
        || lower.contains("english")
        || lower.contains("language")
        || lower.contains("jason")
        || lower.contains("recipe");
    has_cue && !has_specific_topic
}

fn estimate_english_emotion_milli(text: &str) -> u16 {
    let lower = text.to_ascii_lowercase();
    let mut score: i32 = 2_500;
    if text.contains('!') {
        score += 5_500;
    } else if text.ends_with('.') {
        score -= 1_200;
    }
    if lower.contains("great") || lower.contains("absolutely") {
        score += 1_500;
    } else if lower.contains("certainly") || lower.contains("glad") {
        score -= 500;
    } else if lower.contains("good") || lower.contains("happy") {
        score += 800;
    }
    score.clamp(0, 10_000) as u16
}
