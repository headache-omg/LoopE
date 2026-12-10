//! 機械ネイティブ・バイナリ（`LOOPEB03` / `LOOPEB02` 互換）コンパイラ、オンデマンドDBローダー、
//! および既存記憶DB（`PreLearning`）＋追加記憶DB（`PostLearning` / `INJECT`）の複数マウント基盤。
//!
//! 設計要点:
//! 1. 次元数 `D` はアセット数ではなくモデル解像度としてヘッダで指定する（既定 256D、非量子化 `f32`）。
//! 2. 入力（`.jsqnl` / `LOOPEF01` / `loope-article-vectors-v1` / `loope-dialogues-v1`）を
//!    純粋 Rust でマルチスレッド・ストリーミング読み込み（Python・外部プロセス不要）。
//! 3. 特徴・エンティティ関連グラフ構築 → 非同期ラベル伝播カテゴリ集約 → 物理近接並べ替え（Locality Ordering）
//!    → 近傍平滑化付き `D` 次元 `f32` ベクトル算出 → 固定長バイナリ `LOOPEB03` 出力。
//! 4. 読み取り専用の既存記憶DBはヘッダ（96B）と軽量ピボット表のみを RAM に置き、
//!    ノード・ベクトル・エッジ・索引・ペイロードをすべてオンデマンド読み込みする（起動ほぼ 0ms・省メモリ）。
//! 5. 動的追加（`INJECT` / `PostLearning`）は独立した書き込み可能な追加記憶DBへ反映し、
//!    巨大な既存記憶DBを一切書き換えずに複数同時マウントして横断探索できる。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(not(unix))]
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::knowledge::{DEFAULT_DIMENSIONS, LOOPE_EXTENSION, normalize_f32};
use crate::learning::{PostLearning, PreLearning};

pub const BINARY_MAGIC_V2: &[u8; 8] = b"LOOPEB02";
pub const BINARY_MAGIC: &[u8; 8] = b"LOOPEB03";
const BINARY_VERSION_V2: u32 = 2;
const BINARY_VERSION: u32 = 3;
const LOOPEF01_MAGIC: &[u8; 8] = b"LOOPEF01";
const HEADER_SIZE_V2: usize = 96;
const HEADER_SIZE: usize = 128;
const NODE_RECORD_SIZE: usize = 32;
const EDGE_RECORD_SIZE: usize = 8;
const BUCKET_RECORD_SIZE: usize = 20;
const CATEGORY_RECORD_SIZE: usize = 28;
const PIVOT_TARGET_COUNT: usize = 1024;
const RAM_CATEGORY_CACHE_LIMIT: usize = 8_192;
pub const MAX_DIMENSIONS: usize = 65_536;
const MAX_NODE_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
const MAX_CATEGORY_NAME_BYTES: usize = 65_536;

fn validate_dimensions(dimensions: usize) -> io::Result<()> {
    if dimensions == 0 || dimensions > MAX_DIMENSIONS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("dimensions must be in 1..={MAX_DIMENSIONS}, got {dimensions}"),
        ));
    }
    Ok(())
}

const DF_TABLE_BITS: usize = 22;
const DF_TABLE_SIZE: usize = 1 << DF_TABLE_BITS;
const DF_TABLE_MASK: usize = DF_TABLE_SIZE - 1;

const TAG_MASK: u64 = 0x000F;
const TAG_ENTITY: u64 = 1;
const TAG_LINK: u64 = 2;
const TAG_TERM: u64 = 3;
const TAG_SHINGLE: u64 = 4;
const TAG_BIGRAM: u64 = 5;
const TAG_HIRA_TERM: u64 = 6;
// 見出し（質問・タイトル）専用特徴タグ（LOOPEB03 フォーマット互換、下位4ビットのみ置換）
const TAG_HEAD_TERM: u64 = 7;
const TAG_HEAD_SHINGLE: u64 = 8;
const TAG_HEAD_BIGRAM: u64 = 9;
const TAG_HEAD_HIRA_TERM: u64 = 10;
// 学習時同義語展開（Compile-Time Synonym Expansion）専用タグ
const TAG_HEAD_SYN: u64 = 11;

/// 通常のテキスト特徴ハッシュ（`TAG_TERM`/`SHINGLE`/`BIGRAM`/`HIRA_TERM`）を見出し専用タグへ変換する。
#[inline]
pub fn to_head_feature_hash(hash: u64) -> Option<u64> {
    let head_tag = match hash & TAG_MASK {
        TAG_TERM => TAG_HEAD_TERM,
        TAG_SHINGLE => TAG_HEAD_SHINGLE,
        TAG_BIGRAM => TAG_HEAD_BIGRAM,
        TAG_HIRA_TERM => TAG_HEAD_HIRA_TERM,
        _ => return None,
    };
    Some((hash & !TAG_MASK) | head_tag)
}

/// 通常の単語特徴ハッシュ（`TAG_TERM`）を学習時同義語タグ（`TAG_HEAD_SYN`）へ変換する。
#[inline]
pub fn to_syn_feature_hash(hash: u64) -> Option<u64> {
    if (hash & TAG_MASK) == TAG_TERM {
        Some((hash & !TAG_MASK) | TAG_HEAD_SYN)
    } else {
        None
    }
}

/// 見出し専用タグ・同義語タグの特徴ハッシュを通常のテキスト特徴タグへ戻す（ベクトル射影用）。
#[inline]
pub fn from_head_feature_hash(hash: u64) -> u64 {
    let base_tag = match hash & TAG_MASK {
        TAG_HEAD_TERM | TAG_HEAD_SYN => TAG_TERM,
        TAG_HEAD_SHINGLE => TAG_SHINGLE,
        TAG_HEAD_BIGRAM => TAG_BIGRAM,
        TAG_HEAD_HIRA_TERM => TAG_HIRA_TERM,
        other => other,
    };
    (hash & !TAG_MASK) | base_tag
}

/// 特徴ハッシュが見出し専用タグ（`TAG_HEAD_*`、`TAG_HEAD_SYN` を含む）かを返す。
#[inline]
pub fn is_head_feature_hash(hash: u64) -> bool {
    matches!(
        hash & TAG_MASK,
        TAG_HEAD_TERM | TAG_HEAD_SHINGLE | TAG_HEAD_BIGRAM | TAG_HEAD_HIRA_TERM | TAG_HEAD_SYN
    )
}

/// 特徴ハッシュが学習時同義語タグ（`TAG_HEAD_SYN`）かを返す。
#[inline]
pub fn is_syn_feature_hash(hash: u64) -> bool {
    (hash & TAG_MASK) == TAG_HEAD_SYN
}

#[inline]
fn tagged_hash(tag: u64, bytes: &[u8]) -> u64 {
    tagged_hash_salted(tag, bytes, 0)
}

/// Exact, case-preserving key written for a source record's declared entity.
pub(crate) fn entity_key_hash(key: &str) -> u64 {
    tagged_hash(TAG_ENTITY, key.as_bytes())
}

/// 単語文字列から `TAG_TERM` 特徴ハッシュ（語彙地図 `LXMAP001` のキーと同一形式）を算出する。
#[inline]
pub fn term_feature_hash(word: &str) -> u64 {
    tagged_hash(TAG_TERM, word.as_bytes())
}

#[inline]
fn tagged_hash_salted(tag: u64, bytes: &[u8], salt: u64) -> u64 {
    let base = fnv1a_bytes(bytes) ^ salt ^ tag.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (splitmix64(base) & !TAG_MASK) | (tag & TAG_MASK)
}

/// 特徴ハッシュがシャングルやひらがな機能語ではなく「主要内容語（漢字・カタカナ・ASCII語／バイグラム）」かを返す。
pub fn is_content_term_hash(hash: u64) -> bool {
    let tag = hash & TAG_MASK;
    matches!(tag, TAG_TERM | TAG_BIGRAM | TAG_HEAD_TERM | TAG_HEAD_BIGRAM)
}

/// 特徴ハッシュがバイグラムを除く単一内容語（`TAG_TERM` / `TAG_HEAD_TERM`）かを返す。
pub fn is_unigram_content_term_hash(hash: u64) -> bool {
    matches!(hash & TAG_MASK, TAG_TERM | TAG_HEAD_TERM)
}

/// 日本語の依頼・疑問表現に頻出する1文字漢字語幹（「教えて」「知りたい」「思う」「何」等）かを返す。
/// これらを必須エンティティ語から外すことで、「太陽系について教えて」のような自然な日本語クエリが
/// 2語厳格一致ガードで誤って Break されるのを防ぐ。
pub fn is_japanese_query_helper_hash(hash: u64) -> bool {
    let base = from_head_feature_hash(hash);
    const HELPERS: &[&str] = &[
        "教", "知", "思", "何", "誰", "見", "言", "聞", "書", "話", "調", "頼",
    ];
    HELPERS
        .iter()
        .any(|s| tagged_hash(TAG_TERM, s.as_bytes()) == base)
}

/// 特徴ハッシュの種別に応じたクエリ時・コンパイル時の基本重み係数を返す。
/// 漢字・カタカナ・ASCII 語を最重視し、ひらがな機能語や部分シャングルの過大影響を抑制する。
pub fn feature_tag_scale(hash: u64) -> f64 {
    match hash & TAG_MASK {
        TAG_TERM | TAG_BIGRAM | TAG_HEAD_TERM | TAG_HEAD_BIGRAM => 1.0,
        TAG_SHINGLE | TAG_HEAD_SHINGLE => 0.25,
        TAG_HIRA_TERM | TAG_HEAD_HIRA_TERM => 0.22,
        _ => 1.0,
    }
}

/// コンパイル時の設定。
#[derive(Debug, Clone, Copy)]
pub struct CompileOptions {
    /// モデルの表現解像度となる次元数 `D`（既定: 256、`f32` 非量子化）。
    pub dimensions: usize,
    /// 入力ソース1件あたりの最大読み込み件数（`None` で全件）。
    pub max_records_per_source: Option<usize>,
    /// 1ノードあたり保持する最大関連エッジ数（最大 255）。
    pub max_edges_per_node: usize,
    /// 1つの特徴ハッシュに紐づける最大ポスティング数（高頻度ノイズによる O(N^2) を防止）。
    pub max_postings_per_feature: usize,
    /// エントリ索引に登録する 1 ノードあたりの上位特徴数。
    pub max_index_features_per_node: usize,
    /// 曖昧さ回避ページをコンパイル時に除外するか（既定: `true`）。
    pub skip_disambiguation: bool,
    /// 教師あり `.jsqnl` 読み込み時の最小品質スコア（1..=5、既定: 2 で低品質ノイズを除外）。
    pub min_quality: u8,
    /// `LOOPEB04` 次世代バイナリ形式（Q/K/V 隣接ベクトル・重み付き統合ポスティング・内蔵 DI・軽量バイナリペイロード）で出力するか。
    pub format_v4: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            dimensions: DEFAULT_DIMENSIONS,
            max_records_per_source: None,
            max_edges_per_node: 8,
            max_postings_per_feature: 48,
            max_index_features_per_node: 24,
            skip_disambiguation: true,
            min_quality: 2,
            format_v4: false,
        }
    }
}

fn default_profile_version() -> u32 {
    1
}

fn default_rule_weight() -> f32 {
    7.0
}

/// 教師モデルによる反復校正で調整されるコンパイラハイパーパラメータ。
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CompileHyperparams {
    pub title_term_boost: f64,
    pub title_bigram_boost: f64,
    pub title_shingle_boost: f64,
    pub title_len_decay: f64,
    pub neighbor_smooth_scale: f64,
    pub entity_edge_weight: f64,
    pub dialogue_seq_weight: f64,
    pub max_text_df_ratio: f64,
    pub concept_alias_scale: f64,
    pub min_dialogue_body_chars: usize,
}

impl Default for CompileHyperparams {
    fn default() -> Self {
        Self {
            title_term_boost: 12.0,
            title_bigram_boost: 11.0,
            title_shingle_boost: 4.0,
            title_len_decay: 0.35,
            neighbor_smooth_scale: 0.25,
            entity_edge_weight: 4.0,
            dialogue_seq_weight: 5.0,
            max_text_df_ratio: 0.20,
            concept_alias_scale: 0.65,
            min_dialogue_body_chars: 2,
        }
    }
}

impl CompileHyperparams {
    pub fn clamp_safe(&mut self) {
        let def = Self::default();
        let clean = |v: f64, lo: f64, hi: f64, fallback: f64| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        self.title_term_boost = clean(self.title_term_boost, 4.0, 20.0, def.title_term_boost);
        self.title_bigram_boost = clean(self.title_bigram_boost, 4.0, 20.0, def.title_bigram_boost);
        self.title_shingle_boost =
            clean(self.title_shingle_boost, 1.0, 12.0, def.title_shingle_boost);
        self.title_len_decay = clean(self.title_len_decay, 0.05, 1.0, def.title_len_decay);
        self.neighbor_smooth_scale = clean(
            self.neighbor_smooth_scale,
            0.0,
            0.6,
            def.neighbor_smooth_scale,
        );
        self.entity_edge_weight = clean(self.entity_edge_weight, 1.0, 10.0, def.entity_edge_weight);
        self.dialogue_seq_weight =
            clean(self.dialogue_seq_weight, 1.0, 10.0, def.dialogue_seq_weight);
        self.max_text_df_ratio = clean(self.max_text_df_ratio, 0.05, 0.50, def.max_text_df_ratio);
        self.concept_alias_scale =
            clean(self.concept_alias_scale, 0.2, 1.5, def.concept_alias_scale);
        self.min_dialogue_body_chars = self.min_dialogue_body_chars.clamp(1, 20);
    }
}

/// 概念クラスタ・同義語・上位語を展開する教師ルール。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptRule {
    /// 正規概念名（例: `"金融/仮想通貨"`, `"スポーツ/サッカー"`）。
    pub canonical: String,
    /// この概念を発火・共有させる同義語・関連語・下位語群。
    #[serde(default)]
    pub triggers: Vec<String>,
    /// 概念特徴の基本重み（既定: 7.0）。
    #[serde(default = "default_rule_weight")]
    pub weight: f32,
}

/// 教師モデル（GPT-OSS 20B 等）との 1+3 反復校正ループで獲得するコンパイラ知識プロファイル。
///
/// 全件を LLM でアノテーションするのではなく、代表サンプル＋テスト評価フィードバックで
/// このプロファイルを鍛え、本番の全件コンパイルは純粋 Rust で一括高速実行する。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompilerProfile {
    #[serde(default = "default_profile_version")]
    pub version: u32,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub round: usize,
    #[serde(default)]
    pub hyperparams: CompileHyperparams,
    /// 概念・同義語・上位語ルール。
    #[serde(default)]
    pub concept_rules: Vec<ConceptRule>,
    /// 誤ヒットや無関係ホップを招くストップ語・ノイズ橋渡し語。
    #[serde(default)]
    pub stop_terms: Vec<String>,
    /// 語単位の重み倍率（0.1..=4.0）。
    #[serde(default)]
    pub term_weights: BTreeMap<String, f32>,
    /// 除外対象となる低情報・定型ノイズ応答。
    #[serde(default)]
    pub noise_phrases: Vec<String>,
    /// 感情・表現強度（`E-par` / `energy_milli`）校正用マーカーと増減値（-4000..=5000）。
    #[serde(default)]
    pub emotion_lexicon: BTreeMap<String, i16>,
}

impl Default for CompilerProfile {
    fn default() -> Self {
        Self {
            version: default_profile_version(),
            language: "auto".to_string(),
            round: 0,
            hyperparams: CompileHyperparams::default(),
            concept_rules: Vec::new(),
            stop_terms: Vec::new(),
            term_weights: BTreeMap::new(),
            noise_phrases: Vec::new(),
            emotion_lexicon: BTreeMap::new(),
        }
    }
}

impl CompilerProfile {
    pub fn load_from_path(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let mut profile: Self = serde_json::from_slice(&bytes)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        profile.sanitize();
        Ok(profile)
    }

    pub fn save_to_path(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        fs::write(path, json)
    }

    pub fn sanitize(&mut self) {
        self.hyperparams.clamp_safe();
        // 概念ルールの正規化・重複統合（最大 256 ルール）
        let mut merged: BTreeMap<String, (Vec<String>, f32)> = BTreeMap::new();
        for rule in self.concept_rules.drain(..) {
            let canon = rule.canonical.trim().to_string();
            if canon.is_empty() {
                continue;
            }
            let w = if rule.weight.is_finite() {
                rule.weight.clamp(6.0, 14.0)
            } else {
                default_rule_weight()
            };
            let entry = merged.entry(canon).or_insert_with(|| (Vec::new(), w));
            entry.1 = entry.1.max(w);
            for trig in rule.triggers {
                let t = trig.trim();
                if t.chars().count() >= 2 && !entry.0.iter().any(|e| e.eq_ignore_ascii_case(t)) {
                    entry.0.push(t.to_string());
                }
            }
            entry.0.truncate(12);
        }
        self.concept_rules = merged
            .into_iter()
            .filter(|(_, (trigs, _))| !trigs.is_empty())
            .take(256)
            .map(|(canonical, (triggers, weight))| ConceptRule {
                canonical,
                triggers,
                weight,
            })
            .collect();

        let mut stops = BTreeSet::new();
        for s in self.stop_terms.drain(..) {
            let trimmed = s.trim().to_lowercase();
            if trimmed.chars().count() >= 2 {
                stops.insert(trimmed);
            }
        }
        self.stop_terms = stops.into_iter().take(512).collect();

        let mut clean_weights = BTreeMap::new();
        for (k, v) in std::mem::take(&mut self.term_weights) {
            let kt = k.trim().to_lowercase();
            if kt.chars().count() >= 2 && v.is_finite() {
                clean_weights.insert(kt, v.clamp(0.1, 4.0));
            }
        }
        self.term_weights = clean_weights;

        let mut noises = BTreeSet::new();
        for p in self.noise_phrases.drain(..) {
            let trimmed = normalize_title_key(&p);
            if !trimmed.is_empty() && trimmed.chars().count() <= 24 {
                noises.insert(trimmed);
            }
        }
        self.noise_phrases = noises.into_iter().take(256).collect();

        let mut clean_emo = BTreeMap::new();
        for (k, v) in std::mem::take(&mut self.emotion_lexicon) {
            let kt = k.trim().to_lowercase();
            if !kt.is_empty() && v != 0 {
                clean_emo.insert(kt, v.clamp(-4_000, 5_000));
            }
        }
        self.emotion_lexicon = clean_emo;
    }
}

struct CompiledConceptRule {
    canonical: String,
    canonical_entity_hash: u64,
    alias_features: Vec<(u64, f64)>,
    weight: f64,
    trigger_lowers: Vec<String>,
}

/// パス1〜5で O(1) 参照できるようコンパイル済みにした `CompilerProfile`。
struct CompiledProfile {
    is_active: bool,
    hyperparams: CompileHyperparams,
    stop_hashes: HashSet<u64>,
    weight_multipliers: HashMap<u64, f64>,
    rules: Vec<CompiledConceptRule>,
    /// primary feature hash -> Vec<(rule_idx, None = 即一致 / Some(trigger_idx) = 部分一致確認)>
    trigger_hash_to_rules: HashMap<u64, Vec<(usize, Option<usize>)>>,
    noise_phrases_norm: HashSet<String>,
    emotion_markers: Vec<(String, i32)>,
}

impl CompiledProfile {
    fn from_option(profile: Option<&CompilerProfile>) -> Self {
        let Some(prof) = profile else {
            return Self {
                is_active: false,
                hyperparams: CompileHyperparams::default(),
                stop_hashes: HashSet::new(),
                weight_multipliers: HashMap::new(),
                rules: Vec::new(),
                trigger_hash_to_rules: HashMap::new(),
                noise_phrases_norm: HashSet::new(),
                emotion_markers: Vec::new(),
            };
        };

        let mut hyperparams = prof.hyperparams;
        hyperparams.clamp_safe();

        let mut stop_hashes = HashSet::new();
        for term in &prof.stop_terms {
            for h in exact_term_hashes(term) {
                stop_hashes.insert(h);
            }
        }

        let mut weight_multipliers = HashMap::new();
        for (term, &mult) in &prof.term_weights {
            if !mult.is_finite() {
                continue;
            }
            let clamped = f64::from(mult.clamp(0.1, 4.0));
            for h in exact_term_hashes(term) {
                weight_multipliers.insert(h, clamped);
            }
        }

        let mut rules = Vec::new();
        let mut trigger_hash_to_rules: HashMap<u64, Vec<(usize, Option<usize>)>> = HashMap::new();
        for rule in &prof.concept_rules {
            let canon = rule.canonical.trim();
            if canon.is_empty() || rule.triggers.is_empty() {
                continue;
            }
            let rule_idx = rules.len();
            let canonical_entity_hash =
                tagged_hash(TAG_ENTITY, format!("concept:{canon}").as_bytes());
            let mut alias_map: BTreeMap<u64, f64> = BTreeMap::new();

            // 正規概念の葉語（「金融/仮想通貨」->「仮想通貨」）もエイリアスに含める
            let leaf = canon.rsplit('/').next().unwrap_or(canon);
            for (h, _) in extract_text_features(leaf) {
                if !stop_hashes.contains(&h) {
                    alias_map.entry(h).or_insert(1.0);
                }
            }

            let mut trigger_lowers = Vec::new();
            for trig in &rule.triggers {
                let norm = trig.trim().to_lowercase();
                if norm.chars().count() < 2 {
                    continue;
                }
                let trig_idx = trigger_lowers.len();
                trigger_lowers.push(norm.clone());

                let feats = extract_text_features(&norm);
                let term_hashes: Vec<u64> = feats
                    .iter()
                    .map(|&(h, _)| h)
                    .filter(|&h| matches!(h & TAG_MASK, TAG_TERM | TAG_BIGRAM | TAG_HIRA_TERM))
                    .collect();

                if term_hashes.len() == 1 {
                    trigger_hash_to_rules
                        .entry(term_hashes[0])
                        .or_default()
                        .push((rule_idx, None));
                } else if let Some(&first_h) = term_hashes.first() {
                    trigger_hash_to_rules
                        .entry(first_h)
                        .or_default()
                        .push((rule_idx, Some(trig_idx)));
                } else if let Some(&(first_h, _)) = feats.first() {
                    trigger_hash_to_rules
                        .entry(first_h)
                        .or_default()
                        .push((rule_idx, Some(trig_idx)));
                }

                for (h, _) in feats {
                    if !stop_hashes.contains(&h) {
                        let scale = if matches!(h & TAG_MASK, TAG_TERM | TAG_BIGRAM) {
                            1.0
                        } else {
                            0.45
                        };
                        alias_map
                            .entry(h)
                            .and_modify(|v| *v = v.max(scale))
                            .or_insert(scale);
                    }
                }
            }

            let mut alias_features: Vec<(u64, f64)> = alias_map.into_iter().collect();
            alias_features.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            alias_features.truncate(20);

            rules.push(CompiledConceptRule {
                canonical: canon.to_string(),
                canonical_entity_hash,
                alias_features,
                weight: f64::from(if rule.weight.is_finite() {
                    rule.weight.clamp(6.0, 14.0)
                } else {
                    default_rule_weight()
                }),
                trigger_lowers,
            });
        }

        let noise_phrases_norm: HashSet<String> = prof
            .noise_phrases
            .iter()
            .map(|p| normalize_title_key(p))
            .filter(|p| !p.is_empty())
            .collect();

        let emotion_markers: Vec<(String, i32)> = prof
            .emotion_lexicon
            .iter()
            .filter(|(k, v)| !k.trim().is_empty() && **v != 0)
            .map(|(k, &v)| (k.trim().to_lowercase(), i32::from(v)))
            .collect();

        let is_active = !stop_hashes.is_empty()
            || !weight_multipliers.is_empty()
            || !rules.is_empty()
            || !noise_phrases_norm.is_empty()
            || !emotion_markers.is_empty();

        Self {
            is_active,
            hyperparams,
            stop_hashes,
            weight_multipliers,
            rules,
            trigger_hash_to_rules,
            noise_phrases_norm,
            emotion_markers,
        }
    }

    fn is_noise_item(&self, item: &SourceItem) -> bool {
        if item.kind != NodeKind::Dialogue {
            return false;
        }
        let body_chars = item.body.trim().chars().count();
        if body_chars < self.hyperparams.min_dialogue_body_chars {
            return true;
        }
        if !self.noise_phrases_norm.is_empty() && body_chars <= 24 {
            let norm = normalize_title_key(&item.body);
            if self.noise_phrases_norm.contains(&norm) {
                return true;
            }
        }
        false
    }
}

fn exact_term_hashes(term: &str) -> Vec<u64> {
    let norm = term.trim().to_lowercase();
    if norm.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let feats = extract_text_features(&norm);
    let char_len = norm.chars().count();
    for (h, _) in feats {
        let tag = h & TAG_MASK;
        if matches!(tag, TAG_TERM | TAG_BIGRAM | TAG_HIRA_TERM)
            || (char_len <= 3 && tag == TAG_SHINGLE)
        {
            out.push(h);
        }
    }
    let title_norm = normalize_title_key(&norm);
    if !title_norm.is_empty() {
        out.push(tagged_hash(TAG_LINK, title_norm.as_bytes()));
    }
    out
}

/// ノードの種別（構造種別のみ）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum NodeKind {
    Concept = 0,
    Dialogue = 1,
    Injected = 2,
}

impl NodeKind {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Concept,
            1 => Self::Dialogue,
            _ => Self::Injected,
        }
    }
}

/// 関連エッジの種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum EdgeKind {
    EntityLink = 0,
    FeatureProximity = 1,
    DialogueSequence = 2,
    Injected = 3,
}

impl EdgeKind {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::EntityLink,
            1 => Self::FeatureProximity,
            2 => Self::DialogueSequence,
            _ => Self::Injected,
        }
    }
}

/// 既存記憶DBなど別マウントDBのノードを指すクロスリンク（追加記憶DBから既存記憶DBへ張る）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrossLink {
    pub target_db: String,
    pub target_node_id: u32,
}

/// コンパイル前の中間入力アイテム。
#[derive(Debug, Clone)]
pub struct SourceItem {
    pub external_id: u64,
    pub kind: NodeKind,
    pub title: String,
    pub body: String,
    pub prompt: String,
    /// Wikidata Q-ID や明示的リンク先などの関連キー。
    pub entity_keys: Vec<String>,
    pub link_keys: Vec<String>,
    /// 同一会話内の前後リンク等に使うグループキー。
    pub sequence_group: Option<String>,
}

/// ペイロード部（実際に確定・訪問したノードだけ遅延読み込みする）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodePayload {
    pub title: String,
    pub body: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cross_links: Vec<CrossLink>,
}

/// 固定長 32 バイトのバイナリノードメタデータ（物理的に近接並べ替え済み）。
/// `D` 次元 `f32` ベクトル本体は別領域に同じ `NodeId` 順で連続配置される。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryNode {
    pub external_id: u64,
    pub category: u32,
    pub kind: NodeKind,
    pub edge_len: u8,
    pub energy_milli: u16,
    pub edge_start: u32,
    pub payload_len: u32,
    pub payload_offset: u64,
}

/// 固定長 8 バイトのバイナリ関連エッジ。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryEdge {
    pub target: u32,
    pub weight: u16,
    pub kind: EdgeKind,
}

/// 特徴ハッシュ → ノードID列のエントリ索引バケット（`feature_hash` 昇順ソート済み、20B固定）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexBucket {
    pub feature_hash: u64,
    pub df: u32,
    pub start: u32,
    pub len: u16,
    /// この特徴が出現するカテゴリパーティション数（ICF 算出用、1..=u16::MAX）。
    pub cf: u16,
}

/// 2階層カテゴリ（`大分類/小分類`）の物理パーティション定義（28B固定）。
/// ノードID `[node_start, node_end)` がディスク上で厳密に連続配置される。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryCategory {
    pub category_id: u32,
    pub major_id: u32,
    pub node_start: u32,
    pub node_end: u32,
    pub name_offset: u64,
    pub name_len: u32,
}

/// ヘッダ解析情報（`loope-compile info` やマウント前検査向け）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbHeaderInfo {
    pub format: String,
    pub version: u32,
    pub dimensions: usize,
    pub node_count: usize,
    pub edge_count: usize,
    pub bucket_count: usize,
    pub posting_count: usize,
    pub category_count: usize,
    pub major_count: usize,
    pub file_bytes: u64,
}

/// コンパイル結果レポート。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileReport {
    pub format: String,
    pub dimensions: usize,
    pub nodes: usize,
    pub skipped_disambiguation: usize,
    pub edges: usize,
    pub categories: usize,
    pub major_categories: usize,
    pub index_buckets: usize,
    pub payload_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
struct ParsedHeader {
    version: u32,
    dimensions: usize,
    node_count: usize,
    bucket_count: usize,
    edge_count: usize,
    posting_count: usize,
    nodes_offset: u64,
    vectors_offset: u64,
    edges_offset: u64,
    buckets_offset: u64,
    postings_offset: u64,
    payloads_offset: u64,
    category_count: usize,
    major_count: usize,
    categories_offset: u64,
    category_vectors_offset: u64,
    category_names_offset: u64,
    feature_flags: u64,
    extractor_version: u32,
    di_entry_count: usize,
    di_offsets_offset: u64,
    di_entries_offset: u64,
    build_fingerprint: [u8; 16],
}

struct DiskBacking {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
    header: ParsedHeader,
    /// ソート済みバケット配列を等間隔サンプリングした軽量ピボット表（最大1024件・約16KB）。
    pivots: Vec<(u64, usize)>,
    /// カテゴリ数が軽量（<= 8192）な場合のみ保持する O(log C) 範囲キャッシュ（0 syscall で node->cat 解決）。
    cat_cache: Vec<BinaryCategory>,
}

impl DiskBacking {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        #[cfg(unix)]
        {
            self.file.read_exact_at(buf, offset)
        }
        #[cfg(not(unix))]
        {
            let mut guard = self.file.lock().unwrap_or_else(|e| e.into_inner());
            guard.seek(SeekFrom::Start(offset))?;
            guard.read_exact(buf)
        }
    }

    fn read_bucket(&self, idx: usize) -> io::Result<IndexBucket> {
        let mut raw = [0_u8; BUCKET_RECORD_SIZE];
        let byte_off = (idx as u64)
            .checked_mul(BUCKET_RECORD_SIZE as u64)
            .and_then(|v| self.header.buckets_offset.checked_add(v))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bucket offset overflow"))?;
        self.read_exact_at(byte_off, &mut raw)?;
        Ok(decode_bucket(&raw))
    }

    fn lookup_feature_with_cf(&self, feature_hash: u64) -> Option<(u32, u16, Vec<u32>)> {
        let count = self.header.bucket_count;
        if count == 0 {
            return None;
        }
        // ピボット表（RAM上・システムコール0回）で探索区間を 1/1024 に絞り込む
        let (mut lo, mut hi) = if self.pivots.is_empty() {
            (0_usize, count)
        } else {
            match self.pivots.binary_search_by_key(&feature_hash, |&(h, _)| h) {
                Ok(p_idx) => {
                    let b_idx = self.pivots[p_idx].1;
                    (b_idx, b_idx + 1)
                }
                Err(ins) => {
                    let left = if ins == 0 {
                        0
                    } else {
                        self.pivots[ins - 1].1 + 1
                    };
                    let right = if ins < self.pivots.len() {
                        self.pivots[ins].1
                    } else {
                        count
                    };
                    (left, right)
                }
            }
        };

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let bucket = self.read_bucket(mid).ok()?;
            match bucket.feature_hash.cmp(&feature_hash) {
                std::cmp::Ordering::Equal => {
                    let len = usize::from(bucket.len);
                    let postings = if (self.header.feature_flags
                        & crate::format_v4::FLAG_WEIGHTED_POSTING)
                        != 0
                    {
                        let mut raw = vec![0_u8; len * crate::format_v4::WEIGHTED_POSTING_SIZE];
                        let offset = self.header.postings_offset.checked_add(
                            u64::from(bucket.start) * crate::format_v4::WEIGHTED_POSTING_SIZE as u64,
                        )?;
                        self.read_exact_at(offset, &mut raw).ok()?;
                        raw.chunks_exact(crate::format_v4::WEIGHTED_POSTING_SIZE)
                            .map(|c| crate::format_v4::WeightedPosting::decode(c).node_id)
                            .collect()
                    } else {
                        let mut raw = vec![0_u8; len * 4];
                        let offset = self
                            .header
                            .postings_offset
                            .checked_add(u64::from(bucket.start) * 4)?;
                        self.read_exact_at(offset, &mut raw).ok()?;
                        raw.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&c| u32::from_le_bytes(c))
                            .collect()
                    };
                    let cf = bucket.cf.max(1);
                    return Some((bucket.df, cf, postings));
                }
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }

    fn lookup_weighted_feature(
        &self,
        feature_hash: u64,
    ) -> Option<(u32, u16, Vec<crate::format_v4::WeightedPosting>)> {
        let count = self.header.bucket_count;
        if count == 0 {
            return None;
        }
        let (mut lo, mut hi) = if self.pivots.is_empty() {
            (0_usize, count)
        } else {
            match self.pivots.binary_search_by_key(&feature_hash, |&(h, _)| h) {
                Ok(p_idx) => {
                    let b_idx = self.pivots[p_idx].1;
                    (b_idx, b_idx + 1)
                }
                Err(ins) => {
                    let left = if ins == 0 {
                        0
                    } else {
                        self.pivots[ins - 1].1 + 1
                    };
                    let right = if ins < self.pivots.len() {
                        self.pivots[ins].1
                    } else {
                        count
                    };
                    (left, right)
                }
            }
        };
        let is_weighted =
            (self.header.feature_flags & crate::format_v4::FLAG_WEIGHTED_POSTING) != 0;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let bucket = self.read_bucket(mid).ok()?;
            match bucket.feature_hash.cmp(&feature_hash) {
                std::cmp::Ordering::Equal => {
                    let len = usize::from(bucket.len);
                    let postings = if is_weighted {
                        let mut raw = vec![0_u8; len * crate::format_v4::WEIGHTED_POSTING_SIZE];
                        let offset = self.header.postings_offset.checked_add(
                            u64::from(bucket.start) * crate::format_v4::WEIGHTED_POSTING_SIZE as u64,
                        )?;
                        self.read_exact_at(offset, &mut raw).ok()?;
                        raw.chunks_exact(crate::format_v4::WEIGHTED_POSTING_SIZE)
                            .map(crate::format_v4::WeightedPosting::decode)
                            .collect()
                    } else {
                        let mut raw = vec![0_u8; len * 4];
                        let offset = self
                            .header
                            .postings_offset
                            .checked_add(u64::from(bucket.start) * 4)?;
                        self.read_exact_at(offset, &mut raw).ok()?;
                        raw.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&c| {
                                crate::format_v4::WeightedPosting::from_weight(
                                    u32::from_le_bytes(c),
                                    crate::format_v4::PostingField::Head,
                                    1.0,
                                )
                            })
                            .collect()
                    };
                    return Some((bucket.df, bucket.cf.max(1), postings));
                }
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }

    fn lookup_feature(&self, feature_hash: u64) -> Option<(u32, Vec<u32>)> {
        self.lookup_feature_with_cf(feature_hash)
            .map(|(df, _, postings)| (df, postings))
    }

    fn category(&self, cat_id: u32) -> Option<BinaryCategory> {
        let idx = cat_id as usize;
        if idx >= self.header.category_count {
            return None;
        }
        if let Some(&c) = self.cat_cache.get(idx) {
            return Some(c);
        }
        let mut raw = [0_u8; CATEGORY_RECORD_SIZE];
        let offset = (idx as u64)
            .checked_mul(CATEGORY_RECORD_SIZE as u64)
            .and_then(|v| self.header.categories_offset.checked_add(v))?;
        self.read_exact_at(offset, &mut raw).ok()?;
        Some(decode_category(&raw))
    }

    fn category_vector(&self, cat_id: u32) -> Option<Vec<f32>> {
        if (cat_id as usize) >= self.header.category_count {
            return None;
        }
        let dim = self.header.dimensions;
        let mut raw = vec![0_u8; dim * 4];
        let offset = u64::from(cat_id)
            .checked_mul((dim as u64) * 4)
            .and_then(|v| self.header.category_vectors_offset.checked_add(v))?;
        self.read_exact_at(offset, &mut raw).ok()?;
        let vec = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        Some(vec)
    }

    fn category_name(&self, cat_id: u32) -> Option<String> {
        let cat = self.category(cat_id)?;
        let name_len = cat.name_len as usize;
        if name_len == 0 || name_len > MAX_CATEGORY_NAME_BYTES {
            return None;
        }
        let offset = self
            .header
            .category_names_offset
            .checked_add(cat.name_offset)?;
        let mut raw = vec![0_u8; name_len];
        self.read_exact_at(offset, &mut raw).ok()?;
        String::from_utf8(raw).ok()
    }

    fn category_and_major_of_node(&self, node_id: u32) -> Option<(u32, u32)> {
        if self.header.category_count == 0 {
            return None;
        }
        if !self.cat_cache.is_empty() {
            // node_start 昇順なので O(log C) 二分探索（0 syscall）
            let pos = self.cat_cache.partition_point(|c| c.node_end <= node_id);
            let cat = self.cat_cache.get(pos)?;
            if node_id >= cat.node_start && node_id < cat.node_end {
                return Some((cat.category_id, cat.major_id));
            }
            return None;
        }
        let node = self.node(node_id)?;
        let cat = self.category(node.category)?;
        Some((cat.category_id, cat.major_id))
    }

    fn node(&self, node_id: u32) -> Option<BinaryNode> {
        if (node_id as usize) >= self.header.node_count {
            return None;
        }
        let mut raw = [0_u8; NODE_RECORD_SIZE];
        let offset = self
            .header
            .nodes_offset
            .checked_add(u64::from(node_id) * NODE_RECORD_SIZE as u64)?;
        self.read_exact_at(offset, &mut raw).ok()?;
        Some(decode_node(&raw))
    }

    fn vector(&self, node_id: u32) -> Option<Vec<f32>> {
        if (node_id as usize) >= self.header.node_count {
            return None;
        }
        let dim = self.header.dimensions;
        let stride = if (self.header.feature_flags & crate::format_v4::FLAG_QKV_DUAL_VEC) != 0 {
            (dim as u64) * 8
        } else {
            (dim as u64) * 4
        };
        let mut raw = vec![0_u8; dim * 4];
        let offset = u64::from(node_id)
            .checked_mul(stride)
            .and_then(|v| self.header.vectors_offset.checked_add(v))?;
        self.read_exact_at(offset, &mut raw).ok()?;
        let vec = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        Some(vec)
    }

    /// `LOOPEB04` の隣接 `[Key | Value]` ベクトルを 1 回のオンデマンド読み出しで同時取得する。
    fn key_value_vectors(&self, node_id: u32) -> Option<(Vec<f32>, Vec<f32>)> {
        if (node_id as usize) >= self.header.node_count {
            return None;
        }
        if (self.header.feature_flags & crate::format_v4::FLAG_QKV_DUAL_VEC) == 0 {
            let v = self.vector(node_id)?;
            return Some((v.clone(), v));
        }
        let dim = self.header.dimensions;
        let bytes_per_vec = dim * 4;
        let mut raw = vec![0_u8; bytes_per_vec * 2];
        let offset = u64::from(node_id)
            .checked_mul((bytes_per_vec * 2) as u64)
            .and_then(|v| self.header.vectors_offset.checked_add(v))?;
        self.read_exact_at(offset, &mut raw).ok()?;
        let key: Vec<f32> = raw[..bytes_per_vec]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let val: Vec<f32> = raw[bytes_per_vec..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        Some((key, val))
    }

    /// `LOOPEB04` の事前計算済み DI（反対語軸）状態をペイロード読み込みなしで取得する。
    fn node_di_state(&self, node_id: u32) -> Option<Vec<crate::format_v4::EmbeddedDiEntry>> {
        if (self.header.feature_flags & crate::format_v4::FLAG_EMBEDDED_DI) == 0
            || (node_id as usize) >= self.header.node_count
        {
            return None;
        }
        let mut pair = [0_u8; 8];
        let off_pos = self
            .header
            .di_offsets_offset
            .checked_add(u64::from(node_id) * 4)?;
        self.read_exact_at(off_pos, &mut pair).ok()?;
        let start = u32::from_le_bytes(pair[0..4].try_into().unwrap()) as usize;
        let end = u32::from_le_bytes(pair[4..8].try_into().unwrap()) as usize;
        if end <= start || end > self.header.di_entry_count {
            return Some(Vec::new());
        }
        let count = end - start;
        let mut raw = vec![0_u8; count * crate::format_v4::DI_ENTRY_SIZE];
        let data_pos = self
            .header
            .di_entries_offset
            .checked_add((start as u64) * crate::format_v4::DI_ENTRY_SIZE as u64)?;
        self.read_exact_at(data_pos, &mut raw).ok()?;
        Some(
            raw.chunks_exact(crate::format_v4::DI_ENTRY_SIZE)
                .map(crate::format_v4::EmbeddedDiEntry::decode)
                .collect(),
        )
    }

    fn edges_of(&self, node_id: u32) -> Vec<BinaryEdge> {
        let Some(node) = self.node(node_id) else {
            return Vec::new();
        };
        let len = usize::from(node.edge_len);
        if len == 0 {
            return Vec::new();
        }
        let mut raw = vec![0_u8; len * EDGE_RECORD_SIZE];
        let Some(offset) = self
            .header
            .edges_offset
            .checked_add(u64::from(node.edge_start) * EDGE_RECORD_SIZE as u64)
        else {
            return Vec::new();
        };
        if self.read_exact_at(offset, &mut raw).is_err() {
            return Vec::new();
        }
        raw.as_chunks::<EDGE_RECORD_SIZE>()
            .0
            .iter()
            .map(|c| decode_edge(c))
            .collect()
    }

    fn read_payload(&self, node_id: u32) -> io::Result<NodePayload> {
        let node = self.node(node_id).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("unknown node {node_id}"))
        })?;
        let payload_len = node.payload_len as usize;
        if payload_len > MAX_NODE_PAYLOAD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("corrupted payload_len {payload_len} exceeds bound"),
            ));
        }
        let abs_offset = self
            .header
            .payloads_offset
            .checked_add(node.payload_offset)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "payload offset overflow"))?;
        let mut buf = vec![0_u8; payload_len];
        self.read_exact_at(abs_offset, &mut buf)?;
        if (self.header.feature_flags & crate::format_v4::FLAG_COMPACT_PAYLOAD) != 0 {
            crate::format_v4::decode_compact_payload(&buf)
        } else {
            serde_json::from_slice(&buf).map_err(io::Error::from)
        }
    }
}

#[derive(Clone)]
struct MemoryBacking {
    dimensions: usize,
    nodes: Vec<BinaryNode>,
    vectors: Vec<Vec<f32>>,
    edges: Vec<BinaryEdge>,
    index: BTreeMap<u64, (u32, Vec<u32>)>,
    payloads: Vec<Vec<u8>>,
    /// クロスリンクの逆引き（既存記憶DBノード `(db_name, node_id)` → 追加記憶DBノードID列）。
    reverse_cross_links: BTreeMap<(String, u32), Vec<u32>>,
    /// 順方向クロスリンク（追加記憶DBノードID → 既存記憶DBノード群）。
    forward_cross_links: BTreeMap<u32, Vec<CrossLink>>,
}

impl MemoryBacking {
    fn empty(dimensions: usize) -> Self {
        Self {
            dimensions,
            nodes: Vec::new(),
            vectors: Vec::new(),
            edges: Vec::new(),
            index: BTreeMap::new(),
            payloads: Vec::new(),
            reverse_cross_links: BTreeMap::new(),
            forward_cross_links: BTreeMap::new(),
        }
    }
}

enum DbBacking {
    Disk(DiskBacking),
    Memory(MemoryBacking),
}

/// v2・v3・v4 の既存記憶 DB と、追記用のインメモリ DB。
///
/// - `BinaryGraphDb::open` はオンデマンド・ディスク参照（読み取り専用の既存記憶DB向け、起動ほぼ0ms・超省メモリ）。
/// - `BinaryGraphDb::create_empty` / `open_editable` は軽量な追記可能モード（追加記憶DB / `INJECT` 向け）。
pub struct BinaryGraphDb {
    path: Option<PathBuf>,
    backing: DbBacking,
    unit_methods: std::sync::OnceLock<Vec<(u32, crate::bamboo_drip::BambooMethod)>>,
}

impl BinaryGraphDb {
    /// Cache unit-labelled methods from the mounted Bamboo partitions.
    pub(crate) fn unit_methods(&self) -> &[(u32, crate::bamboo_drip::BambooMethod)] {
        self.unit_methods.get_or_init(|| {
            let mut methods = Vec::new();
            for id in 0..self.category_count() as u32 {
                if !self.category_name(id).is_some_and(|n| n.starts_with("bamboo/")) {
                    continue;
                }
                if let Some(category) = self.category(id) {
                    for node in category.node_start..category.node_end {
                        if let Ok(payload) = self.read_payload(node)
                            && let Some(method) = crate::bamboo_drip::parse_bamboo_body(&payload.body)
                            && method.slots.iter().all(|slot| !slot.unit_hints.is_empty())
                        {
                            methods.push((node, method));
                        }
                    }
                }
            }
            methods
        })
    }

    /// ヘッダだけを読んで DB 仕様とサイズを即時検査する。
    pub fn inspect_header(path: &Path) -> io::Result<DbHeaderInfo> {
        check_loope_extension(path)?;
        let meta = fs::metadata(path)?;
        let mut file = File::open(path)?;
        let h = read_and_parse_header(&mut file)?;
        Ok(DbHeaderInfo {
            format: if h.version >= crate::format_v4::BINARY_VERSION_V4 {
                "LOOPEB04".to_string()
            } else if h.version >= BINARY_VERSION {
                "LOOPEB03".to_string()
            } else {
                "LOOPEB02".to_string()
            },
            version: h.version,
            dimensions: h.dimensions,
            node_count: h.node_count,
            edge_count: h.edge_count,
            bucket_count: h.bucket_count,
            posting_count: h.posting_count,
            category_count: h.category_count,
            major_count: h.major_count,
            file_bytes: meta.len(),
        })
    }

    /// 読み取り専用の既存記憶DBとして開く（全配列をRAM展開せずオンデマンド参照）。
    pub fn open(path: &Path) -> io::Result<Self> {
        check_loope_extension(path)?;
        let mut file = File::open(path)?;
        let header = read_and_parse_header(&mut file)?;

        // 軽量ピボット表のみ事前構築（最大 1024 件 = 約 16 KB）
        let mut pivots = Vec::new();
        if header.bucket_count > 0 {
            let step = (header.bucket_count / PIVOT_TARGET_COUNT).max(1);
            let mut raw = [0_u8; BUCKET_RECORD_SIZE];
            let mut idx = 0_usize;
            while idx < header.bucket_count {
                let offset = (idx as u64)
                    .checked_mul(BUCKET_RECORD_SIZE as u64)
                    .and_then(|v| header.buckets_offset.checked_add(v))
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "bucket offset overflow")
                    })?;
                file.seek(SeekFrom::Start(offset))?;
                file.read_exact(&mut raw)?;
                let b = decode_bucket(&raw);
                pivots.push((b.feature_hash, idx));
                idx += step;
            }
        }

        // カテゴリ数が軽量な場合のみパーティション範囲表を RAM キャッシュ（<= 224 KB）
        let mut cat_cache = Vec::new();
        if header.category_count > 0 && header.category_count <= RAM_CATEGORY_CACHE_LIMIT {
            let mut raw = vec![0_u8; header.category_count * CATEGORY_RECORD_SIZE];
            file.seek(SeekFrom::Start(header.categories_offset))?;
            file.read_exact(&mut raw)?;
            cat_cache = raw
                .as_chunks::<CATEGORY_RECORD_SIZE>()
                .0
                .iter()
                .map(|c| decode_category(c))
                .collect();
        }

        Ok(Self {
            path: Some(path.to_path_buf()),
            unit_methods: Default::default(),
            backing: DbBacking::Disk(DiskBacking {
                #[cfg(unix)]
                file,
                #[cfg(not(unix))]
                file: Mutex::new(file),
                header,
                pivots,
                cat_cache,
            }),
        })
    }

    /// 空の書き込み可能な追加記憶DBを次元数 `D` で新規作成する。
    pub fn create_empty(dimensions: usize) -> io::Result<Self> {
        validate_dimensions(dimensions)?;
        Ok(Self {
            path: None,
            unit_methods: Default::default(),
            backing: DbBacking::Memory(MemoryBacking::empty(dimensions)),
        })
    }

    /// 既存の軽量 `.loope` ファイルを追加書き込み可能（`INJECT` 用）なメモリ表現として開く。
    pub fn open_editable(path: &Path) -> io::Result<Self> {
        let disk = Self::open(path)?;
        if disk.is_v4() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "LOOPEB04 is read-only: mount it as a base and use a separate overlay"));
        }
        if disk.category_count() != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "partitioned database is read-only: mount it as a base and use a separate overlay"));
        }
        let dim = disk.dimensions();
        let node_count = disk.node_count();
        let mut mem = MemoryBacking::empty(dim);

        if let DbBacking::Disk(d) = &disk.backing {
            for nid in 0..node_count as u32 {
                let node = d.node(nid).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "missing node in editable open")
                })?;
                let vec = d.vector(nid).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "missing vector in editable open",
                    )
                })?;
                let edges = d.edges_of(nid);
                let edge_start = mem.edges.len() as u32;
                let edge_len = edges.len().min(u8::MAX as usize) as u8;
                mem.edges.extend_from_slice(&edges[..usize::from(edge_len)]);

                let payload_len = node.payload_len as usize;
                if payload_len > MAX_NODE_PAYLOAD_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("corrupted payload_len {payload_len} exceeds bound"),
                    ));
                }
                let abs_payload_offset = d
                    .header
                    .payloads_offset
                    .checked_add(node.payload_offset)
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "payload offset overflow")
                    })?;
                let mut payload_bytes = vec![0_u8; payload_len];
                d.read_exact_at(abs_payload_offset, &mut payload_bytes)?;
                if let Ok(parsed) = serde_json::from_slice::<NodePayload>(&payload_bytes)
                    && !parsed.cross_links.is_empty()
                {
                    for cl in &parsed.cross_links {
                        mem.reverse_cross_links
                            .entry((cl.target_db.clone(), cl.target_node_id))
                            .or_default()
                            .push(nid);
                    }
                    mem.forward_cross_links.insert(nid, parsed.cross_links);
                }

                mem.nodes.push(BinaryNode {
                    edge_start,
                    edge_len,
                    payload_offset: 0,
                    ..node
                });
                mem.vectors.push(vec);
                mem.payloads.push(payload_bytes);
            }

            for b_idx in 0..d.header.bucket_count {
                let bucket = d.read_bucket(b_idx)?;
                let len = usize::from(bucket.len);
                let mut raw = vec![0_u8; len * 4];
                let post_offset = d
                    .header
                    .postings_offset
                    .checked_add(u64::from(bucket.start) * 4)
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "postings offset overflow")
                    })?;
                d.read_exact_at(post_offset, &mut raw)?;
                let list = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| u32::from_le_bytes(c))
                    .collect();
                mem.index.insert(bucket.feature_hash, (bucket.df, list));
            }
        }

        Ok(Self {
            path: Some(path.to_path_buf()),
            unit_methods: Default::default(),
            backing: DbBacking::Memory(mem),
        })
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn dimensions(&self) -> usize {
        match &self.backing {
            DbBacking::Disk(d) => d.header.dimensions,
            DbBacking::Memory(m) => m.dimensions,
        }
    }

    pub fn node_count(&self) -> usize {
        match &self.backing {
            DbBacking::Disk(d) => d.header.node_count,
            DbBacking::Memory(m) => m.nodes.len(),
        }
    }

    pub fn edge_count(&self) -> usize {
        match &self.backing {
            DbBacking::Disk(d) => d.header.edge_count,
            DbBacking::Memory(m) => m.edges.len(),
        }
    }

    pub fn bucket_count(&self) -> usize {
        match &self.backing {
            DbBacking::Disk(d) => d.header.bucket_count,
            DbBacking::Memory(m) => m.index.len(),
        }
    }

    /// 特徴索引が見出し専用タグ（`TAG_HEAD_*`）を含む `head-split` 形式かをディスク追加参照なしで返す。
    pub fn has_head_index(&self) -> bool {
        match &self.backing {
            DbBacking::Disk(d) => d.pivots.iter().any(|&(h, _)| is_head_feature_hash(h)),
            DbBacking::Memory(m) => m.index.keys().any(|&h| is_head_feature_hash(h)),
        }
    }

    /// `LOOPEB04` 次世代バイナリ形式かを返す。
    pub fn is_v4(&self) -> bool {
        match &self.backing {
            DbBacking::Disk(d) => d.header.version >= crate::format_v4::BINARY_VERSION_V4,
            DbBacking::Memory(_) => false,
        }
    }

    /// `LOOPEB04` ヘッダの機能フラグ（`v2`/`v3` は 0）を返す。
    pub fn feature_flags(&self) -> u64 {
        match &self.backing {
            DbBacking::Disk(d) => d.header.feature_flags,
            DbBacking::Memory(_) => 0,
        }
    }

    /// `LOOPEB04` ヘッダの特徴抽出器バージョンと 128-bit 再現性指紋を返す。
    pub fn v4_metadata(&self) -> Option<(u32, [u8; 16])> {
        match &self.backing {
            DbBacking::Disk(d) if d.header.version >= crate::format_v4::BINARY_VERSION_V4 => {
                Some((d.header.extractor_version, d.header.build_fingerprint))
            }
            _ => None,
        }
    }

    /// `LOOPEB04` の重み付き・フィールド付きポスティングを引く（`v2`/`v3` では互換フォールバック）。
    pub fn lookup_weighted_feature(
        &self,
        feature_hash: u64,
    ) -> Option<(u32, u16, Vec<crate::format_v4::WeightedPosting>)> {
        match &self.backing {
            DbBacking::Disk(d) => d.lookup_weighted_feature(feature_hash),
            DbBacking::Memory(m) => m.index.get(&feature_hash).map(|(df, list)| {
                let mut sorted = list.clone();
                sorted.sort_unstable();
                let wp = sorted
                    .into_iter()
                    .map(|nid| {
                        crate::format_v4::WeightedPosting::from_weight(
                            nid,
                            crate::format_v4::PostingField::Head,
                            1.0,
                        )
                    })
                    .collect();
                (*df, 1, wp)
            }),
        }
    }

    /// `LOOPEB04` の隣接 `[Key | Value]` ベクトルを 1 シークで同時取得する（`v2`/`v3` は `(v, v)`）。
    pub fn key_value_vectors(&self, node_id: u32) -> Option<(Vec<f32>, Vec<f32>)> {
        match &self.backing {
            DbBacking::Disk(d) => d.key_value_vectors(node_id),
            DbBacking::Memory(m) => m.vectors.get(node_id as usize).map(|v| (v.clone(), v.clone())),
        }
    }

    /// `LOOPEB04` の事前計算済み DI（反対語軸）状態をペイロード読み込みなしで返す。
    pub fn node_di_state(&self, node_id: u32) -> Option<Vec<crate::format_v4::EmbeddedDiEntry>> {
        match &self.backing {
            DbBacking::Disk(d) => d.node_di_state(node_id),
            DbBacking::Memory(_) => None,
        }
    }

    pub fn category_count(&self) -> usize {
        match &self.backing {
            DbBacking::Disk(d) => d.header.category_count,
            DbBacking::Memory(_) => 0,
        }
    }

    pub fn major_count(&self) -> usize {
        match &self.backing {
            DbBacking::Disk(d) => d.header.major_count,
            DbBacking::Memory(_) => 0,
        }
    }

    pub fn category(&self, cat_id: u32) -> Option<BinaryCategory> {
        match &self.backing {
            DbBacking::Disk(d) => d.category(cat_id),
            DbBacking::Memory(_) => None,
        }
    }

    pub fn category_vector(&self, cat_id: u32) -> Option<Vec<f32>> {
        match &self.backing {
            DbBacking::Disk(d) => d.category_vector(cat_id),
            DbBacking::Memory(_) => None,
        }
    }

    pub fn category_name(&self, cat_id: u32) -> Option<String> {
        match &self.backing {
            DbBacking::Disk(d) => d.category_name(cat_id),
            DbBacking::Memory(_) => None,
        }
    }

    pub fn category_and_major_of_node(&self, node_id: u32) -> Option<(u32, u32)> {
        match &self.backing {
            DbBacking::Disk(d) => d.category_and_major_of_node(node_id),
            DbBacking::Memory(_) => None,
        }
    }

    /// 特徴ハッシュを O(log M) 二分探索で引き `(df, cf, postings)` を返す。
    pub fn lookup_feature_with_cf(&self, feature_hash: u64) -> Option<(u32, u16, Vec<u32>)> {
        match &self.backing {
            DbBacking::Disk(d) => d.lookup_feature_with_cf(feature_hash),
            DbBacking::Memory(m) => m
                .index
                .get(&feature_hash)
                .map(|(df, list)| (*df, 1, list.clone())),
        }
    }

    pub fn is_editable(&self) -> bool {
        matches!(self.backing, DbBacking::Memory(_))
    }

    pub fn node(&self, node_id: u32) -> Option<BinaryNode> {
        match &self.backing {
            DbBacking::Disk(d) => d.node(node_id),
            DbBacking::Memory(m) => m.nodes.get(node_id as usize).copied(),
        }
    }

    pub fn vector(&self, node_id: u32) -> Option<Vec<f32>> {
        match &self.backing {
            DbBacking::Disk(d) => d.vector(node_id),
            DbBacking::Memory(m) => m.vectors.get(node_id as usize).cloned(),
        }
    }

    pub fn edges_of(&self, node_id: u32) -> Vec<BinaryEdge> {
        match &self.backing {
            DbBacking::Disk(d) => d.edges_of(node_id),
            DbBacking::Memory(m) => {
                let Some(node) = m.nodes.get(node_id as usize) else {
                    return Vec::new();
                };
                let start = node.edge_start as usize;
                let end = start.saturating_add(usize::from(node.edge_len));
                m.edges.get(start..end).unwrap_or(&[]).to_vec()
            }
        }
    }

    /// 特徴ハッシュを O(log M) 二分探索で引く（全件 Top-K スキャンなし）。
    pub fn lookup_feature(&self, feature_hash: u64) -> Option<(u32, Vec<u32>)> {
        match &self.backing {
            DbBacking::Disk(d) => d.lookup_feature(feature_hash),
            DbBacking::Memory(m) => m
                .index
                .get(&feature_hash)
                .map(|(df, list)| (*df, list.clone())),
        }
    }

    /// 確定・訪問したノードの本文だけを遅延読み込みする。
    pub fn read_payload(&self, node_id: u32) -> io::Result<NodePayload> {
        match &self.backing {
            DbBacking::Disk(d) => d.read_payload(node_id),
            DbBacking::Memory(m) => {
                let bytes = m.payloads.get(node_id as usize).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, format!("unknown node {node_id}"))
                })?;
                serde_json::from_slice(bytes).map_err(io::Error::from)
            }
        }
    }

    /// 索引の自己診断。標本ノードのタイトルを現在のタイトル正規化・ハッシュで引き直し、
    /// 索引に見つかるかを調べる。別の特徴抽出で作られた古い DB は、マウントできても
    /// 全クエリが `no-feature-hit` になるため、ここで検出してマウントを止める。
    pub fn feature_index_self_check(&self) -> io::Result<()> {
        const SAMPLES: usize = 16;
        const MIN_CHECKED: usize = 4;
        let node_count = self.node_count();
        if node_count == 0 || self.bucket_count() == 0 {
            return Ok(());
        }
        let step = (node_count / SAMPLES).max(1);
        let (mut checked, mut found) = (0_usize, 0_usize);
        for node_id in (0..node_count).step_by(step).take(SAMPLES) {
            let Ok(payload) = self.read_payload(node_id as u32) else {
                continue;
            };
            let key = normalize_title_key(&payload.title);
            if key.is_empty() {
                continue;
            }
            checked += 1;
            if self
                .lookup_feature(tagged_hash(TAG_LINK, key.as_bytes()))
                .is_some()
            {
                found += 1;
            }
        }
        if checked >= MIN_CHECKED && found == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "feature index is incompatible with this LoopE build: 0/{checked} sampled titles \
                     were found in the index (the DB was built by a different feature extractor); \
                     rebuild it from its source"
                ),
            ));
        }
        Ok(())
    }

    fn forward_cross_links(&self, node_id: u32) -> &[CrossLink] {
        match &self.backing {
            DbBacking::Memory(m) => m
                .forward_cross_links
                .get(&node_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            DbBacking::Disk(_) => &[],
        }
    }

    fn reverse_cross_links(&self, target_db: &str, target_node_id: u32) -> &[u32] {
        match &self.backing {
            DbBacking::Memory(m) => m
                .reverse_cross_links
                .get(&(target_db.to_string(), target_node_id))
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            DbBacking::Disk(_) => &[],
        }
    }

    /// 書き込み可能な追加記憶DBに新しいノードを動的注入（`INJECT`）する。
    pub fn inject_node(
        &mut self,
        title: String,
        body: String,
        prompt: String,
        kind: NodeKind,
        local_link_targets: &[u32],
        cross_links: Vec<CrossLink>,
    ) -> io::Result<u32> {
        let DbBacking::Memory(m) = &mut self.backing else {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "cannot inject into read-only base DB; mount an editable overlay DB instead",
            ));
        };

        if m.nodes.len() >= u32::MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "overlay DB reached maximum node count",
            ));
        }
        let new_id = m.nodes.len() as u32;
        let head_text = format!("{title} {prompt}");
        let features = extract_weighted_text_features(&head_text, &body);
        let combined = format!("{head_text} {body}");
        let energy_milli = estimate_structural_energy(&combined);
        let total_docs = (m.nodes.len() + 1) as f64;

        let mut weighted_features = Vec::new();
        for (hash, tf_weight) in &features {
            let df = m.index.get(hash).map_or(1, |(d, _)| d + 1);
            let idf = ((total_docs + 1.0) / (f64::from(df) + 1.0)).ln().max(0.2);
            weighted_features.push((*hash, *tf_weight * idf));
        }
        let vector = compute_f32_vector(&weighted_features, m.dimensions);

        let payload = NodePayload {
            title,
            body,
            prompt,
            cross_links: cross_links.clone(),
        };
        let payload_bytes = serde_json::to_vec(&payload)?;
        if payload_bytes.len() > MAX_NODE_PAYLOAD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "injected payload exceeds maximum size",
            ));
        }
        let payload_len = payload_bytes.len() as u32;
        m.payloads.push(payload_bytes);

        if !cross_links.is_empty() {
            for cl in &cross_links {
                m.reverse_cross_links
                    .entry((cl.target_db.clone(), cl.target_node_id))
                    .or_default()
                    .push(new_id);
            }
            m.forward_cross_links.insert(new_id, cross_links);
        }

        let category = local_link_targets
            .first()
            .and_then(|&t| m.nodes.get(t as usize))
            .map_or(0, |n| n.category);

        let edge_start = m.edges.len() as u32;
        let mut added_edges = 0_u8;
        for &target in local_link_targets {
            if (target as usize) < m.nodes.len() && added_edges < u8::MAX {
                m.edges.push(BinaryEdge {
                    target,
                    weight: 60_000,
                    kind: EdgeKind::Injected,
                });
                added_edges += 1;
            }
        }

        m.nodes.push(BinaryNode {
            external_id: fnv1a_bytes(format!("inject:{new_id}").as_bytes()),
            category,
            kind,
            edge_len: added_edges,
            energy_milli,
            edge_start,
            payload_len,
            payload_offset: 0,
        });
        m.vectors.push(vector);

        for &target in local_link_targets {
            inject_edge_mem(m, target, new_id, 60_000);
        }

        let mut ranked = weighted_features;
        for raw_key in [&payload.title, &payload.prompt] {
            let norm = normalize_title_key(raw_key);
            if !norm.is_empty() {
                ranked.push((tagged_hash(TAG_LINK, norm.as_bytes()), 18.0));
            }
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(64);
        for (hash, _) in ranked {
            let entry = m.index.entry(hash).or_insert_with(|| (0, Vec::new()));
            entry.0 = entry.0.saturating_add(1);
            if !entry.1.contains(&new_id) && entry.1.len() < u16::MAX as usize {
                entry.1.push(new_id);
            }
        }

        Ok(new_id)
    }

    fn clone_editable(&self) -> io::Result<Self> {
        match &self.backing {
            DbBacking::Memory(m) => Ok(Self {
                path: self.path.clone(),
                unit_methods: Default::default(),
                backing: DbBacking::Memory(m.clone()),
            }),
            DbBacking::Disk(_) => Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "cannot inject into read-only disk-backed DB",
            )),
        }
    }

    /// 書き込み可能な追加記憶DBを単一の `LOOPEB03` ファイルへアトミック保存する。
    pub fn save(&mut self, out_path: &Path) -> io::Result<()> {
        check_loope_extension(out_path)?;
        let DbBacking::Memory(m) = &self.backing else {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "cannot save a read-only disk-backed DB",
            ));
        };

        let temp_payload = make_temp_path(out_path, "savepayload");
        let temp_vec = make_temp_path(out_path, "savevec");
        let mut payload_writer = BufWriter::with_capacity(256 * 1024, File::create(&temp_payload)?);
        let mut vec_writer = BufWriter::with_capacity(256 * 1024, File::create(&temp_vec)?);

        let mut compact_edges = Vec::new();
        let mut updated_nodes = m.nodes.clone();
        let mut current_payload_offset = 0_u64;

        for (idx, node) in updated_nodes.iter_mut().enumerate() {
            let start = node.edge_start as usize;
            let end = start + usize::from(node.edge_len);
            let slice = m.edges.get(start..end).unwrap_or(&[]);
            node.edge_start = compact_edges.len() as u32;
            node.edge_len = slice.len().min(u8::MAX as usize) as u8;
            compact_edges.extend_from_slice(&slice[..usize::from(node.edge_len)]);

            for &v in &m.vectors[idx] {
                vec_writer.write_all(&v.to_le_bytes())?;
            }

            let p_bytes = &m.payloads[idx];
            payload_writer.write_all(p_bytes)?;
            node.payload_offset = current_payload_offset;
            node.payload_len = p_bytes.len() as u32;
            current_payload_offset += p_bytes.len() as u64;
        }
        payload_writer.flush()?;
        vec_writer.flush()?;
        drop(payload_writer);
        drop(vec_writer);

        let (buckets, postings) = flatten_index(&m.index);
        let empty_cat_vec = make_temp_path(out_path, "savecatvec");
        let _ = File::create(&empty_cat_vec)?;
        let res = write_loopeb03_files(
            out_path,
            m.dimensions,
            &updated_nodes,
            &temp_vec,
            &compact_edges,
            &buckets,
            &postings,
            &temp_payload,
            &[],
            0,
            &empty_cat_vec,
            &[],
        );
        let _ = fs::remove_file(&temp_payload);
        let _ = fs::remove_file(&temp_vec);
        let _ = fs::remove_file(&empty_cat_vec);
        if res.is_ok() {
            self.path = Some(out_path.to_path_buf());
        }
        res
    }
}

fn inject_edge_mem(m: &mut MemoryBacking, from: u32, to: u32, weight: u16) -> bool {
    let Some(src) = m.nodes.get(from as usize).copied() else {
        return false;
    };
    if (to as usize) >= m.nodes.len() || from == to || src.edge_len == u8::MAX {
        return false;
    }
    let start = src.edge_start as usize;
    let end = start + usize::from(src.edge_len);
    let existing = m.edges.get(start..end).unwrap_or(&[]).to_vec();
    if existing.iter().any(|e| e.target == to) {
        return false;
    }
    let new_start = m.edges.len() as u32;
    m.edges.extend_from_slice(&existing);
    m.edges.push(BinaryEdge {
        target: to,
        weight,
        kind: EdgeKind::Injected,
    });
    if let Some(node) = m.nodes.get_mut(from as usize) {
        node.edge_start = new_start;
        node.edge_len = (existing.len() + 1) as u8;
    }
    true
}

/// マウントされた記憶DBの役割（読み取り専用の既存記憶DBか、書き込み可能な追加記憶DBか）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MountRole {
    Base,
    Overlay,
}

/// マウントされた記憶DBの言語区分（推論時の `LanguageCategoryDb` ルーティング用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MountLang {
    Any,
    Ja,
    En,
}

impl MountLang {
    pub fn matches(self, query_lang: Self) -> bool {
        self == Self::Any || query_lang == Self::Any || self == query_lang
    }

    pub fn parse_tag(tag: &str) -> Option<Self> {
        match tag.trim().to_ascii_lowercase().as_str() {
            "ja" | "jp" => Some(Self::Ja),
            "en" => Some(Self::En),
            "any" | "all" => Some(Self::Any),
            _ => None,
        }
    }
}

/// 入力文字列の文字種から言語区分を判定する。
pub fn detect_query_language(text: &str) -> MountLang {
    let mut has_ja = false;
    let mut has_latin = false;
    for ch in text.chars() {
        let cp = ch as u32;
        if (0x3040..=0x309F).contains(&cp)
            || (0x30A0..=0x30FF).contains(&cp)
            || (0xFF66..=0xFF9F).contains(&cp)
            || (0x4E00..=0x9FFF).contains(&cp)
            || (0x3400..=0x4DBF).contains(&cp)
        {
            has_ja = true;
            break;
        }
        if ch.is_ascii_alphabetic() {
            has_latin = true;
        }
    }
    if has_ja {
        MountLang::Ja
    } else if has_latin {
        MountLang::En
    } else {
        MountLang::Any
    }
}

/// DB 名・ファイル名から言語区分を自動推定する。
pub fn infer_lang_from_name(name: &str) -> MountLang {
    let lower = name.to_ascii_lowercase();
    if lower.contains("jawiki")
        || lower.contains("-ja")
        || lower.contains("_ja")
        || lower.ends_with(".ja")
        || lower == "ja"
    {
        MountLang::Ja
    } else if lower.contains("enwiki")
        || lower.contains("-en")
        || lower.contains("_en")
        || lower.contains("dialogue-train")
        || lower.contains("dialogue-test")
        || lower.contains("tinychat")
        || lower == "en"
    {
        MountLang::En
    } else {
        MountLang::Any
    }
}

/// マウント状態の概要。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MountedDbInfo {
    pub name: String,
    pub role: MountRole,
    pub lang: MountLang,
    pub path: Option<String>,
    pub dimensions: usize,
    pub nodes: usize,
    pub edges: usize,
    pub buckets: usize,
}

/// 同じ次元数 `D` を持つ複数の既存記憶DB（`PreLearning`）と追加記憶DB（`PostLearning`）を
/// 言語区分付きで統合マウントし、1つの論理記憶空間として横断参照するバンク。
#[derive(Default)]
pub struct MemoryBank {
    dimensions: Option<usize>,
    base_dbs: Vec<(String, MountLang, BinaryGraphDb)>,
    overlay: Option<(String, Option<PathBuf>, BinaryGraphDb)>,
}

impl MemoryBank {
    pub fn with_dimensions(dimensions: usize) -> io::Result<Self> {
        validate_dimensions(dimensions)?;
        Ok(Self {
            dimensions: Some(dimensions),
            base_dbs: Vec::new(),
            overlay: None,
        })
    }

    pub fn dimensions(&self) -> usize {
        self.dimensions.unwrap_or(DEFAULT_DIMENSIONS)
    }

    fn enforce_dimensions(&mut self, incoming: usize) -> io::Result<()> {
        match self.dimensions {
            None => {
                self.dimensions = Some(incoming);
                Ok(())
            }
            Some(expected) if expected == incoming => Ok(()),
            Some(expected) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("dimension mismatch: bank is {expected}D, mounted DB is {incoming}D"),
            )),
        }
    }

    /// CLI と GUI で共通の `[言語:][名前=]パス` を読み取り専用で開く。
    pub fn mount_base_spec(&mut self, spec: &str) -> io::Result<()> {
        let spec = spec.trim();
        let (language, rest) = spec.split_once(':')
            .and_then(|(tag, rest)| MountLang::parse_tag(tag).map(|lang| (Some(lang), rest)))
            .unwrap_or((None, spec));
        let (alias, path) = match rest.split_once('=') {
            Some((alias, path)) if !alias.trim().is_empty() => (Some(alias.trim()), path),
            _ => (None, rest),
        };
        let path = Path::new(path.trim());
        let name = alias.or_else(|| path.file_stem().and_then(|s| s.to_str()))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing base database name or path"))?;
        self.mount_base_file_with_lang(name, path, language.unwrap_or_else(|| infer_lang_from_name(name)))
    }

    // 追加記憶 DB の再マウントは置換。既存記憶 DB との名前衝突は常に拒否する。
    fn validate_mount_name(&self, name: &str, replacing_overlay: bool) -> io::Result<()> {
        if name.trim().is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty database name"));
        }
        if self.base_dbs.iter().any(|(n, _, _)| n == name)
            || (!replacing_overlay && self.overlay.as_ref().is_some_and(|(n, _, _)| n == name))
        {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("duplicate database name: {name}")));
        }
        Ok(())
    }

    /// 既存記憶DB（読み取り専用・オンデマンド参照）をマウントする（言語は名前から自動推定）。
    pub fn mount_base_file(&mut self, name: impl Into<String>, path: &Path) -> io::Result<()> {
        let name = name.into();
        let lang = infer_lang_from_name(&name);
        self.mount_base_file_with_lang(name, path, lang)
    }

    /// 既存記憶DBを言語区分を明示してマウントする。
    pub fn mount_base_file_with_lang(
        &mut self,
        name: impl Into<String>,
        path: &Path,
        lang: MountLang,
    ) -> io::Result<()> {
        let db = BinaryGraphDb::open(path)?;
        db.feature_index_self_check()
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        self.mount_base_db_with_lang(name, db, lang)
    }

    pub fn mount_base_db(&mut self, name: impl Into<String>, db: BinaryGraphDb) -> io::Result<()> {
        let name = name.into();
        let lang = infer_lang_from_name(&name);
        self.mount_base_db_with_lang(name, db, lang)
    }

    pub fn mount_base_db_with_lang(
        &mut self,
        name: impl Into<String>,
        db: BinaryGraphDb,
        lang: MountLang,
    ) -> io::Result<()> {
        let name = name.into();
        self.validate_mount_name(&name, false)?;
        self.enforce_dimensions(db.dimensions())?;
        self.base_dbs.push((name, lang, db));
        Ok(())
    }

    /// 追加記憶DB（書き込み可能、言語区分 `Any`）をマウントする。ファイルが未作成なら空で初期化する。
    pub fn mount_overlay_file(&mut self, name: impl Into<String>, path: &Path) -> io::Result<()> {
        let name = name.into();
        self.validate_mount_name(&name, true)?;
        check_loope_extension(path)?;
        let db = if path.try_exists()? {
            let db = BinaryGraphDb::open_editable(path)?;
            db.feature_index_self_check()
                .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
            db
        } else {
            BinaryGraphDb::create_empty(self.dimensions())?
        };
        self.enforce_dimensions(db.dimensions())?;
        self.overlay = Some((name, Some(path.to_path_buf()), db));
        Ok(())
    }

    /// インメモリの追加記憶DBをマウントする（ファイル未紐付け）。
    pub fn mount_overlay_memory(&mut self, name: impl Into<String>) -> io::Result<()> {
        let name = name.into();
        self.validate_mount_name(&name, true)?;
        let dim = self.dimensions();
        let db = BinaryGraphDb::create_empty(dim)?;
        self.enforce_dimensions(dim)?;
        self.overlay = Some((name, None, db));
        Ok(())
    }

    pub fn db_count(&self) -> usize {
        self.base_dbs.len() + usize::from(self.overlay.is_some())
    }

    pub fn total_nodes(&self) -> usize {
        let base: usize = self.base_dbs.iter().map(|(_, _, db)| db.node_count()).sum();
        let ov = self
            .overlay
            .as_ref()
            .map_or(0, |(_, _, db)| db.node_count());
        base + ov
    }

    pub fn db_by_index(&self, idx: usize) -> Option<(&str, MountRole, &BinaryGraphDb)> {
        if idx < self.base_dbs.len() {
            let (name, _, db) = &self.base_dbs[idx];
            return Some((name.as_str(), MountRole::Base, db));
        }
        if idx == self.base_dbs.len()
            && let Some((name, _, db)) = &self.overlay
        {
            return Some((name.as_str(), MountRole::Overlay, db));
        }
        None
    }

    pub fn db_by_name(&self, name: &str) -> Option<(&str, MountRole, &BinaryGraphDb)> {
        for (n, _, db) in &self.base_dbs {
            if n == name {
                return Some((n.as_str(), MountRole::Base, db));
            }
        }
        if let Some((n, _, db)) = &self.overlay
            && n == name
        {
            return Some((n.as_str(), MountRole::Overlay, db));
        }
        None
    }

    pub fn db_lang(&self, idx: usize) -> MountLang {
        if idx < self.base_dbs.len() {
            return self.base_dbs[idx].1;
        }
        MountLang::Any
    }

    pub fn db_index_by_name(&self, name: &str) -> Option<usize> {
        if let Some(pos) = self.base_dbs.iter().position(|(n, _, _)| n == name) {
            return Some(pos);
        }
        if let Some((ov_name, _, _)) = &self.overlay
            && ov_name == name
        {
            return Some(self.base_dbs.len());
        }
        None
    }

    pub fn overlay_index(&self) -> Option<usize> {
        self.overlay.as_ref().map(|_| self.base_dbs.len())
    }

    pub fn summary(&self) -> Vec<MountedDbInfo> {
        let mut out = Vec::with_capacity(self.db_count());
        for (name, lang, db) in &self.base_dbs {
            out.push(MountedDbInfo {
                name: name.clone(),
                role: MountRole::Base,
                lang: *lang,
                path: db.path().map(|p| p.display().to_string()),
                dimensions: db.dimensions(),
                nodes: db.node_count(),
                edges: db.edge_count(),
                buckets: db.bucket_count(),
            });
        }
        if let Some((name, path, db)) = &self.overlay {
            out.push(MountedDbInfo {
                name: name.clone(),
                role: MountRole::Overlay,
                lang: MountLang::Any,
                path: path.as_ref().map(|p| p.display().to_string()),
                dimensions: db.dimensions(),
                nodes: db.node_count(),
                edges: db.edge_count(),
                buckets: db.bucket_count(),
            });
        }
        out
    }

    /// 既存記憶DBを一切変更せず、追加記憶DBへ新規ノードとクロスリンクを追記・保存する。
    /// ディスク保存とメモリ反映を 1 トランザクションとして扱い、保存失敗時はメモリ側を巻き戻す（未変更のまま保つ）。
    pub fn inject_into_overlay(&mut self, input: PostLearnInput) -> io::Result<u32> {
        if self.overlay.is_none() {
            self.mount_overlay_memory("overlay")?;
        }
        let (_, path_opt, db) = self.overlay.as_mut().expect("overlay initialized");
        let mut staged = db.clone_editable()?;
        let new_id = staged.inject_node(
            input.title,
            input.body,
            input.prompt,
            input.kind,
            &input.local_links,
            input.cross_links,
        )?;
        if let Some(path) = path_opt.as_ref() {
            staged.save(path)?;
        }
        *db = staged;
        Ok(new_id)
    }

    /// 指定ノードから別マウントDBへ渡るクロスリンク一覧を返す（順方向・逆方向の双方に対応）。
    pub fn cross_links_from(&self, db_index: usize, node_id: u32) -> Vec<(usize, u32)> {
        let mut out = Vec::new();
        let Some((cur_name, role, cur_db)) = self.db_by_index(db_index) else {
            return out;
        };
        match role {
            MountRole::Overlay => {
                for cl in cur_db.forward_cross_links(node_id) {
                    if let Some(target_idx) = self.db_index_by_name(&cl.target_db) {
                        out.push((target_idx, cl.target_node_id));
                    }
                }
            }
            MountRole::Base => {
                if let Some((_, _, ov_db)) = &self.overlay
                    && let Some(ov_idx) = self.overlay_index()
                {
                    for &ov_node_id in ov_db.reverse_cross_links(cur_name, node_id) {
                        out.push((ov_idx, ov_node_id));
                    }
                }
            }
        }
        out
    }
}

/// `PreLearning` トレイトの入力（既存記憶DBの事前コンパイル）。
#[derive(Debug, Clone)]
pub struct PreLearnInput {
    pub sources: Vec<PathBuf>,
    pub options: CompileOptions,
    /// 教師あり校正で学習済みの `CompilerProfile`（任意）。
    pub profile: Option<CompilerProfile>,
}

/// 既存記憶DB（読み取り専用 `.loope`）を構築する `PreLearning` 実装。
#[derive(Default)]
pub struct BinaryPreLearner {
    pub last_report: Option<CompileReport>,
}

impl PreLearning<PathBuf> for BinaryPreLearner {
    type Input = PreLearnInput;
    type Error = io::Error;

    fn pre_learn(&mut self, store: &mut PathBuf, input: Self::Input) -> Result<(), Self::Error> {
        let refs: Vec<&Path> = input.sources.iter().map(PathBuf::as_path).collect();
        let report = compile_paths_to_binary_with_profile(
            &refs,
            store.as_path(),
            input.options,
            input.profile.as_ref(),
        )?;
        self.last_report = Some(report);
        Ok(())
    }
}

/// `PostLearning` トレイトの入力（追加記憶DBへの動的 `INJECT`）。
#[derive(Debug, Clone)]
pub struct PostLearnInput {
    pub title: String,
    pub body: String,
    pub prompt: String,
    pub kind: NodeKind,
    pub local_links: Vec<u32>,
    pub cross_links: Vec<CrossLink>,
}

/// 追加記憶DBへ事後学習ノードを追記する `PostLearning` 実装。
#[derive(Default)]
pub struct OverlayPostLearner {
    pub last_node_id: Option<u32>,
}

impl PostLearning<MemoryBank> for OverlayPostLearner {
    type Input = PostLearnInput;
    type Error = io::Error;

    fn post_learn(
        &mut self,
        store: &mut MemoryBank,
        input: Self::Input,
    ) -> Result<(), Self::Error> {
        let id = store.inject_into_overlay(input)?;
        self.last_node_id = Some(id);
        Ok(())
    }
}

/// ストリーミングコンパイル中の軽量ノードメタデータ。
#[derive(Clone, Copy)]
struct StagedNode {
    external_id: u64,
    kind: NodeKind,
    energy_milli: u16,
    feat_start: u32,
    feat_len: u16,
    entity_len: u8,
    di_start: u32,
    di_len: u16,
    role_start: u32,
    role_len: u8,
    payload_offset: u64,
    payload_len: u32,
}

/// ストリーミングステージャ（本文は即ディスクへ退避し、メモリには特徴ハッシュのみ保持）。
struct StreamStager {
    payload_path: PathBuf,
    payload_writer: BufWriter<File>,
    payload_offset: u64,
    nodes: Vec<StagedNode>,
    feat_hashes: Vec<u64>,
    /// 各特徴の重み（0.0..=20.0 を u16 へパック保持して省メモリ化）。
    feat_weights_q: Vec<u16>,
    /// `LOOPEB04` 学習時事前計算 DI エントリ列（`LOOPE_POLARITY` 指定時のみ格納）。
    di_entries_flat: Vec<crate::format_v4::EmbeddedDiEntry>,
    /// `LOOPE_SEMANTIC_COORD=1` 時の見出し HDC 役割バインディング列。
    role_entries_flat: Vec<crate::semantic_coord::RoleBinding>,
    df_table: Vec<u32>,
    sequence_links: Vec<(u32, u32)>,
    last_in_group: HashMap<String, u32>,
    seen_payload_hashes: HashSet<u64>,
    max_kept_features: usize,
    skip_disambiguation: bool,
    min_quality: u8,
    skipped_disambiguation: usize,
    profile: CompiledProfile,
    learn_opt: crate::learn_opt::LearningOptConfig,
    syn_expander: Option<crate::learn_opt::SynonymExpander>,
    /// 各ノードの明示的カテゴリ種（0 = なし、1..=K = `seed_cat_names[id - 1]`）。
    seed_categories: Vec<u32>,
    seed_cat_names: Vec<String>,
    seed_cat_lookup: HashMap<String, u32>,
}

impl StreamStager {
    fn new(
        out_path: &Path,
        options: CompileOptions,
        profile: Option<&CompilerProfile>,
    ) -> io::Result<Self> {
        validate_dimensions(options.dimensions)?;
        let mut learn_opt = crate::learn_opt::LearningOptConfig::from_env();
        if options.format_v4 {
            learn_opt.format_v4 = true;
            learn_opt.head_split = true;
            learn_opt.no_cap = true;
            learn_opt.stem = true;
        }
        if learn_opt.format_v4 && learn_opt.syn_lexicon_path.is_some() {
            learn_opt.expand = true;
        }
        let syn_expander = if learn_opt.expand {
            if let Some(ref lex_path) = learn_opt.syn_lexicon_path {
                let exp = crate::learn_opt::SynonymExpander::load(
                    Path::new(lex_path),
                    learn_opt.syn_polarity_paths.as_deref(),
                    learn_opt.syn_max_per_term,
                )?;
                eprintln!(
                    "[loope-compile] loaded compile-time synonym expander: {} entries from {lex_path}",
                    exp.len()
                );
                Some(exp)
            } else {
                None
            }
        } else {
            None
        };
        let max_kept_features = if learn_opt.no_cap {
            (learn_opt.max_head_features + learn_opt.max_body_features).clamp(64, 1024)
        } else {
            options.max_index_features_per_node.clamp(8, 128)
        };
        let payload_path = make_temp_path(out_path, "payloads");
        let file = File::create(&payload_path)?;
        Ok(Self {
            payload_path,
            payload_writer: BufWriter::with_capacity(1024 * 1024, file),
            payload_offset: 0,
            nodes: Vec::new(),
            feat_hashes: Vec::new(),
            feat_weights_q: Vec::new(),
            di_entries_flat: Vec::new(),
            role_entries_flat: Vec::new(),
            df_table: vec![0_u32; DF_TABLE_SIZE],
            sequence_links: Vec::new(),
            last_in_group: HashMap::new(),
            seen_payload_hashes: HashSet::new(),
            max_kept_features,
            skip_disambiguation: options.skip_disambiguation,
            min_quality: options.min_quality,
            skipped_disambiguation: 0,
            profile: CompiledProfile::from_option(profile),
            learn_opt,
            syn_expander,
            seed_categories: Vec::new(),
            seed_cat_names: Vec::new(),
            seed_cat_lookup: HashMap::new(),
        })
    }

    fn intern_seed_category(&mut self, name: Option<String>) -> u32 {
        let Some(raw) = name else {
            return 0;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return 0;
        }
        if let Some(&id) = self.seed_cat_lookup.get(trimmed) {
            return id;
        }
        let id = (self.seed_cat_names.len() + 1) as u32;
        self.seed_cat_names.push(trimmed.to_string());
        self.seed_cat_lookup.insert(trimmed.to_string(), id);
        id
    }

    fn push_prepared(&mut self, prep: PreparedItem) -> io::Result<()> {
        // 同一ペイロード（重複会話ターン等）は自動排除
        let payload_hash = fnv1a_bytes(&prep.payload_bytes);
        if !self.seen_payload_hashes.insert(payload_hash) {
            return Ok(());
        }

        let node_id = self.nodes.len() as u32;
        if let Some(group) = prep.sequence_group
            && let Some(prev) = self.last_in_group.insert(group, node_id)
        {
            self.sequence_links.push((prev, node_id));
        }

        let seed_cat = self.intern_seed_category(prep.category_hint);
        self.seed_categories.push(seed_cat);

        let payload_offset = self.payload_offset;
        let payload_len = prep.payload_bytes.len() as u32;
        self.payload_writer.write_all(&prep.payload_bytes)?;
        self.payload_offset += u64::from(payload_len);

        let feat_start = self.feat_hashes.len() as u32;
        let entity_len = prep.entity_hashes.len().min(32);
        let entity_w = pack_weight_u16(3.0);
        let link_w = pack_weight_u16(18.0);
        for &h in &prep.entity_hashes[..entity_len] {
            self.df_table[(h as usize) & DF_TABLE_MASK] =
                self.df_table[(h as usize) & DF_TABLE_MASK].saturating_add(1);
            self.feat_hashes.push(h);
            let is_link = (h & TAG_MASK) == TAG_LINK;
            self.feat_weights_q
                .push(if is_link { link_w } else { entity_w });
        }

        let text_cap = if self.learn_opt.no_cap {
            self.max_kept_features
                .min((u16::MAX as usize).saturating_sub(entity_len))
        } else {
            self.max_kept_features.min(220 - entity_len)
        };
        let text_len = prep.text_features.len().min(text_cap);
        for &(h, w) in &prep.text_features[..text_len] {
            let df_h = if self.learn_opt.format_v4 {
                from_head_feature_hash(h)
            } else {
                h
            };
            self.df_table[(df_h as usize) & DF_TABLE_MASK] =
                self.df_table[(df_h as usize) & DF_TABLE_MASK].saturating_add(1);
            self.feat_hashes.push(h);
            self.feat_weights_q.push(pack_weight_u16(w));
        }

        let di_start = self.di_entries_flat.len() as u32;
        let di_len = prep.di_entries.len().min(u16::MAX as usize) as u16;
        self.di_entries_flat
            .extend_from_slice(&prep.di_entries[..usize::from(di_len)]);
        let role_start = self.role_entries_flat.len() as u32;
        let role_len = prep.role_bindings.len().min(u8::MAX as usize) as u8;
        self.role_entries_flat
            .extend_from_slice(&prep.role_bindings[..usize::from(role_len)]);

        self.nodes.push(StagedNode {
            external_id: prep.external_id,
            kind: prep.kind,
            energy_milli: prep.energy_milli,
            feat_start,
            feat_len: (entity_len + text_len) as u16,
            entity_len: entity_len as u8,
            di_start,
            di_len,
            role_start,
            role_len,
            payload_offset,
            payload_len,
        });
        Ok(())
    }

    fn finish(mut self, out_path: &Path, options: CompileOptions) -> io::Result<CompileReport> {
        self.payload_writer.flush()?;
        drop(self.payload_writer);
        drop(self.last_in_group);
        drop(self.seen_payload_hashes);
        drop(self.seed_cat_lookup);
        drop(self.syn_expander);

        if self.nodes.is_empty() {
            let _ = fs::remove_file(&self.payload_path);
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot compile empty source items",
            ));
        }

        self.nodes.shrink_to_fit();
        self.feat_hashes.shrink_to_fit();
        self.feat_weights_q.shrink_to_fit();
        self.di_entries_flat.shrink_to_fit();
        self.role_entries_flat.shrink_to_fit();
        self.sequence_links.shrink_to_fit();
        self.seed_categories.shrink_to_fit();

        let payload_path = self.payload_path;
        let hyperparams = self.profile.hyperparams;
        let learn_opt = self.learn_opt;
        let res = if learn_opt.format_v4 {
            compile_staged_to_binary_v4(
                self.nodes,
                self.feat_hashes,
                self.feat_weights_q,
                self.di_entries_flat,
                self.role_entries_flat,
                self.df_table,
                self.sequence_links,
                self.seed_categories,
                self.seed_cat_names,
                &payload_path,
                self.payload_offset,
                self.skipped_disambiguation,
                out_path,
                options,
                hyperparams,
                learn_opt,
            )
        } else {
            compile_staged_to_binary(
                self.nodes,
                self.feat_hashes,
                self.feat_weights_q,
                self.df_table,
                self.sequence_links,
                self.seed_categories,
                self.seed_cat_names,
                &payload_path,
                self.payload_offset,
                self.skipped_disambiguation,
                out_path,
                options,
                hyperparams,
                learn_opt,
            )
        };
        let _ = fs::remove_file(&payload_path);
        res
    }
}

struct PreparedItem {
    external_id: u64,
    kind: NodeKind,
    energy_milli: u16,
    entity_hashes: Vec<u64>,
    text_features: Vec<(u64, f32)>,
    di_entries: Vec<crate::format_v4::EmbeddedDiEntry>,
    role_bindings: Vec<crate::semantic_coord::RoleBinding>,
    payload_bytes: Vec<u8>,
    sequence_group: Option<String>,
    category_hint: Option<String>,
}

fn prepare_source_item_with_profile(
    item: SourceItem,
    max_text_features: usize,
    energy_override: Option<u16>,
    profile: &CompiledProfile,
    learn_opt: &crate::learn_opt::LearningOptConfig,
    syn_expander: Option<&crate::learn_opt::SynonymExpander>,
) -> io::Result<Option<PreparedItem>> {
    if profile.is_noise_item(&item) {
        return Ok(None);
    }

    let head = if learn_opt.head_split || learn_opt.no_cap {
        crate::learn_opt::build_dedup_head(&item.title, &item.prompt)
    } else {
        format!("{} {}", item.title, item.prompt)
    };
    // Bamboo-Drip 手法ノードの本文は JSON 構造定義なので、索引・Value へ JSON キー語が混入しないよう本文抽出を抑止する
    let is_bamboo = item.body.starts_with(crate::bamboo_drip::BAMBOO_BODY_PREFIX);
    let body_for_index = if is_bamboo { "" } else { item.body.as_str() };
    let mut feat_map: BTreeMap<u64, f64> = if learn_opt.head_split {
        extract_split_head_body_features(&head, body_for_index, learn_opt, syn_expander)
            .into_iter()
            .collect()
    } else if learn_opt.stem || learn_opt.expand {
        extract_weighted_text_features_opt(&head, body_for_index, &profile.hyperparams, learn_opt, syn_expander)
            .into_iter()
            .collect()
    } else {
        extract_weighted_text_features_with_hyperparams(&head, body_for_index, &profile.hyperparams)
            .into_iter()
            .collect()
    };

    let mut ents = BTreeSet::new();
    let mut category_hint: Option<String> = None;
    for key in &item.entity_keys {
        ents.insert(entity_key_hash(key));
        if category_hint.is_none()
            && let Some(rest) = key
                .strip_prefix("cat:")
                .or_else(|| key.strip_prefix("sup_cat:"))
        {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                category_hint = Some(trimmed.to_string());
            }
        }
    }
    for key in &item.link_keys {
        let norm = normalize_title_key(key);
        if !norm.is_empty() {
            ents.insert(tagged_hash(TAG_LINK, norm.as_bytes()));
        }
    }
    for raw_key in [&item.title, &item.prompt] {
        let norm = normalize_title_key(raw_key);
        if !norm.is_empty() {
            let h = tagged_hash(TAG_LINK, norm.as_bytes());
            if !profile.stop_hashes.contains(&h) {
                ents.insert(h);
            }
        }
    }

    let combined = format!("{head} {}", item.body);

    if profile.is_active {
        if !profile.stop_hashes.is_empty() {
            feat_map.retain(|h, _| !profile.stop_hashes.contains(h));
        }
        if !profile.weight_multipliers.is_empty() {
            for (h, w) in &mut feat_map {
                if let Some(&mult) = profile.weight_multipliers.get(h) {
                    *w *= mult;
                }
            }
        }
        if !profile.trigger_hash_to_rules.is_empty() {
            let mut matched_rules: Vec<usize> = Vec::new();
            let mut lower_cache: Option<String> = None;
            let current_hashes: Vec<u64> = feat_map.keys().copied().collect();
            for h in current_hashes {
                if let Some(cands) = profile.trigger_hash_to_rules.get(&h) {
                    for &(rule_idx, maybe_trig) in cands {
                        if matched_rules.contains(&rule_idx) {
                            continue;
                        }
                        let matched = match maybe_trig {
                            None => true,
                            Some(trig_idx) => {
                                let lower =
                                    lower_cache.get_or_insert_with(|| combined.to_lowercase());
                                lower.contains(&profile.rules[rule_idx].trigger_lowers[trig_idx])
                            }
                        };
                        if matched {
                            matched_rules.push(rule_idx);
                            if matched_rules.len() >= 4 {
                                break;
                            }
                        }
                    }
                }
                if matched_rules.len() >= 4 {
                    break;
                }
            }
            let mut best_rule_cat: Option<(f64, &str)> = None;
            for rule_idx in matched_rules {
                let rule = &profile.rules[rule_idx];
                if best_rule_cat.is_none_or(|(bw, _)| rule.weight > bw) {
                    best_rule_cat = Some((rule.weight, rule.canonical.as_str()));
                }
                ents.insert(rule.canonical_entity_hash);
                let alias_base = rule.weight * profile.hyperparams.concept_alias_scale;
                for &(ah, scale) in &rule.alias_features {
                    let add_w = alias_base * scale;
                    feat_map
                        .entry(ah)
                        .and_modify(|w| *w = (*w).max(add_w))
                        .or_insert(add_w);
                }
            }
            if category_hint.is_none()
                && let Some((_, canon)) = best_rule_cat
            {
                category_hint = Some(canon.to_string());
            }
        }
    }

    let text_feats: Vec<(u64, f64)> = if learn_opt.head_split {
        let mut head_feats: Vec<(u64, f64)> = Vec::new();
        let mut body_feats: Vec<(u64, f64)> = Vec::new();
        for (h, w) in feat_map {
            if is_head_feature_hash(h) {
                head_feats.push((h, w));
            } else {
                body_feats.push((h, w));
            }
        }
        head_feats.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        body_feats.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let (head_cap, body_cap) = if learn_opt.no_cap {
            (learn_opt.max_head_features, learn_opt.max_body_features)
        } else {
            let hc = max_text_features.min(head_feats.len());
            (hc, max_text_features.saturating_sub(hc))
        };
        head_feats.truncate(head_cap);
        body_feats.truncate(body_cap);
        head_feats.extend(body_feats);
        head_feats
    } else {
        let mut all: Vec<(u64, f64)> = feat_map.into_iter().collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        all.truncate(max_text_features);
        all
    };
    let mut text_features: Vec<(u64, f32)> =
        text_feats.into_iter().map(|(h, w)| (h, w as f32)).collect();
    if learn_opt.format_v4 {
        let intent_w = if is_bamboo { 4.0 } else { 1.5 };
        for ih in crate::drip_v2::IntentKind::body_intent_hashes(&item.body) {
            text_features.push((ih, intent_w));
        }
    }
    let entity_hashes: Vec<u64> = ents.into_iter().collect();

    let di_entries = if learn_opt.format_v4 {
        if let Some(pol) = crate::polarity::global() {
            let obs_head = if item.prompt.trim().is_empty() {
                item.title.as_str()
            } else {
                item.prompt.as_str()
            };
            let obs = pol.observe(obs_head);
            obs.x
                .into_iter()
                .filter(|&(_, v)| v != 0)
                .map(|(axis, v)| crate::format_v4::EmbeddedDiEntry {
                    axis,
                    sign: if v > 0 { 1 } else { -1 },
                })
                .collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let role_bindings = if learn_opt.format_v4 && crate::semantic_coord::semantic_coord_enabled() {
        let obs_head = if item.prompt.trim().is_empty() {
            item.title.as_str()
        } else {
            item.prompt.as_str()
        };
        crate::semantic_coord::extract_role_bindings(obs_head)
    } else {
        Vec::new()
    };

    let energy_milli = if let Some(v) = energy_override {
        v.min(10_000)
    } else {
        let mut score = i32::from(estimate_structural_energy(&combined));
        if !profile.emotion_markers.is_empty() {
            let lower = combined.to_lowercase();
            for (marker, delta) in &profile.emotion_markers {
                if lower.contains(marker) {
                    score += *delta;
                }
            }
        }
        score.clamp(0, 10_000) as u16
    };

    let payload = NodePayload {
        title: item.title,
        body: item.body,
        prompt: item.prompt,
        cross_links: Vec::new(),
    };
    let payload_bytes = if learn_opt.format_v4 {
        crate::format_v4::encode_compact_payload(&payload)
    } else {
        serde_json::to_vec(&payload)?
    };

    Ok(Some(PreparedItem {
        external_id: item.external_id,
        kind: item.kind,
        energy_milli,
        entity_hashes,
        text_features,
        di_entries,
        role_bindings,
        payload_bytes,
        sequence_group: item.sequence_group,
        category_hint,
    }))
}

/// 複数の入力ファイル（`.jsqnl` / `LOOPEF01` / `loope-article-vectors-v1` / `loope-dialogues-v1`）を
/// ストリーミング読み込みし、次元数 `D` の v3 または v4 バイナリを生成する。
pub fn compile_paths_to_binary(
    inputs: &[&Path],
    output_path: &Path,
    options: CompileOptions,
) -> io::Result<CompileReport> {
    compile_paths_to_binary_with_profile(inputs, output_path, options, None)
}

/// 教師校正済み `CompilerProfile` を適用して複数入力を高速ストリーミングコンパイルする。
pub fn compile_paths_to_binary_with_profile(
    inputs: &[&Path],
    output_path: &Path,
    options: CompileOptions,
    profile: Option<&CompilerProfile>,
) -> io::Result<CompileReport> {
    check_loope_extension(output_path)?;
    let mut stager = StreamStager::new(output_path, options, profile)?;
    for &path in inputs {
        stage_source_auto(path, options.max_records_per_source, &mut stager)?;
    }
    stager.finish(output_path, options)
}

/// 中間アイテム列をコンパイルして次元数 `D` の v3 または v4 バイナリを書き出す。
pub fn compile_items_to_binary(
    items: Vec<SourceItem>,
    output_path: &Path,
    options: CompileOptions,
) -> io::Result<CompileReport> {
    compile_items_to_binary_with_profile(items, output_path, options, None)
}

/// 教師校正済み `CompilerProfile` を適用して中間アイテム列をコンパイルする。
pub fn compile_items_to_binary_with_profile(
    items: Vec<SourceItem>,
    output_path: &Path,
    options: CompileOptions,
    profile: Option<&CompilerProfile>,
) -> io::Result<CompileReport> {
    check_loope_extension(output_path)?;
    let mut stager = StreamStager::new(output_path, options, profile)?;
    let max_feats = stager.max_kept_features;
    for item in items {
        if options.skip_disambiguation && is_disambiguation_article(&item.title, "", &item.body) {
            stager.skipped_disambiguation += 1;
            continue;
        }
        if let Some(prep) = prepare_source_item_with_profile(
            item,
            max_feats,
            None,
            &stager.profile,
            &stager.learn_opt,
            stager.syn_expander.as_ref(),
        )? {
            stager.push_prepared(prep)?;
        } else {
            stager.skipped_disambiguation += 1;
        }
    }
    stager.finish(output_path, options)
}

#[allow(clippy::too_many_arguments)]
fn compile_staged_to_binary(
    staged: Vec<StagedNode>,
    feat_hashes: Vec<u64>,
    feat_weights_q: Vec<u16>,
    df_table: Vec<u32>,
    sequence_links: Vec<(u32, u32)>,
    seed_categories: Vec<u32>,
    seed_cat_names: Vec<String>,
    payload_path: &Path,
    payload_bytes: u64,
    skipped_disambiguation: usize,
    out_path: &Path,
    options: CompileOptions,
    hyperparams: CompileHyperparams,
    learn_opt: crate::learn_opt::LearningOptConfig,
) -> io::Result<CompileReport> {
    let n = staged.len();
    let dim = options.dimensions;
    let doc_count_f = n as f64;
    let max_text_df = ((doc_count_f) * hyperparams.max_text_df_ratio.clamp(0.05, 0.50))
        .ceil()
        .max(4.0) as u32;
    let base_max_postings = if learn_opt.no_cap {
        learn_opt.max_postings.clamp(2, u16::MAX as usize)
    } else {
        options.max_postings_per_feature.clamp(2, u16::MAX as usize)
    };
    let head_max_postings = if learn_opt.no_cap && learn_opt.head_split {
        base_max_postings.saturating_mul(2).min(u16::MAX as usize)
    } else {
        base_max_postings
    };
    let max_edges = options.max_edges_per_node.clamp(1, u8::MAX as usize);
    let threads = thread::available_parallelism()
        .map(|p| p.get().clamp(1, 8))
        .unwrap_or(4);

    eprintln!(
        "[loope-compile] Pass 2/5: building sorted feature index for {n} nodes ({dim}D f32, 16-way partitioned)..."
    );

    // 1. feature_hash 上位4ビットで16分割しながらソート＆バケット構築（pairs のメモリを 1/16 に抑制）
    let mut buckets: Vec<IndexBucket> = Vec::new();
    let mut postings: Vec<u32> = Vec::new();
    let mut pairs: Vec<(u64, u16, u32)> = Vec::with_capacity((feat_hashes.len() / 16).max(1024));

    for part in 0..16_u64 {
        pairs.clear();
        for (idx, node) in staged.iter().enumerate() {
            let id = idx as u32;
            let start = node.feat_start as usize;
            let ent_end = start + usize::from(node.entity_len);
            let all_end = start + usize::from(node.feat_len);

            for pos in start..ent_end {
                let h = feat_hashes[pos];
                if (h >> 60) != part {
                    continue;
                }
                let inv_w = u16::MAX.saturating_sub(feat_weights_q[pos]);
                pairs.push((h, inv_w, id));
            }
            for pos in ent_end..all_end {
                let h = feat_hashes[pos];
                if (h >> 60) != part {
                    continue;
                }
                let df = df_table[(h as usize) & DF_TABLE_MASK];
                if n > 20 && df > max_text_df {
                    continue;
                }
                let inv_w = u16::MAX.saturating_sub(feat_weights_q[pos]);
                pairs.push((h, inv_w, id));
            }
        }
        pairs.sort_unstable();

        let mut i = 0;
        while i < pairs.len() {
            let h = pairs[i].0;
            let group_start = i;
            while i < pairs.len() && pairs[i].0 == h {
                i += 1;
            }
            let group_len = i - group_start;
            let is_entity = matches!(h & TAG_MASK, TAG_ENTITY | TAG_LINK);
            if !is_entity && n > 20 && (group_len as u32) > max_text_df {
                continue;
            }
            let start = postings.len() as u32;
            let bucket_max_postings = if is_head_feature_hash(h) {
                head_max_postings
            } else {
                base_max_postings
            };
            let mut taken = 0_usize;
            for &(_, _, nid) in &pairs[group_start..i] {
                if taken >= bucket_max_postings {
                    break;
                }
                if !postings[start as usize..].contains(&nid) {
                    postings.push(nid);
                    taken += 1;
                }
            }
            buckets.push(IndexBucket {
                feature_hash: h,
                df: group_len as u32,
                start,
                len: taken as u16,
                cf: 1,
            });
        }
    }
    drop(pairs);
    buckets.shrink_to_fit();
    postings.shrink_to_fit();

    let mut seq_adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(a, b) in &sequence_links {
        seq_adj.entry(a).or_default().push(b);
        seq_adj.entry(b).or_default().push(a);
    }
    drop(sequence_links);

    eprintln!(
        "[loope-compile] Pass 3/5: constructing flat CSR relation graph ({} index buckets, {threads} threads)...",
        buckets.len()
    );

    // 2. 個別 Vec 確保をゼロにしたフラット CSR 関連グラフをバッチ並列構築
    let mut adj_starts: Vec<u32> = Vec::with_capacity(n);
    let mut adj_lens: Vec<u8> = Vec::with_capacity(n);
    let mut adj_edges: Vec<BinaryEdge> = Vec::with_capacity(n.saturating_mul(max_edges.min(8)));
    const EDGE_BATCH: usize = 262_144;

    let mut batch_start = 0_usize;
    while batch_start < n {
        let batch_end = (batch_start + EDGE_BATCH).min(n);
        let sub_chunk = (batch_end - batch_start).div_ceil(threads).max(1);
        let mut chunk_results: Vec<(Vec<u8>, Vec<BinaryEdge>)> = Vec::with_capacity(threads);

        thread::scope(|scope| {
            let mut handles = Vec::new();
            let buckets_ref = &buckets;
            let postings_ref = &postings;
            let seq_ref = &seq_adj;
            let staged_ref = &staged;
            let hashes_ref = &feat_hashes;

            for t in 0..threads {
                let start_u = batch_start + t * sub_chunk;
                if start_u >= batch_end {
                    break;
                }
                let end_u = (start_u + sub_chunk).min(batch_end);

                handles.push(scope.spawn(move || {
                    let count = end_u - start_u;
                    let mut local_lens = Vec::with_capacity(count);
                    let mut local_edges = Vec::with_capacity(count * max_edges.min(8));
                    let mut scores: HashMap<u32, (f32, EdgeKind)> = HashMap::with_capacity(64);
                    let mut list: Vec<(u32, f32, EdgeKind)> = Vec::with_capacity(64);

                    for (u, node) in staged_ref[start_u..end_u].iter().enumerate() {
                        let u_id = (start_u + u) as u32;
                        scores.clear();

                        if let Some(seq_nbrs) = seq_ref.get(&u_id) {
                            let seq_w = hyperparams.dialogue_seq_weight as f32;
                            for &v in seq_nbrs {
                                if v != u_id {
                                    let entry = scores
                                        .entry(v)
                                        .or_insert((0.0, EdgeKind::DialogueSequence));
                                    entry.0 += seq_w;
                                    entry.1 = EdgeKind::DialogueSequence;
                                }
                            }
                        }

                        let f_start = node.feat_start as usize;
                        let f_ent_end = f_start + usize::from(node.entity_len);
                        let f_end = f_start + usize::from(node.feat_len);

                        for (pos, &h) in hashes_ref[f_start..f_end].iter().enumerate() {
                            let Ok(b_idx) =
                                buckets_ref.binary_search_by_key(&h, |b| b.feature_hash)
                            else {
                                continue;
                            };
                            let bucket = buckets_ref[b_idx];
                            if bucket.len < 2 {
                                continue;
                            }
                            let is_entity = (f_start + pos) < f_ent_end;
                            // head-split / no-cap 時: 学習時同義語タグ（TAG_HEAD_SYN）や高頻度汎用質問語
                            // （DF > 3% 等）はグラフエッジに使わず、希少内容語のみでクリーンな話題クラスタを形成する。
                            if (learn_opt.head_split || learn_opt.no_cap) && !is_entity {
                                if is_syn_feature_hash(h) {
                                    continue;
                                }
                                let max_edge_df = ((doc_count_f * 0.03).ceil() as u32).max(24);
                                if n > 100 && bucket.df > max_edge_df {
                                    continue;
                                }
                            }
                            let p_start = bucket.start as usize;
                            let p_end = p_start + usize::from(bucket.len);
                            let edge_w = if is_entity {
                                (hyperparams.entity_edge_weight as f32)
                                    / (f32::from(bucket.len)).sqrt()
                            } else {
                                let idf = ((doc_count_f + 1.0) / (f64::from(bucket.df) + 1.0)).ln()
                                    as f32;
                                let split_scale = if learn_opt.head_split {
                                    if is_head_feature_hash(h) {
                                        1.0_f32
                                    } else {
                                        learn_opt.body_edge_weight as f32
                                    }
                                } else {
                                    1.0_f32
                                };
                                idf * split_scale / (f32::from(bucket.len)).sqrt()
                            };
                            let kind = if is_entity {
                                EdgeKind::EntityLink
                            } else {
                                EdgeKind::FeatureProximity
                            };
                            for &v in &postings_ref[p_start..p_end] {
                                if v == u_id {
                                    continue;
                                }
                                let entry = scores.entry(v).or_insert((0.0, kind));
                                entry.0 += edge_w;
                                // 対話の次ターン（DialogueSequence）は特徴の共有で上書きしない。
                                // それ以外は EntityLink を FeatureProximity より優先する。
                                if entry.1 != EdgeKind::DialogueSequence
                                    && (kind as u8) < (entry.1 as u8)
                                {
                                    entry.1 = kind;
                                }
                            }
                        }

                        list.clear();
                        list.extend(scores.iter().map(|(&target, &(w, k))| (target, w, k)));
                        list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        list.truncate(max_edges);
                        let max_w = list.first().map_or(1.0, |x| x.1.max(1e-6));
                        local_lens.push(list.len() as u8);
                        for &(target, w, kind) in &list {
                            let scaled = ((w / max_w).clamp(0.0, 1.0) * 65_535.0).round() as u16;
                            local_edges.push(BinaryEdge {
                                target,
                                weight: scaled.max(1),
                                kind,
                            });
                        }
                    }
                    (local_lens, local_edges)
                }));
            }

            for handle in handles {
                chunk_results.push(handle.join().expect("edge worker thread panicked"));
            }
        });

        for (local_lens, local_edges) in chunk_results {
            let mut cursor = 0_usize;
            for len in local_lens {
                let edge_start = adj_edges.len() as u32;
                let len_usize = usize::from(len);
                adj_starts.push(edge_start);
                adj_lens.push(len);
                adj_edges.extend_from_slice(&local_edges[cursor..cursor + len_usize]);
                cursor += len_usize;
            }
        }
        batch_start = batch_end;
    }
    drop(seq_adj);
    adj_edges.shrink_to_fit();

    let adj_slice = |u: usize| -> &[BinaryEdge] {
        let s = adj_starts[u] as usize;
        let e = s + usize::from(adj_lens[u]);
        &adj_edges[s..e]
    };

    eprintln!(
        "[loope-compile] Pass 4/5: 2-level category partitioning & contiguous locality ordering..."
    );

    // 3. 明示カテゴリ（SQL/.jsqnl/プロファイル）を種にした決定的ラベル伝播
    const SEED_BIT: u32 = 0x8000_0000;
    let mut labels: Vec<u32> = (0..n)
        .map(|u| {
            let s = seed_categories.get(u).copied().unwrap_or(0);
            if s > 0 { SEED_BIT | s } else { u as u32 }
        })
        .collect();
    let mut label_scores: HashMap<u32, u64> = HashMap::with_capacity(32);
    let cap_auto_cat = learn_opt.head_split || learn_opt.no_cap;
    let max_auto_cat_size: usize = 64;
    let mut label_counts: HashMap<u32, usize> = if cap_auto_cat {
        let mut m = HashMap::with_capacity(n);
        for &l in &labels {
            *m.entry(l).or_default() += 1;
        }
        m
    } else {
        HashMap::new()
    };
    let lp_rounds = if learn_opt.cat_merge { 8 } else { 4 };
    for _ in 0..lp_rounds {
        let mut changed = false;
        for u in 0..n {
            // 明示カテゴリ種（SQL/.jsqnl/プロファイル）を持つノードは固定し、他カテゴリによる侵食を防ぐ
            if seed_categories.get(u).copied().unwrap_or(0) > 0 {
                continue;
            }
            let nbrs = adj_slice(u);
            if nbrs.is_empty() {
                continue;
            }
            let cur_lbl = labels[u];
            label_scores.clear();
            *label_scores.entry(cur_lbl).or_default() += 16_384;
            for edge in nbrs {
                let nbr_label = labels[edge.target as usize];
                // 自動クラスタが巨大ブラックホール（Giant Component）化して全クエリを吸い込むのを防止
                if cap_auto_cat
                    && (nbr_label & SEED_BIT) == 0
                    && nbr_label != cur_lbl
                    && label_counts.get(&nbr_label).copied().unwrap_or(0) >= max_auto_cat_size
                {
                    continue;
                }
                let bonus = if (nbr_label & SEED_BIT) != 0 {
                    u64::from(edge.weight) * 2
                } else {
                    u64::from(edge.weight)
                };
                *label_scores.entry(nbr_label).or_default() += bonus;
            }
            if let Some((&best_label, _)) = label_scores
                .iter()
                .max_by(|(la, sa), (lb, sb)| sa.cmp(sb).then_with(|| lb.cmp(la)))
                && cur_lbl != best_label
            {
                if cap_auto_cat {
                    if let Some(c) = label_counts.get_mut(&cur_lbl) {
                        *c = c.saturating_sub(1);
                    }
                    *label_counts.entry(best_label).or_default() += 1;
                }
                labels[u] = best_label;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if learn_opt.cat_merge && n >= 64 {
        let min_size = learn_opt.cat_min_size.min((n / 8).max(4));
        let max_size = (min_size * 4).max(128).min((n / 16).max(64));
        for _ in 0..6 {
            let mut groups: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
            for (u, &lbl) in labels.iter().enumerate() {
                groups.entry(lbl).or_default().push(u);
            }
            let mut cur_sizes: HashMap<u32, usize> =
                groups.iter().map(|(&lbl, m)| (lbl, m.len())).collect();
            let mut small_labels: Vec<(usize, u32)> = groups
                .iter()
                .filter(|&(&lbl, members)| (lbl & SEED_BIT) == 0 && members.len() < min_size)
                .map(|(&lbl, members)| (members.len(), lbl))
                .collect();
            if small_labels.is_empty() {
                break;
            }
            small_labels.sort_unstable();
            let mut merged_any = false;
            let mut ext_scores: BTreeMap<u32, u64> = BTreeMap::new();
            for (_, lbl) in small_labels {
                let Some(members) = groups.get(&lbl) else {
                    continue;
                };
                let src_len = cur_sizes.get(&lbl).copied().unwrap_or(0);
                if src_len == 0 || src_len >= min_size {
                    continue;
                }
                ext_scores.clear();
                for &u in members {
                    if labels[u] != lbl {
                        continue;
                    }
                    for edge in adj_slice(u) {
                        let target_lbl = labels[edge.target as usize];
                        if target_lbl != lbl {
                            let target_len = cur_sizes.get(&target_lbl).copied().unwrap_or(0);
                            if (target_lbl & SEED_BIT) != 0 || target_len + src_len <= max_size {
                                *ext_scores.entry(target_lbl).or_default() +=
                                    u64::from(edge.weight);
                            }
                        }
                    }
                }
                if let Some((&best_target, _)) = ext_scores
                    .iter()
                    .max_by(|(la, sa), (lb, sb)| sa.cmp(sb).then_with(|| lb.cmp(la)))
                {
                    let mut moved = 0_usize;
                    for &u in members {
                        if labels[u] == lbl {
                            labels[u] = best_target;
                            moved += 1;
                            merged_any = true;
                        }
                    }
                    if moved > 0 {
                        *cur_sizes.entry(lbl).or_default() =
                            cur_sizes.get(&lbl).copied().unwrap_or(0).saturating_sub(moved);
                        *cur_sizes.entry(best_target).or_default() += moved;
                    }
                }
            }
            if !merged_any {
                break;
            }
        }
        // エッジ孤立の極小自動クラスタ群を適度なサイズ（最大 max_size/2 ノード）の自動バケットへ決定論的にまとめる
        let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
        for &lbl in &labels {
            *counts.entry(lbl).or_default() += 1;
        }
        let mut isolated_nodes: Vec<usize> = Vec::new();
        for (u, &lbl) in labels.iter().enumerate() {
            if (lbl & SEED_BIT) == 0 && counts.get(&lbl).copied().unwrap_or(0) < 8 {
                isolated_nodes.push(u);
            }
        }
        if isolated_nodes.len() >= 8 {
            const ISO_BASE: u32 = 0x7000_0000;
            let iso_chunk = (max_size / 2).max(32);
            for (idx, &u) in isolated_nodes.iter().enumerate() {
                labels[u] = ISO_BASE + (idx / iso_chunk) as u32;
            }
        }
    }
    drop(seed_categories);

    // 2階層カテゴリ（大分類/小分類）でソートし、同一大分類配下の小分類も物理近接させる
    let mut unique_raw_labels: Vec<u32> = Vec::new();
    {
        let mut seen = HashSet::<u32>::new();
        for &l in &labels {
            if seen.insert(l) {
                unique_raw_labels.push(l);
            }
        }
    }
    let mut label_meta: Vec<(u32, String, String)> = Vec::with_capacity(unique_raw_labels.len());
    let mut auto_seq = 0_u32;
    for raw in unique_raw_labels {
        if (raw & SEED_BIT) != 0 {
            let idx = (raw & !SEED_BIT).saturating_sub(1) as usize;
            let full = seed_cat_names
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format!("cat/{idx}"));
            let major = full.split('/').next().unwrap_or(&full).trim().to_string();
            label_meta.push((raw, major, full));
        } else {
            let full = format!("auto/{auto_seq}");
            auto_seq += 1;
            label_meta.push((raw, "auto".to_string(), full));
        }
    }
    drop(seed_cat_names);
    label_meta.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut major_remap: HashMap<String, u32> = HashMap::new();
    let mut cat_remap: HashMap<u32, u32> = HashMap::with_capacity(label_meta.len());
    let mut cat_major_ids: Vec<u32> = Vec::with_capacity(label_meta.len());
    let mut cat_name_spans: Vec<(u64, u32)> = Vec::with_capacity(label_meta.len());
    let mut cat_names_pool: Vec<u8> = Vec::new();

    for (cat_idx, (raw, major, full)) in label_meta.into_iter().enumerate() {
        let next_major = major_remap.len() as u32;
        let major_id = *major_remap.entry(major).or_insert(next_major);
        cat_remap.insert(raw, cat_idx as u32);
        cat_major_ids.push(major_id);
        let name_offset = cat_names_pool.len() as u64;
        let bytes = full.as_bytes();
        cat_names_pool.extend_from_slice(bytes);
        cat_name_spans.push((name_offset, bytes.len() as u32));
    }
    let category_count = cat_remap.len();
    let major_count = major_remap.len();
    drop(major_remap);

    let mut categories = vec![0_u32; n];
    for (u, &raw_label) in labels.iter().enumerate() {
        categories[u] = cat_remap[&raw_label];
    }
    drop(cat_remap);
    drop(labels);

    // 4. 厳密カテゴリ連続 Locality Ordering（各カテゴリが [node_start, node_end) に厳密一致）
    let mut cat_counts = vec![0_u32; category_count];
    for &cat in &categories {
        cat_counts[cat as usize] += 1;
    }
    let mut cat_offsets = Vec::with_capacity(category_count + 1);
    let mut acc_off = 0_u32;
    for &c in &cat_counts {
        cat_offsets.push(acc_off);
        acc_off += c;
    }
    cat_offsets.push(acc_off);
    drop(cat_counts);

    let mut cat_write_pos = cat_offsets[..category_count].to_vec();
    let mut cat_nodes = vec![0_u32; n];
    for (u, &cat) in categories.iter().enumerate() {
        let pos = cat_write_pos[cat as usize] as usize;
        cat_nodes[pos] = u as u32;
        cat_write_pos[cat as usize] += 1;
    }
    drop(cat_write_pos);

    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut binary_categories: Vec<BinaryCategory> = Vec::with_capacity(category_count);

    for cat in 0..category_count {
        let node_start = order.len() as u32;
        let s = cat_offsets[cat] as usize;
        let e = cat_offsets[cat + 1] as usize;
        let members = &mut cat_nodes[s..e];
        if members.len() > 1 {
            members.sort_by(|&a, &b| {
                let deg_a: u64 = adj_slice(a as usize)
                    .iter()
                    .map(|ed| u64::from(ed.weight))
                    .sum();
                let deg_b: u64 = adj_slice(b as usize)
                    .iter()
                    .map(|ed| u64::from(ed.weight))
                    .sum();
                deg_b.cmp(&deg_a).then_with(|| a.cmp(&b))
            });
        }
        let cat_u32 = cat as u32;
        for &seed in members.iter() {
            if visited[seed as usize] {
                continue;
            }
            let mut current = seed as usize;
            loop {
                visited[current] = true;
                order.push(current as u32);
                // 同一カテゴリパーティション内の未訪問エッジのみ辿り、連続範囲を厳密に保つ
                let next = adj_slice(current)
                    .iter()
                    .find(|ed| {
                        !visited[ed.target as usize] && categories[ed.target as usize] == cat_u32
                    })
                    .map(|ed| ed.target as usize);
                match next {
                    Some(n_idx) => current = n_idx,
                    None => break,
                }
            }
        }
        let node_end = order.len() as u32;
        let (name_offset, name_len) = cat_name_spans[cat];
        binary_categories.push(BinaryCategory {
            category_id: cat_u32,
            major_id: cat_major_ids[cat],
            node_start,
            node_end,
            name_offset,
            name_len,
        });
    }
    drop(cat_offsets);
    drop(cat_nodes);
    drop(cat_major_ids);
    drop(cat_name_spans);
    drop(visited);

    let mut old_to_new = vec![0_u32; n];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        old_to_new[old_idx as usize] = new_idx as u32;
    }

    eprintln!(
        "[loope-compile] Pass 5/5: streaming {dim}D f32 vectors & {category_count} category centroids (LOOPEB03)..."
    );

    // 5. D次元 f32 ノードベクトル＆カテゴリ重心ベクトルをチャンク並列で逐次書き出し（ゼロRAM増加）
    let temp_vec_path = make_temp_path(out_path, "vectors");
    let temp_cat_vec_path = make_temp_path(out_path, "catvectors");
    let vec_res = (|| -> io::Result<()> {
        let mut vec_writer = BufWriter::with_capacity(1024 * 1024, File::create(&temp_vec_path)?);
        let mut cat_vec_writer =
            BufWriter::with_capacity(256 * 1024, File::create(&temp_cat_vec_path)?);
        let mut cur_cat_idx = 0_usize;
        let mut cur_node_pos = 0_u32;
        let mut cat_acc = vec![0.0_f64; dim];
        const STREAM_BATCH: usize = 16_384;

        for batch in order.chunks(STREAM_BATCH) {
            let sub_chunk = batch.len().div_ceil(threads).max(1);
            let mut batch_vecs: Vec<Vec<Vec<f32>>> = Vec::with_capacity(threads);

            thread::scope(|scope| {
                let mut handles = Vec::new();
                let staged_ref = &staged;
                let hashes_ref = &feat_hashes;
                let weights_ref = &feat_weights_q;
                let df_ref = &df_table;
                let adj_starts_ref = &adj_starts;
                let adj_lens_ref = &adj_lens;
                let adj_edges_ref = &adj_edges;

                for sub in batch.chunks(sub_chunk) {
                    handles.push(scope.spawn(move || {
                        let mut out_vecs = Vec::with_capacity(sub.len());
                        let mut sig_map: HashMap<u64, f64> = HashMap::with_capacity(64);
                        let mut body_sig_map: HashMap<u64, f64> = HashMap::with_capacity(64);
                        let mut sig_buf: Vec<(u64, f64)> = Vec::with_capacity(64);
                        let mut body_sig_buf: Vec<(u64, f64)> = Vec::with_capacity(64);

                        for &old_u in sub {
                            sig_map.clear();
                            body_sig_map.clear();
                            let u = old_u as usize;
                            let node = staged_ref[u];
                            let f_start = node.feat_start as usize;
                            let f_ent_end = f_start + usize::from(node.entity_len);
                            let f_end = f_start + usize::from(node.feat_len);

                            let head_split = learn_opt.head_split;
                            let body_vec_weight = learn_opt.body_vec_weight;
                            for pos in f_start..f_end {
                                let h = hashes_ref[pos];
                                let df = df_ref[(h as usize) & DF_TABLE_MASK];
                                if pos >= f_ent_end && n > 20 && df > max_text_df {
                                    continue;
                                }
                                let idf =
                                    ((doc_count_f + 1.0) / (f64::from(df) + 1.0)).ln().max(0.2);
                                if head_split {
                                    if pos < f_ent_end {
                                        // TAG_LINK（完全一致タイトル全文ハッシュ）は 1 次元でベクトル全体を支配し
                                        // 言い換えクエリとのコサイン類似度を破壊するため、ベクトルには含めない。
                                        // TAG_ENTITY（Wikidata/概念 ID）のみ控えめに反映する。
                                        if (h & TAG_MASK) == TAG_ENTITY {
                                            *sig_map.entry(h).or_default() +=
                                                unpack_weight_u16(weights_ref[pos]) * idf * 0.25;
                                        }
                                    } else if is_head_feature_hash(h) {
                                        let proj_h = from_head_feature_hash(h);
                                        // クエリ側の重み分布と整合させ、バイグラム（ほぼ DF=1 で IDF が極大）が
                                        // ノードベクトル全体を支配して言い換え類似度を破壊するのを防ぐ。
                                        let idf_w = idf * idf.sqrt();
                                        let kind_scale = match h & TAG_MASK {
                                            TAG_HEAD_TERM => 1.0,
                                            TAG_HEAD_SYN => 0.45,
                                            TAG_HEAD_BIGRAM => 0.20,
                                            TAG_HEAD_SHINGLE => 0.30,
                                            TAG_HEAD_HIRA_TERM => 0.15,
                                            _ => 0.5,
                                        };
                                        *sig_map.entry(proj_h).or_default() +=
                                            unpack_weight_u16(weights_ref[pos])
                                                * idf_w
                                                * kind_scale;
                                    } else if body_vec_weight > 0.0 {
                                        *body_sig_map.entry(h).or_default() +=
                                            unpack_weight_u16(weights_ref[pos]) * idf;
                                    }
                                } else {
                                    *sig_map.entry(h).or_default() +=
                                        unpack_weight_u16(weights_ref[pos]) * idf;
                                }
                            }

                            let e_start = adj_starts_ref[u] as usize;
                            let e_end = e_start + usize::from(adj_lens_ref[u]);
                            let smooth = hyperparams.neighbor_smooth_scale;
                            if smooth > 0.0 {
                                for edge in adj_edges_ref[e_start..e_end].iter().take(4) {
                                    if head_split
                                        && node.kind == NodeKind::Dialogue
                                        && edge.kind == EdgeKind::FeatureProximity
                                    {
                                        continue;
                                    }
                                    let scale = smooth * (f64::from(edge.weight) / 65_535.0);
                                    let nbr = staged_ref[edge.target as usize];
                                    let ns = nbr.feat_start as usize;
                                    let ne = (ns + usize::from(nbr.feat_len)).min(ns + 8);
                                    for pos in ns..ne {
                                        let h = hashes_ref[pos];
                                        let df = df_ref[(h as usize) & DF_TABLE_MASK];
                                        let idf = ((doc_count_f + 1.0) / (f64::from(df) + 1.0))
                                            .ln()
                                            .max(0.2);
                                        if head_split {
                                            if (h & TAG_MASK) == TAG_LINK {
                                                continue;
                                            }
                                            if is_head_feature_hash(h) {
                                                let proj_h = from_head_feature_hash(h);
                                                *sig_map.entry(proj_h).or_default() +=
                                                    unpack_weight_u16(weights_ref[pos])
                                                        * idf
                                                        * scale;
                                            } else if body_vec_weight > 0.0 {
                                                *body_sig_map.entry(h).or_default() +=
                                                    unpack_weight_u16(weights_ref[pos])
                                                        * idf
                                                        * scale;
                                            }
                                        } else {
                                            *sig_map.entry(h).or_default() +=
                                                unpack_weight_u16(weights_ref[pos]) * idf * scale;
                                        }
                                    }
                                }
                            }

                            sig_buf.clear();
                            sig_buf.extend(sig_map.iter().map(|(&h, &w)| (h, w)));
                            if head_split || learn_opt.no_cap {
                                sig_buf.sort_unstable_by_key(|&(h, _)| h);
                            }
                            if head_split && body_vec_weight > 0.0 && !body_sig_map.is_empty() {
                                // 見出しベクトルと本文ベクトルをそれぞれ L2 正規化してから重み合成することで、
                                // 長文本文による見出しベクトルの希釈を完全に防ぐ。
                                let mut v_head = compute_f32_vector(&sig_buf, dim);
                                body_sig_buf.clear();
                                body_sig_buf.extend(body_sig_map.iter().map(|(&h, &w)| (h, w)));
                                body_sig_buf.sort_unstable_by_key(|&(h, _)| h);
                                let v_body = compute_f32_vector(&body_sig_buf, dim);
                                let bw = body_vec_weight as f32;
                                for (vh, vb) in v_head.iter_mut().zip(v_body.iter()) {
                                    *vh += bw * *vb;
                                }
                                normalize_f32(&mut v_head);
                                out_vecs.push(v_head);
                            } else {
                                out_vecs.push(compute_f32_vector(&sig_buf, dim));
                            }
                        }
                        out_vecs
                    }));
                }
                for handle in handles {
                    batch_vecs.push(handle.join().expect("vector worker thread panicked"));
                }
            });

            for sub_vecs in batch_vecs {
                for vec in sub_vecs {
                    for (d, &val) in vec.iter().enumerate() {
                        vec_writer.write_all(&val.to_le_bytes())?;
                        cat_acc[d] += f64::from(val);
                    }
                    cur_node_pos += 1;
                    while cur_cat_idx < binary_categories.len()
                        && cur_node_pos >= binary_categories[cur_cat_idx].node_end
                    {
                        let mut cvec: Vec<f32> = cat_acc.iter().map(|&v| v as f32).collect();
                        normalize_f32(&mut cvec);
                        for val in cvec {
                            cat_vec_writer.write_all(&val.to_le_bytes())?;
                        }
                        cat_acc.fill(0.0);
                        cur_cat_idx += 1;
                    }
                }
            }
        }
        while cur_cat_idx < binary_categories.len() {
            let mut cvec: Vec<f32> = cat_acc.iter().map(|&v| v as f32).collect();
            normalize_f32(&mut cvec);
            for val in cvec {
                cat_vec_writer.write_all(&val.to_le_bytes())?;
            }
            cat_acc.fill(0.0);
            cur_cat_idx += 1;
        }
        vec_writer.flush()?;
        cat_vec_writer.flush()?;
        Ok(())
    })();
    if let Err(err) = vec_res {
        let _ = fs::remove_file(&temp_vec_path);
        let _ = fs::remove_file(&temp_cat_vec_path);
        return Err(err);
    }

    // ベクトル書き出し完了と同時に巨大な特徴配列を即解放
    drop(feat_hashes);
    drop(feat_weights_q);
    drop(df_table);

    // 6. 固定長ノード配列・近接順序エッジ配列を構築
    let mut nodes = Vec::with_capacity(n);
    let mut flat_edges = Vec::with_capacity(adj_edges.len());
    for &old_u in &order {
        let u = old_u as usize;
        let st = staged[u];
        let e_start = adj_starts[u] as usize;
        let e_len = usize::from(adj_lens[u]);
        let edge_start = flat_edges.len() as u32;
        for edge in &adj_edges[e_start..e_start + e_len] {
            flat_edges.push(BinaryEdge {
                target: old_to_new[edge.target as usize],
                weight: edge.weight,
                kind: edge.kind,
            });
        }
        nodes.push(BinaryNode {
            external_id: st.external_id,
            category: categories[u],
            kind: st.kind,
            edge_len: e_len.min(u8::MAX as usize) as u8,
            energy_milli: st.energy_milli,
            edge_start,
            payload_len: st.payload_len,
            payload_offset: st.payload_offset,
        });
    }
    drop(staged);
    drop(adj_starts);
    drop(adj_lens);
    drop(adj_edges);
    drop(categories);
    drop(order);

    // 7. ポスティングを新 NodeId（カテゴリ昇順）へ変換し、各バケットのカテゴリ頻度 cf（ICF用）を O(len) 算出
    for posting in &mut postings {
        *posting = old_to_new[*posting as usize];
    }
    drop(old_to_new);
    for bucket in &mut buckets {
        let s = bucket.start as usize;
        let e = s + usize::from(bucket.len);
        postings[s..e].sort_unstable();
        let mut distinct_cats = 0_u32;
        let mut prev_cat = u32::MAX;
        for &nid in &postings[s..e] {
            let c = nodes[nid as usize].category;
            if c != prev_cat {
                distinct_cats += 1;
                prev_cat = c;
            }
        }
        let sample_len = (e - s) as u64;
        let cf_est = if sample_len > 0 && u64::from(bucket.df) > sample_len {
            ((u64::from(distinct_cats) * u64::from(bucket.df)) / sample_len)
                .clamp(u64::from(distinct_cats), category_count.max(1) as u64)
        } else {
            u64::from(distinct_cats.max(1))
        };
        bucket.cf = cf_est.clamp(1, u64::from(u16::MAX)) as u16;
    }

    let write_res = write_loopeb03_files(
        out_path,
        dim,
        &nodes,
        &temp_vec_path,
        &flat_edges,
        &buckets,
        &postings,
        payload_path,
        &binary_categories,
        major_count,
        &temp_cat_vec_path,
        &cat_names_pool,
    );
    let _ = fs::remove_file(&temp_vec_path);
    let _ = fs::remove_file(&temp_cat_vec_path);
    write_res?;

    Ok(CompileReport {
        format: "LOOPEB03".to_string(),
        dimensions: dim,
        nodes: nodes.len(),
        skipped_disambiguation,
        edges: flat_edges.len(),
        categories: category_count,
        major_categories: major_count,
        index_buckets: buckets.len(),
        payload_bytes,
    })
}

/// `LOOPEB04` 次世代バイナリ形式コンパイラ:
/// - 1 特徴 = 1 バケットの重み付き・フィールド付き 6B 統合ポスティング
/// - 隣接 `[Key | Value]` 2 本組ベクトル（1 シーク同時読み出し）
/// - 上限付きバランス 2 階層カテゴリ（RAM キャッシュ常駐保証・ブラックホール防止）
/// - 学習時事前計算 DI 状態の埋め込み（推論時ペイロードシーク＆UniDic 不要化）
#[allow(clippy::too_many_arguments)]
fn compile_staged_to_binary_v4(
    staged: Vec<StagedNode>,
    feat_hashes: Vec<u64>,
    feat_weights_q: Vec<u16>,
    staged_di: Vec<crate::format_v4::EmbeddedDiEntry>,
    staged_roles: Vec<crate::semantic_coord::RoleBinding>,
    df_table: Vec<u32>,
    sequence_links: Vec<(u32, u32)>,
    seed_categories: Vec<u32>,
    seed_cat_names: Vec<String>,
    payload_path: &Path,
    payload_bytes: u64,
    skipped_disambiguation: usize,
    out_path: &Path,
    options: CompileOptions,
    hyperparams: CompileHyperparams,
    learn_opt: crate::learn_opt::LearningOptConfig,
) -> io::Result<CompileReport> {
    use crate::format_v4::{
        EmbeddedDiEntry, FLAG_COMPACT_PAYLOAD, FLAG_EMBEDDED_DI, FLAG_HEAD_SPLIT,
        FLAG_LEXICON_ENTRY, FLAG_QKV_DUAL_VEC, FLAG_SEMANTIC_COORD, FLAG_STEM_V1, FLAG_SYN_EXPAND,
        FLAG_WEIGHTED_POSTING, PostingField, WeightedPosting, write_loopeb04_files,
    };

    const TAG_INTENT: u64 = 12;
    let global_lex = crate::lexicon::global();
    if let Some(lex) = global_lex {
        lex.preload_ram();
    }
    let build_semantic_coord = crate::semantic_coord::semantic_coord_enabled();
    let build_lex_entry = global_lex.is_some()
        && (crate::lexicon::entry_routing_enabled()
            || (build_semantic_coord && !crate::lexicon::entry_routing_disabled()));

    let n = staged.len();
    let dim = options.dimensions;
    let doc_count_f = n as f64;
    let max_text_df = ((doc_count_f) * hyperparams.max_text_df_ratio.clamp(0.05, 0.50))
        .ceil()
        .max(4.0) as u32;
    let max_postings = learn_opt
        .max_postings
        .saturating_mul(2)
        .clamp(64, u16::MAX as usize);
    let max_edges = options.max_edges_per_node.clamp(1, u8::MAX as usize);
    let threads = thread::available_parallelism()
        .map(|p| p.get().clamp(1, 8))
        .unwrap_or(4);

    eprintln!(
        "[loope-compile] Pass 2/5 (LOOPEB04): building unified weighted 6B feature index for {n} nodes ({dim}D Q/K/V)..."
    );

    // 1. 基底ハッシュへ統一した 16 分割ソート＆重み付き統合ポスティング構築
    let mut buckets: Vec<IndexBucket> = Vec::new();
    let mut postings: Vec<WeightedPosting> = Vec::new();
    // (base_hash, priority_u8, inv_w_u16, node_id, field_u8)
    let mut pairs: Vec<(u64, u8, u16, u32, u8)> =
        Vec::with_capacity((feat_hashes.len() / 16).max(1024));

    for part in 0..16_u64 {
        pairs.clear();
        for (idx, node) in staged.iter().enumerate() {
            let id = idx as u32;
            let start = node.feat_start as usize;
            let ent_end = start + usize::from(node.entity_len);
            let all_end = start + usize::from(node.feat_len);

            for pos in start..ent_end {
                let h = feat_hashes[pos];
                if (h >> 60) != part {
                    continue;
                }
                let inv_w = u16::MAX.saturating_sub(feat_weights_q[pos]);
                pairs.push((h, 0, inv_w, id, PostingField::Entity as u8));
            }
            for pos in ent_end..all_end {
                let h = feat_hashes[pos];
                if (h & TAG_MASK) == TAG_INTENT {
                    continue;
                }
                let base_h = from_head_feature_hash(h);
                if (base_h >> 60) != part {
                    continue;
                }
                let df = df_table[(base_h as usize) & DF_TABLE_MASK];
                if n > 20 && df > max_text_df {
                    continue;
                }
                let (prio, field) = if is_syn_feature_hash(h) {
                    (1_u8, PostingField::HeadSyn as u8)
                } else if is_head_feature_hash(h) {
                    (0_u8, PostingField::Head as u8)
                } else {
                    (2_u8, PostingField::Body as u8)
                };
                let inv_w = u16::MAX.saturating_sub(feat_weights_q[pos]);
                pairs.push((base_h, prio, inv_w, id, field));
            }
        }
        pairs.sort_unstable();

        let mut i = 0;
        let mut seen_in_bucket: HashSet<u32> = HashSet::with_capacity(64);
        while i < pairs.len() {
            let h = pairs[i].0;
            let group_start = i;
            while i < pairs.len() && pairs[i].0 == h {
                i += 1;
            }
            let is_entity = matches!(h & TAG_MASK, TAG_ENTITY | TAG_LINK);
            // この特徴のユニークノード数（DF）と優先順ポスティング構築
            seen_in_bucket.clear();
            let start = postings.len() as u32;
            let mut distinct_df = 0_u32;
            let mut taken = 0_usize;
            for &(_, _, inv_w, nid, field_u8) in &pairs[group_start..i] {
                if seen_in_bucket.insert(nid) {
                    distinct_df = distinct_df.saturating_add(1);
                    if taken < max_postings {
                        let raw_w = unpack_weight_u16(u16::MAX.saturating_sub(inv_w));
                        // 0..20 を 0..4 スケールへ（Head は ~1.0..2.5、Body は ~0.2..1.2）
                        let norm_w = (raw_w / 4.0).clamp(0.05, 4.0);
                        postings.push(WeightedPosting::from_weight(
                            nid,
                            PostingField::from_u8(field_u8),
                            norm_w,
                        ));
                        taken += 1;
                    }
                }
            }
            if !is_entity && n > 20 && distinct_df > max_text_df {
                postings.truncate(start as usize);
                continue;
            }
            buckets.push(IndexBucket {
                feature_hash: h,
                df: distinct_df,
                start,
                len: taken as u16,
                cf: 1,
            });
        }
    }
    drop(pairs);
    buckets.shrink_to_fit();
    postings.shrink_to_fit();

    let mut seq_adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(a, b) in &sequence_links {
        seq_adj.entry(a).or_default().push(b);
        seq_adj.entry(b).or_default().push(a);
    }
    drop(sequence_links);

    eprintln!(
        "[loope-compile] Pass 3/5 (LOOPEB04): constructing CSR relation graph ({} unified buckets, {threads} threads)...",
        buckets.len()
    );

    // 2. CSR 関連グラフ構築（Entity / Head の希少語のみ使用し、高頻度ノイズと同義語エッジを除外）
    let mut adj_starts: Vec<u32> = Vec::with_capacity(n);
    let mut adj_lens: Vec<u8> = Vec::with_capacity(n);
    let mut adj_edges: Vec<BinaryEdge> = Vec::with_capacity(n.saturating_mul(max_edges.min(8)));
    const EDGE_BATCH: usize = 262_144;
    let max_edge_df = ((doc_count_f * 0.03).ceil() as u32).max(24);

    let mut batch_start = 0_usize;
    while batch_start < n {
        let batch_end = (batch_start + EDGE_BATCH).min(n);
        let sub_chunk = (batch_end - batch_start).div_ceil(threads).max(1);
        let mut chunk_results: Vec<(Vec<u8>, Vec<BinaryEdge>)> = Vec::with_capacity(threads);

        thread::scope(|scope| {
            let mut handles = Vec::new();
            let buckets_ref = &buckets;
            let postings_ref = &postings;
            let seq_ref = &seq_adj;
            let staged_ref = &staged;
            let hashes_ref = &feat_hashes;

            for t in 0..threads {
                let start_u = batch_start + t * sub_chunk;
                if start_u >= batch_end {
                    break;
                }
                let end_u = (start_u + sub_chunk).min(batch_end);

                handles.push(scope.spawn(move || {
                    let count = end_u - start_u;
                    let mut local_lens = Vec::with_capacity(count);
                    let mut local_edges = Vec::with_capacity(count * max_edges.min(8));
                    let mut scores: HashMap<u32, (f32, EdgeKind)> = HashMap::with_capacity(64);
                    let mut list: Vec<(u32, f32, EdgeKind)> = Vec::with_capacity(64);

                    for (u, node) in staged_ref[start_u..end_u].iter().enumerate() {
                        let u_id = (start_u + u) as u32;
                        scores.clear();

                        if let Some(seq_nbrs) = seq_ref.get(&u_id) {
                            let seq_w = hyperparams.dialogue_seq_weight as f32;
                            for &v in seq_nbrs {
                                if v != u_id {
                                    let entry = scores
                                        .entry(v)
                                        .or_insert((0.0, EdgeKind::DialogueSequence));
                                    entry.0 += seq_w;
                                    entry.1 = EdgeKind::DialogueSequence;
                                }
                            }
                        }

                        let f_start = node.feat_start as usize;
                        let f_ent_end = f_start + usize::from(node.entity_len);
                        let f_end = f_start + usize::from(node.feat_len);

                        for (pos, &raw_h) in hashes_ref[f_start..f_end].iter().enumerate() {
                            if (raw_h & TAG_MASK) == TAG_INTENT || is_syn_feature_hash(raw_h) {
                                continue;
                            }
                            let is_entity = (f_start + pos) < f_ent_end;
                            let is_head = is_head_feature_hash(raw_h);
                            let base_h = from_head_feature_hash(raw_h);
                            let Ok(b_idx) =
                                buckets_ref.binary_search_by_key(&base_h, |b| b.feature_hash)
                            else {
                                continue;
                            };
                            let bucket = buckets_ref[b_idx];
                            if bucket.len < 2 {
                                continue;
                            }
                            if !is_entity && n > 100 && bucket.df > max_edge_df {
                                continue;
                            }
                            let p_start = bucket.start as usize;
                            let p_end = p_start + usize::from(bucket.len);
                            let base_w = if is_entity {
                                (hyperparams.entity_edge_weight as f32)
                                    / (f32::from(bucket.len)).sqrt()
                            } else {
                                let idf = ((doc_count_f + 1.0) / (f64::from(bucket.df) + 1.0)).ln()
                                    as f32;
                                let src_scale = if is_head {
                                    1.0_f32
                                } else {
                                    learn_opt.body_edge_weight as f32
                                };
                                idf * src_scale / (f32::from(bucket.len)).sqrt()
                            };
                            let kind = if is_entity {
                                EdgeKind::EntityLink
                            } else {
                                EdgeKind::FeatureProximity
                            };
                            for &wp in &postings_ref[p_start..p_end] {
                                if wp.node_id == u_id || wp.field == PostingField::HeadSyn {
                                    continue;
                                }
                                let dst_scale = match wp.field {
                                    PostingField::Entity | PostingField::Head => 1.0_f32,
                                    PostingField::Body => learn_opt.body_edge_weight as f32,
                                    PostingField::HeadSyn => 0.0,
                                };
                                let entry = scores.entry(wp.node_id).or_insert((0.0, kind));
                                entry.0 += base_w * dst_scale;
                                if entry.1 != EdgeKind::DialogueSequence
                                    && (kind as u8) < (entry.1 as u8)
                                {
                                    entry.1 = kind;
                                }
                            }
                        }

                        list.clear();
                        list.extend(scores.iter().map(|(&target, &(w, k))| (target, w, k)));
                        list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        list.truncate(max_edges);
                        let max_w = list.first().map_or(1.0, |x| x.1.max(1e-6));
                        local_lens.push(list.len() as u8);
                        for &(target, w, kind) in &list {
                            let scaled = ((w / max_w).clamp(0.0, 1.0) * 65_535.0).round() as u16;
                            local_edges.push(BinaryEdge {
                                target,
                                weight: scaled.max(1),
                                kind,
                            });
                        }
                    }
                    (local_lens, local_edges)
                }));
            }

            for handle in handles {
                chunk_results.push(handle.join().expect("v4 edge worker thread panicked"));
            }
        });

        for (local_lens, local_edges) in chunk_results {
            let mut cursor = 0_usize;
            for len in local_lens {
                let edge_start = adj_edges.len() as u32;
                let len_usize = usize::from(len);
                adj_starts.push(edge_start);
                adj_lens.push(len);
                adj_edges.extend_from_slice(&local_edges[cursor..cursor + len_usize]);
                cursor += len_usize;
            }
        }
        batch_start = batch_end;
    }
    drop(seq_adj);
    adj_edges.shrink_to_fit();

    let adj_slice = |u: usize| -> &[BinaryEdge] {
        let s = adj_starts[u] as usize;
        let e = s + usize::from(adj_lens[u]);
        &adj_edges[s..e]
    };

    eprintln!(
        "[loope-compile] Pass 4/5 (LOOPEB04): balanced 2-level category partitioning & locality ordering..."
    );

    // 3. サイズ上限付きバランスラベル伝播（巨大ブラックホール防止＋大規模 DB での RAM キャッシュ常駐保証）
    const SEED_BIT: u32 = 0x8000_0000;
    let mut labels: Vec<u32> = (0..n)
        .map(|u| {
            let s = seed_categories.get(u).copied().unwrap_or(0);
            if s > 0 { SEED_BIT | s } else { u as u32 }
        })
        .collect();
    let max_auto_cat_size: usize = (n / 2048).clamp(64, 1024);
    let mut label_counts: HashMap<u32, usize> = HashMap::with_capacity(n);
    for &l in &labels {
        *label_counts.entry(l).or_default() += 1;
    }
    let mut label_scores: HashMap<u32, u64> = HashMap::with_capacity(32);
    for _ in 0..4 {
        let mut changed = false;
        for u in 0..n {
            if seed_categories.get(u).copied().unwrap_or(0) > 0 {
                continue;
            }
            let nbrs = adj_slice(u);
            if nbrs.is_empty() {
                continue;
            }
            let cur_lbl = labels[u];
            label_scores.clear();
            *label_scores.entry(cur_lbl).or_default() += 16_384;
            for edge in nbrs {
                let nbr_label = labels[edge.target as usize];
                if (nbr_label & SEED_BIT) == 0
                    && nbr_label != cur_lbl
                    && label_counts.get(&nbr_label).copied().unwrap_or(0) >= max_auto_cat_size
                {
                    continue;
                }
                let bonus = if (nbr_label & SEED_BIT) != 0 {
                    u64::from(edge.weight) * 2
                } else {
                    u64::from(edge.weight)
                };
                *label_scores.entry(nbr_label).or_default() += bonus;
            }
            if let Some((&best_label, _)) = label_scores
                .iter()
                .max_by(|(la, sa), (lb, sb)| sa.cmp(sb).then_with(|| lb.cmp(la)))
                && cur_lbl != best_label
            {
                if let Some(c) = label_counts.get_mut(&cur_lbl) {
                    *c = c.saturating_sub(1);
                }
                *label_counts.entry(best_label).or_default() += 1;
                labels[u] = best_label;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // 自動カテゴリ総数が RAM キャッシュ上限（8,192）を超える大規模 DB のみ、極小クラスタを決定論的に統合して上限内に収める
    let seed_cat_count = label_counts
        .iter()
        .filter(|&(&l, &c)| (l & SEED_BIT) != 0 && c > 0)
        .count();
    let auto_cat_count = label_counts
        .iter()
        .filter(|&(&l, &c)| (l & SEED_BIT) == 0 && c > 0)
        .count();
    if seed_cat_count + auto_cat_count > RAM_CATEGORY_CACHE_LIMIT && auto_cat_count > 1 {
        let auto_budget = RAM_CATEGORY_CACHE_LIMIT.saturating_sub(seed_cat_count).max(64);
        let pack_slots = 256_usize.min(auto_budget / 2).max(1);
        let target_auto = auto_budget.saturating_sub(pack_slots).max(1);
        let mut auto_list: Vec<(usize, u32)> = label_counts
            .iter()
            .filter(|&(&l, &c)| (l & SEED_BIT) == 0 && c > 0)
            .map(|(&l, &c)| (c, l))
            .collect();
        auto_list.sort_unstable();
        let excess = auto_list.len().saturating_sub(target_auto);
        let mut collapse_nodes_total = 0_usize;
        let collapse_set: HashSet<u32> = auto_list
            .into_iter()
            .take(excess)
            .map(|(c, l)| {
                collapse_nodes_total = collapse_nodes_total.saturating_add(c);
                l
            })
            .collect();
        const PACK_BASE: u32 = 0x6000_0000;
        let pack_bucket_size = collapse_nodes_total.div_ceil(pack_slots).max(1);
        let mut packed_idx = 0_usize;
        for lbl in &mut labels {
            if collapse_set.contains(lbl) {
                *lbl = PACK_BASE + (packed_idx / pack_bucket_size) as u32;
                packed_idx += 1;
            }
        }
    }
    drop(label_counts);
    drop(seed_categories);

    // 2 階層カテゴリ整理
    let mut unique_raw_labels: Vec<u32> = Vec::new();
    {
        let mut seen = HashSet::<u32>::new();
        for &l in &labels {
            if seen.insert(l) {
                unique_raw_labels.push(l);
            }
        }
    }
    let mut label_meta: Vec<(u32, String, String)> = Vec::with_capacity(unique_raw_labels.len());
    let mut auto_seq = 0_u32;
    for raw in unique_raw_labels {
        if (raw & SEED_BIT) != 0 {
            let idx = (raw & !SEED_BIT).saturating_sub(1) as usize;
            let full = seed_cat_names
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format!("cat/{idx}"));
            let major = full.split('/').next().unwrap_or(&full).trim().to_string();
            label_meta.push((raw, major, full));
        } else {
            let full = format!("auto/{auto_seq}");
            auto_seq += 1;
            label_meta.push((raw, "auto".to_string(), full));
        }
    }
    drop(seed_cat_names);
    label_meta.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut major_remap: HashMap<String, u32> = HashMap::new();
    let mut cat_remap: HashMap<u32, u32> = HashMap::with_capacity(label_meta.len());
    let mut cat_major_ids: Vec<u32> = Vec::with_capacity(label_meta.len());
    let mut cat_name_spans: Vec<(u64, u32)> = Vec::with_capacity(label_meta.len());
    let mut cat_names_pool: Vec<u8> = Vec::new();

    for (cat_idx, (raw, major, full)) in label_meta.into_iter().enumerate() {
        let next_major = major_remap.len() as u32;
        let major_id = *major_remap.entry(major).or_insert(next_major);
        cat_remap.insert(raw, cat_idx as u32);
        cat_major_ids.push(major_id);
        let name_offset = cat_names_pool.len() as u64;
        let bytes = full.as_bytes();
        cat_names_pool.extend_from_slice(bytes);
        cat_name_spans.push((name_offset, bytes.len() as u32));
    }
    let category_count = cat_remap.len();
    let major_count = major_remap.len();
    drop(major_remap);

    let mut categories = vec![0_u32; n];
    for (u, &raw_label) in labels.iter().enumerate() {
        categories[u] = cat_remap[&raw_label];
    }
    drop(cat_remap);
    drop(labels);

    // 4. 厳密カテゴリ連続 Locality Ordering
    let mut cat_counts = vec![0_u32; category_count];
    for &cat in &categories {
        cat_counts[cat as usize] += 1;
    }
    let mut cat_offsets = Vec::with_capacity(category_count + 1);
    let mut acc_off = 0_u32;
    for &c in &cat_counts {
        cat_offsets.push(acc_off);
        acc_off += c;
    }
    cat_offsets.push(acc_off);
    drop(cat_counts);

    let mut cat_write_pos = cat_offsets[..category_count].to_vec();
    let mut cat_nodes = vec![0_u32; n];
    for (u, &cat) in categories.iter().enumerate() {
        let pos = cat_write_pos[cat as usize] as usize;
        cat_nodes[pos] = u as u32;
        cat_write_pos[cat as usize] += 1;
    }
    drop(cat_write_pos);

    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut binary_categories: Vec<BinaryCategory> = Vec::with_capacity(category_count);

    for cat in 0..category_count {
        let node_start = order.len() as u32;
        let s = cat_offsets[cat] as usize;
        let e = cat_offsets[cat + 1] as usize;
        let members = &mut cat_nodes[s..e];
        if members.len() > 1 {
            members.sort_by(|&a, &b| {
                let deg_a: u64 = adj_slice(a as usize)
                    .iter()
                    .map(|ed| u64::from(ed.weight))
                    .sum();
                let deg_b: u64 = adj_slice(b as usize)
                    .iter()
                    .map(|ed| u64::from(ed.weight))
                    .sum();
                deg_b.cmp(&deg_a).then_with(|| a.cmp(&b))
            });
        }
        let cat_u32 = cat as u32;
        for &seed in members.iter() {
            if visited[seed as usize] {
                continue;
            }
            let mut current = seed as usize;
            loop {
                visited[current] = true;
                order.push(current as u32);
                let next = adj_slice(current)
                    .iter()
                    .find(|ed| {
                        !visited[ed.target as usize] && categories[ed.target as usize] == cat_u32
                    })
                    .map(|ed| ed.target as usize);
                match next {
                    Some(n_idx) => current = n_idx,
                    None => break,
                }
            }
        }
        let node_end = order.len() as u32;
        let (name_offset, name_len) = cat_name_spans[cat];
        binary_categories.push(BinaryCategory {
            category_id: cat_u32,
            major_id: cat_major_ids[cat],
            node_start,
            node_end,
            name_offset,
            name_len,
        });
    }
    drop(cat_offsets);
    drop(cat_nodes);
    drop(cat_major_ids);
    drop(cat_name_spans);
    drop(visited);

    let mut old_to_new = vec![0_u32; n];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        old_to_new[old_idx as usize] = new_idx as u32;
    }

    eprintln!(
        "[loope-compile] Pass 5/5 (LOOPEB04): streaming adjacent [Key | Value] {dim}D f32 vectors & {category_count} centroids..."
    );

    // 5. 隣接 [Key | Value] ベクトル & カテゴリ重心（Key 平均）をチャンク並列で書き出し
    let temp_vec_path = make_temp_path(out_path, "v4vectors");
    let temp_cat_vec_path = make_temp_path(out_path, "v4catvectors");
    let mut lex_band_pairs: Vec<(u64, u32)> = if build_lex_entry {
        Vec::with_capacity(n.saturating_mul(crate::lexicon::LEX_SIMHASH_BANDS))
    } else {
        Vec::new()
    };
    let vec_res = (|| -> io::Result<()> {
        let mut vec_writer = BufWriter::with_capacity(1024 * 1024, File::create(&temp_vec_path)?);
        let mut cat_vec_writer =
            BufWriter::with_capacity(256 * 1024, File::create(&temp_cat_vec_path)?);
        let mut cur_cat_idx = 0_usize;
        let mut cur_node_pos = 0_u32;
        let mut cat_acc = vec![0.0_f64; dim];
        const STREAM_BATCH: usize = 16_384;

        for batch in order.chunks(STREAM_BATCH) {
            let sub_chunk = batch.len().div_ceil(threads).max(1);
            let mut batch_vecs: Vec<Vec<(Vec<f32>, Vec<f32>, Vec<u64>)>> =
                Vec::with_capacity(threads);

            thread::scope(|scope| {
                let mut handles = Vec::new();
                let staged_ref = &staged;
                let hashes_ref = &feat_hashes;
                let weights_ref = &feat_weights_q;
                let roles_ref = &staged_roles;
                let df_ref = &df_table;
                let adj_starts_ref = &adj_starts;
                let adj_lens_ref = &adj_lens;
                let adj_edges_ref = &adj_edges;

                for sub in batch.chunks(sub_chunk) {
                    handles.push(scope.spawn(move || {
                        let mut out_vecs = Vec::with_capacity(sub.len());
                        let mut key_map: HashMap<u64, f64> = HashMap::with_capacity(64);
                        let mut val_map: HashMap<u64, f64> = HashMap::with_capacity(64);
                        let mut key_buf: Vec<(u64, f64)> = Vec::with_capacity(64);
                        let mut val_buf: Vec<(u64, f64)> = Vec::with_capacity(64);

                        for &old_u in sub {
                            key_map.clear();
                            val_map.clear();
                            let u = old_u as usize;
                            let node = staged_ref[u];
                            let f_start = node.feat_start as usize;
                            let f_ent_end = f_start + usize::from(node.entity_len);
                            let f_end = f_start + usize::from(node.feat_len);

                            for pos in f_start..f_end {
                                let h = hashes_ref[pos];
                                if (h & TAG_MASK) == TAG_INTENT {
                                    *val_map.entry(h).or_default() +=
                                        unpack_weight_u16(weights_ref[pos]) * 1.2;
                                    continue;
                                }
                                let base_h = from_head_feature_hash(h);
                                let df = df_ref[(base_h as usize) & DF_TABLE_MASK];
                                if pos >= f_ent_end && n > 20 && df > max_text_df {
                                    continue;
                                }
                                let idf =
                                    ((doc_count_f + 1.0) / (f64::from(df) + 1.0)).ln().max(0.2);
                                if pos < f_ent_end {
                                    if (h & TAG_MASK) == TAG_ENTITY {
                                        let ew = unpack_weight_u16(weights_ref[pos]) * idf * 0.25;
                                        *key_map.entry(h).or_default() += ew;
                                        *val_map.entry(h).or_default() += ew;
                                    }
                                } else if is_head_feature_hash(h) {
                                    let idf_w = idf * idf.sqrt();
                                    let kind_scale = match h & TAG_MASK {
                                        TAG_HEAD_TERM => 1.0,
                                        TAG_HEAD_SYN => 0.45,
                                        TAG_HEAD_BIGRAM => 0.20,
                                        TAG_HEAD_SHINGLE => 0.30,
                                        TAG_HEAD_HIRA_TERM => 0.15,
                                        _ => 0.5,
                                    };
                                    *key_map.entry(base_h).or_default() +=
                                        unpack_weight_u16(weights_ref[pos]) * idf_w * kind_scale;
                                } else {
                                    let kind_scale = match h & TAG_MASK {
                                        TAG_TERM => 1.0,
                                        TAG_BIGRAM => 0.25,
                                        TAG_SHINGLE => 0.30,
                                        TAG_HIRA_TERM => 0.15,
                                        _ => 0.5,
                                    };
                                    *val_map.entry(base_h).or_default() +=
                                        unpack_weight_u16(weights_ref[pos]) * idf * kind_scale;
                                }
                            }

                            // 概念ノードのみ近傍平滑化（対話ノードは他質問汚染を防止）
                            let e_start = adj_starts_ref[u] as usize;
                            let e_end = e_start + usize::from(adj_lens_ref[u]);
                            let smooth = hyperparams.neighbor_smooth_scale;
                            if smooth > 0.0 && node.kind != NodeKind::Dialogue {
                                for edge in adj_edges_ref[e_start..e_end].iter().take(4) {
                                    let scale = smooth * (f64::from(edge.weight) / 65_535.0);
                                    let nbr = staged_ref[edge.target as usize];
                                    let ns = nbr.feat_start as usize;
                                    let ne = (ns + usize::from(nbr.feat_len)).min(ns + 8);
                                    for pos in ns..ne {
                                        let h = hashes_ref[pos];
                                        if (h & TAG_MASK) == TAG_LINK || (h & TAG_MASK) == TAG_INTENT
                                        {
                                            continue;
                                        }
                                        let base_h = from_head_feature_hash(h);
                                        let df = df_ref[(base_h as usize) & DF_TABLE_MASK];
                                        let idf = ((doc_count_f + 1.0) / (f64::from(df) + 1.0))
                                            .ln()
                                            .max(0.2);
                                        if is_head_feature_hash(h) {
                                            *key_map.entry(base_h).or_default() +=
                                                unpack_weight_u16(weights_ref[pos]) * idf * scale;
                                        } else {
                                            *val_map.entry(base_h).or_default() +=
                                                unpack_weight_u16(weights_ref[pos]) * idf * scale;
                                        }
                                    }
                                }
                            }

                            key_buf.clear();
                            key_buf.extend(key_map.iter().map(|(&h, &w)| (h, w)));
                            key_buf.sort_unstable_by_key(|&(h, _)| h);
                            val_buf.clear();
                            val_buf.extend(val_map.iter().map(|(&h, &w)| (h, w)));
                            val_buf.sort_unstable_by_key(|&(h, _)| h);

                            let (mut v_key, mut v_val) = if build_semantic_coord {
                                let rs = node.role_start as usize;
                                let re = (rs + usize::from(node.role_len)).min(roles_ref.len());
                                let vk = compute_three_layer_f32_vector(
                                    &key_buf,
                                    &roles_ref[rs..re],
                                    dim,
                                );
                                // Value は第 2 層（見出し HDC 構造座標）を空にし、Key 補助混合時の構造汚染を防ぐ
                                let vv = compute_three_layer_f32_vector(&val_buf, &[], dim);
                                (vk, vv)
                            } else {
                                (
                                    compute_f32_vector(&key_buf, dim),
                                    compute_f32_vector(&val_buf, dim),
                                )
                            };

                            // Key に本文を控えめ（body_vec_weight）に混ぜた補助成分、Value には Key を 0.35 補助合成
                            let bw = learn_opt.body_vec_weight as f32;
                            let pure_key = v_key.clone();
                            if bw > 0.0 && !val_buf.is_empty() {
                                for (vk, vv) in v_key.iter_mut().zip(v_val.iter()) {
                                    *vk += bw * *vv;
                                }
                                normalize_f32(&mut v_key);
                            }
                            if !key_buf.is_empty() {
                                for (vv, &vk) in v_val.iter_mut().zip(pure_key.iter()) {
                                    *vv += 0.35 * vk;
                                }
                                normalize_f32(&mut v_val);
                            }
                            let bands = if build_lex_entry
                                && let Some(lex) = global_lex
                                && !key_buf.is_empty()
                            {
                                let (lex_sub, lex_cov) = lex.lex_subvector(&key_buf);
                                if lex_cov >= 0.15 {
                                    crate::lexicon::simhash_bands(&lex_sub)
                                } else {
                                    Vec::new()
                                }
                            } else {
                                Vec::new()
                            };
                            out_vecs.push((v_key, v_val, bands));
                        }
                        out_vecs
                    }));
                }
                for handle in handles {
                    batch_vecs.push(handle.join().expect("v4 vector worker panicked"));
                }
            });

            for sub_vecs in batch_vecs {
                for (v_key, v_val, bands) in sub_vecs {
                    for bh in bands {
                        lex_band_pairs.push((bh, cur_node_pos));
                    }
                    for (d, &val) in v_key.iter().enumerate() {
                        vec_writer.write_all(&val.to_le_bytes())?;
                        cat_acc[d] += f64::from(val);
                    }
                    for &val in &v_val {
                        vec_writer.write_all(&val.to_le_bytes())?;
                    }
                    cur_node_pos += 1;
                    while cur_cat_idx < binary_categories.len()
                        && cur_node_pos >= binary_categories[cur_cat_idx].node_end
                    {
                        let mut cvec: Vec<f32> = cat_acc.iter().map(|&v| v as f32).collect();
                        normalize_f32(&mut cvec);
                        for val in cvec {
                            cat_vec_writer.write_all(&val.to_le_bytes())?;
                        }
                        cat_acc.fill(0.0);
                        cur_cat_idx += 1;
                    }
                }
            }
        }
        while cur_cat_idx < binary_categories.len() {
            let mut cvec: Vec<f32> = cat_acc.iter().map(|&v| v as f32).collect();
            normalize_f32(&mut cvec);
            for val in cvec {
                cat_vec_writer.write_all(&val.to_le_bytes())?;
            }
            cat_acc.fill(0.0);
            cur_cat_idx += 1;
        }
        vec_writer.flush()?;
        cat_vec_writer.flush()?;
        Ok(())
    })();
    if let Err(err) = vec_res {
        let _ = fs::remove_file(&temp_vec_path);
        let _ = fs::remove_file(&temp_cat_vec_path);
        return Err(err);
    }

    drop(feat_hashes);
    drop(feat_weights_q);
    drop(staged_roles);
    drop(df_table);

    // 6. ノード・エッジ・事前計算 DI を新ノード順へ再配置
    let mut nodes = Vec::with_capacity(n);
    let mut flat_edges = Vec::with_capacity(adj_edges.len());
    let has_di = !staged_di.is_empty();
    let mut di_offsets: Vec<u32> = if has_di {
        Vec::with_capacity(n + 1)
    } else {
        Vec::new()
    };
    let mut di_entries: Vec<EmbeddedDiEntry> = if has_di {
        Vec::with_capacity(staged_di.len())
    } else {
        Vec::new()
    };

    for &old_u in &order {
        let u = old_u as usize;
        let st = staged[u];
        let e_start = adj_starts[u] as usize;
        let e_len = usize::from(adj_lens[u]);
        let edge_start = flat_edges.len() as u32;
        for edge in &adj_edges[e_start..e_start + e_len] {
            flat_edges.push(BinaryEdge {
                target: old_to_new[edge.target as usize],
                weight: edge.weight,
                kind: edge.kind,
            });
        }
        if has_di {
            di_offsets.push(di_entries.len() as u32);
            let ds = st.di_start as usize;
            let de = ds + usize::from(st.di_len);
            di_entries.extend_from_slice(&staged_di[ds..de]);
        }
        nodes.push(BinaryNode {
            external_id: st.external_id,
            category: categories[u],
            kind: st.kind,
            edge_len: e_len.min(u8::MAX as usize) as u8,
            energy_milli: st.energy_milli,
            edge_start,
            payload_len: st.payload_len,
            payload_offset: st.payload_offset,
        });
    }
    if has_di {
        di_offsets.push(di_entries.len() as u32);
    }
    drop(staged);
    drop(staged_di);
    drop(adj_starts);
    drop(adj_lens);
    drop(adj_edges);
    drop(categories);
    drop(order);

    // 7. 重み付きポスティングを新 NodeId 昇順へ変換＆ cf 算出
    for p in &mut postings {
        p.node_id = old_to_new[p.node_id as usize];
    }
    drop(old_to_new);
    for bucket in &mut buckets {
        let s = bucket.start as usize;
        let e = s + usize::from(bucket.len);
        postings[s..e].sort_unstable_by_key(|p| p.node_id);
        let mut distinct_cats = 0_u32;
        let mut prev_cat = u32::MAX;
        for p in &postings[s..e] {
            let c = nodes[p.node_id as usize].category;
            if c != prev_cat {
                distinct_cats += 1;
                prev_cat = c;
            }
        }
        let sample_len = (e - s) as u64;
        let cf_est = if sample_len > 0 && u64::from(bucket.df) > sample_len {
            ((u64::from(distinct_cats) * u64::from(bucket.df)) / sample_len)
                .clamp(u64::from(distinct_cats), category_count.max(1) as u64)
        } else {
            u64::from(distinct_cats.max(1))
        };
        bucket.cf = cf_est.clamp(1, u64::from(u16::MAX)) as u16;
    }

    // 7b. 語彙地図 SimHash バンド（TAG_LEX_BAND=13）を既存バケット表へ決定論的にマージ
    let has_lex_entry = build_lex_entry && !lex_band_pairs.is_empty();
    if has_lex_entry {
        lex_band_pairs.sort_unstable();
        let band_cap = max_postings.max(1024).min(u16::MAX as usize);
        let mut bi = 0_usize;
        while bi < lex_band_pairs.len() {
            let bh = lex_band_pairs[bi].0;
            let grp_start = bi;
            while bi < lex_band_pairs.len() && lex_band_pairs[bi].0 == bh {
                bi += 1;
            }
            let start = postings.len() as u32;
            let mut distinct_df = 0_u32;
            let mut distinct_cats = 0_u32;
            let mut prev_nid = u32::MAX;
            let mut prev_cat = u32::MAX;
            let mut taken = 0_usize;
            for &(_, nid) in &lex_band_pairs[grp_start..bi] {
                if nid == prev_nid {
                    continue;
                }
                prev_nid = nid;
                distinct_df = distinct_df.saturating_add(1);
                if taken < band_cap {
                    postings.push(WeightedPosting::from_weight(
                        nid,
                        PostingField::HeadSyn,
                        1.0,
                    ));
                    taken += 1;
                    let c = nodes[nid as usize].category;
                    if c != prev_cat {
                        distinct_cats += 1;
                        prev_cat = c;
                    }
                }
            }
            if taken > 0 {
                buckets.push(IndexBucket {
                    feature_hash: bh,
                    df: distinct_df,
                    start,
                    len: taken as u16,
                    cf: distinct_cats.clamp(1, u32::from(u16::MAX)) as u16,
                });
            }
        }
        buckets.sort_unstable_by_key(|b| b.feature_hash);
    }
    drop(lex_band_pairs);

    let mut feature_flags = FLAG_HEAD_SPLIT
        | FLAG_QKV_DUAL_VEC
        | FLAG_WEIGHTED_POSTING
        | FLAG_COMPACT_PAYLOAD;
    if learn_opt.stem {
        feature_flags |= FLAG_STEM_V1;
    }
    if learn_opt.expand {
        feature_flags |= FLAG_SYN_EXPAND;
    }
    if has_di {
        feature_flags |= FLAG_EMBEDDED_DI;
    }
    if has_lex_entry {
        feature_flags |= FLAG_LEXICON_ENTRY;
    }
    if build_semantic_coord {
        feature_flags |= FLAG_SEMANTIC_COORD;
    }

    let write_res = write_loopeb04_files(
        out_path,
        dim,
        feature_flags,
        &nodes,
        &temp_vec_path,
        &flat_edges,
        &buckets,
        &postings,
        payload_path,
        &binary_categories,
        major_count,
        &temp_cat_vec_path,
        &cat_names_pool,
        &di_offsets,
        &di_entries,
        encode_node,
        encode_edge,
        encode_bucket,
        encode_category,
    );
    let _ = fs::remove_file(&temp_vec_path);
    let _ = fs::remove_file(&temp_cat_vec_path);
    write_res?;

    Ok(CompileReport {
        format: "LOOPEB04".to_string(),
        dimensions: dim,
        nodes: nodes.len(),
        skipped_disambiguation,
        edges: flat_edges.len(),
        categories: category_count,
        major_categories: major_count,
        index_buckets: buckets.len(),
        payload_bytes,
    })
}

fn pack_weight_u16(weight: f32) -> u16 {
    let clamped = if weight.is_finite() {
        weight.clamp(0.0, 20.0)
    } else {
        0.0
    };
    ((clamped / 20.0) * f32::from(u16::MAX)).round() as u16
}

fn unpack_weight_u16(packed: u16) -> f64 {
    (f64::from(packed) / f64::from(u16::MAX)) * 20.0
}

/// 重み付き特徴群から非量子化の `D` 次元 L2 正規化 `f32` ベクトルを算出する。
pub fn compute_f32_vector(weighted_features: &[(u64, f64)], dimensions: usize) -> Vec<f32> {
    if dimensions == 0 {
        return Vec::new();
    }
    if let Some(lex) = crate::lexicon::global() {
        return lex.vector(weighted_features, dimensions, hashed_f32_vector);
    }
    hashed_f32_vector(weighted_features, dimensions)
}

/// 3 層幾何学ベクトル `[第1層: 文脈語彙地図 | 第2層: HDC 役割バインド | 第3層: 厳密表層ハッシュ]` を算出する。
pub fn compute_three_layer_f32_vector(
    weighted_features: &[(u64, f64)],
    role_bindings: &[crate::semantic_coord::RoleBinding],
    dimensions: usize,
) -> Vec<f32> {
    if dimensions == 0 {
        return Vec::new();
    }
    crate::semantic_coord::build_three_layer_vector(
        weighted_features,
        role_bindings,
        dimensions,
        crate::lexicon::global(),
        hashed_f32_vector,
    )
}

/// 従来の方式: 特徴ハッシュを各次元へ ± で振り分けた単語袋。
fn hashed_f32_vector(weighted_features: &[(u64, f64)], dimensions: usize) -> Vec<f32> {
    if dimensions == 0 {
        return Vec::new();
    }
    let mut acc = vec![0.0_f64; dimensions];
    for &(hash, weight) in weighted_features {
        if !weight.is_finite() || weight == 0.0 {
            continue;
        }
        let mixed = splitmix64(hash);
        let bucket = (mixed as usize) % dimensions;
        if (mixed >> 63) == 0 {
            acc[bucket] += weight;
        } else {
            acc[bucket] -= weight;
        }
    }
    let mut out: Vec<f32> = acc.into_iter().map(|v| v as f32).collect();
    normalize_f32(&mut out);
    out
}

fn extract_weighted_text_features(head: &str, body: &str) -> Vec<(u64, f64)> {
    extract_weighted_text_features_with_hyperparams(head, body, &CompileHyperparams::default())
}

/// 見出し（質問・タイトル）と本文（回答）を別タグ（`TAG_HEAD_*` vs `TAG_*`）に分離抽出する。
///
/// - 見出し特徴は `TAG_HEAD_*` へ登録し、BM25 風の長さ正規化で重み飽和（20.0上限）を防ぐ
/// - `expand` 有効時は見出し語の高精度同義語を控えめな重みで `TAG_HEAD_TERM` に焼き込む（推論時辞書ゼロ）
/// - 本文特徴は見出しに含まれない語のみ通常の `TAG_*` へ登録し、見出し索引の汚染を防ぐ
fn extract_split_head_body_features(
    head: &str,
    body: &str,
    learn_opt: &crate::learn_opt::LearningOptConfig,
    syn_expander: Option<&crate::learn_opt::SynonymExpander>,
) -> Vec<(u64, f64)> {
    let mut weights = BTreeMap::<u64, f64>::new();
    let mut head_base_hashes = HashSet::<u64>::new();

    let head_feats = extract_text_features_opt(head, learn_opt.stem);
    let head_term_count = head_feats
        .iter()
        .filter(|(h, _)| (h & TAG_MASK) == TAG_TERM)
        .count()
        .max(1);
    let head_len_norm = 1.0 / (0.65 + 0.35 * (head_term_count as f64 / 8.0));

    for (hash, tf) in head_feats {
        head_base_hashes.insert(hash);
        if let Some(head_hash) = to_head_feature_hash(hash) {
            let w = (1.0 + (tf as f64).ln()) * feature_tag_scale(hash) * head_len_norm * 4.0;
            *weights.entry(head_hash).or_default() += w;
        }
    }

    if learn_opt.expand
        && let Some(expander) = syn_expander
    {
        let syn_w = learn_opt.syn_weight * head_len_norm * 4.0;
        for syn in expander.expand_head_terms(head, learn_opt.syn_max_per_node) {
            for (sh, _) in extract_text_features_opt(&syn, learn_opt.stem) {
                if (sh & TAG_MASK) == TAG_TERM && !head_base_hashes.contains(&sh) {
                    if let Some(syn_sh) = to_syn_feature_hash(sh) {
                        weights
                            .entry(syn_sh)
                            .and_modify(|w| *w = (*w).max(syn_w))
                            .or_insert(syn_w);
                    }
                }
            }
        }
    }

    let body_feats = extract_text_features_opt(body, learn_opt.stem);
    let body_term_count = body_feats
        .iter()
        .filter(|(h, _)| (h & TAG_MASK) == TAG_TERM)
        .count()
        .max(1);
    let body_len_norm = 1.0 / (0.50 + 0.50 * (body_term_count as f64 / 60.0));
    for (hash, tf) in body_feats {
        if head_base_hashes.contains(&hash) {
            continue;
        }
        let w = (1.0 + (tf as f64).ln()) * feature_tag_scale(hash) * body_len_norm * 2.0;
        *weights.entry(hash).or_default() += w;
    }
    weights.into_iter().collect()
}

fn extract_weighted_text_features_opt(
    head: &str,
    body: &str,
    hp: &CompileHyperparams,
    learn_opt: &crate::learn_opt::LearningOptConfig,
    syn_expander: Option<&crate::learn_opt::SynonymExpander>,
) -> Vec<(u64, f64)> {
    let mut weights = BTreeMap::<u64, f64>::new();
    let head_feats = extract_text_features_opt(head, learn_opt.stem);
    let head_term_count = head_feats
        .iter()
        .filter(|(h, _)| (h & TAG_MASK) == TAG_TERM)
        .count()
        .max(1);
    let len_scale = 1.0 / (1.0 + hp.title_len_decay * (head_term_count.saturating_sub(1) as f64));
    for (hash, tf) in head_feats {
        let boost = match hash & TAG_MASK {
            TAG_TERM => hp.title_term_boost * len_scale,
            TAG_BIGRAM => hp.title_bigram_boost * len_scale,
            TAG_HIRA_TERM => (hp.title_shingle_boost * 0.45) * len_scale,
            _ => hp.title_shingle_boost * len_scale,
        };
        let w = (1.0 + (tf as f64).ln()) * boost;
        *weights.entry(hash).or_default() += w;
    }
    if learn_opt.expand
        && let Some(expander) = syn_expander
    {
        let syn_w = hp.title_term_boost * len_scale * learn_opt.syn_weight;
        for syn in expander.expand_head_terms(head, learn_opt.syn_max_per_node) {
            for (sh, _) in extract_text_features_opt(&syn, learn_opt.stem) {
                if (sh & TAG_MASK) == TAG_TERM {
                    weights.entry(sh).or_insert(syn_w);
                }
            }
        }
    }
    for (hash, tf) in extract_text_features_opt(body, learn_opt.stem) {
        let w = (1.0 + (tf as f64).ln()) * feature_tag_scale(hash);
        *weights.entry(hash).or_default() += w;
    }
    weights.into_iter().collect()
}

fn extract_weighted_text_features_with_hyperparams(
    head: &str,
    body: &str,
    hp: &CompileHyperparams,
) -> Vec<(u64, f64)> {
    let mut weights = BTreeMap::<u64, f64>::new();
    let head_feats = extract_text_features(head);
    let head_term_count = head_feats
        .iter()
        .filter(|(h, _)| (h & TAG_MASK) == TAG_TERM)
        .count()
        .max(1);
    // 短い完全タイトル（「富士山」「Mount Fuji」「Android」）が長い派生タイトルより
    // 必ず高重みになるようタイトル語数で減衰する
    let len_scale = 1.0 / (1.0 + hp.title_len_decay * (head_term_count.saturating_sub(1) as f64));

    for (hash, tf) in head_feats {
        let boost = match hash & TAG_MASK {
            TAG_TERM => hp.title_term_boost * len_scale,
            TAG_BIGRAM => hp.title_bigram_boost * len_scale,
            TAG_HIRA_TERM => (hp.title_shingle_boost * 0.45) * len_scale,
            _ => hp.title_shingle_boost * len_scale,
        };
        let w = (1.0 + (tf as f64).ln()) * boost;
        *weights.entry(hash).or_default() += w;
    }
    for (hash, tf) in extract_text_features(body) {
        let w = (1.0 + (tf as f64).ln()) * feature_tag_scale(hash);
        *weights.entry(hash).or_default() += w;
    }
    weights.into_iter().collect()
}

/// タイトル・プロンプトの完全一致検索用に小文字・空白正規化キーを作る。
pub fn normalize_title_key(text: &str) -> String {
    let trimmed = text
        .trim()
        .trim_end_matches(['?', '？', '!', '！', '.', '。', ',', '、']);
    let mut out = String::with_capacity(trimmed.len());
    let mut last_space = false;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            if !last_space && !out.is_empty() {
                out.push(' ');
                last_space = true;
            }
        } else {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
            last_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// クエリからタイトル／フレーズ完全一致用の `(TAG_LINK hash, クエリ占有率 0.0..=1.0)` 列を生成する。
pub fn extract_title_link_hashes(text: &str) -> Vec<(u64, f64)> {
    let mut hashes = BTreeMap::<u64, f64>::new();
    let full = normalize_title_key(text);
    let full_chars = full.chars().count().max(1) as f64;
    if !full.is_empty() {
        let h = tagged_hash(TAG_LINK, full.as_bytes());
        hashes.insert(h, 1.0);
    }
    let mut insert_probe = |key: &str| {
        let trimmed = key.trim();
        let c_len = trimmed.chars().count();
        if c_len < 2 || is_english_function_word(trimmed) {
            return;
        }
        let ratio = (c_len as f64 / full_chars).clamp(0.05, 1.0);
        let h = tagged_hash(TAG_LINK, trimmed.as_bytes());
        hashes
            .entry(h)
            .and_modify(|r| *r = (*r).max(ratio))
            .or_insert(ratio);
    };

    // 空白区切りスパン（1語・2語）と文字種ラン（漢字/カタカナ語等）を占有率付きでプローブ
    let words: Vec<&str> = full.split_whitespace().collect();
    for &w in &words {
        insert_probe(w);
    }
    for win in words.windows(2) {
        if !(is_english_function_word(win[0]) && is_english_function_word(win[1])) {
            let phrase = format!("{} {}", win[0], win[1]);
            insert_probe(&phrase);
        }
    }

    let mut run = String::new();
    let mut prev_script: Option<u8> = None;
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            let sc = char_script_class(ch);
            if prev_script.is_some_and(|p| p != sc) {
                // 文中のひらがな助詞・語尾（「えてください」「について」等）はタイトルプローブにしない
                if prev_script != Some(1) && run.chars().count() >= 2 {
                    insert_probe(&run);
                }
                run.clear();
            }
            prev_script = Some(sc);
            for lower in ch.to_lowercase() {
                run.push(lower);
            }
        } else {
            if prev_script != Some(1) && run.chars().count() >= 2 {
                insert_probe(&run);
            }
            run.clear();
            prev_script = None;
        }
    }
    if prev_script != Some(1) && run.chars().count() >= 2 {
        insert_probe(&run);
    }

    hashes.into_iter().collect()
}

fn is_english_function_word(word: &str) -> bool {
    matches!(
        word,
        "the"
            | "and"
            | "for"
            | "are"
            | "but"
            | "not"
            | "you"
            | "all"
            | "can"
            | "her"
            | "was"
            | "one"
            | "our"
            | "out"
            | "has"
            | "had"
            | "his"
            | "how"
            | "who"
            | "why"
            | "what"
            | "when"
            | "where"
            | "which"
            | "will"
            | "with"
            | "from"
            | "that"
            | "this"
            | "they"
            | "them"
            | "then"
            | "than"
            | "there"
            | "their"
            | "these"
            | "those"
            | "have"
            | "been"
            | "were"
            | "does"
            | "did"
            | "doing"
            | "into"
            | "about"
            | "over"
            | "such"
            | "should"
            | "would"
            | "could"
            | "some"
            | "more"
            | "most"
            | "very"
            | "just"
            | "also"
            | "tell"
            | "know"
            | "like"
            | "make"
            | "get"
            | "use"
            | "is"
            | "it"
            | "in"
            | "on"
            | "to"
            | "of"
            | "at"
            | "by"
            | "an"
            | "as"
            | "be"
            | "do"
            | "if"
            | "me"
            | "my"
            | "no"
            | "or"
            | "so"
            | "up"
            | "us"
            | "we"
    )
}

/// 任意の UTF-8 テキストから特徴ハッシュと出現回数を取り出す。
/// - ASCII 英数字語: 単語本体（`TAG_TERM`）＋隣接2語バイグラム（`TAG_BIGRAM`）
/// - 漢字: 1文字名詞（「菌」「月」「酒」等）も含めて `TAG_TERM`＋2-3文字シャングル
/// - カタカナ: 2文字以上 `TAG_TERM`＋2-3文字シャングル
/// - ひらがな: 助詞・語尾ノイズ爆発を防ぐためシャングルは生成せず語単位 `TAG_HIRA_TERM` のみ
pub fn extract_text_features(text: &str) -> Vec<(u64, usize)> {
    extract_text_features_opt(text, false)
}

/// テキストから特徴ハッシュ列を抽出する（`use_stem` 有効時は英語軽量語幹化とカタカナ長音正規化を補助特徴として追加）。
pub fn extract_text_features_opt(text: &str, use_stem: bool) -> Vec<(u64, usize)> {
    let mut counts = BTreeMap::<u64, usize>::new();
    let mut run: Vec<char> = Vec::new();
    let mut prev_ascii_word: Option<String> = None;

    let flush_run = |run: &mut Vec<char>,
                     script: Option<u8>,
                     counts: &mut BTreeMap<u64, usize>,
                     prev_ascii_word: &mut Option<String>| {
        if run.is_empty() {
            return;
        }
        let len = run.len();
        let sc = script.unwrap_or(0);
        match sc {
            0 => {
                // ASCII 英数字語（英語機能語はひらがな助詞と同様に TAG_HIRA_TERM で低重み化）
                if len >= 2 {
                    let s: String = run.iter().collect();
                    let is_func = is_english_function_word(&s)
                        || (use_stem && crate::learn_opt::is_extended_english_stopword(&s));
                    if is_func {
                        let h = tagged_hash(TAG_HIRA_TERM, s.as_bytes());
                        *counts.entry(h).or_default() += 1;
                        *prev_ascii_word = None;
                    } else {
                        // use_stem 有効時は単一の正規化語幹に統一（二重計上・非対称未知ペナルティを防止）
                        let canonical = if use_stem {
                            crate::learn_opt::stem_english_word(&s).unwrap_or(s)
                        } else {
                            s
                        };
                        let h = tagged_hash(TAG_TERM, canonical.as_bytes());
                        *counts.entry(h).or_default() += 1;
                        if let Some(prev) = prev_ascii_word.as_deref() {
                            let bigram = format!("{prev} {canonical}");
                            let bh = tagged_hash(TAG_BIGRAM, bigram.as_bytes());
                            *counts.entry(bh).or_default() += 1;
                        }
                        *prev_ascii_word = Some(canonical);
                    }
                } else {
                    *prev_ascii_word = None;
                }
            }
            1 => {
                // ひらがな: シャングルは生成せず語単位のみ（文法語尾による誤ヒット・希釈を防止）
                *prev_ascii_word = None;
                if len >= 2 {
                    let s: String = run.iter().collect();
                    let h = tagged_hash(TAG_HIRA_TERM, s.as_bytes());
                    *counts.entry(h).or_default() += 1;
                }
            }
            3 => {
                // 漢字: 1文字名詞（「菌」「月」「酒」等）も TAG_TERM として保持
                *prev_ascii_word = None;
                let s: String = run.iter().collect();
                let h = tagged_hash(TAG_TERM, s.as_bytes());
                *counts.entry(h).or_default() += 1;
                for win in run.windows(2) {
                    let ws: String = win.iter().collect();
                    let wh = tagged_hash(TAG_SHINGLE, ws.as_bytes());
                    *counts.entry(wh).or_default() += 1;
                }
                for win in run.windows(3) {
                    let ws: String = win.iter().collect();
                    let wh = tagged_hash_salted(TAG_SHINGLE, ws.as_bytes(), 0x9E37_79B9_7F4A_7C15);
                    *counts.entry(wh).or_default() += 1;
                }
            }
            _ => {
                // カタカナ・その他非ASCII語
                *prev_ascii_word = None;
                if len >= 2 {
                    let s: String = run.iter().collect();
                    let canonical = if use_stem && sc == 2 {
                        crate::learn_opt::normalize_katakana_long_vowel(&s).unwrap_or(s)
                    } else {
                        s
                    };
                    let h = tagged_hash(TAG_TERM, canonical.as_bytes());
                    *counts.entry(h).or_default() += 1;
                }
                for win in run.windows(2) {
                    let ws: String = win.iter().collect();
                    let wh = tagged_hash(TAG_SHINGLE, ws.as_bytes());
                    *counts.entry(wh).or_default() += 1;
                }
                for win in run.windows(3) {
                    let ws: String = win.iter().collect();
                    let wh = tagged_hash_salted(TAG_SHINGLE, ws.as_bytes(), 0x9E37_79B9_7F4A_7C15);
                    *counts.entry(wh).or_default() += 1;
                }
            }
        }
        run.clear();
    };

    let mut current_script: Option<u8> = None;
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            let script = char_script_class(ch);
            if current_script.is_some_and(|prev| prev != script) {
                flush_run(&mut run, current_script, &mut counts, &mut prev_ascii_word);
            }
            current_script = Some(script);
            for lower in ch.to_lowercase() {
                run.push(lower);
            }
        } else {
            flush_run(&mut run, current_script, &mut counts, &mut prev_ascii_word);
            current_script = None;
            if !ch.is_whitespace() && ch != '-' && ch != '\'' {
                prev_ascii_word = None;
            }
        }
    }
    flush_run(&mut run, current_script, &mut counts, &mut prev_ascii_word);

    counts.into_iter().collect()
}

fn char_script_class(ch: char) -> u8 {
    let cp = ch as u32;
    if ch.is_ascii_alphanumeric() {
        0
    } else if (0x3040..=0x309F).contains(&cp) {
        1 // Hiragana
    } else if (0x30A0..=0x30FF).contains(&cp) || (0xFF66..=0xFF9F).contains(&cp) {
        2 // Katakana
    } else if (0x4E00..=0x9FFF).contains(&cp) || (0x3400..=0x4DBF).contains(&cp) {
        3 // CJK Unified Ideographs
    } else {
        4
    }
}

/// 記号・疑問/感嘆・文字密度から 0..=10_000 の表現強度を推定する。
pub fn estimate_structural_energy(text: &str) -> u16 {
    let mut score: i32 = 2_500;
    let exclamations = text.matches(['!', '！']).count() as i32;
    let questions = text.matches(['?', '？']).count() as i32;
    let waves = text.matches(['~', '～', '〜', '♪']).count() as i32;
    score += exclamations * 2_800 + waves * 1_200 + questions * 400;
    let chars = text.chars().count();
    if chars > 180 {
        score -= 800;
    }
    score.clamp(0, 10_000) as u16
}

fn stage_source_auto(
    path: &Path,
    limit: Option<usize>,
    stager: &mut StreamStager,
) -> io::Result<()> {
    let mut file = File::open(path)?;
    let mut probe = [0_u8; 8];
    let n = file.read(&mut probe)?;
    if n == 8 && &probe == LOOPEF01_MAGIC {
        return stage_loopef01(path, limit, stager);
    }
    if path.extension().and_then(|e| e.to_str()) == Some("jsqnl") {
        return stage_jsqnl_parallel(path, limit, stager);
    }
    let bytes = fs::read(path)?;
    let root: Value = serde_json::from_slice(&bytes)?;
    let max_feats = stager.max_kept_features;
    let mut items = Vec::new();
    match root.get("format").and_then(Value::as_str) {
        Some("loope-article-vectors-v1") => read_article_json(&root, limit, &mut items)?,
        Some("loope-dialogues-v1") => read_dialogue_json(&root, limit, &mut items)?,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported source format in {}: {other:?}", path.display()),
            ));
        }
    }
    for item in items {
        if stager.skip_disambiguation && is_disambiguation_article(&item.title, "", &item.body) {
            stager.skipped_disambiguation += 1;
            continue;
        }
        if let Some(prep) = prepare_source_item_with_profile(
            item,
            max_feats,
            None,
            &stager.profile,
            &stager.learn_opt,
            stager.syn_expander.as_ref(),
        )? {
            stager.push_prepared(prep)?;
        } else {
            stager.skipped_disambiguation += 1;
        }
    }
    Ok(())
}

/// コーパス全体から偏りなく代表サンプルを決定論的リザーバーサンプリングで抽出する。
///
/// 教師あり校正（1+3 周回）の Phase 1 で、全件ではなく代表サンプルのみを
/// 教師モデルに見せて概念ルール・ストップ語・初期評価クエリを設計するために使用する。
pub fn sample_representative_items(
    inputs: &[&Path],
    sample_size: usize,
    skip_disambiguation: bool,
) -> io::Result<Vec<SourceItem>> {
    if sample_size == 0 || inputs.is_empty() {
        return Ok(Vec::new());
    }
    let scan_cap = (sample_size.saturating_mul(300)).clamp(10_000, 60_000);
    let per_source = scan_cap.div_ceil(inputs.len()).max(1);
    let mut pool = Vec::new();
    for &path in inputs {
        let before = pool.len();
        collect_source_items_limited(
            path,
            Some(before + per_source),
            skip_disambiguation,
            &mut pool,
        )?;
    }
    if pool.len() <= sample_size {
        return Ok(pool);
    }

    // コーパス全体に均等分散するよう決定的ストライド抽出＋決定的ジッタで代表を選択
    let mut selected = Vec::with_capacity(sample_size);
    let total = pool.len();
    let step = total as f64 / sample_size as f64;
    let mut taken = vec![false; total];
    let mut rng = 0x517C_C1B7_2722_0A95_u64;
    for i in 0..sample_size {
        rng = splitmix64(rng ^ (i as u64));
        let base = ((i as f64) * step) as usize;
        let span = (step.floor() as usize).max(1);
        let mut idx = (base + (rng as usize % span)).min(total - 1);
        while taken[idx] {
            idx = (idx + 1) % total;
        }
        taken[idx] = true;
    }
    for (idx, item) in pool.into_iter().enumerate() {
        if taken[idx] {
            selected.push(item);
        }
    }
    Ok(selected)
}

/// 教師ありアノテーション工程向けに、任意の対応入力から `SourceItem` を最大 `limit` 件抽出する。
pub fn collect_source_items_limited(
    path: &Path,
    limit: Option<usize>,
    skip_disambiguation: bool,
    out: &mut Vec<SourceItem>,
) -> io::Result<()> {
    let mut file = File::open(path)?;
    let mut probe = [0_u8; 8];
    let n = file.read(&mut probe)?;
    if n == 8 && &probe == LOOPEF01_MAGIC {
        let file = File::open(path)?;
        let mut reader = BufReader::with_capacity(1024 * 1024, file);
        let mut magic = [0_u8; 8];
        reader.read_exact(&mut magic)?;
        let mut rec_hdr = [0_u8; 5];
        let mut skip_vec = [0_u8; 1024];
        let mut seq = 0_u64;
        let mut seen = HashSet::<u64>::new();
        while limit.is_none_or(|m| out.len() < m) {
            if reader.read_exact(&mut rec_hdr).is_err() {
                break;
            }
            let json_len = u32::from_le_bytes(rec_hdr[0..4].try_into().unwrap()) as usize;
            if json_len == 0 || json_len > 16 * 1024 * 1024 {
                break;
            }
            if reader.read_exact(&mut skip_vec).is_err() {
                break;
            }
            let mut json_buf = vec![0_u8; json_len];
            if reader.read_exact(&mut json_buf).is_err() {
                break;
            }
            seq += 1;
            let Ok(row) = serde_json::from_slice::<FastLoopef01Row>(&json_buf) else {
                continue;
            };
            if let Some(data) = &row.data
                && skip_disambiguation
                && is_disambiguation_article(
                    data.name.as_deref().unwrap_or(""),
                    data.description.as_deref().unwrap_or(""),
                    data.summary.as_deref().unwrap_or(""),
                )
            {
                continue;
            }
            if let Some(item) = fast_loopef01_to_item(&row, seq) {
                let h = fnv1a_bytes(format!("{}\0{}", item.title, item.body).as_bytes());
                if seen.insert(h) {
                    out.push(item);
                }
            }
        }
        return Ok(());
    }

    if path.extension().and_then(|e| e.to_str()) == Some("jsqnl") {
        let file = File::open(path)?;
        let reader = BufReader::with_capacity(1024 * 1024, file);
        let mut seq = 0_u64;
        let mut seen = HashSet::<u64>::new();
        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!("{}: line {}: {e}", path.display(), line_idx + 1),
                )
            })?;
            if limit.is_some_and(|m| out.len() >= m) {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("--") || !trimmed.starts_with('{') {
                continue;
            }
            seq += 1;
            let Ok(row) = serde_json::from_str::<FastJsqnlRow>(trimmed) else {
                continue;
            };
            if let Some((item, _emotion_override, _quality)) =
                fast_row_to_structured_item(&row, seq)
            {
                if skip_disambiguation && is_disambiguation_article(&item.title, "", &item.body) {
                    continue;
                }
                let h = fnv1a_bytes(format!("{}\0{}", item.title, item.body).as_bytes());
                if seen.insert(h) {
                    out.push(item);
                }
                continue;
            }
            if skip_disambiguation && is_disambiguation_fast_row(&row) {
                continue;
            }
            if let Some(item) = fast_row_to_article(&row, seq) {
                let h = fnv1a_bytes(format!("{}\0{}", item.title, item.body).as_bytes());
                if seen.insert(h) {
                    out.push(item);
                }
                continue;
            }
            if let Some(payload) = row.payload
                && let Some(chosen) = payload.chosen
            {
                let id_str = row
                    .id
                    .as_ref()
                    .and_then(Value::as_str)
                    .unwrap_or("jsqnl-dialogue");
                let mut turns = Vec::new();
                extract_human_assistant_turns(id_str, &chosen, &mut turns);
                for item in turns {
                    if limit.is_some_and(|m| out.len() >= m) {
                        break;
                    }
                    let h = fnv1a_bytes(format!("{}\0{}", item.title, item.body).as_bytes());
                    if seen.insert(h) {
                        out.push(item);
                    }
                }
            }
        }
        return Ok(());
    }

    let bytes = fs::read(path)?;
    let root: Value = serde_json::from_slice(&bytes)?;
    let mut raw_items = Vec::new();
    match root.get("format").and_then(Value::as_str) {
        Some("loope-article-vectors-v1") => read_article_json(&root, limit, &mut raw_items)?,
        Some("loope-dialogues-v1") => read_dialogue_json(&root, limit, &mut raw_items)?,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported source format in {}: {other:?}", path.display()),
            ));
        }
    }
    let mut seen = HashSet::<u64>::new();
    for item in raw_items {
        if limit.is_some_and(|m| out.len() >= m) {
            break;
        }
        if skip_disambiguation && is_disambiguation_article(&item.title, "", &item.body) {
            continue;
        }
        let h = fnv1a_bytes(format!("{}\0{}", item.title, item.body).as_bytes());
        if seen.insert(h) {
            out.push(item);
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct FastJsqnlRow {
    #[serde(default)]
    supervised_v1: bool,
    external_id: Option<u64>,
    kind: Option<NodeKind>,
    title: Option<String>,
    prompt: Option<String>,
    body: Option<String>,
    entity_keys: Option<Vec<String>>,
    link_keys: Option<Vec<String>>,
    sequence_group: Option<String>,
    category: Option<String>,
    supervised_category: Option<String>,
    concepts: Option<Vec<String>>,
    emotion_milli: Option<u16>,
    quality: Option<u8>,
    archive_row: Option<u64>,
    id: Option<Value>,
    name: Option<String>,
    description: Option<String>,
    #[serde(rename = "abstract")]
    summary: Option<String>,
    main_entity: Option<EntityRef>,
    additional_entities: Option<Vec<EntityRef>>,
    payload: Option<DialoguePayloadRef>,
}

#[derive(Deserialize)]
struct EntityRef {
    identifier: Option<String>,
}

#[derive(Deserialize)]
struct DialoguePayloadRef {
    chosen: Option<String>,
}

fn fast_row_to_structured_item(
    row: &FastJsqnlRow,
    seq_id: u64,
) -> Option<(SourceItem, Option<u16>, Option<u8>)> {
    if !(row.supervised_v1 || ((row.title.is_some() || row.prompt.is_some()) && row.body.is_some())) {
        return None;
    }
    let mut entity_keys = row.entity_keys.clone().unwrap_or_default();
    if let Some(cat) = row
        .category
        .as_deref()
        .or(row.supervised_category.as_deref())
        && !cat.trim().is_empty()
    {
        entity_keys.push(format!("cat:{}", cat.trim()));
    }
    let mut link_keys = row.link_keys.clone().unwrap_or_default();
    if let Some(concepts) = &row.concepts {
        for c in concepts {
            let ct = c.trim();
            if !ct.is_empty() {
                entity_keys.push(format!("sup_concept:{ct}"));
                link_keys.push(ct.to_string());
            }
        }
    }
    let item = SourceItem {
        external_id: row.external_id.unwrap_or(seq_id),
        kind: row.kind.unwrap_or(NodeKind::Concept),
        title: row.title.clone().unwrap_or_default(),
        body: row.body.clone().unwrap_or_default(),
        prompt: row.prompt.clone().unwrap_or_default(),
        entity_keys,
        link_keys,
        sequence_group: row.sequence_group.clone(),
    };
    Some((item, row.emotion_milli, row.quality))
}

fn stage_jsqnl_parallel(
    path: &Path,
    limit: Option<usize>,
    stager: &mut StreamStager,
) -> io::Result<()> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);
    let max_feats = stager.max_kept_features;
    let skip_disambig = stager.skip_disambiguation;
    let min_quality = stager.min_quality;
    let threads = thread::available_parallelism()
        .map(|p| p.get().clamp(1, 12))
        .unwrap_or(4);
    const BATCH_LINES: usize = 4096;

    let mut staged_count = 0_usize;
    let mut line_buf = String::new();
    let mut batch: Vec<(u64, String)> = Vec::with_capacity(BATCH_LINES);
    let mut line_no = 0_u64;

    loop {
        batch.clear();
        while batch.len() < BATCH_LINES {
            if let Some(max) = limit
                && staged_count + batch.len() >= max
            {
                break;
            }
            line_buf.clear();
            let read_bytes = reader.read_line(&mut line_buf)?;
            if read_bytes == 0 {
                break;
            }
            let trimmed = line_buf.trim();
            if trimmed.is_empty() || trimmed.starts_with("--") || !trimmed.starts_with('{') {
                continue;
            }
            line_no += 1;
            batch.push((line_no, trimmed.to_string()));
        }
        if batch.is_empty() {
            break;
        }

        let chunk_size = batch.len().div_ceil(threads).max(1);
        let mut prepared_batch: Vec<PreparedItem> = Vec::with_capacity(batch.len());
        let mut batch_skipped = 0_usize;

        thread::scope(|scope| {
            let mut handles = Vec::new();
            let profile_ref = &stager.profile;
            let learn_opt_ref = &stager.learn_opt;
            let syn_ref = stager.syn_expander.as_ref();
            for chunk in batch.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    let mut local_skipped = 0_usize;
                    for (seq_id, line) in chunk {
                        let Ok(row) = serde_json::from_str::<FastJsqnlRow>(line) else {
                            continue;
                        };
                        if let Some((item, emotion_override, quality)) =
                            fast_row_to_structured_item(&row, *seq_id)
                        {
                            if row.supervised_v1 && quality.unwrap_or(3) < min_quality {
                                local_skipped += 1;
                                continue;
                            }
                            match prepare_source_item_with_profile(
                                item,
                                max_feats,
                                emotion_override,
                                profile_ref,
                                learn_opt_ref,
                                syn_ref,
                            ) {
                                Ok(Some(prep)) => local.push(prep),
                                Ok(None) => local_skipped += 1,
                                Err(_) => {}
                            }
                            continue;
                        }
                        if skip_disambig && is_disambiguation_fast_row(&row) {
                            local_skipped += 1;
                            continue;
                        }
                        if let Some(item) = fast_row_to_article(&row, *seq_id) {
                            match prepare_source_item_with_profile(
                                item,
                                max_feats,
                                None,
                                profile_ref,
                                learn_opt_ref,
                                syn_ref,
                            ) {
                                Ok(Some(prep)) => local.push(prep),
                                Ok(None) => local_skipped += 1,
                                Err(_) => {}
                            }
                            continue;
                        }
                        if let Some(payload) = row.payload
                            && let Some(chosen) = payload.chosen
                        {
                            let id_str = row
                                .id
                                .as_ref()
                                .and_then(Value::as_str)
                                .unwrap_or("jsqnl-dialogue");
                            let mut turns = Vec::new();
                            extract_human_assistant_turns(id_str, &chosen, &mut turns);
                            for item in turns {
                                match prepare_source_item_with_profile(
                                    item,
                                    max_feats,
                                    None,
                                    profile_ref,
                                    learn_opt_ref,
                                    syn_ref,
                                ) {
                                    Ok(Some(prep)) => local.push(prep),
                                    Ok(None) => local_skipped += 1,
                                    Err(_) => {}
                                }
                            }
                        }
                    }
                    (local, local_skipped)
                }));
            }
            for handle in handles {
                let (local, skipped) = handle.join().expect("jsqnl parse worker panicked");
                prepared_batch.extend(local);
                batch_skipped += skipped;
            }
        });
        stager.skipped_disambiguation += batch_skipped;

        for prep in prepared_batch {
            if let Some(max) = limit
                && staged_count >= max
            {
                break;
            }
            stager.push_prepared(prep)?;
            staged_count += 1;
            if staged_count.is_multiple_of(100_000) {
                eprintln!(
                    "[loope-compile] Pass 1/5: staged {} records from {}...",
                    staged_count,
                    path.display()
                );
            }
        }

        if let Some(max) = limit
            && staged_count >= max
        {
            break;
        }
    }

    eprintln!(
        "[loope-compile] Pass 1/5 done: staged {} records (skipped {} disambiguation) from {}",
        staged_count,
        stager.skipped_disambiguation,
        path.display()
    );
    Ok(())
}

/// Wikimedia 系の曖昧さ回避ページを判定して除外する。
pub fn is_disambiguation_article(name: &str, desc: &str, summary: &str) -> bool {
    let lower_name = name.to_lowercase();
    let lower_desc = desc.to_lowercase();
    let lower_summary = summary.to_lowercase();

    if name.contains("(曖昧さ回避)")
        || name.contains("（曖昧さ回避）")
        || lower_name.contains("(disambiguation)")
    {
        return true;
    }
    if desc.contains("曖昧さ回避")
        || lower_desc.contains("disambiguation")
        || lower_desc.contains("topics referred to by the same term")
        || lower_desc.contains("begriffsklärungsseite")
        || lower_desc.contains("page d'homonymie")
        || desc.contains("消歧义")
        || desc.contains("동음이의어")
    {
        return true;
    }
    if summary.contains("曖昧さ回避")
        || lower_summary.ends_with("may refer to:")
        || lower_summary.contains("may also refer to:")
    {
        return true;
    }
    false
}

fn is_disambiguation_fast_row(row: &FastJsqnlRow) -> bool {
    is_disambiguation_article(
        row.name.as_deref().unwrap_or(""),
        row.description.as_deref().unwrap_or(""),
        row.summary.as_deref().unwrap_or(""),
    )
}

fn fast_row_to_article(row: &FastJsqnlRow, fallback_id: u64) -> Option<SourceItem> {
    let name = row.name.as_deref().unwrap_or("").trim();
    let desc = row.description.as_deref().unwrap_or("").trim();
    let summary = row.summary.as_deref().unwrap_or("").trim();
    if name.is_empty() && summary.is_empty() {
        return None;
    }
    let body = match (desc.is_empty(), summary.is_empty()) {
        (false, false) => format!("{desc} — {summary}"),
        (false, true) => desc.to_string(),
        (true, false) => summary.to_string(),
        (true, true) => name.to_string(),
    };
    let mut entity_keys = Vec::new();
    if let Some(cat) = row
        .category
        .as_deref()
        .or(row.supervised_category.as_deref())
        && !cat.trim().is_empty()
    {
        entity_keys.push(format!("cat:{}", cat.trim()));
    }
    if let Some(me) = &row.main_entity
        && let Some(id) = &me.identifier
        && !id.is_empty()
    {
        entity_keys.push(id.clone());
    }
    if let Some(add) = &row.additional_entities {
        for ent in add.iter().take(16) {
            if let Some(id) = &ent.identifier
                && !id.is_empty()
            {
                entity_keys.push(id.clone());
            }
        }
    }
    let mut link_keys = Vec::new();
    if !name.is_empty() {
        link_keys.push(name.to_string());
    }
    Some(SourceItem {
        external_id: row.archive_row.unwrap_or(fallback_id),
        kind: NodeKind::Concept,
        title: name.to_string(),
        body,
        prompt: String::new(),
        entity_keys,
        link_keys,
        sequence_group: None,
    })
}

#[derive(Deserialize)]
struct FastLoopef01Row {
    id: Option<u64>,
    data: Option<FastArticleData>,
    relations: Option<FastRelations>,
}

#[derive(Deserialize)]
struct FastArticleData {
    name: Option<String>,
    description: Option<String>,
    #[serde(rename = "abstract")]
    summary: Option<String>,
}

#[derive(Deserialize)]
struct FastRelations {
    main_entity: Option<EntityRef>,
    additional_entities: Option<Vec<EntityRef>>,
}

fn fast_loopef01_to_item(row: &FastLoopef01Row, fallback_id: u64) -> Option<SourceItem> {
    let data = row.data.as_ref()?;
    let name = data.name.as_deref().unwrap_or("").trim();
    let desc = data.description.as_deref().unwrap_or("").trim();
    let summary = data.summary.as_deref().unwrap_or("").trim();
    if name.is_empty() && summary.is_empty() {
        return None;
    }
    let body = match (desc.is_empty(), summary.is_empty()) {
        (false, false) => format!("{desc} — {summary}"),
        (false, true) => desc.to_string(),
        (true, false) => summary.to_string(),
        (true, true) => name.to_string(),
    };
    let mut entity_keys = Vec::new();
    if let Some(rel) = &row.relations {
        if let Some(me) = &rel.main_entity
            && let Some(id) = &me.identifier
            && !id.is_empty()
        {
            entity_keys.push(id.clone());
        }
        if let Some(add) = &rel.additional_entities {
            for ent in add.iter().take(16) {
                if let Some(id) = &ent.identifier
                    && !id.is_empty()
                {
                    entity_keys.push(id.clone());
                }
            }
        }
    }
    let mut link_keys = Vec::new();
    if !name.is_empty() {
        link_keys.push(name.to_string());
    }
    Some(SourceItem {
        external_id: row.id.unwrap_or(fallback_id),
        kind: NodeKind::Concept,
        title: name.to_string(),
        body,
        prompt: String::new(),
        entity_keys,
        link_keys,
        sequence_group: None,
    })
}

fn stage_loopef01(path: &Path, limit: Option<usize>, stager: &mut StreamStager) -> io::Result<()> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);
    let mut magic = [0_u8; 8];
    reader.read_exact(&mut magic)?;
    if &magic != LOOPEF01_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected LOOPEF01 header",
        ));
    }

    let max_feats = stager.max_kept_features;
    let skip_disambig = stager.skip_disambiguation;
    let threads = thread::available_parallelism()
        .map(|p| p.get().clamp(1, 12))
        .unwrap_or(4);
    const BATCH_RECS: usize = 4096;

    let mut staged_count = 0_usize;
    let mut seq_no = 0_u64;
    let mut rec_hdr = [0_u8; 5];
    let mut skip_vec = [0_u8; 1024];
    let mut batch: Vec<(u64, Vec<u8>)> = Vec::with_capacity(BATCH_RECS);

    loop {
        batch.clear();
        while batch.len() < BATCH_RECS {
            if let Some(max) = limit
                && staged_count + batch.len() >= max
            {
                break;
            }
            match reader.read_exact(&mut rec_hdr) {
                Ok(()) => {}
                Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(err) => return Err(err),
            }
            let json_len = u32::from_le_bytes(rec_hdr[0..4].try_into().unwrap()) as usize;
            if json_len == 0 || json_len > 16 * 1024 * 1024 {
                break;
            }
            if reader.read_exact(&mut skip_vec).is_err() {
                break;
            }
            let mut json_buf = vec![0_u8; json_len];
            if reader.read_exact(&mut json_buf).is_err() {
                break;
            }
            seq_no += 1;
            batch.push((seq_no, json_buf));
        }
        if batch.is_empty() {
            break;
        }

        let chunk_size = batch.len().div_ceil(threads).max(1);
        let mut prepared_batch: Vec<PreparedItem> = Vec::with_capacity(batch.len());
        let mut batch_skipped = 0_usize;

        thread::scope(|scope| {
            let mut handles = Vec::new();
            let profile_ref = &stager.profile;
            let learn_opt_ref = &stager.learn_opt;
            let syn_ref = stager.syn_expander.as_ref();
            for chunk in batch.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    let mut local_skipped = 0_usize;
                    for (seq_id, json_buf) in chunk {
                        let Ok(row) = serde_json::from_slice::<FastLoopef01Row>(json_buf) else {
                            continue;
                        };
                        if let Some(data) = &row.data
                            && skip_disambig
                            && is_disambiguation_article(
                                data.name.as_deref().unwrap_or(""),
                                data.description.as_deref().unwrap_or(""),
                                data.summary.as_deref().unwrap_or(""),
                            )
                        {
                            local_skipped += 1;
                            continue;
                        }
                        if let Some(item) = fast_loopef01_to_item(&row, *seq_id) {
                            match prepare_source_item_with_profile(
                                item,
                                max_feats,
                                None,
                                profile_ref,
                                learn_opt_ref,
                                syn_ref,
                            ) {
                                Ok(Some(prep)) => local.push(prep),
                                Ok(None) => local_skipped += 1,
                                Err(_) => {}
                            }
                        }
                    }
                    (local, local_skipped)
                }));
            }
            for handle in handles {
                let (local, skipped) = handle.join().expect("loopef01 parse worker panicked");
                prepared_batch.extend(local);
                batch_skipped += skipped;
            }
        });
        stager.skipped_disambiguation += batch_skipped;

        for prep in prepared_batch {
            if let Some(max) = limit
                && staged_count >= max
            {
                break;
            }
            stager.push_prepared(prep)?;
            staged_count += 1;
            if staged_count.is_multiple_of(500_000) {
                eprintln!(
                    "[loope-compile] Pass 1/5: staged {} LOOPEF01 records from {}...",
                    staged_count,
                    path.display()
                );
            }
        }
        if let Some(max) = limit
            && staged_count >= max
        {
            break;
        }
    }

    eprintln!(
        "[loope-compile] Pass 1/5 done: staged {} records (skipped {} disambiguation) from {}",
        staged_count,
        stager.skipped_disambiguation,
        path.display()
    );
    Ok(())
}

fn read_article_json(
    root: &Value,
    limit: Option<usize>,
    out: &mut Vec<SourceItem>,
) -> io::Result<()> {
    let Some(records) = root.get("records").and_then(Value::as_array) else {
        return Ok(());
    };
    let mut count = 0_usize;
    for entry in records {
        if let Some(max) = limit
            && count >= max
        {
            break;
        }
        let Some(pair) = entry.as_array() else {
            continue;
        };
        if pair.len() != 2 {
            continue;
        }
        let id = pair[0].as_u64().unwrap_or(count as u64);
        if let Some(item) = parse_article_value(&pair[1], id) {
            out.push(item);
            count += 1;
        }
    }
    Ok(())
}

fn read_dialogue_json(
    root: &Value,
    limit: Option<usize>,
    out: &mut Vec<SourceItem>,
) -> io::Result<()> {
    let Some(records) = root.get("records").and_then(Value::as_array) else {
        return Ok(());
    };
    let mut count = 0_usize;
    for entry in records {
        if let Some(max) = limit
            && count >= max
        {
            break;
        }
        let Some(pair) = entry.as_array() else {
            continue;
        };
        if pair.len() != 2 {
            continue;
        }
        let id_str = pair[0].as_str().unwrap_or("dlg");
        let Some(messages) = pair[1]
            .get("data")
            .and_then(|d| d.get("messages"))
            .and_then(Value::as_array)
        else {
            continue;
        };
        for (turn_idx, win) in messages.windows(2).enumerate() {
            if let Some(max) = limit
                && count >= max
            {
                break;
            }
            let r0 = win[0].get("role").and_then(Value::as_str).unwrap_or("");
            let r1 = win[1].get("role").and_then(Value::as_str).unwrap_or("");
            if r0 != "user" || r1 != "assistant" {
                continue;
            }
            let prompt = win[0]
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let response = win[1]
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if prompt.is_empty() || response.is_empty() {
                continue;
            }
            out.push(SourceItem {
                external_id: fnv1a_bytes(format!("{id_str}:{turn_idx}").as_bytes()),
                kind: NodeKind::Dialogue,
                title: truncate_chars(prompt, 80),
                body: response.to_string(),
                prompt: prompt.to_string(),
                entity_keys: Vec::new(),
                link_keys: Vec::new(),
                sequence_group: Some(id_str.to_string()),
            });
            count += 1;
            if turn_idx >= 3 {
                break;
            }
        }
    }
    Ok(())
}

fn extract_human_assistant_turns(id_str: &str, chosen: &str, out: &mut Vec<SourceItem>) {
    // 2ターン目以降の追質問（「They don't have to be funny.」「All right, so how do we start?」等）は
    // 前ターン文脈なしでは意味が破綻するため、自己完結した先頭ターン（Turn 0）のみを知識化する。
    let mut current_prompt = String::new();
    for block in chosen.split("\n\n") {
        let trimmed = block.trim();
        if let Some(rest) = trimmed.strip_prefix("Human:") {
            current_prompt = rest.trim().to_string();
        } else if let Some(rest) = trimmed.strip_prefix("Assistant:") {
            let reply = rest.trim();
            if !current_prompt.is_empty() && !reply.is_empty() {
                out.push(SourceItem {
                    external_id: fnv1a_bytes(format!("{id_str}:0").as_bytes()),
                    kind: NodeKind::Dialogue,
                    title: truncate_chars(&current_prompt, 80),
                    body: reply.to_string(),
                    prompt: current_prompt.clone(),
                    entity_keys: Vec::new(),
                    link_keys: Vec::new(),
                    sequence_group: Some(id_str.to_string()),
                });
                break;
            }
        }
    }
}

fn parse_article_value(val: &Value, fallback_id: u64) -> Option<SourceItem> {
    let data = val.get("data").unwrap_or(val);
    let name = data
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let desc = data
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let summary = data
        .get("abstract")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if name.is_empty() && summary.is_empty() {
        return None;
    }
    let body = match (desc.is_empty(), summary.is_empty()) {
        (false, false) => format!("{desc} — {summary}"),
        (false, true) => desc.to_string(),
        (true, false) => summary.to_string(),
        (true, true) => name.to_string(),
    };
    let mut entity_keys = Vec::new();
    if let Some(rel) = val.get("relations") {
        collect_entity_identifiers(rel.get("main_entity"), &mut entity_keys);
        collect_entity_identifiers(rel.get("additional_entities"), &mut entity_keys);
    }
    let id = val.get("id").and_then(Value::as_u64).unwrap_or(fallback_id);

    Some(SourceItem {
        external_id: id,
        kind: NodeKind::Concept,
        title: name.to_string(),
        body,
        prompt: String::new(),
        entity_keys,
        link_keys: Vec::new(),
        sequence_group: None,
    })
}

fn collect_entity_identifiers(val: Option<&Value>, out: &mut Vec<String>) {
    let Some(v) = val else {
        return;
    };
    match v {
        Value::Object(map) => {
            if let Some(id) = map.get("identifier").and_then(Value::as_str)
                && !id.is_empty()
            {
                out.push(id.to_string());
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_entity_identifiers(Some(item), out);
            }
        }
        _ => {}
    }
}

fn flatten_index(map: &BTreeMap<u64, (u32, Vec<u32>)>) -> (Vec<IndexBucket>, Vec<u32>) {
    let mut buckets = Vec::with_capacity(map.len());
    let mut postings = Vec::new();
    for (&feature_hash, (df, list)) in map {
        let start = postings.len() as u32;
        let len = list.len().min(u16::MAX as usize) as u16;
        postings.extend_from_slice(&list[..usize::from(len)]);
        buckets.push(IndexBucket {
            feature_hash,
            df: *df,
            start,
            len,
            cf: 1,
        });
    }
    (buckets, postings)
}

fn make_temp_path(out_path: &Path, tag: &str) -> PathBuf {
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
    let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    out_path.with_extension(format!("loope.{tag}.{}.{serial}.tmp", std::process::id()))
}

fn read_and_parse_header(file: &mut File) -> io::Result<ParsedHeader> {
    let file_len = file.metadata()?.len();
    let mut header = [0_u8; HEADER_SIZE_V2];
    file.read_exact(&mut header)?;
    let is_v4 = &header[0..8] == crate::format_v4::BINARY_MAGIC_V4;
    let is_v3 = &header[0..8] == BINARY_MAGIC;
    let is_v2 = &header[0..8] == BINARY_MAGIC_V2;
    if !is_v4 && !is_v3 && !is_v2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid LOOPEB02/LOOPEB03/LOOPEB04 magic header",
        ));
    }
    let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
    if (is_v4 && version != crate::format_v4::BINARY_VERSION_V4)
        || (is_v3 && version != BINARY_VERSION)
        || (is_v2 && version != BINARY_VERSION_V2)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported binary version {version}"),
        ));
    }
    let dimensions = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
    if dimensions == 0 || dimensions > MAX_DIMENSIONS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid dimensions {dimensions} in LOOPE header"),
        ));
    }

    let (
        category_count,
        major_count,
        categories_offset,
        category_vectors_offset,
        category_names_offset,
        feature_flags,
        extractor_version,
        di_entry_count,
        di_offsets_offset,
        di_entries_offset,
        build_fingerprint,
    ) = if is_v4 {
        let mut ext = [0_u8; crate::format_v4::HEADER_SIZE_V4 - HEADER_SIZE_V2];
        file.read_exact(&mut ext)?;
        let mut fp = [0_u8; 16];
        fp.copy_from_slice(&ext[64..80]);
        (
            u32::from_le_bytes(header[88..92].try_into().unwrap()) as usize,
            u32::from_le_bytes(header[92..96].try_into().unwrap()) as usize,
            u64::from_le_bytes(ext[0..8].try_into().unwrap()),
            u64::from_le_bytes(ext[8..16].try_into().unwrap()),
            u64::from_le_bytes(ext[16..24].try_into().unwrap()),
            u64::from_le_bytes(ext[24..32].try_into().unwrap()),
            u32::from_le_bytes(ext[32..36].try_into().unwrap()),
            u64::from_le_bytes(ext[40..48].try_into().unwrap()) as usize,
            u64::from_le_bytes(ext[48..56].try_into().unwrap()),
            u64::from_le_bytes(ext[56..64].try_into().unwrap()),
            fp,
        )
    } else if is_v3 {
        let mut ext = [0_u8; HEADER_SIZE - HEADER_SIZE_V2];
        file.read_exact(&mut ext)?;
        (
            u32::from_le_bytes(header[88..92].try_into().unwrap()) as usize,
            u32::from_le_bytes(header[92..96].try_into().unwrap()) as usize,
            u64::from_le_bytes(ext[0..8].try_into().unwrap()),
            u64::from_le_bytes(ext[8..16].try_into().unwrap()),
            u64::from_le_bytes(ext[16..24].try_into().unwrap()),
            0,
            0,
            0,
            0,
            0,
            [0_u8; 16],
        )
    } else {
        (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, [0_u8; 16])
    };

    let parsed = ParsedHeader {
        version,
        dimensions,
        node_count: u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize,
        bucket_count: u32::from_le_bytes(header[20..24].try_into().unwrap()) as usize,
        edge_count: u64::from_le_bytes(header[24..32].try_into().unwrap()) as usize,
        posting_count: u64::from_le_bytes(header[32..40].try_into().unwrap()) as usize,
        nodes_offset: u64::from_le_bytes(header[40..48].try_into().unwrap()),
        vectors_offset: u64::from_le_bytes(header[48..56].try_into().unwrap()),
        edges_offset: u64::from_le_bytes(header[56..64].try_into().unwrap()),
        buckets_offset: u64::from_le_bytes(header[64..72].try_into().unwrap()),
        postings_offset: u64::from_le_bytes(header[72..80].try_into().unwrap()),
        payloads_offset: u64::from_le_bytes(header[80..88].try_into().unwrap()),
        category_count,
        major_count,
        categories_offset,
        category_vectors_offset,
        category_names_offset,
        feature_flags,
        extractor_version,
        di_entry_count,
        di_offsets_offset,
        di_entries_offset,
        build_fingerprint,
    };

    let check_section = |offset: u64, count: u64, elem_bytes: u64, label: &str| -> io::Result<()> {
        let span = count.checked_mul(elem_bytes).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("corrupted {label} size overflow"),
            )
        })?;
        let end = offset.checked_add(span).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("corrupted {label} offset overflow"),
            )
        })?;
        if end > file_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("corrupted {label} section exceeds file size ({end} > {file_len})"),
            ));
        }
        Ok(())
    };

    let vec_elem = if (parsed.feature_flags & crate::format_v4::FLAG_QKV_DUAL_VEC) != 0 {
        (parsed.dimensions as u64) * 8
    } else {
        (parsed.dimensions as u64) * 4
    };
    let posting_elem = if (parsed.feature_flags & crate::format_v4::FLAG_WEIGHTED_POSTING) != 0 {
        crate::format_v4::WEIGHTED_POSTING_SIZE as u64
    } else {
        4
    };
    check_section(
        parsed.nodes_offset,
        parsed.node_count as u64,
        NODE_RECORD_SIZE as u64,
        "nodes",
    )?;
    check_section(
        parsed.vectors_offset,
        parsed.node_count as u64,
        vec_elem,
        "vectors",
    )?;
    check_section(
        parsed.edges_offset,
        parsed.edge_count as u64,
        EDGE_RECORD_SIZE as u64,
        "edges",
    )?;
    check_section(
        parsed.buckets_offset,
        parsed.bucket_count as u64,
        BUCKET_RECORD_SIZE as u64,
        "buckets",
    )?;
    check_section(
        parsed.postings_offset,
        parsed.posting_count as u64,
        posting_elem,
        "postings",
    )?;
    if parsed.payloads_offset > file_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corrupted payloads_offset exceeds file size",
        ));
    }
    if is_v3 || is_v4 {
        check_section(
            parsed.categories_offset,
            parsed.category_count as u64,
            CATEGORY_RECORD_SIZE as u64,
            "categories",
        )?;
        check_section(
            parsed.category_vectors_offset,
            parsed.category_count as u64,
            (parsed.dimensions as u64) * 4,
            "category_vectors",
        )?;
        if parsed.category_names_offset > file_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupted category_names_offset exceeds file size",
            ));
        }
    }
    if is_v4 && (parsed.feature_flags & crate::format_v4::FLAG_EMBEDDED_DI) != 0 {
        check_section(
            parsed.di_offsets_offset,
            (parsed.node_count as u64).saturating_add(1),
            4,
            "di_offsets",
        )?;
        check_section(
            parsed.di_entries_offset,
            parsed.di_entry_count as u64,
            crate::format_v4::DI_ENTRY_SIZE as u64,
            "di_entries",
        )?;
    }

    Ok(parsed)
}

#[allow(clippy::too_many_arguments)]
fn write_loopeb03_files(
    out_path: &Path,
    dimensions: usize,
    nodes: &[BinaryNode],
    vectors_file_path: &Path,
    edges: &[BinaryEdge],
    buckets: &[IndexBucket],
    postings: &[u32],
    payload_file_path: &Path,
    categories: &[BinaryCategory],
    major_count: usize,
    category_vectors_file_path: &Path,
    category_names_pool: &[u8],
) -> io::Result<()> {
    let nodes_offset = HEADER_SIZE as u64;
    let vectors_offset = nodes_offset + (nodes.len() * NODE_RECORD_SIZE) as u64;
    let edges_offset = vectors_offset + (nodes.len() as u64) * (dimensions as u64) * 4;
    let buckets_offset = edges_offset + (edges.len() * EDGE_RECORD_SIZE) as u64;
    let postings_offset = buckets_offset + (buckets.len() * BUCKET_RECORD_SIZE) as u64;
    let categories_offset = postings_offset + (postings.len() * 4) as u64;
    let category_vectors_offset =
        categories_offset + (categories.len() * CATEGORY_RECORD_SIZE) as u64;
    let category_names_offset =
        category_vectors_offset + (categories.len() as u64) * (dimensions as u64) * 4;
    let payloads_offset = category_names_offset + category_names_pool.len() as u64;

    let mut header = [0_u8; HEADER_SIZE];
    header[0..8].copy_from_slice(BINARY_MAGIC);
    header[8..12].copy_from_slice(&BINARY_VERSION.to_le_bytes());
    header[12..16].copy_from_slice(&(dimensions as u32).to_le_bytes());
    header[16..20].copy_from_slice(&(nodes.len() as u32).to_le_bytes());
    header[20..24].copy_from_slice(&(buckets.len() as u32).to_le_bytes());
    header[24..32].copy_from_slice(&(edges.len() as u64).to_le_bytes());
    header[32..40].copy_from_slice(&(postings.len() as u64).to_le_bytes());
    header[40..48].copy_from_slice(&nodes_offset.to_le_bytes());
    header[48..56].copy_from_slice(&vectors_offset.to_le_bytes());
    header[56..64].copy_from_slice(&edges_offset.to_le_bytes());
    header[64..72].copy_from_slice(&buckets_offset.to_le_bytes());
    header[72..80].copy_from_slice(&postings_offset.to_le_bytes());
    header[80..88].copy_from_slice(&payloads_offset.to_le_bytes());
    header[88..92].copy_from_slice(&(categories.len() as u32).to_le_bytes());
    header[92..96].copy_from_slice(&(major_count as u32).to_le_bytes());
    header[96..104].copy_from_slice(&categories_offset.to_le_bytes());
    header[104..112].copy_from_slice(&category_vectors_offset.to_le_bytes());
    header[112..120].copy_from_slice(&category_names_offset.to_le_bytes());

    let temp = make_temp_path(out_path, "out");
    let mut file = File::create_new(&temp)?;

    let write_res = (|| -> io::Result<()> {
        let mut writer = BufWriter::with_capacity(1024 * 1024, &mut file);
        writer.write_all(&header)?;
        for node in nodes {
            writer.write_all(&encode_node(node))?;
        }
        let mut vec_reader = BufReader::with_capacity(1024 * 1024, File::open(vectors_file_path)?);
        io::copy(&mut vec_reader, &mut writer)?;
        for edge in edges {
            writer.write_all(&encode_edge(edge))?;
        }
        for bucket in buckets {
            writer.write_all(&encode_bucket(bucket))?;
        }
        for &posting in postings {
            writer.write_all(&posting.to_le_bytes())?;
        }
        for cat in categories {
            writer.write_all(&encode_category(cat))?;
        }
        if !categories.is_empty() {
            let mut cat_vec_reader =
                BufReader::with_capacity(256 * 1024, File::open(category_vectors_file_path)?);
            io::copy(&mut cat_vec_reader, &mut writer)?;
        }
        if !category_names_pool.is_empty() {
            writer.write_all(category_names_pool)?;
        }
        let mut payload_reader =
            BufReader::with_capacity(1024 * 1024, File::open(payload_file_path)?);
        io::copy(&mut payload_reader, &mut writer)?;
        writer.flush()?;
        Ok(())
    })();

    let sync_res = write_res.and_then(|()| file.sync_all());
    drop(file);
    let final_res = sync_res.and_then(|()| fs::rename(&temp, out_path));
    if final_res.is_err() {
        let _ = fs::remove_file(temp);
    }
    final_res
}

fn encode_category(cat: &BinaryCategory) -> [u8; CATEGORY_RECORD_SIZE] {
    let mut out = [0_u8; CATEGORY_RECORD_SIZE];
    out[0..4].copy_from_slice(&cat.category_id.to_le_bytes());
    out[4..8].copy_from_slice(&cat.major_id.to_le_bytes());
    out[8..12].copy_from_slice(&cat.node_start.to_le_bytes());
    out[12..16].copy_from_slice(&cat.node_end.to_le_bytes());
    out[16..24].copy_from_slice(&cat.name_offset.to_le_bytes());
    out[24..28].copy_from_slice(&cat.name_len.to_le_bytes());
    out
}

fn decode_category(raw: &[u8]) -> BinaryCategory {
    BinaryCategory {
        category_id: u32::from_le_bytes(raw[0..4].try_into().unwrap()),
        major_id: u32::from_le_bytes(raw[4..8].try_into().unwrap()),
        node_start: u32::from_le_bytes(raw[8..12].try_into().unwrap()),
        node_end: u32::from_le_bytes(raw[12..16].try_into().unwrap()),
        name_offset: u64::from_le_bytes(raw[16..24].try_into().unwrap()),
        name_len: u32::from_le_bytes(raw[24..28].try_into().unwrap()),
    }
}

fn encode_node(node: &BinaryNode) -> [u8; NODE_RECORD_SIZE] {
    let mut out = [0_u8; NODE_RECORD_SIZE];
    out[0..8].copy_from_slice(&node.external_id.to_le_bytes());
    out[8..12].copy_from_slice(&node.category.to_le_bytes());
    out[12] = node.kind as u8;
    out[13] = node.edge_len;
    out[14..16].copy_from_slice(&node.energy_milli.to_le_bytes());
    out[16..20].copy_from_slice(&node.edge_start.to_le_bytes());
    out[20..24].copy_from_slice(&node.payload_len.to_le_bytes());
    out[24..32].copy_from_slice(&node.payload_offset.to_le_bytes());
    out
}

fn decode_node(raw: &[u8]) -> BinaryNode {
    BinaryNode {
        external_id: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
        category: u32::from_le_bytes(raw[8..12].try_into().unwrap()),
        kind: NodeKind::from_u8(raw[12]),
        edge_len: raw[13],
        energy_milli: u16::from_le_bytes(raw[14..16].try_into().unwrap()),
        edge_start: u32::from_le_bytes(raw[16..20].try_into().unwrap()),
        payload_len: u32::from_le_bytes(raw[20..24].try_into().unwrap()),
        payload_offset: u64::from_le_bytes(raw[24..32].try_into().unwrap()),
    }
}

fn encode_edge(edge: &BinaryEdge) -> [u8; EDGE_RECORD_SIZE] {
    let mut out = [0_u8; EDGE_RECORD_SIZE];
    out[0..4].copy_from_slice(&edge.target.to_le_bytes());
    out[4..6].copy_from_slice(&edge.weight.to_le_bytes());
    out[6] = edge.kind as u8;
    out[7] = 0;
    out
}

fn decode_edge(raw: &[u8]) -> BinaryEdge {
    BinaryEdge {
        target: u32::from_le_bytes(raw[0..4].try_into().unwrap()),
        weight: u16::from_le_bytes(raw[4..6].try_into().unwrap()),
        kind: EdgeKind::from_u8(raw[6]),
    }
}

fn encode_bucket(bucket: &IndexBucket) -> [u8; BUCKET_RECORD_SIZE] {
    let mut out = [0_u8; BUCKET_RECORD_SIZE];
    out[0..8].copy_from_slice(&bucket.feature_hash.to_le_bytes());
    out[8..12].copy_from_slice(&bucket.df.to_le_bytes());
    out[12..16].copy_from_slice(&bucket.start.to_le_bytes());
    out[16..18].copy_from_slice(&bucket.len.to_le_bytes());
    out[18..20].copy_from_slice(&bucket.cf.max(1).to_le_bytes());
    out
}

fn decode_bucket(raw: &[u8]) -> IndexBucket {
    IndexBucket {
        feature_hash: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
        df: u32::from_le_bytes(raw[8..12].try_into().unwrap()),
        start: u32::from_le_bytes(raw[12..16].try_into().unwrap()),
        len: u16::from_le_bytes(raw[16..18].try_into().unwrap()),
        cf: u16::from_le_bytes(raw[18..20].try_into().unwrap()).max(1),
    }
}

fn check_loope_extension(path: &Path) -> io::Result<()> {
    if path.extension().and_then(|e| e.to_str()) == Some(LOOPE_EXTENSION) {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        "expected a .loope file",
    ))
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325_u64, |state, &byte| {
        (state ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in text.chars().enumerate() {
        if idx >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}
