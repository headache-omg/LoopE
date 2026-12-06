//! LoopE 学習最適化（PreLearning コンパイラ最適化）の設定と決定論的ヘルパー。
//!
//! すべて環境変数でオプトインする設計とし、未設定時は既定の LoopE 動作を一切変えない。
//! 推論は純 Rust・非 Top-K・オンデマンド・外部辞書ゼロを維持し、辞書や展開は学習側だけで完結させる。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io;
use std::path::Path;

/// 学習最適化の有効フラグとハイパーパラメータ。
///
/// `LOOPE_LEARN_OPT` にカンマ区切りで指定する:
/// - `head-split` : 見出し（質問）と本文（回答）を別タグで分離記録し、重複連結・本文希釈を防ぐ
/// - `no-cap`     : Pass 1 の 24 特徴上限を撤廃し、Pass 2 の IDF 基準・飽和なし重み・拡張ポスティングで索引化
/// - `cat-merge`  : 明示シード無し自動カテゴリの過細分化を防止（小クラスタを決定論的に統合）
/// - `stem`       : 英語の軽量語幹化・カタカナ末尾長音正規化を補助特徴として追加（純 Rust・辞書ゼロ）
/// - `expand`     : 学習時のみ同義語辞書（`LOOPE_SYNONYM_LEXICON`）から見出し語を補助展開（推論時辞書ゼロ）
/// - `v2`         : `head-split,no-cap,cat-merge,stem` のプリセット
/// - `full`       : `head-split,no-cap,cat-merge,stem,expand` のプリセット
#[derive(Debug, Clone)]
pub struct LearningOptConfig {
    pub head_split: bool,
    pub no_cap: bool,
    pub cat_merge: bool,
    pub stem: bool,
    pub expand: bool,
    /// `LOOPEB04` 次世代形式（Q/K/V 隣接ベクトル・重み付き統合ポスティング・内蔵 DI・軽量ペイロード）を有効化。
    pub format_v4: bool,
    /// `head-split` 推論時、本文のみ一致の重み倍率（見出し一致 = 1.0）。
    pub body_query_weight: f64,
    /// `head-split` コンパイル時、ノードベクトルにおける本文特徴の重み倍率（見出し = 1.0）。
    pub body_vec_weight: f64,
    /// `head-split` コンパイル時、エッジ構築における本文特徴の重み倍率（見出し = 1.0）。
    pub body_edge_weight: f64,
    /// `no-cap` 時の最大ポスティング数（本文バケット）。見出しバケットはこの 2 倍まで許容。
    pub max_postings: usize,
    /// `no-cap` 時の見出し特徴の最大保持数（1ノードあたり）。
    pub max_head_features: usize,
    /// `no-cap` 時の本文特徴の最大保持数（1ノードあたり）。
    pub max_body_features: usize,
    /// `cat-merge` 時の自動カテゴリ最小目標ノード数。
    pub cat_min_size: usize,
    /// `expand` 時の同義語特徴重み倍率（コンパイル時ベクトル用、元見出し語 = 1.0）。
    pub syn_weight: f64,
    /// `expand` 推論時の `TAG_HEAD_SYN` ヒット重み倍率（元見出し一致 = 1.0）。
    pub syn_query_weight: f64,
    /// `expand` 時の 1 見出し語あたり最大展開同義語数。
    pub syn_max_per_term: usize,
    /// `expand` 時の 1 ノードあたり最大展開同義語総数。
    pub syn_max_per_node: usize,
    /// `expand` 用の `lex2concept.tsv` パス（任意）。
    pub syn_lexicon_path: Option<String>,
    /// `expand` 時の反対語ガード用空間パス（カンマ区切り、任意）。
    pub syn_polarity_paths: Option<String>,
}

impl Default for LearningOptConfig {
    fn default() -> Self {
        Self {
            head_split: false,
            no_cap: false,
            cat_merge: false,
            stem: false,
            expand: false,
            format_v4: false,
            body_query_weight: 0.20,
            body_vec_weight: 0.20,
            body_edge_weight: 0.15,
            max_postings: 256,
            max_head_features: 512,
            max_body_features: 192,
            cat_min_size: 48,
            syn_weight: 0.40,
            syn_query_weight: 0.60,
            syn_max_per_term: 6,
            syn_max_per_node: 32,
            syn_lexicon_path: None,
            syn_polarity_paths: None,
        }
    }
}

impl LearningOptConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("LOOPE_LEARN_OPT") {
            for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                match tok {
                    "head-split" | "head_split" => cfg.head_split = true,
                    "no-cap" | "no_cap" => cfg.no_cap = true,
                    "cat-merge" | "cat_merge" => cfg.cat_merge = true,
                    "stem" => cfg.stem = true,
                    "expand" => cfg.expand = true,
                    "v2" => {
                        cfg.head_split = true;
                        cfg.no_cap = true;
                        cfg.stem = true;
                    }
                    "full" => {
                        cfg.head_split = true;
                        cfg.no_cap = true;
                        cfg.stem = true;
                        cfg.expand = true;
                    }
                    "v4" => {
                        cfg.format_v4 = true;
                        cfg.head_split = true;
                        cfg.no_cap = true;
                        cfg.stem = true;
                    }
                    _ => {}
                }
            }
        }
        if std::env::var("LOOPE_DB_FORMAT").as_deref() == Ok("v4") {
            cfg.format_v4 = true;
            cfg.head_split = true;
            cfg.no_cap = true;
            cfg.stem = true;
        }
        if let Ok(v) = std::env::var("LOOPE_BODY_QUERY_WEIGHT")
            && let Ok(x) = v.parse::<f64>()
            && x.is_finite()
        {
            cfg.body_query_weight = x.clamp(0.0, 1.0);
        }
        if let Ok(v) = std::env::var("LOOPE_BODY_VEC_WEIGHT")
            && let Ok(x) = v.parse::<f64>()
            && x.is_finite()
        {
            cfg.body_vec_weight = x.clamp(0.0, 1.0);
        }
        if let Ok(v) = std::env::var("LOOPE_BODY_EDGE_WEIGHT")
            && let Ok(x) = v.parse::<f64>()
            && x.is_finite()
        {
            cfg.body_edge_weight = x.clamp(0.0, 1.0);
        }
        if let Ok(v) = std::env::var("LOOPE_MAX_POSTINGS")
            && let Ok(x) = v.parse::<usize>()
        {
            cfg.max_postings = x.clamp(16, u16::MAX as usize);
        }
        if let Ok(v) = std::env::var("LOOPE_CAT_MIN_SIZE")
            && let Ok(x) = v.parse::<usize>()
        {
            cfg.cat_min_size = x.clamp(4, 4096);
        }
        if let Ok(v) = std::env::var("LOOPE_SYN_WEIGHT")
            && let Ok(x) = v.parse::<f64>()
            && x.is_finite()
        {
            cfg.syn_weight = x.clamp(0.05, 1.0);
        }
        if let Ok(v) = std::env::var("LOOPE_SYN_QUERY_WEIGHT")
            && let Ok(x) = v.parse::<f64>()
            && x.is_finite()
        {
            cfg.syn_query_weight = x.clamp(0.05, 1.0);
        }
        if let Ok(v) = std::env::var("LOOPE_SYN_MAX_PER_TERM")
            && let Ok(x) = v.parse::<usize>()
        {
            cfg.syn_max_per_term = x.clamp(1, 16);
        }
        if let Ok(v) = std::env::var("LOOPE_SYNONYM_LEXICON")
            && !v.trim().is_empty()
        {
            cfg.syn_lexicon_path = Some(v);
        }
        if let Ok(v) = std::env::var("LOOPE_SYNONYM_POLARITY")
            && !v.trim().is_empty()
        {
            cfg.syn_polarity_paths = Some(v);
        }
        cfg
    }

    pub fn any_enabled(&self) -> bool {
        self.head_split || self.no_cap || self.cat_merge || self.stem || self.expand || self.format_v4
    }
}

/// `title` と `prompt` の重複連結を防いで見出し文字列を構築する。
///
/// 対話・QA データセットでは `title` が `prompt` と同一、または先頭切り取りであることが多い。
/// そのまま連結すると語数が 2 倍になって長さ減衰が崩壊するため、包含関係にある場合は長い方だけを使う。
pub fn build_dedup_head(title: &str, prompt: &str) -> String {
    let t = title.trim();
    let p = prompt.trim();
    if p.is_empty() {
        return t.to_string();
    }
    if t.is_empty() {
        return p.to_string();
    }
    if p == t || p.starts_with(t) || p.contains(t) {
        return p.to_string();
    }
    if t.starts_with(p) || t.contains(p) {
        return t.to_string();
    }
    format!("{t} {p}")
}

/// 純 Rust・決定論的・辞書ゼロの英語軽量語幹化（正規化語幹を返す）。
///
/// 小文字 ASCII 語（4文字以上）に対して安全な規則変化（複数形・過去形・進行形・副詞形・末尾無音 e）を統一し、
/// `create`/`creates`/`created`/`creating` 等を同一の正規化語幹へ写像する。
pub fn stem_english_word(word: &str) -> Option<String> {
    let bytes = word.as_bytes();
    let len = bytes.len();
    if len < 4 || !bytes.iter().all(|b| b.is_ascii_lowercase()) {
        return None;
    }

    let mut stem = word.to_string();

    // Step 1: 複数形・三人称単数・過去形・進行形・派生語尾
    if stem.ends_with("ies") && stem.len() >= 5 {
        stem.truncate(stem.len() - 3);
        stem.push('y');
    } else if stem.ends_with("ied") && stem.len() >= 5 {
        stem.truncate(stem.len() - 3);
        stem.push('y');
    } else if stem.ends_with("ves") && stem.len() >= 5 {
        stem.truncate(stem.len() - 3);
        stem.push('f');
    } else if stem.ends_with("sses")
        || stem.ends_with("shes")
        || stem.ends_with("ches")
        || stem.ends_with("xes")
        || stem.ends_with("zes")
    {
        if stem.len() >= 5 {
            stem.truncate(stem.len() - 2);
        }
    } else if stem.ends_with('s')
        && !stem.ends_with("ss")
        && !stem.ends_with("us")
        && !stem.ends_with("is")
        && stem.len() >= 4
    {
        stem.truncate(stem.len() - 1);
    }

    if stem.ends_with("ing") && stem.len() >= 6 {
        let base = &stem[..stem.len() - 3];
        if has_vowel(base) {
            stem.truncate(stem.len() - 3);
            dedup_trailing_consonant(&mut stem);
        }
    } else if stem.ends_with("ed") && stem.len() >= 5 {
        let base = &stem[..stem.len() - 2];
        if has_vowel(base) {
            stem.truncate(stem.len() - 2);
            dedup_trailing_consonant(&mut stem);
        }
    } else if stem.ends_with("ly") && stem.len() >= 6 {
        let base = &stem[..stem.len() - 2];
        if has_vowel(base) {
            stem.truncate(stem.len() - 2);
        }
    } else if stem.ends_with("ness") && stem.len() >= 7 {
        let base = &stem[..stem.len() - 4];
        if has_vowel(base) {
            stem.truncate(stem.len() - 4);
        }
    } else if stem.ends_with("ment") && stem.len() >= 7 {
        let base = &stem[..stem.len() - 4];
        if has_vowel(base) {
            stem.truncate(stem.len() - 4);
        }
    } else if stem.ends_with("ation") && stem.len() >= 8 {
        stem.truncate(stem.len() - 5);
    } else if stem.ends_with("tion") && stem.len() >= 7 {
        stem.truncate(stem.len() - 3);
    } else if stem.ends_with("er") && stem.len() >= 6 {
        let base = &stem[..stem.len() - 2];
        if has_vowel(base) {
            stem.truncate(stem.len() - 2);
            dedup_trailing_consonant(&mut stem);
        }
    }

    // Step 2: -ing / -ed 除去後に子音+子音でない短い語幹へ不自然な末尾変化を残さない（末尾 e の無条件削除は care/car, code/cod 等の誤衝突を起こすため行わない）

    if stem.len() < 3 || stem == word {
        None
    } else {
        Some(stem)
    }
}

/// 英語の質問文で極めて高頻度に出現し話題弁別に寄与しにくい拡張機能語かを返す（`stem` 有効時のみ使用）。
pub fn is_extended_english_stopword(word: &str) -> bool {
    matches!(
        word,
        "would"
            | "could"
            | "should"
            | "please"
            | "might"
            | "must"
            | "also"
            | "just"
            | "very"
            | "really"
            | "some"
            | "any"
            | "each"
            | "every"
            | "other"
            | "only"
            | "even"
            | "still"
            | "well"
            | "here"
            | "while"
            | "because"
            | "since"
            | "through"
            | "during"
            | "before"
            | "after"
            | "above"
            | "below"
            | "between"
            | "under"
            | "again"
            | "once"
            | "both"
            | "same"
            | "much"
            | "many"
            | "more"
            | "most"
            | "your"
            | "yours"
            | "myself"
            | "yourself"
            | "itself"
            | "their"
            | "them"
            | "someone"
            | "something"
            | "anything"
            | "everything"
            | "hello"
            | "hey"
            | "thanks"
            | "thank"
    )
}

fn has_vowel(s: &str) -> bool {
    s.bytes()
        .any(|b| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y'))
}

fn dedup_trailing_consonant(s: &mut String) {
    let b = s.as_bytes();
    if b.len() >= 4 {
        let last = b[b.len() - 1];
        let prev = b[b.len() - 2];
        if last == prev && !matches!(last, b'l' | b's' | b'z' | b'a' | b'e' | b'i' | b'o' | b'u') {
            s.pop();
        }
    }
}

/// カタカナ語の末尾長音（`ー`）を落とした正規化形を返す（「コンピューター」→「コンピュータ」）。
pub fn normalize_katakana_long_vowel(word: &str) -> Option<String> {
    if word.ends_with('ー') && word.chars().count() >= 4 {
        let trimmed = word.trim_end_matches('ー');
        if trimmed.chars().count() >= 3 && trimmed != word {
            return Some(trimmed.to_string());
        }
    }
    None
}

/// 学習時（コンパイル時）専用の高精度同義語展開器。
///
/// WordNet 概念対応表（`#lex-concept v1`: `word \t concept_id \t rank`）を読み込み、
/// 同じ主概念（rank <= 1、かつ多義すぎない語）を共有する同言語の同義語を返す。
/// 反対語空間（DI Polarity）が指定されていれば、逆符号になるペアは展開対象から除外する。
pub struct SynonymExpander {
    /// 語（小文字正規化） -> 同言語の高精度同義語リスト（決定論的ソート済み）
    synonyms: HashMap<String, Vec<String>>,
}

impl SynonymExpander {
    /// `lex2concept.tsv` から高精度同義語マップを構築する。
    ///
    /// - 意味数（sense count）が多すぎる多義語（> 3）は誤展開を防ぐため除外
    /// - 主な意味（rank <= 1）のみを同義語結合に使う
    /// - 1 概念に紐づく語が多すぎる汎用概念（> 10 語）はノイズ源なので除外
    /// - 同一文字種（ASCII 英語どうし、または非 ASCII 日本語どうし）の同義語のみ展開
    /// - 反対語空間があれば、同じ軸で逆符号になる語同士を除外
    pub fn load(
        lexicon_path: &Path,
        polarity_paths: Option<&str>,
        max_per_term: usize,
    ) -> io::Result<Self> {
        let text = fs::read_to_string(lexicon_path)?;
        // 語ごとの全センス数と、rank <= 1 の概念を集める
        let mut sense_counts: HashMap<String, usize> = HashMap::new();
        let mut word_top_concepts: HashMap<String, Vec<(u32, u8)>> = HashMap::new();

        for line in text.lines().skip(1) {
            let mut cols = line.split('\t');
            let (Some(w), Some(cid_s), Some(rank_s)) = (cols.next(), cols.next(), cols.next())
            else {
                continue;
            };
            let (Ok(cid), Ok(rank)) = (cid_s.parse::<u32>(), rank_s.parse::<u8>()) else {
                continue;
            };
            let w_norm = w.trim().to_lowercase();
            // 空白やハイフンを含む複数語句・短すぎる語はノイズになりやすいので除外
            if w_norm.is_empty()
                || w_norm.contains(' ')
                || w_norm.contains('_')
                || w_norm.contains('-')
            {
                continue;
            }
            let char_len = w_norm.chars().count();
            if w_norm.is_ascii() {
                if char_len < 3 || !w_norm.bytes().all(|b| b.is_ascii_lowercase()) {
                    continue;
                }
            } else if char_len < 2 {
                continue;
            }
            *sense_counts.entry(w_norm.clone()).or_default() += 1;
            if rank <= 1 {
                word_top_concepts.entry(w_norm).or_default().push((cid, rank));
            }
        }

        // 反対語ガード用の空間を読み込み（任意）
        let polarity = polarity_paths.and_then(|spec| {
            let trimmed = spec.trim();
            if trimmed.is_empty() {
                None
            } else {
                crate::polarity::Polarity::load(trimmed, "union").ok()
            }
        });

        // 概念 -> (英語語群, 日本語語群)
        let mut concept_en: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();
        let mut concept_ja: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();

        for (w, concepts) in &word_top_concepts {
            let sc = sense_counts.get(w).copied().unwrap_or(0);
            // 過剰な多義語（7意味以上）は誤展開を防ぐため除外。
            // 1〜3意味の語は rank<=1 まで、4〜6意味の語は最上位センス（rank==0）のみ展開対象にする。
            if sc == 0 || sc > 6 {
                continue;
            }
            let max_rank: u8 = if sc <= 3 { 1 } else { 0 };
            for &(cid, rank) in concepts {
                if rank > max_rank {
                    continue;
                }
                if w.is_ascii() {
                    concept_en.entry(cid).or_default().insert(w.clone());
                } else {
                    // ひらがなのみの語は曖昧性が高いので漢字・カタカナを含む語に限定
                    let has_kanji_or_kata = w.chars().any(|c| {
                        let cp = c as u32;
                        (0x4E00..=0x9FFF).contains(&cp)
                            || (0x3400..=0x4DBF).contains(&cp)
                            || (0x30A0..=0x30FF).contains(&cp)
                    });
                    if has_kanji_or_kata {
                        concept_ja.entry(cid).or_default().insert(w.clone());
                    }
                }
            }
        }

        let mut synonyms: HashMap<String, Vec<String>> = HashMap::new();
        for group_map in [&concept_en, &concept_ja] {
            for words in group_map.values() {
                if words.len() < 2 || words.len() > 12 {
                    continue;
                }
                let list: Vec<&String> = words.iter().collect();
                for &src in &list {
                    let src_obs = polarity.as_ref().map(|p| p.observe(src));
                    let entry = synonyms.entry(src.clone()).or_default();
                    for &dst in &list {
                        if dst == src {
                            continue;
                        }
                        if let (Some(pol), Some(s_obs)) = (&polarity, &src_obs)
                            && !s_obs.is_empty()
                        {
                            let d_obs = pol.observe(dst);
                            if !crate::polarity::Polarity::admit(s_obs, &d_obs) {
                                continue;
                            }
                        }
                        if !entry.contains(dst) {
                            entry.push(dst.clone());
                        }
                    }
                }
            }
        }

        for list in synonyms.values_mut() {
            list.sort();
            list.dedup();
            list.truncate(max_per_term);
        }
        synonyms.retain(|_, v| !v.is_empty());

        Ok(Self { synonyms })
    }

    pub fn len(&self) -> usize {
        self.synonyms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.synonyms.is_empty()
    }

    /// テキスト（見出し）から語を切り出し、高精度同義語のリストを決定論的に返す。
    pub fn expand_head_terms(&self, head: &str, max_total: usize) -> Vec<String> {
        let mut seen_src: HashSet<String> = HashSet::new();
        let mut out: BTreeSet<String> = BTreeSet::new();

        let mut run = String::new();
        let mut prev_class: Option<u8> = None;
        let flush = |run: &mut String,
                     seen_src: &mut HashSet<String>,
                     out: &mut BTreeSet<String>| {
            if run.is_empty() {
                return;
            }
            let w = run.clone();
            run.clear();
            seen_src.insert(w.clone());
            if let Some(syns) = self.synonyms.get(&w) {
                for s in syns {
                    out.insert(s.clone());
                }
            } else if w.is_ascii()
                && let Some(stem) = stem_english_word(&w)
                && let Some(syns) = self.synonyms.get(&stem)
            {
                for s in syns {
                    out.insert(s.clone());
                }
            }
        };

        for ch in head.chars() {
            if ch.is_alphanumeric() {
                let cp = ch as u32;
                let cls = if ch.is_ascii_alphanumeric() {
                    0
                } else if (0x3040..=0x309F).contains(&cp) {
                    1
                } else if (0x30A0..=0x30FF).contains(&cp) || (0xFF66..=0xFF9F).contains(&cp) {
                    2
                } else if (0x4E00..=0x9FFF).contains(&cp) || (0x3400..=0x4DBF).contains(&cp) {
                    3
                } else {
                    4
                };
                if prev_class.is_some_and(|p| p != cls) {
                    flush(&mut run, &mut seen_src, &mut out);
                }
                prev_class = Some(cls);
                for lo in ch.to_lowercase() {
                    run.push(lo);
                }
            } else {
                flush(&mut run, &mut seen_src, &mut out);
                prev_class = None;
            }
        }
        flush(&mut run, &mut seen_src, &mut out);

        out.into_iter()
            .filter(|s| !seen_src.contains(s))
            .take(max_total)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedup_head_avoids_doubling_identical_or_prefix_title_prompt() {
        assert_eq!(
            build_dedup_head("富士山について", "富士山について教えてください"),
            "富士山について教えてください"
        );
        assert_eq!(
            build_dedup_head("同じ質問", "同じ質問"),
            "同じ質問"
        );
        assert_eq!(
            build_dedup_head("地理", "富士山の標高は？"),
            "地理 富士山の標高は？"
        );
    }

    #[test]
    fn english_stemming_and_katakana_norm_are_deterministic_and_safe() {
        assert_eq!(stem_english_word("running").as_deref(), Some("run"));
        assert_eq!(stem_english_word("stories").as_deref(), Some("story"));
        assert_eq!(stem_english_word("developed").as_deref(), Some("develop"));
        // 末尾 e を無条件に落とさないため care/car や code/cod の誤衝突が起きない
        assert_eq!(stem_english_word("care"), None);
        assert_eq!(stem_english_word("code"), None);
        assert_eq!(
            normalize_katakana_long_vowel("コンピューター").as_deref(),
            Some("コンピュータ")
        );
        assert_eq!(normalize_katakana_long_vowel("カー"), None);
    }

    #[test]
    fn default_config_keeps_all_optimizations_disabled() {
        let cfg = LearningOptConfig::default();
        assert!(!cfg.any_enabled());
    }
}
