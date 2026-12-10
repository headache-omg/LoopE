//! Dynamic-Idea（DI）仮説の「反対称」と「干渉による打ち消し」を、Attention-Drip の観測に適用する実験用の仕組み。
//!
//! - H2 反対称: 相反する語（例: 必要／不必要、necessary／unnecessary）を 1 本の軸の +1 と −1 に置く。
//!   言い換え・訳語は同じ軸の同じ符号（同じ位置）に置く（`loope-di` が作る差異空間 `#di-space v1`）
//! - H3 干渉: 文の各軸の値は x = u − v。u = v なら x = 0 で打ち消される。否定（〜ない／not）は語の符号を反転する
//! - H4 観測: 質問（観測条件）と候補ノードの見出しの状態を軸ごとに比べ、符号が逆の軸が一つでもあれば
//!   その候補は観測されない（打ち消される）。最初の候補選びと、Drip の各段の候補の両方に適用する
//!
//! 環境変数 `LOOPE_POLARITY`（差異空間、または反対語の組の TSV）を指定したときだけ働く。
//! `LOOPE_POLARITY_NEGATION=on` で否定の符号反転を有効にする。整数だけで判定する。

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::sync::OnceLock;

use crate::compiler::{extract_text_features, is_unigram_content_term_hash};

/// 否定を符号に反映するか（LOOPE_POLARITY_NEGATION=on のとき）。
static NEGATION: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    static HASH_CACHE: std::cell::RefCell<HashMap<String, Option<u64>>> = std::cell::RefCell::new(HashMap::new());
}

fn cached_hash(w: &str) -> Option<u64> {
    HASH_CACHE.with(|c| *c.borrow_mut().entry(w.to_string()).or_insert_with(|| term_hash(w)))
}

/// 文字種（Impavid と同じ区切り）: 0 英数字, 1 ひらがな, 3 漢字, 4 カタカナ, 9 区切り
fn script(c: char) -> u8 {
    if c.is_ascii_alphanumeric() {
        0
    } else if ('\u{3041}'..='\u{309f}').contains(&c) {
        1
    } else if ('\u{4e00}'..='\u{9fff}').contains(&c) || c == '々' {
        3
    } else if ('\u{30a0}'..='\u{30ff}').contains(&c) {
        4
    } else {
        9
    }
}

const EN_NEG: &[&str] = &[
    "not", "no", "never", "without", "cannot", "nor", "dont", "doesnt", "didnt", "isnt", "arent", "wasnt",
    "werent", "wont", "cant", "shouldnt", "couldnt", "wouldnt", "hasnt", "havent", "neither",
];
const EN_NEG_STEM: &[&str] = &["don", "doesn", "didn", "isn", "aren", "wasn", "weren", "won", "can", "shouldn", "couldn", "wouldn", "hasn", "haven"];
const EN_SKIP: &[&str] = &[
    "be", "is", "are", "was", "were", "been", "very", "really", "too", "so", "that", "a", "an", "the", "any", "at",
    "all", "quite", "always", "as", "much", "more", "have", "has", "had", "do", "does", "did", "it", "this", "i",
    "you", "we", "they", "he", "she",
];

/// 日本語: 語の直後のひらがなが否定で始まる（語に直接かかる否定）なら true。
/// 「〜なければ」「〜なくては」「〜ないと」は二重否定なので否定にしない。
fn ja_direct_negation(word: &str, hira: &str) -> bool {
    if hira.contains("なければ") || hira.contains("なくては") || hira.contains("なくちゃ") || hira.contains("ないと") {
        return false;
    }
    // 「少ない」「危ない」などの形容詞は除く
    if word.chars().count() == 1 && hira.starts_with("な") {
        return false;
    }
    const HEADS: &[&str] = &[
        "ない", "なく", "なかっ", "ではない", "ではなく", "ではありません", "じゃない", "じゃなく", "がない", "がなく",
        "はない", "はなく", "もない", "もなく", "がありません", "はありません", "もありません", "ありません", "しない",
        "しなく", "しなかっ", "しません", "せず", "できない", "できません", "されない", "されません", "でない", "でなく",
        "くない", "くなく", "くありません", "しくない", "していない", "していなかっ", "していません", "されていない",
        "されていなかっ", "されていません", "ていない", "ていません", "せぬ", "されず", "されなかっ", "できず", "できなかっ",
        "がなかっ", "はなかっ",
    ];
    HEADS.iter().any(|h| hira.starts_with(h))
}

/// 語順を保った内容語の列: (語のハッシュ, 符号 ±1)。否定がその語に直接かかるときだけ −1。
/// 日本語は語の直後（必要ない／必要ではありません）、英語は語の直前（not necessary / isn't likely、
/// 間に be・very などを 1 語まで挟める）。
fn signed_tokens(text: &str) -> Vec<(u64, i8)> {
    signed_surface(text).into_iter().filter_map(|(_, w, s)| Some((cached_hash(&w)?, s))).collect()
}

/// `signed_tokens` と同じ判定で、語の表記と文字種も返す: (文字種, 語, 符号)。0 英数字, 3 漢字, 4 カタカナ
pub fn signed_surface(text: &str) -> Vec<(u8, String, i8)> {
    let neg_on = NEGATION.load(std::sync::atomic::Ordering::Relaxed);
    let lower = text.to_lowercase();
    let mut toks: Vec<(u8, String)> = Vec::new();
    for c in lower.chars() {
        let k = script(c);
        match toks.last_mut() {
            Some((pk, w)) if *pk == k && k != 9 => w.push(c),
            _ => toks.push((k, c.to_string())),
        }
    }
    let mut out = Vec::new();
    // 英語: 否定語の後に何語進んだか（None = 否定なし）
    let mut en_neg: Option<u8> = None;
    for i in 0..toks.len() {
        let (k, w) = (toks[i].0, toks[i].1.as_str());
        match k {
            0 => {
                let next_t = toks.get(i + 2).is_some_and(|t| t.1 == "t") && toks.get(i + 1).is_some_and(|t| t.1 == "'" || t.1 == "’");
                if EN_NEG.contains(&w) || (EN_NEG_STEM.contains(&w) && next_t) {
                    en_neg = Some(0);
                    continue;
                }
                if w == "t" {
                    continue;
                }
                let skip = EN_SKIP.contains(&w);
                let neg = neg_on && en_neg.is_some() && !skip;
                out.push((0, w.to_string(), if neg { -1 } else { 1 }));
                en_neg = match en_neg {
                    Some(n) if skip && n < 1 => Some(n + 1),
                    _ => None,
                };
            }
            3 | 4 => {
                en_neg = None;
                let neg = neg_on && toks.get(i + 1).is_some_and(|t| t.0 == 1 && ja_direct_negation(w, &t.1));
                out.push((k, w.to_string(), if neg { -1 } else { 1 }));
            }
            1 => {}
            _ => {
                if !(w == " " || w == "'" || w == "’") {
                    en_neg = None;
                }
            }
        }
    }
    out
}


fn term_hash(word: &str) -> Option<u64> {
    let hs: Vec<u64> = extract_text_features(word)
        .into_iter()
        .map(|(h, _)| h)
        .filter(|&h| is_unigram_content_term_hash(h))
        .collect();
    (hs.len() == 1).then(|| hs[0])
}

pub struct Polarity {
    /// 語の特徴ハッシュ → (軸, 符号 ±1) の並び（辞書由来の空間では 1 語が複数の軸を持てる）
    terms: HashMap<u64, Vec<(u32, i8)>>,
    /// `#di-words` の語の表記 → (軸, 符号)。形態素解析で原形を取るとき（「正しい」「増える」など
    /// Impavid の 1 語にならない語も含む）に使う
    words: HashMap<String, Vec<(u32, i8)>>,
    /// Neutral-Point: 原点（y = 0）に置く一般名称（車・本・computer …）→ 点の番号（同義語・訳語は同じ点）。
    /// 打ち消しには関わらず、文が何についてのものか（話題）だけを表す
    neutral: HashMap<String, u32>,
    pub axes: usize,
}

/// 観測に使う文の状態: 反対軸の状態 x と、Neutral-Point の集合 n（話題）
#[derive(Clone, Debug, Default)]
pub struct Obs {
    pub x: BTreeMap<u32, i64>,
    pub n: std::collections::BTreeSet<u32>,
}

impl Obs {
    pub fn is_empty(&self) -> bool {
        self.x.is_empty() && self.n.is_empty()
    }
}

/// Neutral-Point による話題の確認: 0 使わない, 1 mild（候補に Neutral-Point があり、質問のどれとも違えば外す）,
/// 2 strict（質問に Neutral-Point があれば、同じ点を持つ候補だけ残す）
static NEUTRAL_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);

impl Polarity {
    /// `#di-words v1`（語, 軸, 符号）、`#di-space v1`（ハッシュ 16 進, 軸, 符号）、
    /// または反対語の組の TSV（語a, 語b, …）を読む。
    pub fn parse(text: &str) -> Self {
        if text.starts_with("#di-words") {
            // 語 → 軸ごとの符号。同じハッシュに同じ軸で逆の符号が来たら、その軸は打ち消して持たない
            let mut acc: HashMap<u64, BTreeMap<u32, i8>> = HashMap::new();
            let mut wacc: HashMap<String, BTreeMap<u32, i8>> = HashMap::new();
            for line in text.lines().skip(1) {
                let c: Vec<&str> = line.split('\t').collect();
                if c.len() < 3 {
                    continue;
                }
                let (w, Ok(a), Ok(s)) = (c[0], c[1].parse::<u32>(), c[2].parse::<i8>()) else {
                    continue;
                };
                let e = wacc.entry(w.to_string()).or_default().entry(a).or_insert(s.signum());
                if *e != s.signum() {
                    *e = 0;
                }
                // Impavid の 1 語（同じ文字種の連続）に当たる語だけを使う（「正しい」のような混在語は使わない）
                let mut ks = w.chars().map(script);
                let Some(k0) = ks.next() else { continue };
                if !matches!(k0, 0 | 3 | 4) || ks.any(|k| k != k0) {
                    continue;
                }
                let Some(h) = term_hash(w) else { continue };
                let e = acc.entry(h).or_default().entry(a).or_insert(s.signum());
                if *e != s.signum() {
                    *e = 0;
                }
            }
            let mut terms = HashMap::new();
            let mut all = std::collections::BTreeSet::new();
            for (h, m) in acc {
                let v: Vec<(u32, i8)> = m.into_iter().filter(|&(_, s)| s != 0).collect();
                if !v.is_empty() {
                    all.extend(v.iter().map(|x| x.0));
                    terms.insert(h, v);
                }
            }
            let words = wacc
                .into_iter()
                .map(|(w, m)| (w, m.into_iter().filter(|&(_, s)| s != 0).collect::<Vec<_>>()))
                .filter(|(_, v)| !v.is_empty())
                .collect();
            return Self { terms, words, neutral: HashMap::new(), axes: all.len() };
        }
        let mut terms: HashMap<u64, Vec<(u32, i8)>> = HashMap::new();
        if text.starts_with("#di-space") {
            for line in text.lines().skip(1) {
                let c: Vec<&str> = line.split('\t').collect();
                if c.len() < 3 {
                    continue;
                }
                let (Ok(h), Ok(a), Ok(s)) = (u64::from_str_radix(c[0], 16), c[1].parse::<u32>(), c[2].parse::<i8>()) else {
                    continue;
                };
                terms.insert(h, vec![(a, s.signum())]);
            }
            let axes = terms.values().flatten().map(|v| v.0).collect::<std::collections::BTreeSet<_>>().len();
            return Self { terms, words: HashMap::new(), neutral: HashMap::new(), axes };
        }
        let mut axes = 0_u32;
        for line in text.lines() {
            let mut cols = line.split('\t');
            let (Some(a), Some(b)) = (cols.next(), cols.next()) else {
                continue;
            };
            let (pos, neg) = if a.chars().count() <= b.chars().count() { (a, b) } else { (b, a) };
            let (Some(hp), Some(hn)) = (term_hash(pos), term_hash(neg)) else {
                continue;
            };
            if hp == hn || terms.contains_key(&hp) || terms.contains_key(&hn) {
                continue;
            }
            terms.insert(hp, vec![(axes, 1)]);
            terms.insert(hn, vec![(axes, -1)]);
            axes += 1;
        }
        Self { terms, words: HashMap::new(), neutral: HashMap::new(), axes: axes as usize }
    }

    /// 複数の空間を読む。`a.tsv,b.tsv` のように並べ、最初が土台。
    /// mode `union`: 後の空間の軸を別の軸として足す。`fill`: 土台に無い語だけ後の空間から足す。
    pub fn load(paths: &str, mode: &str) -> std::io::Result<Self> {
        let mut it = paths.split(',').filter(|p| !p.is_empty());
        let mut base = Self::parse(&fs::read_to_string(it.next().unwrap_or(""))?);
        for p in it {
            let extra = Self::parse(&fs::read_to_string(p)?);
            let offset = base.terms.values().flatten().map(|x| x.0 + 1).max().unwrap_or(0);
            for (h, v) in extra.terms {
                if mode == "fill" && base.terms.contains_key(&h) {
                    continue;
                }
                base.terms.entry(h).or_default().extend(v.into_iter().map(|(a, s)| (a + offset, s)));
            }
            for (w, v) in extra.words {
                if mode == "fill" && (base.words.contains_key(&w) || term_hash(&w).is_some_and(|h| base.terms.contains_key(&h))) {
                    continue;
                }
                base.words.entry(w).or_default().extend(v.into_iter().map(|(a, s)| (a + offset, s)));
            }
            base.axes = base.terms.values().flatten().map(|x| x.0).collect::<std::collections::BTreeSet<_>>().len();
        }
        Ok(base)
    }

    /// 文の状態: 軸ごとの x = u − v（0 になった軸は打ち消されたので持たない）。
    pub fn state(&self, text: &str) -> BTreeMap<u32, i64> {
        #[cfg(feature = "unidic")]
        if let Some(ja) = unidic() {
            return self.state_words(&ja.signed_words(text, NEGATION.load(std::sync::atomic::Ordering::Relaxed)));
        }
        let mut x: BTreeMap<u32, i64> = BTreeMap::new();
        for (h, occ) in signed_tokens(text) {
            for &(axis, sign) in self.terms.get(&h).map(Vec::as_slice).unwrap_or(&[]) {
                *x.entry(axis).or_default() += i64::from(sign * occ);
            }
        }
        x.retain(|_, v| *v != 0);
        x
    }

    /// 語の列（表記, 符号）から状態を作る（形態素解析で原形と否定の範囲を決めた場合）。
    /// 語の表記で引き、無ければ Impavid の語のハッシュで引く。同じ軸は 1 語につき 1 回だけ数える
    pub fn state_words(&self, toks: &[(String, i8)]) -> BTreeMap<u32, i64> {
        let mut x: BTreeMap<u32, i64> = BTreeMap::new();
        for (w, occ) in toks {
            let mut seen = std::collections::BTreeSet::new();
            let by_word = self.words.get(w).map(Vec::as_slice).unwrap_or(&[]);
            let by_hash = cached_hash(w).and_then(|h| self.terms.get(&h)).map(Vec::as_slice).unwrap_or(&[]);
            for &(axis, sign) in by_word.iter().chain(by_hash) {
                if seen.insert(axis) {
                    *x.entry(axis).or_default() += i64::from(sign * occ);
                }
            }
        }
        x.retain(|_, v| *v != 0);
        x
    }

    /// `#di-neutral v1`（語, 点）を読む
    pub fn load_neutral(&mut self, text: &str) {
        for line in text.lines().skip(1) {
            let mut c = line.split('\t');
            if let (Some(w), Some(Ok(p))) = (c.next(), c.next().map(str::parse::<u32>)) {
                self.neutral.insert(w.to_string(), p);
            }
        }
    }

    fn has_axis(&self, w: &str) -> bool {
        self.words.contains_key(w) || cached_hash(w).is_some_and(|h| self.terms.contains_key(&h))
    }

    fn neutral_point(&self, w: &str) -> Option<u32> {
        if self.has_axis(w) {
            return None;
        }
        self.neutral.get(w).copied().or_else(|| {
            // 英語の複数形（cars, boxes）
            if w.len() < 4 || w.ends_with("ss") {
                return None;
            }
            let s = w.strip_suffix("es").filter(|b| self.neutral.contains_key(*b)).or_else(|| w.strip_suffix('s'))?;
            self.neutral.get(s).copied()
        })
    }

    /// 文を観測する: 反対軸の状態と Neutral-Point（話題）
    pub fn observe(&self, text: &str) -> Obs {
        let x = if self.terms.is_empty() && self.words.is_empty() { BTreeMap::new() } else { self.state(text) };
        let mut n = std::collections::BTreeSet::new();
        if !self.neutral.is_empty() {
            #[cfg(feature = "unidic")]
            if let Some(ja) = unidic() {
                n.extend(ja.signed_words(text, false).iter().filter_map(|(w, _)| self.neutral_point(w)));
                return Obs { x, n };
            }
            n.extend(signed_surface(text).iter().filter_map(|(_, w, _)| self.neutral_point(w)));
        }
        Obs { x, n }
    }

    /// 候補を観測してよいか: 反対側でなく（打ち消されない）、話題（Neutral-Point）が質問と合う
    pub fn admit(q: &Obs, c: &Obs) -> bool {
        if Self::opposed(&q.x, &c.x) {
            return false;
        }
        match NEUTRAL_MODE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => q.n.is_empty() || c.n.is_empty() || !q.n.is_disjoint(&c.n),
            2 => q.n.is_empty() || !q.n.is_disjoint(&c.n),
            _ => true,
        }
    }

    /// 質問と候補が、ある軸で逆符号（反対側の状態）なら true。
    pub fn opposed(q: &BTreeMap<u32, i64>, n: &BTreeMap<u32, i64>) -> bool {
        q.iter().any(|(axis, &xq)| n.get(axis).is_some_and(|&xn| xq.signum() == -xn.signum()))
    }
}

/// LOOPE_POLARITY_TOKENIZER=unidic のとき、日本語を UniDic で解析する（`unidic` 機能つきでビルドしたときだけ）
#[cfg(feature = "unidic")]
fn unidic() -> Option<&'static crate::polarity_unidic::Ja> {
    static J: OnceLock<Option<crate::polarity_unidic::Ja>> = OnceLock::new();
    J.get_or_init(|| (std::env::var("LOOPE_POLARITY_TOKENIZER").as_deref() == Ok("unidic")).then(crate::polarity_unidic::Ja::new))
        .as_ref()
}

/// 否定の符号反転を切り替える（外部の評価ツール用。Impavid 本体は LOOPE_POLARITY_NEGATION で決める）。
pub fn set_negation(on: bool) {
    NEGATION.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn set_neutral_mode(mode: &str) {
    NEUTRAL_MODE.store(match mode { "off" => 0, "strict" => 2, _ => 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// LOOPE_POLARITY（反対軸の空間）か LOOPE_NEUTRAL（Neutral-Point の一覧）のどちらかを指定したときだけ働く
pub fn global() -> Option<&'static Polarity> {
    static P: OnceLock<Option<Polarity>> = OnceLock::new();
    P.get_or_init(|| {
        let env = |k: &str| std::env::var(k).ok().filter(|p| !p.is_empty());
        let (path, npath) = (env("LOOPE_POLARITY"), env("LOOPE_NEUTRAL"));
        if path.is_none() && npath.is_none() {
            return None;
        }
        let mode = env("LOOPE_POLARITY_MERGE").unwrap_or_else(|| "union".into());
        let neg = env("LOOPE_POLARITY_NEGATION").as_deref() == Some("on");
        NEGATION.store(neg, std::sync::atomic::Ordering::Relaxed);
        set_neutral_mode(env("LOOPE_NEUTRAL_MODE").as_deref().unwrap_or("mild"));
        let mut p = match &path {
            Some(path) => Polarity::load(path, &mode).unwrap_or_else(|e| panic!("cannot read LOOPE_POLARITY={path}: {e}")),
            None => Polarity::parse(""),
        };
        if let Some(np) = &npath {
            p.load_neutral(&fs::read_to_string(np).unwrap_or_else(|e| panic!("cannot read LOOPE_NEUTRAL={np}: {e}")));
        }
        eprintln!(
            "polarity: {} ({} words, {} axes, negation {}), neutral points {}",
            path.as_deref().unwrap_or("-"),
            p.terms.len(),
            p.axes,
            if neg { "on" } else { "off" },
            p.neutral.len()
        );
        Some(p)
    })
    .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opposite_words_cancel_and_oppose() {
        let p = Polarity::parse("必要\t不必要\nlikely\tunlikely\n");
        assert_eq!(p.axes, 2);
        assert!(Polarity::opposed(&p.state("それは不必要ですか"), &p.state("それは必要ですか")));
        // 両方を同じだけ含む文は打ち消されて状態を持たない（a + b = 0）
        assert!(p.state("必要か不必要か").is_empty());
        assert!(Polarity::opposed(&p.state("is it unlikely"), &p.state("is it likely")));
    }

    #[test]
    fn di_words_multi_axis() {
        let p = Polarity::parse("#di-words v1\n増加\t1\t-1\n減少\t1\t1\n減少\t2\t1\nincrease\t1\t-1\n正しい\t3\t1\n");
        assert_eq!(p.axes, 2); // 正しい（混在語）は使わない
        assert!(Polarity::opposed(&p.state("人口が増加した"), &p.state("人口が減少した")));
        assert!(!Polarity::opposed(&p.state("人口が増加した"), &p.state("population increase")));
    }

    #[test]
    fn neutral_points_keep_topic() {
        let mut p = Polarity::parse("必要\t不必要\n");
        p.load_neutral("#di-neutral v1\n車\t1\n自動車\t1\ncar\t1\n本\t2\n");
        let q = p.observe("車は不必要ですか");
        assert_eq!(q.n.len(), 1);
        set_neutral_mode("strict");
        assert!(Polarity::admit(&q, &p.observe("cars are unnecessary")) || p.observe("cars are unnecessary").n.contains(&1));
        assert!(!Polarity::admit(&q, &p.observe("本は不必要です")));
        assert!(!Polarity::admit(&q, &p.observe("自動車は必要です"))); // 同じ話題でも反対側は打ち消す
        assert!(Polarity::admit(&q, &p.observe("自動車は不必要です")));
        set_neutral_mode("mild");
    }

    #[test]
    fn negation_flips_sign_when_enabled() {
        let p = Polarity::parse("必要\t不必要\n");
        NEGATION.store(true, std::sync::atomic::Ordering::Relaxed);
        let neg = p.state("それは必要ではありません");
        let anti = p.state("それは不必要です");
        NEGATION.store(false, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(neg, anti);
    }
}
