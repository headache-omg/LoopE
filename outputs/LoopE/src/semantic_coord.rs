//! 入力および知識ノードを「3 層幾何学座標」として意味付けするモジュール。
//!
//! 純 Rust・GPU ゼロ・ニューラル重みゼロ・完全決定論で以下を構成する:
//! 1. 第 1 層 `[0 .. lex_dim]`: 言語共通の意味座標（`LXMAP001` 語彙地図 + 文内 1-step 文脈平滑化）
//! 2. 第 2 層 `[lex_dim .. lex_dim + struct_dim]`: HDC / VSA 役割バインド構造座標
//!    （主語・目的語・相手・起点/比較・修飾・手段・述語・否定 + 有向隣接ペアを巡回シフト＆要素積で非対称合成）
//! 3. 第 3 層 `[lex_dim + struct_dim .. D]`: 厳密表層ハッシュ座標（固有名詞・精密一致を保持）

use crate::knowledge::{cosine_similarity, normalize_f32};
use crate::lexicon::Lexicon;

/// 3 層幾何学ベクトルの次元レイアウト。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemanticLayout {
    pub total_dim: usize,
    pub lex_dim: usize,
    pub struct_dim: usize,
    pub hash_dim: usize,
}

impl SemanticLayout {
    /// 総次元 `total_dim` と語彙地図の軸数 `lex_k`（地図無しなら 0）から決定論的に 3 層を配分する。
    pub fn compute(total_dim: usize, lex_k: usize) -> Self {
        if total_dim == 0 {
            return Self {
                total_dim: 0,
                lex_dim: 0,
                struct_dim: 0,
                hash_dim: 0,
            };
        }
        let lex_dim = if lex_k > 0 {
            lex_k.min(total_dim / 2)
        } else {
            0
        };
        let rem = total_dim.saturating_sub(lex_dim);
        let struct_dim = if rem >= 384 {
            (rem / 3).clamp(128, 256)
        } else if rem >= 128 {
            (rem / 3).clamp(48, 128)
        } else if rem >= 32 {
            rem / 2
        } else {
            0
        };
        let hash_dim = rem.saturating_sub(struct_dim);
        Self {
            total_dim,
            lex_dim,
            struct_dim,
            hash_dim,
        }
    }

    #[inline]
    pub fn lex_range(&self) -> std::ops::Range<usize> {
        0..self.lex_dim
    }

    #[inline]
    pub fn struct_range(&self) -> std::ops::Range<usize> {
        self.lex_dim..(self.lex_dim + self.struct_dim)
    }

    #[inline]
    pub fn hash_range(&self) -> std::ops::Range<usize> {
        (self.lex_dim + self.struct_dim)..self.total_dim
    }
}

/// 入力文中の構造的役割（HDC 巡回シフト量に対応）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SemanticRole {
    /// 主語・主題・動作主（は / が / 動詞前主語 / by X）
    Subject = 0,
    /// 直接目的語・対象（を / 動詞直後）
    Object = 1,
    /// 相手・帰着点（に / へ / to / for / into）
    Recipient = 2,
    /// 起点・比較基準（より / から / than / from）
    Source = 3,
    /// 修飾・所有（の / 's / of）
    Modifier = 4,
    /// 手段・場所・同伴（で / と / with / in / on / at）
    Instrument = 5,
    /// 述語・動作・問いの核（文末動詞・形容詞 / 英語主要動詞）
    Predicate = 6,
    /// 否定スコープ内（ない・ず・ません / not・never・without）
    Negated = 7,
}

impl SemanticRole {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Subject,
            1 => Self::Object,
            2 => Self::Recipient,
            3 => Self::Source,
            4 => Self::Modifier,
            5 => Self::Instrument,
            6 => Self::Predicate,
            _ => Self::Negated,
        }
    }

    /// 役割ごとの素数系巡回シフト量（次元衝突を避けるため互いに疎なオフセットを割り当てる）。
    #[inline]
    fn shift(self) -> usize {
        match self {
            Self::Subject => 7,
            Self::Object => 29,
            Self::Recipient => 53,
            Self::Source => 83,
            Self::Modifier => 113,
            Self::Instrument => 149,
            Self::Predicate => 181,
            Self::Negated => 211,
        }
    }

    #[inline]
    fn weight(self) -> f64 {
        match self {
            Self::Subject => 1.35,
            Self::Object => 1.35,
            Self::Source => 1.30,
            Self::Recipient => 1.15,
            Self::Predicate => 1.10,
            Self::Negated => 1.40,
            Self::Modifier => 0.75,
            Self::Instrument => 0.90,
        }
    }
}

/// 1 語と文中の構造的役割の組（コンパイル時ステージングにも軽量保持できる 16B コピー型）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoleBinding {
    pub term_hash: u64,
    pub role: u8,
    pub order_idx: u8,
}

/// 環境変数 `LOOPE_SEMANTIC_COORD` が有効化されているかを返す。
pub fn semantic_coord_enabled() -> bool {
    matches!(
        std::env::var("LOOPE_SEMANTIC_COORD").as_deref(),
        Ok("1" | "on" | "true" | "yes")
    )
}

/// 環境変数 `LOOPE_SEMANTIC_COORD=0` で明示無効化されているかを返す。
pub fn semantic_coord_disabled() -> bool {
    matches!(
        std::env::var("LOOPE_SEMANTIC_COORD").as_deref(),
        Ok("0" | "off" | "false" | "no")
    )
}

/// 言語横断フォールバックが明示有効化されているかを返す。
pub fn cross_lingual_enabled() -> bool {
    matches!(
        std::env::var("LOOPE_CROSS_LINGUAL").as_deref(),
        Ok("1" | "on" | "true" | "yes")
    )
}

/// 言語横断フォールバックが明示無効化されているかを返す。
pub fn cross_lingual_disabled() -> bool {
    matches!(
        std::env::var("LOOPE_CROSS_LINGUAL").as_deref(),
        Ok("0" | "off" | "false" | "no")
    )
}

/// HDC 第 2 層の既定重み（環境変数 `LOOPE_STRUCT_WEIGHT` で上書き可）。
/// 全体コサインの言い換え耐性を保ちつつ、層別コサイン `layer_similarities` ではフル精度で主客分離できる値にする。
pub fn struct_layer_weight() -> f32 {
    std::env::var("LOOPE_STRUCT_WEIGHT")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|x| x.is_finite())
        .map(|x| x.clamp(0.05, 2.0))
        .unwrap_or(0.15)
}

#[inline]
fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn light_en_stem(s: &str) -> String {
    let lower = s.to_lowercase();
    if !lower.is_ascii() || lower.len() < 4 {
        return lower;
    }
    if lower.len() >= 5 && lower.ends_with("ies") {
        return format!("{}y", &lower[..lower.len() - 3]);
    }
    if lower.len() >= 6 && lower.ends_with("ing") {
        let base = &lower[..lower.len() - 3];
        return base.to_string();
    }
    if lower.len() >= 5 && (lower.ends_with("ches") || lower.ends_with("shes") || lower.ends_with("xes") || lower.ends_with("zes")) {
        return lower[..lower.len() - 2].to_string();
    }
    if lower.len() >= 5 && lower.ends_with("es") && !lower.ends_with("ses") {
        let stem = &lower[..lower.len() - 1];
        return stem.to_string();
    }
    if lower.len() >= 4 && lower.ends_with('s') && !lower.ends_with("ss") && !lower.ends_with("us") && !lower.ends_with("is") {
        return lower[..lower.len() - 1].to_string();
    }
    lower
}

#[inline]
fn term_role_hash(s: &str) -> u64 {
    let norm = light_en_stem(s);
    splitmix64(fnv1a_bytes(norm.as_bytes()) ^ 0x524F_4C45_4844_4331_u64)
}

#[inline]
fn is_kanji(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c) || c == '々'
}

#[inline]
fn is_katakana(c: char) -> bool {
    ('\u{30A0}'..='\u{30FF}').contains(&c)
}

#[inline]
fn is_hiragana(c: char) -> bool {
    ('\u{3040}'..='\u{309F}').contains(&c)
}

#[inline]
fn is_cjk_char(c: char) -> bool {
    is_kanji(c) || is_katakana(c) || is_hiragana(c)
}

#[derive(Debug, Clone)]
enum SegKind {
    Content(String),
    Hira(String),
    Punct,
}

fn segment_japanese_runs(text: &str) -> Vec<SegKind> {
    let mut out = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0_usize;
    while i < chars.len() {
        let c = chars[i];
        if is_kanji(c) {
            let start = i;
            i += 1;
            while i < chars.len() && is_kanji(chars[i]) {
                i += 1;
            }
            out.push(SegKind::Content(chars[start..i].iter().collect()));
        } else if is_katakana(c) {
            let start = i;
            i += 1;
            while i < chars.len() && (is_katakana(chars[i]) || chars[i] == 'ー') {
                i += 1;
            }
            out.push(SegKind::Content(chars[start..i].iter().collect()));
        } else if c.is_ascii_alphanumeric() {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '-') {
                i += 1;
            }
            out.push(SegKind::Content(chars[start..i].iter().collect()));
        } else if is_hiragana(c) {
            let start = i;
            i += 1;
            while i < chars.len() && is_hiragana(chars[i]) {
                i += 1;
            }
            out.push(SegKind::Hira(chars[start..i].iter().collect()));
        } else {
            if matches!(c, '。' | '、' | '！' | '？' | '.' | ',' | '!' | '?' | '\n') {
                out.push(SegKind::Punct);
            }
            i += 1;
        }
    }
    out
}

fn classify_ja_particle(hira: &str) -> (Option<SemanticRole>, bool) {
    let has_neg = hira.contains("ない")
        || hira.contains("なかっ")
        || hira.contains("ません")
        || hira.contains("ではなく")
        || hira.contains("じゃなく")
        || hira.ends_with("ず")
        || hira.ends_with("ぬ");

    // 否定が後ろに続くときも先頭助詞で直前語の格を判定する
    let role = if hira.starts_with("より") || hira.starts_with("から") {
        Some(SemanticRole::Source)
    } else if hira.starts_with("は") || hira.starts_with("が") {
        Some(SemanticRole::Subject)
    } else if hira.starts_with("を") {
        Some(SemanticRole::Object)
    } else if hira.starts_with("に") || hira.starts_with("へ") {
        Some(SemanticRole::Recipient)
    } else if hira.starts_with("の") {
        Some(SemanticRole::Modifier)
    } else if hira.starts_with("で") || hira.starts_with("と") {
        Some(SemanticRole::Instrument)
    } else {
        None
    };
    (role, has_neg)
}

fn is_en_stop(w: &str) -> bool {
    matches!(
        w,
        "the" | "a" | "an" | "is" | "are" | "was" | "were" | "be" | "been" | "being"
            | "do" | "does" | "did" | "have" | "has" | "had" | "will" | "would" | "could"
            | "should" | "can" | "may" | "might" | "this" | "that" | "these" | "those"
            | "it" | "its" | "i" | "you" | "we" | "they" | "me" | "my" | "your" | "our"
            | "please" | "tell" | "explain" | "what" | "who" | "where" | "when" | "why" | "how"
    )
}

fn is_en_verb_hint(w: &str) -> bool {
    matches!(
        w,
        "bit" | "bite" | "bites" | "ate" | "eat" | "eats" | "chased" | "chase" | "chases"
            | "gave" | "give" | "gives" | "sent" | "send" | "sends" | "killed" | "kill" | "kills"
            | "helped" | "help" | "helps" | "beat" | "beats" | "defeated" | "defeat"
            | "loves" | "loved" | "love" | "hates" | "hated" | "hate" | "built" | "build"
            | "created" | "create" | "made" | "make" | "caused" | "cause" | "causes"
            | "faster" | "slower" | "bigger" | "smaller" | "larger" | "greater" | "better" | "worse"
            | "higher" | "lower" | "longer" | "shorter" | "older" | "younger" | "stronger" | "weaker"
    ) || (w.len() >= 5 && (w.ends_with("ed") || w.ends_with("ing")))
}

/// 任意の日本語／英語テキストから決定論的・O(L) で構造的役割バインディング列を抽出する（最大 32 件）。
pub fn extract_role_bindings(text: &str) -> Vec<RoleBinding> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let has_cjk = trimmed.chars().any(is_cjk_char);
    let mut bindings: Vec<RoleBinding> = Vec::with_capacity(16);

    if has_cjk {
        let segs = segment_japanese_runs(trimmed);
        let mut order: u8 = 0;
        let mut last_content_idx: Option<usize> = None;
        for (i, seg) in segs.iter().enumerate() {
            match seg {
                SegKind::Content(word) => {
                    // 直後のひらがな連鎖から助詞・否定を判定
                    let next_hira = match segs.get(i + 1) {
                        Some(SegKind::Hira(h)) => Some(h.as_str()),
                        _ => None,
                    };
                    let mut negated = false;
                    let role = if let Some(h) = next_hira {
                        let (r, neg) = classify_ja_particle(h);
                        negated = neg;
                        if let Some(rr) = r {
                            rr
                        } else if segs.get(i + 2).is_none()
                            || matches!(segs.get(i + 2), Some(SegKind::Punct))
                        {
                            SemanticRole::Predicate
                        } else {
                            SemanticRole::Modifier
                        }
                    } else if segs.get(i + 1).is_none()
                        || matches!(segs.get(i + 1), Some(SegKind::Punct))
                    {
                        SemanticRole::Predicate
                    } else {
                        SemanticRole::Modifier
                    };
                    let h = term_role_hash(word);
                    bindings.push(RoleBinding {
                        term_hash: h,
                        role: role as u8,
                        order_idx: order,
                    });
                    if negated {
                        bindings.push(RoleBinding {
                            term_hash: h,
                            role: SemanticRole::Negated as u8,
                            order_idx: order,
                        });
                    }
                    last_content_idx = Some(bindings.len() - 1);
                    order = order.saturating_add(1);
                    if bindings.len() >= 32 {
                        break;
                    }
                }
                SegKind::Hira(h) => {
                    // 単独のひらがな否定が直前の内容語に掛かる場合
                    let (_, neg) = classify_ja_particle(h);
                    if neg
                        && let Some(prev_idx) = last_content_idx
                        && bindings.len() < 32
                    {
                        let prev = bindings[prev_idx];
                        if prev.role != SemanticRole::Negated as u8 {
                            bindings.push(RoleBinding {
                                term_hash: prev.term_hash,
                                role: SemanticRole::Negated as u8,
                                order_idx: prev.order_idx,
                            });
                        }
                    }
                }
                SegKind::Punct => {
                    last_content_idx = None;
                }
            }
        }
    } else {
        // 英語: 前置詞・否定語・動詞位置（SVO）から役割を割り当て
        let words: Vec<String> = trimmed
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
            .filter(|s| !s.is_empty())
            .map(|s| s.to_lowercase())
            .collect();
        let mut order: u8 = 0;
        let mut seen_predicate = false;
        let mut pending_role: Option<SemanticRole> = None;
        let mut neg_window: u8 = 0;

        for (i, w) in words.iter().enumerate() {
            if matches!(w.as_str(), "not" | "no" | "never" | "without") || w.ends_with("n't") {
                neg_window = 2;
                continue;
            }
            if matches!(w.as_str(), "than" | "from") {
                pending_role = Some(SemanticRole::Source);
                continue;
            }
            if matches!(w.as_str(), "to" | "for" | "into" | "toward" | "towards") {
                pending_role = Some(SemanticRole::Recipient);
                continue;
            }
            if matches!(w.as_str(), "by") {
                pending_role = Some(SemanticRole::Subject);
                continue;
            }
            if matches!(w.as_str(), "of") {
                pending_role = Some(SemanticRole::Modifier);
                continue;
            }
            if matches!(w.as_str(), "with" | "in" | "on" | "at" | "through" | "using") {
                pending_role = Some(SemanticRole::Instrument);
                continue;
            }
            if is_en_stop(w) {
                continue;
            }

            let role = if let Some(pr) = pending_role.take() {
                pr
            } else if !seen_predicate && is_en_verb_hint(w) && order > 0 {
                seen_predicate = true;
                SemanticRole::Predicate
            } else if !seen_predicate && order == 0 {
                SemanticRole::Subject
            } else if !seen_predicate {
                // 英語 3 語 SVO（例: "dog chases cat"）の中央語を述語扱い
                let remaining_content = words[i + 1..].iter().filter(|x| !is_en_stop(x)).count();
                if order == 1 && remaining_content >= 1 {
                    seen_predicate = true;
                    SemanticRole::Predicate
                } else {
                    SemanticRole::Subject
                }
            } else {
                SemanticRole::Object
            };

            let h = term_role_hash(w);
            bindings.push(RoleBinding {
                term_hash: h,
                role: role as u8,
                order_idx: order,
            });
            if neg_window > 0 && bindings.len() < 32 {
                bindings.push(RoleBinding {
                    term_hash: h,
                    role: SemanticRole::Negated as u8,
                    order_idx: order,
                });
                neg_window -= 1;
            }
            order = order.saturating_add(1);
            if bindings.len() >= 32 {
                break;
            }
        }
    }

    bindings
}

/// 1 語ハッシュから決定論的な `±1` の疎超次元ベクトル成分を `out` へ巡回シフト付きで加算する。
fn accumulate_shifted_bipolar(acc: &mut [f64], hash: u64, shift: usize, weight: f64) {
    let dim = acc.len();
    if dim == 0 || !weight.is_finite() || weight == 0.0 {
        return;
    }
    // 1 語あたり 16 次元の疎な ±1 射影（高速かつ高次元でほぼ直交）
    let taps = 16_usize.min(dim);
    let mut state = hash ^ 0x6A09_E667_F3BC_C908_u64;
    for _ in 0..taps {
        state = splitmix64(state);
        let idx = ((state as usize) + shift) % dim;
        if (state >> 63) == 0 {
            acc[idx] += weight;
        } else {
            acc[idx] -= weight;
        }
    }
}

/// 有向隣接ペア `(a -> b)` の非可換 HDC バインド（巡回シフト付き要素積相当）を加算する。
fn accumulate_ordered_pair(acc: &mut [f64], a: u64, b: u64, weight: f64) {
    let dim = acc.len();
    if dim == 0 || !weight.is_finite() || weight == 0.0 {
        return;
    }
    // 非可換合成: a と b の順序を入れ替えると別ハッシュになる
    let pair_h = splitmix64(a.rotate_left(13) ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    accumulate_shifted_bipolar(acc, pair_h, 37, weight);
}

/// 役割バインディング列から第 2 層 HDC 構造座標ベクトル（長さ `struct_dim`, L2 正規化済み）を生成する。
pub fn compute_hdc_structure_vector(bindings: &[RoleBinding], struct_dim: usize) -> Vec<f32> {
    if struct_dim == 0 || bindings.is_empty() {
        return vec![0.0_f32; struct_dim];
    }
    let mut acc = vec![0.0_f64; struct_dim];
    let mut ordered_terms: Vec<(u8, u64)> = Vec::with_capacity(bindings.len());

    for &b in bindings {
        let role = SemanticRole::from_u8(b.role);
        accumulate_shifted_bipolar(&mut acc, b.term_hash, role.shift(), role.weight());
        if role != SemanticRole::Negated
            && ordered_terms.last().is_none_or(|&(oi, _)| oi != b.order_idx)
        {
            ordered_terms.push((b.order_idx, b.term_hash));
        }
    }

    // 隣接する内容語の有向ペア（A -> B ≠ B -> A）を補助バインド
    for pair in ordered_terms.windows(2) {
        accumulate_ordered_pair(&mut acc, pair[0].1, pair[1].1, 0.70);
    }

    let mut out: Vec<f32> = acc.into_iter().map(|v| v as f32).collect();
    normalize_f32(&mut out);
    out
}

/// 文内 1-step 文脈平滑化付きの `k` 次元語彙地図ベクトル（第 1 層）を計算する。
///
/// 1 語ずつ単純加算するだけでなく、1 次重心との整合度で各語の重みを再調整することで、
/// 文脈に沿った主題概念を強調し、無関係な多義ノイズ語のぶれを減衰させる。
pub fn contextual_lex_subvector(lex: &Lexicon, weighted_features: &[(u64, f64)]) -> (Vec<f32>, f32) {
    let k = lex.k;
    if k == 0 || weighted_features.is_empty() {
        return (vec![0.0_f32; k], 0.0);
    }
    let mut items: Vec<(f64, Vec<f32>)> = Vec::with_capacity(weighted_features.len());
    let mut total_w = 0.0_f64;
    let mut matched_w = 0.0_f64;

    for &(h, w) in weighted_features {
        if !w.is_finite() || w == 0.0 {
            continue;
        }
        let aw = w.abs();
        total_w += aw;
        if let Some(coords) = lex.lookup_coords(h) {
            matched_w += aw;
            items.push((w, coords));
        }
    }

    let cov = if total_w > 0.0 {
        (matched_w / total_w).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    if items.is_empty() {
        return (vec![0.0_f32; k], cov);
    }

    // Step 1: 1 次重心ベクトル
    let mut pass1 = vec![0.0_f64; k];
    for (w, coords) in &items {
        for (a, &c) in pass1.iter_mut().zip(coords.iter()) {
            *a += *w * f64::from(c);
        }
    }
    let mut centroid: Vec<f32> = pass1.into_iter().map(|v| v as f32).collect();
    normalize_f32(&mut centroid);

    // 語が 2 語以下なら 1 次重心をそのまま返す
    if items.len() <= 2 {
        return (centroid, cov);
    }

    // Step 2: 文脈整合度（各語と 1 次重心のコサイン類似度）による 1-step 文内平滑化
    let mut pass2 = vec![0.0_f64; k];
    for (w, coords) in &items {
        let coh = cosine_similarity(&centroid, coords).max(0.0);
        let adj_w = *w * (0.55 + 0.45 * f64::from(coh));
        for (a, &c) in pass2.iter_mut().zip(coords.iter()) {
            *a += adj_w * f64::from(c);
        }
    }
    let mut out: Vec<f32> = pass2.into_iter().map(|v| v as f32).collect();
    normalize_f32(&mut out);
    (out, cov)
}

/// 役割バインディング列が「主語（Subject）」と「対象（Object / Source / Recipient）」の
/// 2 項関係を持つか（主客逆転・比較方向逆転が起こり得る構造か）を返す。
pub fn has_binary_relation(bindings: &[RoleBinding]) -> bool {
    let has_subj = bindings
        .iter()
        .any(|b| b.role == SemanticRole::Subject as u8);
    let has_target = bindings.iter().any(|b| {
        matches!(
            SemanticRole::from_u8(b.role),
            SemanticRole::Object | SemanticRole::Source | SemanticRole::Recipient
        )
    });
    has_subj && has_target
}

/// 2 項関係の役割（`Subject` と `Object / Source / Recipient`）および対応する語順を入れ替えた
/// 役割バインディング列（Role-Swap Probe 用）を生成する。
///
/// 「元のクエリ構造より、主客を入れ替えたクエリ構造の方が候補に圧倒的に一致する」場合だけを
/// 数学的に主客逆転・比較方向逆転として検出でき、通常の言い換えでの誤爆をゼロに抑える。
pub fn swap_binary_roles(bindings: &[RoleBinding]) -> Option<Vec<RoleBinding>> {
    let subj_idx = bindings
        .iter()
        .position(|b| b.role == SemanticRole::Subject as u8)?;
    let target_idx = bindings.iter().position(|b| {
        matches!(
            SemanticRole::from_u8(b.role),
            SemanticRole::Object | SemanticRole::Source | SemanticRole::Recipient
        )
    })?;
    if bindings[subj_idx].term_hash == bindings[target_idx].term_hash {
        return None;
    }
    let mut swapped = bindings.to_vec();
    let subj_hash = swapped[subj_idx].term_hash;
    let target_hash = swapped[target_idx].term_hash;
    swapped[subj_idx].term_hash = target_hash;
    swapped[target_idx].term_hash = subj_hash;
    Some(swapped)
}

/// 3 層幾何学ベクトル `[第1層: 語彙地図 | 第2層: HDC 役割バインド | 第3層: 厳密表層ハッシュ]` を生成する。
pub fn build_three_layer_vector(
    weighted_features: &[(u64, f64)],
    role_bindings: &[RoleBinding],
    dimensions: usize,
    lex: Option<&Lexicon>,
    hashed_fn: impl Fn(&[(u64, f64)], usize) -> Vec<f32>,
) -> Vec<f32> {
    let lex_k = lex.map_or(0, |l| l.k);
    let layout = SemanticLayout::compute(dimensions, lex_k);
    let mut out = vec![0.0_f32; dimensions];

    // 第 1 層: 言語共通の意味座標（IDF 重みをそのまま活かした語彙地図座標）
    if layout.lex_dim > 0
        && let Some(l) = lex
    {
        let (lex_vec, lex_cov) = l.lex_subvector(weighted_features);
        let scale = l.lex_weight * lex_cov.sqrt();
        if scale > 0.0 {
            for (dst, &src) in out[layout.lex_range()]
                .iter_mut()
                .zip(lex_vec[..layout.lex_dim].iter())
            {
                *dst = src * scale;
            }
        }
    }

    // 第 2 層: HDC 役割バインド構造座標
    if layout.struct_dim > 0 && !role_bindings.is_empty() {
        let s_vec = compute_hdc_structure_vector(role_bindings, layout.struct_dim);
        let sw = struct_layer_weight();
        for (dst, &src) in out[layout.struct_range()].iter_mut().zip(s_vec.iter()) {
            *dst = src * sw;
        }
    }

    // 第 3 層: 厳密表層ハッシュ座標
    if layout.hash_dim > 0 {
        let h_vec = hashed_fn(weighted_features, layout.hash_dim);
        out[layout.hash_range()].copy_from_slice(&h_vec);
    }

    normalize_f32(&mut out);
    out
}

/// 3 層ベクトル同士の層別類似度 `(lex_sim, struct_sim, hash_sim)` をコピーゼロで算出する。
pub fn layer_similarities(a: &[f32], b: &[f32], layout: SemanticLayout) -> (f32, f32, f32) {
    if a.len() < layout.total_dim || b.len() < layout.total_dim {
        return (0.0, 0.0, 0.0);
    }
    let lex_sim = if layout.lex_dim > 0 {
        cosine_similarity(&a[layout.lex_range()], &b[layout.lex_range()])
    } else {
        0.0
    };
    let struct_sim = if layout.struct_dim > 0 {
        cosine_similarity(&a[layout.struct_range()], &b[layout.struct_range()])
    } else {
        0.0
    };
    let hash_sim = if layout.hash_dim > 0 {
        cosine_similarity(&a[layout.hash_range()], &b[layout.hash_range()])
    } else {
        0.0
    };
    (lex_sim, struct_sim, hash_sim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdc_role_binding_separates_japanese_subject_object_swap() {
        let b1 = extract_role_bindings("犬が人を噛んだ");
        let b2 = extract_role_bindings("人が犬を噛んだ");
        let b1_same = extract_role_bindings("犬が人を噛んだ");
        let v1 = compute_hdc_structure_vector(&b1, 256);
        let v2 = compute_hdc_structure_vector(&b2, 256);
        let v1_same = compute_hdc_structure_vector(&b1_same, 256);

        let sim_same = cosine_similarity(&v1, &v1_same);
        let sim_swap = cosine_similarity(&v1, &v2);
        assert!((sim_same - 1.0).abs() < 1e-5);
        assert!(
            sim_swap < 0.45,
            "subject/object swap should be clearly separated: sim_swap={sim_swap}"
        );
    }

    #[test]
    fn hdc_role_binding_separates_comparison_direction_and_english_svo() {
        let ja_a = compute_hdc_structure_vector(&extract_role_bindings("PythonはRustより遅い"), 256);
        let ja_b = compute_hdc_structure_vector(&extract_role_bindings("RustはPythonより遅い"), 256);
        let sim_ja = cosine_similarity(&ja_a, &ja_b);
        assert!(
            sim_ja < 0.50,
            "comparison direction swap should separate: sim_ja={sim_ja}"
        );

        let en_a = compute_hdc_structure_vector(&extract_role_bindings("The dog bit the man"), 256);
        let en_b = compute_hdc_structure_vector(&extract_role_bindings("The man bit the dog"), 256);
        let sim_en = cosine_similarity(&en_a, &en_b);
        assert!(
            sim_en < 0.45,
            "English SVO swap should separate: sim_en={sim_en}"
        );
    }

    #[test]
    fn layout_allocates_three_clean_non_overlapping_layers() {
        let l1024 = SemanticLayout::compute(1024, 128);
        assert_eq!(l1024.lex_dim, 128);
        assert_eq!(l1024.struct_dim, 256);
        assert_eq!(l1024.hash_dim, 640);
        assert_eq!(l1024.lex_dim + l1024.struct_dim + l1024.hash_dim, 1024);

        let l256_nolex = SemanticLayout::compute(256, 0);
        assert_eq!(l256_nolex.lex_dim, 0);
        assert_eq!(l256_nolex.struct_dim, 85);
        assert_eq!(l256_nolex.hash_dim, 171);
    }

    #[test]
    fn role_swap_probe_matches_reversed_sentence_much_stronger_than_normal() {
        let q = extract_role_bindings("人が犬を噛んだ");
        let cand = extract_role_bindings("犬が人を噛んだ");
        let q_swapped = swap_binary_roles(&q).expect("should detect binary relation");

        let v_q = compute_hdc_structure_vector(&q, 256);
        let v_q_swap = compute_hdc_structure_vector(&q_swapped, 256);
        let v_cand = compute_hdc_structure_vector(&cand, 256);

        let sim_normal = cosine_similarity(&v_q, &v_cand);
        let sim_swapped = cosine_similarity(&v_q_swap, &v_cand);
        assert!(
            sim_swapped >= 0.90 && sim_swapped > sim_normal + 0.40,
            "role swap probe should lock onto reversed candidate: normal={sim_normal}, swapped={sim_swapped}"
        );
    }
}
