//! Cancellation-Drip（トークン干渉・打ち消し導出エンジン）。
//!
//! ユーザーの Dynamic-Idea 干渉則（$x = u - v$）と数理論理学の導出（Resolution）を
//! 純 Rust・非 Top-K・非 Softmax・決定論で統合する:
//!
//! 1. 質問 $Q$ を未解決トークン集合 $R_0$ へ分解する
//! 2. 知識ノード内の各命題（文）$s$ と干渉させ、共通トークンを打ち消す（$u - v = 0$）
//! 3. 打ち消されずに残った知識側の差分（新情報）を「中間項 $B$」または「最終結論 $C$」として抽出する
//! 4. 質問側の未解決項 $R_t$ が残っている場合は、中間項 $B$ ＋ 未解決項 $R_t$ を次ホップへ投下して
//!    $B$ を打ち消しながら 2〜N ホップの連鎖導出を行う
//! 5. 打ち消しが前進しない／証拠が足りない場合は推測せず `Break` を返す

use std::collections::BTreeSet;

use serde::Serialize;

/// 1 ステップのトークン打ち消しトレース。
#[derive(Debug, Clone, Serialize)]
pub struct CancellationStep {
    pub hop: usize,
    pub db_name: String,
    pub node_id: u32,
    pub cancelled_terms: Vec<String>,
    pub bridge_or_conclusion_terms: Vec<String>,
    pub remaining_query_terms: Vec<String>,
    pub evidence_sentence: String,
}

/// Cancellation-Drip による導出結果。
#[derive(Debug, Clone, Serialize)]
pub struct CancellationOutcome {
    pub solved: bool,
    pub hops: usize,
    pub conclusion_sentence: String,
    pub conclusion_diff_terms: Vec<String>,
    pub remaining_terms: Vec<String>,
    pub trace: Vec<CancellationStep>,
}

/// 環境変数 `LOOPE_CANCEL_DRIP` が有効かを返す（既定は無効で既存動作を変えない）。
pub fn cancel_drip_enabled() -> bool {
    matches!(
        std::env::var("LOOPE_CANCEL_DRIP").as_deref(),
        Ok("1" | "on" | "true" | "yes")
    )
}

#[inline]
fn is_kanji(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c) || c == '々'
}

#[inline]
fn is_katakana(c: char) -> bool {
    ('\u{30A0}'..='\u{30FF}').contains(&c)
}

fn is_query_question_word(w: &str) -> bool {
    matches!(
        w,
        "何" | "誰" | "いつ" | "どこ" | "なぜ" | "どう" | "どれ" | "いくら" | "いくつ"
            | "何メートル" | "何人" | "何年" | "意味" | "教え" | "教えて" | "方法"
            | "what" | "who" | "where" | "when" | "why" | "how" | "which" | "much" | "many"
            | "is" | "are" | "was" | "were" | "do" | "does" | "did" | "can" | "could"
            | "should" | "would" | "will" | "the" | "a" | "an" | "of" | "in" | "on" | "at"
            | "to" | "for" | "with" | "from" | "by" | "about" | "and" | "or" | "that" | "this"
            | "it" | "its" | "you" | "your" | "we" | "our" | "they" | "their" | "me" | "my"
            | "please" | "tell" | "explain" | "give" | "describe" | "define"
    )
}

/// テキストから打ち消し演算用の内容語トークン列（出現順・重複除去）を O(L) で抽出する。
pub fn extract_cancel_terms(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut i = 0_usize;

    let mut push_term = |raw: String| {
        let norm = raw.trim().to_lowercase();
        if norm.is_empty() || is_query_question_word(&norm) {
            return;
        }
        // 単一 ASCII 文字や長すぎる記号列を除外
        if norm.is_ascii() && norm.len() < 2 && !norm.chars().all(|c| c.is_ascii_digit()) {
            return;
        }
        if seen.insert(norm.clone()) {
            out.push(norm);
        }
    };

    while i < chars.len() {
        let c = chars[i];
        if is_kanji(c) {
            let start = i;
            i += 1;
            while i < chars.len() && is_kanji(chars[i]) {
                i += 1;
            }
            push_term(chars[start..i].iter().collect());
        } else if is_katakana(c) {
            let start = i;
            i += 1;
            while i < chars.len() && (is_katakana(chars[i]) || chars[i] == 'ー') {
                i += 1;
            }
            push_term(chars[start..i].iter().collect());
        } else if c.is_ascii_alphanumeric() {
            let start = i;
            i += 1;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric()
                    || chars[i] == '.'
                    || chars[i] == ','
                    || chars[i] == '-'
                    || chars[i] == '%'
                    || chars[i] == '_')
            {
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            let trimmed = s.trim_matches(|ch| matches!(ch, '.' | ',' | '-')).to_string();
            push_term(trimmed);
        } else {
            i += 1;
        }
    }
    out
}

/// 本文を命題（文）単位へ決定論的に分割する。
pub fn split_propositions(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if c == '\n' {
            let s = cur.trim();
            if s.chars().count() >= 4 {
                out.push(s.to_string());
            }
            cur.clear();
            continue;
        }
        cur.push(c);
        let is_ja_end = matches!(c, '。' | '！' | '？');
        let is_en_end = matches!(c, '.' | '!' | '?')
            && chars
                .get(i + 1)
                .is_none_or(|&n| n.is_whitespace() || n == '"' || n == ')');
        if is_ja_end || is_en_end {
            let s = cur.trim();
            if s.chars().count() >= 4 {
                out.push(s.to_string());
            }
            cur.clear();
        }
    }
    let tail = cur.trim();
    if tail.chars().count() >= 4 {
        out.push(tail.to_string());
    }
    out
}

/// 未解決要求項 `remaining` と 1 つの命題文 `proposition` を干渉（打ち消し）させた評価結果。
#[derive(Debug, Clone)]
pub struct InterferenceResult {
    pub proposition: String,
    /// `remaining` のうちこの命題で打ち消された項（$u - v = 0$）。
    pub cancelled: Vec<String>,
    /// 命題側に含まれるが質問側（既知語 `known`）に無い差分項（新情報＝中間項または結論）。
    pub diff_terms: Vec<String>,
    /// 打ち消し後にまだ残る未解決要求項。
    pub next_remaining: Vec<String>,
    /// 打ち消しスコア（打ち消し数 + 差分情報有無 + 簡潔さ）。
    pub score: f32,
}

/// 1 命題と現在の未解決トークン集合の干渉を計算する。
pub fn interfere_proposition(
    remaining: &[String],
    known_terms: &BTreeSet<String>,
    proposition: &str,
) -> Option<InterferenceResult> {
    let prop_terms = extract_cancel_terms(proposition);
    if prop_terms.is_empty() || remaining.is_empty() {
        return None;
    }
    let prop_set: BTreeSet<&str> = prop_terms.iter().map(String::as_str).collect();
    let mut cancelled = Vec::new();
    let mut next_remaining = Vec::new();
    for r in remaining {
        // 消してよいのは同じ語だけ。語彙地図の近さや部分一致で消すと、
        // 「パリ」と「東京」、「京都」と「東京都」が同じ物として扱われ誤答になる。
        let matched = prop_set.contains(r.as_str());
        if matched {
            cancelled.push(r.clone());
        } else {
            next_remaining.push(r.clone());
        }
    }
    if cancelled.is_empty() {
        return None;
    }

    let cancelled_set: BTreeSet<&str> = cancelled.iter().map(String::as_str).collect();
    let diff_terms: Vec<String> = prop_terms
        .iter()
        .filter(|t| {
            !known_terms.contains(t.as_str())
                && !cancelled_set.contains(t.as_str())
                && !cancelled
                    .iter()
                    .any(|c| c.chars().count() >= 2 && (t.contains(c.as_str()) || c.contains(t.as_str())))
        })
        .cloned()
        .collect();

    let cancel_ratio = cancelled.len() as f32 / remaining.len().max(1) as f32;
    let has_new_info = if diff_terms.is_empty() { 0.0 } else { 0.25 };
    // 1 文が簡潔で核心に近いほど高スコア
    let conciseness = (1.0 / (1.0 + (prop_terms.len() as f32 / 14.0))).clamp(0.2, 1.0);
    // URL・出典メタ行（例: "Wikipedia page: https://..."）を本体説明文より低く抑える
    let lower_p = proposition.to_lowercase();
    let meta_penalty = if lower_p.contains("http://")
        || lower_p.contains("https://")
        || lower_p.starts_with("wikipedia")
        || lower_p.starts_with("参考文献")
        || lower_p.starts_with("source:")
        || lower_p.starts_with("references:")
    {
        0.38_f32
    } else {
        0.0_f32
    };
    let score = (cancel_ratio * 0.65 + has_new_info + conciseness * 0.10 - meta_penalty).max(0.0);

    Some(InterferenceResult {
        proposition: proposition.to_string(),
        cancelled,
        diff_terms,
        next_remaining,
        score,
    })
}

/// 記事本文全体から、未解決項 `remaining` を最もよく打ち消し、かつ差分結論を持つ命題を選ぶ。
pub fn best_interference_in_body(
    remaining: &[String],
    known_terms: &BTreeSet<String>,
    body: &str,
) -> Option<InterferenceResult> {
    let props = split_propositions(body);
    let mut best: Option<InterferenceResult> = None;
    for (idx, p) in props.into_iter().enumerate() {
        if let Some(mut res) = interfere_proposition(remaining, known_terms, &p) {
            // 先頭の定義文・主回答文に穏やかな位置ボーナスを付与
            if idx == 0 {
                res.score += 0.05;
            }
            if best
                .as_ref()
                .is_none_or(|b| res.score > b.score || (res.score == b.score && res.cancelled.len() > b.cancelled.len()))
            {
                best = Some(res);
            }
        }
    }
    best
}

/// 導出トレースから人間が読みやすい簡潔な結論テキストを組み立てる。
pub fn format_cancellation_answer(outcome: &CancellationOutcome) -> String {
    if !outcome.solved || outcome.conclusion_sentence.is_empty() {
        return String::new();
    }
    if outcome.trace.len() <= 1 {
        return outcome.conclusion_sentence.clone();
    }
    let chain: Vec<&str> = outcome
        .trace
        .iter()
        .map(|s| s.evidence_sentence.as_str())
        .collect();
    format!(
        "{}\n[導出経路: {}]",
        outcome.conclusion_sentence,
        chain.join(" → ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_hop_cancellation_extracts_diff_conclusion() {
        let q_terms = extract_cancel_terms("富士山の標高は何メートルですか？");
        let known: BTreeSet<String> = q_terms.iter().cloned().collect();
        let body = "富士山は日本の最高峰です。富士山の標高は3,776メートルです。静岡県と山梨県にまたがります。";
        let res = best_interference_in_body(&q_terms, &known, body).expect("should match");
        assert!(res.cancelled.iter().any(|t| t == "富士山"));
        assert!(res.cancelled.iter().any(|t| t == "標高"));
        assert!(res.diff_terms.iter().any(|t| t.contains("3,776")));
        assert!(res.proposition.contains("3,776"));
    }

    #[test]
    fn two_hop_cancellation_chains_bridge_term_to_final_conclusion() {
        // 質問: 「日本の首都の人口は？」 -> {日本, 首都, 人口}
        let r0 = extract_cancel_terms("日本の首都の人口は？");
        let mut known: BTreeSet<String> = r0.iter().cloned().collect();

        // Hop 1: 「日本の首都は東京です。」 -> 日本・首都を打ち消し、中間項「東京」を得る
        let hop1 = best_interference_in_body(&r0, &known, "日本の首都は東京です。").unwrap();
        assert!(hop1.cancelled.contains(&"日本".to_string()));
        assert!(hop1.cancelled.contains(&"首都".to_string()));
        assert!(hop1.diff_terms.contains(&"東京".to_string()));
        assert_eq!(hop1.next_remaining, vec!["人口".to_string()]);

        // Hop 2 要求: 中間項「東京」 + 未解決「人口」
        let mut r1 = hop1.diff_terms.clone();
        r1.extend(hop1.next_remaining.clone());
        for t in &r1 {
            known.insert(t.clone());
        }
        let hop2 = best_interference_in_body(&r1, &known, "東京の人口は約1400万人です。").unwrap();
        assert!(hop2.next_remaining.is_empty(), "all query terms should cancel out");
        assert!(hop2.diff_terms.iter().any(|t| t.contains("1400")));
    }
}
