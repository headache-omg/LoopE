//! UniDic（形態素解析）で日本語の語の原形と、否定がかかる範囲を決める。
//!
//! - 内容語: 名詞（普通名詞・固有名詞）、形状詞、形容詞（一般）、動詞（一般）。キーは原形の表記（orthBase）
//! - 接頭辞「不・非・無・未」は次の内容語の符号を反転する（不必要 = 必要の反対）
//! - 否定: 内容語の後に続く機能語の並び（助動詞・係助詞・格助詞「が」「と」・接続助詞・非自立の動詞と形容詞）の中の
//!   「ない」「ず（ぬ・ん）」「無い」の数を数え、奇数なら反転する。「〜なければならない」「〜なくてはいけない」は
//!   否定が 2 つなので反転しない（二重否定）。次の内容語・句読点で範囲は終わる
//! - 英数字の語は Impavid と同じ規則（`crate::polarity::signed_surface`）に任せる
use std::borrow::Cow;

use lindera::dictionary::load_dictionary;
use lindera::mode::Mode;
use lindera::segmenter::Segmenter;

pub struct Ja {
    seg: Segmenter,
}

struct Tok {
    pos1: String,
    pos2: String,
    base: String,
    surface: String,
}

impl Ja {
    pub fn new() -> Self {
        Self { seg: Segmenter::new(Mode::Normal, load_dictionary("embedded://unidic").expect("unidic"), None) }
    }

    fn toks(&self, text: &str) -> Vec<Tok> {
        let Ok(ts) = self.seg.segment(Cow::Owned(text.to_string())) else { return Vec::new() };
        ts.into_iter()
            .map(|mut t| {
                let surface = t.surface.to_string();
                let d = t.details();
                let g = |i: usize| d.get(i).map(|s| s.to_string()).unwrap_or_default();
                let base = if d.len() > 10 && g(10) != "*" { g(10) } else { surface.clone() };
                Tok { pos1: g(0), pos2: g(1), base, surface }
            })
            .collect()
    }

    /// 文 → (語の原形, 符号) の列。英数字の語も含む（Impavid と同じ規則）
    pub fn signed_words(&self, text: &str, negation: bool) -> Vec<(String, i8)> {
        let toks = self.toks(text);
        let content = |t: &Tok| {
            !t.surface.chars().all(|c| c.is_ascii())
                && match t.pos1.as_str() {
                    "名詞" => t.pos2 == "普通名詞" || t.pos2 == "固有名詞",
                    "形状詞" => t.pos2 == "一般",
                    "形容詞" | "動詞" => t.pos2 == "一般",
                    _ => false,
                }
        };
        let negator = |t: &Tok| (t.pos1 == "助動詞" && matches!(t.base.as_str(), "ない" | "ぬ" | "ず")) || (t.pos1 == "形容詞" && t.pos2 == "非自立可能" && t.base == "ない");
        // 格助詞は「が」「と」と、「では／でも」の「で」だけ否定の範囲に入れる
        let in_scope = |i: usize| {
            let t = &toks[i];
            match t.pos1.as_str() {
                "助動詞" | "接尾辞" => true,
                "助詞" => {
                    t.pos2 == "係助詞"
                        || t.pos2 == "接続助詞"
                        || (t.pos2 == "格助詞" && (t.surface == "が" || t.surface == "と"))
                        || (t.pos2 == "格助詞" && t.surface == "で" && toks.get(i + 1).is_some_and(|n| n.pos2 == "係助詞"))
                }
                "動詞" | "形容詞" => t.pos2 == "非自立可能",
                _ => false,
            }
        };
        let mut out = Vec::new();
        let mut i = 0;
        while i < toks.len() {
            // 句: 接頭辞・内容語・接尾辞の連続（複合語「アルコール飲料」「不安定性」は 1 つの句）
            if !(content(&toks[i]) || toks[i].pos1 == "接頭辞") {
                i += 1;
                continue;
            }
            let mut words: Vec<(String, i8)> = Vec::new();
            let mut flip = false;
            let phrase_start = i;
            while i < toks.len() && (content(&toks[i]) || toks[i].pos1 == "接頭辞" || (toks[i].pos1 == "接尾辞" && !words.is_empty())) {
                let t = &toks[i];
                if t.pos1 == "接頭辞" {
                    flip = matches!(t.base.as_str(), "不" | "非" | "無" | "未");
                } else if t.pos1 != "接尾辞" {
                    words.push((t.base.clone(), if flip { -1 } else { 1 }));
                    flip = false;
                }
                i += 1;
                // 動詞・形容詞は活用語尾の後に機能語が続くので、句はそこで終わる
                if matches!(t.pos1.as_str(), "動詞" | "形容詞") {
                    break;
                }
            }
            // 複合語そのもの（「非アルコール飲料」）も 1 語として引く（Impavid の 1 語・コーパス空間の語に当たる）
            if i - phrase_start >= 2 {
                let joined: String = toks[phrase_start..i].iter().filter(|t| t.pos1 != "接尾辞").map(|t| t.surface.as_str()).collect();
                words.push((joined, 1));
            }
            if negation {
                let mut n = 0;
                let mut j = i;
                while j < toks.len() && in_scope(j) {
                    n += usize::from(negator(&toks[j]));
                    j += 1;
                }
                if n % 2 == 1 {
                    for w in &mut words {
                        w.1 = -w.1;
                    }
                }
            }
            out.extend(words);
        }
        out.extend(crate::polarity::signed_surface(text).into_iter().filter(|x| x.0 == 0).map(|(_, w, s)| (w, s)));
        out
    }
}
