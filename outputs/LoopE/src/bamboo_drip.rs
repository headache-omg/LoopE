//! Bamboo-Drip: 計算・推論「手法（スロット定義・安全算術式・解説テンプレート）」を通常の `LOOPEB04` DB に格納し、
//! 推論時は Attention-Drip v2 で手法ノードを引いたあと、クエリ中の数値・単位をスロットへ束縛して
//! CPU で厳密計算＋手順解説を実行するシンボリック計算層。
//!
//! - 鹿威し（ししおどし）ゲート: 必須スロットがすべて揃い、計算が有限値で成立したときのみ出力し、
//!   欠損・ゼロ除算・非有限値では推測せず `None` を返してフォールバック／`Break` する。
//! - 純 Rust・外部プロセス／eval ゼロ・完全決定論・`raw-mit/gsm8k_train.jsonl` からの自己検証付き自動蒸留に対応。

mod followup;
pub(crate) use followup::{explicit as explicit_transform, previous_operand};
pub use followup::apply as try_bamboo_result_followup;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::compiler::{NodeKind, SourceItem};

/// `LOOPEB04` ペイロード本文が Bamboo-Drip 手法定義であることを示すマジック行。
pub const BAMBOO_BODY_PREFIX: &str = "@BAMBOO_V1\n";

/// 手法が受け取る 1 つの数値スロット定義。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BambooSlot {
    /// 式中で参照する変数名（例: `"n0"`, `"r"`, `"rate"`）。
    pub var: String,
    /// 説明用の役割名（例: `"時給"`, `"minutes"`, `"半径"`）。
    pub role: String,
    /// クエリ中の数値の前後（±18文字）に出現しやすい単位・手がかり語。
    #[serde(default)]
    pub unit_hints: Vec<String>,
    /// 省略時の既定値（`None` なら必須スロット：欠損時は Bamboo ゲートが閉じる）。
    #[serde(default)]
    pub default_value: Option<f64>,
}

/// 計算の 1 ステップ定義。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BambooStep {
    pub var: String,
    pub expr: String,
    #[serde(default)]
    pub label: String,
}

/// DB ノード 1 件に埋め込む計算手法定義。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BambooMethod {
    pub name: String,
    pub lang: String,
    pub slots: Vec<BambooSlot>,
    pub steps: Vec<BambooStep>,
    pub result_var: String,
    /// `{n0}`, `{s0}`, `{result}` プレースホルダを持つ解説テンプレート。
    pub template: String,
}

/// Bamboo-Drip の実行結果。
#[derive(Debug, Clone)]
pub struct BambooExecution {
    pub method_name: String,
    pub result_value: f64,
    pub bindings: BTreeMap<String, f64>,
    pub explanation: String,
}

/// クエリから抽出した数値トークンとその前後文脈。
#[derive(Debug, Clone)]
pub struct ExtractedNumber {
    pub value: f64,
    pub raw: String,
    pub left_ctx: String,
    pub right_ctx: String,
    pub position: usize,
}

/// ペイロード本文が `@BAMBOO_V1` 手法ノードならデシリアライズして返す。
pub fn parse_bamboo_body(body: &str) -> Option<BambooMethod> {
    let rest = body.strip_prefix(BAMBOO_BODY_PREFIX)?;
    serde_json::from_str::<BambooMethod>(rest.trim()).ok()
}

/// `BambooMethod` を `LOOPEB04` のペイロード本文文字列へエンコードする。
pub fn encode_bamboo_body(method: &BambooMethod) -> String {
    let json = serde_json::to_string(method).unwrap_or_default();
    format!("{BAMBOO_BODY_PREFIX}{json}")
}

/// 全角数字・記号を半角へ正規化する。
fn normalize_digits_and_symbols(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.chars() {
        let mapped = match c {
            '０'..='９' => char::from_u32('0' as u32 + (c as u32 - '０' as u32)).unwrap_or(c),
            '．' => '.',
            '，' => ',',
            '％' => '%',
            '＋' => '+',
            '－' | '−' => '-',
            '×' | '＊' => '*',
            '（' => '(',
            '）' => ')',
            '＝' => '=',
            '＾' => '^',
            '÷' | '／' => '/',
            '￥' => '¥',
            _ => c,
        };
        out.push(mapped);
    }
    out
}

/// A complete date-shaped lookup key, including legacy full-width digits.
pub(crate) fn date_key(query: &str) -> Option<String> {
    if !query.trim_start().chars().next().is_some_and(|c| c.is_ascii_digit() || ('０'..='９').contains(&c)) {
        return None;
    }
    let key = normalize_digits_and_symbols(query.trim().trim_end_matches(['?', '？']));
    let separator = ['-', '/'].into_iter().find(|&c| key.contains(c))?;
    let mut parts = key.split(separator);
    let (Some(y), Some(m), Some(d), None) = (parts.next(), parts.next(), parts.next(), parts.next()) else { return None };
    (y.len() == 4 && (1..=2).contains(&m.len()) && (1..=2).contains(&d.len())
        && [y, m, d].iter().all(|v| v.bytes().all(|c| c.is_ascii_digit()))).then_some(key)
}

/// A complete numeric expression, optionally wrapped as a question. An invalid
/// expression is a recognized request with no result.
pub(crate) fn numeric_expression(query: &str) -> Option<Option<(String, f64)>> {
    let norm = normalize_digits_and_symbols(query).to_ascii_lowercase();
    let text = norm.trim().trim_end_matches(['?', '？']).trim_end();
    let text = text.strip_prefix("what is ").unwrap_or(text);
    let text = text.strip_suffix('は').or_else(|| text.strip_suffix('=')).unwrap_or(text).trim();
    if date_key(text).is_some() { return None; }
    if !text.bytes().all(|b| b.is_ascii_whitespace() || b.is_ascii_digit() || b".+-*/^()".contains(&b))
        || !text.bytes().any(|b| b"+-*/^".contains(&b))
        || !text.bytes().any(|b| b.is_ascii_digit()) { return None; }
    Some((text.len() <= 2048).then(|| eval_expr(text, &BTreeMap::new()).ok()).flatten()
        .map(|value| (text.to_owned(), value)))
}

/// クエリ文字列から数値リテラルと左右の単位文脈を決定論的に抽出する。
/// - カンマ区切り（`1,200`）、小数（`3.14`）、日本語桁単位（`3万` = 30000, `2千` = 2000）に対応。
pub fn extract_numbers_with_context(query: &str) -> Vec<ExtractedNumber> {
    let norm = normalize_digits_and_symbols(query);
    let chars: Vec<char> = norm.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0_usize;

    while i < n {
        let is_neg = chars[i] == '-'
            && i + 1 < n
            && chars[i + 1].is_ascii_digit()
            && (i == 0 || !chars[i - 1].is_ascii_alphanumeric());
        if chars[i].is_ascii_digit() || is_neg {
            let start = i;
            if is_neg {
                i += 1;
            }
            let mut num_str = String::new();
            if is_neg {
                num_str.push('-');
            }
            let mut has_dot = false;
            while i < n {
                let c = chars[i];
                if c.is_ascii_digit() {
                    num_str.push(c);
                    i += 1;
                } else if c == ','
                    && i + 3 < n
                    && chars[i + 1].is_ascii_digit()
                    && chars[i + 2].is_ascii_digit()
                    && chars[i + 3].is_ascii_digit()
                {
                    // 桁区切りカンマはスキップ
                    i += 1;
                } else if c == '.' && !has_dot && i + 1 < n && chars[i + 1].is_ascii_digit() {
                    has_dot = true;
                    num_str.push('.');
                    i += 1;
                } else {
                    break;
                }
            }
            let end = i;
            if let Ok(mut val) = num_str.parse::<f64>()
                && val.is_finite()
            {
                let mut ctx_end = end;
                // 直後に日本語の桁語（万 / 億 / 千）が付けばスケール適用
                if ctx_end < n {
                    match chars[ctx_end] {
                        '億' => {
                            val *= 100_000_000.0;
                            ctx_end += 1;
                        }
                        '万' => {
                            val *= 10_000.0;
                            ctx_end += 1;
                        }
                        '千' => {
                            val *= 1_000.0;
                            ctx_end += 1;
                        }
                        _ => {}
                    }
                }
                let left_start = start.saturating_sub(18);
                let right_end = (ctx_end + 18).min(n);
                let left_ctx: String = chars[left_start..start].iter().collect();
                let right_ctx: String = chars[ctx_end..right_end].iter().collect();
                let raw: String = chars[start..ctx_end].iter().collect();
                out.push(ExtractedNumber {
                    value: val,
                    raw,
                    left_ctx: left_ctx.to_lowercase(),
                    right_ctx: right_ctx.to_lowercase(),
                    position: start,
                });
            }
        } else {
            i += 1;
        }
    }
    out
}

/// 抽出した数値群を、単位ヒントの近接度（優先）＋出現順（フォールバック）で手法スロットへ束縛する。
/// 必須スロットを 1 つでも満たせない場合は `None`（鹿威しゲートで推測出力を防止）。
pub fn bind_slots(method: &BambooMethod, numbers: &[ExtractedNumber]) -> Option<BTreeMap<String, f64>> {
    let mut bindings: BTreeMap<String, f64> = BTreeMap::new();
    let mut used_nums: BTreeSet<usize> = BTreeSet::new();

    // Pass 1: 単位・文脈ヒントを持つスロットを高親和度の数値へ優先割り当て
    let mut hint_pairs: Vec<(usize, usize, i32)> = Vec::new();
    for (si, slot) in method.slots.iter().enumerate() {
        if slot.unit_hints.is_empty() {
            continue;
        }
        for (ni, num) in numbers.iter().enumerate() {
            let mut score = 0_i32;
            for hint in &slot.unit_hints {
                let h = hint.to_lowercase();
                if h.is_empty() {
                    continue;
                }
                // 直後（右文脈）に単位が空白以外を挟まず直結していれば最高スコア、
                // 助詞や別単位（例: 「gを水」）を挟む場合は弱スコアに落とす
                if let Some(pos) = num.right_ctx.find(&h) {
                    let prefix = &num.right_ctx[..pos];
                    let direct = prefix.chars().all(|c| c.is_whitespace() || c == '約');
                    let char_dist = prefix.chars().count() as i32;
                    score = score.max(if direct {
                        100
                    } else if char_dist <= 2 {
                        65
                    } else {
                        (45 - char_dist * 3).max(5)
                    });
                }
                // 直前（左文脈）にラベル語が空白以外を挟まず直結していれば最高スコア（例: 「食塩20g」「水180g」「時給1800円」）
                if let Some(pos) = num.left_ctx.rfind(&h) {
                    let suffix = &num.left_ctx[pos + h.len()..];
                    let direct = suffix
                        .chars()
                        .all(|c| c.is_whitespace() || matches!(c, '約' | '$' | '¥' | ':' | '：' | '='));
                    let char_dist = suffix.chars().count() as i32;
                    score = score.max(if direct {
                        100
                    } else if char_dist <= 2 {
                        70
                    } else {
                        (45 - char_dist * 3).max(5)
                    });
                }
            }
            if score > 0 {
                hint_pairs.push((si, ni, score));
            }
        }
    }
    hint_pairs.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)).then_with(|| a.1.cmp(&b.1)));
    let mut assigned_slots: BTreeSet<usize> = BTreeSet::new();
    for (si, ni, _) in hint_pairs {
        if assigned_slots.contains(&si) || used_nums.contains(&ni) {
            continue;
        }
        bindings.insert(method.slots[si].var.clone(), numbers[ni].value);
        assigned_slots.insert(si);
        used_nums.insert(ni);
    }

    // Pass 2: 未割り当てスロットへ残りの数値を出現順で割り当て
    for (si, slot) in method.slots.iter().enumerate() {
        if assigned_slots.contains(&si) {
            continue;
        }
        if let Some((ni, num)) = numbers
            .iter()
            .enumerate()
            .find(|(ni, _)| !used_nums.contains(ni))
        {
            bindings.insert(slot.var.clone(), num.value);
            assigned_slots.insert(si);
            used_nums.insert(ni);
        } else if let Some(def) = slot.default_value {
            bindings.insert(slot.var.clone(), def);
            assigned_slots.insert(si);
        } else {
            // 必須スロット不足 → 鹿威しゲートを閉じる
            return None;
        }
    }

    Some(bindings)
}

/// 純 Rust・安全な算術式評価器（再帰下降パーサ: +, -, *, /, ^, 括弧, 変数, 定数 pi/e, 基本関数）。
pub fn eval_expr(expr: &str, vars: &BTreeMap<String, f64>) -> Result<f64, String> {
    let tokens = tokenize_expr(expr)?;
    let mut parser = ExprParser {
        tokens: &tokens,
        pos: 0,
        vars,
        ops: 0,
    };
    let val = parser.parse_add_sub(0)?;
    if parser.pos != tokens.len() {
        return Err(format!("unexpected trailing token in expression: {expr}"));
    }
    if !val.is_finite() {
        return Err("non-finite arithmetic result".to_string());
    }
    Ok(val)
}

#[derive(Debug, Clone, PartialEq)]
enum ExprTok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
}

fn tokenize_expr(expr: &str) -> Result<Vec<ExprTok>, String> {
    let chars: Vec<char> = expr.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0_usize;
    while i < n {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '+' => {
                out.push(ExprTok::Plus);
                i += 1;
            }
            '-' => {
                out.push(ExprTok::Minus);
                i += 1;
            }
            '*' => {
                out.push(ExprTok::Star);
                i += 1;
            }
            '/' => {
                out.push(ExprTok::Slash);
                i += 1;
            }
            '^' => {
                out.push(ExprTok::Caret);
                i += 1;
            }
            '(' => {
                out.push(ExprTok::LParen);
                i += 1;
            }
            ')' => {
                out.push(ExprTok::RParen);
                i += 1;
            }
            ',' => {
                out.push(ExprTok::Comma);
                i += 1;
            }
            d if d.is_ascii_digit() || d == '.' => {
                let start = i;
                while i < n && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                let v = s
                    .parse::<f64>()
                    .map_err(|_| format!("invalid number literal: {s}"))?;
                out.push(ExprTok::Num(v));
            }
            a if a.is_ascii_alphabetic() || a == '_' => {
                let start = i;
                while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                out.push(ExprTok::Ident(s));
            }
            other => return Err(format!("unexpected character in expr: {other}")),
        }
    }
    Ok(out)
}

struct ExprParser<'a> {
    tokens: &'a [ExprTok],
    pos: usize,
    vars: &'a BTreeMap<String, f64>,
    ops: usize,
}

impl<'a> ExprParser<'a> {
    fn bump_op(&mut self) -> Result<(), String> {
        self.ops += 1;
        if self.ops > 256 {
            return Err("expression op limit exceeded".to_string());
        }
        Ok(())
    }

    fn peek(&self) -> Option<&ExprTok> {
        self.tokens.get(self.pos)
    }

    fn parse_add_sub(&mut self, depth: usize) -> Result<f64, String> {
        if depth > 32 {
            return Err("expression nesting limit exceeded".to_string());
        }
        let mut lhs = self.parse_mul_div(depth + 1)?;
        while let Some(tok) = self.peek() {
            match tok {
                ExprTok::Plus => {
                    self.pos += 1;
                    self.bump_op()?;
                    lhs += self.parse_mul_div(depth + 1)?;
                }
                ExprTok::Minus => {
                    self.pos += 1;
                    self.bump_op()?;
                    lhs -= self.parse_mul_div(depth + 1)?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul_div(&mut self, depth: usize) -> Result<f64, String> {
        let mut lhs = self.parse_unary(depth + 1)?;
        while let Some(tok) = self.peek() {
            match tok {
                ExprTok::Star => {
                    self.pos += 1;
                    self.bump_op()?;
                    lhs *= self.parse_unary(depth + 1)?;
                }
                ExprTok::Slash => {
                    self.pos += 1;
                    self.bump_op()?;
                    let rhs = self.parse_unary(depth + 1)?;
                    if rhs == 0.0 {
                        return Err("division by zero".to_string());
                    }
                    lhs /= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_pow(&mut self, depth: usize) -> Result<f64, String> {
        let base = self.parse_primary(depth + 1)?;
        if matches!(self.peek(), Some(ExprTok::Caret)) {
            self.pos += 1;
            self.bump_op()?;
            let exp = self.parse_unary(depth + 1)?;
            Ok(base.powf(exp))
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self, depth: usize) -> Result<f64, String> {
        if depth > 32 { return Err("expression nesting limit exceeded".into()); }
        match self.peek() {
            Some(ExprTok::Minus) => {
                self.pos += 1;
                self.bump_op()?;
                Ok(-self.parse_unary(depth + 1)?)
            }
            Some(ExprTok::Plus) => {
                self.pos += 1;
                self.parse_unary(depth + 1)
            }
            _ => self.parse_pow(depth),
        }
    }

    fn parse_primary(&mut self, depth: usize) -> Result<f64, String> {
        match self.peek().cloned() {
            Some(ExprTok::Num(v)) => {
                self.pos += 1;
                Ok(v)
            }
            Some(ExprTok::Ident(name)) => {
                self.pos += 1;
                if matches!(self.peek(), Some(ExprTok::LParen)) {
                    self.pos += 1;
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(ExprTok::RParen)) {
                        loop {
                            args.push(self.parse_add_sub(depth + 1)?);
                            if matches!(self.peek(), Some(ExprTok::Comma)) {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.peek(), Some(ExprTok::RParen)) {
                        return Err(format!("unclosed function call: {name}"));
                    }
                    self.pos += 1;
                    self.bump_op()?;
                    eval_builtin_fn(&name, &args)
                } else if let Some(&v) = self.vars.get(&name) {
                    Ok(v)
                } else {
                    match name.as_str() {
                        "pi" | "PI" => Ok(std::f64::consts::PI),
                        "e" | "E" => Ok(std::f64::consts::E),
                        _ => Err(format!("unbound variable: {name}")),
                    }
                }
            }
            Some(ExprTok::LParen) => {
                self.pos += 1;
                let v = self.parse_add_sub(depth + 1)?;
                if !matches!(self.peek(), Some(ExprTok::RParen)) {
                    return Err("unclosed parenthesis".to_string());
                }
                self.pos += 1;
                Ok(v)
            }
            _ => Err("unexpected end of expression".to_string()),
        }
    }
}

fn eval_builtin_fn(name: &str, args: &[f64]) -> Result<f64, String> {
    match (name, args) {
        ("sqrt", [x]) if *x >= 0.0 => Ok(x.sqrt()),
        ("abs", [x]) => Ok(x.abs()),
        ("round", [x]) => Ok(x.round()),
        ("floor", [x]) => Ok(x.floor()),
        ("ceil", [x]) => Ok(x.ceil()),
        ("min", [a, b]) => Ok(a.min(*b)),
        ("max", [a, b]) => Ok(a.max(*b)),
        _ => Err(format!("invalid function call {name} with {} args", args.len())),
    }
}

/// 浮動小数点ノイズ（`0.30000000000000004` など）を除去し、人間が読みやすい厳密表現へ整形する。
pub fn format_number(v: f64) -> String {
    if !v.is_finite() {
        return "NaN".to_string();
    }
    let rounded_int = v.round();
    if (v - rounded_int).abs() < 1e-9 && rounded_int.abs() < 1e15 {
        return format!("{}", rounded_int as i64);
    }
    let s = if v.abs() >= 100.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.4}")
    };
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

/// 既に束縛された変数マップを用いて Bamboo-Drip 手法を実行し、解説を生成する。
pub fn execute_bamboo_with_bindings(
    method: &BambooMethod,
    mut vars: BTreeMap<String, f64>,
) -> Option<BambooExecution> {
    for step in &method.steps {
        let val = eval_expr(&step.expr, &vars).ok()?;
        vars.insert(step.var.clone(), val);
    }
    let result_value = *vars.get(&method.result_var)?;
    if !result_value.is_finite() {
        return None;
    }
    vars.insert("result".to_string(), result_value);

    // テンプレート内の `{var}` をすべて厳密計算値へ置換
    let mut explanation = method.template.clone();
    for (k, &v) in &vars {
        let placeholder = format!("{{{k}}}");
        if explanation.contains(&placeholder) {
            explanation = explanation.replace(&placeholder, &format_number(v));
        }
    }

    Some(BambooExecution {
        method_name: method.name.clone(),
        result_value,
        bindings: vars,
        explanation,
    })
}

/// Bamboo-Drip 手法をクエリに対して実行し、厳密計算＋手順解説を生成する。
/// スロット不足や算術エラー時は `None` を返す（嘘の計算をしない）。
pub fn execute_bamboo_method(method: &BambooMethod, query: &str) -> Option<BambooExecution> {
    let numbers = extract_numbers_with_context(query);
    let vars = bind_slots(method, &numbers)?;
    execute_bamboo_with_bindings(method, vars)
}

pub(crate) fn is_bamboo_slot_override(query: &str) -> bool {
    let lower = query.trim().to_lowercase();
    query.chars().count() <= 64 && [
        "では", "じゃあ", "なら", "だったら", "の場合", "に変える", "にしたら",
        "what if", "how about", "instead", "if it is", "if it's", "change to",
    ]
    .iter()
    .any(|c| lower.contains(c))
}

/// マルチターン会話での「条件の一部差し替え」フォローアップ（例: 「では20年間なら？」「時給2000円なら？」）。
/// 前ターンの手法スロット束縛をベースに、今回の数値で該当スロットだけを上書き再計算する。
pub fn try_bamboo_slot_override(
    method: &BambooMethod,
    prev_bindings: &BTreeMap<String, f64>,
    query: &str,
) -> Option<BambooExecution> {
    if !is_bamboo_slot_override(query) {
        return None;
    }
    let numbers = extract_numbers_with_context(query);
    if numbers.is_empty() || numbers.len() > method.slots.len() {
        return None;
    }
    let mut merged = prev_bindings.clone();
    let replacements: BTreeMap<_, _> = if let Some(operands) = direct_unit_operands(method, &numbers) {
        if !roles_supported(method, "", &operands) { return None; }
        operands.into_iter().map(|(s,n)| (s.var.clone(), n.value)).collect()
    } else {
        // A single field can be implicit only when the turn supplies a bare
        // replacement. A stated different unit refers to a different problem.
        let [slot] = method.slots.as_slice() else { return None };
        let [number] = numbers.as_slice() else { return None };
        let left = number.left_ctx.trim().trim_end_matches([',', '、']).trim_end();
        let right = number.right_ctx.trim().trim_end_matches(['?', '？', '。']).trim_end();
        if !matches!(left, "" | "では" | "じゃあ" | "what if" | "how about" | "change to" | "if it is" | "if it's")
            || !matches!(right, "" | "なら" | "だったら" | "の場合" | "に変える" | "にしたら" | "instead") {
            return None;
        }
        BTreeMap::from([(slot.var.clone(), number.value)])
    };
    merged.extend(replacements);
    execute_bamboo_with_bindings(method, merged)
}

/// Bind all stated numbers by adjacent unit/role evidence. Both a number with
/// multiple candidate slots and two numbers for the same slot are ambiguous.
pub(crate) fn direct_unit_operands<'m,'q>(method: &'m BambooMethod, numbers: &'q [ExtractedNumber]) -> Option<Vec<(&'m BambooSlot, &'q ExtractedNumber)>> {
    let mut operands = Vec::new();
    let mut used = BTreeSet::new();
    for number in numbers {
        let mut candidates = method.slots.iter().filter(|slot| {
            slot.unit_hints.iter().any(|hint| {
                let hint = hint.trim().to_lowercase();
                !hint.is_empty() && (number.left_ctx.trim_end().ends_with(&hint)
                    || number.right_ctx.trim_start().starts_with(&hint))
            })
        });
        let slot = candidates.next()?;
        if candidates.next().is_some() || !used.insert(&slot.var) { return None; }
        operands.push((slot, number));
    }
    Some(operands)
}

/// Check the words attached to a bound quantity against the source method.
/// The same unit can measure different things. For example, an elapsed interval
/// in the problem is not necessarily the interval that the method multiplies.
pub(crate) fn roles_supported(
    method: &BambooMethod,
    title: &str,
    operands: &[(&BambooSlot, &ExtractedNumber)],
) -> bool {
    let evidence = format!("{title} {}", method.template).to_lowercase();
    let word_char = |c: char| {
        c.is_ascii_alphabetic()
            || ('一'..='鿿').contains(&c)
            || ('ァ'..='ヶ').contains(&c)
            || c == 'ー'
    };
    operands.iter().all(|(slot, number)| {
        let mut left = number.left_ctx.trim_end();
        let mut right = number.right_ctx.trim_start();
        // Prefer the complete unit, e.g. minutes over min.
        let mut left_len = 0;
        let mut right_len = 0;
        for hint in &slot.unit_hints {
            let hint = hint.to_lowercase();
            if left.ends_with(&hint) {
                left_len = left_len.max(hint.len());
            }
            if right.starts_with(&hint) {
                right_len = right_len.max(hint.len());
            }
        }
        // An explicit label before the number already identifies that side.
        // E.g. 時給 follows an unrelated introductory noun in この仕事の時給1800.
        left = if left_len > 0 {
            ""
        } else {
            left.trim_end_matches(['が', 'は', 'を']).trim_end()
        };
        right = right[right_len..].trim_start();
        // A genitive still binds its noun to this quantity (分の作業, minutes of work).
        right = right
            .strip_prefix('の')
            .or_else(|| right.strip_prefix("of "))
            .unwrap_or(right)
            .trim_start();
        let left_word = left.rsplit(|c| !word_char(c)).next().unwrap_or("");
        let right_word = right.split(|c| !word_char(c)).next().unwrap_or("");
        [left_word, right_word].into_iter().all(|word| {
            crate::cancellation::extract_cancel_terms(word)
                .into_iter()
                .all(|term| {
                    evidence.contains(&term)
                        || slot.role.to_lowercase().contains(&term)
                        || method
                            .steps
                            .iter()
                            .any(|s| s.label.to_lowercase().contains(&term))
                })
        })
    })
}

/// タイトルから具体数値だけを除いた骨格文字列を作る（数字が変わっても手法ノードが確実にヒットするようにする）。
fn strip_numbers_for_skeleton(text: &str) -> String {
    let norm = normalize_digits_and_symbols(text);
    let mut out = String::with_capacity(norm.len());
    let mut prev_space = false;
    for c in norm.chars() {
        if c.is_ascii_digit() || c == '$' || c == '¥' {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            prev_space = c.is_whitespace();
            out.push(c);
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// 日英両対応の汎用計算公式シード（Bamboo-Drip 標準ライブラリ DB 用・28 公式）。
/// 自然な質問文見出しを持たせることで、一般会話 DB や知識 DB と同時マウントしても
/// 数値計算クエリに対して意図ヘッド＋Q·K で確実に選ばれるようにしている。
pub fn builtin_formula_seed_items() -> Vec<SourceItem> {
    let specs: Vec<(&str, &str, BambooMethod)> = vec![
        (
            "時給円で分働いたバイトの給料はいくら稼げますか？アルバイト賃金を計算して",
            "bamboo/work",
            BambooMethod {
                name: "ja_hourly_wage_minutes".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot {
                        var: "n0".into(),
                        role: "時給".into(),
                        unit_hints: vec!["時給".into(), "円/時".into(), "1時間".into(), "時間あたり".into()],
                        default_value: None,
                    },
                    BambooSlot {
                        var: "n1".into(),
                        role: "時間（分）".into(),
                        unit_hints: vec!["分".into(), "分間".into()],
                        default_value: None,
                    },
                ],
                steps: vec![
                    BambooStep { var: "s0".into(), expr: "n0 / 60".into(), label: "1分あたりの金額".into() },
                    BambooStep { var: "s1".into(), expr: "s0 * n1".into(), label: "合計金額".into() },
                ],
                result_var: "s1".into(),
                template: "時給 {n0}円は1分あたり {n0} ÷ 60 = {s0}円です。{n1}分働くと {s0} × {n1} = {s1}円になります。".into(),
            },
        ),
        (
            "How much do you earn per hour for working minutes at an hourly wage? Calculate babysitting earnings",
            "bamboo/work",
            BambooMethod {
                name: "en_hourly_wage_minutes".into(),
                lang: "en".into(),
                slots: vec![
                    BambooSlot {
                        var: "n0".into(),
                        role: "hourly_rate".into(),
                        unit_hints: vec!["$".into(), "an hour".into(), "per hour".into(), "/hour".into(), "hourly".into()],
                        default_value: None,
                    },
                    BambooSlot {
                        var: "n1".into(),
                        role: "minutes".into(),
                        unit_hints: vec!["minute".into(), "minutes".into(), "min".into()],
                        default_value: None,
                    },
                ],
                steps: vec![
                    BambooStep { var: "s0".into(), expr: "n0 / 60".into(), label: "rate per minute".into() },
                    BambooStep { var: "s1".into(), expr: "s0 * n1".into(), label: "total earned".into() },
                ],
                result_var: "s1".into(),
                template: "At ${n0} per hour, the rate is {n0} / 60 = ${s0} per minute. Working {n1} minutes earns {s0} × {n1} = ${s1}.".into(),
            },
        ),
        (
            "半径cmの円の面積を計算して求めてください。円の面積はいくつですか？",
            "bamboo/geometry",
            BambooMethod {
                name: "ja_circle_area".into(),
                lang: "ja".into(),
                slots: vec![BambooSlot {
                    var: "r".into(),
                    role: "半径".into(),
                    unit_hints: vec!["半径".into(), "cm".into(), "m".into()],
                    default_value: None,
                }],
                steps: vec![
                    BambooStep { var: "r2".into(), expr: "r ^ 2".into(), label: "半径の2乗".into() },
                    BambooStep { var: "area".into(), expr: "pi * r2".into(), label: "円の面積".into() },
                ],
                result_var: "area".into(),
                template: "円の面積は π × 半径² で求めます。半径 {r} のとき、π × {r}² = π × {r2} ≈ {area} です。".into(),
            },
        ),
        (
            "What is the area of a circle with radius? Calculate the circle area",
            "bamboo/geometry",
            BambooMethod {
                name: "en_circle_area".into(),
                lang: "en".into(),
                slots: vec![BambooSlot {
                    var: "r".into(),
                    role: "radius".into(),
                    unit_hints: vec!["radius".into(), "cm".into(), "m".into()],
                    default_value: None,
                }],
                steps: vec![
                    BambooStep { var: "r2".into(), expr: "r ^ 2".into(), label: "radius squared".into() },
                    BambooStep { var: "area".into(), expr: "pi * r2".into(), label: "area".into() },
                ],
                result_var: "area".into(),
                template: "The area of a circle is π × r². For radius r = {r}, area = π × {r}² = π × {r2} ≈ {area}.".into(),
            },
        ),
        (
            "半径cmの円の円周の長さはいくつですか？円周を計算して求めてください",
            "bamboo/geometry",
            BambooMethod {
                name: "ja_circle_circumference".into(),
                lang: "ja".into(),
                slots: vec![BambooSlot {
                    var: "r".into(),
                    role: "半径".into(),
                    unit_hints: vec!["半径".into(), "cm".into(), "m".into()],
                    default_value: None,
                }],
                steps: vec![BambooStep {
                    var: "c".into(),
                    expr: "2 * pi * r".into(),
                    label: "円周".into(),
                }],
                result_var: "c".into(),
                template: "円周は 2 × π × 半径 です。半径 {r} のとき、2 × π × {r} ≈ {c} です。".into(),
            },
        ),
        (
            "半径cmの球の体積・容積を計算して求めてください。球の体積はいくつですか？",
            "bamboo/geometry",
            BambooMethod {
                name: "ja_sphere_volume".into(),
                lang: "ja".into(),
                slots: vec![BambooSlot {
                    var: "r".into(),
                    role: "半径".into(),
                    unit_hints: vec!["半径".into(), "cm".into(), "m".into(), "km".into()],
                    default_value: None,
                }],
                steps: vec![
                    BambooStep { var: "r3".into(), expr: "r ^ 3".into(), label: "半径の3乗".into() },
                    BambooStep { var: "vol".into(), expr: "(4 / 3) * pi * r3".into(), label: "球の体積".into() },
                ],
                result_var: "vol".into(),
                template: "球の体積は (4/3)πr³ で求めます。半径 {r} のとき、(4/3) × π × {r}³ = (4/3) × π × {r3} ≈ {vol} です。".into(),
            },
        ),
        (
            "底辺cm、高さcmの三角形の面積を計算して求めてください",
            "bamboo/geometry",
            BambooMethod {
                name: "ja_triangle_area".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "b".into(), role: "底辺".into(), unit_hints: vec!["底辺".into()], default_value: None },
                    BambooSlot { var: "h".into(), role: "高さ".into(), unit_hints: vec!["高さ".into()], default_value: None },
                ],
                steps: vec![BambooStep { var: "area".into(), expr: "b * h / 2".into(), label: "三角形の面積".into() }],
                result_var: "area".into(),
                template: "三角形の面積は 底辺 × 高さ ÷ 2 です。{b} × {h} ÷ 2 = {area} になります。".into(),
            },
        ),
        (
            "縦cm、横cmの長方形の面積を計算してください。長方形の面積はいくつですか？",
            "bamboo/geometry",
            BambooMethod {
                name: "ja_rectangle_area".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "w".into(), role: "縦".into(), unit_hints: vec!["縦".into(), "たて".into(), "幅".into()], default_value: None },
                    BambooSlot { var: "h".into(), role: "横".into(), unit_hints: vec!["横".into(), "よこ".into(), "長さ".into()], default_value: None },
                ],
                steps: vec![BambooStep { var: "area".into(), expr: "w * h".into(), label: "長方形の面積".into() }],
                result_var: "area".into(),
                template: "長方形の面積は 縦 × 横 です。{w} × {h} = {area} になります。".into(),
            },
        ),
        (
            "半径cm、高さcmの円柱の体積を計算して求めてください",
            "bamboo/geometry",
            BambooMethod {
                name: "ja_cylinder_volume".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "r".into(), role: "半径".into(), unit_hints: vec!["半径".into()], default_value: None },
                    BambooSlot { var: "h".into(), role: "高さ".into(), unit_hints: vec!["高さ".into()], default_value: None },
                ],
                steps: vec![
                    BambooStep { var: "base".into(), expr: "pi * (r ^ 2)".into(), label: "底面積".into() },
                    BambooStep { var: "vol".into(), expr: "base * h".into(), label: "円柱の体積".into() },
                ],
                result_var: "vol".into(),
                template: "円柱の体積は π × 半径² × 高さ です。底面積 π × {r}² ≈ {base} に高さ {h} を掛けると、体積は約 {vol} になります。".into(),
            },
        ),
        (
            "時速kmで時間進んだときの距離は何kmですか？走行距離を計算してください",
            "bamboo/motion",
            BambooMethod {
                name: "ja_distance_speed_time".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "v".into(), role: "速さ".into(), unit_hints: vec!["時速".into(), "km/h".into(), "キロ".into()], default_value: None },
                    BambooSlot { var: "t".into(), role: "時間".into(), unit_hints: vec!["時間".into(), "h".into()], default_value: None },
                ],
                steps: vec![BambooStep { var: "d".into(), expr: "v * t".into(), label: "距離".into() }],
                result_var: "d".into(),
                template: "距離 = 速さ × 時間 です。時速 {v} km で {t} 時間進むと、{v} × {t} = {d} km 進みます。".into(),
            },
        ),
        (
            "距離kmを時速kmで進むと何時間かかりますか？所要時間を計算してください",
            "bamboo/motion",
            BambooMethod {
                name: "ja_time_from_distance_speed".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "d".into(), role: "距離(km)".into(), unit_hints: vec!["距離".into(), "km".into(), "キロメートル".into()], default_value: None },
                    BambooSlot { var: "v".into(), role: "時速(km/h)".into(), unit_hints: vec!["時速".into(), "km/h".into(), "速さ".into()], default_value: None },
                ],
                steps: vec![BambooStep { var: "t".into(), expr: "d / v".into(), label: "所要時間".into() }],
                result_var: "t".into(),
                template: "時間 = 距離 ÷ 速さ です。{d} km を時速 {v} km で進むと、{d} ÷ {v} = {t} 時間かかります。".into(),
            },
        ),
        (
            "定価円の%引き・割引セール価格はいくらですか？割引後の値段を計算して",
            "bamboo/finance",
            BambooMethod {
                name: "ja_percent_discount".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "price".into(), role: "元の価格".into(), unit_hints: vec!["円".into(), "定価".into(), "価格".into()], default_value: None },
                    BambooSlot { var: "pct".into(), role: "割引率".into(), unit_hints: vec!["%".into(), "パーセント".into(), "割引".into(), "引き".into(), "オフ".into()], default_value: None },
                ],
                steps: vec![
                    BambooStep { var: "off".into(), expr: "price * (pct / 100)".into(), label: "割引額".into() },
                    BambooStep { var: "final_price".into(), expr: "price - off".into(), label: "割引後価格".into() },
                ],
                result_var: "final_price".into(),
                template: "{price}円の {pct}% 引きは、割引額が {price} × {pct}% = {off}円なので、{price} - {off} = {final_price}円になります。".into(),
            },
        ),
        (
            "What is the discounted sale price after a percent off discount? Calculate percent discount",
            "bamboo/finance",
            BambooMethod {
                name: "en_percent_discount".into(),
                lang: "en".into(),
                slots: vec![
                    BambooSlot { var: "price".into(), role: "original_price".into(), unit_hints: vec!["$".into(), "price".into(), "cost".into()], default_value: None },
                    BambooSlot { var: "pct".into(), role: "discount_pct".into(), unit_hints: vec!["%".into(), "percent".into(), "off".into(), "discount".into()], default_value: None },
                ],
                steps: vec![
                    BambooStep { var: "off".into(), expr: "price * (pct / 100)".into(), label: "discount amount".into() },
                    BambooStep { var: "final_price".into(), expr: "price - off".into(), label: "final price".into() },
                ],
                result_var: "final_price".into(),
                template: "A {pct}% discount on ${price} saves ${off}, so the final price is {price} - {off} = ${final_price}.".into(),
            },
        ),
        (
            "税抜円に消費税を加えた税込価格はいくらですか？消費税を計算して",
            "bamboo/finance",
            BambooMethod {
                name: "ja_tax_included".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "price".into(), role: "税抜価格".into(), unit_hints: vec!["円".into(), "税抜".into()], default_value: None },
                    BambooSlot { var: "tax_rate".into(), role: "税率".into(), unit_hints: vec!["%".into(), "税率".into(), "消費税".into()], default_value: Some(10.0) },
                ],
                steps: vec![
                    BambooStep { var: "tax".into(), expr: "price * (tax_rate / 100)".into(), label: "消費税額".into() },
                    BambooStep { var: "total".into(), expr: "price + tax".into(), label: "税込価格".into() },
                ],
                result_var: "total".into(),
                template: "税抜 {price}円に消費税 {tax_rate}%（{tax}円）を加えると、税込価格は {price} + {tax} = {total}円になります。".into(),
            },
        ),
        (
            "合計円を人で割り勘すると1人あたりいくらですか？割り勘を計算して",
            "bamboo/finance",
            BambooMethod {
                name: "ja_split_bill".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "total".into(), role: "合計金額".into(), unit_hints: vec!["円".into(), "合計".into(), "会計".into()], default_value: None },
                    BambooSlot { var: "people".into(), role: "人数".into(), unit_hints: vec!["人".into(), "名".into()], default_value: None },
                ],
                steps: vec![BambooStep { var: "each".into(), expr: "total / people".into(), label: "1人あたり".into() }],
                result_var: "each".into(),
                template: "合計 {total}円を {people}人で割り勘すると、{total} ÷ {people} = 1人あたり {each}円になります。".into(),
            },
        ),
        (
            "元金円を年利%で年間複利運用するといくらになりますか？複利計算して",
            "bamboo/finance",
            BambooMethod {
                name: "ja_compound_interest".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "principal".into(), role: "元金".into(), unit_hints: vec!["円".into(), "元金".into(), "元本".into()], default_value: None },
                    BambooSlot { var: "rate".into(), role: "年利(%)".into(), unit_hints: vec!["%".into(), "年利".into(), "利回り".into()], default_value: None },
                    BambooSlot { var: "years".into(), role: "年数".into(), unit_hints: vec!["年".into(), "年間".into()], default_value: None },
                ],
                steps: vec![
                    BambooStep { var: "factor".into(), expr: "(1 + rate / 100) ^ years".into(), label: "複利倍率".into() },
                    BambooStep { var: "amount".into(), expr: "principal * factor".into(), label: "将来金額".into() },
                ],
                result_var: "amount".into(),
                template: "元金 {principal}円を年利 {rate}% で {years}年間複利運用すると、倍率 (1 + {rate}/100)^{years} ≈ {factor} より、合計は約 {amount}円になります。".into(),
            },
        ),
        (
            "Calculate compound interest for principal invested at annual interest rate percent for years",
            "bamboo/finance",
            BambooMethod {
                name: "en_compound_interest".into(),
                lang: "en".into(),
                slots: vec![
                    BambooSlot { var: "principal".into(), role: "principal".into(), unit_hints: vec!["$".into(), "principal".into(), "invest".into()], default_value: None },
                    BambooSlot { var: "rate".into(), role: "rate_pct".into(), unit_hints: vec!["%".into(), "percent".into(), "rate".into()], default_value: None },
                    BambooSlot { var: "years".into(), role: "years".into(), unit_hints: vec!["year".into(), "years".into()], default_value: None },
                ],
                steps: vec![
                    BambooStep { var: "factor".into(), expr: "(1 + rate / 100) ^ years".into(), label: "growth factor".into() },
                    BambooStep { var: "amount".into(), expr: "principal * factor".into(), label: "future value".into() },
                ],
                result_var: "amount".into(),
                template: "With compound interest, ${principal} at {rate}% for {years} years grows by (1 + {rate}/100)^{years} ≈ {factor} to ${amount}.".into(),
            },
        ),
        (
            "身長cm、体重kgのBMI体格指数を計算してください。BMIはいくつですか？",
            "bamboo/health",
            BambooMethod {
                name: "ja_bmi_cm_kg".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "cm".into(), role: "身長(cm)".into(), unit_hints: vec!["cm".into(), "センチ".into(), "身長".into()], default_value: None },
                    BambooSlot { var: "kg".into(), role: "体重(kg)".into(), unit_hints: vec!["kg".into(), "キロ".into(), "体重".into()], default_value: None },
                ],
                steps: vec![
                    BambooStep { var: "m".into(), expr: "cm / 100".into(), label: "身長(m)".into() },
                    BambooStep { var: "bmi".into(), expr: "kg / (m ^ 2)".into(), label: "BMI".into() },
                ],
                result_var: "bmi".into(),
                template: "BMI は 体重(kg) ÷ 身長(m)² です。身長 {cm}cm = {m}m、体重 {kg}kg のとき、{kg} ÷ {m}² ≈ {bmi} になります。".into(),
            },
        ),
        (
            "直角三角形の三平方の定理ピタゴラスで斜辺の長さを計算してください",
            "bamboo/geometry",
            BambooMethod {
                name: "ja_pythagorean".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "a".into(), role: "辺a".into(), unit_hints: vec!["底辺".into(), "辺".into()], default_value: None },
                    BambooSlot { var: "b".into(), role: "辺b".into(), unit_hints: vec!["高さ".into(), "辺".into()], default_value: None },
                ],
                steps: vec![
                    BambooStep { var: "c2".into(), expr: "a ^ 2 + b ^ 2".into(), label: "2乗和".into() },
                    BambooStep { var: "c".into(), expr: "sqrt(c2)".into(), label: "斜辺".into() },
                ],
                result_var: "c".into(),
                template: "三平方の定理より斜辺 c = √(a² + b²) です。√({a}² + {b}²) = √{c2} ≈ {c} になります。".into(),
            },
        ),
        (
            "電流Aと抵抗Ωからオームの法則で電圧Vを計算してください。電圧は何ボルトですか？",
            "bamboo/physics",
            BambooMethod {
                name: "ja_ohms_law_voltage".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "i_amp".into(), role: "電流(A)".into(), unit_hints: vec!["a".into(), "アンペア".into(), "電流".into()], default_value: None },
                    BambooSlot { var: "r_ohm".into(), role: "抵抗(Ω)".into(), unit_hints: vec!["ω".into(), "オーム".into(), "抵抗".into()], default_value: None },
                ],
                steps: vec![BambooStep { var: "v".into(), expr: "i_amp * r_ohm".into(), label: "電圧(V)".into() }],
                result_var: "v".into(),
                template: "オームの法則 V = I × R より、電流 {i_amp}A × 抵抗 {r_ohm}Ω = 電圧 {v}V になります。".into(),
            },
        ),
        (
            "電圧Vと電流Aから消費電力Wワットを計算してください。電力は何ワットですか？",
            "bamboo/physics",
            BambooMethod {
                name: "ja_electric_power".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "v".into(), role: "電圧(V)".into(), unit_hints: vec!["v".into(), "ボルト".into(), "電圧".into()], default_value: None },
                    BambooSlot { var: "i_amp".into(), role: "電流(A)".into(), unit_hints: vec!["a".into(), "アンペア".into(), "電流".into()], default_value: None },
                ],
                steps: vec![BambooStep { var: "w".into(), expr: "v * i_amp".into(), label: "電力(W)".into() }],
                result_var: "w".into(),
                template: "電力は P = V × I です。電圧 {v}V × 電流 {i_amp}A = {w}W になります。".into(),
            },
        ),
        (
            "質量kg、速度m/sの運動エネルギーを計算してください。運動エネルギーは何ジュールですか？",
            "bamboo/physics",
            BambooMethod {
                name: "ja_kinetic_energy".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "m".into(), role: "質量(kg)".into(), unit_hints: vec!["kg".into(), "質量".into()], default_value: None },
                    BambooSlot { var: "v".into(), role: "速度(m/s)".into(), unit_hints: vec!["m/s".into(), "秒速".into(), "速度".into()], default_value: None },
                ],
                steps: vec![BambooStep { var: "ke".into(), expr: "0.5 * m * (v ^ 2)".into(), label: "運動エネルギー(J)".into() }],
                result_var: "ke".into(),
                template: "運動エネルギーは E = (1/2)mv² です。質量 {m}kg、速度 {v}m/s のとき、0.5 × {m} × {v}² = {ke} J になります。".into(),
            },
        ),
        (
            "Calculate the kinetic energy in joules of an object with mass kg and velocity m/s",
            "bamboo/physics",
            BambooMethod {
                name: "en_kinetic_energy".into(),
                lang: "en".into(),
                slots: vec![
                    BambooSlot { var: "m".into(), role: "mass(kg)".into(), unit_hints: vec!["kg".into(), "mass".into()], default_value: None },
                    BambooSlot { var: "v".into(), role: "velocity(m/s)".into(), unit_hints: vec!["m/s".into(), "velocity".into(), "speed".into()], default_value: None },
                ],
                steps: vec![BambooStep { var: "ke".into(), expr: "0.5 * m * (v ^ 2)".into(), label: "kinetic energy(J)".into() }],
                result_var: "ke".into(),
                template: "Kinetic energy is KE = 0.5 × m × v². With mass {m} kg and velocity {v} m/s, KE = 0.5 × {m} × {v}² = {ke} J.".into(),
            },
        ),
        (
            "食塩gを水gに溶かした食塩水の濃度パーセントは何%ですか？濃度を計算して",
            "bamboo/chemistry",
            BambooMethod {
                name: "ja_salt_concentration".into(),
                lang: "ja".into(),
                slots: vec![
                    BambooSlot { var: "salt".into(), role: "食塩(g)".into(), unit_hints: vec!["食塩".into(), "塩".into()], default_value: None },
                    BambooSlot { var: "water".into(), role: "水(g)".into(), unit_hints: vec!["水".into()], default_value: None },
                ],
                steps: vec![
                    BambooStep { var: "total".into(), expr: "salt + water".into(), label: "食塩水全体(g)".into() },
                    BambooStep { var: "pct".into(), expr: "salt / total * 100".into(), label: "濃度(%)".into() },
                ],
                result_var: "pct".into(),
                template: "食塩水全体は {salt} + {water} = {total}g です。濃度は {salt} ÷ {total} × 100 ≈ {pct}% になります。".into(),
            },
        ),
        (
            "摂氏℃を華氏℉に変換して計算してください。華氏何度ですか？",
            "bamboo/unit",
            BambooMethod {
                name: "ja_celsius_to_fahrenheit".into(),
                lang: "ja".into(),
                slots: vec![BambooSlot {
                    var: "c".into(),
                    role: "摂氏(℃)".into(),
                    unit_hints: vec!["℃".into(), "度".into(), "摂氏".into(), "c".into()],
                    default_value: None,
                }],
                steps: vec![BambooStep { var: "f".into(), expr: "c * 9 / 5 + 32".into(), label: "華氏(℉)".into() }],
                result_var: "f".into(),
                template: "摂氏 {c}℃ を華氏に変換すると、{c} × 9 ÷ 5 + 32 = {f}℉ です。".into(),
            },
        ),
        (
            "Convert Celsius temperature to Fahrenheit degrees",
            "bamboo/unit",
            BambooMethod {
                name: "en_celsius_to_fahrenheit".into(),
                lang: "en".into(),
                slots: vec![BambooSlot {
                    var: "c".into(),
                    role: "celsius".into(),
                    unit_hints: vec!["c".into(), "celsius".into(), "degrees".into()],
                    default_value: None,
                }],
                steps: vec![BambooStep { var: "f".into(), expr: "c * 9 / 5 + 32".into(), label: "fahrenheit".into() }],
                result_var: "f".into(),
                template: "{c}°C converted to Fahrenheit is {c} × 9/5 + 32 = {f}°F.".into(),
            },
        ),
        (
            "華氏℉を摂氏℃に変換して計算してください。摂氏何度ですか？",
            "bamboo/unit",
            BambooMethod {
                name: "ja_fahrenheit_to_celsius".into(),
                lang: "ja".into(),
                slots: vec![BambooSlot {
                    var: "f".into(),
                    role: "華氏(℉)".into(),
                    unit_hints: vec!["℉".into(), "度".into(), "華氏".into(), "f".into()],
                    default_value: None,
                }],
                steps: vec![BambooStep { var: "c".into(), expr: "(f - 32) * 5 / 9".into(), label: "摂氏(℃)".into() }],
                result_var: "c".into(),
                template: "華氏 {f}℉ を摂氏に変換すると、({f} - 32) × 5 ÷ 9 ≈ {c}℃ です。".into(),
            },
        ),
        (
            "キロメートルkmをマイルmileに換算・変換すると何マイルですか？",
            "bamboo/unit",
            BambooMethod {
                name: "ja_km_to_miles".into(),
                lang: "ja".into(),
                slots: vec![BambooSlot {
                    var: "km".into(),
                    role: "距離(km)".into(),
                    unit_hints: vec!["km".into(), "キロ".into()],
                    default_value: None,
                }],
                steps: vec![BambooStep { var: "mi".into(), expr: "km / 1.609344".into(), label: "マイル".into() }],
                result_var: "mi".into(),
                template: "{km} km をマイルに換算すると、{km} ÷ 1.609344 ≈ {mi} マイルです。".into(),
            },
        ),
    ];

    specs
        .into_iter()
        .enumerate()
        .map(|(i, (title, cat, method))| SourceItem {
            external_id: 90_000_000 + i as u64,
            kind: NodeKind::Concept,
            title: title.to_string(),
            prompt: title.to_string(),
            body: encode_bamboo_body(&method),
            entity_keys: vec![format!("cat:{cat}")],
            link_keys: vec![method.name],
            sequence_group: None,
        })
        .collect()
}

/// GSM8K 形式（`question` + `<<expr=val>>` 計算タグ付き `answer` + `#### gold`）から
/// 自己検証済みの Bamboo-Drip 手法ノードを自動蒸留する統計レポート。
#[derive(Debug, Clone, Default, Serialize)]
pub struct DistillReport {
    pub input_records: usize,
    pub distilled_verified: usize,
    pub seed_formulas: usize,
    pub total_written: usize,
}

/// 1 件の GSM8K レコードから Bamboo-Drip 手法を自動抽出し、元問題で再実行して完全一致検証する。
pub fn distill_gsm8k_record(idx: usize, question: &str, answer: &str) -> Option<SourceItem> {
    // 1. 正解値（#### gold）を取得
    let gold_str = answer.rsplit("####").next()?.trim().replace(',', "");
    let gold: f64 = gold_str.parse::<f64>().ok()?;
    if !gold.is_finite() {
        return None;
    }

    // 2. 問題文から入力数値を抽出（最大 6 スロットまで: 複雑すぎる特殊問題を除外して汎化性を保つ）
    let q_nums = extract_numbers_with_context(question);
    if q_nums.is_empty() || q_nums.len() > 6 {
        return None;
    }

    // 3. 解答中の <<expr=val>> タグを順に抽出
    let mut calc_tags: Vec<(String, f64)> = Vec::new();
    let mut rest = answer;
    while let Some(open) = rest.find("<<") {
        let after_open = &rest[open + 2..];
        let Some(close) = after_open.find(">>") else {
            break;
        };
        let inside = &after_open[..close];
        if let Some(eq_pos) = inside.rfind('=') {
            let lhs = inside[..eq_pos].trim();
            let rhs = inside[eq_pos + 1..].trim().replace(',', "");
            if let Ok(rhs_val) = rhs.parse::<f64>()
                && rhs_val.is_finite()
                && !lhs.is_empty()
            {
                calc_tags.push((lhs.to_string(), rhs_val));
            }
        }
        rest = &after_open[close + 2..];
    }
    if calc_tags.is_empty() || calc_tags.len() > 8 {
        return None;
    }

    // 4. 各式の数値リテラルを「入力スロット n_k」または「前段計算値 s_j」へ抽象化
    let mut used_input_slots: BTreeSet<usize> = BTreeSet::new();
    let mut prev_step_vals: Vec<(String, f64)> = Vec::new();
    let mut steps: Vec<BambooStep> = Vec::new();
    let mut expr_lines: Vec<String> = Vec::new();

    for (si, (raw_lhs, expected_val)) in calc_tags.iter().enumerate() {
        let step_var = format!("s{si}");
        let abstract_expr = abstract_gsm8k_expr(
            raw_lhs,
            &q_nums,
            &prev_step_vals,
            &mut used_input_slots,
        )?;
        steps.push(BambooStep {
            var: step_var.clone(),
            expr: abstract_expr.clone(),
            label: format!("step {}", si + 1),
        });
        let pretty_expr = format_expr_template(&abstract_expr);
        expr_lines.push(format!("Step {}: {pretty_expr} = {{{step_var}}}", si + 1));
        prev_step_vals.push((step_var, *expected_val));
    }
    // 入力スロットを 1 つも参照していない定数式は手法化しない
    if used_input_slots.is_empty() {
        return None;
    }

    // 5. スロット定義を構築（問題文中の前後語を単位ヒントとして自動付与）
    let mut slots = Vec::with_capacity(q_nums.len());
    for (k, qn) in q_nums.iter().enumerate() {
        let mut hints = Vec::new();
        if let Some(tok) = qn
            .right_ctx
            .split_whitespace()
            .next()
            .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric() && c != '%' && c != '$'))
            .filter(|t| t.len() >= 2 && t.len() <= 16)
        {
            hints.push(tok.to_string());
        }
        slots.push(BambooSlot {
            var: format!("n{k}"),
            role: format!("value_{k}"),
            unit_hints: hints,
            default_value: None,
        });
    }

    let result_var = format!("s{}", steps.len() - 1);
    let template = format!("{}\nAnswer: {{{result_var}}}", expr_lines.join("\n"));
    let method = BambooMethod {
        name: format!("gsm8k_{idx}"),
        lang: "en".to_string(),
        slots,
        steps,
        result_var,
        template,
    };

    // 6. 自己検証: 元の問題文で実際に Bamboo-Drip を実行し、正解 gold と厳密一致するものだけを採用！
    let exec = execute_bamboo_method(&method, question)?;
    let tol = 1e-3 * gold.abs().max(1.0);
    if (exec.result_value - gold).abs() > tol {
        return None;
    }

    let skeleton = strip_numbers_for_skeleton(question);
    Some(SourceItem {
        external_id: 91_000_000 + idx as u64,
        kind: NodeKind::Concept,
        title: skeleton.clone(),
        prompt: skeleton,
        body: encode_bamboo_body(&method),
        entity_keys: vec!["cat:bamboo/gsm8k".to_string()],
        link_keys: vec![method.name],
        sequence_group: None,
    })
}

fn abstract_gsm8k_expr(
    raw_lhs: &str,
    q_nums: &[ExtractedNumber],
    prev_steps: &[(String, f64)],
    used_inputs: &mut BTreeSet<usize>,
) -> Option<String> {
    let cleaned = raw_lhs.replace(',', "").replace('x', "*").replace('X', "*");
    let chars: Vec<char> = cleaned.chars().collect();
    let n = chars.len();
    let mut out = String::new();
    let mut i = 0_usize;

    while i < n {
        let c = chars[i];
        if c.is_ascii_digit() || (c == '.' && i + 1 < n && chars[i + 1].is_ascii_digit()) {
            let start = i;
            while i < n && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            let num_s: String = chars[start..i].iter().collect();
            let val: f64 = num_s.parse::<f64>().ok()?;
            // 1. まず直近の前段計算結果（s_j）に一致するか確認（ただし 0/1/2/10/60/100 等の汎用定数は誤置換しない）
            let is_common_const = matches!(
                num_s.as_str(),
                "0" | "1" | "2" | "10" | "12" | "24" | "60" | "100" | "1000" | "0.5"
            );
            let mut replaced: Option<String> = None;

            if !is_common_const {
                for (sv, pv) in prev_steps.iter().rev() {
                    if (val - pv).abs() < 1e-6 {
                        replaced = Some(sv.clone());
                        break;
                    }
                }
            }
            // 2. 入力スロット n_k に一致するか確認（未使用スロット優先）
            if replaced.is_none() {
                if let Some((k, _)) = q_nums
                    .iter()
                    .enumerate()
                    .find(|(k, qn)| !used_inputs.contains(k) && (val - qn.value).abs() < 1e-6)
                {
                    used_inputs.insert(k);
                    replaced = Some(format!("n{k}"));
                } else if let Some((k, _)) = q_nums
                    .iter()
                    .enumerate()
                    .find(|(_, qn)| (val - qn.value).abs() < 1e-6)
                {
                    used_inputs.insert(k);
                    replaced = Some(format!("n{k}"));
                }
            }
            // 3. 汎用定数で前段結果に一致するケースのフォールバック
            if replaced.is_none() && is_common_const {
                for (sv, pv) in prev_steps.iter().rev() {
                    if (val - pv).abs() < 1e-6 && val > 2.0 {
                        replaced = Some(sv.clone());
                        break;
                    }
                }
            }

            if let Some(sym) = replaced {
                out.push_str(&sym);
            } else {
                out.push_str(&num_s);
            }
        } else if matches!(c, '+' | '-' | '*' | '/' | '(' | ')' | '^' | ' ') {
            out.push(c);
            i += 1;
        } else {
            return None;
        }
    }
    Some(out.trim().to_string())
}

fn format_expr_template(expr: &str) -> String {
    let mut out = String::new();
    let chars: Vec<char> = expr.chars().collect();
    let n = chars.len();
    let mut i = 0_usize;
    while i < n {
        if chars[i].is_ascii_alphabetic() {
            let start = i;
            while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            out.push('{');
            out.push_str(&ident);
            out.push('}');
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// GSM8K JSONL（任意）＋標準日英公式シードを結合し、検証済み Bamboo-Drip `.jsqnl` を生成する。
pub fn build_bamboo_jsqnl(
    gsm8k_jsonl: Option<&Path>,
    output_jsqnl: &Path,
    include_builtin_seed: bool,
    limit: Option<usize>,
) -> std::io::Result<DistillReport> {
    let mut items: Vec<SourceItem> = Vec::new();
    let mut report = DistillReport::default();

    if include_builtin_seed {
        let seed = builtin_formula_seed_items();
        report.seed_formulas = seed.len();
        items.extend(seed);
    }

    if let Some(path) = gsm8k_jsonl {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        for (idx, line) in reader.lines().enumerate() {
            if let Some(max_n) = limit
                && idx >= max_n
            {
                break;
            }
            let line = line?;
            let trimmed = line.trim();
            if !trimmed.starts_with('{') {
                continue;
            }
            report.input_records += 1;
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
                && let (Some(q), Some(a)) = (val["question"].as_str(), val["answer"].as_str())
                && let Some(item) = distill_gsm8k_record(idx, q, a)
            {
                report.distilled_verified += 1;
                items.push(item);
            }
        }
    }

    let out_file = File::create(output_jsqnl)?;
    let mut writer = BufWriter::new(out_file);
    for item in &items {
        let category = item
            .entity_keys
            .first()
            .and_then(|k| k.strip_prefix("cat:"))
            .unwrap_or("bamboo/general");
        let rec = serde_json::json!({
            "external_id": item.external_id,
            "kind": "Concept",
            "title": item.title,
            "prompt": item.prompt,
            "body": item.body,
            "category": category,
            "link_keys": item.link_keys,
        });
        serde_json::to_writer(&mut writer, &rec)?;
        writeln!(writer)?;
    }
    writer.flush()?;
    report.total_written = items.len();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bamboo_evaluates_swapped_order_units_and_gates_missing_slots() {
        let seed = builtin_formula_seed_items();
        let wage_item = seed
            .iter()
            .find(|it| it.link_keys.iter().any(|k| k == "ja_hourly_wage_minutes"))
            .unwrap();
        let method = parse_bamboo_body(&wage_item.body).unwrap();

        // 数値の出現順を逆にしても単位ヒント（分 / 時給）で正しく束縛される
        let exec = execute_bamboo_method(&method, "45分働いて時給1800円のバイトはいくら稼げますか？")
            .unwrap();
        assert!((exec.result_value - 1350.0).abs() < 1e-6);
        assert!(exec.explanation.contains("1350"));

        // 必須スロット不足時は推測せず None（鹿威しゲート）
        assert!(execute_bamboo_method(&method, "時給1800円のバイトはいくら？").is_none());
    }

    #[test]
    fn bamboo_distills_gsm8k_record_and_generalizes_to_new_numbers() {
        let q = "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?";
        let a = "Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = $<<0.2*50=10>>10.\n#### 10";
        let item = distill_gsm8k_record(1, q, a).expect("must distill and self-verify");
        let method = parse_bamboo_body(&item.body).unwrap();

        // まったく別の数字（$18 / 40分）を CPU で厳密計算できる
        let exec = execute_bamboo_method(
            &method,
            "Weng earns $18 an hour for babysitting. Yesterday, she just did 40 minutes of babysitting. How much did she earn?",
        )
        .unwrap();
        assert!((exec.result_value - 12.0).abs() < 1e-6);
        assert!(exec.explanation.contains("12"));
    }

    #[test]
    fn bamboo_handles_japanese_man_unit_and_compound_interest() {
        let seed = builtin_formula_seed_items();
        let ci_item = seed
            .iter()
            .find(|it| it.link_keys.iter().any(|k| k == "ja_compound_interest"))
            .unwrap();
        let method = parse_bamboo_body(&ci_item.body).unwrap();

        let exec = execute_bamboo_method(&method, "元金100万円を年利5%で10年間複利運用するといくら？")
            .unwrap();
        let expected = 1_000_000.0 * 1.05_f64.powi(10);
        assert!((exec.result_value - expected).abs() < 1.0);

        // 「食塩20gを水180g」のように助詞を挟んで別ラベルが隣接しても直結ラベルを優先束縛する
        let salt_item = seed
            .iter()
            .find(|it| it.link_keys.iter().any(|k| k == "ja_salt_concentration"))
            .unwrap();
        let salt_method = parse_bamboo_body(&salt_item.body).unwrap();
        let salt_exec = execute_bamboo_method(
            &salt_method,
            "食塩20gを水180gに溶かした食塩水の濃度パーセントは何%ですか？",
        )
        .unwrap();
        assert!((salt_exec.result_value - 10.0).abs() < 1e-6);
    }
}


#[cfg(test)]
mod expression_query_tests {
    #[test]
    fn expressions_respect_precedence_and_do_not_accept_unrelated_text() {
        use super::numeric_expression;
        assert_eq!(numeric_expression("－２＾２は？"), Some(Some(("-2^2".into(), -4.0))));
        assert_eq!(numeric_expression("What is 2^-2?").unwrap().unwrap().1, 0.25);
        assert_eq!(numeric_expression("1/(2-2)は？"), Some(None));
        assert_eq!(numeric_expression("道道1号と2号は？"), None);
        assert_eq!(numeric_expression("2026-12-10"), None);
    }
}

#[cfg(test)]
mod operand_tests {
    use super::*;

    #[test]
    fn whole_operands_prevent_partial_multiplier_matches_and_stale_values() {
        for (q, value) in [("12倍は？",324.),("それの23倍は？",621.),("half of that?",13.5),("それを3で割る",9.),("+5は？",32.)] {
            assert_eq!(try_bamboo_result_followup(27., q).unwrap().result_value, value, "{q}");
        }
        assert_eq!(explicit_transform("100の半分は？").unwrap().unwrap().1, 50.);
        assert_eq!(explicit_transform("富士山の高さの半分は？"), Some(None));
        for q in ["100の半分は？","富士山の高さの半分は？","割り算について","半分にする必要がある？"] {
            assert!(try_bamboo_result_followup(27., q).is_none(),"{q}");
        }
        assert_eq!(explicit_transform("COVID-19"),None);
    }

    #[test]
    fn unit_overrides_use_every_number_once_in_either_order() {
        let item = builtin_formula_seed_items().into_iter()
            .find(|i| i.link_keys.iter().any(|k| k == "ja_hourly_wage_minutes")).unwrap();
        let method = parse_bamboo_body(&item.body).unwrap();
        let prev = BTreeMap::from([("n0".into(),1000.),("n1".into(),30.)]);
        for q in ["では45分で時給2000円なら？","では時給2000円で45分なら？"] {
            assert_eq!(try_bamboo_slot_override(&method,&prev,q).unwrap().result_value,1500.,"{q}");
        }
        assert!(try_bamboo_slot_override(&method,&prev,"では45分と30分なら？").is_none());
        assert!(try_bamboo_slot_override(&method,&prev,"では休憩45分なら？").is_none());
    }
}
