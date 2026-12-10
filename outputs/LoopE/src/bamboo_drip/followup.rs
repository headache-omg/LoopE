//! Operations on a stated number or on the previous result. Parse the whole
//! operand so a named subject can never silently inherit a different value.
use super::{
    BambooExecution, extract_numbers_with_context, format_number, normalize_digits_and_symbols,
};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
enum Operand {
    Previous,
    Number(f64),
    Named,
}

fn literal(text: &str) -> Option<f64> {
    let text = text.trim();
    let text = text.strip_prefix('+').unwrap_or(text);
    let ns = extract_numbers_with_context(text);
    match ns.as_slice() {
        [n] if n.raw == text => Some(n.value),
        _ => None,
    }
}

fn operand(text: &str) -> Operand {
    let text = text.trim();
    if matches!(
        text,
        "" | "それ"
            | "その"
            | "結果"
            | "前の結果"
            | "その結果"
            | "答え"
            | "it"
            | "that"
            | "the result"
    ) {
        Operand::Previous
    } else {
        literal(text).map_or(Operand::Named, Operand::Number)
    }
}

struct Operation {
    operand: Operand,
    symbol: char,
    amount: f64,
}

impl Operation {
    fn parse(query: &str) -> Option<Self> {
        if query.chars().count() > 80 {
            return None;
        }
        let norm = normalize_digits_and_symbols(query).to_lowercase();
        let text = norm.trim().trim_end_matches(['?', '？', '。']).trim();
        let text = text.strip_suffix('は').unwrap_or(text);
        let text = text.strip_prefix("what is ").unwrap_or(text);
        if let Some(prefix) = text.strip_suffix("半分") {
            return Some(Self {
                operand: operand(prefix.strip_suffix('の').unwrap_or(prefix)),
                symbol: '/',
                amount: 2.0,
            });
        }
        if let Some(prefix) = text.strip_suffix('倍') {
            let (base, amount) = prefix
                .rsplit_once(['の', 'を'])
                .or_else(|| prefix.strip_prefix("その").map(|arg| ("その", arg)))
                .unwrap_or(("", prefix));
            return Some(Self {
                operand: operand(base),
                symbol: '*',
                amount: literal(amount)?,
            });
        }
        for (word, symbol, amount) in [("half", '/', 2.), ("double", '*', 2.), ("triple", '*', 3.)]
        {
            if text == word {
                return Some(Self {
                    operand: Operand::Previous,
                    symbol,
                    amount,
                });
            }
            if let Some(rest) = text.strip_prefix(word).and_then(|s| s.strip_prefix(' ')) {
                let base = operand(rest.strip_prefix("of ").unwrap_or(rest));
                if !matches!(base, Operand::Named) || rest.starts_with("of ") {
                    return Some(Self {
                        operand: base,
                        symbol,
                        amount,
                    });
                }
            }
        }
        // Japanese operations specify roles with particles, in operand order.
        for (verb, particle, case, symbol) in [
            ("足す", "に", 'を', '+'),
            ("引く", "から", 'を', '-'),
            ("掛ける", "に", 'を', '*'),
            ("かける", "に", 'を', '*'),
            ("割る", "を", 'で', '/'),
        ] {
            if let Some(prefix) = text.strip_suffix(verb) {
                let prefix = prefix.strip_suffix(case).unwrap_or(prefix);
                let (base, arg) = prefix.rsplit_once(particle).unwrap_or(("", prefix));
                return Some(Self {
                    operand: operand(base),
                    symbol,
                    amount: literal(arg)?,
                });
            }
        }
        for (word, symbol) in [
            ("divided by", '/'),
            ("times", '*'),
            ("plus", '+'),
            ("minus", '-'),
            ("*", '*'),
            ("/", '/'),
            ("+", '+'),
            ("-", '-'),
        ] {
            if let Some((left, right)) = text.split_once(word) {
                if symbol == '*'
                    && word == "times"
                    && (right.trim().is_empty() || matches!(operand(right), Operand::Previous))
                {
                    return Some(Self {
                        operand: operand(right),
                        symbol,
                        amount: literal(left)?,
                    });
                }
                let base = operand(left);
                if word.len() == 1 && matches!(base, Operand::Named) {
                    return None;
                }
                return Some(Self {
                    operand: base,
                    symbol,
                    amount: literal(right)?,
                });
            }
        }
        None
    }

    fn compute(&self, value: f64) -> Option<(String, f64)> {
        let (symbol, result) = match self.symbol {
            '+' => ('+', value + self.amount),
            '-' => ('-', value - self.amount),
            '*' => ('×', value * self.amount),
            '/' if self.amount != 0.0 => ('÷', value / self.amount),
            _ => return None,
        };
        result.is_finite().then(|| {
            (
                format!(
                    "{} {symbol} {}",
                    format_number(value),
                    format_number(self.amount)
                ),
                result,
            )
        })
    }
}

/// Some(None) marks an explicit subject whose value cannot be established.
pub(crate) fn explicit(query: &str) -> Option<Option<(String, f64)>> {
    let op = Operation::parse(query)?;
    match op.operand {
        Operand::Previous => None,
        Operand::Number(n) => Some(op.compute(n)),
        Operand::Named => Some(None),
    }
}

pub(crate) fn previous_operand(query: &str) -> bool {
    Operation::parse(query).is_some_and(|op| matches!(op.operand, Operand::Previous))
}

pub fn apply(prev: f64, query: &str) -> Option<BambooExecution> {
    let op = Operation::parse(query)?;
    if !matches!(op.operand, Operand::Previous) {
        return None;
    }
    let (expr, result) = op.compute(prev)?;
    let label = match op.symbol {
        '+' => "add",
        '-' => "sub",
        '*' => "mul",
        _ => "div",
    };
    // Keep the recorded representation readable by legacy session restores.
    let explanation = if query.chars().any(|c| c as u32 >= 0x3000) {
        format!(
            "前の結果 {} に対して {expr} = {} です。",
            format_number(prev),
            format_number(result)
        )
    } else {
        format!(
            "From the previous result {}: {expr} = {}.",
            format_number(prev),
            format_number(result)
        )
    };
    Some(BambooExecution {
        method_name: format!("followup_{label}"),
        result_value: result,
        explanation,
        bindings: BTreeMap::from([("prev".into(), prev), ("result".into(), result)]),
    })
}
