//! A shared coordinate space for comparing two fresh texts with a conversation map.
//! Stored graph vectors keep the feature space with which their DB was compiled.
use crate::compiler::extract_text_features;
use crate::knowledge::cosine_similarity;
use crate::lexicon::{Lexicon, LexiconMode};
use std::sync::OnceLock;

fn map() -> Result<Option<&'static Lexicon>, &'static str> {
    static MAP: OnceLock<Result<Option<Lexicon>, String>> = OnceLock::new();
    MAP.get_or_init(|| {
        let Some(path) = std::env::var_os("LOOPE_CHAT_LEXICON") else {
            return Ok(None);
        };
        let path = path
            .to_str()
            .ok_or("conversation lexicon path is not UTF-8")?;
        Lexicon::load(path, LexiconMode::Lex)
            .map(Some)
            .map_err(|e| format!("cannot open conversation lexicon {path}: {e}"))
    })
    .as_ref()
    .map(Option::as_ref)
    .map_err(String::as_str)
}

/// Number of axes and mapped features used to compare conversation turns.
pub fn dimensions_and_terms() -> Result<Option<(usize, usize)>, &'static str> {
    Ok(map()?.map(|m| (m.k, m.len())))
}

fn vector(map: &Lexicon, text: &str) -> (Vec<f32>, f32) {
    let features = extract_text_features(text)
        .into_iter()
        .map(|(hash, count)| (hash, count as f64))
        .collect::<Vec<_>>();
    map.lex_subvector(&features)
}

pub(crate) fn similarity(a: &str, b: &str) -> Option<f32> {
    let map = map().ok()??;
    let (a, a_cov) = vector(map, a);
    let (b, b_cov) = vector(map, b);
    (a_cov > 0.0 && b_cov > 0.0).then(|| cosine_similarity(&a, &b) * a_cov.min(b_cov))
}
