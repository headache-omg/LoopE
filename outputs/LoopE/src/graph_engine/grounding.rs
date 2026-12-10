use std::collections::BTreeSet;

use super::{GlobalNode, V4FeatureHit};
use crate::compiler::{
    MemoryBank, extract_text_features_opt, is_japanese_query_helper_hash,
    is_unigram_content_term_hash,
};

/// An answer stored for a particular question is evidence only when the
/// requested topic also explains the source question, in both directions.
pub(super) fn supports_topic_lookup(
    query: &str,
    head: &str,
    query_terms: &BTreeSet<u64>,
    use_stem: bool,
    requested_definition: bool,
) -> bool {
    let Some(question) = head.split_inclusive(['?', '？', '。']).find(|sentence| {
        sentence.ends_with(['?', '？'])
            || sentence.ends_with("か。")
            || sentence.ends_with("ですか")
    }) else {
        return true;
    };
    if crate::compiler::normalize_title_key(query) == crate::compiler::normalize_title_key(head) {
        return true;
    }
    if requested_definition
        && crate::drip_v2::IntentKind::detect_query(question)
            != crate::drip_v2::IntentKind::Definition
    {
        return false;
    }
    let head_terms: BTreeSet<_> = extract_text_features_opt(question, use_stem)
        .into_iter()
        .map(|(hash, _)| hash)
        .filter(|&hash| is_unigram_content_term_hash(hash) && !is_japanese_query_helper_hash(hash))
        .collect();
    let shared = head_terms.intersection(query_terms).count();
    shared > 0 && shared * 2 >= head_terms.len().max(query_terms.len())
}

/// Token indexes split identifiers on underscores. Intersect their component postings,
/// then verify the exact spelling and any qualifiers before promoting a payload.
pub(super) struct IdentifierLookup<'a> {
    words: Vec<&'a str>,
    component_hashes: BTreeSet<u64>,
}

impl<'a> IdentifierLookup<'a> {
    pub(super) fn parse(query: &'a str, use_stem: bool) -> Option<Self> {
        if !query.contains('_') {
            return None;
        }
        let words: Vec<_> = query.split_whitespace().collect();
        if !words
            .iter()
            .all(|word| word.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'))
        {
            return None;
        }
        let component_hashes: BTreeSet<_> = words
            .iter()
            .filter(|word| word.contains('_'))
            .flat_map(|word| extract_text_features_opt(word, use_stem))
            .map(|(h, _)| h)
            .filter(|&h| is_unigram_content_term_hash(h))
            .collect();
        (!component_hashes.is_empty()).then_some(Self {
            words,
            component_hashes,
        })
    }

    pub(super) fn candidates(
        &self,
        bank: &MemoryBank,
        eligible: &[usize],
        hits: &[V4FeatureHit],
        allowed: Option<&BTreeSet<GlobalNode>>,
    ) -> BTreeSet<GlobalNode> {
        let mut verified = BTreeSet::new();
        for &db_index in eligible {
            let Some((_, _, db)) = bank.db_by_index(db_index) else {
                continue;
            };
            let mut lists: Vec<_> = hits
                .iter()
                .filter(|hit| self.component_hashes.contains(&hit.hash))
                .filter_map(|hit| hit.db_hits.iter().find(|(idx, _)| *idx == db_index))
                .map(|(_, postings)| postings)
                .collect();
            lists.sort_by_key(|list| list.len());
            let Some((rarest, remaining)) = lists.split_first() else {
                continue;
            };
            let candidates = rarest
                .iter()
                .map(|p| GlobalNode {
                    db_index,
                    node_id: p.node_id,
                })
                .filter(|node| allowed.is_none_or(|nodes| nodes.contains(node)))
                .filter(|node| {
                    remaining.iter().all(|ps| {
                        ps.binary_search_by_key(&node.node_id, |p| p.node_id)
                            .is_ok()
                    })
                })
                .take(48);
            for candidate in candidates {
                let Ok(payload) = db.read_payload(candidate.node_id) else {
                    continue;
                };
                let fields = [
                    payload.title.as_str(),
                    payload.prompt.as_str(),
                    payload.body.as_str(),
                ];
                if self.words.iter().all(|word| {
                    fields.iter().any(|field| {
                        field
                            .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
                            .any(|token| token.eq_ignore_ascii_case(word))
                    })
                }) {
                    verified.insert(candidate);
                }
            }
        }
        verified
    }
}

/// A negative answer from a structural evidence gate must survive attempts to
/// retry the same question with fewer qualifiers or via semantic similarity.
pub(super) fn rejects_relaxed_lookup(reason: &str) -> bool {
    matches!(
        reason,
        "source-question-mismatch"
            | "source-question-no-match"
            | "question-focus-mismatch"
            | "question-focus-no-match"
            | "identifier-no-match"
            | "negation-polarity-break"
            | "di-polarity-gate-break"
            | "ambiguous-title"
            | "narrower-headword"
    ) || reason.starts_with("role-binding-conflict-break")
}

pub(super) fn title_sense(title: &str, query: &str) -> Option<String> {
    let (head, sense) = title.rsplit_once(['(', '（'])?;
    let sense = sense.strip_suffix([')', '）'])?.trim();
    (!sense.is_empty()
        && crate::compiler::normalize_title_key(head)
            == crate::compiler::normalize_title_key(query))
    .then(|| sense.to_lowercase())
}

/// An encyclopedia head may answer an attribute question about its subject.
/// A partial match *inside* another title does not establish that subject.
pub(super) fn query_mentions_title(query: &str, title: &str) -> bool {
    let title = crate::compiler::normalize_title_key(title);
    !title.is_empty() && crate::compiler::normalize_title_key(query).contains(&title)
}

/// Bare headword retrieval cannot use lexical containment to narrow the user's
/// subject. Parenthesized disambiguators and explicit source prompts retain
/// their defined senses. Independently retrieved synonyms need separate evidence.
pub(super) fn narrower_headword(word: &str, payload: &crate::compiler::NodePayload) -> bool {
    let title = crate::compiler::normalize_title_key(&payload.title);
    if title == word || !title.contains(word) || title_sense(&title, word).is_some() {
        return false;
    }
    crate::compiler::normalize_title_key(&payload.prompt) != word
}

pub(super) fn bare_headword(query: &str, terms: &BTreeSet<u64>) -> Option<String> {
    let query = query.trim();
    (terms.len() == 1
        && query.chars().all(char::is_alphanumeric)
        && crate::drip_v2::detect_query_structure(query)
            == crate::drip_v2::QueryStructure::KeywordTopic)
        .then(|| crate::compiler::normalize_title_key(query))
}

/// A record may publish a headword as an entity key and use an annotated title.
/// The entity probe uses the same hash as the compiler and the existing index.
pub(super) fn lookup_probes(query: &str) -> Vec<(u64, f64)> {
    let mut probes = crate::compiler::extract_title_link_hashes(query);
    let key = query.trim();
    if !key.is_empty() && key.chars().all(|c| c.is_alphanumeric() || c == ' ') {
        probes.push((crate::compiler::entity_key_hash(key), 1.0));
        let lower = key.to_lowercase();
        if lower != key {
            probes.push((crate::compiler::entity_key_hash(&lower), 1.0));
        }
    }
    probes
}
