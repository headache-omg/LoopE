//! Separate the speech act from its topic before graph traversal. An exact
//! dialogue head is a candidate; its stored answer may require a different
//! previous turn (e.g. two conversations sharing “tell me more”).
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::compiler::{
    BinaryGraphDb, EdgeKind, MemoryBank, MountLang, NodeKind, detect_query_language,
    extract_text_features, extract_title_link_hashes, is_content_term_hash, normalize_title_key,
    term_feature_hash, to_head_feature_hash,
};
use crate::graph_engine::{GlobalNode, GraphQueryConfig};

fn exact_dialogues(bank: &MemoryBank, query: &str, lang: MountLang) -> BTreeSet<GlobalNode> {
    let key = normalize_title_key(query);
    let probe = extract_title_link_hashes(&key)
        .into_iter()
        .find(|(_, coverage)| *coverage == 1.0);
    let mut nodes = BTreeSet::new();
    let Some((hash, _)) = probe else { return nodes };
    for i in 0..bank.db_count() {
        if !bank.db_lang(i).matches(lang) {
            continue;
        }
        let Some((_, _, db)) = bank.db_by_index(i) else {
            continue;
        };
        let Some((_, ids)) = db.lookup_feature(hash) else {
            continue;
        };
        for id in ids {
            if !db.node(id).is_some_and(|n| n.kind == NodeKind::Dialogue) {
                continue;
            }
            let Ok(p) = db.read_payload(id) else { continue };
            let head = if p.prompt.is_empty() {
                &p.title
            } else {
                &p.prompt
            };
            if normalize_title_key(head) == key {
                nodes.insert(GlobalNode {
                    db_index: i,
                    node_id: id,
                });
            }
        }
    }
    nodes
}

fn adjacent_dialogues(bank: &MemoryBank, previous: &(String, String)) -> BTreeSet<GlobalNode> {
    let mut adjacent = BTreeSet::new();
    for node in exact_dialogues(bank, &previous.0, detect_query_language(&previous.0)) {
        let (_, _, db) = bank.db_by_index(node.db_index).unwrap();
        // The same user utterance can appear in unrelated conversations.
        if db
            .read_payload(node.node_id)
            .is_ok_and(|p| p.body == previous.1)
        {
            adjacent.extend(
                db.edges_of(node.node_id)
                    .into_iter()
                    .filter(|edge| edge.kind == EdgeKind::DialogueSequence)
                    .map(|edge| GlobalNode {
                        db_index: node.db_index,
                        node_id: edge.target,
                    }),
            );
        }
    }
    adjacent
}

/// Repeated ASCII laughter or punctuation carries little language evidence.
pub(super) fn query_language(query: &str, previous: Option<&(String, String)>) -> MountLang {
    let lang = detect_query_language(query);
    let q = normalize_title_key(query);
    if let Some((prompt, reply)) = previous
        && (lang == MountLang::Any
            || q.len() >= 3 && q.is_ascii() && q.bytes().all(|c| Some(&c) == q.as_bytes().first()))
    {
        let prior = detect_query_language(reply);
        return if prior == MountLang::Any {
            detect_query_language(prompt)
        } else {
            prior
        };
    }
    lang
}

fn compact(text: &str) -> String {
    normalize_title_key(text)
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}

/// Elongation and sentence-final particles can vary without changing the
/// subject. Strip them from both complete clauses before comparing. A
/// shared prefix by itself is not evidence (e.g. それな / それなら).
fn reaction_stem(clause: &str) -> String {
    let text = compact(clause);
    let text = text.trim_end_matches(['ー', 'ぁ', 'ぇ', 'ぉ']);
    let stem = ["だね", "よね", "ね", "な", "よ"]
        .iter()
        .find_map(|particle| text.strip_suffix(particle))
        .filter(|stem| stem.chars().count() >= 2)
        .unwrap_or(text);
    stem.to_owned()
}

const CLAUSE_ENDS: [char; 8] = ['、', '。', '！', '？', '…', ',', '!', '?'];

fn clause_evidence(query: &str) -> Vec<(String, BTreeSet<u64>)> {
    query
        .split(CLAUSE_ENDS)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|clause| {
            let terms = extract_text_features(clause)
                .into_iter()
                .map(|(h, _)| h)
                .filter(|h| is_content_term_hash(*h))
                .collect();
            (compact(clause), terms)
        })
        .collect()
}

fn close_heads(
    bank: &MemoryBank,
    query: &str,
    lang: MountLang,
    report: bool,
    offered_topic: bool,
    config: GraphQueryConfig,
) -> BTreeSet<GlobalNode> {
    let features = extract_text_features(query);
    let terms: BTreeSet<_> = features
        .iter()
        .filter(|(h, _)| is_content_term_hash(*h))
        .map(|(h, _)| *h)
        .collect();
    let form = compact(query);
    let query_clauses = clause_evidence(query);
    let stem = reaction_stem(query);
    let mut keys = if terms.is_empty() {
        features.iter().map(|(h, _)| *h).collect()
    } else {
        terms.clone()
    };
    if stem != form && !report {
        keys.extend(
            extract_text_features(&stem)
                .into_iter()
                .map(|(hash, _)| hash),
        );
    }
    if query_clauses.len() > 1 {
        // The first clause can be all kana, and the second may contain a
        // single kanji root. Give both clauses a chance to reach the index.
        keys.extend(features.iter().map(|(h, _)| *h));
    }
    let mut result = BTreeSet::new();
    if form.is_empty() {
        return result;
    }
    for i in 0..bank.db_count() {
        if !bank.db_lang(i).matches(lang) {
            continue;
        }
        let Some((_, _, db)) = bank.db_by_index(i) else {
            continue;
        };
        let mut support = HashMap::<u32, f32>::new();
        for &term in &keys {
            let head = (!db.is_v4()).then(|| to_head_feature_hash(term)).flatten();
            let posting = head
                .and_then(|h| db.lookup_weighted_feature(h))
                .or_else(|| db.lookup_weighted_feature(term));
            let Some((df, _, postings)) = posting else {
                continue;
            };
            let idf = ((db.node_count() + 1) as f32 / (df as f32 + 1.))
                .ln()
                .max(0.)
                + 1.;
            for p in postings {
                if db.is_v4() && p.field == crate::format_v4::PostingField::Body {
                    continue;
                }
                *support.entry(p.node_id).or_default() +=
                    idf * (1. + f32::from(p.weight_q) / 16383.);
            }
        }
        let mut ids: Vec<_> = support.into_iter().collect();
        ids.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (id, _) in ids.into_iter().take(config.candidate_count) {
            if !db.node(id).is_some_and(|n| n.kind == NodeKind::Dialogue) {
                continue;
            }
            let Ok(p) = db.read_payload(id) else { continue };
            let head = if p.prompt.is_empty() {
                &p.title
            } else {
                &p.prompt
            };
            if !query.contains(['?', '？']) && head.contains(['?', '？']) && report {
                continue;
            }
            let head_form = compact(head);
            let clauses = head.split(CLAUSE_ENDS);
            let same = head_form == form || clauses.clone().any(|c| compact(c) == form);
            let aligned = query_clauses.len() > 1 && {
                let heads = clause_evidence(head);
                // Preserve clause order and the content of each clause.
                heads.len() == query_clauses.len()
                    && heads
                        .iter()
                        .zip(&query_clauses)
                        .any(|((h, _), (q, _))| h == q)
                    && heads
                        .iter()
                        .zip(&query_clauses)
                        .all(|((h, ht), (q, qt))| h == q || !qt.is_empty() && qt.is_subset(ht))
            };
            let near = stem.chars().count() >= 2
                && lang == MountLang::Ja
                && !report
                && clauses.into_iter().any(|c| reaction_stem(c) == stem);
            let fits_report = report && {
                let head_terms: BTreeSet<_> = extract_text_features(head)
                    .into_iter()
                    .map(|(h, _)| h)
                    .filter(|h| is_content_term_hash(*h))
                    .collect();
                let shared = terms.intersection(&head_terms).count();
                shared > 0
                    && shared as f32 / terms.union(&head_terms).count() as f32
                        >= config.policy.min_similarity_threshold
            };
            // A bare subject offered in answer to an invitation may match a
            // longer dialogue head. Only admit a question about that subject.
            // An example's statement could assert a preference the user
            // never expressed.
            let asks_about_topic = offered_topic
                && !form.is_empty()
                && head_form.contains(&form)
                && compact(&p.body).contains(&form)
                && p.body.trim_end().ends_with(['?', '？'])
                && !p
                    .body
                    .trim_end_matches(['?', '？'])
                    .contains(['。', '！', '!', '?', '？']);
            if same || near || aligned || fits_report || asks_about_topic {
                result.insert(GlobalNode {
                    db_index: i,
                    node_id: id,
                });
            }
        }
    }
    result
}

pub(super) fn rejects_explanation(query: &str) -> bool {
    let key = normalize_title_key(query);
    let first = key
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_end_matches(',');
    matches!(first, "no" | "not") && !query.contains(['?', '？'])
}

/// A short response without a new topic can leave the last resolved subject
/// in the session. Interrogatives and inflected reports introduce new work.
pub(super) fn continues_topic(query: &str) -> bool {
    let mut clauses = query
        .split(['、', ',', '。', '！', '!'])
        .map(str::trim)
        .filter(|s| !s.is_empty());
    clauses.next().is_some_and(feedback_clause) && clauses.all(feedback_clause)
}

fn feedback_clause(query: &str) -> bool {
    let key = compact(query);
    if key.is_empty() || query.contains(['?', '？']) || key.chars().count() > 12 {
        return false;
    }
    if key.is_ascii() {
        return matches!(
            key.as_str(),
            "ok" | "okay" | "yes" | "no" | "thanks" | "thankyou"
        ) || key.len() >= 3 && key.bytes().all(|c| c == key.as_bytes()[0]);
    }
    // Closed discourse markers. Kana-only spelling by itself cannot
    // distinguish an interjection from a named topic such as くじら.
    let key = key.trim_end_matches(['ー', 'ぇ', 'ぁ']);
    let feedback = key.strip_suffix('ね').unwrap_or(key);
    matches!(
        feedback,
        "なるほど"
            | "ありがとう"
            | "了解"
            | "わかった"
            | "うん"
            | "はい"
            | "そっか"
            | "そうか"
            | "そうなんだ"
    ) || key
        .strip_prefix('へ')
        .is_some_and(|vowels| vowels.chars().all(|c| matches!(c, 'え' | 'ぇ' | 'ー')))
}

/// Recognize an addressed remark or first-person report from its grammatical
/// form. A question with its own subject is routed by the knowledge resolver.
pub(super) fn social_turn(query: &str) -> bool {
    let key = normalize_title_key(query);
    if query.contains(['?', '？']) || key.is_empty() || requests_information(&key) {
        return false;
    }
    if key.is_ascii() {
        let mut words = key.split_whitespace();
        return matches!(
            words.next(),
            Some("i" | "i'm" | "i've" | "i’d" | "we" | "we're")
        ) && words.next().is_some()
            || continues_topic(query);
    }
    !(key.ends_with("とは") || key.ends_with("ですか") || key.ends_with("ますか"))
        && ([
            "んだよ",
            "たんだ",
            "なんだ",
            "だった",
            "たい",
            "しよう",
            "たよ",
            "だよ",
            "だね",
            "だな",
            "ですね",
        ]
        .iter()
        .any(|ending| key.ends_with(ending))
            || case_marked_report(&key)
            || ["が好き", "は好き", "が苦手", "は苦手"]
                .iter()
                .any(|predicate| {
                    key.strip_suffix(predicate)
                        .is_some_and(|subject| !subject.is_empty())
                })
            || continues_topic(query))
}

fn case_marked_report(key: &str) -> bool {
    let finite = key.ends_with(['た', 'だ']) || key.ends_with("ます") || key.ends_with("です");
    finite
        && ["を", "に", "へ", "から", "が", "で", "は"]
            .iter()
            .any(|case| {
                key.rsplit_once(case).is_some_and(|(argument, predicate)| {
                    !argument.is_empty() && predicate.chars().count() >= 2
                })
            })
}

pub(super) fn requests_information(key: &str) -> bool {
    let key = key.trim_end_matches(['。', '！', '!']);
    [
        "教えて",
        "教えてください",
        "教えてほしい",
        "知りたい",
        "調べて",
        "調べてください",
    ]
    .iter()
    .any(|ending| key.ends_with(ending))
        || [
            "何が",
            "何を",
            "誰が",
            "どこで",
            "どこへ",
            "なぜ",
            "どうして",
        ]
        .iter()
        .any(|probe| key.contains(probe))
}

fn conversation_only(query: &str, previous: Option<&(String, String)>) -> bool {
    let key = normalize_title_key(query);
    if requests_information(&key) {
        return false;
    }
    let words: Vec<_> = key.split_whitespace().collect();
    if matches!(words.as_slice(), ["no"] | ["yes"])
        || matches!(
            words.as_slice(),
            ["you", "are" | "were", ..] | ["you're", ..]
        )
        || previous.is_some() && matches!(words.as_slice(), ["no" | "not", ..])
    {
        return true;
    }
    if let Some((prior, _)) = previous {
        let prior = normalize_title_key(prior);
        let rejected = rejects_explanation(&prior);
        if rejected && key.is_ascii() && words.len() <= 2 && !query.contains('?') {
            return true;
        }
    }
    // A kana-only interjection in the middle of a conversation supplies no
    // substantive title for a knowledge lookup. Explicit new questions and
    // history-free dictionary lookups still go through the knowledge graph.
    previous.is_some()
        && !key.is_ascii()
        && key.chars().count() <= 16
        && key.chars().any(|c| ('ぁ'..='ゖ').contains(&c))
        && (crate::cancellation::extract_cancel_terms(&key).is_empty()
            || key.ends_with(['ね', 'よ']))
        && !key.ends_with("とは")
        && !key.ends_with("って何")
}

fn topic_terms(text: &str) -> BTreeSet<String> {
    crate::cancellation::extract_cancel_terms(text)
        .into_iter()
        .filter(|term| term.chars().count() >= 2)
        .collect()
}

fn distinctive(db: &BinaryGraphDb, body: &str, term: &str) -> bool {
    // A term present in a small fraction of source heads/bodies is evidence
    // that this reply introduces a specific subject. Unindexed terms give no
    // estimate and are not used to reject a candidate.
    // Japanese verb stems such as 爆笑 in 爆笑した are not necessarily a
    // change of subject. Look for nominal use before applying rarity.
    let nominal = term.is_ascii()
        || body.match_indices(term).any(|(i, _)| {
            let tail = &body[i + term.len()..];
            [
                "の", "は", "が", "を", "に", "と", "へ", "で", "から", "まで", "って",
            ]
            .iter()
            .any(|suffix| tail.starts_with(suffix))
        });
    nominal
        && db
            .lookup_feature(term_feature_hash(term))
            .is_some_and(|(df, _)| df as f64 <= (db.node_count() as f64).sqrt())
}

fn modifies_known_subject(body: &str, term: &str, known: &BTreeSet<String>) -> bool {
    body.match_indices(term).any(|(start, _)| {
        body[..start].strip_suffix('の').is_some_and(|modifier| {
            known
                .iter()
                .any(|antecedent| modifier.ends_with(antecedent))
        })
    })
}

/// For a short continuation, a topic explicitly foregrounded in a stored
/// reply must already have an antecedent. Check independently of incidental
/// words shared by the rest of the answer.
fn ungrounded_subject(body: &str, known: &BTreeSet<String>) -> bool {
    body.split(['。', '！', '？', '、', '!', '?'])
        .any(|clause| {
            let Some((subject, _)) = clause.split_once('は') else {
                return false;
            };
            let subject = topic_terms(subject);
            !subject.is_empty() && subject.is_disjoint(known)
        })
}

pub(super) fn candidates(
    bank: &MemoryBank,
    query: &str,
    previous: Option<&(String, String)>,
    personal_update: bool,
    force_social: bool,
    config: GraphQueryConfig,
) -> Option<BTreeSet<GlobalNode>> {
    let lang = query_language(query, previous);
    let only_dialogue = personal_update
        || force_social
        || social_turn(query)
        || conversation_only(query, previous)
        || lang != detect_query_language(query);
    if !only_dialogue
        && crate::drip_v2::IntentKind::detect_query(query) != crate::drip_v2::IntentKind::General
    {
        return None;
    }
    let exact = exact_dialogues(bank, query, lang);
    let previous_report = previous.is_some_and(|(p, _)| {
        !p.contains(['?', '？'])
            && p.trim_end_matches(['。', '！', '!'])
                .ends_with(['た', 'だ'])
    });
    let bare_reply = previous_report
        && lang == MountLang::Ja
        && query.chars().count() <= 3
        && query.chars().all(|c| ('一'..='龯').contains(&c));
    let weak_japanese = previous.is_some()
        && lang == MountLang::Ja
        && query.chars().count() <= 8
        && !query.trim().ends_with("とは");
    let mut pool = exact.clone();
    if only_dialogue || weak_japanese {
        pool.extend(close_heads(
            bank,
            query,
            lang,
            personal_update,
            force_social,
            config,
        ));
    }
    if pool.is_empty() {
        return (only_dialogue || bare_reply).then_some(pool);
    }
    if let Some(previous) = previous
        && !previous.1.is_empty()
    {
        let adjacent = adjacent_dialogues(bank, previous);
        if pool.iter().any(|n| adjacent.contains(n)) {
            pool.retain(|n| adjacent.contains(n));
            return Some(pool);
        }
    }
    // An independent information request establishes a new subject. Only a
    // short conversational continuation needs support from the preceding turn.
    if personal_update && !exact.is_empty()
        || !only_dialogue && (query.chars().count() > 16 || topic_terms(query).len() > 1)
    {
        return Some(if exact.is_empty() { pool } else { exact });
    }
    let context = previous
        .map(|(prompt, reply)| format!("{prompt} {reply}"))
        .unwrap_or_default();
    let mut known = topic_terms(&context);
    known.extend(topic_terms(query));
    // Require independent stored utterances for corpus-derived topic support.
    // Identical rows or a prompt that supplies the topic itself cannot vote.
    let mut responses = Vec::new();
    let mut support = BTreeMap::<String, BTreeSet<u64>>::new();
    for node in pool {
        let (_, _, db) = bank.db_by_index(node.db_index).unwrap();
        let Ok(p) = db.read_payload(node.node_id) else {
            continue;
        };
        let head = if p.prompt.is_empty() {
            &p.title
        } else {
            &p.prompt
        };
        let head_terms = topic_terms(head);
        let terms = topic_terms(&p.body);
        let response_hash = term_feature_hash(&compact(&p.body));
        for term in terms.difference(&head_terms) {
            support
                .entry(term.clone())
                .or_default()
                .insert(response_hash);
        }
        responses.push((node, p, terms));
    }
    let conversation_terms = known.clone();
    known.extend(
        support
            .into_iter()
            .filter(|(_, replies)| replies.len() >= 2)
            .map(|(term, _)| term),
    );
    let mut ranked = Vec::new();
    for (node, p, terms) in responses {
        let (_, _, db) = bank.db_by_index(node.db_index).unwrap();
        let shared = terms.intersection(&known).count();
        if ungrounded_subject(&p.body, &known)
            || terms.difference(&known).any(|term| {
                distinctive(db, &p.body, term) && !modifies_known_subject(&p.body, term, &known)
            })
        {
            continue;
        }
        let current_overlap = terms.intersection(&conversation_terms).count();
        let similarity = if current_overlap == 0 || context.is_empty() {
            0.0
        } else {
            crate::chat_lexicon::similarity(&context, &p.body)
                .unwrap_or(0.0)
                .clamp(0.0, 1.0)
        };
        ranked.push((
            node,
            current_overlap as f32
                + (shared as f32).min(1.0)
                + similarity
                + if exact.contains(&node) { 1.0 } else { 0.0 },
        ));
    }
    let best = ranked.iter().map(|(_, s)| *s).fold(0.0_f32, f32::max);
    Some(
        ranked
            .into_iter()
            .filter(|(_, s)| best - s <= config.policy.min_similarity_threshold)
            .map(|(node, _)| node)
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feedback_preserves_topics_but_named_subjects_and_reports_can_replace_them() {
        for feedback in ["なるほどね。", "へえ〜", "へえ、ありがとう！", "thanks!"]
        {
            assert!(continues_topic(feedback), "{feedback}");
        }
        for subject in ["くじら", "さくら", "うどん", "あれとは？"] {
            assert!(!continues_topic(subject), "{subject}");
        }
        for report in [
            "京都に行きたい",
            "くじらの話にしよう",
            "野球が好きなんだ",
            "阿蘇山が好き",
            "水泳は苦手",
            "昨日映画を見た。",
            "学校から帰った。",
            "私は週末に出かけます。",
        ] {
            assert!(social_turn(report), "{report}");
            assert!(!continues_topic(report), "{report}");
        }
        for question in [
            "何が起きた？",
            "水泳が好き？",
            "何が起きた",
            "富士山について教えて",
            "桜の種類を知りたい。",
        ] {
            assert!(!social_turn(question), "{question}");
        }
    }

    #[test]
    fn two_clause_match_checks_both_the_changed_verb_and_reply_subject() {
        let mut db = BinaryGraphDb::create_empty(64).unwrap();
        let head = "ありがとう、相談に乗ってもらいました。";
        let mut ids = Vec::new();
        for body in [
            "相談してくれてありがとう。",
            "相談できてよかったね。温泉でゆっくりしてね。",
        ] {
            ids.push(
                db.inject_node(
                    head.into(),
                    body.into(),
                    head.into(),
                    NodeKind::Dialogue,
                    &[],
                    vec![],
                )
                .unwrap(),
            );
        }
        let mut bank = MemoryBank::default();
        bank.mount_base_db_with_lang("dialogue", db, MountLang::Ja)
            .unwrap();
        let matches = |query| {
            candidates(&bank, query, None, false, true, GraphQueryConfig::default()).unwrap()
        };
        assert_eq!(
            matches("ありがとう、相談に乗ってくれた。"),
            [GlobalNode {
                db_index: 0,
                node_id: ids[0]
            }]
            .into()
        );
        assert!(matches("ありがとう、旅行に行きました。").is_empty());
    }

    #[test]
    fn offered_subject_can_retrieve_a_question_from_a_longer_dialogue_head() {
        let mut db = BinaryGraphDb::create_empty(64).unwrap();
        let head = "陶芸が趣味なんだ。";
        let mut ids = Vec::new();
        for body in [
            "陶芸のどこが好き？",
            "それは良かったね。毎週陶芸をやっているの？",
        ] {
            ids.push(
                db.inject_node(
                    head.into(),
                    body.into(),
                    head.into(),
                    NodeKind::Dialogue,
                    &[],
                    vec![],
                )
                .unwrap(),
            );
        }
        let mut bank = MemoryBank::default();
        bank.mount_base_db_with_lang("dialogue", db, MountLang::Ja)
            .unwrap();
        let nodes = candidates(
            &bank,
            "陶芸",
            None,
            false,
            true,
            GraphQueryConfig::default(),
        )
        .unwrap();
        assert_eq!(
            nodes,
            [GlobalNode {
                db_index: 0,
                node_id: ids[0]
            }]
            .into()
        );
    }

    #[test]
    fn an_exact_reaction_head_requires_support_for_the_answer_subject() {
        let mut db = BinaryGraphDb::create_empty(64).unwrap();
        let head = "なるほど";
        let metals = db
            .inject_node(
                head.into(),
                "金属の世界は奥が深いよ。".into(),
                head.into(),
                NodeKind::Dialogue,
                &[],
                Vec::new(),
            )
            .unwrap();
        let botany = db
            .inject_node(
                head.into(),
                "植物の種類は多いよ。".into(),
                head.into(),
                NodeKind::Dialogue,
                &[],
                Vec::new(),
            )
            .unwrap();
        let mut bank = MemoryBank::default();
        bank.mount_base_db_with_lang("replies", db, MountLang::Ja)
            .unwrap();
        let cfg = GraphQueryConfig::default();
        for (prior, expected) in [
            ("タコの心臓は3つだよ。", None),
            ("金属にはいろいろあるよ。", Some(metals)),
            ("植物について調べたよ。", Some(botany)),
        ] {
            let history = ("豆知識は？".to_string(), prior.to_string());
            let nodes = candidates(&bank, head, Some(&history), false, false, cfg).unwrap();
            let ids: Vec<_> = nodes.into_iter().map(|node| node.node_id).collect();
            assert_eq!(ids, expected.into_iter().collect::<Vec<_>>(), "{prior}");
        }
        assert!(
            candidates(&bank, head, None, false, false, cfg)
                .unwrap()
                .is_empty()
        );
    }
}
