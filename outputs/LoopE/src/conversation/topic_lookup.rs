//! Answer a property question with a passage from the article for the conversation topic.
use super::definition::ArticleLookup;
use crate::compiler::MemoryBank;
use crate::graph_engine::VisitedNode;

pub(super) struct Fact {
    pub(super) topic: Option<String>,
    pub(super) evidence: Option<(VisitedNode, String)>,
}

#[derive(Clone, Copy)]
enum Property<'a> {
    Location,
    Height,
    Author,
    EventDate(&'a str),
    Named(&'a str),
}

fn strip_subject(text: &str) -> &str {
    let text = text.trim().trim_end_matches(['、', ',']).trim_end();
    ["について", "って", "の", "は", "が"]
        .iter()
        .find_map(|p| text.strip_suffix(p))
        .unwrap_or(text)
        .trim_matches([' ', '「', '」', '"'])
}

fn property_question(q: &str) -> Option<(&str, Property<'_>)> {
    let question_mark = q.ends_with(['?', '？']);
    let q = q.trim_end_matches(['?', '？', '。']).trim();
    let stem = ["んですか", "のですか", "の", "か"]
        .iter()
        .find_map(|suffix| q.strip_suffix(suffix))
        .unwrap_or(q);
    for suffix in [
        "誰が書いた",
        "だれが書いた",
        "誰が書きました",
        "だれが書きました",
    ] {
        if let Some(subject) = stem.strip_suffix(suffix) {
            return Some((
                strip_subject(subject.trim_end_matches('を')),
                Property::Author,
            ));
        }
    }
    if let Some((subject, tail)) = stem.split_once("いつ") {
        let event = ["しました", "された", "した"]
            .iter()
            .find_map(|suffix| tail.strip_suffix(suffix))?;
        if !event.is_empty()
            && event.chars().count() <= 12
            && event
                .chars()
                .all(|c| matches!(c, '㐀'..='鿿' | 'ァ'..='ヿ'))
        {
            return Some((strip_subject(subject), Property::EventDate(event)));
        }
    }
    if let Some(subject) = q.strip_prefix("where is ") {
        return Some((subject.trim_end_matches(" located"), Property::Location));
    }
    for prefix in ["how tall is ", "how high is "] {
        if let Some(subject) = q.strip_prefix(prefix) {
            return Some((subject, Property::Height));
        }
    }
    for suffix in [
        "どこにあるの",
        "どこにある",
        "どこにありますか",
        "どこにあるんですか",
        "どこにあります",
        "どこに位置する",
        "何県にあるの",
        "何県にある",
        "何県",
        "どこですか",
        "どこ",
    ] {
        if let Some(subject) = q.strip_suffix(suffix) {
            return Some((strip_subject(subject), Property::Location));
        }
    }
    for suffix in [
        "どのくらい高い",
        "どれくらい高い",
        "どのくらい高いの",
        "どれくらい高いの",
    ] {
        if let Some(subject) = q.strip_suffix(suffix) {
            return Some((strip_subject(subject), Property::Height));
        }
    }
    // A nominal question can omit both its subject and its copula in Japanese.
    let field = [
        "を教えてください",
        "を教えて",
        "はいくつですか",
        "は誰ですか",
        "は誰",
        "はだれ",
        "ってどのくらい",
        "ってどれくらい",
        "は何人ですか",
        "は何人",
        "はいくつ",
        "はどれくらいですか",
        "はどのくらいですか",
        "はどれくらい",
        "はどのくらい",
        "は何ですか",
        "は何",
        "は",
    ]
    .iter()
    .find_map(|suffix| q.strip_suffix(suffix))
    .or_else(|| question_mark.then_some(q))?;
    let (subject, field) = ["その", "この", "あの"]
        .iter()
        .find_map(|p| field.strip_prefix(p).map(|field| ("", field)))
        .or_else(|| field.rsplit_once('の'))
        .unwrap_or(("", field));
    use crate::drip_v2::IntentKind;
    if field.ends_with('方')
        || matches!(
            IntentKind::detect_query(field),
            IntentKind::HowTo
                | IntentKind::Advice
                | IntentKind::Reason
                | IntentKind::Comparison
                | IntentKind::Definition
        )
    {
        return None;
    }
    let property = match field {
        "標高" | "高さ" | "全高" => Property::Height,
        "作者" | "著者" => Property::Author,
        "場所" | "所在地" | "位置" => Property::Location,
        // Treat a bare noun as a field only when it is an unambiguous attribute.
        _ if (!subject.is_empty()
            || ["その", "この", "あの"].iter().any(|p| q.starts_with(p))
            || [
                "人口",
                "面積",
                "距離",
                "体積",
                "深さ",
                "長さ",
                "所在地",
                "登録番号",
                "色",
                "名称",
            ]
            .contains(&field))
            && field.chars().count() <= 16
            && field.chars().all(|c| c.is_alphanumeric())
            && !field.is_empty() =>
        {
            Property::Named(field)
        }
        _ => return None,
    };
    Some((strip_subject(subject), property))
}

impl Property<'_> {
    fn labels(&self) -> &[&str] {
        match self {
            Self::Location => &["所在地", "場所", "位置", "location"],
            Self::Height => &[
                "標高",
                "高さ",
                "全高",
                "最高点",
                "最高地点",
                "height",
                "elevation",
            ],
            Self::Author => &["作者", "著者", "author"],
            Self::Named(field) | Self::EventDate(field) => std::slice::from_ref(field),
        }
    }

    fn matches(&self, text: &str) -> bool {
        let lower = text.to_lowercase();
        match self {
            Self::EventDate(_) => false, // Bound to a dated clause in event_passage.
            Self::Location => [
                "にある",
                "に広がる",
                "にあります",
                "に位置",
                "に所在",
                "にまたが",
                "に跨",
                "所在地は",
                "所在地：",
                "所在地:",
                " is located ",
                " is situated ",
                " lies in ",
                " is in ",
            ]
            .iter()
            .any(|key| lower.contains(key)),
            Self::Height => {
                self.labels().iter().any(|key| value_follows(&lower, key))
                    || (lower.chars().any(|c| c.is_numeric())
                        && [
                            " meters tall",
                            " metres tall",
                            " feet tall",
                            " metres high",
                            " meters high",
                        ]
                        .iter()
                        .any(|key| lower.contains(key)))
            }
            Self::Author => [
                "作者は",
                "著者は",
                "が書いた",
                "が著した",
                "の著作",
                "written by ",
            ]
            .iter()
            .any(|predicate| lower.contains(predicate)),
            Self::Named(field)
                if ["人口", "面積", "体積", "距離", "長さ", "深さ"].contains(field) =>
            {
                value_follows(&lower, field)
            }
            Self::Named(field) => lower.match_indices(field).any(|(index, key)| {
                let tail = lower[index + key.len()..].trim_start();
                ["は", "が", "：", ":", " is "]
                    .iter()
                    .any(|p| tail.starts_with(p.trim_start()))
            }),
        }
    }
}

// Bind a quantity to its field before accepting dates or other numbers from the sentence.
fn value_follows(text: &str, key: &str) -> bool {
    text.match_indices(key).any(|(index, key)| {
        let tail = text[index + key.len()..].trim_start();
        let tail = ["は", "が", "：", ":", "is ", "of "]
            .iter()
            .find_map(|prefix| tail.strip_prefix(prefix))
            .unwrap_or(tail)
            .trim_start();
        let tail = [
            "およそ",
            "約",
            "最大",
            "おおよそ",
            "approximately ",
            "about ",
        ]
        .iter()
        .find_map(|prefix| tail.strip_prefix(prefix))
        .unwrap_or(tail)
        .trim_start();
        tail.starts_with(char::is_numeric)
    })
}

fn heading(lookup: &ArticleLookup, subject: &str, property: &Property<'_>) -> Option<VisitedNode> {
    let mut found = None;
    for &label in property.labels() {
        let title = if label.is_ascii() {
            format!("{label} of {subject}")
        } else {
            format!("{subject}の{label}")
        };
        if let Some(node) = lookup.find(&title) {
            if found.is_some() {
                return None;
            }
            found = Some(node);
        }
    }
    found
}

fn sentences(text: &str) -> impl Iterator<Item = &str> {
    text.split(['\n', '\r'])
        .flat_map(|line| line.split_inclusive(['。', '！', '？']))
        .flat_map(|part| {
            // Retain final punctuation and decimal points in quantitative passages.
            let mut remaining = part;
            std::iter::from_fn(move || {
                remaining = remaining.trim_start();
                if remaining.is_empty() {
                    return None;
                }
                let end = remaining.find(". ").map_or(remaining.len(), |i| i + 1);
                let (sentence, rest) = remaining.split_at(end);
                remaining = rest;
                Some(sentence.trim())
            })
        })
}

// A year must be a calendar year, not a duration such as "3年後". Month/day
// markers permit month precision or dates expressed relative to a preceding year.
fn calendar_date(text: &str) -> bool {
    text.char_indices().any(|(i, unit)| {
        if !matches!(unit, '年' | '月' | '日') {
            return false;
        }
        let before = &text[..i];
        let digits = before.chars().rev().take_while(|c| c.is_numeric()).count();
        match unit {
            '年' => {
                digits >= 3
                    || digits > 0
                        && ["令和", "平成", "昭和", "大正", "明治"]
                            .iter()
                            .any(|era| before.trim_end_matches(char::is_numeric).ends_with(era))
            }
            '月' => digits > 0,
            '日' => {
                digits > 0 && !text[i + unit.len_utf8()..].starts_with(['間', '後', '前', '目'])
            }
            _ => false,
        }
    })
}

fn event_passage(body: &str, title: &str, event: &str) -> Option<String> {
    let mut found = None;
    for sentence in sentences(body) {
        let mut on_topic = true;
        for clause in sentence.split(['、', '，', ',', '；', ';']).map(str::trim) {
            if let Some((subject, _)) = clause.split_once(['は', 'が']) {
                let subject = subject.trim_start_matches(['「', '『']);
                if !subject.starts_with(event)
                    && !(subject.ends_with('に') && calendar_date(subject))
                {
                    on_topic = subject.starts_with(title);
                }
            }
            let Some((before, after)) = clause.split_once(event) else {
                continue;
            };
            if !on_topic
                || !calendar_date(clause)
                || ["予定", "延期", "中止", "なかった", "計画", "未定"]
                    .iter()
                    .any(|word| clause.contains(word))
                || !(after.is_empty()
                    || ["し", "され", "日", "は", "。"]
                        .iter()
                        .any(|ending| after.starts_with(ending)))
            {
                continue;
            }
            // Keep the antecedent with a relative date when the same sentence supplies it.
            let answer = if before.contains("同年") || before.contains("同月") {
                if !sentence
                    .find(clause)
                    .is_some_and(|i| calendar_date(&sentence[..i]))
                {
                    continue;
                }
                sentence
            } else if clause.ends_with('し') {
                // A trailing conjunctive verb is a fragment. A leading calendar expression
                // is already a complete answer and can be quoted verbatim on its own.
                clause
                    .split_once('に')
                    .map(|(date, _)| date)
                    .filter(|date| {
                        calendar_date(date)
                            && date
                                .chars()
                                .all(|c| c.is_numeric() || matches!(c, '年' | '月' | '日'))
                    })
                    .unwrap_or(sentence)
            } else {
                clause
            };
            if found.is_some_and(|prior| prior != answer) {
                return None;
            }
            found = Some(answer);
        }
    }
    found.map(str::to_owned)
}

fn credited_author(lookup: &ArticleLookup, description: &str) -> bool {
    let Some((name, work)) = description
        .split_once("による")
        .or_else(|| description.split_once('の'))
    else {
        return false;
    };
    if !["小説", "童話", "漫画", "詩集", "絵本", "戯曲"]
        .iter()
        .any(|form| work.ends_with(form))
    {
        return false;
    }
    // "日本の小説" describes a country of origin. Verify the named contributor independently.
    lookup.find(name).is_some_and(|author| {
        let lead = author.payload.body.split(" — ").next().unwrap_or("");
        ["作家", "小説家", "詩人", "漫画家", "劇作家", "著述家"]
            .iter()
            .any(|role| lead.contains(role))
    })
}

fn passage(
    lookup: &ArticleLookup,
    node: &VisitedNode,
    property: &Property<'_>,
    is_heading: bool,
) -> Option<String> {
    let body = node.payload.body.trim();
    if let Property::EventDate(event) = property {
        let title = if is_heading {
            node.payload.title.strip_suffix(event)?.strip_suffix('の')?
        } else {
            node.payload.title.as_str()
        };
        return event_passage(
            body.split_once(" — ").map_or(body, |(_, article)| article),
            title,
            event,
        );
    }
    if is_heading {
        return sentences(body).next().map(str::to_owned);
    }
    let (description, body) = body.split_once(" — ").unwrap_or(("", body));
    let title = node.payload.title.to_lowercase();
    if matches!(property, Property::Author) && credited_author(lookup, description) {
        return Some(description.into());
    }
    let mut best = None;
    for (order, sentence) in sentences(body).enumerate() {
        if !property.matches(sentence) {
            continue;
        }
        // Direct topic assertions precede incidental references elsewhere in the article.
        let subject = sentence.to_lowercase();
        let about_title = subject
            .trim_start_matches(['『', '「', '“', '"'])
            .starts_with(&title);
        if !about_title && let Some((other, _)) = sentence.split_once('は') {
            let is_property = property.labels().iter().any(|label| other.ends_with(label))
                && (!other.contains('の') || subject.contains(&title));
            if !is_property {
                continue;
            }
        }
        if !about_title
            && node.payload.title.is_ascii()
            && let Some((subject, _)) = subject.split_once(" is ")
            && subject != "it"
            && !subject.ends_with(&title)
            && !property
                .labels()
                .iter()
                .any(|label| subject.ends_with(label))
        {
            continue;
        }
        let score = (about_title, std::cmp::Reverse(order));
        if best.as_ref().is_none_or(|(old, _)| score > *old) {
            best = Some((score, sentence));
        }
    }
    if let Some((score, sentence)) = best
        && (score.0 || !property.matches(description))
    {
        Some(sentence.into())
    } else {
        property
            .matches(description)
            .then(|| description.to_owned())
    }
}

fn anaphoric(subject: &str) -> bool {
    matches!(
        subject,
        "" | "そこ"
            | "それ"
            | "これ"
            | "ここ"
            | "あれ"
            | "あそこ"
            | "it"
            | "that"
            | "there"
            | "this"
    )
}

/// Only noun phrases before topic/argument markers are eligible. This avoids looking
/// up arbitrary words in the assistant's reply, such as places used for a comparison.
fn context_subjects(context: &str) -> Vec<&str> {
    let context = context.trim().trim_end_matches(['。', '.', '！', '!']);
    let mut subjects = Vec::new();
    for clause in context.split(['、', ',', '。', '！', '!']).take(8) {
        if let Some((pos, marker)) = ["について", "の話", "って", "は", "が", "を", "に", "へ"]
            .iter()
            .filter_map(|m| clause.find(m).map(|i| (i, m)))
            .min_by_key(|p| p.0)
        {
            let head = clause[..pos].trim();
            if !head.is_empty() {
                subjects.push(head);
            }
            // A first-person subject or a time adverb can precede the real topic.
            if matches!(
                head,
                "私" | "僕" | "俺" | "昨日" | "今日" | "最近" | "今度" | "次"
            ) {
                subjects.extend(context_subjects(&clause[pos + marker.len()..]));
            }
        } else if let Some((_, object)) = [" visited ", " about ", " went to ", " saw "]
            .iter()
            .find_map(|verb| clause.split_once(verb))
        {
            subjects.push(object.trim());
        } else if !clause.trim().is_empty() {
            subjects.push(clause.trim());
        }
    }
    if subjects.len() > 1 {
        subjects.retain(|head| {
            !matches!(
                *head,
                "私" | "僕" | "俺" | "昨日" | "今日" | "最近" | "今度" | "次"
            )
        });
    }
    subjects
}

fn resolve_subject(lookup: &ArticleLookup, subject: &str, property: &Property<'_>) -> Option<Fact> {
    let root = lookup.find(subject);
    let heading = heading(lookup, subject, property);
    let topic = root
        .as_ref()
        .map(|n| n.payload.title.clone())
        .or_else(|| heading.as_ref().map(|_| subject.to_owned()))?;
    let (mut node, is_heading) = heading
        .map(|n| (n, true))
        .or_else(|| root.map(|n| (n, false)))?;
    let evidence = passage(lookup, &node, property, is_heading).map(|answer| {
        node.via = if is_heading {
            "topic-heading"
        } else {
            "topic-article"
        }
        .into();
        (node, answer)
    });
    Some(Fact {
        topic: Some(topic),
        evidence,
    })
}

fn empty() -> Fact {
    Fact {
        topic: None,
        evidence: None,
    }
}

pub(super) fn resolve(
    bank: &MemoryBank,
    query: &str,
    previous: Option<&(String, String)>,
    active_topic: Option<&str>,
) -> Option<Fact> {
    let q = query.trim().to_lowercase();
    let known_question = property_question(&q);
    let (subject, property) = known_question.or_else(|| {
        // A new field needs no vocabulary entry. Bind it to a verified topic, if one exists.
        let _ = active_topic.or_else(|| previous.map(|p| p.0.as_str()))?;
        let field = q.strip_suffix(['?', '？'])?.strip_suffix('は')?;
        (!field.is_empty()
            && !field.contains('の')
            && field.chars().count() <= 32
            && field.chars().all(char::is_alphanumeric))
        .then_some(("", Property::Named(field)))
    })?;
    let lookup = ArticleLookup::new(bank, query);
    if !anaphoric(subject) {
        return Some(resolve_subject(&lookup, subject, &property).unwrap_or_else(empty));
    }
    let context = active_topic.or_else(|| previous.map(|p| p.0.as_str()));
    let fact = context.map_or_else(empty, |ctx| {
        contextual_fact(&lookup, ctx, &property, previous)
    });
    (known_question.is_some() || fact.topic.is_some()).then_some(fact)
}

fn contextual_fact(
    lookup: &ArticleLookup,
    context: &str,
    property: &Property<'_>,
    previous: Option<&(String, String)>,
) -> Fact {
    if let Some(fact) = resolve_subject(lookup, context, property) {
        return fact;
    }
    let mut selected: Option<Fact> = None;
    for phrase in context_subjects(context) {
        if let Some(fact) = resolve_subject(lookup, phrase, property) {
            if selected
                .as_ref()
                .is_some_and(|other| other.topic != fact.topic)
            {
                return empty();
            }
            selected = Some(fact);
        } else if phrase.contains('と') || phrase.contains(" and ") {
            // A compound title can contain a conjunction. Otherwise both sides are referents.
            return empty();
        }
    }
    if selected.is_none()
        && let Some((prompt, answer)) = previous
        && context == prompt
        && prompt.ends_with(['?', '？'])
        && !prompt.contains(['は', 'が', 'を', 'に', 'へ', 'の'])
        && !prompt.contains("って")
        && let Some(claim) = sentences(answer).next()
        && !claim.contains(['?', '？'])
        && let Some((topic, _)) = claim.split_once('は')
        && let Some(node) = lookup.find(topic)
        && node.payload.body.contains(claim)
    {
        // The reply itself must contain a direct assertion also present in the subject article.
        selected = resolve_subject(lookup, topic, property);
    }
    selected.unwrap_or_else(empty)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{BinaryGraphDb, NodeKind};

    fn bank() -> MemoryBank {
        let mut db = BinaryGraphDb::create_empty(64).unwrap();
        for (title, body) in [
            (
                "星見台",
                "星見台は西の丘にある。標高は241.7 mで、頂上は242.1 mである。隣の村は東の谷にある。",
            ),
            (
                "青湖",
                "青湖は北の森にあります。面積は12平方キロメートルです。",
            ),
            ("白湖の所在地", "南の町です。"),
            ("青湖の透明度", "およそ8メートル。"),
            ("墨石", "焼成温度は約900度。"),
            (
                "宵の館",
                "宵の館は1902年に完成した。1999年3月8日に閉館した。",
            ),
            ("港の館", "港の館は1940年に完成した。閉館は未定。"),
            ("冬の風", "作者は広野です。"),
        ] {
            db.inject_node(
                title.into(),
                body.into(),
                String::new(),
                NodeKind::Concept,
                &[],
                vec![],
            )
            .unwrap();
        }
        let mut bank = MemoryBank::default();
        bank.mount_base_db("geo", db).unwrap();
        bank
    }

    #[test]
    fn followups_quote_the_matching_sentence_and_retain_its_source() {
        let bank = bank();
        let (source, answer) = resolve(
            &bank,
            "それってどこにあるの？",
            None,
            Some("青湖に行ってきたよ"),
        )
        .unwrap()
        .evidence
        .unwrap();
        assert_eq!(answer, "青湖は北の森にあります。");
        assert_eq!(source.payload.title, "青湖");
        let (source, answer) = resolve(&bank, "そこの標高は？", None, Some("星見台の話にしよう"))
            .unwrap()
            .evidence
            .unwrap();
        assert_eq!(source.via, "topic-article");
        assert_eq!(answer, "標高は241.7 mで、頂上は242.1 mである。");
        let (_, answer) = resolve(&bank, "面積は？", None, Some("青湖"))
            .unwrap()
            .evidence
            .unwrap();
        assert_eq!(answer, "面積は12平方キロメートルです。");
    }

    #[test]
    fn active_and_explicit_topics_override_social_replies() {
        let bank = bank();
        let prior = ("なるほど".into(), "青湖のこと？".into());
        let fact = resolve(&bank, "そこってどこ？", Some(&prior), Some("星見台")).unwrap();
        assert_eq!(fact.evidence.unwrap().1, "星見台は西の丘にある。");
        let fact = resolve(&bank, "白湖はどこ？", Some(&prior), Some("星見台")).unwrap();
        let (source, answer) = fact.evidence.unwrap();
        assert_eq!(
            (source.via.as_str(), answer.as_str()),
            ("topic-heading", "南の町です。")
        );
        assert!(
            resolve(&bank, "未収録湖はどこ？", Some(&prior), Some("星見台"))
                .unwrap()
                .evidence
                .is_none()
        );
    }

    #[test]
    fn only_a_grounded_assistant_subject_can_fill_an_open_question() {
        let bank = bank();
        let previous = ("豆知識ある？".into(), "青湖は北の森にあります。".into());
        let result = resolve(&bank, "それはどこ？", Some(&previous), Some(&previous.0)).unwrap();
        assert_eq!(result.topic.as_deref(), Some("青湖"));
        let previous = ("白川湖について知ってる？".into(), previous.1);
        assert!(
            resolve(&bank, "それはどこ？", Some(&previous), None)
                .unwrap()
                .evidence
                .is_none()
        );
        let previous = ("豆知識ある？".into(), "青湖はどう？".into());
        assert!(
            resolve(&bank, "それはどこ？", Some(&previous), None)
                .unwrap()
                .evidence
                .is_none()
        );
    }

    #[test]
    fn ambiguous_topics_and_unsupported_fields_abstain() {
        let bank = bank();
        for (context, query) in [
            ("青湖と星見台に行った", "それはどこ？"),
            ("青湖", "高さは？"),
            ("星見台", "その登録番号は？"),
            ("星見台", "その色と高さは？"),
            ("", "その定員は何人？"),
        ] {
            assert!(
                resolve(&bank, query, None, Some(context))
                    .unwrap()
                    .evidence
                    .is_none()
            );
        }
    }

    #[test]
    fn author_and_event_questions_follow_the_requested_subject() {
        let bank = bank();
        for (topic, query, expected) in [
            ("冬の風", "誰が書いたの？", "作者は広野です。"),
            ("冬の風", "それ、誰が書いたの？", "作者は広野です。"),
            ("港の館", "冬の風を誰が書いたの？", "作者は広野です。"),
            ("宵の館", "いつ閉館したの？", "1999年3月8日に閉館した。"),
            (
                "宵の館",
                "港の館はいつ完成しましたか？",
                "港の館は1940年に完成した。",
            ),
        ] {
            assert_eq!(
                resolve(&bank, query, None, Some(topic))
                    .unwrap()
                    .evidence
                    .unwrap()
                    .1,
                expected
            );
        }
        for (topic, query) in [
            ("港の館", "いつ閉館したの？"),
            ("宵の館と港の館に行った", "いつ閉館したの？"),
        ] {
            assert!(
                resolve(&bank, query, None, Some(topic))
                    .unwrap()
                    .evidence
                    .is_none()
            );
        }
    }

    #[test]
    fn an_event_uses_its_own_clause_and_preserves_relative_date_context() {
        let events = "2005年1月5日に完成し、同年3月5日に開業した。";
        assert_eq!(
            event_passage(events, "町の塔", "完成").as_deref(),
            Some("2005年1月5日")
        );
        assert_eq!(
            event_passage(events, "町の塔", "開業").as_deref(),
            Some(events)
        );
        for unrelated in [
            "2005年に完成した。閉館した。",
            "2005年に完成し、閉館した。",
            "隣の塔は1999年に閉館した。",
            "町の塔は1999年に完成し、隣の塔は2000年に閉館した。",
            "2005年に閉館予定だった。",
            "1980年に閉館した。2020年に閉館した。",
        ] {
            assert!(
                event_passage(unrelated, "町の塔", "閉館").is_none(),
                "{unrelated}"
            );
        }
    }

    #[test]
    fn an_author_must_be_identified_by_the_passage() {
        assert!(Property::Author.matches("著者は久遠です。"));
        assert!(!Property::Author.matches("作者の死により未定稿のまま遺された。"));
    }

    #[test]
    fn new_bare_fields_are_resolved_from_the_archive_only_when_supported() {
        let bank = bank();
        for (topic, query, answer) in [
            ("青湖", "透明度は？", "およそ8メートル。"),
            ("墨石", "焼成温度は？", "焼成温度は約900度。"),
        ] {
            assert_eq!(
                resolve(&bank, query, None, Some(topic))
                    .unwrap()
                    .evidence
                    .unwrap()
                    .1,
                answer
            );
        }
        let missing = resolve(&bank, "透明度は？", None, Some("墨石")).unwrap();
        assert_eq!(missing.topic.as_deref(), Some("墨石"));
        assert!(missing.evidence.is_none());
        assert!(resolve(&bank, "焼成温度は？", None, None).is_none());
    }

    #[test]
    fn numeric_fields_require_a_value_attached_to_the_requested_property() {
        let area = Property::Named("面積");
        assert!(!area.matches("1930年に面積が増えた。"));
        assert!(area.matches("広義の総面積は約220平方キロメートル。"));
        assert!(Property::Named("人口").matches("最大の市（人口1,967,361人、調査時点）。"));
        assert!(!Property::Height.matches("1990年に建てられ、高さは不明。"));
    }

    #[test]
    fn social_turns_and_existing_graph_requests_are_left_to_their_routes() {
        for q in [
            "貴方は？",
            "正三角形の面積の求め方は？",
            "カレーのコツは？",
            "富士山の標高",
            "琵琶湖の位置",
        ] {
            assert!(property_question(q).is_none(), "{q}");
        }
    }
}
