//! Local dialogue examples. A surface form selects eligible DB nodes, then Drip
//! evaluates those nodes with the caller's parameters.
use std::collections::BTreeSet;
use std::sync::LazyLock;
use std::sync::{Arc, Mutex};

use serde::Deserialize;

use crate::compiler::{BinaryGraphDb, MemoryBank, MountLang, NodeKind, normalize_title_key};
use crate::graph_engine::{GlobalNode, GraphEngine, GraphOutcome, GraphQueryConfig};
use crate::parameters::{JudgmentParameters, LPar};

#[derive(Deserialize)]
pub(super) struct Intent {
    #[serde(skip)]
    db_index: usize,
    title: String,
    prompt: String,
    #[serde(default)]
    examples: Vec<String>,
    #[serde(default)]
    activities: Vec<String>,
    #[serde(default)]
    endings: Vec<String>,
    after: Option<String>,
    role: Option<String>,
    #[serde(default)]
    capability_replies: Vec<usize>,
    #[serde(default)]
    continuation_replies: Vec<usize>,
    #[serde(default)]
    invites_topic: Vec<usize>,
    replies: Vec<String>,
}

fn form(text: &str) -> String {
    normalize_title_key(text)
        .replace("貴方", "あなた")
        .replace("君", "きみ")
        .replace("だれ", "誰")
        .replace("ひま", "暇")
}

const SOURCES: &[(&str, MountLang, &str)] = &[
    (
        "chat-ja",
        MountLang::Ja,
        include_str!("../../assets/chat-ja.jsonl"),
    ),
    (
        "chat-en",
        MountLang::En,
        include_str!("../../assets/chat-en.jsonl"),
    ),
];

static INTENTS: LazyLock<Vec<Intent>> = LazyLock::new(|| {
    let mut intents = Vec::new();
    for (index, (_, _, data)) in SOURCES.iter().enumerate() {
        for line in data.lines() {
            let mut intent: Intent = serde_json::from_str(line).expect("valid bundled chat data");
            intent.db_index = index;
            intent.examples = intent.examples.iter().map(|s| form(s)).collect();
            intents.push(intent);
        }
    }
    intents
});

/// Only accept an invitation when its entire object names a stored activity.
/// A qualified object or a question about the meaning has a separate subject.
fn invitation(key: &str, activity: &str, question: bool) -> bool {
    if activity.is_ascii() {
        return ["", "let's ", "let us ", "can we ", "shall we ", "want to "]
            .iter()
            .any(|prefix| key.strip_prefix(prefix) == Some(activity));
    }
    let request = ["ちょっと", "少し"]
        .iter()
        .find_map(|prefix| key.strip_prefix(prefix))
        .unwrap_or(key);
    if let Some(stem) = activity.strip_suffix('す') {
        return request.strip_prefix(stem).is_some_and(|ending| {
            matches!(
                ending,
                "そう" | "そうよ" | "したい" | "しませんか" | "さないか"
            ) || question && ending == "さない"
        });
    }
    request.strip_prefix(activity).is_some_and(|ending| {
        let verb = ending.strip_prefix('を').unwrap_or(ending);
        matches!(
            verb,
            "" | "しよ"
                | "しよう"
                | "しようよ"
                | "しませんか"
                | "したい"
                | "しないか"
                | "できますか"
                | "して"
        ) || question && matches!(verb, "しない" | "できる")
    })
}

fn matches_form(intent: &Intent, key: &str, question: bool) -> bool {
    intent.examples.iter().any(|example| example == key)
        || intent
            .activities
            .iter()
            .any(|activity| invitation(key, activity, question))
        || !question
            && intent.endings.iter().any(|ending| {
                key.strip_suffix(ending).is_some_and(|subject| {
                    let subject = subject.trim_start_matches("私は");
                    !subject.is_empty()
                        && subject.chars().count() <= 20
                        && !subject.contains(['。', '、', 'は', 'が', '「', '」'])
                })
            })
}

pub(super) fn match_turn(query: &str, previous: Option<&str>) -> Option<usize> {
    let q = form(query);
    INTENTS.iter().position(|intent| {
        matches_form(intent, &q, query.contains(['?', '？']))
            && intent.after.as_ref().is_none_or(|title| {
                previous.is_some_and(|p| {
                    INTENTS.iter().any(|i| {
                        &i.title == title && matches_form(i, &form(p), p.contains(['?', '？']))
                    })
                })
            })
    })
}

/// A first/second-person identity question addresses the speaker, even when a
/// knowledge title has exactly the same spelling. A proper name can be reused
/// across languages if the selected profile row actually contains it.
pub(super) fn identity_in_english(query: &str) -> Option<usize> {
    let key = normalize_title_key(query);
    let mut tokens = key.split_whitespace().peekable();
    if tokens.peek() == Some(&"please") {
        tokens.next();
    }
    let focus = tokens.next()?;
    let rest: Vec<_> = tokens
        .filter(|word| !matches!(*word, "please" | "exactly"))
        .collect();
    // Copular question with the addressee as its only referent. A title or
    // third-party subject makes it an independent knowledge lookup.
    let asks_speaker = match focus {
        "who" => matches!(rest.as_slice(), ["are" | "were", "you"]),
        "what" => matches!(rest.as_slice(), ["is", "your", "name"]),
        "what's" => rest.as_slice() == ["your", "name"],
        _ => false,
    };
    asks_speaker
        .then(|| {
            INTENTS
                .iter()
                .position(|i| i.role.as_deref() == Some("identity"))
        })
        .flatten()
}

/// Resolve an ability predicate only if its subject is the addressee (or
/// omitted) and its object is interrogative. A named tool or task supplies
/// its own subject and stays in the mounted knowledge graph.
pub(super) fn capability(query: &str) -> Option<usize> {
    let q = form(query);
    let q = ["あなたは", "きみは", "loopeは"]
        .iter()
        .find_map(|s| q.strip_prefix(s))
        .unwrap_or(&q);
    let verb = ["できますか", "できるの", "できる"]
        .iter()
        .find_map(|s| q.strip_suffix(s))?;
    let object = verb.trim_end_matches(['が', 'を']);
    let asks_what = matches!(object, "何" | "なに")
        || object
            .strip_prefix("どんな")
            .is_some_and(|noun| matches!(noun, "こと" | "事"));
    asks_what
        .then(|| {
            INTENTS
                .iter()
                .position(|i| !i.capability_replies.is_empty())
        })
        .flatten()
}

pub(super) fn clarification(language: MountLang) -> Option<usize> {
    INTENTS.iter().position(|intent| {
        SOURCES[intent.db_index].1 == language && intent.role.as_deref() == Some("clarification")
    })
}

/// Ground an open-ended listening turn in a local dialogue row. Avoid
/// repeating a generic acknowledgement verbatim on consecutive turns.
pub(super) fn repair(query: &str, previous: Option<&(String, String)>) -> Option<usize> {
    let language = super::routing::query_language(query, previous);
    let feedback = super::routing::continues_topic(query);
    let listened = previous.is_some_and(|(_, reply)| {
        INTENTS
            .iter()
            .any(|i| i.role.as_deref() == Some("listener") && i.replies.contains(reply))
    });
    let role = if listened
        && feedback
        && previous.is_some_and(|(p, _)| super::routing::continues_topic(p))
    {
        // Two consecutive acknowledgements with no subject of their own.
        "topic_suggestion"
    } else if !feedback && (listened || previous.is_some_and(|(_, reply)| invited_topic(reply))) {
        "clarification"
    } else {
        "listener"
    };
    INTENTS.iter().position(|intent| {
        SOURCES[intent.db_index].1 == language
            && intent.role.as_deref() == Some(role)
            && !intent.continuation_replies.is_empty()
            && previous.is_none_or(|(_, reply)| !intent.replies.contains(reply))
    })
}

pub(super) fn invited_topic(reply: &str) -> bool {
    INTENTS.iter().any(|intent| {
        intent
            .invites_topic
            .iter()
            .any(|&i| intent.replies.get(i).is_some_and(|r| r == reply))
    })
}

pub(super) fn speaker_name(out: &GraphOutcome) -> Option<&str> {
    out.visited
        .first()?
        .payload
        .body
        .split(|c: char| !c.is_ascii_alphanumeric())
        .find(|word| word.eq_ignore_ascii_case(env!("CARGO_PKG_NAME")))
}

pub(super) struct ChatProfile {
    bank: MemoryBank,
    groups: Vec<BTreeSet<GlobalNode>>,
}
impl ChatProfile {
    pub(super) fn shared(dimensions: usize) -> Arc<Self> {
        static CACHE: Mutex<Option<Arc<ChatProfile>>> = Mutex::new(None);
        let mut cache = CACHE.lock().expect("chat profile cache");
        if let Some(profile) = cache.as_ref()
            && profile.bank.dimensions() == dimensions
        {
            return Arc::clone(profile);
        }
        let profile = Arc::new(Self::new(dimensions));
        *cache = Some(Arc::clone(&profile));
        profile
    }

    fn new(dimensions: usize) -> Self {
        let mut dbs: Vec<_> = SOURCES
            .iter()
            .map(|_| BinaryGraphDb::create_empty(dimensions).expect("validated bank dimensions"))
            .collect();
        let mut groups = Vec::new();
        for intent in INTENTS.iter() {
            let mut nodes = BTreeSet::new();
            for body in &intent.replies {
                let id = dbs[intent.db_index]
                    .inject_node(
                        intent.title.clone(),
                        body.clone(),
                        intent.prompt.clone(),
                        NodeKind::Dialogue,
                        &[],
                        Vec::new(),
                    )
                    .expect("valid bundled dialogue");
                nodes.insert(GlobalNode {
                    db_index: intent.db_index,
                    node_id: id,
                });
            }
            groups.push(nodes);
        }
        let mut bank = MemoryBank::default();
        for (db, &(name, lang, _)) in dbs.into_iter().zip(SOURCES) {
            bank.mount_base_db_with_lang(name, db, lang)
                .expect("valid bundled database");
        }
        Self { bank, groups }
    }

    pub(super) fn answer(
        &self,
        index: usize,
        capability: bool,
        drip: &LPar,
        par: JudgmentParameters,
        cfg: GraphQueryConfig,
    ) -> GraphOutcome {
        let choices = capability.then_some(INTENTS[index].capability_replies.as_slice());
        self.select(index, choices, drip, par, cfg)
    }

    pub(super) fn answer_repair(
        &self,
        index: usize,
        drip: &LPar,
        par: JudgmentParameters,
        cfg: GraphQueryConfig,
    ) -> GraphOutcome {
        self.select(
            index,
            Some(&INTENTS[index].continuation_replies),
            drip,
            par,
            cfg,
        )
    }

    fn select(
        &self,
        index: usize,
        choices: Option<&[usize]>,
        drip: &LPar,
        par: JudgmentParameters,
        cfg: GraphQueryConfig,
    ) -> GraphOutcome {
        let subset = choices.map(|ids| {
            self.groups[index]
                .iter()
                .enumerate()
                .filter_map(|(i, node)| ids.contains(&i).then_some(*node))
                .collect()
        });
        GraphEngine::new(&self.bank)
            .restricted_to(subset.as_ref().unwrap_or(&self.groups[index]))
            .run_inner(&INTENTS[index].prompt, drip, par, cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversation::DripSession;
    use crate::graph_engine::make_parameters;

    #[test]
    fn routes_the_reported_conversation_under_the_requested_budget() {
        let bank = MemoryBank::default();
        let engine = GraphEngine::new(&bank);
        let mut session = DripSession::default();
        for (q, title) in [
            ("こんにちは！", "挨拶"),
            ("貴方は？", "挨拶の後の自己紹介"),
            ("貴方は誰？", "自己紹介"),
            ("あ", "短い呼びかけ"),
            ("は？", "聞き返し"),
            ("あなたはだれですか？", "自己紹介"),
            ("猫好きじゃない", "好みの否定"),
            ("ひまだよ", "退屈"),
        ] {
            let out = session.ask(
                &engine,
                q,
                &"6".parse().unwrap(),
                make_parameters(3500, 8.).unwrap(),
                GraphQueryConfig::default(),
            );
            assert_eq!(out.status, "Output", "{q}");
            assert_eq!(out.visited[0].payload.title, title);
            assert_eq!(out.assembled_text, out.visited[0].payload.body);
        }
        let out = session.ask(
            &engine,
            "私は猫が好きじゃない",
            &"0".parse().unwrap(),
            make_parameters(3500, 8.).unwrap(),
            GraphQueryConfig::default(),
        );
        assert_eq!(out.status, "DripCountExhausted");
        assert!(out.visited.is_empty());
    }

    #[test]
    fn greeting_routes_on_the_whole_turn_and_keeps_the_reply_language() {
        let bank = MemoryBank::default();
        let engine = GraphEngine::new(&bank);
        let mut session = DripSession::default();
        for (q, source) in [
            ("Hello", "chat-en"),
            ("HELLO there!", "chat-en"),
            ("What the fuck", "chat-en"),
            ("ハロー！", "chat-ja"),
        ] {
            let out = session.ask(
                &engine,
                q,
                &"6".parse().unwrap(),
                make_parameters(3500, 8.).unwrap(),
                GraphQueryConfig::default(),
            );
            assert_eq!(out.status, "Output", "{q}");
            assert_eq!(out.visited[0].db_name, source);
            assert_eq!(out.assembled_text, out.visited[0].payload.body);
        }
        for q in [
            "hello()",
            "Rust fn hello",
            "Who wrote Hello There?",
            "ハローとは？",
        ] {
            assert!(match_turn(q, None).is_none(), "{q}");
        }
    }

    #[test]
    fn whole_activity_invitations_open_a_conversation_and_supply_context() {
        let opener = match_turn("雑談しよう", None).unwrap();
        assert_eq!(Some(opener), match_turn("少しおしゃべりしませんか？", None));
        assert_eq!(Some(opener), match_turn("雑談", None));
        assert_eq!(Some(opener), match_turn("少し話そうよ", None));
        assert_eq!(Some(opener), match_turn("雑談しない？", None));
        assert!(match_turn("雑談しない。", None).is_none());
        assert!(match_turn("特にない", Some("雑談しよう！")).is_some());
        assert!(match_turn("特にない", Some("雑談とは？")).is_none());
        assert!(match_turn("雑談とは？", None).is_none());
        assert!(match_turn("雑談ボットを作りたい", None).is_none());
        assert!(match_turn("Let's chat!", None).is_some());
        assert!(match_turn("Can we talk about Saturn?", None).is_none());
        assert!(
            INTENTS[opener]
                .replies
                .iter()
                .all(|reply| invited_topic(reply))
        );
        let listener = repair("旅行", None).unwrap();
        let history = ("旅行".to_owned(), INTENTS[listener].replies[0].clone());
        assert_ne!(repair("映画", Some(&history)), Some(listener));
        assert!(repair("なるほど", Some(&history)).is_none());
    }

    #[test]
    fn does_not_treat_other_questions_as_a_self_introduction_or_preference() {
        for q in [
            "あなたの猫は何歳？",
            "猫が好きじゃない？",
            "彼は猫が好きじゃない",
            "暇なときの勉強法は？",
        ] {
            assert!(match_turn(q, None).is_none(), "{q}");
        }
        assert!(match_turn("私は犬が好きではない。", None).is_some());
        assert_ne!(
            match_turn("貴方は？", Some("こんにちは！")),
            match_turn("貴方は？", Some("好きな映画は？"))
        );
    }
}

#[cfg(test)]
mod role_tests {
    use super::*;
    use crate::conversation::DripSession;
    use crate::graph_engine::make_parameters;

    #[test]
    fn binds_speaker_fields_and_session_claims_to_the_actual_speaker() {
        let bank = MemoryBank::default();
        let engine = GraphEngine::new(&bank);
        let mut session = DripSession::default();
        let mut ask = |q: &str| {
            session.ask(
                &engine,
                q,
                &"6".parse().unwrap(),
                make_parameters(3500, 8.).unwrap(),
                GraphQueryConfig::default(),
            )
        };
        assert_eq!(ask("Who are you?").assembled_text, "LoopE");
        assert!(ask("何ができますか？").assembled_text.contains("DB"));
        assert!(capability("Pythonで何ができますか？").is_none());
        ask("My favorite color is blue.");
        ask("My favorite color is green.");
        assert_eq!(
            ask("What is my favorite color?").assembled_text,
            "My favorite color is green."
        );
        assert_eq!(ask("What is my favorite song?").status, "Break");
    }
}
