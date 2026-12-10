//! Stateful conversation layer shared by live and restored chat sessions.

mod calculation;
mod definition;
mod profile;
mod routing;
mod topic_lookup;

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use crate::compiler::{
    MemoryBank, NodeKind, detect_query_language, extract_text_features, is_content_term_hash,
};
use crate::graph_engine::{DripStepTrace, GlobalNode, GraphEngine, GraphOutcome, GraphQueryConfig};
use crate::parameters::{JudgmentParameters, LPar};

/// マルチターン対話セッション（`GraphEngine` 上の軽量状態ラッパ）。
/// 前ターンの話題アンカーと Bamboo-Drip の手法・計算結果をターン間で引き継ぎ、
/// 「では20年間なら？」「それの半分は？」といった連続計算・連続質問を CPU だけで即座に処理する。
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct DripSession {
    pub last_topic_query: Option<String>,
    /// Most recent substantive subject. Acknowledgments can intervene before a question.
    #[serde(default)]
    pub active_topic: Option<String>,
    pub last_bamboo_result: Option<f64>,
    pub last_bamboo_method: Option<crate::bamboo_drip::BambooMethod>,
    pub last_bamboo_bindings: BTreeMap<String, f64>,
    pub turns: usize,
    /// User prompt and recorded answer for each turn since the last reset.
    #[serde(skip)]
    pub history: Vec<(String, String)>,
}

impl DripSession {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    fn clear_calculation(&mut self) {
        self.last_bamboo_result = None;
        self.last_bamboo_method = None;
        self.last_bamboo_bindings.clear();
    }

    fn remember_subject(&mut self, prompt: &str, response: &str, title: Option<&str>) {
        if let Some(title) = title {
            self.active_topic = Some(title.to_owned());
        } else if !routing::continues_topic(prompt) && recall_request(prompt).is_none() {
            if profile::invited_topic(response) {
                self.active_topic = None;
                return;
            }
            let subject = crate::golden_chat::definition_subject(prompt);
            let text = subject.as_deref().unwrap_or(prompt).trim();
            // Avoid binding a truncated utterance that might name another subject later.
            self.active_topic =
                (!text.is_empty() && text.chars().count() <= 512).then(|| text.to_owned());
        }
    }

    /// Restore recorded text without generating historical answers again.
    pub fn restore_turn(&mut self, prompt: &str, response: &str, status: &str) {
        self.remember_subject(prompt, response, None);
        self.history.push((prompt.to_owned(), response.to_owned()));
        self.turns += 1;
        self.clear_calculation();
        self.last_topic_query = (status == "Output"
            || (status == "DripCountExhausted" && !response.is_empty()))
        .then(|| prompt.to_owned());
    }

    /// Recover a trailing calculation from old rows only when the mounted
    /// method and every subsequent operation reproduce the recorded replies.
    pub fn recover_legacy_calculation(&mut self, bank: &MemoryBank, legacy_turns: usize) {
        use crate::bamboo_drip::{
            execute_bamboo_method, is_bamboo_slot_override, try_bamboo_result_followup,
            try_bamboo_slot_override,
        };
        let tail = &self.history[self.history.len().saturating_sub(legacy_turns)..];
        let Some(start) = tail.iter().rposition(|(q, _)| {
            try_bamboo_result_followup(1., q).is_none() && !is_bamboo_slot_override(q)
        }) else {
            return;
        };
        let (prompt, expected) = &tail[start];
        if !prompt.chars().any(|c| c.is_numeric()) {
            return;
        }
        let base = calculation::resolve(prompt, bank).and_then(|c| {
            let (text, value) = c.output?;
            (text == *expected).then_some((value, c.method, c.bindings))
        });
        let Some((mut value, method, mut bindings)) = base.or_else(|| {
            let mut found = None;
            for index in 0..bank.db_count() {
                let (_, _, db) = bank.db_by_index(index)?;
                for (_, method) in db.unit_methods() {
                    if let Some(exec) = execute_bamboo_method(method, prompt)
                        && exec.explanation == *expected
                    {
                        if found.is_some() {
                            return None;
                        }
                        found = Some((exec.result_value, Some(method), exec.bindings));
                    }
                }
            }
            found
        }) else {
            return;
        };
        for (q, expected) in &tail[start + 1..] {
            if let Some(exec) = try_bamboo_result_followup(value, q) {
                if exec.explanation != *expected {
                    return;
                }
                value = exec.result_value;
            } else if let Some(exec) =
                method.and_then(|m| try_bamboo_slot_override(m, &bindings, q))
            {
                if exec.explanation != *expected {
                    return;
                }
                value = exec.result_value;
                bindings = exec.bindings;
            } else {
                return;
            }
        }
        self.last_topic_query = Some(prompt.clone());
        self.last_bamboo_result = Some(value);
        self.last_bamboo_method = method.cloned();
        self.last_bamboo_bindings = bindings;
    }

    pub fn ask(
        &mut self,
        engine: &GraphEngine<'_>,
        query: &str,
        drip_count: &LPar,
        parameters: JudgmentParameters,
        config: GraphQueryConfig,
    ) -> GraphOutcome {
        let turns = self.turns;
        let result = self.answer(engine, query, drip_count, parameters, config);
        if self.turns != turns && result.routed_category.as_deref() != Some("session/fact") {
            let title = result
                .visited
                .first()
                .filter(|v| {
                    result.status == "Output"
                        && v.kind == NodeKind::Concept
                        && result.visited.len() == 1
                        && result.assembled_text.starts_with(&v.payload.title)
                })
                .map(|v| v.payload.title.as_str());
            self.remember_subject(query, &result.assembled_text, title);
        }
        self.history
            .push((query.to_owned(), result.assembled_text.clone()));
        result
    }

    pub(crate) fn grounded(
        &mut self,
        query: &str,
        bank: &MemoryBank,
        budget: usize,
    ) -> Option<GraphOutcome> {
        if budget == 0 {
            return None;
        }
        let t0 = Instant::now();
        let session_reply = |text, category: &str, via| {
            direct_reply(query, bank.dimensions(), t0, text, category, via)
        };
        if let Some(calc) = calculation::resolve(query, bank) {
            self.turns += 1;
            self.last_bamboo_result = calc.output.as_ref().map(|(_, v)| *v);
            self.last_bamboo_method = calc.method.cloned();
            self.last_bamboo_bindings = calc.bindings;
            self.last_topic_query = calc.output.as_ref().map(|_| query.to_owned());
            let via = calc.method.map_or_else(
                || "bamboo-expression".into(),
                |m| format!("bamboo-drip:{}", m.name),
            );
            let mut outcome = session_reply(calc.output.map(|(text, _)| text), "bamboo", via);
            if let Some((db, node)) = calc.source
                && let Some(step) = outcome.steps.first_mut()
            {
                step.db_name = Some(db.into());
                step.node_id = Some(node);
                if let Some((_, role, archive)) = bank.db_by_name(db)
                    && let Some(meta) = archive.node(node)
                    && let Ok(mut payload) = archive.read_payload(node)
                {
                    payload.body = outcome.assembled_text.clone();
                    outcome.visited.push(crate::graph_engine::VisitedNode {
                        step: 1,
                        db_name: db.into(),
                        db_role: role,
                        node_id: node,
                        external_id: meta.external_id,
                        category: meta.category,
                        kind: meta.kind,
                        energy_milli: meta.energy_milli,
                        via: step.via.clone(),
                        anchor_similarity: 1.0,
                        payload,
                    });
                }
            }
            return Some(outcome);
        }
        let mut result = if let Some(hit) = crate::golden_chat::lookup(query, budget) {
            let mut result = session_reply(Some(hit.text), hit.category, "golden-exact".into());
            let trace = result.steps.pop()?;
            for (db, node) in hit.nodes {
                result.steps.push(DripStepTrace {
                    step: result.steps.len() + 1,
                    db_name: Some(db),
                    node_id: Some(node),
                    ..trace.clone()
                });
            }
            result
        } else {
            let Some(article) = definition::article(bank, query) else {
                // A bare date identifies a particular entity. Matching unrelated
                // digit postings cannot establish which event the user means.
                crate::bamboo_drip::date_key(query)?;
                self.turns += 1;
                self.last_topic_query = None;
                self.clear_calculation();
                return Some(session_reply(None, "date", String::new()));
            };
            let text = format!("{}: {}", article.payload.title, article.payload.body);
            let mut result = session_reply(Some(text), "definition", article.via.clone());
            let step = result.steps.first_mut()?;
            step.db_name = Some(article.db_name.clone());
            step.node_id = Some(article.node_id);
            result.visited.push(article);
            result
        };
        self.last_topic_query = Some(query.to_owned());
        self.clear_calculation();
        self.turns += 1;
        result.entry_lookup_ms = t0.elapsed().as_secs_f64() * 1000.;
        Some(result)
    }

    fn answer(
        &mut self,
        engine: &GraphEngine<'_>,
        query: &str,
        drip_count: &LPar,
        parameters: JudgmentParameters,
        config: GraphQueryConfig,
    ) -> GraphOutcome {
        let t0 = Instant::now();
        let detected_language = detect_query_language(query);
        let dims = engine.bank().dimensions();
        if drip_count.is_zero() || config.max_hops == 0 {
            return engine.run_inner(query, drip_count, parameters, config);
        }

        // Carry operands across a turn only if it actually continues the
        // calculation or reads back its most recent answer.
        let previous_result = self.last_bamboo_result.take();
        let previous_method = self.last_bamboo_method.take();
        let previous_bindings = std::mem::take(&mut self.last_bamboo_bindings);
        let session_reply =
            |text, category: &str, via| direct_reply(query, dims, t0, text, category, via);
        if let Some((side, topic)) = recall_request(query) {
            if side == "topic" {
                let source = self.active_topic.as_ref().and_then(|subject| {
                    self.history
                        .iter()
                        .enumerate()
                        .rev()
                        .find_map(|(i, (prompt, reply))| {
                            if prompt.contains(subject) {
                                Some((i + 1, "user"))
                            } else if reply.contains(subject) {
                                Some((i + 1, "assistant"))
                            } else {
                                None
                            }
                        })
                });
                self.turns += 1;
                return session_reply(
                    source.and(self.active_topic.clone()),
                    "session/recall",
                    source
                        .map(|(turn, speaker)| format!("session:{turn}:{speaker}"))
                        .unwrap_or_default(),
                );
            }
            let found =
                self.history
                    .iter()
                    .enumerate()
                    .rev()
                    .find_map(|(index, (prompt, response))| {
                        let text = if side == "assistant" {
                            response
                        } else {
                            prompt
                        };
                        if !topic.is_empty()
                            && (!text.contains(topic)
                                || recall_request(prompt).is_some()
                                || side == "user" && personal_attribute(prompt).is_some())
                        {
                            return None;
                        }
                        Some((index + 1, text.as_str()))
                    });
            let found = found.filter(|(_, text)| !text.is_empty());
            if side == "assistant" && found.is_some_and(|(turn, _)| turn == self.history.len()) {
                self.last_bamboo_result = previous_result;
                self.last_bamboo_method = previous_method;
                self.last_bamboo_bindings = previous_bindings;
            } else {
                self.last_topic_query = found.map(|(turn, _)| self.history[turn - 1].0.clone());
            }
            self.turns += 1;
            return session_reply(
                found.map(|(_, text)| text.to_owned()),
                "session/recall",
                found
                    .map(|(turn, _)| format!("session:{turn}:{side}"))
                    .unwrap_or_default(),
            );
        }

        let identity = profile::identity_in_english(query);
        let capability = profile::capability(query);
        let prior = self.history.last();
        let negative_reply = prior.is_some_and(|(last, reply)| {
            !reply.is_empty()
                && !routing::rejects_explanation(last)
                && routing::rejects_explanation(query)
        });
        let intent = identity
            .or(capability)
            .or_else(|| profile::match_turn(query, prior.map(|(q, _)| q.as_str())))
            .or_else(|| {
                negative_reply
                    .then(|| profile::clarification(detected_language))
                    .flatten()
            });
        if let Some(intent) = intent {
            let profile = profile::ChatProfile::shared(dims);
            let preparation_ms = t0.elapsed().as_secs_f64() * 1000.;
            let mut outcome =
                profile.answer(intent, capability.is_some(), drip_count, parameters, config);
            if identity.is_some() {
                outcome.detected_language = detected_language;
                if !outcome.assembled_text.is_empty() {
                    outcome.assembled_text = profile::speaker_name(&outcome)
                        .unwrap_or_default()
                        .to_owned();
                    if outcome.assembled_text.is_empty() {
                        outcome.status = "Break".into();
                    }
                }
            }
            outcome.entry_lookup_ms += preparation_ms;
            self.turns += 1;
            if outcome.status == "Output" {
                self.last_topic_query = Some(query.to_owned());
            } else {
                self.last_topic_query = None;
            }
            return outcome;
        }

        if let Some(attribute) = personal_attribute(query) {
            let found = self
                .history
                .iter()
                .enumerate()
                .rev()
                .find(|(_, (prompt, _))| {
                    let key = prompt.trim().trim_end_matches(['。', '！', '!']);
                    self_attribute_statement(key)
                        .is_some_and(|(subject, _)| subject.eq_ignore_ascii_case(attribute))
                });
            self.turns += 1;
            self.last_topic_query = found.map(|(_, (prompt, _))| prompt.clone());
            return session_reply(
                found.map(|(_, (prompt, _))| prompt.clone()),
                "session/attribute",
                found
                    .map(|(idx, _)| format!("session:{}:user", idx + 1))
                    .unwrap_or_default(),
            );
        }
        let continues_result =
            previous_result.is_some() && crate::bamboo_drip::previous_operand(query);
        if !continues_result
            && let Some(outcome) = self.grounded(
                query,
                engine.bank(),
                drip_count.bounded_count(config.max_hops),
            )
        {
            return outcome;
        }
        let personal_update =
            is_personal_update(query) || self_attribute_statement(query).is_some();

        // 1. 直前 Bamboo 計算結果への追加演算（「それの半分は？」「2倍は？」等）
        if !personal_update
            && let Some(prev) = previous_result
            && let Some(exec) = crate::bamboo_drip::try_bamboo_result_followup(prev, query)
        {
            self.last_bamboo_result = Some(exec.result_value);
            self.last_bamboo_method = previous_method;
            self.last_bamboo_bindings = previous_bindings;
            self.turns += 1;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            return GraphOutcome {
                status: "Output".to_string(),
                detected_language,
                dimensions: dims,
                routed_category: Some("bamboo/followup".to_string()),
                category_coverage: 1.0,
                entry_activation: 1.0,
                entry_lookup_ms: 0.0,
                drip_ms: ms,
                payload_seek_ms: 0.0,
                final_anchor_similarity: 1.0,
                assembled_text: exec.explanation,
                steps: vec![DripStepTrace {
                    step: 1,
                    decision: "Emit".to_string(),
                    db_name: None,
                    node_id: None,
                    via: format!("bamboo-followup:{}", exec.method_name),
                    anchor_similarity: 1.0,
                    current_similarity: 1.0,
                }],
                visited: Vec::new(),
            };
        }

        if continues_result {
            self.turns += 1;
            self.last_topic_query = None;
            return session_reply(None, "bamboo/followup", String::new());
        }

        // 2. 直前 Bamboo 手法の条件一部差し替え（「では20年間なら？」「時給2000円なら？」等）
        if !personal_update
            && let Some(method) = &previous_method
            && let Some(exec) =
                crate::bamboo_drip::try_bamboo_slot_override(method, &previous_bindings, query)
        {
            self.last_bamboo_result = Some(exec.result_value);
            self.last_bamboo_method = previous_method;
            self.last_bamboo_bindings = exec.bindings;
            self.turns += 1;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            return GraphOutcome {
                status: "Output".to_string(),
                detected_language,
                dimensions: dims,
                routed_category: Some("bamboo/override".to_string()),
                category_coverage: 1.0,
                entry_activation: 1.0,
                entry_lookup_ms: 0.0,
                drip_ms: ms,
                payload_seek_ms: 0.0,
                final_anchor_similarity: 1.0,
                assembled_text: exec.explanation,
                steps: vec![DripStepTrace {
                    step: 1,
                    decision: "Emit".to_string(),
                    db_name: None,
                    node_id: None,
                    via: format!("bamboo-override:{}", exec.method_name),
                    anchor_similarity: 1.0,
                    current_similarity: 1.0,
                }],
                visited: Vec::new(),
            };
        }

        if previous_method.is_some()
            && crate::bamboo_drip::is_bamboo_slot_override(query)
            && !crate::bamboo_drip::extract_numbers_with_context(query).is_empty()
        {
            self.turns += 1;
            self.last_topic_query = None;
            return session_reply(None, "bamboo/override", String::new());
        }

        // 3. 通常の 3 段 Drip 推論を実行（代名詞だけの短い追質問なら前ターン話題を補完）
        let lower = query.trim().to_lowercase();
        let is_short_anaphora = query.chars().count() <= 24
            && [
                "それ",
                "これ",
                "その",
                "もっと詳しく",
                "具体例",
                "about it",
                "more about that",
            ]
            .iter()
            .any(|c| lower.contains(c));
        let subject_turn = self.active_topic.as_ref().and(self.history.last());
        if let Some(fact) = topic_lookup::resolve(
            engine.bank(),
            query,
            subject_turn,
            self.active_topic.as_deref(),
        ) {
            self.active_topic = fact.topic;
            self.last_topic_query = self.active_topic.clone();
            self.turns += 1;
            let Some((source, text)) = fact.evidence else {
                return session_reply(None, "session/fact", String::new());
            };
            let mut outcome = session_reply(Some(text), "session/fact", source.via.clone());
            let step = &mut outcome.steps[0];
            step.db_name = Some(source.db_name.clone());
            step.node_id = Some(source.node_id);
            outcome.visited.push(source);
            return outcome;
        }
        let heading = contextual_heading(
            engine.bank(),
            subject_turn,
            self.active_topic.as_deref(),
            query,
        );
        if !is_short_anaphora && heading.is_none() {
            self.last_topic_query = None;
        }
        let effective_query = if let Some((title, attribute, _)) = &heading {
            let rest = query
                .trim()
                .trim_start_matches("それの")
                .trim_start_matches("その");
            rest.replacen(attribute, title, 1)
        } else if is_short_anaphora && let Some(prev_q) = &self.last_topic_query {
            format!("{prev_q} {query}")
        } else {
            query.to_string()
        };

        let answers_invitation = self.history.last().is_some_and(|(_, reply)| {
            profile::invited_topic(reply)
                && !query.contains(['?', '？', '_'])
                && !routing::requests_information(&lower)
                && !["ですか", "ますか"]
                    .iter()
                    .any(|s| lower.trim_end_matches('。').ends_with(s))
                && crate::drip_v2::IntentKind::detect_query(query)
                    == crate::drip_v2::IntentKind::General
        });
        let social_turn = personal_update || routing::social_turn(query) || answers_invitation;
        let dialogue = heading
            .is_none()
            .then(|| {
                routing::candidates(
                    engine.bank(),
                    query,
                    self.history.last(),
                    personal_update,
                    answers_invitation,
                    config,
                )
            })
            .flatten();
        let repair = (social_turn && dialogue.is_some())
            .then(|| profile::repair(query, self.history.last()))
            .flatten();
        let scope = dialogue
            .as_ref()
            .or_else(|| heading.as_ref().map(|(_, _, nodes)| nodes));
        let scoped;
        let engine = if let Some(nodes) = scope {
            scoped = engine
                .restricted_to(nodes)
                .with_query_language(routing::query_language(query, self.history.last()));
            &scoped
        } else {
            engine
        };
        let preparation_ms = t0.elapsed().as_secs_f64() * 1000.;
        let mut outcome = if let Some(intent) = repair
            && dialogue.as_ref().is_some_and(BTreeSet::is_empty)
        {
            profile::ChatProfile::shared(dims).answer_repair(intent, drip_count, parameters, config)
        } else if dialogue.is_some() {
            let mut attempt = engine.run_inner(query, drip_count, parameters, config);
            let used = attempt.steps.len();
            let remaining = drip_count
                .bounded_count(config.max_hops)
                .saturating_sub(used);
            if let Some(intent) = repair
                && attempt.assembled_text.is_empty()
                && remaining > 0
            {
                let cfg = GraphQueryConfig {
                    max_hops: remaining,
                    ..config
                };
                let mut next = profile::ChatProfile::shared(dims)
                    .answer_repair(intent, drip_count, parameters, cfg);
                for step in &mut next.steps {
                    step.step += used;
                }
                for node in &mut next.visited {
                    node.step += used;
                }
                if let Some(last) = attempt.steps.last_mut()
                    && last.decision == "Break"
                {
                    last.decision = "Continue".into();
                }
                attempt.steps.append(&mut next.steps);
                next.steps = attempt.steps;
                next.entry_lookup_ms += attempt.entry_lookup_ms;
                next.drip_ms += attempt.drip_ms;
                next.payload_seek_ms += attempt.payload_seek_ms;
                next
            } else {
                attempt
            }
        } else {
            engine.run_graph(&effective_query, drip_count, parameters, config)
        };
        outcome.entry_lookup_ms += preparation_ms;
        if let Some((title, _, _)) = &heading {
            let grounded = outcome
                .visited
                .iter()
                .any(|node| node.payload.title == *title);
            if outcome.status == "Output" && !grounded {
                outcome.status = "Break".into();
                outcome.assembled_text.clear();
            } else if outcome.status == "Output"
                && let Some(body) = outcome
                    .assembled_text
                    .strip_prefix(title)
                    .and_then(|s| s.strip_prefix(": "))
            {
                outcome.assembled_text = body.to_owned();
            }
        }
        // A shared subject (e.g. 貴方) cannot turn an answer to a yes/no
        // question into an answer to a different question about a person.
        if outcome.status == "Output"
            && let Some(entry) = outcome.visited.first()
            && entry.kind == NodeKind::Dialogue
            && query.trim_end().ends_with(['？', '?', 'か'])
            && asks_who(query)
        {
            let head = if entry.payload.prompt.is_empty() {
                &entry.payload.title
            } else {
                &entry.payload.prompt
            };
            if head.contains(['?', '？'])
                && !asks_who(head)
                && !crate::question_focus::QuestionFocus::Person.supported_by(head)
            {
                outcome.status = "Break".into();
                outcome.assembled_text.clear();
            }
        }
        self.turns += 1;

        if outcome.status == "Output" {
            self.last_topic_query = Some(effective_query.clone());
            // Bamboo-Drip ノードが発火していたら手法と束縛値を次ターンへ記憶
            for v in outcome.visited.iter().rev() {
                if v.via.starts_with("bamboo-drip:") {
                    if let Some((_, _, db)) = engine.bank().db_by_name(&v.db_name)
                        && let Ok(raw_payload) = db.read_payload(v.node_id)
                        && let Some(method) =
                            crate::bamboo_drip::parse_bamboo_body(&raw_payload.body)
                        && let Some(exec) =
                            crate::bamboo_drip::execute_bamboo_method(&method, &effective_query)
                    {
                        self.last_bamboo_result = Some(exec.result_value);
                        self.last_bamboo_method = Some(method);
                        self.last_bamboo_bindings = exec.bindings;
                        break;
                    }
                }
            }
        }
        outcome
    }
}

fn self_attribute_statement(query: &str) -> Option<(&str, &str)> {
    let q = query.trim().trim_end_matches(['。', '！', '!']);
    if q.contains(['？', '?', '。']) || personal_attribute(q).is_some() {
        return None;
    }
    if q.is_ascii() {
        let lower = q.to_ascii_lowercase();
        let rest = lower.strip_prefix("my ")?;
        let (split, word) = [" is ", " are "]
            .into_iter()
            .filter_map(|w| rest.find(w).map(|i| (i, w)))
            .min()?;
        let subject = q[3..3 + split].trim();
        let value = q[3 + split + word.len()..].trim();
        return (!subject.is_empty() && !value.is_empty()).then_some((subject, value));
    }
    let rest = ["私の", "僕の", "わたしの"]
        .iter()
        .find_map(|prefix| q.strip_prefix(prefix))?;
    let (subject, value) = rest.split_once('は')?;
    (!subject.is_empty() && !value.is_empty() && !value.ends_with('か')).then_some((subject, value))
}

fn personal_attribute(query: &str) -> Option<&str> {
    let q = query.trim().trim_end_matches(['？', '?', '。']);
    if q.is_ascii() {
        let lower = q.to_ascii_lowercase();
        let prefix = [
            "what is my ",
            "what are my ",
            "what's my ",
            "who is my ",
            "where is my ",
        ]
        .into_iter()
        .find(|s| lower.starts_with(s))?;
        let subject = q[prefix.len()..].trim();
        return (!subject.is_empty()).then_some(subject);
    }
    let rest = ["私の", "僕の", "わたしの"]
        .iter()
        .find_map(|prefix| q.strip_prefix(prefix))?;
    let (subject, question) = rest.split_once('は')?;
    let question = question
        .trim_end_matches("ですか")
        .trim_end_matches("だったっけ");
    (matches!(question, "何" | "なに" | "どれ" | "誰" | "どこ" | "いつ") && !subject.is_empty())
        .then_some(subject)
}

fn direct_reply(
    query: &str,
    dims: usize,
    t0: Instant,
    text: Option<String>,
    category: &str,
    via: String,
) -> GraphOutcome {
    let score = if text.is_some() { 1.0 } else { 0.0 };
    let steps = text
        .as_ref()
        .map(|_| DripStepTrace {
            step: 1,
            decision: "Emit".into(),
            db_name: None,
            node_id: None,
            via,
            anchor_similarity: score,
            current_similarity: score,
        })
        .into_iter()
        .collect();
    GraphOutcome {
        status: if text.is_some() { "Output" } else { "Break" }.into(),
        detected_language: detect_query_language(query),
        dimensions: dims,
        routed_category: Some(category.into()),
        category_coverage: score,
        entry_activation: score,
        entry_lookup_ms: t0.elapsed().as_secs_f64() * 1000.,
        drip_ms: 0.0,
        payload_seek_ms: 0.0,
        final_anchor_similarity: score,
        assembled_text: text.unwrap_or_default(),
        steps,
        visited: Vec::new(),
    }
}

fn asks_who(text: &str) -> bool {
    ["誰", "だれ", "どなた", "何者"]
        .iter()
        .any(|word| text.contains(word))
        && !["誰かが", "誰でも", "誰も", "だれかが", "だれでも", "だれも"]
            .iter()
            .any(|word| text.contains(word))
}

/// Casual past-tense reports with an explicit sentence-final particle.
fn is_personal_update(query: &str) -> bool {
    let text = query.trim().trim_end_matches(['。', '！', '!']);
    if text.contains(['?', '？', '。']) {
        return false;
    }
    // The ending identifies a conversational turn, never the reply text.
    ["んだよ", "んだ", "よ"]
        .iter()
        .find_map(|end| text.strip_suffix(end))
        .is_some_and(|report| report.ends_with(['た', 'だ']))
}

/// Resolve an omitted subject against indexed knowledge headings. The current
/// question supplies the attribute. The previous turn supplies the subject.
/// If two headings fit equally well, neither is used to rewrite the question.
fn contextual_heading(
    bank: &MemoryBank,
    previous: Option<&(String, String)>,
    active_topic: Option<&str>,
    query: &str,
) -> Option<(String, String, BTreeSet<GlobalNode>)> {
    let (prompt, answer) = previous?;
    let q = query.trim();
    if !q.ends_with(['？', '?']) && !q.ends_with('は') {
        return None;
    }
    let lang = detect_query_language(q);
    let features: Vec<_> = extract_text_features(q)
        .into_iter()
        .filter(|(hash, _)| is_content_term_hash(*hash))
        .map(|(hash, _)| hash)
        .collect();
    let mut matches = BTreeMap::new();
    for i in 0..bank.db_count() {
        if !bank.db_lang(i).matches(lang) {
            continue;
        }
        let (_, _, db) = bank.db_by_index(i)?;
        let mut seen = BTreeSet::new();
        for feature in &features {
            let Some((_, _, postings)) = db.lookup_weighted_feature(*feature) else {
                continue;
            };
            for posting in postings.into_iter().take(32) {
                let id = posting.node_id;
                if !seen.insert(id) {
                    continue;
                }
                let Ok(payload) = db.read_payload(id) else {
                    continue;
                };
                let Some((subject, aspect)) = payload.title.rsplit_once('の') else {
                    continue;
                };
                if subject.is_empty() || aspect.is_empty() {
                    continue;
                }
                let Some((prefix, _)) = q.split_once(aspect) else {
                    continue;
                };
                // An explicit subject or qualifier must take the normal path.
                if !matches!(
                    prefix,
                    "" | "その"
                        | "それの"
                        | "次はどんな"
                        | "他にはどんな"
                        | "ほかにはどんな"
                        | "どんな"
                ) {
                    continue;
                }
                let rank = if active_topic.is_some_and(|t| t.contains(subject)) {
                    0
                } else if prompt.contains(subject) {
                    1
                } else if answer.contains(subject) {
                    2
                } else {
                    continue;
                };
                matches
                    .entry((rank, payload.title.clone(), aspect.to_owned()))
                    .or_insert_with(BTreeSet::new)
                    .insert(GlobalNode {
                        db_index: i,
                        node_id: id,
                    });
            }
        }
    }
    let mut choices = matches.into_iter();
    let ((rank, title, aspect), nodes) = choices.next()?;
    if choices
        .next()
        .is_some_and(|((next_rank, _, _), _)| next_rank == rank)
    {
        return None;
    }
    Some((title, aspect, nodes))
}

// A recall request quotes a recorded speaker. Ordinary knowledge questions
// continue through the graph; a failed recall never substitutes another topic.
fn recall_request(query: &str) -> Option<(&'static str, &str)> {
    let q = query.trim().trim_end_matches(['？', '?', '。', '！', '!']);
    let earlier = ["さっきまで", "さっき", "先ほど"]
        .iter()
        .find_map(|p| q.strip_prefix(p));
    if earlier
        .and_then(|q| {
            q.trim_start_matches('は')
                .strip_prefix("何の話")
                .or_else(|| q.trim_start_matches('は').strip_prefix("どんな話"))
        })
        .is_some_and(|q| {
            matches!(
                q.trim_start_matches('を'),
                "した" | "したっけ" | "してた" | "してたっけ" | "だった" | "だったっけ"
            )
        })
    {
        return Some(("topic", ""));
    }
    match q {
        "さっき何て言った" | "私の前の発言は" | "私の最後の発言は" | "what did I just say" =>
        {
            return Some(("user", ""));
        }
        "さっきの答えは"
        | "前の回答は"
        | "直前の回答は"
        | "さっきの回答をもう一度"
        | "what was your last answer" => return Some(("assistant", "")),
        _ => (),
    }
    let (stem, explicit) = [
        "覚えてる",
        "覚えている",
        "覚えていますか",
        "覚えてますか",
        "覚えてるかな",
    ]
    .iter()
    .find_map(|suffix| q.strip_suffix(suffix))
    .map_or((q, false), |s| (s, true));
    let stem = stem.trim_end_matches(['、', ' ']).trim_end_matches('か');
    let stem = ["さっき", "昨日", "私が"]
        .iter()
        .fold(stem, |s, prefix| s.strip_prefix(prefix).unwrap_or(s));
    if let Some(topic) = ["何を", "何が", "誰と", "どこで", "どこに"]
        .iter()
        .find_map(|prefix| stem.strip_prefix(prefix))
    {
        let topic = topic.trim_end_matches("っけ");
        if !topic.is_empty() && (explicit || stem.ends_with("っけ")) {
            return Some(("user", topic));
        }
    }
    if explicit {
        let topic = stem
            .trim_end_matches('を')
            .trim_end_matches("のこと")
            .trim_end_matches("について");
        return Some(("user", topic));
    }
    None
}
