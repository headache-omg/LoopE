//! Resolve an explicit definition request against complete indexed article titles.
use crate::compiler::{
    MemoryBank, MountLang, NodeKind, detect_query_language, extract_title_link_hashes,
    normalize_title_key,
};
use crate::format_v4::{EmbeddedDiEntry, FLAG_EMBEDDED_DI};
use crate::graph_engine::VisitedNode;
use crate::polarity::{Obs, Polarity};

pub(super) fn article(bank: &MemoryBank, query: &str) -> Option<VisitedNode> {
    let key = crate::golden_chat::definition_subject(query)
        .or_else(|| crate::bamboo_drip::date_key(query))?;
    ArticleLookup::new(bank, query).find(&key)
}

/// All title probes for one utterance share its actual observation, including neutral points.
pub(super) struct ArticleLookup<'a> {
    bank: &'a MemoryBank,
    lang: MountLang,
    observation: Option<(&'a Polarity, Obs)>,
}

impl<'a> ArticleLookup<'a> {
    pub(super) fn new(bank: &'a MemoryBank, query: &str) -> Self {
        let observation = crate::polarity::global().and_then(|polarity| {
            let observed = polarity.observe(query);
            (!observed.is_empty()).then_some((polarity, observed))
        });
        Self {
            bank,
            lang: detect_query_language(query),
            observation,
        }
    }

    pub(super) fn find(&self, title: &str) -> Option<VisitedNode> {
        let key = normalize_title_key(title);
        let (hash, _) = extract_title_link_hashes(&key)
            .into_iter()
            .find(|(_, weight)| *weight == 1.)?;
        // Japanese titles can also be referred to by pronouns in a later English turn.
        let lang = match detect_query_language(title) {
            MountLang::Ja => MountLang::Ja,
            title_lang if self.lang == MountLang::Any => title_lang,
            _ => self.lang,
        };
        let bank = self.bank;
        let mut found = None;
        for index in 0..bank.db_count() {
            if !bank.db_lang(index).matches(lang) {
                continue;
            }
            let (name, role, db) = bank.db_by_index(index)?;
            let Some((_, ids)) = db.lookup_feature(hash) else {
                continue;
            };
            for id in ids {
                let meta = db.node(id)?;
                let p = db.read_payload(id).ok()?;
                if normalize_title_key(&p.title) != key {
                    continue;
                }
                if meta.kind != NodeKind::Concept
                    || !p.prompt.is_empty() && normalize_title_key(&p.prompt) != key
                    || p.body.is_empty()
                    || p.body.starts_with(crate::bamboo_drip::BAMBOO_BODY_PREFIX)
                {
                    return None;
                }
                if let Some((polarity, observation)) = &self.observation {
                    let head = if p.prompt.trim().is_empty() {
                        &p.title
                    } else {
                        &p.prompt
                    };
                    let candidate = polarity.observe(head);
                    if !Polarity::admit(observation, &candidate) {
                        continue;
                    }
                    if !observation.x.is_empty()
                        && (db.feature_flags() & FLAG_EMBEDDED_DI) != 0
                        && !embedded_admits(observation, &db.node_di_state(id)?)
                    {
                        continue;
                    }
                }
                if found.is_some() {
                    return None;
                }
                found = Some(VisitedNode {
                    step: 1,
                    db_name: name.into(),
                    db_role: role,
                    node_id: id,
                    external_id: meta.external_id,
                    category: meta.category,
                    kind: meta.kind,
                    energy_milli: meta.energy_milli,
                    via: "exact-article-title".into(),
                    anchor_similarity: 1.0,
                    payload: p,
                });
            }
        }
        found
    }
}

fn embedded_admits(query: &Obs, entries: &[EmbeddedDiEntry]) -> bool {
    let mut axes = std::collections::BTreeMap::new();
    for entry in entries {
        *axes.entry(entry.axis).or_default() += i64::from(entry.sign);
    }
    !Polarity::opposed(&query.x, &axes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::BinaryGraphDb;
    #[test]
    fn title_probe_observes_the_actual_utterance_and_net_embedded_axes() {
        let mut db = BinaryGraphDb::create_empty(64).unwrap();
        db.inject_node(
            "Low".into(),
            "Low is 55 metres high.".into(),
            String::new(),
            NodeKind::Concept,
            &[],
            vec![],
        )
        .unwrap();
        let mut bank = MemoryBank::default();
        bank.mount_base_db("test", db).unwrap();
        let polarity = Polarity::parse("low\thigh");
        let query = polarity.observe("how high is it?");
        assert!(!query.x.is_empty());
        let lookup = ArticleLookup {
            bank: &bank,
            lang: MountLang::En,
            observation: Some((&polarity, query.clone())),
        };
        assert!(lookup.find("Low").is_none());
        let (axis, value) = query.x.first_key_value().unwrap();
        let against = EmbeddedDiEntry {
            axis: *axis,
            sign: -value.signum() as i8,
        };
        let agrees = EmbeddedDiEntry {
            axis: *axis,
            sign: value.signum() as i8,
        };
        assert!(!embedded_admits(&query, &[against]));
        assert!(embedded_admits(&query, &[against, agrees]));
        assert!(embedded_admits(&query, &[agrees]));
    }

    #[test]
    fn definitions_require_a_unique_complete_article_title() {
        let mut bank = MemoryBank::default();
        for (i, name) in [
            "Lake Ember",
            "Lake Ember field notes",
            "Your Name",
            "Lake Ember",
        ]
        .into_iter()
        .enumerate()
        {
            let mut db = BinaryGraphDb::create_empty(64).unwrap();
            db.inject_node(
                name.into(),
                "stored article".into(),
                String::new(),
                NodeKind::Concept,
                &[],
                vec![],
            )
            .unwrap();
            bank.mount_base_db(format!("store{i}"), db).unwrap();
            assert_eq!(article(&bank, "What is Lake Ember?").is_some(), i < 3);
        }
        assert!(article(&bank, "What is Lake?").is_none());
        assert!(article(&bank, "What is your name?").is_none());
    }
}
