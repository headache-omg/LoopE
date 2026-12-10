//! Arithmetic input and unit-qualified methods from the mounted Bamboo partitions.
use crate::bamboo_drip::{
    BambooMethod, direct_unit_operands, execute_bamboo_with_bindings, explicit_transform,
    extract_numbers_with_context, numeric_expression, roles_supported,
};
use crate::compiler::{MemoryBank, MountLang, detect_query_language};
use std::collections::BTreeMap;

pub(super) struct Calculation<'a> {
    pub output: Option<(String, f64)>,
    pub method: Option<&'a BambooMethod>,
    pub bindings: BTreeMap<String, f64>,
    pub source: Option<(&'a str, u32)>,
}

pub(super) fn resolve<'a>(query: &str, bank: &'a MemoryBank) -> Option<Calculation<'a>> {
    let has_numbers = query
        .chars()
        .any(|c| c.is_ascii_digit() || ('０'..='９').contains(&c));
    let expression = has_numbers
        .then(|| numeric_expression(query))
        .flatten()
        .or_else(|| explicit_transform(query));
    if let Some(value) = expression {
        return Some(Calculation {
            output: value.map(|(expr, value)| {
                // Round arithmetic noise for display while keeping the original f64 in the session.
                let display = if value.fract() == 0.0 {
                    value
                } else {
                    format!("{value:.14e}").parse::<f64>().unwrap_or(value)
                };
                (format!("{expr} = {display}"), value)
            }),
            method: None,
            bindings: BTreeMap::new(),
            source: None,
        });
    }
    if !has_numbers {
        return None;
    }
    let lang = detect_query_language(query);
    let numbers = extract_numbers_with_context(query);
    let lower = query.to_lowercase();
    if numbers.len() < 2
        || crate::drip_v2::detect_query_structure(query)
            == crate::drip_v2::QueryStructure::CompoundQuery
        || !["いくら", "計算", "求め", "how much", "calculate"]
            .iter()
            .any(|term| lower.contains(term))
    {
        return None;
    }
    // A unit must belong to one distinct number for every slot. If two methods
    // fit the observations equally, leave their disambiguation to the graph.
    let mut best = None;
    let mut conflicting_roles = false;
    for index in 0..bank.db_count() {
        if !bank.db_lang(index).matches(lang) {
            continue;
        }
        let (name, _, db) = bank.db_by_index(index)?;
        for (node, method) in db.unit_methods() {
            if !MountLang::parse_tag(&method.lang).is_some_and(|ml| ml.matches(lang))
                || method.slots.len() != numbers.len()
            {
                continue;
            }
            let Some(operands) = direct_unit_operands(method, &numbers) else {
                continue;
            };
            let title = db.read_payload(*node).ok()?.title;
            if !roles_supported(method, &title, &operands) {
                conflicting_roles = true;
                continue;
            }
            let bindings = operands
                .iter()
                .map(|(slot, n)| (slot.var.clone(), n.value))
                .collect();
            if best.is_some() {
                return None;
            }
            let exec = execute_bamboo_with_bindings(method, bindings)?;
            best = Some(Calculation {
                output: Some((exec.explanation, exec.result_value)),
                method: Some(method),
                bindings: exec.bindings,
                source: Some((name, *node)),
            });
        }
    }
    // A generic graph search cannot repair conflicting operand assignments.
    // Preserve abstention if every fully bound method failed this check.
    best.or_else(|| {
        conflicting_roles.then(|| Calculation {
            output: None,
            method: None,
            source: None,
            bindings: BTreeMap::new(),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_matches_require_compatible_local_roles() {
        let seed = crate::bamboo_drip::builtin_formula_seed_items();
        let item = seed
            .iter()
            .find(|i| i.link_keys.iter().any(|s| s == "ja_hourly_wage_minutes"))
            .unwrap();
        let method = crate::bamboo_drip::parse_bamboo_body(&item.body).unwrap();
        for (query, order, expected) in [
            ("時給1800円で45分働くといくら？", [0, 1], true),
            ("45分働いて時給1800円ならいくら？", [1, 0], true),
            ("時給1800円で休憩45分、今日の給料はいくら？", [0, 1], false),
            (
                "時給1800円で45分の休憩がある。給料はいくら？",
                [0, 1],
                false,
            ),
            (
                "時給1800円で、45分遅刻した。給料の総額はいくら？",
                [0, 1],
                false,
            ),
        ] {
            let numbers = extract_numbers_with_context(query);
            let operands = [
                (&method.slots[0], &numbers[order[0]]),
                (&method.slots[1], &numbers[order[1]]),
            ];
            assert_eq!(
                roles_supported(&method, &item.title, &operands),
                expected,
                "{query}"
            );
        }
    }
}
