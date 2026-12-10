//! Exact lexical and symbol access to the compressed atom stores configured for chat.
use crate::golden_ratio::GoldenRatioArchive;
use anyhow::{Context, Result};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::OnceLock;

struct Symbol {
    id: usize,
    language: String,
    kind: String,
    location: String,
    digest: blake3::Hash,
}

struct Shard {
    name: String,
    archive: GoldenRatioArchive,
    terms: HashMap<String, Vec<usize>>,
    symbols: HashMap<String, Vec<Symbol>>,
}

fn field<'a>(atom: &'a Value, key: &str) -> &'a str {
    atom.get(key).and_then(Value::as_str).unwrap_or("")
}

impl Shard {
    fn open(path: &Path) -> Result<Self> {
        let archive = GoldenRatioArchive::open(path)?;
        let mut terms = HashMap::<String, Vec<usize>>::new();
        let mut symbols = HashMap::<String, Vec<Symbol>>::new();
        for i in 0..archive.atom_count {
            let atom = archive.atom_json(i)?;
            let surface = field(&atom, "surface");
            if !surface.is_empty() && !field(&atom, "definition").is_empty() {
                terms.entry(surface.to_lowercase()).or_default().push(i);
            }
            let symbol = field(&atom, "name");
            if !symbol.is_empty() && !field(&atom, "code").is_empty() {
                symbols.entry(symbol.to_owned()).or_default().push(Symbol {
                    id: i,
                    language: atom_language(&atom).to_owned(),
                    kind: field(&atom, "kind").to_ascii_lowercase(),
                    location: format!("{} / {}", field(&atom, "repo"), field(&atom, "file")),
                    digest: blake3::hash(field(&atom, "code").as_bytes()),
                });
            }
        }
        let name = path
            .file_stem()
            .context("missing archive name")?
            .to_string_lossy()
            .into_owned();
        Ok(Self {
            name,
            archive,
            terms,
            symbols,
        })
    }
}

fn shards() -> Result<&'static [Shard], &'static str> {
    static SHARDS: OnceLock<Result<Vec<Shard>, String>> = OnceLock::new();
    SHARDS
        .get_or_init(|| {
            let Some(paths) = std::env::var_os("LOOPE_CHAT_GOLDEN") else {
                return Ok(Vec::new());
            };
            std::env::split_paths(&paths)
                .map(|p| Shard::open(&p).map_err(|e| format!("{}: {e:#}", p.display())))
                .collect()
        })
        .as_deref()
        .map_err(String::as_str)
}

pub fn mounted() -> Result<Vec<(&'static str, usize)>, &'static str> {
    Ok(shards()?
        .iter()
        .map(|s| (s.name.as_str(), s.archive.atom_count))
        .collect())
}

enum Lookup {
    Definition(String),
    Symbol {
        name: String,
        language: String,
        kind: String,
    },
}

pub(crate) fn definition_subject(query: &str) -> Option<String> {
    let q = query.trim().trim_end_matches(['?', '？', '。']).trim_end();
    let lower = q.to_lowercase();
    if let Some(term) = [
        "とは何ですか",
        "とは何",
        "って何ですか",
        "って何",
        "の意味は",
        "の意味",
        "とは",
        "のことを教えてください",
        "のことを教えて",
        "について教えてください",
        "について教えて",
    ]
    .iter()
    .find_map(|s| q.strip_suffix(s))
    .or_else(|| {
        lower
            .strip_prefix("what does ")
            .and_then(|s| s.strip_suffix(" mean"))
    })
    .or_else(|| lower.strip_prefix("define "))
    .or_else(|| {
        lower.strip_prefix("what is ").filter(|term| {
            !matches!(
                term.split_whitespace().next(),
                Some(
                    "my" | "your"
                        | "our"
                        | "their"
                        | "his"
                        | "her"
                        | "its"
                        | "this"
                        | "that"
                        | "it"
                )
            )
        })
    }) {
        let term = term.trim().trim_matches(['「', '」', '"']).trim();
        return (!term.is_empty()).then(|| term.to_lowercase());
    }
    None
}

fn request(query: &str) -> Option<Lookup> {
    let q = query.trim().trim_end_matches(['?', '？', '。']).trim_end();
    if let Some(key) = definition_subject(q) {
        return Some(Lookup::Definition(key));
    }
    let mut parts = q.split_whitespace();
    let first = parts.next()?;
    let (language, kind, name) = match (parts.next(), parts.next()) {
        (None, None) => ("", "", first),
        (Some(symbol), None) => (first, "", symbol),
        (Some(kind), Some(symbol)) if parts.next().is_none() => (first, kind, symbol),
        _ => return None,
    };
    let name = name.trim_matches('`').trim_end_matches("()");
    let is_identifier =
        !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    (is_identifier && (!language.is_empty() || name.contains('_') || q.starts_with('`'))).then(
        || Lookup::Symbol {
            name: name.into(),
            language: language.to_ascii_lowercase(),
            kind: kind.to_ascii_lowercase(),
        },
    )
}

fn atom_language(atom: &Value) -> &str {
    if let Some((tag, _)) = field(atom, "domain").split_once(']')
        && let Some(language) = tag.strip_prefix("[lang:")
    {
        return language;
    }
    match field(atom, "file").rsplit_once('.').map(|(_, ext)| ext) {
        Some("rs") => "rust",
        Some("py") => "python",
        Some("go") => "go",
        Some("js") => "javascript",
        Some("ts") => "typescript",
        Some("c" | "h") => "c",
        Some("cpp" | "hpp") => "cpp",
        Some(ext) => ext,
        None => "",
    }
}

pub(crate) struct Hit {
    pub text: String,
    pub category: &'static str,
    pub nodes: Vec<(String, u32)>,
}

pub(crate) fn lookup(query: &str, limit: usize) -> Option<Hit> {
    let shards = shards().ok()?;
    let limit = limit.min(4);
    if limit == 0 || shards.is_empty() {
        return None;
    }
    match request(query)? {
        Lookup::Definition(key) => {
            let mut definitions = BTreeMap::new();
            for shard in shards {
                for &id in shard.terms.get(&key).into_iter().flatten() {
                    let atom = shard.archive.atom_json(id).ok()?;
                    let text = format!(
                        "{} — {}",
                        field(&atom, "surface"),
                        field(&atom, "definition")
                    );
                    definitions
                        .entry(text)
                        .or_insert((shard.name.clone(), id as u32));
                    if definitions.len() == limit {
                        break;
                    }
                }
                if definitions.len() == limit {
                    break;
                }
            }
            let (texts, nodes): (Vec<_>, Vec<_>) = definitions.into_iter().unzip();
            (!texts.is_empty()).then(|| Hit {
                text: texts.join("\n"),
                category: "golden/lex",
                nodes,
            })
        }
        Lookup::Symbol {
            name,
            language,
            kind,
        } => {
            let mut choices = BTreeMap::new();
            let language = if language == "c++" { "cpp" } else { &language };
            for shard in shards {
                for symbol in shard.symbols.get(&name).into_iter().flatten() {
                    if (!language.is_empty() && language != symbol.language)
                        || (!kind.is_empty() && kind != symbol.kind)
                    {
                        continue;
                    }
                    choices
                        .entry((&symbol.location, symbol.digest.as_bytes()))
                        .or_insert((shard, symbol));
                    if choices.len() > limit {
                        break;
                    }
                }
                if choices.len() > limit {
                    break;
                }
            }
            if choices.is_empty() {
                return None;
            }
            let ambiguous = choices.len() > 1;
            let mut texts = Vec::new();
            let mut nodes = Vec::new();
            for (shard, symbol) in choices.into_values().take(limit) {
                let mut text = format!("{name} · {}", symbol.location);
                if !ambiguous {
                    let atom = shard.archive.atom_json(symbol.id).ok()?;
                    text.push_str(&format!("\n\n```\n{}\n```", field(&atom, "code")));
                }
                texts.push(text);
                nodes.push((shard.name.clone(), symbol.id as u32));
            }
            Some(Hit {
                text: texts.join("\n"),
                category: "golden/code",
                nodes,
            })
        }
    }
}
