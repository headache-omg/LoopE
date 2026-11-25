//! JSQNL 記事の教師なし分類。語彙特徴で比較する検証用の実装。

use crate::knowledge::{KnowledgeRecord, LoopeCodec, LoopeDb};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io;

pub use crate::knowledge::DIMENSIONS;
const FORMAT: &str = "loope-article-vectors-v1";
const MAX_PASSES: usize = 30;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Article {
    pub name: Option<String>,
    pub description: Option<String>,
    #[serde(rename = "abstract")]
    pub summary: Option<String>,
}

impl Article {
    fn terms(&self) -> impl Iterator<Item = String> + '_ {
        [&self.name, &self.description, &self.summary]
            .into_iter()
            .filter_map(Option::as_deref)
            .flat_map(|text| text.split(|c: char| !c.is_alphanumeric()))
            .filter(|word| word.chars().count() >= 3)
            .map(str::to_lowercase)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Source {
    pub file: String,
    pub url: Option<String>,
    pub license: Value,
    pub language: Value,
}

pub type ArticleRecord = KnowledgeRecord<Article, Vec<f32>, usize, Value, Source>;
pub type ArticleDb = LoopeDb<i64, ArticleRecord>;

#[derive(Debug, Deserialize)]
pub struct Row {
    pub archive_row: i64,
    #[serde(flatten)]
    pub article: Article,
    pub additional_entities: Value,
    pub main_entity: Value,
    pub url: Option<String>,
    pub license: Value,
    pub in_language: Value,
}

#[derive(Serialize, Deserialize)]
struct Envelope<Row> {
    format: String,
    records: Vec<Row>,
}

pub struct ArticleCodec;

impl LoopeCodec<ArticleDb> for ArticleCodec {
    fn decode(&self, bytes: &[u8]) -> io::Result<ArticleDb> {
        let envelope: Envelope<(i64, ArticleRecord)> = serde_json::from_slice(bytes)?;
        if envelope.format != FORMAT {
            return Err(invalid("unsupported article vector format"));
        }
        let mut db = ArticleDb::default();
        for (id, record) in envelope.records {
            if record.vector.len() != DIMENSIONS || record.vector.iter().any(|x| !x.is_finite()) {
                return Err(invalid("invalid article vector"));
            }
            if db.insert(id, record).is_some() {
                return Err(invalid("duplicate archive_row"));
            }
        }
        Ok(db)
    }

    fn encode(&self, db: &ArticleDb) -> io::Result<Vec<u8>> {
        let records = db.iter().collect();
        Ok(serde_json::to_vec(&Envelope {
            format: FORMAT.into(),
            records,
        })?)
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[derive(Debug, Serialize)]
pub struct Category {
    pub id: usize,
    pub articles: usize,
    pub representative_terms: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub articles: usize,
    pub skipped_without_features: usize,
    pub passes: usize,
    pub mean_centroid_similarity: f64,
    pub categories: Vec<Category>,
}

/// Clusters the selected articles without labels. Cluster IDs are local to this run.
pub fn compile(
    rows: impl Iterator<Item = io::Result<Row>>,
    source: &str,
    k: usize,
) -> io::Result<(ArticleDb, Report)> {
    if k == 0 {
        return Err(invalid("category count must be positive"));
    }
    let rows: Vec<_> = rows.collect::<io::Result<_>>()?;
    let document_count = rows.len() as f64;
    let mut frequencies = BTreeMap::<String, usize>::new();
    for row in &rows {
        let unique: std::collections::BTreeSet<_> = row.article.terms().collect();
        for term in unique {
            *frequencies.entry(term).or_default() += 1;
        }
    }
    let mut db = ArticleDb::default();
    let mut skipped = 0;
    for row in rows {
        let vector = vectorize(&row.article, document_count, &frequencies);
        if vector.iter().all(|&value| value == 0.0) {
            skipped += 1;
            continue;
        }
        let record = ArticleRecord {
            data: row.article,
            vector,
            category: 0,
            relations: serde_json::json!({
                "main_entity": row.main_entity,
                "additional_entities": row.additional_entities,
            }),
            metadata: Source {
                file: source.to_owned(),
                url: row.url,
                license: row.license,
                language: row.in_language,
            },
        };
        if db.insert(row.archive_row, record).is_some() {
            return Err(invalid("duplicate archive_row"));
        }
    }
    let documents: Vec<_> = db
        .iter()
        .map(|(&id, record)| (id, record.vector.as_slice()))
        .collect();
    if documents.len() < k {
        return Err(invalid(
            "fewer vectorizable articles than requested categories",
        ));
    }

    // Deterministic farthest-first initialization over archive_row order.
    let mut centroids = vec![documents[0].1.to_vec()];
    let mut nearest = vec![f64::NEG_INFINITY; documents.len()];
    while centroids.len() < k {
        let center = centroids.last().unwrap();
        for (best, (_, vector)) in nearest.iter_mut().zip(&documents) {
            *best = best.max(dot(vector, center));
        }
        let index = nearest
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap()
            .0;
        if nearest[index] >= 1.0 - 1e-6 {
            return Err(invalid(
                "not enough distinct vector directions for requested categories",
            ));
        }
        centroids.push(documents[index].1.to_vec());
    }

    let mut assignments = vec![usize::MAX; documents.len()];
    let mut passes = 0;
    for _ in 0..MAX_PASSES {
        let mut changed = false;
        let mut sums = vec![vec![0.0; DIMENSIONS]; k];
        for ((_, vector), assignment) in documents.iter().zip(&mut assignments) {
            let category = best_category(vector, &centroids);
            changed |= *assignment != category;
            *assignment = category;
            for (sum, &coordinate) in sums[category].iter_mut().zip(*vector) {
                *sum += coordinate;
            }
        }
        passes += 1;
        if !changed {
            break;
        }
        for (mut sum, centroid) in sums.into_iter().zip(&mut centroids) {
            if normalize(&mut sum) {
                *centroid = sum;
            }
        }
    }

    // Assign against the final centroids, including when the pass limit was reached.
    let mut total_similarity = 0.0;
    let labels: Vec<_> = documents
        .iter()
        .map(|&(id, vector)| {
            let category = best_category(vector, &centroids);
            total_similarity += dot(vector, &centroids[category]);
            (id, category)
        })
        .collect();
    let mut counts = vec![0; k];
    let mut terms = vec![BTreeMap::<String, usize>::new(); k];
    let mut term_totals = BTreeMap::<String, usize>::new();
    for &(id, category) in &labels {
        let record = db.get_mut(&id).unwrap();
        record.category = category;
        counts[category] += 1;
        let unique: std::collections::BTreeSet<_> = record.data.terms().collect();
        for term in unique {
            *term_totals.entry(term.clone()).or_default() += 1;
            *terms[category].entry(term).or_default() += 1;
        }
    }
    let categories = terms
        .into_iter()
        .enumerate()
        .map(|(id, terms)| {
            // Prefer frequent terms specific to this cluster.
            let mut ranked: Vec<_> = terms
                .into_iter()
                .map(|(term, count)| {
                    let within_category = count as f64 / counts[id] as f64;
                    let across_articles = term_totals[&term] as f64 / labels.len() as f64;
                    let score = count as f64 * (within_category / across_articles).ln();
                    (term, score)
                })
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            Category {
                id,
                articles: counts[id],
                representative_terms: ranked.into_iter().take(8).map(|(term, _)| term).collect(),
            }
        })
        .collect();
    let report = Report {
        articles: labels.len(),
        skipped_without_features: skipped,
        passes,
        mean_centroid_similarity: total_similarity / labels.len() as f64,
        categories,
    };
    Ok((db, report))
}

fn vectorize(
    article: &Article,
    document_count: f64,
    frequencies: &BTreeMap<String, usize>,
) -> Vec<f32> {
    let mut vector = vec![0.0; DIMENSIONS];
    let mut counts = BTreeMap::<String, usize>::new();
    for term in article.terms() {
        *counts.entry(term).or_default() += 1;
    }
    for (term, count) in counts {
        let hash = term.bytes().fold(0xcbf29ce484222325_u64, |state, byte| {
            (state ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        });
        let bucket = (hash % DIMENSIONS as u64) as usize;
        let inverse_frequency = ((document_count + 1.0) / (frequencies[&term] as f64 + 1.0)).ln();
        let weight = ((1.0 + (count as f64).ln()) * inverse_frequency) as f32;
        vector[bucket] += if hash >> 63 == 0 { weight } else { -weight };
    }
    normalize(&mut vector);
    vector
}

fn normalize(vector: &mut [f32]) -> bool {
    let norm = dot(vector, vector).sqrt();
    if norm == 0.0 {
        return false;
    }
    for value in vector {
        *value = (f64::from(*value) / norm) as f32;
    }
    true
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

fn best_category(vector: &[f32], centroids: &[Vec<f32>]) -> usize {
    let mut best = (0, f64::NEG_INFINITY);
    for (id, centroid) in centroids.iter().enumerate() {
        let score = dot(vector, centroid);
        if score > best.1 {
            best = (id, score);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_shared_vocabulary_and_preserves_labels_on_reload() {
        let rows = [
            "volcano lava magma eruption",
            "violin cello orchestra concert",
            "lava volcano magma eruptions",
            "orchestra violin cello concertos",
            "",
        ]
        .into_iter()
        .enumerate()
        .map(|(id, words)| {
            Ok(Row {
                archive_row: id as i64,
                article: Article {
                    name: Some(words.into()),
                    description: None,
                    summary: None,
                },
                additional_entities: Value::Null,
                main_entity: Value::Null,
                url: None,
                license: Value::Null,
                in_language: Value::Null,
            })
        });
        let (db, report) = compile(rows, "fixture.jsqnl", 2).unwrap();
        let category = |id| db.iter().find(|(key, _)| **key == id).unwrap().1.category;
        assert_eq!(category(0), category(2));
        assert_eq!(category(1), category(3));
        assert_ne!(category(0), category(1));
        assert_eq!(report.skipped_without_features, 1);
        assert_eq!(
            report.categories.iter().map(|c| c.articles).sum::<usize>(),
            4
        );

        let loaded = ArticleCodec
            .decode(&ArticleCodec.encode(&db).unwrap())
            .unwrap();
        assert_eq!(loaded, db);
    }
}
