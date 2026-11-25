//! 外部知識と事前定義された判断用ベクトルの参照。

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::ffi::OsStr;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub const LOOPE_EXTENSION: &str = "loope";
pub const DIMENSIONS: usize = 256;
pub const MERGED_DIMENSIONS: usize = 512;

/// 知識とベクトルを同じ項目に保持する。各フィールドの形式は利用側が選ぶ。
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct KnowledgeRecord<Data, Vector, Category, Relations, Metadata> {
    pub data: Data,
    pub vector: Vector,
    pub category: Category,
    pub relations: Relations,
    pub metadata: Metadata,
}

/// 会話DB（発話スタイルレーン）に格納する発話ペアレコードのデータ部。
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DialoguePair {
    pub prompt: String,
    pub response: String,
    pub response_tokens: Vec<u32>,
    /// 発話スタイルが対応する感情強度（E-par の 0..=10_000 スケール）。
    pub emotion_milli: u16,
    /// 語尾・口調の表現（例: "です。", "だよ！"）。
    pub ending: String,
}

impl<Data, Vector, Category, Relations, Metadata>
    KnowledgeRecord<Data, Vector, Category, Relations, Metadata>
{
    /// 新規知識に対して、呼び出し側の生成器でベクトルを作成する。
    pub fn with_generated_vector<E>(
        data: Data,
        category: Category,
        relations: Relations,
        metadata: Metadata,
        generate: impl FnOnce(&Data) -> Result<Vector, E>,
    ) -> Result<Self, E> {
        let vector = generate(&data)?;
        Ok(Self {
            data,
            vector,
            category,
            relations,
            metadata,
        })
    }
}

/// ファイル形式を利用側で決めるための読み書き境界。
pub trait LoopeCodec<Database> {
    fn decode(&self, bytes: &[u8]) -> io::Result<Database>;
    fn encode(&self, database: &Database) -> io::Result<Vec<u8>>;
}

/// `.loope` の論理レコードを管理する。キーの構造は利用側が選ぶ。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopeDb<Key, Record> {
    records: BTreeMap<Key, Record>,
}

impl<Key, Record> Default for LoopeDb<Key, Record> {
    fn default() -> Self {
        Self {
            records: BTreeMap::new(),
        }
    }
}

impl<Key: Ord, Record> LoopeDb<Key, Record> {
    /// 項目を追加し、同じキーの項目があれば置き換える。
    pub fn insert(&mut self, key: Key, record: Record) -> Option<Record> {
        self.records.insert(key, record)
    }

    pub fn get_mut(&mut self, key: &Key) -> Option<&mut Record> {
        self.records.get_mut(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&Key, &Record)> {
        self.records.iter()
    }

    pub fn load(path: &Path, codec: &impl LoopeCodec<Self>) -> io::Result<Self> {
        check_extension(path)?;
        codec.decode(&fs::read(path)?)
    }

    /// 同じディレクトリの一時ファイルに書いてから対象を置き換える。
    pub fn save(&self, path: &Path, codec: &impl LoopeCodec<Self>) -> io::Result<()> {
        check_extension(path)?;
        let bytes = codec.encode(self)?;
        static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
        let (temp, mut file) = loop {
            let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let temp = path.with_extension(format!("loope.{}.{serial}.tmp", std::process::id()));
            match File::create_new(&temp) {
                Ok(file) => break (temp, file),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        };
        let written = file.write_all(&bytes).and_then(|()| file.sync_all());
        drop(file);
        let result = written.and_then(|()| fs::rename(&temp, path));
        if result.is_err() {
            let _ = fs::remove_file(temp);
        }
        result
    }
}

fn check_extension(path: &Path) -> io::Result<()> {
    if path.extension() == Some(OsStr::new(LOOPE_EXTENSION)) {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        "expected a .loope file",
    ))
}

impl<Key: Ord, Record: Clone> KnowledgeDb for LoopeDb<Key, Record> {
    type Key = Key;
    type Record = Record;
    type Error = Infallible;

    fn lookup(&self, key: &Key) -> Result<Option<Record>, Self::Error> {
        Ok(self.records.get(key).cloned())
    }
}

/// 知識レコードを外部 DB から読み出す。
pub trait KnowledgeDb {
    type Key: ?Sized;
    type Record;
    type Error;

    fn lookup(&self, key: &Self::Key) -> Result<Option<Self::Record>, Self::Error>;
}

/// 入力に対応する言語・カテゴリーを外部 DB から参照する。
pub trait LanguageCategoryDb {
    type Selection;
    type Error;

    fn lookup(&self, context: &[u32]) -> Result<Option<Self::Selection>, Self::Error>;
}

/// 言語・カテゴリーの選択に対応する定義済みの判断用ベクトルを参照する。
pub trait JudgmentVectors<Selection> {
    type Vector;
    type Error;

    fn lookup(&self, selection: &Selection) -> Result<Option<Self::Vector>, Self::Error>;
}

/// カテゴリー値から任意のクラスタ番号ヒントを取り出すための境界。
pub trait ClusterCategory {
    fn cluster_id(&self) -> Option<usize>;
}

impl ClusterCategory for usize {
    fn cluster_id(&self) -> Option<usize> {
        Some(*self)
    }
}

impl ClusterCategory for Option<usize> {
    fn cluster_id(&self) -> Option<usize> {
        *self
    }
}

impl ClusterCategory for () {
    fn cluster_id(&self) -> Option<usize> {
        None
    }
}

/// 次元数 `N` を型レベルで保証するベクトルラッパー（256次元・512次元マージDBの双方で利用可能）。
#[derive(Debug, Clone, PartialEq)]
pub struct FixedVector<const N: usize>(Vec<f32>);

impl<const N: usize> FixedVector<N> {
    pub fn new(values: Vec<f32>) -> Result<Self, VectorSearchError> {
        if values.len() != N {
            return Err(VectorSearchError::InvalidRecordDimension {
                expected: N,
                actual: values.len(),
            });
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(VectorSearchError::NonFiniteRecord);
        }
        Ok(Self(values))
    }

    pub fn from_array(values: [f32; N]) -> Self {
        Self(values.to_vec())
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.0
    }

    pub fn to_array(&self) -> [f32; N] {
        let mut out = [0.0; N];
        out.copy_from_slice(&self.0);
        out
    }
}

impl<const N: usize> AsRef<[f32]> for FixedVector<N> {
    fn as_ref(&self) -> &[f32] {
        &self.0
    }
}

impl<const N: usize> serde::Serialize for FixedVector<N> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl<'de, const N: usize> serde::Deserialize<'de> for FixedVector<N> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let values = Vec::<f32>::deserialize(deserializer)?;
        Self::new(values).map_err(serde::de::Error::custom)
    }
}

/// ベクトル型が想定する次元数とスライス参照を提供する境界。
pub trait VectorSlice {
    const EXPECTED_DIMENSIONS: usize;

    fn as_slice(&self) -> &[f32];
}

impl<const N: usize> VectorSlice for [f32; N] {
    const EXPECTED_DIMENSIONS: usize = N;

    fn as_slice(&self) -> &[f32] {
        self
    }
}

impl<const N: usize> VectorSlice for FixedVector<N> {
    const EXPECTED_DIMENSIONS: usize = N;

    fn as_slice(&self) -> &[f32] {
        FixedVector::as_slice(self)
    }
}

impl VectorSlice for Vec<f32> {
    const EXPECTED_DIMENSIONS: usize = DIMENSIONS;

    fn as_slice(&self) -> &[f32] {
        self.as_slice()
    }
}

impl VectorSlice for &[f32] {
    const EXPECTED_DIMENSIONS: usize = DIMENSIONS;

    fn as_slice(&self) -> &[f32] {
        self
    }
}

/// ベクトル近傍検索の対象レコードが満たす境界（既定 256 次元、マージDBでは 512 次元等）。
pub trait VectorRecord {
    const EXPECTED_DIMENSIONS: usize = DIMENSIONS;

    fn vector(&self) -> &[f32];

    fn cluster_id(&self) -> Option<usize> {
        None
    }
}

impl<Data, Vector, Category, Relations, Metadata> VectorRecord
    for KnowledgeRecord<Data, Vector, Category, Relations, Metadata>
where
    Vector: VectorSlice,
    Category: ClusterCategory,
{
    const EXPECTED_DIMENSIONS: usize = Vector::EXPECTED_DIMENSIONS;

    fn vector(&self) -> &[f32] {
        self.vector.as_slice()
    }

    fn cluster_id(&self) -> Option<usize> {
        self.category.cluster_id()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorSearchError {
    InvalidQueryDimension { expected: usize, actual: usize },
    NonFiniteQuery,
    InvalidRecordDimension { expected: usize, actual: usize },
    NonFiniteRecord,
}

impl fmt::Display for VectorSearchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidQueryDimension { expected, actual } => {
                write!(
                    formatter,
                    "query vector dimension mismatch: expected {expected}, got {actual}"
                )
            }
            Self::NonFiniteQuery => formatter.write_str("query vector contains non-finite values"),
            Self::InvalidRecordDimension { expected, actual } => {
                write!(
                    formatter,
                    "record vector dimension mismatch: expected {expected}, got {actual}"
                )
            }
            Self::NonFiniteRecord => {
                formatter.write_str("record vector contains non-finite values")
            }
        }
    }
}

impl std::error::Error for VectorSearchError {}

/// 256次元ベクトル（`DIMENSIONS = 256`）を用いた Top-K 近傍検索を行う外部 DB トレイト。
pub trait VectorKnowledgeDb {
    type Record;
    type Error;

    /// クエリベクトルに最も近い上位 `top_k` 件を `(Record, コサイン類似度)` の降順で返す。
    /// `cluster_hint` に `Some(id)` が指定された場合は該当クラスタのレコードのみを検索対象とする。
    fn search_top_k(
        &self,
        query: &[f32],
        cluster_hint: Option<usize>,
        top_k: usize,
    ) -> Result<Vec<(Self::Record, f32)>, Self::Error>;
}

impl<Key, Record> VectorKnowledgeDb for LoopeDb<Key, Record>
where
    Key: Ord,
    Record: Clone + VectorRecord,
{
    type Record = Record;
    type Error = VectorSearchError;

    fn search_top_k(
        &self,
        query: &[f32],
        cluster_hint: Option<usize>,
        top_k: usize,
    ) -> Result<Vec<(Self::Record, f32)>, Self::Error> {
        let expected_dim = Record::EXPECTED_DIMENSIONS;
        if query.len() != expected_dim {
            return Err(VectorSearchError::InvalidQueryDimension {
                expected: expected_dim,
                actual: query.len(),
            });
        }
        if query.iter().any(|value| !value.is_finite()) {
            return Err(VectorSearchError::NonFiniteQuery);
        }
        if top_k == 0 {
            return Ok(Vec::new());
        }

        let mut scored = Vec::new();
        for (key, record) in &self.records {
            if let Some(expected_cluster) = cluster_hint
                && record.cluster_id() != Some(expected_cluster)
            {
                continue;
            }
            let vector = record.vector();
            if vector.len() != expected_dim {
                return Err(VectorSearchError::InvalidRecordDimension {
                    expected: expected_dim,
                    actual: vector.len(),
                });
            }
            if vector.iter().any(|value| !value.is_finite()) {
                return Err(VectorSearchError::NonFiniteRecord);
            }
            let similarity = cosine_similarity(query, vector);
            scored.push((key, record, similarity));
        }

        scored.sort_by(|(key_a, _, sim_a), (key_b, _, sim_b)| {
            sim_b.total_cmp(sim_a).then_with(|| key_a.cmp(key_b))
        });
        scored.truncate(top_k);

        Ok(scored
            .into_iter()
            .map(|(_, record, similarity)| (record.clone(), similarity))
            .collect())
    }
}

/// 2つのベクトルのコサイン類似度を `f64` 精度で計算し、`[-1.0, 1.0]` の `f32` で返す。
/// 長さ不一致、空ベクトル、非有限値、またはゼロベクトルを含む場合は `0.0` を返す。
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return 0.0;
        }
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return 0.0;
    }
    (dot / denom).clamp(-1.0, 1.0) as f32
}
