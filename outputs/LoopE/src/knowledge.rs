//! 外部知識レコード、`.loope` 永続化境界、およびベクトル類似度計算。

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub const LOOPE_EXTENSION: &str = "loope";
pub const DEFAULT_DIMENSIONS: usize = 256;

/// 知識とベクトルを同じ項目に保持する。各フィールドの形式は利用側が選ぶ。
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct KnowledgeRecord<Data, Vector, Category, Relations, Metadata> {
    pub data: Data,
    pub vector: Vector,
    pub category: Category,
    pub relations: Relations,
    pub metadata: Metadata,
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

/// `.loope` の論理レコードを管理する汎用インメモリDB。キーの構造は利用側が選ぶ。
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

/// 2つの `D` 次元 `f32` ベクトルのコサイン類似度を `f64` 精度で計算し、`[-1.0, 1.0]` の `f32` で返す。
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

/// `f32` ベクトルを `f64` 精度で L2 正規化する。
pub fn normalize_f32(vector: &mut [f32]) -> bool {
    let norm = vector
        .iter()
        .map(|&value| {
            let v = f64::from(value);
            v * v
        })
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return false;
    }
    for value in vector.iter_mut() {
        *value = (f64::from(*value) / norm) as f32;
    }
    true
}
