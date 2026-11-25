//! 言語非依存の抽象化バイナリ（`LOOPEB01`）コンパイラおよびグラフDBローダー。
//!
//! JSQNL の設計前提（カテゴリ集約・エンティティ/リンク関連付け・近接並べ替え・`INJECT`）を
//! そのまま `.loope` のバイナリ構造に落とし込む：
//! 1. 入力（`.jsqnl` / `LOOPEF01` / `loope-article-vectors-v1` / `loope-dialogues-v1`）を
//!    純粋 Rust でストリーミング読み込み（Python・外部プロセス不要、巨大ファイルでも低メモリ）。
//! 2. 言語固有のストップワード表や辞書を使わず、UTF-8 文字列の統計的希少特徴（DF/IDF）と
//!    構造的関連キー（Wikidata Q-ID・会話ターン）から関連グラフを構築。
//! 3. 非同期ラベル伝播でカテゴリを集約し、関連が近いノード同士が物理的に隣接するよう並べ替え（Locality Ordering）。
//! 4. 256-bit 抽象化バイナリ署名（`[u64; 4]`、CPU `POPCNT` で高速比較）と遅延シーク用ペイロードを持つ
//!    固定長バイナリ形式 `LOOPEB01` へ書き出す。

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::knowledge::LOOPE_EXTENSION;

pub const BINARY_MAGIC: &[u8; 8] = b"LOOPEB01";
const BINARY_VERSION: u32 = 1;
const LOOPEF01_MAGIC: &[u8; 8] = b"LOOPEF01";
const HEADER_SIZE: usize = 64;
const NODE_RECORD_SIZE: usize = 64;
const EDGE_RECORD_SIZE: usize = 8;
const BUCKET_RECORD_SIZE: usize = 20;

const DF_TABLE_BITS: usize = 22;
const DF_TABLE_SIZE: usize = 1 << DF_TABLE_BITS;
const DF_TABLE_MASK: usize = DF_TABLE_SIZE - 1;

const TAG_ENTITY: u64 = 0xE171_71E5_0000_0001;
const TAG_LINK: u64 = 0x114B_5000_0000_0002;
const TAG_TERM: u64 = 0x7E43_0000_0000_0003;
const TAG_SHINGLE: u64 = 0x5419_61E0_0000_0004;

/// コンパイル時の設定。
#[derive(Debug, Clone, Copy)]
pub struct CompileOptions {
    /// 入力ソース1件あたりの最大読み込み件数（`None` で全件）。
    pub max_records_per_source: Option<usize>,
    /// 1ノードあたり保持する最大関連エッジ数（最大 255）。
    pub max_edges_per_node: usize,
    /// 1つの特徴ハッシュに紐づける最大ポスティング数（高頻度ノイズによる O(N^2) を防止）。
    pub max_postings_per_feature: usize,
    /// エントリ索引に登録する 1 ノードあたりの上位特徴数。
    pub max_index_features_per_node: usize,
    /// 曖昧さ回避ページをコンパイル時に除外するか（既定: `true`）。
    pub skip_disambiguation: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            max_records_per_source: None,
            max_edges_per_node: 8,
            max_postings_per_feature: 48,
            max_index_features_per_node: 24,
            skip_disambiguation: true,
        }
    }
}

/// ノードの種別（言語には依存しない構造種別のみ）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum NodeKind {
    Concept = 0,
    Dialogue = 1,
    Injected = 2,
}

impl NodeKind {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Concept,
            1 => Self::Dialogue,
            _ => Self::Injected,
        }
    }
}

/// 関連エッジの種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum EdgeKind {
    EntityLink = 0,
    FeatureProximity = 1,
    DialogueSequence = 2,
    Injected = 3,
}

impl EdgeKind {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::EntityLink,
            1 => Self::FeatureProximity,
            2 => Self::DialogueSequence,
            _ => Self::Injected,
        }
    }
}

/// コンパイル前の中間入力アイテム（言語非依存）。
#[derive(Debug, Clone)]
pub struct SourceItem {
    pub external_id: u64,
    pub kind: NodeKind,
    pub title: String,
    pub body: String,
    pub prompt: String,
    /// Wikidata Q-ID や明示的リンク先などの言語非依存関連キー。
    pub entity_keys: Vec<String>,
    pub link_keys: Vec<String>,
    /// 同一会話内の前後リンク等に使うグループキー。
    pub sequence_group: Option<String>,
}

/// ペイロード部（Top-K スキャン無しで、実際に訪問・Emit したノードだけ遅延シーク読込する）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodePayload {
    pub title: String,
    pub body: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub prompt: String,
}

/// 固定長 64 バイトのバイナリノードヘッダ（物理的に近接並べ替え済み）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryNode {
    pub external_id: u64,
    pub category: u32,
    pub kind: NodeKind,
    pub edge_len: u8,
    pub energy_milli: u16,
    pub signature: [u64; 4],
    pub edge_start: u32,
    pub payload_len: u32,
    pub payload_offset: u64,
}

/// 固定長 8 バイトのバイナリ関連エッジ。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryEdge {
    pub target: u32,
    pub weight: u16,
    pub kind: EdgeKind,
}

/// 特徴ハッシュ → ノードID列のエントリ索引バケット（`feature_hash` 昇順ソート済み）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexBucket {
    pub feature_hash: u64,
    pub df: u32,
    pub start: u32,
    pub len: u16,
}

/// コンパイル結果レポート。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileReport {
    pub format: String,
    pub nodes: usize,
    pub skipped_disambiguation: usize,
    pub edges: usize,
    pub categories: usize,
    pub index_buckets: usize,
    pub payload_bytes: u64,
}

/// 抽象化バイナリ `.loope`（`LOOPEB01`）のメモリ＋遅延シークDB。
///
/// 探索時は 64 バイト固定長ノード・8 バイトエッジ・ソート済み索引のみを扱い、
/// JSON/UTF-8 本文は `read_payload` 呼び出し時だけシーク読み込みする。
pub struct BinaryGraphDb {
    path: Option<PathBuf>,
    payload_base_offset: u64,
    nodes: Vec<BinaryNode>,
    edges: Vec<BinaryEdge>,
    buckets: Vec<IndexBucket>,
    postings: Vec<u32>,
    /// 動的 `inject` やインメモリ構築時のペイロード保持領域。
    inline_payloads: BTreeMap<u32, Vec<u8>>,
}

impl BinaryGraphDb {
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    pub fn node(&self, node_id: u32) -> Option<&BinaryNode> {
        self.nodes.get(node_id as usize)
    }

    pub fn edges_of(&self, node_id: u32) -> &[BinaryEdge] {
        let Some(node) = self.node(node_id) else {
            return &[];
        };
        let start = node.edge_start as usize;
        let end = start.saturating_add(usize::from(node.edge_len));
        self.edges.get(start..end).unwrap_or(&[])
    }

    /// 特徴ハッシュを O(log M) 二分探索で引く（全件 Top-K スキャンなし）。
    pub fn lookup_feature(&self, feature_hash: u64) -> Option<(u32, &[u32])> {
        let idx = self
            .buckets
            .binary_search_by_key(&feature_hash, |b| b.feature_hash)
            .ok()?;
        let bucket = self.buckets[idx];
        let start = bucket.start as usize;
        let end = start.saturating_add(usize::from(bucket.len));
        Some((bucket.df, self.postings.get(start..end).unwrap_or(&[])))
    }

    /// 実際に訪問・確定したノードの本文だけを遅延シークで読み出す。
    pub fn read_payload(&self, node_id: u32) -> io::Result<NodePayload> {
        if let Some(bytes) = self.inline_payloads.get(&node_id) {
            return serde_json::from_slice(bytes).map_err(io::Error::from);
        }
        let node = self.node(node_id).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("unknown node {node_id}"))
        })?;
        let path = self.path.as_ref().ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "no backing file for payload")
        })?;
        let mut file = File::open(path)?;
        file.seek(SeekFrom::Start(
            self.payload_base_offset + node.payload_offset,
        ))?;
        let mut buf = vec![0_u8; node.payload_len as usize];
        file.read_exact(&mut buf)?;
        serde_json::from_slice(&buf).map_err(io::Error::from)
    }

    /// `LOOPEB01` ファイルを開く（本文は読み込まず、軽量なバイナリ構造体群のみをロード）。
    pub fn open(path: &Path) -> io::Result<Self> {
        check_loope_extension(path)?;
        let mut file = File::open(path)?;
        let mut header = [0_u8; HEADER_SIZE];
        file.read_exact(&mut header)?;
        if &header[0..8] != BINARY_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid LOOPEB01 magic header",
            ));
        }
        let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
        if version != BINARY_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported LOOPEB01 version {version}"),
            ));
        }
        let node_count = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
        let edge_count = u64::from_le_bytes(header[16..24].try_into().unwrap()) as usize;
        let bucket_count = u32::from_le_bytes(header[24..28].try_into().unwrap()) as usize;
        let posting_count = u64::from_le_bytes(header[28..36].try_into().unwrap()) as usize;
        let nodes_offset = u64::from_le_bytes(header[36..44].try_into().unwrap());
        let edges_offset = u64::from_le_bytes(header[44..52].try_into().unwrap());
        let index_offset = u64::from_le_bytes(header[52..60].try_into().unwrap());
        let payload_offset_low = u32::from_le_bytes(header[60..64].try_into().unwrap());

        let mut nodes_raw = vec![0_u8; node_count * NODE_RECORD_SIZE];
        file.seek(SeekFrom::Start(nodes_offset))?;
        file.read_exact(&mut nodes_raw)?;
        let mut nodes = Vec::with_capacity(node_count);
        for chunk in nodes_raw.as_chunks::<NODE_RECORD_SIZE>().0 {
            nodes.push(decode_node(chunk));
        }
        drop(nodes_raw);

        let mut edges_raw = vec![0_u8; edge_count * EDGE_RECORD_SIZE];
        file.seek(SeekFrom::Start(edges_offset))?;
        file.read_exact(&mut edges_raw)?;
        let mut edges = Vec::with_capacity(edge_count);
        for chunk in edges_raw.as_chunks::<EDGE_RECORD_SIZE>().0 {
            edges.push(decode_edge(chunk));
        }
        drop(edges_raw);

        let mut buckets_raw = vec![0_u8; bucket_count * BUCKET_RECORD_SIZE];
        file.seek(SeekFrom::Start(index_offset))?;
        file.read_exact(&mut buckets_raw)?;
        let mut buckets = Vec::with_capacity(bucket_count);
        for chunk in buckets_raw.as_chunks::<BUCKET_RECORD_SIZE>().0 {
            buckets.push(decode_bucket(chunk));
        }
        drop(buckets_raw);

        let mut postings_raw = vec![0_u8; posting_count * 4];
        file.read_exact(&mut postings_raw)?;
        let mut postings = Vec::with_capacity(posting_count);
        for &chunk in postings_raw.as_chunks::<4>().0 {
            postings.push(u32::from_le_bytes(chunk));
        }
        drop(postings_raw);

        let payload_base_offset =
            index_offset + (bucket_count * BUCKET_RECORD_SIZE) as u64 + (posting_count * 4) as u64;
        if (payload_base_offset as u32) != payload_offset_low {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupted LOOPEB01 payload offset checksum",
            ));
        }

        Ok(Self {
            path: Some(path.to_path_buf()),
            payload_base_offset,
            nodes,
            edges,
            buckets,
            postings,
            inline_payloads: BTreeMap::new(),
        })
    }

    /// 既存 DB に新しいノードを動的注入（`INJECT`）し、指定ノード群と双方向関連エッジを張る。
    pub fn inject_node(
        &mut self,
        title: String,
        body: String,
        prompt: String,
        kind: NodeKind,
        link_targets: &[u32],
    ) -> io::Result<u32> {
        let new_id = self.nodes.len() as u32;
        let head_text = format!("{title} {prompt}");
        let features = extract_weighted_text_features(&head_text, &body);
        let combined = format!("{head_text} {body}");
        let energy_milli = estimate_structural_energy(&combined);
        let total_docs = (self.nodes.len() + 1) as f64;
        let mut weighted_features = Vec::new();
        for (hash, tf_weight) in &features {
            let df = self.lookup_feature(*hash).map_or(1, |(d, _)| d + 1);
            let idf = ((total_docs + 1.0) / (f64::from(df) + 1.0)).ln();
            weighted_features.push((*hash, *tf_weight * idf));
        }
        let signature = compute_simhash(&weighted_features);

        let payload = NodePayload {
            title,
            body,
            prompt,
        };
        let payload_bytes = serde_json::to_vec(&payload)?;
        let payload_len = payload_bytes.len() as u32;
        self.inline_payloads.insert(new_id, payload_bytes);

        let category = link_targets
            .first()
            .and_then(|&t| self.node(t))
            .map_or(0, |n| n.category);

        let edge_start = self.edges.len() as u32;
        let mut added_edges = 0_u8;
        for &target in link_targets {
            if (target as usize) < self.nodes.len() && added_edges < u8::MAX {
                self.edges.push(BinaryEdge {
                    target,
                    weight: 60_000,
                    kind: EdgeKind::Injected,
                });
                added_edges += 1;
            }
        }

        self.nodes.push(BinaryNode {
            external_id: fnv1a_bytes(format!("inject:{new_id}").as_bytes()),
            category,
            kind,
            edge_len: added_edges,
            energy_milli,
            signature,
            edge_start,
            payload_len,
            payload_offset: 0,
        });

        for &target in link_targets {
            self.inject_edge(target, new_id, 60_000);
        }
        self.index_injected_features(new_id, &weighted_features);

        Ok(new_id)
    }

    /// 既存ノード間に有向エッジを追加する。
    pub fn inject_edge(&mut self, from: u32, to: u32, weight: u16) -> bool {
        let (Some(src), Some(_)) = (self.node(from).copied(), self.node(to)) else {
            return false;
        };
        if from == to || src.edge_len == u8::MAX {
            return false;
        }
        let existing = self.edges_of(from).to_vec();
        if existing.iter().any(|e| e.target == to) {
            return false;
        }
        let new_start = self.edges.len() as u32;
        self.edges.extend_from_slice(&existing);
        self.edges.push(BinaryEdge {
            target: to,
            weight,
            kind: EdgeKind::Injected,
        });
        if let Some(node) = self.nodes.get_mut(from as usize) {
            node.edge_start = new_start;
            node.edge_len = (existing.len() + 1) as u8;
        }
        true
    }

    fn index_injected_features(&mut self, node_id: u32, weighted_features: &[(u64, f64)]) {
        let mut ranked = weighted_features.to_vec();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(64);

        let mut map: BTreeMap<u64, (u32, Vec<u32>)> = BTreeMap::new();
        for bucket in &self.buckets {
            let start = bucket.start as usize;
            let end = start + usize::from(bucket.len);
            let list = self.postings.get(start..end).unwrap_or(&[]).to_vec();
            map.insert(bucket.feature_hash, (bucket.df, list));
        }
        for (hash, _) in ranked {
            let entry = map.entry(hash).or_insert_with(|| (0, Vec::new()));
            entry.0 = entry.0.saturating_add(1);
            if !entry.1.contains(&node_id) && entry.1.len() < u16::MAX as usize {
                entry.1.push(node_id);
            }
        }
        let (buckets, postings) = flatten_index(map);
        self.buckets = buckets;
        self.postings = postings;
    }

    /// 現在の `BinaryGraphDb` を単一の `LOOPEB01` ファイルへアトミック保存する。
    pub fn save(&self, out_path: &Path) -> io::Result<()> {
        check_loope_extension(out_path)?;
        let temp_payload = make_temp_path(out_path, "savepayload");
        let mut payload_writer = BufWriter::with_capacity(256 * 1024, File::create(&temp_payload)?);
        let mut source_file = self.path.as_ref().map(File::open).transpose()?;

        let mut compact_edges = Vec::new();
        let mut updated_nodes = self.nodes.clone();
        let mut current_payload_offset = 0_u64;

        for (idx, node) in updated_nodes.iter_mut().enumerate() {
            let id = idx as u32;
            let start = node.edge_start as usize;
            let end = start + usize::from(node.edge_len);
            let slice = self.edges.get(start..end).unwrap_or(&[]);
            node.edge_start = compact_edges.len() as u32;
            node.edge_len = slice.len().min(u8::MAX as usize) as u8;
            compact_edges.extend_from_slice(&slice[..usize::from(node.edge_len)]);

            if let Some(bytes) = self.inline_payloads.get(&id) {
                payload_writer.write_all(bytes)?;
                node.payload_offset = current_payload_offset;
                node.payload_len = bytes.len() as u32;
                current_payload_offset += bytes.len() as u64;
            } else if let Some(file) = source_file.as_mut() {
                file.seek(SeekFrom::Start(
                    self.payload_base_offset + node.payload_offset,
                ))?;
                let mut buf = vec![0_u8; node.payload_len as usize];
                file.read_exact(&mut buf)?;
                payload_writer.write_all(&buf)?;
                node.payload_offset = current_payload_offset;
                current_payload_offset += buf.len() as u64;
            } else {
                payload_writer.write_all(b"{}")?;
                node.payload_offset = current_payload_offset;
                node.payload_len = 2;
                current_payload_offset += 2;
            }
        }
        payload_writer.flush()?;
        drop(payload_writer);

        let res = write_loopeb01_with_payload_file(
            out_path,
            &updated_nodes,
            &compact_edges,
            &self.buckets,
            &self.postings,
            &temp_payload,
        );
        let _ = fs::remove_file(&temp_payload);
        res
    }
}

/// ストリーミングコンパイル中の軽量ノードメタデータ（1ノード 32 バイト）。
#[derive(Clone, Copy)]
struct StagedNode {
    external_id: u64,
    kind: NodeKind,
    energy_milli: u16,
    feat_start: u32,
    feat_len: u8,
    entity_len: u8,
    payload_offset: u64,
    payload_len: u32,
}

/// ストリーミングステージャ（本文は即ディスクへ退避し、メモリには特徴ハッシュのみ保持）。
struct StreamStager {
    payload_path: PathBuf,
    payload_writer: BufWriter<File>,
    payload_offset: u64,
    nodes: Vec<StagedNode>,
    /// 各ノードの特徴ハッシュ列（先頭 `entity_len` 件はエンティティ/リンク、残りはテキスト特徴）。
    feat_hashes: Vec<u64>,
    /// 各特徴ハッシュに対応する TF・見出し重み（f32 で軽量保持）。
    feat_weights: Vec<f32>,
    /// 固定 16 MB の DF カウンタテーブル（数百万件でもメモリ膨張なし）。
    df_table: Vec<u32>,
    /// 会話ターンなど同一シーケンスの隣接リンク。
    sequence_links: Vec<(u32, u32)>,
    last_in_group: HashMap<String, u32>,
    max_kept_features: usize,
    skip_disambiguation: bool,
    skipped_disambiguation: usize,
}

impl StreamStager {
    fn new(out_path: &Path, options: CompileOptions) -> io::Result<Self> {
        let payload_path = make_temp_path(out_path, "payloads");
        let file = File::create(&payload_path)?;
        Ok(Self {
            payload_path,
            payload_writer: BufWriter::with_capacity(1024 * 1024, file),
            payload_offset: 0,
            nodes: Vec::new(),
            feat_hashes: Vec::new(),
            feat_weights: Vec::new(),
            df_table: vec![0_u32; DF_TABLE_SIZE],
            sequence_links: Vec::new(),
            last_in_group: HashMap::new(),
            max_kept_features: options.max_index_features_per_node.clamp(8, 128),
            skip_disambiguation: options.skip_disambiguation,
            skipped_disambiguation: 0,
        })
    }

    fn push_prepared(&mut self, prep: PreparedItem) -> io::Result<()> {
        let node_id = self.nodes.len() as u32;
        if let Some(group) = prep.sequence_group
            && let Some(prev) = self.last_in_group.insert(group, node_id)
        {
            self.sequence_links.push((prev, node_id));
        }

        let payload_offset = self.payload_offset;
        let payload_len = prep.payload_bytes.len() as u32;
        self.payload_writer.write_all(&prep.payload_bytes)?;
        self.payload_offset += u64::from(payload_len);

        let feat_start = self.feat_hashes.len() as u32;
        let entity_len = prep.entity_hashes.len().min(32);
        for &h in &prep.entity_hashes[..entity_len] {
            self.df_table[(h as usize) & DF_TABLE_MASK] =
                self.df_table[(h as usize) & DF_TABLE_MASK].saturating_add(1);
            self.feat_hashes.push(h);
            self.feat_weights.push(3.0);
        }

        let text_cap = self.max_kept_features.min(220 - entity_len);
        let text_len = prep.text_features.len().min(text_cap);
        for &(h, w) in &prep.text_features[..text_len] {
            self.df_table[(h as usize) & DF_TABLE_MASK] =
                self.df_table[(h as usize) & DF_TABLE_MASK].saturating_add(1);
            self.feat_hashes.push(h);
            self.feat_weights.push(w);
        }

        self.nodes.push(StagedNode {
            external_id: prep.external_id,
            kind: prep.kind,
            energy_milli: prep.energy_milli,
            feat_start,
            feat_len: (entity_len + text_len) as u8,
            entity_len: entity_len as u8,
            payload_offset,
            payload_len,
        });
        Ok(())
    }

    fn finish(mut self, out_path: &Path, options: CompileOptions) -> io::Result<CompileReport> {
        self.payload_writer.flush()?;
        drop(self.payload_writer);
        self.last_in_group.clear();
        self.last_in_group.shrink_to_fit();

        let n = self.nodes.len();
        if n == 0 {
            let _ = fs::remove_file(&self.payload_path);
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot compile empty source items",
            ));
        }

        let res = compile_staged_to_binary(
            &self.nodes,
            &self.feat_hashes,
            &self.feat_weights,
            &self.df_table,
            &self.sequence_links,
            &self.payload_path,
            self.payload_offset,
            self.skipped_disambiguation,
            out_path,
            options,
        );
        let _ = fs::remove_file(&self.payload_path);
        res
    }
}

struct PreparedItem {
    external_id: u64,
    kind: NodeKind,
    energy_milli: u16,
    entity_hashes: Vec<u64>,
    text_features: Vec<(u64, f32)>,
    payload_bytes: Vec<u8>,
    sequence_group: Option<String>,
}

fn prepare_source_item(item: SourceItem, max_text_features: usize) -> io::Result<PreparedItem> {
    let head = format!("{} {}", item.title, item.prompt);
    let mut text_feats = extract_weighted_text_features(&head, &item.body);
    // 見出し・高頻度語を先頭に残す（長い本文の末尾ノイズを切る）
    text_feats.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    text_feats.truncate(max_text_features);
    let text_features: Vec<(u64, f32)> =
        text_feats.into_iter().map(|(h, w)| (h, w as f32)).collect();

    let mut ents = BTreeSet::new();
    for key in &item.entity_keys {
        ents.insert(TAG_ENTITY ^ fnv1a_bytes(key.as_bytes()));
    }
    for key in &item.link_keys {
        ents.insert(TAG_LINK ^ fnv1a_bytes(key.as_bytes()));
    }
    let entity_hashes: Vec<u64> = ents.into_iter().collect();

    let combined = format!("{head} {}", item.body);
    let energy_milli = estimate_structural_energy(&combined);
    let payload = NodePayload {
        title: item.title,
        body: item.body,
        prompt: item.prompt,
    };
    let payload_bytes = serde_json::to_vec(&payload)?;

    Ok(PreparedItem {
        external_id: item.external_id,
        kind: item.kind,
        energy_milli,
        entity_hashes,
        text_features,
        payload_bytes,
        sequence_group: item.sequence_group,
    })
}

/// 複数の入力ファイル（`.jsqnl` / `LOOPEF01` / `loope-article-vectors-v1` / `loope-dialogues-v1`）を
/// 言語非依存・低メモリでストリーミング読み込みし、`LOOPEB01` を生成する。
pub fn compile_paths_to_binary(
    inputs: &[&Path],
    output_path: &Path,
    options: CompileOptions,
) -> io::Result<CompileReport> {
    check_loope_extension(output_path)?;
    let mut stager = StreamStager::new(output_path, options)?;
    for &path in inputs {
        stage_source_auto(path, options.max_records_per_source, &mut stager)?;
    }
    stager.finish(output_path, options)
}

/// 中間アイテム列をコンパイルして `LOOPEB01` バイナリを書き出す。
pub fn compile_items_to_binary(
    items: Vec<SourceItem>,
    output_path: &Path,
    options: CompileOptions,
) -> io::Result<CompileReport> {
    check_loope_extension(output_path)?;
    let mut stager = StreamStager::new(output_path, options)?;
    let max_feats = stager.max_kept_features;
    for item in items {
        if options.skip_disambiguation && is_disambiguation_article(&item.title, "", &item.body) {
            stager.skipped_disambiguation += 1;
            continue;
        }
        let prep = prepare_source_item(item, max_feats)?;
        stager.push_prepared(prep)?;
    }
    stager.finish(output_path, options)
}

#[allow(clippy::too_many_arguments)]
fn compile_staged_to_binary(
    staged: &[StagedNode],
    feat_hashes: &[u64],
    feat_weights: &[f32],
    df_table: &[u32],
    sequence_links: &[(u32, u32)],
    payload_path: &Path,
    payload_bytes: u64,
    skipped_disambiguation: usize,
    out_path: &Path,
    options: CompileOptions,
) -> io::Result<CompileReport> {
    let n = staged.len();
    let doc_count_f = n as f64;
    let max_text_df = ((doc_count_f) * 0.20).ceil().max(4.0) as u32;
    let max_postings = options.max_postings_per_feature.clamp(2, u16::MAX as usize);
    let max_edges = options.max_edges_per_node.clamp(1, u8::MAX as usize);
    let threads = thread::available_parallelism()
        .map(|p| p.get().clamp(1, 12))
        .unwrap_or(4);

    eprintln!("[loope-compile] Pass 2/5: building sorted feature index for {n} nodes...");

    // 1. 全特徴の (hash, inv_weight, node_id) をフラット配列で構築しソート（16バイト/件のまま見出し一致優先！）
    let mut pairs: Vec<(u64, u16, u32)> = Vec::with_capacity(feat_hashes.len());
    for (idx, node) in staged.iter().enumerate() {
        let id = idx as u32;
        let start = node.feat_start as usize;
        let ent_end = start + usize::from(node.entity_len);
        let all_end = start + usize::from(node.feat_len);

        for pos in start..ent_end {
            let h = feat_hashes[pos];
            let inv_w = quantize_inv_weight(feat_weights[pos]);
            pairs.push((h, inv_w, id));
        }
        for pos in ent_end..all_end {
            let h = feat_hashes[pos];
            let df = df_table[(h as usize) & DF_TABLE_MASK];
            if n > 20 && df > max_text_df {
                continue;
            }
            let inv_w = quantize_inv_weight(feat_weights[pos]);
            pairs.push((h, inv_w, id));
        }
    }
    pairs.sort_unstable();

    // 2. ソート済みトリプルから IndexBucket + postings を一括構築（重み上位・見出し一致を優先保持）
    let mut buckets: Vec<IndexBucket> = Vec::new();
    let mut postings: Vec<u32> = Vec::new();
    let mut i = 0;
    while i < pairs.len() {
        let h = pairs[i].0;
        let group_start = i;
        while i < pairs.len() && pairs[i].0 == h {
            i += 1;
        }
        let group_len = i - group_start;
        let is_entity = (h & 0xFFFF_FFFF_0000_0000) == (TAG_ENTITY & 0xFFFF_FFFF_0000_0000)
            || (h & 0xFFFF_FFFF_0000_0000) == (TAG_LINK & 0xFFFF_FFFF_0000_0000);
        if !is_entity && n > 20 && (group_len as u32) > max_text_df {
            continue;
        }
        let start = postings.len() as u32;
        let mut taken = 0_usize;
        for &(_, _, nid) in &pairs[group_start..i] {
            if taken >= max_postings {
                break;
            }
            if !postings[start as usize..].contains(&nid) {
                postings.push(nid);
                taken += 1;
            }
        }
        buckets.push(IndexBucket {
            feature_hash: h,
            df: group_len as u32,
            start,
            len: taken as u16,
        });
    }
    drop(pairs);

    // シーケンス隣接リンクのルックアップ表
    let mut seq_adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(a, b) in sequence_links {
        seq_adj.entry(a).or_default().push(b);
        seq_adj.entry(b).or_default().push(a);
    }

    eprintln!(
        "[loope-compile] Pass 3/5: constructing relation graph ({} index buckets, {threads} threads)...",
        buckets.len()
    );

    // 3. ノード単位で並列に関連エッジを構築し、その場で上位 max_edges 本に剪定（O(N) 省メモリ）
    let chunk_size = n.div_ceil(threads).max(1);
    let mut pruned_adj: Vec<Vec<(u32, u16, EdgeKind)>> = Vec::with_capacity(n);

    thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk_idx in 0..threads {
            let start_u = chunk_idx * chunk_size;
            if start_u >= n {
                break;
            }
            let end_u = (start_u + chunk_size).min(n);
            let buckets_ref = &buckets;
            let postings_ref = &postings;
            let seq_ref = &seq_adj;

            handles.push(scope.spawn(move || {
                let mut local_out = Vec::with_capacity(end_u - start_u);
                let mut scores: HashMap<u32, (f32, EdgeKind)> = HashMap::with_capacity(64);

                for (u, node) in staged[start_u..end_u].iter().enumerate() {
                    let u_id = (start_u + u) as u32;
                    scores.clear();

                    if let Some(seq_nbrs) = seq_ref.get(&u_id) {
                        for &v in seq_nbrs {
                            if v != u_id {
                                let entry =
                                    scores.entry(v).or_insert((0.0, EdgeKind::DialogueSequence));
                                entry.0 += 5.0;
                                entry.1 = EdgeKind::DialogueSequence;
                            }
                        }
                    }

                    let f_start = node.feat_start as usize;
                    let f_ent_end = f_start + usize::from(node.entity_len);
                    let f_end = f_start + usize::from(node.feat_len);

                    for (pos, &h) in feat_hashes[f_start..f_end].iter().enumerate() {
                        let Ok(b_idx) = buckets_ref.binary_search_by_key(&h, |b| b.feature_hash)
                        else {
                            continue;
                        };
                        let bucket = buckets_ref[b_idx];
                        if bucket.len < 2 {
                            continue;
                        }
                        let is_entity = (f_start + pos) < f_ent_end;
                        let p_start = bucket.start as usize;
                        let p_end = p_start + usize::from(bucket.len);
                        let edge_w = if is_entity {
                            4.0 / (f32::from(bucket.len)).sqrt()
                        } else {
                            let idf =
                                ((doc_count_f + 1.0) / (f64::from(bucket.df) + 1.0)).ln() as f32;
                            idf / (f32::from(bucket.len)).sqrt()
                        };
                        let kind = if is_entity {
                            EdgeKind::EntityLink
                        } else {
                            EdgeKind::FeatureProximity
                        };
                        for &v in &postings_ref[p_start..p_end] {
                            if v == u_id {
                                continue;
                            }
                            let entry = scores.entry(v).or_insert((0.0, kind));
                            entry.0 += edge_w;
                            if (kind as u8) < (entry.1 as u8) {
                                entry.1 = kind;
                            }
                        }
                    }

                    let mut list: Vec<(u32, f32, EdgeKind)> = scores
                        .iter()
                        .map(|(&target, &(w, k))| (target, w, k))
                        .collect();
                    list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    list.truncate(max_edges);
                    let max_w = list.first().map_or(1.0, |x| x.1.max(1e-6));
                    let normalized: Vec<(u32, u16, EdgeKind)> = list
                        .into_iter()
                        .map(|(target, w, kind)| {
                            let scaled = ((w / max_w).clamp(0.0, 1.0) * 65_535.0).round() as u16;
                            (target, scaled.max(1), kind)
                        })
                        .collect();
                    local_out.push(normalized);
                }
                local_out
            }));
        }

        for handle in handles {
            pruned_adj.extend(handle.join().expect("edge worker thread panicked"));
        }
    });
    drop(seq_adj);

    eprintln!("[loope-compile] Pass 4/5: category aggregation & locality ordering...");

    // 4. 非同期決定的ラベル伝播によるカテゴリ集約
    let mut labels: Vec<u32> = (0..n as u32).collect();
    let mut label_scores: HashMap<u32, u64> = HashMap::with_capacity(32);
    for _ in 0..4 {
        let mut changed = false;
        for u in 0..n {
            if pruned_adj[u].is_empty() {
                continue;
            }
            label_scores.clear();
            *label_scores.entry(labels[u]).or_default() += 16_384;
            for &(v, w, _) in &pruned_adj[u] {
                *label_scores.entry(labels[v as usize]).or_default() += u64::from(w);
            }
            if let Some((&best_label, _)) = label_scores
                .iter()
                .max_by(|(la, sa), (lb, sb)| sa.cmp(sb).then_with(|| lb.cmp(la)))
                && labels[u] != best_label
            {
                labels[u] = best_label;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut cat_remap = HashMap::<u32, u32>::new();
    let mut categories = vec![0_u32; n];
    for (u, &raw_label) in labels.iter().enumerate() {
        let next_id = cat_remap.len() as u32;
        let mapped = *cat_remap.entry(raw_label).or_insert(next_id);
        categories[u] = mapped;
    }
    let category_count = cat_remap.len();
    drop(cat_remap);
    drop(labels);

    // 5. Locality Ordering（関連が近いノード同士が物理的に隣接するよう貪欲近傍辿りで並べ替え）
    let mut cat_members: Vec<Vec<u32>> = vec![Vec::new(); category_count];
    for (u, &cat) in categories.iter().enumerate() {
        cat_members[cat as usize].push(u as u32);
    }
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);

    for members in &mut cat_members {
        members.sort_by(|&a, &b| {
            let deg_a: u64 = pruned_adj[a as usize].iter().map(|e| u64::from(e.1)).sum();
            let deg_b: u64 = pruned_adj[b as usize].iter().map(|e| u64::from(e.1)).sum();
            deg_b.cmp(&deg_a).then_with(|| a.cmp(&b))
        });
        for &seed in members.iter() {
            if visited[seed as usize] {
                continue;
            }
            let mut current = seed as usize;
            loop {
                visited[current] = true;
                order.push(current as u32);
                let next = pruned_adj[current]
                    .iter()
                    .find(|&&(target, _, _)| !visited[target as usize])
                    .map(|&(target, _, _)| target as usize);
                match next {
                    Some(n_idx) => current = n_idx,
                    None => break,
                }
            }
        }
    }
    drop(cat_members);
    drop(visited);

    let mut old_to_new = vec![0_u32; n];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        old_to_new[old_idx as usize] = new_idx as u32;
    }

    eprintln!(
        "[loope-compile] Pass 5/5: computing 256-bit binary signatures & writing LOOPEB01..."
    );

    // 6. 256-bit 抽象化バイナリ署名を並列計算（近傍平滑化込み）
    let mut signatures: Vec<[u64; 4]> = Vec::with_capacity(n);
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk_idx in 0..threads {
            let start_pos = chunk_idx * chunk_size;
            if start_pos >= n {
                break;
            }
            let end_pos = (start_pos + chunk_size).min(n);
            let order_slice = &order[start_pos..end_pos];
            let adj_ref = &pruned_adj;

            handles.push(scope.spawn(move || {
                let mut local_sigs = Vec::with_capacity(order_slice.len());
                let mut sig_map: HashMap<u64, f64> = HashMap::with_capacity(64);
                let mut sig_buf: Vec<(u64, f64)> = Vec::with_capacity(64);

                for &old_u in order_slice {
                    sig_map.clear();
                    let u = old_u as usize;
                    let node = staged[u];
                    let f_start = node.feat_start as usize;
                    let f_ent_end = f_start + usize::from(node.entity_len);
                    let f_end = f_start + usize::from(node.feat_len);

                    for pos in f_start..f_end {
                        let h = feat_hashes[pos];
                        let df = df_table[(h as usize) & DF_TABLE_MASK];
                        if pos >= f_ent_end && n > 20 && df > max_text_df {
                            continue;
                        }
                        let idf = ((doc_count_f + 1.0) / (f64::from(df) + 1.0)).ln().max(0.2);
                        *sig_map.entry(h).or_default() += f64::from(feat_weights[pos]) * idf;
                    }

                    for &(nbr_old, edge_w, _) in adj_ref[u].iter().take(4) {
                        let scale = 0.25 * (f64::from(edge_w) / 65_535.0);
                        let nbr = staged[nbr_old as usize];
                        let ns = nbr.feat_start as usize;
                        let ne = (ns + usize::from(nbr.feat_len)).min(ns + 8);
                        for pos in ns..ne {
                            let h = feat_hashes[pos];
                            let df = df_table[(h as usize) & DF_TABLE_MASK];
                            let idf = ((doc_count_f + 1.0) / (f64::from(df) + 1.0)).ln().max(0.2);
                            *sig_map.entry(h).or_default() +=
                                f64::from(feat_weights[pos]) * idf * scale;
                        }
                    }

                    sig_buf.clear();
                    sig_buf.extend(sig_map.iter().map(|(&h, &w)| (h, w)));
                    local_sigs.push(compute_simhash(&sig_buf));
                }
                local_sigs
            }));
        }
        for handle in handles {
            signatures.extend(handle.join().expect("simhash worker thread panicked"));
        }
    });

    // 7. 固定長ノード配列・エッジ配列を構築（ペイロードはオフセット参照のみで一括ストリームコピー！）
    let mut nodes = Vec::with_capacity(n);
    let mut flat_edges = Vec::new();
    for (new_idx, &old_u) in order.iter().enumerate() {
        let u = old_u as usize;
        let st = staged[u];
        let edge_start = flat_edges.len() as u32;
        for &(nbr_old, weight, kind) in &pruned_adj[u] {
            flat_edges.push(BinaryEdge {
                target: old_to_new[nbr_old as usize],
                weight,
                kind,
            });
        }
        let edge_len = pruned_adj[u].len().min(u8::MAX as usize) as u8;
        nodes.push(BinaryNode {
            external_id: st.external_id,
            category: categories[u],
            kind: st.kind,
            edge_len,
            energy_milli: st.energy_milli,
            signature: signatures[new_idx],
            edge_start,
            payload_len: st.payload_len,
            payload_offset: st.payload_offset,
        });
    }
    drop(pruned_adj);
    drop(signatures);

    // 8. ポスティングを新 NodeId（近接順序）へインプレース変換
    for posting in &mut postings {
        *posting = old_to_new[*posting as usize];
    }
    for bucket in &buckets {
        let s = bucket.start as usize;
        let e = s + usize::from(bucket.len);
        postings[s..e].sort_unstable();
    }

    write_loopeb01_with_payload_file(
        out_path,
        &nodes,
        &flat_edges,
        &buckets,
        &postings,
        payload_path,
    )?;

    Ok(CompileReport {
        format: "LOOPEB01".to_string(),
        nodes: nodes.len(),
        skipped_disambiguation,
        edges: flat_edges.len(),
        categories: category_count,
        index_buckets: buckets.len(),
        payload_bytes,
    })
}

fn quantize_inv_weight(weight: f32) -> u16 {
    let clamped = if weight.is_finite() {
        weight.clamp(0.0, 20.0)
    } else {
        0.0
    };
    let q = ((clamped / 20.0) * f32::from(u16::MAX)).round() as u16;
    u16::MAX.saturating_sub(q)
}

/// 256-bit 抽象化バイナリ署名同士のハミング類似度（0.0..=1.0、4回の XOR + POPCNT）。
pub fn hamming_similarity(a: &[u64; 4], b: &[u64; 4]) -> f32 {
    let diff: u32 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x ^ y).count_ones())
        .sum();
    1.0 - (diff as f32 / 256.0)
}

fn extract_weighted_text_features(head: &str, body: &str) -> Vec<(u64, f64)> {
    let mut weights = BTreeMap::<u64, f64>::new();
    for (hash, tf) in extract_text_features(head) {
        let is_whole_term = (hash & 0xFFFF_FFFF_0000_0000) == (TAG_TERM & 0xFFFF_FFFF_0000_0000);
        let boost = if is_whole_term { 5.0 } else { 2.5 };
        let w = (1.0 + (tf as f64).ln()) * boost;
        *weights.entry(hash).or_default() += w;
    }
    for (hash, tf) in extract_text_features(body) {
        let w = 1.0 + (tf as f64).ln();
        *weights.entry(hash).or_default() += w;
    }
    weights.into_iter().collect()
}

/// 任意の UTF-8 テキストから言語非依存の特徴ハッシュと出現回数を取り出す。
pub fn extract_text_features(text: &str) -> Vec<(u64, usize)> {
    let mut counts = BTreeMap::<u64, usize>::new();
    let mut run: Vec<char> = Vec::new();

    let flush_run = |run: &mut Vec<char>, counts: &mut BTreeMap<u64, usize>| {
        if run.is_empty() {
            return;
        }
        let len = run.len();
        if len >= 2 {
            let s: String = run.iter().collect();
            let h = TAG_TERM ^ fnv1a_bytes(s.as_bytes());
            *counts.entry(h).or_default() += 1;
        }
        let has_non_ascii = run.iter().any(|c| !c.is_ascii());
        if has_non_ascii || len >= 4 {
            for win in run.windows(2) {
                let s: String = win.iter().collect();
                let h = TAG_SHINGLE ^ fnv1a_bytes(s.as_bytes());
                *counts.entry(h).or_default() += 1;
            }
            for win in run.windows(3) {
                let s: String = win.iter().collect();
                let h = TAG_SHINGLE ^ fnv1a_bytes(s.as_bytes()) ^ 0x9E37_79B9_7F4A_7C15;
                *counts.entry(h).or_default() += 1;
            }
        }
        run.clear();
    };

    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                run.push(lower);
            }
        } else {
            flush_run(&mut run, &mut counts);
        }
    }
    flush_run(&mut run, &mut counts);

    counts.into_iter().collect()
}

/// 重み付き特徴群から 256-bit 抽象化バイナリ署名（SimHash `[u64; 4]`）を算出する。
pub fn compute_simhash(weighted_features: &[(u64, f64)]) -> [u64; 4] {
    let mut acc = [0.0_f64; 256];
    for &(hash, weight) in weighted_features {
        if !weight.is_finite() || weight == 0.0 {
            continue;
        }
        let w0 = splitmix64(hash);
        let w1 = splitmix64(w0);
        let w2 = splitmix64(w1);
        let w3 = splitmix64(w2);
        let words = [w0, w1, w2, w3];
        for (word_idx, &word) in words.iter().enumerate() {
            let base = word_idx * 64;
            for bit in 0..64 {
                if (word >> bit) & 1 == 1 {
                    acc[base + bit] += weight;
                } else {
                    acc[base + bit] -= weight;
                }
            }
        }
    }
    let mut sig = [0_u64; 4];
    for (word_idx, slot) in sig.iter_mut().enumerate() {
        let base = word_idx * 64;
        let mut word = 0_u64;
        for bit in 0..64 {
            if acc[base + bit] >= 0.0 {
                word |= 1_u64 << bit;
            }
        }
        *slot = word;
    }
    sig
}

/// 言語固有語を一切使わず、記号・疑問/感嘆・文字密度から 0..=10_000 の表現強度を推定する。
pub fn estimate_structural_energy(text: &str) -> u16 {
    let mut score: i32 = 2_500;
    let exclamations = text.matches(['!', '！']).count() as i32;
    let questions = text.matches(['?', '？']).count() as i32;
    let waves = text.matches(['~', '～', '〜', '♪']).count() as i32;
    score += exclamations * 2_800 + waves * 1_200 + questions * 400;
    let chars = text.chars().count();
    if chars > 180 {
        score -= 800;
    }
    score.clamp(0, 10_000) as u16
}

fn stage_source_auto(
    path: &Path,
    limit: Option<usize>,
    stager: &mut StreamStager,
) -> io::Result<()> {
    let mut file = File::open(path)?;
    let mut probe = [0_u8; 8];
    let n = file.read(&mut probe)?;
    if n == 8 && &probe == LOOPEF01_MAGIC {
        return stage_loopef01(path, limit, stager);
    }
    if path.extension().and_then(|e| e.to_str()) == Some("jsqnl") {
        return stage_jsqnl_parallel(path, limit, stager);
    }
    let bytes = fs::read(path)?;
    let root: Value = serde_json::from_slice(&bytes)?;
    let max_feats = stager.max_kept_features;
    let mut items = Vec::new();
    match root.get("format").and_then(Value::as_str) {
        Some("loope-article-vectors-v1") => read_article_json(&root, limit, &mut items)?,
        Some("loope-dialogues-v1") => read_dialogue_json(&root, limit, &mut items)?,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported source format in {}: {other:?}", path.display()),
            ));
        }
    }
    for item in items {
        if stager.skip_disambiguation && is_disambiguation_article(&item.title, "", &item.body) {
            stager.skipped_disambiguation += 1;
            continue;
        }
        stager.push_prepared(prepare_source_item(item, max_feats)?)?;
    }
    Ok(())
}

/// 型付きデシリアライズにより、`jawiki.jsqnl` の巨大な不要フィールド（infoboxes/sections/tables等）を
/// ヒープ確保なしでスキップしながら高速パースする構造体。
#[derive(Deserialize)]
struct FastJsqnlRow {
    archive_row: Option<u64>,
    id: Option<Value>,
    name: Option<String>,
    description: Option<String>,
    #[serde(rename = "abstract")]
    summary: Option<String>,
    main_entity: Option<EntityRef>,
    additional_entities: Option<Vec<EntityRef>>,
    payload: Option<DialoguePayloadRef>,
}

#[derive(Deserialize)]
struct EntityRef {
    identifier: Option<String>,
}

#[derive(Deserialize)]
struct DialoguePayloadRef {
    chosen: Option<String>,
}

/// `.jsqnl` ファイルをバッチ並列パース＋逐次ステージング（39 GB の `jawiki.jsqnl` でも低メモリ・高速）。
fn stage_jsqnl_parallel(
    path: &Path,
    limit: Option<usize>,
    stager: &mut StreamStager,
) -> io::Result<()> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);
    let max_feats = stager.max_kept_features;
    let skip_disambig = stager.skip_disambiguation;
    let threads = thread::available_parallelism()
        .map(|p| p.get().clamp(1, 12))
        .unwrap_or(4);
    const BATCH_LINES: usize = 4096;

    let mut staged_count = 0_usize;
    let mut line_buf = String::new();
    let mut batch: Vec<(u64, String)> = Vec::with_capacity(BATCH_LINES);
    let mut line_no = 0_u64;

    loop {
        batch.clear();
        while batch.len() < BATCH_LINES {
            if let Some(max) = limit
                && staged_count + batch.len() >= max
            {
                break;
            }
            line_buf.clear();
            let read_bytes = reader.read_line(&mut line_buf)?;
            if read_bytes == 0 {
                break;
            }
            let trimmed = line_buf.trim();
            if trimmed.is_empty() || trimmed.starts_with("--") || !trimmed.starts_with('{') {
                continue;
            }
            line_no += 1;
            batch.push((line_no, trimmed.to_string()));
        }
        if batch.is_empty() {
            break;
        }

        let chunk_size = batch.len().div_ceil(threads).max(1);
        let mut prepared_batch: Vec<PreparedItem> = Vec::with_capacity(batch.len());
        let mut batch_skipped = 0_usize;

        thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in batch.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    let mut local_skipped = 0_usize;
                    for (seq_id, line) in chunk {
                        let Ok(row) = serde_json::from_str::<FastJsqnlRow>(line) else {
                            continue;
                        };
                        if skip_disambig && is_disambiguation_fast_row(&row) {
                            local_skipped += 1;
                            continue;
                        }
                        if let Some(item) = fast_row_to_article(&row, *seq_id) {
                            if let Ok(prep) = prepare_source_item(item, max_feats) {
                                local.push(prep);
                            }
                            continue;
                        }
                        if let Some(payload) = row.payload
                            && let Some(chosen) = payload.chosen
                        {
                            let id_str = row
                                .id
                                .as_ref()
                                .and_then(Value::as_str)
                                .unwrap_or("jsqnl-dialogue");
                            let mut turns = Vec::new();
                            extract_human_assistant_turns(id_str, &chosen, &mut turns);
                            for item in turns {
                                if let Ok(prep) = prepare_source_item(item, max_feats) {
                                    local.push(prep);
                                }
                            }
                        }
                    }
                    (local, local_skipped)
                }));
            }
            for handle in handles {
                let (local, skipped) = handle.join().expect("jsqnl parse worker panicked");
                prepared_batch.extend(local);
                batch_skipped += skipped;
            }
        });
        stager.skipped_disambiguation += batch_skipped;

        for prep in prepared_batch {
            if let Some(max) = limit
                && staged_count >= max
            {
                break;
            }
            stager.push_prepared(prep)?;
            staged_count += 1;
            if staged_count.is_multiple_of(100_000) {
                eprintln!(
                    "[loope-compile] Pass 1/5: staged {} records from {}...",
                    staged_count,
                    path.display()
                );
            }
        }

        if let Some(max) = limit
            && staged_count >= max
        {
            break;
        }
    }

    eprintln!(
        "[loope-compile] Pass 1/5 done: staged {} records (skipped {} disambiguation) from {}",
        staged_count,
        stager.skipped_disambiguation,
        path.display()
    );
    Ok(())
}

/// Wikimedia 系の曖昧さ回避ページを多言語共通で判定して除外する。
pub fn is_disambiguation_article(name: &str, desc: &str, summary: &str) -> bool {
    let lower_name = name.to_lowercase();
    let lower_desc = desc.to_lowercase();
    let lower_summary = summary.to_lowercase();

    if name.contains("(曖昧さ回避)")
        || name.contains("（曖昧さ回避）")
        || lower_name.contains("(disambiguation)")
    {
        return true;
    }
    if desc.contains("曖昧さ回避")
        || lower_desc.contains("disambiguation")
        || lower_desc.contains("topics referred to by the same term")
        || lower_desc.contains("begriffsklärungsseite")
        || lower_desc.contains("page d'homonymie")
        || desc.contains("消歧义")
        || desc.contains("동음이의어")
    {
        return true;
    }
    if summary.contains("曖昧さ回避")
        || lower_summary.ends_with("may refer to:")
        || lower_summary.contains("may also refer to:")
    {
        return true;
    }
    false
}

fn is_disambiguation_fast_row(row: &FastJsqnlRow) -> bool {
    is_disambiguation_article(
        row.name.as_deref().unwrap_or(""),
        row.description.as_deref().unwrap_or(""),
        row.summary.as_deref().unwrap_or(""),
    )
}

fn fast_row_to_article(row: &FastJsqnlRow, fallback_id: u64) -> Option<SourceItem> {
    let name = row.name.as_deref().unwrap_or("").trim();
    let desc = row.description.as_deref().unwrap_or("").trim();
    let summary = row.summary.as_deref().unwrap_or("").trim();
    if name.is_empty() && summary.is_empty() {
        return None;
    }
    let body = match (desc.is_empty(), summary.is_empty()) {
        (false, false) => format!("{desc} — {summary}"),
        (false, true) => desc.to_string(),
        (true, false) => summary.to_string(),
        (true, true) => name.to_string(),
    };
    let mut entity_keys = Vec::new();
    if let Some(me) = &row.main_entity
        && let Some(id) = &me.identifier
        && !id.is_empty()
    {
        entity_keys.push(id.clone());
    }
    if let Some(add) = &row.additional_entities {
        for ent in add.iter().take(16) {
            if let Some(id) = &ent.identifier
                && !id.is_empty()
            {
                entity_keys.push(id.clone());
            }
        }
    }
    let mut link_keys = Vec::new();
    if !name.is_empty() {
        link_keys.push(name.to_string());
    }
    Some(SourceItem {
        external_id: row.archive_row.unwrap_or(fallback_id),
        kind: NodeKind::Concept,
        title: name.to_string(),
        body,
        prompt: String::new(),
        entity_keys,
        link_keys,
        sequence_group: None,
    })
}

fn stage_loopef01(path: &Path, limit: Option<usize>, stager: &mut StreamStager) -> io::Result<()> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut magic = [0_u8; 8];
    reader.read_exact(&mut magic)?;
    if &magic != LOOPEF01_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected LOOPEF01 header",
        ));
    }

    let max_feats = stager.max_kept_features;
    let mut count = 0_usize;
    let mut rec_hdr = [0_u8; 5];
    let mut skip_vec = [0_u8; 1024];

    loop {
        if let Some(max) = limit
            && count >= max
        {
            break;
        }
        match reader.read_exact(&mut rec_hdr) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(err) => return Err(err),
        }
        let json_len = u32::from_le_bytes(rec_hdr[0..4].try_into().unwrap()) as usize;
        if json_len == 0 || json_len > 16 * 1024 * 1024 {
            break;
        }
        if reader.read_exact(&mut skip_vec).is_err() {
            break;
        }
        let mut json_buf = vec![0_u8; json_len];
        if reader.read_exact(&mut json_buf).is_err() {
            break;
        }
        let Ok(val) = serde_json::from_slice::<Value>(&json_buf) else {
            break;
        };
        if let Some(item) = parse_article_value(&val, count as u64) {
            if stager.skip_disambiguation && is_disambiguation_article(&item.title, "", &item.body)
            {
                stager.skipped_disambiguation += 1;
                continue;
            }
            stager.push_prepared(prepare_source_item(item, max_feats)?)?;
            count += 1;
            if count.is_multiple_of(100_000) {
                eprintln!("[loope-compile] staged {count} LOOPEF01 records...");
            }
        }
    }
    Ok(())
}

fn read_article_json(
    root: &Value,
    limit: Option<usize>,
    out: &mut Vec<SourceItem>,
) -> io::Result<()> {
    let Some(records) = root.get("records").and_then(Value::as_array) else {
        return Ok(());
    };
    let mut count = 0_usize;
    for entry in records {
        if let Some(max) = limit
            && count >= max
        {
            break;
        }
        let Some(pair) = entry.as_array() else {
            continue;
        };
        if pair.len() != 2 {
            continue;
        }
        let id = pair[0].as_u64().unwrap_or(count as u64);
        if let Some(item) = parse_article_value(&pair[1], id) {
            out.push(item);
            count += 1;
        }
    }
    Ok(())
}

fn read_dialogue_json(
    root: &Value,
    limit: Option<usize>,
    out: &mut Vec<SourceItem>,
) -> io::Result<()> {
    let Some(records) = root.get("records").and_then(Value::as_array) else {
        return Ok(());
    };
    let mut count = 0_usize;
    for entry in records {
        if let Some(max) = limit
            && count >= max
        {
            break;
        }
        let Some(pair) = entry.as_array() else {
            continue;
        };
        if pair.len() != 2 {
            continue;
        }
        let id_str = pair[0].as_str().unwrap_or("dlg");
        let Some(messages) = pair[1]
            .get("data")
            .and_then(|d| d.get("messages"))
            .and_then(Value::as_array)
        else {
            continue;
        };
        for (turn_idx, win) in messages.windows(2).enumerate() {
            if let Some(max) = limit
                && count >= max
            {
                break;
            }
            let r0 = win[0].get("role").and_then(Value::as_str).unwrap_or("");
            let r1 = win[1].get("role").and_then(Value::as_str).unwrap_or("");
            if r0 != "user" || r1 != "assistant" {
                continue;
            }
            let prompt = win[0]
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let response = win[1]
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if prompt.is_empty() || response.is_empty() {
                continue;
            }
            out.push(SourceItem {
                external_id: fnv1a_bytes(format!("{id_str}:{turn_idx}").as_bytes()),
                kind: NodeKind::Dialogue,
                title: truncate_chars(prompt, 80),
                body: response.to_string(),
                prompt: prompt.to_string(),
                entity_keys: Vec::new(),
                link_keys: Vec::new(),
                sequence_group: Some(id_str.to_string()),
            });
            count += 1;
            if turn_idx >= 3 {
                break;
            }
        }
    }
    Ok(())
}

fn extract_human_assistant_turns(id_str: &str, chosen: &str, out: &mut Vec<SourceItem>) {
    let mut added = 0_usize;
    let mut current_prompt = String::new();
    for block in chosen.split("\n\n") {
        let trimmed = block.trim();
        if let Some(rest) = trimmed.strip_prefix("Human:") {
            current_prompt = rest.trim().to_string();
        } else if let Some(rest) = trimmed.strip_prefix("Assistant:") {
            let reply = rest.trim();
            if !current_prompt.is_empty() && !reply.is_empty() {
                out.push(SourceItem {
                    external_id: fnv1a_bytes(format!("{id_str}:{added}").as_bytes()),
                    kind: NodeKind::Dialogue,
                    title: truncate_chars(&current_prompt, 80),
                    body: reply.to_string(),
                    prompt: current_prompt.clone(),
                    entity_keys: Vec::new(),
                    link_keys: Vec::new(),
                    sequence_group: Some(id_str.to_string()),
                });
                added += 1;
                current_prompt.clear();
            }
        }
    }
}

fn parse_article_value(val: &Value, fallback_id: u64) -> Option<SourceItem> {
    let data = val.get("data").unwrap_or(val);
    let name = data
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let desc = data
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let summary = data
        .get("abstract")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if name.is_empty() && summary.is_empty() {
        return None;
    }
    let body = match (desc.is_empty(), summary.is_empty()) {
        (false, false) => format!("{desc} — {summary}"),
        (false, true) => desc.to_string(),
        (true, false) => summary.to_string(),
        (true, true) => name.to_string(),
    };
    let mut entity_keys = Vec::new();
    if let Some(rel) = val.get("relations") {
        collect_entity_identifiers(rel.get("main_entity"), &mut entity_keys);
        collect_entity_identifiers(rel.get("additional_entities"), &mut entity_keys);
    }
    let id = val.get("id").and_then(Value::as_u64).unwrap_or(fallback_id);

    Some(SourceItem {
        external_id: id,
        kind: NodeKind::Concept,
        title: name.to_string(),
        body,
        prompt: String::new(),
        entity_keys,
        link_keys: Vec::new(),
        sequence_group: None,
    })
}

fn collect_entity_identifiers(val: Option<&Value>, out: &mut Vec<String>) {
    let Some(v) = val else {
        return;
    };
    match v {
        Value::Object(map) => {
            if let Some(id) = map.get("identifier").and_then(Value::as_str)
                && !id.is_empty()
            {
                out.push(id.to_string());
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_entity_identifiers(Some(item), out);
            }
        }
        _ => {}
    }
}

fn flatten_index(map: BTreeMap<u64, (u32, Vec<u32>)>) -> (Vec<IndexBucket>, Vec<u32>) {
    let mut buckets = Vec::with_capacity(map.len());
    let mut postings = Vec::new();
    for (feature_hash, (df, list)) in map {
        let start = postings.len() as u32;
        let len = list.len().min(u16::MAX as usize) as u16;
        postings.extend_from_slice(&list[..usize::from(len)]);
        buckets.push(IndexBucket {
            feature_hash,
            df,
            start,
            len,
        });
    }
    (buckets, postings)
}

fn make_temp_path(out_path: &Path, tag: &str) -> PathBuf {
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
    let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    out_path.with_extension(format!("loope.{tag}.{}.{serial}.tmp", std::process::id()))
}

fn write_loopeb01_with_payload_file(
    out_path: &Path,
    nodes: &[BinaryNode],
    edges: &[BinaryEdge],
    buckets: &[IndexBucket],
    postings: &[u32],
    payload_file_path: &Path,
) -> io::Result<()> {
    let nodes_offset = HEADER_SIZE as u64;
    let edges_offset = nodes_offset + (nodes.len() * NODE_RECORD_SIZE) as u64;
    let index_offset = edges_offset + (edges.len() * EDGE_RECORD_SIZE) as u64;
    let payload_offset =
        index_offset + (buckets.len() * BUCKET_RECORD_SIZE) as u64 + (postings.len() * 4) as u64;

    let mut header = [0_u8; HEADER_SIZE];
    header[0..8].copy_from_slice(BINARY_MAGIC);
    header[8..12].copy_from_slice(&BINARY_VERSION.to_le_bytes());
    header[12..16].copy_from_slice(&(nodes.len() as u32).to_le_bytes());
    header[16..24].copy_from_slice(&(edges.len() as u64).to_le_bytes());
    header[24..28].copy_from_slice(&(buckets.len() as u32).to_le_bytes());
    header[28..36].copy_from_slice(&(postings.len() as u64).to_le_bytes());
    header[36..44].copy_from_slice(&nodes_offset.to_le_bytes());
    header[44..52].copy_from_slice(&edges_offset.to_le_bytes());
    header[52..60].copy_from_slice(&index_offset.to_le_bytes());
    header[60..64].copy_from_slice(&(payload_offset as u32).to_le_bytes());

    let temp = make_temp_path(out_path, "out");
    let mut file = File::create_new(&temp)?;

    let write_res = (|| -> io::Result<()> {
        let mut writer = BufWriter::with_capacity(1024 * 1024, &mut file);
        writer.write_all(&header)?;
        for node in nodes {
            writer.write_all(&encode_node(node))?;
        }
        for edge in edges {
            writer.write_all(&encode_edge(edge))?;
        }
        for bucket in buckets {
            writer.write_all(&encode_bucket(bucket))?;
        }
        for &posting in postings {
            writer.write_all(&posting.to_le_bytes())?;
        }
        let mut payload_reader =
            BufReader::with_capacity(1024 * 1024, File::open(payload_file_path)?);
        io::copy(&mut payload_reader, &mut writer)?;
        writer.flush()?;
        Ok(())
    })();

    let sync_res = write_res.and_then(|()| file.sync_all());
    drop(file);
    let final_res = sync_res.and_then(|()| fs::rename(&temp, out_path));
    if final_res.is_err() {
        let _ = fs::remove_file(temp);
    }
    final_res
}

fn encode_node(node: &BinaryNode) -> [u8; NODE_RECORD_SIZE] {
    let mut out = [0_u8; NODE_RECORD_SIZE];
    out[0..8].copy_from_slice(&node.external_id.to_le_bytes());
    out[8..12].copy_from_slice(&node.category.to_le_bytes());
    out[12] = node.kind as u8;
    out[13] = node.edge_len;
    out[14..16].copy_from_slice(&node.energy_milli.to_le_bytes());
    for (i, &w) in node.signature.iter().enumerate() {
        let base = 16 + i * 8;
        out[base..base + 8].copy_from_slice(&w.to_le_bytes());
    }
    out[48..52].copy_from_slice(&node.edge_start.to_le_bytes());
    out[52..56].copy_from_slice(&node.payload_len.to_le_bytes());
    out[56..64].copy_from_slice(&node.payload_offset.to_le_bytes());
    out
}

fn decode_node(raw: &[u8]) -> BinaryNode {
    let mut signature = [0_u64; 4];
    for (i, slot) in signature.iter_mut().enumerate() {
        let base = 16 + i * 8;
        *slot = u64::from_le_bytes(raw[base..base + 8].try_into().unwrap());
    }
    BinaryNode {
        external_id: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
        category: u32::from_le_bytes(raw[8..12].try_into().unwrap()),
        kind: NodeKind::from_u8(raw[12]),
        edge_len: raw[13],
        energy_milli: u16::from_le_bytes(raw[14..16].try_into().unwrap()),
        signature,
        edge_start: u32::from_le_bytes(raw[48..52].try_into().unwrap()),
        payload_len: u32::from_le_bytes(raw[52..56].try_into().unwrap()),
        payload_offset: u64::from_le_bytes(raw[56..64].try_into().unwrap()),
    }
}

fn encode_edge(edge: &BinaryEdge) -> [u8; EDGE_RECORD_SIZE] {
    let mut out = [0_u8; EDGE_RECORD_SIZE];
    out[0..4].copy_from_slice(&edge.target.to_le_bytes());
    out[4..6].copy_from_slice(&edge.weight.to_le_bytes());
    out[6] = edge.kind as u8;
    out[7] = 0;
    out
}

fn decode_edge(raw: &[u8]) -> BinaryEdge {
    BinaryEdge {
        target: u32::from_le_bytes(raw[0..4].try_into().unwrap()),
        weight: u16::from_le_bytes(raw[4..6].try_into().unwrap()),
        kind: EdgeKind::from_u8(raw[6]),
    }
}

fn encode_bucket(bucket: &IndexBucket) -> [u8; BUCKET_RECORD_SIZE] {
    let mut out = [0_u8; BUCKET_RECORD_SIZE];
    out[0..8].copy_from_slice(&bucket.feature_hash.to_le_bytes());
    out[8..12].copy_from_slice(&bucket.df.to_le_bytes());
    out[12..16].copy_from_slice(&bucket.start.to_le_bytes());
    out[16..18].copy_from_slice(&bucket.len.to_le_bytes());
    out[18..20].copy_from_slice(&0_u16.to_le_bytes());
    out
}

fn decode_bucket(raw: &[u8]) -> IndexBucket {
    IndexBucket {
        feature_hash: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
        df: u32::from_le_bytes(raw[8..12].try_into().unwrap()),
        start: u32::from_le_bytes(raw[12..16].try_into().unwrap()),
        len: u16::from_le_bytes(raw[16..18].try_into().unwrap()),
    }
}

fn check_loope_extension(path: &Path) -> io::Result<()> {
    if path.extension().and_then(|e| e.to_str()) == Some(LOOPE_EXTENSION) {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        "expected a .loope output file",
    ))
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325_u64, |state, &byte| {
        (state ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in text.chars().enumerate() {
        if idx >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}
