//! 次世代 LoopE バイナリ形式 `LOOPEB04` の定義・コーデック・ライター。
//!
//! `LOOPEB03` に対する主な拡張:
//! 1. 自己記述 192B ヘッダ（`feature_flags`, `extractor_version`, `build_fingerprint`）
//! 2. Key / Value 隣接配置ベクトル（`[K(D*4) | V(D*4)]` で 1 シーク同時読み出し）
//! 3. フィールド種別＋BM25 重み付き統合ポスティング（6B: `node_id: u32` + `meta: u16`、1 特徴 = 1 バケット）
//! 4. 学習時事前計算 DI（反対語軸）セクション（推論時ペイロードシーク＆UniDic 不要化）
//! 5. `title`/`prompt` 重複排除バイナリペイロード（JSON パース不要）

use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

use crate::compiler::{
    BinaryCategory, BinaryEdge, BinaryNode, CrossLink, IndexBucket, NodePayload,
};

pub const BINARY_MAGIC_V4: &[u8; 8] = b"LOOPEB04";
pub const BINARY_VERSION_V4: u32 = 4;
pub const HEADER_SIZE_V4: usize = 192;
pub const WEIGHTED_POSTING_SIZE: usize = 6;
pub const DI_ENTRY_SIZE: usize = 5;
pub const EXTRACTOR_VERSION_V4: u32 = 1;

// `feature_flags` ビットマスク
pub const FLAG_HEAD_SPLIT: u64 = 1 << 0;
pub const FLAG_STEM_V1: u64 = 1 << 1;
pub const FLAG_SYN_EXPAND: u64 = 1 << 2;
pub const FLAG_QKV_DUAL_VEC: u64 = 1 << 3;
pub const FLAG_WEIGHTED_POSTING: u64 = 1 << 4;
pub const FLAG_EMBEDDED_DI: u64 = 1 << 5;
pub const FLAG_COMPACT_PAYLOAD: u64 = 1 << 6;
pub const FLAG_LEXICON_ENTRY: u64 = 1 << 7;
pub const FLAG_SEMANTIC_COORD: u64 = 1 << 8;

/// 重み付き統合ポスティングのフィールド種別（2 bit）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum PostingField {
    Head = 0,
    HeadSyn = 1,
    Body = 2,
    Entity = 3,
}

impl PostingField {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v & 0x3 {
            0 => Self::Head,
            1 => Self::HeadSyn,
            2 => Self::Body,
            _ => Self::Entity,
        }
    }
}

/// 6 バイトの重み付き・フィールド付きポスティング。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightedPosting {
    pub node_id: u32,
    pub field: PostingField,
    /// 14 bit 量子化 BM25 重み（0..=16383 -> 0.0..=4.0）。
    pub weight_q: u16,
}

impl WeightedPosting {
    #[inline]
    pub fn from_weight(node_id: u32, field: PostingField, weight: f64) -> Self {
        let clamped = if weight.is_finite() {
            weight.clamp(0.0, 4.0)
        } else {
            0.0
        };
        let q = ((clamped / 4.0) * 16_383.0).round() as u16;
        Self {
            node_id,
            field,
            weight_q: q.clamp(1, 16_383),
        }
    }

    #[inline]
    pub fn weight_f64(self) -> f64 {
        (f64::from(self.weight_q & 0x3FFF) / 16_383.0) * 4.0
    }

    #[inline]
    pub fn encode(self) -> [u8; WEIGHTED_POSTING_SIZE] {
        let mut out = [0_u8; WEIGHTED_POSTING_SIZE];
        let meta = ((self.field as u16) << 14) | (self.weight_q & 0x3FFF);
        out[0..4].copy_from_slice(&self.node_id.to_le_bytes());
        out[4..6].copy_from_slice(&meta.to_le_bytes());
        out
    }

    #[inline]
    pub fn decode(raw: &[u8]) -> Self {
        let node_id = u32::from_le_bytes(raw[0..4].try_into().unwrap());
        let meta = u16::from_le_bytes(raw[4..6].try_into().unwrap());
        let field = PostingField::from_u8((meta >> 14) as u8);
        let weight_q = meta & 0x3FFF;
        Self {
            node_id,
            field,
            weight_q,
        }
    }
}

/// 5 バイトの事前計算済み DI（反対語軸）エントリ。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddedDiEntry {
    pub axis: u32,
    pub sign: i8,
}

impl EmbeddedDiEntry {
    #[inline]
    pub fn encode(self) -> [u8; DI_ENTRY_SIZE] {
        let mut out = [0_u8; DI_ENTRY_SIZE];
        out[0..4].copy_from_slice(&self.axis.to_le_bytes());
        out[4] = self.sign as u8;
        out
    }

    #[inline]
    pub fn decode(raw: &[u8]) -> Self {
        let axis = u32::from_le_bytes(raw[0..4].try_into().unwrap());
        let sign = raw[4] as i8;
        Self { axis, sign }
    }
}

const PAYLOAD_FLAG_PROMPT_EQ_TITLE: u8 = 1 << 0;

/// 重複排除バイナリペイロードをエンコードする（JSON キー・エスケープ・`title==prompt` 重複を除去）。
pub fn encode_compact_payload(payload: &NodePayload) -> Vec<u8> {
    let title_b = payload.title.as_bytes();
    let prompt_eq = !payload.prompt.is_empty() && payload.prompt == payload.title;
    let prompt_b = if prompt_eq {
        &[][..]
    } else {
        payload.prompt.as_bytes()
    };
    let body_b = payload.body.as_bytes();
    let cl_count = payload.cross_links.len().min(u16::MAX as usize);

    let flags = if prompt_eq {
        PAYLOAD_FLAG_PROMPT_EQ_TITLE
    } else {
        0
    };
    let mut out = Vec::with_capacity(15 + title_b.len() + prompt_b.len() + body_b.len() + cl_count * 16);
    out.push(flags);
    out.extend_from_slice(&(title_b.len() as u32).to_le_bytes());
    out.extend_from_slice(&(prompt_b.len() as u32).to_le_bytes());
    out.extend_from_slice(&(body_b.len() as u32).to_le_bytes());
    out.extend_from_slice(&(cl_count as u16).to_le_bytes());
    out.extend_from_slice(title_b);
    out.extend_from_slice(prompt_b);
    out.extend_from_slice(body_b);
    for cl in &payload.cross_links[..cl_count] {
        let db_b = cl.target_db.as_bytes();
        let db_len = db_b.len().min(u16::MAX as usize);
        out.extend_from_slice(&(db_len as u16).to_le_bytes());
        out.extend_from_slice(&db_b[..db_len]);
        out.extend_from_slice(&cl.target_node_id.to_le_bytes());
    }
    out
}

/// 重複排除バイナリペイロードをデコードする。
pub fn decode_compact_payload(raw: &[u8]) -> io::Result<NodePayload> {
    if raw.len() < 15 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "compact payload too short",
        ));
    }
    let flags = raw[0];
    let title_len = u32::from_le_bytes(raw[1..5].try_into().unwrap()) as usize;
    let prompt_len = u32::from_le_bytes(raw[5..9].try_into().unwrap()) as usize;
    let body_len = u32::from_le_bytes(raw[9..13].try_into().unwrap()) as usize;
    let cl_count = u16::from_le_bytes(raw[13..15].try_into().unwrap()) as usize;

    let mut pos = 15_usize;
    let take = |pos: &mut usize, len: usize| -> io::Result<&[u8]> {
        let end = pos
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "payload length overflow"))?;
        if end > raw.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated compact payload",
            ));
        }
        let s = &raw[*pos..end];
        *pos = end;
        Ok(s)
    };

    let title = String::from_utf8(take(&mut pos, title_len)?.to_vec())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let prompt = if (flags & PAYLOAD_FLAG_PROMPT_EQ_TITLE) != 0 {
        title.clone()
    } else {
        String::from_utf8(take(&mut pos, prompt_len)?.to_vec())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
    };
    let body = String::from_utf8(take(&mut pos, body_len)?.to_vec())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let mut cross_links = Vec::with_capacity(cl_count);
    for _ in 0..cl_count {
        let db_len = u16::from_le_bytes(take(&mut pos, 2)?.try_into().unwrap()) as usize;
        let target_db = String::from_utf8(take(&mut pos, db_len)?.to_vec())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let target_node_id = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
        cross_links.push(CrossLink {
            target_db,
            target_node_id,
        });
    }

    Ok(NodePayload {
        title,
        body,
        prompt,
        cross_links,
    })
}

/// 決定論的な 128-bit 再現性指紋（FNV-1a 2レーン）をヘッダ・統計から算出する。
pub fn compute_build_fingerprint(
    dimensions: usize,
    feature_flags: u64,
    nodes: &[BinaryNode],
    buckets: &[IndexBucket],
    postings: &[WeightedPosting],
    di_entries: &[EmbeddedDiEntry],
) -> [u8; 16] {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let mut mix = |v: u64| {
        h1 ^= v;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01B3);
        h2 ^= v.rotate_left(27) ^ 0x9E37_79B9_7F4A_7C15;
        h2 = h2.wrapping_mul(0x0000_0100_0000_01B3);
    };
    mix(dimensions as u64);
    mix(feature_flags);
    mix(nodes.len() as u64);
    mix(buckets.len() as u64);
    mix(postings.len() as u64);
    mix(di_entries.len() as u64);
    for n in nodes {
        mix(n.external_id);
        mix(u64::from(n.category) | (u64::from(n.energy_milli) << 32));
    }
    for b in buckets {
        mix(b.feature_hash);
        mix(u64::from(b.df) | (u64::from(b.len) << 32));
    }
    for p in postings.iter().step_by((postings.len() / 4096).max(1)) {
        mix(u64::from(p.node_id) | (u64::from(p.weight_q) << 32) | ((p.field as u64) << 48));
    }
    let mut out = [0_u8; 16];
    out[0..8].copy_from_slice(&h1.to_le_bytes());
    out[8..16].copy_from_slice(&h2.to_le_bytes());
    out
}

/// `LOOPEB04` バイナリファイルをアトミックに書き出す。
#[allow(clippy::too_many_arguments)]
pub fn write_loopeb04_files(
    out_path: &Path,
    dimensions: usize,
    feature_flags: u64,
    nodes: &[BinaryNode],
    vectors_temp_path: &Path,
    edges: &[BinaryEdge],
    buckets: &[IndexBucket],
    postings: &[WeightedPosting],
    payload_temp_path: &Path,
    categories: &[BinaryCategory],
    major_count: usize,
    cat_vectors_temp_path: &Path,
    cat_names_pool: &[u8],
    di_offsets: &[u32],
    di_entries: &[EmbeddedDiEntry],
    encode_node: fn(&BinaryNode) -> [u8; 32],
    encode_edge: fn(&BinaryEdge) -> [u8; 8],
    encode_bucket: fn(&IndexBucket) -> [u8; 20],
    encode_category: fn(&BinaryCategory) -> [u8; 28],
) -> io::Result<[u8; 16]> {
    let vec_bytes = fs::metadata(vectors_temp_path)?.len();
    let payload_bytes = fs::metadata(payload_temp_path)?.len();
    let cat_vec_bytes = fs::metadata(cat_vectors_temp_path)?.len();

    let nodes_offset = HEADER_SIZE_V4 as u64;
    let vectors_offset = nodes_offset + (nodes.len() as u64) * 32;
    let edges_offset = vectors_offset + vec_bytes;
    let buckets_offset = edges_offset + (edges.len() as u64) * 8;
    let postings_offset = buckets_offset + (buckets.len() as u64) * 20;
    let payloads_offset = postings_offset + (postings.len() as u64) * (WEIGHTED_POSTING_SIZE as u64);
    let categories_offset = payloads_offset + payload_bytes;
    let category_vectors_offset = categories_offset + (categories.len() as u64) * 28;
    let category_names_offset = category_vectors_offset + cat_vec_bytes;
    let di_offsets_offset = category_names_offset + (cat_names_pool.len() as u64);
    let di_entries_offset = di_offsets_offset + (di_offsets.len() as u64) * 4;

    let fingerprint = compute_build_fingerprint(
        dimensions,
        feature_flags,
        nodes,
        buckets,
        postings,
        di_entries,
    );

    let mut header = [0_u8; HEADER_SIZE_V4];
    header[0..8].copy_from_slice(BINARY_MAGIC_V4);
    header[8..12].copy_from_slice(&BINARY_VERSION_V4.to_le_bytes());
    header[12..16].copy_from_slice(&(dimensions as u32).to_le_bytes());
    header[16..20].copy_from_slice(&(nodes.len() as u32).to_le_bytes());
    header[20..24].copy_from_slice(&(buckets.len() as u32).to_le_bytes());
    header[24..32].copy_from_slice(&(edges.len() as u64).to_le_bytes());
    header[32..40].copy_from_slice(&(postings.len() as u64).to_le_bytes());
    header[40..48].copy_from_slice(&nodes_offset.to_le_bytes());
    header[48..56].copy_from_slice(&vectors_offset.to_le_bytes());
    header[56..64].copy_from_slice(&edges_offset.to_le_bytes());
    header[64..72].copy_from_slice(&buckets_offset.to_le_bytes());
    header[72..80].copy_from_slice(&postings_offset.to_le_bytes());
    header[80..88].copy_from_slice(&payloads_offset.to_le_bytes());
    header[88..92].copy_from_slice(&(categories.len() as u32).to_le_bytes());
    header[92..96].copy_from_slice(&(major_count as u32).to_le_bytes());
    header[96..104].copy_from_slice(&categories_offset.to_le_bytes());
    header[104..112].copy_from_slice(&category_vectors_offset.to_le_bytes());
    header[112..120].copy_from_slice(&category_names_offset.to_le_bytes());
    header[120..128].copy_from_slice(&feature_flags.to_le_bytes());
    header[128..132].copy_from_slice(&EXTRACTOR_VERSION_V4.to_le_bytes());
    header[132..136].copy_from_slice(&0_u32.to_le_bytes());
    header[136..144].copy_from_slice(&(di_entries.len() as u64).to_le_bytes());
    header[144..152].copy_from_slice(&di_offsets_offset.to_le_bytes());
    header[152..160].copy_from_slice(&di_entries_offset.to_le_bytes());
    header[160..176].copy_from_slice(&fingerprint);
    // 176..192 reserved zero

    let tmp_out = out_path.with_extension("loope.v4tmp");
    let res = (|| -> io::Result<()> {
        let mut w = BufWriter::with_capacity(1024 * 1024, File::create(&tmp_out)?);
        w.write_all(&header)?;
        for node in nodes {
            w.write_all(&encode_node(node))?;
        }
        stream_copy_file(vectors_temp_path, &mut w)?;
        for edge in edges {
            w.write_all(&encode_edge(edge))?;
        }
        for bucket in buckets {
            w.write_all(&encode_bucket(bucket))?;
        }
        for p in postings {
            w.write_all(&p.encode())?;
        }
        stream_copy_file(payload_temp_path, &mut w)?;
        for cat in categories {
            w.write_all(&encode_category(cat))?;
        }
        stream_copy_file(cat_vectors_temp_path, &mut w)?;
        w.write_all(cat_names_pool)?;
        for &off in di_offsets {
            w.write_all(&off.to_le_bytes())?;
        }
        for e in di_entries {
            w.write_all(&e.encode())?;
        }
        w.flush()?;
        Ok(())
    })();
    if let Err(err) = res {
        let _ = fs::remove_file(&tmp_out);
        return Err(err);
    }
    fs::rename(&tmp_out, out_path)?;
    Ok(fingerprint)
}

fn stream_copy_file(src: &Path, dst: &mut impl Write) -> io::Result<()> {
    let mut f = File::open(src)?;
    let mut buf = vec![0_u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        dst.write_all(&buf[..n])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_posting_round_trips_field_and_weight() {
        for (field, w) in [
            (PostingField::Head, 3.25),
            (PostingField::HeadSyn, 1.5),
            (PostingField::Body, 0.75),
            (PostingField::Entity, 4.0),
        ] {
            let p = WeightedPosting::from_weight(123_456, field, w);
            let dec = WeightedPosting::decode(&p.encode());
            assert_eq!(dec.node_id, 123_456);
            assert_eq!(dec.field, field);
            assert!((dec.weight_f64() - w).abs() < 0.001);
        }
    }

    #[test]
    fn compact_payload_deduplicates_equal_title_prompt() {
        let orig = NodePayload {
            title: "月の体積はどれくらいですか？".to_string(),
            prompt: "月の体積はどれくらいですか？".to_string(),
            body: "約 2.1958e10 km^3 です。".to_string(),
            cross_links: vec![CrossLink {
                target_db: "wiki".to_string(),
                target_node_id: 42,
            }],
        };
        let enc = encode_compact_payload(&orig);
        let json_len = serde_json::to_vec(&orig).unwrap().len();
        assert!(enc.len() < json_len);
        let dec = decode_compact_payload(&enc).unwrap();
        assert_eq!(dec.title, orig.title);
        assert_eq!(dec.prompt, orig.prompt);
        assert_eq!(dec.body, orig.body);
        assert_eq!(dec.cross_links.len(), 1);
        assert_eq!(dec.cross_links[0].target_db, "wiki");
        assert_eq!(dec.cross_links[0].target_node_id, 42);
    }
}
