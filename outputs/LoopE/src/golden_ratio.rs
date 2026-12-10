//! `LOOPED05` ("Golden Ratio") 専用 Fastener 最適化圧縮・オンデマンド検証・ランダム探索エンジン。
//!
//! 既存の汎用 Fastener（8 MiB ストリーミングチャンク）を、`LOOPED05` 3D 波線配列の特性へ徹底最適化:
//! 1. **3D 波線アライン・マイクロブロック（既定 64 KiB）**:
//!    3D Boustrophedon 曲線順の「原子境界」でブロックを切るため、同一ブロック内に同型・同領域・同義語クラスタが
//!    高密度に集積し、小ブロックでも極めて高い圧縮率と μs 級のランダム局所展開を両立する。
//! 2. **Zstd 共有辞書学習（最大 112 KiB・決定論的サンプリング）**:
//!    全波線層から等間隔サンプルで専用辞書を自動学習して `.loope` ヘッダに 1 回だけ埋め込み、
//!    64 KiB マイクロブロックごとに Rayon 並列で Zstd+Dict 圧縮する。
//! 3. **`memmap2` ゼロコピー＆展開ゼロ DI 反対称打ち消し**:
//!    24B/原子の波線ディレクトリと 5B/軸の DI テーブルを非圧縮で先頭配置。
//!    `O(log N)` 波線二分探索と DI 打ち消し（$x_q \cdot x_c < 0$）を**展開ゼロ**で完了し、
//!    生き残った近傍原子が属する 1〜数個のマイクロブロックだけを `block_id` 単位で合算展開＆BLAKE3 検証する。
//! 4. **Fastener 流の完全無損失検証**:
//!    ブロック単位 BLAKE3-256 ＋ 全ペイロード BLAKE3-256 を並列検証（`golden-verify`）。

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

pub const LOOPED05_MAGIC: &[u8; 8] = b"LOOPED05";
pub const LOOPED05_VERSION: u32 = 5;
pub const LOOPED05_CODENAME: &str = "Golden Ratio";

pub const UNCOMPRESSED_HEADER_BYTES: usize = 64;
pub const GR_HEADER_BYTES: usize = 96;
pub const DIR_ENTRY_BYTES: usize = 24;
pub const DI_ENTRY_BYTES: usize = 5;
pub const BLOCK_ENTRY_BYTES: usize = 52;
pub const FOOTER_HASH_BYTES: usize = 32;

/// DoS / 解凍爆弾防御用の安全上限（Fastener `FstLimits` 準拠）
pub const MAX_BLOCK_RAW_LEN: usize = 16 * 1024 * 1024;
pub const MAX_DICT_BYTES: usize = 2 * 1024 * 1024;

pub const FLAG_WAVE3D_BOUSTROPHEDON: u64 = 1 << 0;
pub const FLAG_DI_ANTISYMMETRIC: u64 = 1 << 1;
pub const FLAG_RESIDUAL_Q: u64 = 1 << 2;
pub const FLAG_GOLDEN_RATIO: u64 = 1 << 3;
pub const FLAG_GR_BLOCKS: u64 = 1 << 4;
pub const FLAG_GR_ZSTD_DICT: u64 = 1 << 5;
pub const FLAG_GR_BLAKE3: u64 = 1 << 6;

pub const CODEC_RAW: u8 = 0;
pub const CODEC_ZSTD: u8 = 1;
pub const CODEC_LZ4: u8 = 2;
pub const CODEC_ZSTD_DICT: u8 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoldenProfile {
    /// 超高速ランダム展開（LZ4 独立 64 KiB マイクロブロック）
    Fast,
    /// 高速展開＋高圧縮（Zstd Lv3 + 112 KiB 共有辞書）
    Balanced,
    /// Golden Ratio 既定の超高密度（Zstd Lv9 + 112 KiB 共有辞書）
    Dense,
    /// 極限圧縮（Zstd Lv15 + 112 KiB 共有辞書）
    Ultra,
}

impl GoldenProfile {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fast" | "lz4" => Ok(Self::Fast),
            "balanced" | "bal" => Ok(Self::Balanced),
            "dense" | "golden" | "default" => Ok(Self::Dense),
            "ultra" | "max" => Ok(Self::Ultra),
            other => bail!("unsupported profile '{other}' (use fast|balanced|dense|ultra)"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Fast => "fast(lz4)",
            Self::Balanced => "balanced(zstd-lv3+dict)",
            Self::Dense => "dense(zstd-lv9+dict)",
            Self::Ultra => "ultra(zstd-lv15+dict)",
        }
    }

    pub fn zstd_level(self) -> Option<i32> {
        match self {
            Self::Fast => None,
            Self::Balanced => Some(3),
            Self::Dense => Some(9),
            Self::Ultra => Some(15),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GoldenPackOptions {
    pub profile: GoldenProfile,
    /// マイクロブロックの目標非圧縮サイズ（既定 64 KiB）
    pub target_block_bytes: usize,
    /// Zstd 学習共有辞書の最大サイズ（既定 112 KiB; 0 で辞書無効）
    pub dict_max_bytes: usize,
}

impl Default for GoldenPackOptions {
    fn default() -> Self {
        Self {
            profile: GoldenProfile::Dense,
            target_block_bytes: 64 * 1024,
            dict_max_bytes: 112 * 1024,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct WaveAtomMeta {
    pub wave_idx: u32,
    pub x: u8,
    pub y: u8,
    pub z: u8,
    pub di_count: u8,
    pub di_start: u32,
    pub block_id: u32,
    pub offset_in_block: u32,
    pub atom_len: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct BlockEntry {
    pub comp_rel_off: u64,
    pub comp_len: u32,
    pub raw_len: u32,
    pub codec: u8,
    pub blake3_hash: [u8; 32],
}

#[derive(Debug, Clone, Serialize)]
pub struct GoldenPackReport {
    pub profile: String,
    pub domain_kind: u32,
    pub atom_count: usize,
    pub di_entry_count: usize,
    pub block_count: usize,
    pub dict_bytes: usize,
    pub raw_input_file_bytes: u64,
    pub raw_payload_bytes: u64,
    pub compressed_payload_bytes: u64,
    pub output_file_bytes: u64,
    pub payload_ratio: f64,
    pub total_ratio: f64,
    pub pack_ms: f64,
    pub throughput_mib_s: f64,
    pub whole_payload_blake3: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct GoldenVerifyReport {
    pub atom_count: usize,
    pub block_count: usize,
    pub raw_payload_bytes: u64,
    pub file_bytes: u64,
    pub dict_bytes: usize,
    pub verify_ms: f64,
    pub decode_gib_s: f64,
    pub whole_payload_blake3: String,
    pub codec_counts: BTreeMap<&'static str, usize>,
}

#[derive(Debug, Clone)]
pub struct GoldenRandomQueryReport {
    pub target_wave_idx: u32,
    pub scanned_atoms: usize,
    pub cancelled_zero_io: usize,
    pub survivors_decoded: usize,
    pub unique_blocks_decompressed: usize,
    pub total_blocks: usize,
    pub query_ms: f64,
    pub decoded_payloads: Vec<(usize, u32, Vec<u8>)>,
}

#[derive(Clone, Copy, Deserialize)]
pub struct StorageCoord {
    pub x: u8,
    pub y: u8,
    pub z: u8,
}

impl StorageCoord {
    /// LOOPED05 v5 の物理索引。語彙学習で使う多次元座標とは独立。
    pub fn wave_index(self) -> u32 {
        let y = if self.z % 2 == 0 {
            self.y
        } else {
            255 - self.y
        };
        let x = if (self.z ^ self.y) & 1 == 0 {
            self.x
        } else {
            255 - self.x
        };
        (u32::from(self.z) << 16) | (u32::from(y) << 8) | u32::from(x)
    }
}

#[derive(Deserialize)]
struct InputAtom {
    coord: StorageCoord,
    wave_idx: Option<u32>,
    #[serde(default)]
    di_axes: BTreeMap<u32, i8>,
}

/// 原子 JSONL の各行をそのまま本文に残し、並べ替えたディレクトリと DI を付けて保存する。
pub fn build_atoms(input: &Path, output: &Path, domain_kind: u32) -> Result<usize> {
    ensure!((1..=3).contains(&domain_kind), "unknown atom domain");
    let mmap = open_map(input)?;
    let mut entries = Vec::new();
    let mut di_total = 0u32;
    for (number, line) in mmap.split(|&b| b == b'\n').enumerate() {
        let line = line.trim_ascii();
        if line.is_empty() {
            continue;
        }
        let atom: InputAtom = serde_json::from_slice(line)
            .with_context(|| format!("invalid atom at line {}", number + 1))?;
        let wave = atom.coord.wave_index();
        ensure!(
            atom.wave_idx.is_none_or(|v| v == wave),
            "wave index disagrees with coord at line {}",
            number + 1
        );
        ensure!(
            line.len() <= MAX_BLOCK_RAW_LEN,
            "atom too large at line {}",
            number + 1
        );
        ensure!(
            atom.di_axes.len() <= 255 && atom.di_axes.values().all(|v| matches!(v, -1 | 1)),
            "invalid DI at line {}",
            number + 1
        );
        di_total = di_total
            .checked_add(atom.di_axes.len() as u32)
            .context("too many DI entries")?;
        entries.push((wave, atom, line));
    }
    ensure!(!entries.is_empty(), "empty atom input");
    let count = u32::try_from(entries.len())?;
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(b.2)));
    let dir_off = UNCOMPRESSED_HEADER_BYTES as u64;
    let di_off = dir_off + u64::from(count) * DIR_ENTRY_BYTES as u64;
    let payload_off = di_off + u64::from(di_total) * DI_ENTRY_BYTES as u64;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temp = NamedTempFile::new_in(parent)?;
    let mut w = BufWriter::new(temp.as_file());
    w.write_all(LOOPED05_MAGIC)?;
    for v in [LOOPED05_VERSION, domain_kind, count, 256] {
        w.write_all(&v.to_le_bytes())?;
    }
    let flags =
        FLAG_WAVE3D_BOUSTROPHEDON | FLAG_DI_ANTISYMMETRIC | FLAG_RESIDUAL_Q | FLAG_GOLDEN_RATIO;
    for v in [flags, dir_off, di_off, payload_off] {
        w.write_all(&v.to_le_bytes())?;
    }
    w.write_all(b"GoldRat5")?;
    let (mut di_start, mut offset) = (0u32, 0u64);
    for (wave, atom, line) in &entries {
        w.write_all(&wave.to_le_bytes())?;
        let coord = atom.coord;
        w.write_all(&[coord.x, coord.y, coord.z, atom.di_axes.len() as u8])?;
        w.write_all(&di_start.to_le_bytes())?;
        w.write_all(&offset.to_le_bytes())?;
        w.write_all(&(line.len() as u32).to_le_bytes())?;
        di_start += atom.di_axes.len() as u32;
        offset += line.len() as u64;
    }
    for (_, atom, _) in &entries {
        for (axis, sign) in &atom.di_axes {
            w.write_all(&axis.to_le_bytes())?;
            w.write_all(&[*sign as u8])?;
        }
    }
    for (_, _, line) in &entries {
        w.write_all(line)?;
    }
    w.flush()?;
    drop(w);
    temp.persist(output)?;
    Ok(count as usize)
}

/// ヘッダ先頭の形式判定は本文を読まない。
pub fn compressed_flag(path: &Path) -> Result<Option<bool>> {
    use std::io::Read;
    let mut f = File::open(path)?;
    let mut magic = [0; 8];
    f.read_exact(&mut magic)?;
    if &magic != LOOPED05_MAGIC {
        return Ok(None);
    }
    let mut h = [0; 24];
    f.read_exact(&mut h)?;
    ensure!(le32(&h) == LOOPED05_VERSION, "unsupported LOOPED05 version");
    Ok(Some(le64(&h[16..]) & FLAG_GR_BLOCKS != 0))
}

/// 非圧縮 Golden Ratio ファイル。索引と原子本文は同じ読み取り専用マップを参照する。
pub struct RawArchive {
    mmap: Mmap,
    pub domain_kind: u32,
    pub atom_count: usize,
    dir_offset: usize,
    di_offset: usize,
    payload_offset: usize,
}

fn open_map(path: &Path) -> Result<Mmap> {
    let f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    // Archives are immutable while mapped. Our writers publish via atomic replacement.
    Ok(unsafe { Mmap::map(&f)? })
}

fn le32(data: &[u8]) -> u32 {
    u32::from_le_bytes(data[..4].try_into().expect("checked record width"))
}

fn le64(data: &[u8]) -> u64 {
    u64::from_le_bytes(data[..8].try_into().expect("checked record width"))
}

impl RawArchive {
    pub fn open(path: &Path) -> Result<Self> {
        let mmap = open_map(path)?;
        let h = mmap.get(..64).context("short LOOPED05 header")?;
        ensure!(
            &h[..8] == LOOPED05_MAGIC && le32(&h[8..]) == 5,
            "expected LOOPED05 v5"
        );
        ensure!(
            le64(&h[24..]) & FLAG_GR_BLOCKS == 0,
            "input is already compressed"
        );
        ensure!(
            le32(&h[20..]) == 256 && &h[56..64] == b"GoldRat5",
            "invalid D05 layout"
        );
        let domain_kind = le32(&h[12..]);
        let atom_count = le32(&h[16..]) as usize;
        let dir_offset = usize::try_from(le64(&h[32..]))?;
        let di_offset = usize::try_from(le64(&h[40..]))?;
        let payload_offset = usize::try_from(le64(&h[48..]))?;
        ensure!(
            dir_offset >= 64
                && dir_offset <= di_offset
                && di_offset <= payload_offset
                && payload_offset <= mmap.len()
                && atom_count <= (di_offset - dir_offset) / DIR_ENTRY_BYTES
                && (payload_offset - di_offset).is_multiple_of(DI_ENTRY_BYTES),
            "invalid D05 sections"
        );
        Ok(Self {
            mmap,
            domain_kind,
            atom_count,
            dir_offset,
            di_offset,
            payload_offset,
        })
    }

    fn entry(&self, i: usize) -> &[u8] {
        let start = self.dir_offset + i * DIR_ENTRY_BYTES;
        &self.mmap[start..start + DIR_ENTRY_BYTES]
    }

    fn payload(&self, i: usize) -> Result<&[u8]> {
        let e = self.entry(i);
        let start = self
            .payload_offset
            .checked_add(usize::try_from(le64(&e[12..]))?)
            .context("atom offset overflow")?;
        let end = start
            .checked_add(le32(&e[20..]) as usize)
            .context("atom length overflow")?;
        self.mmap
            .get(start..end)
            .context("invalid atom payload range")
    }

    fn di_table(&self) -> &[u8] {
        &self.mmap[self.di_offset..self.payload_offset]
    }

    pub fn query(
        &self,
        wave: u32,
        axes: &BTreeMap<u32, i8>,
        radius: usize,
        limit: usize,
    ) -> Result<GoldenRandomQueryReport> {
        let start = Instant::now();
        let selection = select_candidates(
            self.atom_count,
            wave,
            radius,
            limit,
            |i| le32(self.entry(i)),
            |i| {
                let e = self.entry(i);
                match_axes(self.di_table(), le32(&e[8..]), e[7], axes)
            },
        )?;
        let mut decoded_payloads = Vec::new();
        for i in selection.indices {
            decoded_payloads.push((i, le32(self.entry(i)), self.payload(i)?.to_vec()));
        }
        Ok(GoldenRandomQueryReport {
            target_wave_idx: wave,
            scanned_atoms: selection.scanned,
            cancelled_zero_io: selection.cancelled,
            survivors_decoded: decoded_payloads.len(),
            unique_blocks_decompressed: 0,
            total_blocks: 0,
            query_ms: start.elapsed().as_secs_f64() * 1000.,
            decoded_payloads,
        })
    }
}

struct Selection {
    scanned: usize,
    cancelled: usize,
    indices: Vec<usize>,
}

fn match_axes(
    table: &[u8],
    start: u32,
    count: u8,
    axes: &BTreeMap<u32, i8>,
) -> Result<Option<usize>> {
    let first = (start as usize)
        .checked_mul(DI_ENTRY_BYTES)
        .context("DI offset overflow")?;
    let end = first
        .checked_add(count as usize * DI_ENTRY_BYTES)
        .context("DI range overflow")?;
    let mut matched = 0;
    for entry in table
        .get(first..end)
        .context("invalid atom DI range")?
        .chunks_exact(DI_ENTRY_BYTES)
    {
        let sign = entry[4] as i8;
        ensure!(matches!(sign, -1 | 1), "invalid DI sign");
        if let Some(&q) = axes.get(&le32(entry)) {
            if sign != q {
                return Ok(None);
            }
            matched += 1;
        }
    }
    Ok(Some(matched))
}

fn select_candidates(
    count: usize,
    wave: u32,
    radius: usize,
    limit: usize,
    index: impl Fn(usize) -> u32,
    check: impl Fn(usize) -> Result<Option<usize>>,
) -> Result<Selection> {
    let (mut left, mut right) = (0, count);
    while left < right {
        let mid = left + (right - left) / 2;
        if index(mid) < wave {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    let center = left.min(count.saturating_sub(1));
    let lo = center.saturating_sub(radius);
    // Equal coordinates are indistinguishable before DI. Include the complete
    // target cell even when thousands of atoms share it.
    right = count;
    while left < right {
        let mid = left + (right - left) / 2;
        if index(mid) <= wave { left = mid + 1; } else { right = mid; }
    }
    let hi = left.max(center.saturating_add(1)).saturating_add(radius).min(count);
    let mut survivors = std::collections::BinaryHeap::new();
    let mut cancelled = 0;
    for i in lo..hi {
        match check(i)? {
            Some(matched) => {
                let rank = (index(i).abs_diff(wave), std::cmp::Reverse(matched), i);
                if survivors.len() < limit {
                    survivors.push(rank);
                } else if let Some(mut worst) = survivors.peek_mut() && rank < *worst {
                    *worst = rank;
                }
            }
            None => cancelled += 1,
        }
    }
    Ok(Selection {
        scanned: hi - lo, cancelled,
        indices: survivors.into_sorted_vec().into_iter().map(|(_, _, i)| i).collect(),
    })
}

/// 既存の非圧縮 `LOOPED05` `.loope` ファイルを、Golden Ratio 専用 3D 波線マイクロブロック圧縮
/// （Zstd 共有辞書 / LZ4 ＋ Rayon 並列 ＋ BLAKE3 検証）の `.loope` ファイルへ変換する。
pub fn compress_looped05_golden_ratio(
    input_loope: &Path,
    output_loope: &Path,
    options: &GoldenPackOptions,
) -> Result<GoldenPackReport> {
    let t0 = Instant::now();
    let raw = RawArchive::open(input_loope)?;
    let atom_count = raw.atom_count;
    ensure!(atom_count > 0, "cannot compress empty LOOPED05 file");
    ensure!(
        (1..=MAX_BLOCK_RAW_LEN).contains(&options.target_block_bytes)
            && options.dict_max_bytes <= MAX_DICT_BYTES,
        "invalid block or dictionary size"
    );

    let mut blocks = Vec::new();
    let mut directory = Vec::with_capacity(atom_count * DIR_ENTRY_BYTES);
    let mut block_start = 0;
    let mut block_len = 0usize;
    let mut raw_payload_bytes = 0u64;
    let body = &raw.mmap[raw.payload_offset..];
    let mut contiguous = true;
    let mut prev = 0;
    for i in 0..atom_count {
        let e = raw.entry(i);
        let wave_idx = le32(e);
        ensure!(wave_idx >= prev, "unsorted D05 directory");
        prev = wave_idx;
        let di_start = le32(&e[8..]);
        let di_count = e[7];
        match_axes(raw.di_table(), di_start, di_count, &BTreeMap::new())?;
        let payload = raw.payload(i)?;
        ensure!(
            !payload.is_empty() && payload.len() <= MAX_BLOCK_RAW_LEN,
            "invalid atom length"
        );
        if block_len > 0 && block_len + payload.len() > options.target_block_bytes {
            blocks.push(block_start..i);
            block_start = i;
            block_len = 0;
        }
        directory.extend_from_slice(&e[..12]);
        directory.extend_from_slice(&u32::try_from(blocks.len())?.to_le_bytes());
        directory.extend_from_slice(&(block_len as u32).to_le_bytes());
        directory.extend_from_slice(&e[20..24]);
        block_len += payload.len();
        contiguous &= le64(&e[12..]) == raw_payload_bytes;
        raw_payload_bytes += payload.len() as u64;
    }
    blocks.push(block_start..atom_count);
    // Most D05 writers store payloads in directory order. Older packs can have
    // gaps or reused offsets, so preserve the logical byte stream for those.
    let whole_digest = || -> Result<blake3::Hash> {
        let mut hasher = blake3::Hasher::new();
        if contiguous {
            let bytes = &body[..usize::try_from(raw_payload_bytes)?];
            if bytes.len() >= 1024 * 1024 {
                hasher.update_rayon(bytes);
            } else {
                hasher.update(bytes);
            }
        } else {
            for i in 0..atom_count {
                hasher.update(raw.payload(i)?);
            }
        }
        Ok(hasher.finalize())
    };

    // 3. Zstd プロファイル時は全波線層から決定論的にサンプル抽出して共有辞書を学習
    let trained_dict: Vec<u8> =
        if options.profile.zstd_level().is_some() && options.dict_max_bytes >= 4096 {
            let max_samples = 2048usize.min(atom_count);
            let stride = (atom_count / max_samples).max(1);
            let mut samples = Vec::new();
            for i in (0..atom_count).step_by(stride).take(max_samples) {
                let payload = raw.payload(i)?;
                if payload.len() >= 16 {
                    samples.push(&payload[..payload.len().min(8192)]);
                }
            }
            if samples.len() >= 32 {
                zstd::dict::from_samples(&samples, options.dict_max_bytes).unwrap_or_default()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

    // 4. Rayon 並列で全マイクロブロックを圧縮＋ブロック単位 BLAKE3 算出
    let zstd_level = options.profile.zstd_level();
    let enc_dict = if let Some(lv) = zstd_level {
        if !trained_dict.is_empty() {
            Some(zstd::dict::EncoderDictionary::copy(&trained_dict, lv))
        } else {
            None
        }
    } else {
        None
    };

    struct EncodedBlock {
        raw_len: u32,
        codec: u8,
        blake3_hash: [u8; 32],
        comp_bytes: Vec<u8>,
    }

    let encode = |range: &std::ops::Range<usize>| -> Result<EncodedBlock> {
        let mut gathered = Vec::new();
        let src = if contiguous {
            let start = le64(&raw.entry(range.start)[12..]) as usize;
            let last = raw.entry(range.end - 1);
            let end = le64(&last[12..]) as usize + le32(&last[20..]) as usize;
            &body[start..end]
        } else {
            for i in range.clone() {
                gathered.extend_from_slice(raw.payload(i)?);
            }
            &gathered[..]
        };
        let blake3_hash = *blake3::hash(src).as_bytes();
        let (codec, comp) = if let Some(lv) = zstd_level {
            if let Some(ref d) = enc_dict {
                let mut compressor = zstd::bulk::Compressor::with_prepared_dictionary(d)
                    .context("failed to init zstd dict compressor")?;
                let c = compressor
                    .compress(src)
                    .context("zstd dict compression failed")?;
                (CODEC_ZSTD_DICT, c)
            } else {
                let c = zstd::bulk::compress(src, lv).context("zstd compression failed")?;
                (CODEC_ZSTD, c)
            }
        } else {
            (CODEC_LZ4, lz4_flex::block::compress(src))
        };
        // 非圧縮より膨らんだら Raw へフォールバック（Fastener 鉄則）
        let (final_codec, final_bytes) = if comp.len() < src.len() {
            (codec, comp)
        } else {
            (CODEC_RAW, src.to_vec())
        };
        Ok(EncodedBlock {
            raw_len: src.len() as u32,
            codec: final_codec,
            blake3_hash,
            comp_bytes: final_bytes,
        })
    };
    let parent = output_loope
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let block_count = blocks.len();
    let dir_offset = GR_HEADER_BYTES as u64;
    let dir_bytes = u64::from(u32::try_from(atom_count)?) * DIR_ENTRY_BYTES as u64;
    let di_offset = dir_offset + dir_bytes;
    let di_bytes = raw.di_table().len();
    let dict_offset = di_offset + di_bytes as u64;
    let block_table_offset = dict_offset + trained_dict.len() as u64;
    let block_table_bytes = block_count * BLOCK_ENTRY_BYTES;
    let payload_offset = block_table_offset + block_table_bytes as u64;

    let temp = NamedTempFile::new_in(parent)?;
    let mut w = BufWriter::with_capacity(256 * 1024, temp.as_file());
    // 96B Header
    let mut hdr = [0u8; GR_HEADER_BYTES];
    hdr[0..8].copy_from_slice(LOOPED05_MAGIC);
    hdr[8..12].copy_from_slice(&LOOPED05_VERSION.to_le_bytes());
    hdr[12..16].copy_from_slice(&raw.domain_kind.to_le_bytes());
    hdr[16..20].copy_from_slice(&(atom_count as u32).to_le_bytes());
    hdr[20..24].copy_from_slice(&256u32.to_le_bytes());
    let mut flags = FLAG_WAVE3D_BOUSTROPHEDON
        | FLAG_DI_ANTISYMMETRIC
        | FLAG_RESIDUAL_Q
        | FLAG_GOLDEN_RATIO
        | FLAG_GR_BLOCKS
        | FLAG_GR_BLAKE3;
    if !trained_dict.is_empty() {
        flags |= FLAG_GR_ZSTD_DICT;
    }
    hdr[24..32].copy_from_slice(&flags.to_le_bytes());
    hdr[32..40].copy_from_slice(&dir_offset.to_le_bytes());
    hdr[40..48].copy_from_slice(&di_offset.to_le_bytes());
    hdr[48..56].copy_from_slice(&dict_offset.to_le_bytes());
    hdr[56..64].copy_from_slice(&block_table_offset.to_le_bytes());
    hdr[64..72].copy_from_slice(&payload_offset.to_le_bytes());
    hdr[72..76].copy_from_slice(&(trained_dict.len() as u32).to_le_bytes());
    hdr[76..80].copy_from_slice(&(block_count as u32).to_le_bytes());
    hdr[80..88].copy_from_slice(&raw_payload_bytes.to_le_bytes());
    hdr[88..96].copy_from_slice(b"GoldRat5");
    w.write_all(&hdr)?;

    // Wave Directory (24B each)
    w.write_all(&directory)?;

    // Packed DI Table (5B each)
    w.write_all(raw.di_table())?;

    // Trained Shared Dictionary
    w.write_all(&trained_dict)?;

    // Reserve the fixed-size block table, then stream compressed batches
    // directly to their final positions in the unpublished output file.
    use std::io::{Seek, SeekFrom};
    w.seek(SeekFrom::Start(payload_offset))?;
    let write_blocks = || -> Result<(Vec<BlockEntry>, u64)> {
        let mut entries = Vec::with_capacity(block_count);
        let mut written = 0u64;
        // Bound in-flight buffers by bytes as well as the number of blocks.
        let mut start = 0;
        while start < blocks.len() {
            let mut end = start;
            let mut bytes = 0usize;
            while end < blocks.len() && bytes < 16 * 1024 * 1024 && end - start < 128 {
                let i = blocks[end].end - 1;
                let record = &directory[i * DIR_ENTRY_BYTES..][..DIR_ENTRY_BYTES];
                bytes += le32(&record[16..]) as usize + le32(&record[20..]) as usize;
                end += 1;
            }
            let encoded: Result<Vec<_>> = blocks[start..end].par_iter().map(encode).collect();
            for b in encoded? {
                entries.push(BlockEntry {
                    comp_rel_off: written,
                    comp_len: u32::try_from(b.comp_bytes.len())?,
                    raw_len: b.raw_len,
                    codec: b.codec,
                    blake3_hash: b.blake3_hash,
                });
                w.write_all(&b.comp_bytes)?;
                written += b.comp_bytes.len() as u64;
            }
            start = end;
        }
        Ok((entries, written))
    };
    let (digest, encoded) = rayon::join(whole_digest, write_blocks);
    let whole_hash = *digest?.as_bytes();
    let (block_entries, compressed_payload_bytes) = encoded?;
    w.write_all(&whole_hash)?;
    w.seek(SeekFrom::Start(block_table_offset))?;
    for blk in &block_entries {
        let mut b = [0u8; BLOCK_ENTRY_BYTES];
        b[0..8].copy_from_slice(&blk.comp_rel_off.to_le_bytes());
        b[8..12].copy_from_slice(&blk.comp_len.to_le_bytes());
        b[12..16].copy_from_slice(&blk.raw_len.to_le_bytes());
        b[16] = blk.codec;
        b[20..52].copy_from_slice(&blk.blake3_hash);
        w.write_all(&b)?;
    }

    w.flush()?;
    drop(w);
    temp.persist(output_loope)?;

    let output_file_bytes = payload_offset + compressed_payload_bytes + FOOTER_HASH_BYTES as u64;
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let throughput_mib_s = ((raw.mmap.len() as u64) as f64 / (1024.0 * 1024.0)) / elapsed_s;

    Ok(GoldenPackReport {
        profile: options.profile.name().to_string(),
        domain_kind: raw.domain_kind,
        atom_count,
        di_entry_count: raw.di_table().len() / DI_ENTRY_BYTES,
        block_count,
        dict_bytes: trained_dict.len(),
        raw_input_file_bytes: (raw.mmap.len() as u64),
        raw_payload_bytes,
        compressed_payload_bytes,
        output_file_bytes,
        payload_ratio: compressed_payload_bytes as f64 / raw_payload_bytes.max(1) as f64,
        total_ratio: output_file_bytes as f64 / (raw.mmap.len() as u64).max(1) as f64,
        pack_ms: elapsed_s * 1000.0,
        throughput_mib_s,
        whole_payload_blake3: blake3::Hash::from(whole_hash).to_hex().to_string(),
    })
}

struct BlockLruCache {
    cap: usize,
    order: VecDeque<u32>,
    map: HashMap<u32, Arc<Vec<u8>>>,
}

impl BlockLruCache {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            order: VecDeque::with_capacity(cap.max(1)),
            map: HashMap::with_capacity(cap.max(1)),
        }
    }

    fn get(&mut self, block_id: u32) -> Option<Arc<Vec<u8>>> {
        if let Some(v) = self.map.get(&block_id).cloned() {
            if let Some(pos) = self.order.iter().position(|&id| id == block_id) {
                self.order.remove(pos);
            }
            self.order.push_back(block_id);
            Some(v)
        } else {
            None
        }
    }

    fn insert(&mut self, block_id: u32, data: Arc<Vec<u8>>) {
        if self.map.contains_key(&block_id) {
            let _ = self.get(block_id);
            return;
        }
        if self.map.len() >= self.cap
            && let Some(old) = self.order.pop_front()
        {
            self.map.remove(&old);
        }
        self.order.push_back(block_id);
        self.map.insert(block_id, data);
    }
}

/// `memmap2` ゼロコピーで開く `LOOPED05 ("Golden Ratio")` 圧縮アーカイブリーダー（64 ブロック LRU キャッシュ内蔵）。
pub struct GoldenRatioArchive {
    mmap: Mmap,
    pub domain_kind: u32,
    pub atom_count: usize,
    pub block_count: usize,
    pub raw_payload_bytes: u64,
    dir_offset: usize,
    di_offset: usize,
    dict_offset: usize,
    dict_len: usize,
    block_table_offset: usize,
    payload_offset: usize,
    whole_hash: [u8; 32],
    dec_dict: Option<zstd::dict::DecoderDictionary<'static>>,
    lru: Mutex<BlockLruCache>,
}

impl GoldenRatioArchive {
    pub fn open(path: &Path) -> Result<Self> {
        let mmap = open_map(path)?;
        ensure!(
            mmap.len() >= GR_HEADER_BYTES + FOOTER_HASH_BYTES,
            "file too small for LOOPED05 Golden Ratio archive"
        );
        ensure!(&mmap[0..8] == LOOPED05_MAGIC, "invalid LOOPED05 magic");
        let flags = u64::from_le_bytes(mmap[24..32].try_into()?);
        ensure!(
            (flags & FLAG_GR_BLOCKS) != 0,
            "file is uncompressed LOOPED05 (not Golden-Ratio block compressed)"
        );

        let domain_kind = u32::from_le_bytes(mmap[12..16].try_into()?);
        let atom_count = u32::from_le_bytes(mmap[16..20].try_into()?) as usize;
        let dir_offset = usize::try_from(u64::from_le_bytes(mmap[32..40].try_into()?))?;
        let di_offset = usize::try_from(u64::from_le_bytes(mmap[40..48].try_into()?))?;
        let dict_offset = usize::try_from(u64::from_le_bytes(mmap[48..56].try_into()?))?;
        let block_table_offset = usize::try_from(u64::from_le_bytes(mmap[56..64].try_into()?))?;
        let payload_offset = usize::try_from(u64::from_le_bytes(mmap[64..72].try_into()?))?;
        let dict_len = u32::from_le_bytes(mmap[72..76].try_into()?) as usize;
        let block_count = u32::from_le_bytes(mmap[76..80].try_into()?) as usize;
        let raw_payload_bytes = u64::from_le_bytes(mmap[80..88].try_into()?);

        // 全セクションの厳密境界検証（偽造ヘッダによる mmap OOB パニック / OOM 防御）
        let footer_off = mmap.len() - FOOTER_HASH_BYTES;
        ensure!(
            dict_len <= MAX_DICT_BYTES,
            "shared dictionary exceeds safety limit"
        );
        let dir_bytes = atom_count
            .checked_mul(DIR_ENTRY_BYTES)
            .context("dir size overflow")?;
        let dir_end = dir_offset
            .checked_add(dir_bytes)
            .context("dir end overflow")?;
        let dict_end = dict_offset
            .checked_add(dict_len)
            .context("dict end overflow")?;
        let bt_bytes = block_count
            .checked_mul(BLOCK_ENTRY_BYTES)
            .context("block table size overflow")?;
        let bt_end = block_table_offset
            .checked_add(bt_bytes)
            .context("block table end overflow")?;
        ensure!(
            dir_offset >= GR_HEADER_BYTES
                && dir_end <= footer_off
                && di_offset >= dir_end
                && dict_offset >= di_offset
                && dict_end <= footer_off
                && block_table_offset >= dict_end
                && bt_end <= footer_off
                && payload_offset >= bt_end
                && payload_offset <= footer_off,
            "corrupt LOOPED05 Golden Ratio section bounds"
        );
        ensure!(
            le32(&mmap[8..]) == LOOPED05_VERSION
                && le32(&mmap[20..]) == 256
                && &mmap[88..96] == b"GoldRat5"
                && (dict_offset - di_offset).is_multiple_of(DI_ENTRY_BYTES),
            "invalid Golden Ratio header"
        );

        let mut whole_hash = [0u8; 32];
        whole_hash.copy_from_slice(&mmap[footer_off..]);

        let dec_dict = if dict_len > 0 {
            Some(zstd::dict::DecoderDictionary::copy(
                &mmap[dict_offset..dict_end],
            ))
        } else {
            None
        };

        Ok(Self {
            mmap,
            domain_kind,
            atom_count,
            block_count,
            raw_payload_bytes,
            dir_offset,
            di_offset,
            dict_offset,
            dict_len,
            block_table_offset,
            payload_offset,
            whole_hash,
            dec_dict,
            lru: Mutex::new(BlockLruCache::new(64)),
        })
    }

    #[inline]
    fn read_u32_le(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    }

    #[inline]
    fn read_u64_le(b: &[u8], off: usize) -> u64 {
        u64::from_le_bytes([
            b[off],
            b[off + 1],
            b[off + 2],
            b[off + 3],
            b[off + 4],
            b[off + 5],
            b[off + 6],
            b[off + 7],
        ])
    }

    #[inline]
    fn read_dir(&self, idx: usize) -> WaveAtomMeta {
        let o = self.dir_offset + idx * DIR_ENTRY_BYTES;
        let b = &self.mmap[o..o + DIR_ENTRY_BYTES];
        WaveAtomMeta {
            wave_idx: Self::read_u32_le(b, 0),
            x: b[4],
            y: b[5],
            z: b[6],
            di_count: b[7],
            di_start: Self::read_u32_le(b, 8),
            block_id: Self::read_u32_le(b, 12),
            offset_in_block: Self::read_u32_le(b, 16),
            atom_len: Self::read_u32_le(b, 20),
        }
    }

    pub(crate) fn atom_json(&self, idx: usize) -> Result<serde_json::Value> {
        ensure!(idx < self.atom_count, "atom index out of range");
        let meta = self.read_dir(idx);
        let (block, _) = self.decode_block_cached(meta.block_id as usize)?;
        let start = meta.offset_in_block as usize;
        let end = start.checked_add(meta.atom_len as usize).context("atom end overflow")?;
        Ok(serde_json::from_slice(block.get(start..end).context("atom slice out of decoded block")?)?)
    }

    #[inline]
    fn read_block_entry(&self, block_id: usize) -> BlockEntry {
        let o = self.block_table_offset + block_id * BLOCK_ENTRY_BYTES;
        let b = &self.mmap[o..o + BLOCK_ENTRY_BYTES];
        let mut blake3_hash = [0u8; 32];
        blake3_hash.copy_from_slice(&b[20..52]);
        BlockEntry {
            comp_rel_off: Self::read_u64_le(b, 0),
            comp_len: Self::read_u32_le(b, 8),
            raw_len: Self::read_u32_le(b, 12),
            codec: b[16],
            blake3_hash,
        }
    }

    /// 指定 1 マイクロブロックだけを局所展開し、BLAKE3-256 を検証して返す。
    pub fn decode_block(&self, block_id: usize) -> Result<Vec<u8>> {
        ensure!(block_id < self.block_count, "block_id out of range");
        let entry = self.read_block_entry(block_id);
        let raw_len = entry.raw_len as usize;
        ensure!(
            raw_len <= MAX_BLOCK_RAW_LEN,
            "decompression bomb guard: raw_len={raw_len} exceeds {MAX_BLOCK_RAW_LEN}"
        );
        let comp_off = usize::try_from(entry.comp_rel_off).context("comp_rel_off overflow")?;
        let start = self
            .payload_offset
            .checked_add(comp_off)
            .context("block start overflow")?;
        let end = start
            .checked_add(entry.comp_len as usize)
            .context("block end overflow")?;
        ensure!(
            end <= self.mmap.len() - FOOTER_HASH_BYTES,
            "corrupt block range"
        );
        let comp = &self.mmap[start..end];

        let decoded = match entry.codec {
            CODEC_RAW => {
                ensure!(comp.len() == raw_len, "invalid raw block size");
                comp.to_vec()
            }
            CODEC_LZ4 => {
                lz4_flex::block::decompress(comp, raw_len).context("lz4 block decompress failed")?
            }
            CODEC_ZSTD => {
                zstd::bulk::decompress(comp, raw_len).context("zstd block decompress failed")?
            }
            CODEC_ZSTD_DICT => {
                let dict = self
                    .dec_dict
                    .as_ref()
                    .context("missing shared zstd dictionary in archive")?;
                let mut dec = zstd::bulk::Decompressor::with_prepared_dictionary(dict)
                    .context("failed to init zstd dict decompressor")?;
                dec.decompress(comp, raw_len)
                    .context("zstd dict block decompress failed")?
            }
            other => bail!("unknown Golden Ratio block codec {other}"),
        };

        ensure!(decoded.len() == raw_len, "decoded block length mismatch");
        let actual_hash = *blake3::hash(&decoded).as_bytes();
        ensure!(
            actual_hash == entry.blake3_hash,
            "BLAKE3 checksum mismatch on block {block_id}"
        );
        Ok(decoded)
    }

    /// LRU キャッシュ付きで指定 1 マイクロブロックを返す（キャッシュヒット時は展開・BLAKE3 ゼロで ~1 μs）。
    fn decode_block_cached(&self, block_id: usize) -> Result<(Arc<Vec<u8>>, bool)> {
        let bid = block_id as u32;
        if let Ok(mut guard) = self.lru.lock()
            && let Some(hit) = guard.get(bid)
        {
            return Ok((hit, true));
        }
        let decoded = Arc::new(self.decode_block(block_id)?);
        if let Ok(mut guard) = self.lru.lock() {
            guard.insert(bid, Arc::clone(&decoded));
        }
        Ok((decoded, false))
    }

    /// 全ブロックを Rayon 並列展開＆ブロック毎 BLAKE3＋全体 BLAKE3 を完全検証する。
    pub fn verify_all_parallel(&self) -> Result<GoldenVerifyReport> {
        let t0 = Instant::now();
        let mut previous_index = 0;
        for i in 0..self.atom_count {
            let entry = self.read_dir(i);
            ensure!(entry.wave_idx >= previous_index, "unsorted atom directory");
            previous_index = entry.wave_idx;
            match_axes(
                &self.mmap[self.di_offset..self.dict_offset],
                entry.di_start,
                entry.di_count,
                &BTreeMap::new(),
            )?;
            ensure!(
                (entry.block_id as usize) < self.block_count,
                "invalid atom block"
            );
            let block = self.read_block_entry(entry.block_id as usize);
            ensure!(
                u64::from(entry.offset_in_block) + u64::from(entry.atom_len)
                    <= u64::from(block.raw_len),
                "invalid atom slice"
            );
        }
        let mut codec_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut whole_hasher = blake3::Hasher::new();
        let mut total_len = 0u64;
        let batch = rayon::current_num_threads().clamp(1, 16);
        for start in (0..self.block_count).step_by(batch) {
            let decoded: Result<Vec<_>> = (start..(start + batch).min(self.block_count))
                .into_par_iter()
                .map(|bid| Ok((self.read_block_entry(bid).codec, self.decode_block(bid)?)))
                .collect();
            for (codec, raw) in decoded? {
                total_len += raw.len() as u64;
                whole_hasher.update(&raw);
                let name = match codec {
                    CODEC_RAW => "raw",
                    CODEC_ZSTD => "zstd",
                    CODEC_LZ4 => "lz4",
                    CODEC_ZSTD_DICT => "zstd+dict",
                    _ => "unknown",
                };
                *codec_counts.entry(name).or_insert(0) += 1;
            }
        }
        ensure!(total_len == self.raw_payload_bytes, "payload size mismatch");
        let actual_whole = *whole_hasher.finalize().as_bytes();
        ensure!(
            actual_whole == self.whole_hash,
            "whole-payload BLAKE3-256 verification failed"
        );

        let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
        let decode_gib_s = (self.raw_payload_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / elapsed_s;

        Ok(GoldenVerifyReport {
            atom_count: self.atom_count,
            block_count: self.block_count,
            raw_payload_bytes: self.raw_payload_bytes,
            file_bytes: self.mmap.len() as u64,
            dict_bytes: self.dict_len,
            verify_ms: elapsed_s * 1000.0,
            decode_gib_s,
            whole_payload_blake3: blake3::Hash::from(actual_whole).to_hex().to_string(),
            codec_counts,
        })
    }

    /// 3D 波線 `O(log N)` 二分探索 → 展開ゼロ DI 打ち消し → 生存ブロック合算展開（最小ブロック I/O）。
    pub fn query_wave_neighborhood(
        &self,
        target_wave_idx: u32,
        query_di: &BTreeMap<u32, i8>,
        radius: usize,
        limit: usize,
    ) -> Result<GoldenRandomQueryReport> {
        let t0 = Instant::now();
        let selection = select_candidates(
            self.atom_count,
            target_wave_idx,
            radius,
            limit,
            |i| self.read_dir(i).wave_idx,
            |i| {
                let e = self.read_dir(i);
                match_axes(
                    &self.mmap[self.di_offset..self.dict_offset],
                    e.di_start,
                    e.di_count,
                    query_di,
                )
            },
        )?;

        // 同一ブロックに載っている生存原子は 1 回の展開（または LRU キャッシュヒット）で全部切り出す！
        let mut touched_blocks: HashMap<u32, Arc<Vec<u8>>> = HashMap::new();
        let mut newly_decompressed = 0usize;
        let mut decoded_payloads = Vec::with_capacity(selection.indices.len());
        for idx in selection.indices {
            let meta = self.read_dir(idx);
            let blk = match touched_blocks.entry(meta.block_id) {
                std::collections::hash_map::Entry::Occupied(o) => Arc::clone(o.get()),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let (arc_blk, was_cached) = self.decode_block_cached(meta.block_id as usize)?;
                    if !was_cached {
                        newly_decompressed += 1;
                    }
                    v.insert(Arc::clone(&arc_blk));
                    arc_blk
                }
            };
            let s = meta.offset_in_block as usize;
            let e = s
                .checked_add(meta.atom_len as usize)
                .context("atom end overflow")?;
            ensure!(e <= blk.len(), "atom slice out of decoded block");
            decoded_payloads.push((idx, meta.wave_idx, blk[s..e].to_vec()));
        }

        Ok(GoldenRandomQueryReport {
            target_wave_idx,
            scanned_atoms: selection.scanned,
            cancelled_zero_io: selection.cancelled,
            survivors_decoded: decoded_payloads.len(),
            unique_blocks_decompressed: newly_decompressed,
            total_blocks: self.block_count,
            query_ms: t0.elapsed().as_secs_f64() * 1000.0,
            decoded_payloads,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_synthetic_looped05(path: &Path, count: usize) {
        let mut dir_buf = Vec::new();
        let mut di_buf = Vec::new();
        let mut payload_buf = Vec::new();

        for i in 0..count {
            let wave_idx = (1000 + i as u32) * 4;
            let payload = format!(
                "{{\"id\":\"atom_{i}\",\"kind\":\"struct\",\"repo\":\"axum\",\"signature\":\"pub struct RouterLayer{i}<S, T>\",\"code\":\"pub struct RouterLayer{i}<S, T> {{ inner: S, state: T }}\"}}"
            );
            let di_start = (di_buf.len() / DI_ENTRY_BYTES) as u32;
            let sign: i8 = if i % 3 == 0 { -1 } else { 1 };
            di_buf.extend_from_slice(&1u32.to_le_bytes());
            di_buf.push(sign as u8);

            let rel_off = payload_buf.len() as u64;
            payload_buf.extend_from_slice(payload.as_bytes());

            let mut e = [0u8; DIR_ENTRY_BYTES];
            e[0..4].copy_from_slice(&wave_idx.to_le_bytes());
            e[4] = 220;
            e[5] = 48;
            e[6] = 224;
            e[7] = 1;
            e[8..12].copy_from_slice(&di_start.to_le_bytes());
            e[12..20].copy_from_slice(&rel_off.to_le_bytes());
            e[20..24].copy_from_slice(&(payload.len() as u32).to_le_bytes());
            dir_buf.extend_from_slice(&e);
        }

        let index_offset = UNCOMPRESSED_HEADER_BYTES as u64;
        let di_offset = index_offset + dir_buf.len() as u64;
        let payload_offset = di_offset + di_buf.len() as u64;

        let mut hdr = [0u8; UNCOMPRESSED_HEADER_BYTES];
        hdr[0..8].copy_from_slice(LOOPED05_MAGIC);
        hdr[8..12].copy_from_slice(&LOOPED05_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&1u32.to_le_bytes());
        hdr[16..20].copy_from_slice(&(count as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&256u32.to_le_bytes());
        let flags =
            FLAG_WAVE3D_BOUSTROPHEDON | FLAG_DI_ANTISYMMETRIC | FLAG_RESIDUAL_Q | FLAG_GOLDEN_RATIO;
        hdr[24..32].copy_from_slice(&flags.to_le_bytes());
        hdr[32..40].copy_from_slice(&index_offset.to_le_bytes());
        hdr[40..48].copy_from_slice(&di_offset.to_le_bytes());
        hdr[48..56].copy_from_slice(&payload_offset.to_le_bytes());
        hdr[56..64].copy_from_slice(b"GoldRat5");

        let mut f = File::create(path).unwrap();
        f.write_all(&hdr).unwrap();
        f.write_all(&dir_buf).unwrap();
        f.write_all(&di_buf).unwrap();
        f.write_all(&payload_buf).unwrap();
    }

    #[test]
    fn pack_preserves_logical_order_when_payload_offsets_are_swapped() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("disordered.loope");
        let output = dir.path().join("packed.loope");
        write_synthetic_looped05(&source, 2);
        let mut bytes = fs::read(&source).unwrap();
        let (a, b) = bytes[UNCOMPRESSED_HEADER_BYTES..].split_at_mut(DIR_ENTRY_BYTES);
        a[12..24].swap_with_slice(&mut b[12..24]);
        fs::write(&source, bytes).unwrap();
        let raw = RawArchive::open(&source).unwrap();

        for target_block_bytes in [1024, 1] {
            compress_looped05_golden_ratio(
                &source,
                &output,
                &GoldenPackOptions {
                    profile: GoldenProfile::Fast,
                    target_block_bytes,
                    ..Default::default()
                },
            )
            .unwrap();
            let packed = GoldenRatioArchive::open(&output).unwrap();
            let mut expected_hash = blake3::Hasher::new();
            for i in 0..2 {
                expected_hash.update(raw.payload(i).unwrap());
                let wave = le32(raw.entry(i));
                let result = packed
                    .query_wave_neighborhood(wave, &BTreeMap::new(), 0, 1)
                    .unwrap();
                assert_eq!(result.decoded_payloads[0].2, raw.payload(i).unwrap());
            }
            assert_eq!(
                packed.verify_all_parallel().unwrap().whole_payload_blake3,
                expected_hash.finalize().to_hex().as_str()
            );
        }
    }

    #[test]
    fn golden_ratio_zstd_dict_and_lz4_round_trip_verify_and_zero_io_di_cancel() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let raw_loope = dir.join("raw.loope");
        write_synthetic_looped05(&raw_loope, 1500);

        for profile in [GoldenProfile::Fast, GoldenProfile::Dense] {
            let out_loope = dir.join(format!(
                "compressed_{}.loope",
                profile.name().replace('(', "_").replace(')', "")
            ));
            let pack = compress_looped05_golden_ratio(
                &raw_loope,
                &out_loope,
                &GoldenPackOptions {
                    profile,
                    target_block_bytes: 32 * 1024,
                    dict_max_bytes: 32 * 1024,
                },
            )
            .unwrap();
            assert!(
                pack.payload_ratio < 0.30,
                "expected strong wave-aligned compression, got {}",
                pack.payload_ratio
            );

            let arc = GoldenRatioArchive::open(&out_loope).unwrap();
            let ver = arc.verify_all_parallel().unwrap();
            assert_eq!(ver.atom_count, 1500);
            assert_eq!(ver.whole_payload_blake3, pack.whole_payload_blake3);

            // DI axis 1 = +1 -> cancels 1/3 of neighbors WITHOUT decompressing them!
            let query_di = BTreeMap::from([(1u32, 1i8)]);
            let q = arc
                .query_wave_neighborhood((1000 + 750) * 4, &query_di, 12, 6)
                .unwrap();
            assert!(q.cancelled_zero_io >= 7);
            assert_eq!(q.survivors_decoded, 6);
            assert!(q.unique_blocks_decompressed <= 2);
            assert!(
                std::str::from_utf8(&q.decoded_payloads[0].2)
                    .unwrap()
                    .contains("RouterLayer")
            );
        }
    }

    #[test]
    fn golden_ratio_rejects_forged_oob_and_bomb_headers_without_panic() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let forged = dir.join("forged_gr.loope");

        let mut buf = vec![0u8; GR_HEADER_BYTES + FOOTER_HASH_BYTES];
        buf[0..8].copy_from_slice(LOOPED05_MAGIC);
        buf[8..12].copy_from_slice(&LOOPED05_VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&1u32.to_le_bytes());
        buf[16..20].copy_from_slice(&u32::MAX.to_le_bytes()); // forged huge atom_count
        buf[24..32].copy_from_slice(&(FLAG_GR_BLOCKS | FLAG_GR_BLAKE3).to_le_bytes());
        buf[32..40].copy_from_slice(&(GR_HEADER_BYTES as u64).to_le_bytes());
        buf[40..48].copy_from_slice(&(GR_HEADER_BYTES as u64).to_le_bytes());
        buf[48..56].copy_from_slice(&(GR_HEADER_BYTES as u64).to_le_bytes());
        buf[56..64].copy_from_slice(&(GR_HEADER_BYTES as u64).to_le_bytes());
        buf[64..72].copy_from_slice(&(GR_HEADER_BYTES as u64).to_le_bytes());
        buf[72..76].copy_from_slice(&(512u32 * 1024).to_le_bytes()); // forged OOB dict_len
        fs::write(&forged, &buf).unwrap();

        let err = GoldenRatioArchive::open(&forged)
            .err()
            .expect("forged Golden Ratio header must fail closed");
        assert!(err.to_string().contains("corrupt") || err.to_string().contains("overflow"));
    }
}


#[cfg(test)]
mod dense_cell_tests {
    #[test]
    fn a_late_di_match_in_the_same_cell_reaches_the_selector() {
        let result = super::select_candidates(7208, 9, 3, 1,
            |n| if n == 7207 { 10 } else { 9 },
            |n| Ok(if n == 12 { None } else { Some(usize::from(n == 7206)) })).unwrap();
        assert_eq!(result.indices, [7206]);
        assert_eq!(result.cancelled, 1);
        assert_eq!(result.scanned, 7208);
    }
}
