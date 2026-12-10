//! 語彙地図（`loope-lexsort` が作る `lexicon.bin` / `LXMAP001`）を D 次元ベクトルと
//! 非 Top-K 意味的入口検索（多バンド SimHash 転置索引）へ接続するモジュール。
//!
//! 環境変数:
//! - `LOOPE_LEXICON`: `LXMAP001` 地図ファイルパス（未設定時は既定動作を一切変えない）
//! - `LOOPE_LEXICON_MODE`:
//!   - `hybrid`（既定）: 先頭 `k` 次元に地図の座標、残りの `D - k` 次元に従来の特徴ハッシュを配置。
//!     地図に存在する特徴の重み比率（`lex_cov`）に応じて地図成分をスケーリングして混ぜる。
//!   - `lex`: 地図の座標だけを使う（`D >= k`）。
//! - `LOOPE_LEXICON_WEIGHT`: `hybrid` 時の地図成分の基本重み係数（既定 `0.65`）。
//! - `LOOPE_LEXICON_LEGACY_NORM=1`: 旧仕様の 1:1 固定正規化合成を使う（比較用）。
//! - `LOOPE_LEXICON_ENTRY`: `"1"` / `"on"` / `"true"` でコンパイル時 `TAG_LEX_BAND` 焼き込みと
//!   推論時第 1 段意味的入口ルーティングを有効化（`"0"` で明示無効化）。
//!
//! 読み込み設計:
//! - ソート済み `LXMAP001` はヘッダ 20B と最大 1,024 点のピボット表（約 16 KB）のみ RAM 常駐し、
//!   推論時はオンデマンド二分探索（`read_at`）で O(log V) 参照する（起動 ~0.1 ms・省メモリ）。
//! - コンパイル時（数万ノードの一括ベクトル化）のみ `preload_ram()` で RAM キャッシュへ昇格できる。

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
#[cfg(not(unix))]
use std::io::{Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(not(unix))]
use std::sync::Mutex;
use std::sync::OnceLock;

use crate::knowledge::normalize_f32;

const MAGIC: &[u8; 8] = b"LXMAP001";
const HEADER_BYTES: u64 = 20;
const PIVOT_TARGET_COUNT: usize = 1024;
/// 座標は [-2^19, 2^19) の整数。これを [-1, 1) に縮める。
const COORD_SCALE: f64 = 1.0 / (1 << 19) as f64;

/// 語彙地図 SimHash バンド用の特徴ハッシュ下位 4 bit タグ（`TAG_INTENT=12` の次）。
pub const TAG_LEX_BAND: u64 = 13;
/// 語彙地図 SimHash のバンド数（決定論的・固定超平面）。
pub const LEX_SIMHASH_BANDS: usize = 32;
/// 1 バンドあたりの超平面ビット数（9 bit = 512 セル/バンド）。
pub const LEX_SIMHASH_BITS: usize = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LexiconMode {
    Lex,
    Hybrid,
}

enum LexiconBacking {
    OnDemand {
        #[cfg(unix)]
        file: File,
        #[cfg(not(unix))]
        file: Mutex<File>,
        count: usize,
        rec_size: usize,
        pivots: Vec<(u64, usize)>,
        ram_cache: OnceLock<HashMap<u64, Box<[f32]>>>,
    },
    Memory(HashMap<u64, Box<[f32]>>),
}

pub struct Lexicon {
    pub k: usize,
    pub mode: LexiconMode,
    pub lex_weight: f32,
    pub legacy_norm: bool,
    count: usize,
    backing: LexiconBacking,
}

impl Lexicon {
    /// `LXMAP001` 語彙地図を開く。ソート済みの大ファイルはオンデマンド二分探索モードで即座に開く。
    pub fn load(path: &str, mode: LexiconMode) -> io::Result<Self> {
        let lex_weight = std::env::var("LOOPE_LEXICON_WEIGHT")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|x| x.is_finite())
            .map(|x| x.clamp(0.05, 4.0))
            .unwrap_or(0.65);
        let legacy_norm = std::env::var("LOOPE_LEXICON_LEGACY_NORM").as_deref() == Ok("1");
        Self::load_with_options(path, mode, lex_weight, legacy_norm)
    }

    pub fn load_with_options(
        path: &str,
        mode: LexiconMode,
        lex_weight: f32,
        legacy_norm: bool,
    ) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < HEADER_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a LXMAP001 lexicon",
            ));
        }
        let mut hdr = [0_u8; 20];
        file.read_exact(&mut hdr)?;
        if &hdr[..8] != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a LXMAP001 lexicon",
            ));
        }
        let k = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let count = u64::from_le_bytes(hdr[12..20].try_into().unwrap()) as usize;
        let rec_size = 8 + 4 * k;
        let expected_len = HEADER_BYTES
            .checked_add((rec_size as u64).saturating_mul(count as u64))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "lexicon size overflow"))?;
        if file_len != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "lexicon size mismatch",
            ));
        }

        // 小規模地図（<= 2048 語）は即座に RAM ロード。大規模地図はピボット構築してオンデマンド化。
        if count <= 2048 {
            let mut body = vec![0_u8; rec_size * count];
            file.read_exact(&mut body)?;
            let map = parse_all_records(&body, k, rec_size, count);
            return Ok(Self {
                k,
                mode,
                lex_weight,
                legacy_norm,
                count,
                backing: LexiconBacking::Memory(map),
            });
        }

        let step = (count / PIVOT_TARGET_COUNT).max(1);
        let mut pivots = Vec::with_capacity(PIVOT_TARGET_COUNT + 2);
        let mut prev_h = 0_u64;
        let mut sorted_ok = true;
        let mut idx = 0_usize;
        while idx < count {
            let h = read_hash_at(&file, HEADER_BYTES + (idx * rec_size) as u64)?;
            if !pivots.is_empty() && h < prev_h {
                sorted_ok = false;
                break;
            }
            prev_h = h;
            pivots.push((h, idx));
            idx = idx.saturating_add(step);
        }
        if sorted_ok && pivots.last().is_some_and(|&(_, last_idx)| last_idx + 1 < count) {
            let last_idx = count - 1;
            let h = read_hash_at(&file, HEADER_BYTES + (last_idx * rec_size) as u64)?;
            if h < prev_h {
                sorted_ok = false;
            } else {
                pivots.push((h, last_idx));
            }
        }

        if !sorted_ok {
            let mut body = vec![0_u8; rec_size * count];
            read_exact_at_file(&file, HEADER_BYTES, &mut body)?;
            let map = parse_all_records(&body, k, rec_size, count);
            return Ok(Self {
                k,
                mode,
                lex_weight,
                legacy_norm,
                count,
                backing: LexiconBacking::Memory(map),
            });
        }

        Ok(Self {
            k,
            mode,
            lex_weight,
            legacy_norm,
            count,
            backing: LexiconBacking::OnDemand {
                #[cfg(unix)]
                file,
                #[cfg(not(unix))]
                file: Mutex::new(file),
                count,
                rec_size,
                pivots,
                ram_cache: OnceLock::new(),
            },
        })
    }

    /// コンパイル時など大量参照を行う前に、オンデマンド地図を RAM キャッシュへ展開して高速化する。
    pub fn preload_ram(&self) {
        if let LexiconBacking::OnDemand {
            file,
            count,
            rec_size,
            ram_cache,
            ..
        } = &self.backing
        {
            let _ = ram_cache.get_or_init(|| {
                let mut body = vec![0_u8; (*rec_size) * (*count)];
                #[cfg(unix)]
                let ok = file.read_exact_at(&mut body, HEADER_BYTES).is_ok();
                #[cfg(not(unix))]
                let ok = {
                    let mut guard = file.lock().unwrap();
                    guard.seek(SeekFrom::Start(HEADER_BYTES)).is_ok()
                        && guard.read_exact(&mut body).is_ok()
                };
                if ok {
                    parse_all_records(&body, self.k, *rec_size, *count)
                } else {
                    HashMap::new()
                }
            });
        }
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// 特徴ハッシュ `hash` の語彙地図座標（長さ `k`）を取得する。
    pub fn lookup_coords(&self, hash: u64) -> Option<Vec<f32>> {
        match &self.backing {
            LexiconBacking::Memory(map) => map.get(&hash).map(|s| s.to_vec()),
            LexiconBacking::OnDemand {
                file,
                count,
                rec_size,
                pivots,
                ram_cache,
            } => {
                if let Some(map) = ram_cache.get() {
                    return map.get(&hash).map(|s| s.to_vec());
                }
                if *count == 0 {
                    return None;
                }
                // ピボット表から二分探索区間を O(log P) で絞る
                let p_idx = pivots.partition_point(|&(ph, _)| ph < hash);
                let mut lo = if p_idx == 0 {
                    0
                } else {
                    pivots[p_idx - 1].1
                };
                let mut hi = if p_idx < pivots.len() {
                    pivots[p_idx].1 + 1
                } else {
                    *count
                };
                let mut key_buf = [0_u8; 8];
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let off = HEADER_BYTES + (mid * *rec_size) as u64;
                    #[cfg(unix)]
                    {
                        if file.read_exact_at(&mut key_buf, off).is_err() {
                            return None;
                        }
                    }
                    #[cfg(not(unix))]
                    {
                        let mut guard = file.lock().unwrap();
                        if guard.seek(SeekFrom::Start(off)).is_err()
                            || guard.read_exact(&mut key_buf).is_err()
                        {
                            return None;
                        }
                    }
                    let mid_h = u64::from_le_bytes(key_buf);
                    if mid_h == hash {
                        let mut raw = vec![0_u8; 4 * self.k];
                        #[cfg(unix)]
                        {
                            if file.read_exact_at(&mut raw, off + 8).is_err() {
                                return None;
                            }
                        }
                        #[cfg(not(unix))]
                        {
                            let mut guard = file.lock().unwrap();
                            if guard.seek(SeekFrom::Start(off + 8)).is_err()
                                || guard.read_exact(&mut raw).is_err()
                            {
                                return None;
                            }
                        }
                        let v: Vec<f32> = raw
                            .chunks_exact(4)
                            .map(|c| {
                                (f64::from(i32::from_le_bytes(c.try_into().unwrap())) * COORD_SCALE)
                                    as f32
                            })
                            .collect();
                        return Some(v);
                    } else if mid_h < hash {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                None
            }
        }
    }

    /// 特徴ハッシュが語彙地図に存在するかを O(log V) で返す。
    pub fn contains(&self, hash: u64) -> bool {
        match &self.backing {
            LexiconBacking::Memory(map) => map.contains_key(&hash),
            LexiconBacking::OnDemand { ram_cache, .. } => {
                if let Some(map) = ram_cache.get() {
                    return map.contains_key(&hash);
                }
                self.lookup_coords(hash).is_some()
            }
        }
    }

    /// 重み付き特徴群から純粋な `k` 軸語彙地図ベクトル（L2 正規化済み）と
    /// 地図ヒット重み比率 `lex_cov`（0.0..=1.0）を計算する。
    pub fn lex_subvector(&self, weighted_features: &[(u64, f64)]) -> (Vec<f32>, f32) {
        let mut lex = vec![0.0_f64; self.k];
        let mut total_w = 0.0_f64;
        let mut matched_w = 0.0_f64;

        match &self.backing {
            LexiconBacking::Memory(map) => {
                for &(h, w) in weighted_features {
                    if !w.is_finite() || w == 0.0 {
                        continue;
                    }
                    let aw = w.abs();
                    total_w += aw;
                    if let Some(c) = map.get(&h) {
                        matched_w += aw;
                        for (a, &x) in lex.iter_mut().zip(c.iter()) {
                            *a += w * f64::from(x);
                        }
                    }
                }
            }
            LexiconBacking::OnDemand { ram_cache, .. } => {
                if let Some(map) = ram_cache.get() {
                    for &(h, w) in weighted_features {
                        if !w.is_finite() || w == 0.0 {
                            continue;
                        }
                        let aw = w.abs();
                        total_w += aw;
                        if let Some(c) = map.get(&h) {
                            matched_w += aw;
                            for (a, &x) in lex.iter_mut().zip(c.iter()) {
                                *a += w * f64::from(x);
                            }
                        }
                    }
                } else {
                    for &(h, w) in weighted_features {
                        if !w.is_finite() || w == 0.0 {
                            continue;
                        }
                        let aw = w.abs();
                        total_w += aw;
                        if let Some(c) = self.lookup_coords(h) {
                            matched_w += aw;
                            for (a, &x) in lex.iter_mut().zip(c.iter()) {
                                *a += w * f64::from(x);
                            }
                        }
                    }
                }
            }
        }

        let cov = if total_w > 0.0 {
            (matched_w / total_w).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let mut out: Vec<f32> = lex.into_iter().map(|v| v as f32).collect();
        normalize_f32(&mut out);
        (out, cov)
    }

    /// 重み付き特徴群から `D` 次元ベクトルを作る。`hashed` は従来の特徴ハッシュ方式（ハイブリッドの残り次元用）。
    pub fn vector(
        &self,
        weighted_features: &[(u64, f64)],
        dimensions: usize,
        hashed: impl Fn(&[(u64, f64)], usize) -> Vec<f32>,
    ) -> Vec<f32> {
        let k = self.k.min(dimensions);
        let (lex_full, lex_cov) = self.lex_subvector(weighted_features);
        let mut out = vec![0.0_f32; dimensions];

        if self.mode == LexiconMode::Hybrid && dimensions > k {
            let scale = if self.legacy_norm {
                1.0_f32
            } else {
                // 地図カバー率に応じて語彙地図成分をスケーリングし、
                // 地図外語ばかりの文で 1 語の一般語が全体 50% を乗っ取るのを防ぐ
                self.lex_weight * lex_cov.sqrt()
            };
            if scale > 0.0 {
                for (dst, &src) in out[..k].iter_mut().zip(lex_full[..k].iter()) {
                    *dst = src * scale;
                }
            }
            let rest = hashed(weighted_features, dimensions - k);
            out[k..].copy_from_slice(&rest);
        } else {
            out[..k].copy_from_slice(&lex_full[..k]);
        }
        normalize_f32(&mut out);
        out
    }
}

fn parse_all_records(body: &[u8], k: usize, rec_size: usize, count: usize) -> HashMap<u64, Box<[f32]>> {
    let mut coords = HashMap::with_capacity(count);
    for r in body.chunks_exact(rec_size) {
        let h = u64::from_le_bytes(r[..8].try_into().unwrap());
        let v: Box<[f32]> = r[8..]
            .chunks_exact(4)
            .map(|c| (f64::from(i32::from_le_bytes(c.try_into().unwrap())) * COORD_SCALE) as f32)
            .collect();
        debug_assert_eq!(v.len(), k);
        coords.insert(h, v);
    }
    coords
}

fn read_hash_at(file: &File, offset: u64) -> io::Result<u64> {
    let mut buf = [0_u8; 8];
    read_exact_at_file(file, offset, &mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

#[cfg(unix)]
fn read_exact_at_file(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<()> {
    file.read_exact_at(buf, offset)
}

#[cfg(not(unix))]
fn read_exact_at_file(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<()> {
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// 語彙地図ベクトル（`k` 次元）から、決定論的な多バンド SimHash 特徴ハッシュ（`TAG_LEX_BAND=13`）を生成する。
///
/// 各バンドは `LEX_SIMHASH_BITS` 本の固定 `±1` 超平面による符号パターン（512 セル）を表し、
/// 既存の `O(log M)` 転置索引で非 Top-K・オンデマンドのまま意味近傍ノードを入口回収できる。
pub fn simhash_bands(lex_vec: &[f32]) -> Vec<u64> {
    if lex_vec.is_empty() {
        return Vec::new();
    }
    let norm_sq: f32 = lex_vec.iter().map(|&x| x * x).sum();
    if norm_sq <= 1e-12 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(LEX_SIMHASH_BANDS);
    for band in 0..LEX_SIMHASH_BANDS {
        let mut sig: u64 = 0;
        for bit in 0..LEX_SIMHASH_BITS {
            let mut dot = 0.0_f64;
            let plane_seed = 0x4C45_5842_414E_4431_u64
                ^ ((band as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((bit as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            // 64 次元ごとに 1 回の splitmix64 で ±1 符号マスクを供給（高速・完全決定論）
            for (chunk_idx, chunk) in lex_vec.chunks(64).enumerate() {
                let bits = splitmix64(plane_seed ^ ((chunk_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB)));
                for (j, &v) in chunk.iter().enumerate() {
                    if ((bits >> j) & 1) == 0 {
                        dot += f64::from(v);
                    } else {
                        dot -= f64::from(v);
                    }
                }
            }
            if dot >= 0.0 {
                sig |= 1_u64 << bit;
            }
        }
        let h_raw = splitmix64(
            0x7369_6D68_6173_6831_u64
                ^ ((band as u64) << 24)
                ^ sig
                ^ ((lex_vec.len() as u64) << 40),
        );
        out.push((h_raw & !0x000F) | TAG_LEX_BAND);
    }
    out
}

/// 語彙地図の入口検索（`LOOPE_LEXICON_ENTRY`）が環境変数で明示的に有効化されているかを返す。
pub fn entry_routing_enabled() -> bool {
    matches!(
        std::env::var("LOOPE_LEXICON_ENTRY").as_deref(),
        Ok("1" | "on" | "true" | "yes")
    )
}

/// 語彙地図の入口検索が環境変数で明示的に無効化されているかを返す。
pub fn entry_routing_disabled() -> bool {
    matches!(
        std::env::var("LOOPE_LEXICON_ENTRY").as_deref(),
        Ok("0" | "off" | "false" | "no")
    )
}

/// `LOOPE_LEXICON` で指定された地図（無ければ `None`）。読めないときは起動時に止める。
pub fn global() -> Option<&'static Lexicon> {
    static LEX: OnceLock<Option<Lexicon>> = OnceLock::new();
    LEX.get_or_init(|| {
        let path = std::env::var("LOOPE_LEXICON")
            .ok()
            .filter(|p| !p.is_empty())?;
        let mode = match std::env::var("LOOPE_LEXICON_MODE").as_deref() {
            Ok("lex") => LexiconMode::Lex,
            Ok("hybrid") | Err(_) => LexiconMode::Hybrid,
            Ok(other) => panic!("LOOPE_LEXICON_MODE must be lex or hybrid, got {other}"),
        };
        let lex = Lexicon::load(&path, mode)
            .unwrap_or_else(|e| panic!("cannot load LOOPE_LEXICON={path}: {e}"));
        eprintln!(
            "lexicon: {path} ({} features x {} axes, {:?}, weight={:.2})",
            lex.len(),
            lex.k,
            mode,
            lex.lex_weight
        );
        Some(lex)
    })
    .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn simhash_bands_preserve_similarity_and_determinism() {
        let mut a = vec![0.0_f32; 128];
        let mut b = vec![0.0_f32; 128];
        let mut c = vec![0.0_f32; 128];
        for i in 0..128 {
            a[i] = ((i as f32 * 0.37).sin()).clamp(-1.0, 1.0);
            b[i] = a[i] + if i % 7 == 0 { 0.12 } else { -0.04 };
            c[i] = -a[i];
        }
        let ba = simhash_bands(&a);
        let ba2 = simhash_bands(&a);
        let bb = simhash_bands(&b);
        let bc = simhash_bands(&c);
        assert_eq!(ba.len(), LEX_SIMHASH_BANDS);
        assert_eq!(ba, ba2);
        assert!(ba.iter().all(|h| (h & 0x000F) == TAG_LEX_BAND));

        let same_ab = ba.iter().zip(bb.iter()).filter(|(x, y)| x == y).count();
        let same_ac = ba.iter().zip(bc.iter()).filter(|(x, y)| x == y).count();
        assert!(same_ab > same_ac, "near vectors should collide more: {same_ab} vs {same_ac}");
    }

    #[test]
    fn ondemand_sorted_lexicon_lookup_matches_ram_cache() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("loope_lex_ondemand_{}.bin", std::process::id()));
        let k = 8_usize;
        let count = 2500_usize;
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(MAGIC).unwrap();
            f.write_all(&(k as u32).to_le_bytes()).unwrap();
            f.write_all(&(count as u64).to_le_bytes()).unwrap();
            for i in 0..count {
                let h = ((i as u64) * 17 + 5) & !0x000F | 3;
                f.write_all(&h.to_le_bytes()).unwrap();
                for axis in 0..k {
                    let val = (((i * 31 + axis * 13) % 1000) as i32 - 500) * 500;
                    f.write_all(&val.to_le_bytes()).unwrap();
                }
            }
        }
        let lex = Lexicon::load_with_options(path.to_str().unwrap(), LexiconMode::Hybrid, 0.65, false).unwrap();
        let probe_h = ((1234_u64) * 17 + 5) & !0x000F | 3;
        let ondemand = lex.lookup_coords(probe_h).expect("ondemand hit");
        assert!(lex.lookup_coords(probe_h + 1).is_none());
        lex.preload_ram();
        let cached = lex.lookup_coords(probe_h).expect("cached hit");
        assert_eq!(ondemand, cached);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn hybrid_vector_scales_lex_component_by_coverage() {
        let mut map = HashMap::new();
        map.insert(103_u64, vec![1.0_f32; 8].into_boxed_slice());
        let lex = Lexicon {
            k: 8,
            mode: LexiconMode::Hybrid,
            lex_weight: 0.65,
            legacy_norm: false,
            count: 1,
            backing: LexiconBacking::Memory(map),
        };
        let dummy_hash = |_feats: &[(u64, f64)], rem: usize| {
            let mut v = vec![0.0_f32; rem];
            v[0] = 1.0;
            v
        };
        // 地図カバー率 100% vs 10% で先頭 k 次元のノルム比率が単調に下がること
        let v_full = lex.vector(&[(103, 1.0)], 16, dummy_hash);
        let v_low = lex.vector(&[(103, 1.0), (203, 9.0)], 16, dummy_hash);
        let full_lex_energy: f32 = v_full[..8].iter().map(|x| x * x).sum();
        let low_lex_energy: f32 = v_low[..8].iter().map(|x| x * x).sum();
        assert!(
            full_lex_energy > low_lex_energy * 3.0,
            "low coverage should attenuate lex energy: full={full_lex_energy} low={low_lex_energy}"
        );
    }
}
