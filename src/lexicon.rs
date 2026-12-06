//! 語彙地図（`loope-lexsort` が作る `lexicon.bin`）を D 次元ベクトルとして使う実験用の仕組み。
//!
//! 環境変数 `LOOPE_LEXICON` に地図のパスを指定すると、`compute_f32_vector` は特徴ハッシュを
//! 各次元へ散らす代わりに、各特徴の地図上の座標を重み付きで足し合わせたベクトルを返す。
//! `LOOPE_LEXICON_MODE`:
//! - `lex`: 地図の座標だけを使う（地図に無い特徴は無視する）。D は地図の軸数以上にする
//! - `hybrid`（既定）: 先頭 k 次元に地図の座標、残りの D−k 次元に従来の特徴ハッシュを入れ、
//!   それぞれ正規化してから全体を正規化する（両者を同じ重みで混ぜる）
//!
//! コンパイル時とクエリ時で同じ地図・同じモードを使うこと（違うとベクトルの意味が合わない）。

use std::collections::HashMap;
use std::fs;
use std::io;
use std::sync::OnceLock;

use crate::knowledge::normalize_f32;

const MAGIC: &[u8; 8] = b"LXMAP001";
/// 座標は [-2^19, 2^19) の整数。これを [-1, 1) に縮める。
const COORD_SCALE: f64 = 1.0 / (1 << 19) as f64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LexiconMode {
    Lex,
    Hybrid,
}

pub struct Lexicon {
    pub k: usize,
    pub mode: LexiconMode,
    coords: HashMap<u64, Box<[f32]>>,
}

impl Lexicon {
    pub fn load(path: &str, mode: LexiconMode) -> io::Result<Self> {
        let b = fs::read(path)?;
        if b.len() < 20 || &b[..8] != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a LXMAP001 lexicon"));
        }
        let k = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        let count = u64::from_le_bytes(b[12..20].try_into().unwrap()) as usize;
        let rec = 8 + 4 * k;
        if b.len() != 20 + rec * count {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "lexicon size mismatch"));
        }
        let mut coords = HashMap::with_capacity(count);
        for r in b[20..].chunks_exact(rec) {
            let h = u64::from_le_bytes(r[..8].try_into().unwrap());
            let v: Box<[f32]> = r[8..]
                .chunks_exact(4)
                .map(|c| (f64::from(i32::from_le_bytes(c.try_into().unwrap())) * COORD_SCALE) as f32)
                .collect();
            coords.insert(h, v);
        }
        Ok(Self { k, mode, coords })
    }

    pub fn len(&self) -> usize {
        self.coords.len()
    }

    pub fn is_empty(&self) -> bool {
        self.coords.is_empty()
    }

    /// 重み付き特徴群からベクトルを作る。`hashed` は従来の特徴ハッシュ方式（ハイブリッドの残り次元用）。
    pub fn vector(
        &self,
        weighted_features: &[(u64, f64)],
        dimensions: usize,
        hashed: impl Fn(&[(u64, f64)], usize) -> Vec<f32>,
    ) -> Vec<f32> {
        let k = self.k.min(dimensions);
        let mut lex = vec![0.0_f64; k];
        for &(h, w) in weighted_features {
            if !w.is_finite() || w == 0.0 {
                continue;
            }
            if let Some(c) = self.coords.get(&h) {
                for (a, &x) in lex.iter_mut().zip(c.iter()) {
                    *a += w * f64::from(x);
                }
            }
        }
        let mut lex: Vec<f32> = lex.into_iter().map(|v| v as f32).collect();
        normalize_f32(&mut lex);
        let mut out = vec![0.0_f32; dimensions];
        out[..k].copy_from_slice(&lex);
        if self.mode == LexiconMode::Hybrid && dimensions > k {
            let rest = hashed(weighted_features, dimensions - k);
            out[k..].copy_from_slice(&rest);
        }
        normalize_f32(&mut out);
        out
    }
}

/// `LOOPE_LEXICON` で指定された地図（無ければ `None`）。読めないときは起動時に止める。
pub fn global() -> Option<&'static Lexicon> {
    static LEX: OnceLock<Option<Lexicon>> = OnceLock::new();
    LEX.get_or_init(|| {
        let path = std::env::var("LOOPE_LEXICON").ok().filter(|p| !p.is_empty())?;
        let mode = match std::env::var("LOOPE_LEXICON_MODE").as_deref() {
            Ok("lex") => LexiconMode::Lex,
            Ok("hybrid") | Err(_) => LexiconMode::Hybrid,
            Ok(other) => panic!("LOOPE_LEXICON_MODE must be lex or hybrid, got {other}"),
        };
        let lex = Lexicon::load(&path, mode)
            .unwrap_or_else(|e| panic!("cannot load LOOPE_LEXICON={path}: {e}"));
        eprintln!("lexicon: {path} ({} features x {} axes, {:?})", lex.len(), lex.k, mode);
        Some(lex)
    })
    .as_ref()
}
