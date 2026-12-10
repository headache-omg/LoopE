use anyhow::{Context, Result, bail, ensure};
use loope::golden_ratio::{
    GoldenPackOptions, GoldenProfile, GoldenRatioArchive, RawArchive, StorageCoord, build_atoms,
    compress_looped05_golden_ratio, compressed_flag,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

pub fn info(path: &Path, compressed: bool) -> Result<Value> {
    let (domain, atoms, blocks) = if compressed {
        let db = GoldenRatioArchive::open(path)?;
        (db.domain_kind, db.atom_count, db.block_count)
    } else {
        let db = RawArchive::open(path)?;
        (db.domain_kind, db.atom_count, 0)
    };
    Ok(
        json!({"format":"LOOPED05","version":5,"codename":"Golden Ratio","compressed":compressed,
        "domain_kind":domain,"atom_count":atoms,"block_count":blocks,"wave_dim":256,"file_bytes":path.metadata()?.len()}),
    )
}

pub fn command(cmd: &str, args: &[String]) -> Result<Value> {
    match (cmd, args) {
        ("golden-build", [kind, input, output]) => {
            let domain = match kind.as_str() {
                "code" => 1,
                "lex" => 2,
                "unified" => 3,
                _ => bail!("expected code, lex, or unified"),
            };
            let count = build_atoms(Path::new(input), Path::new(output), domain)?;
            Ok(json!({"output":output,"atom_count":count,"format":"LOOPED05"}))
        }
        ("golden-pack", [input, output, ..]) if args.len() <= 3 => {
            let profile = args
                .get(2)
                .map(|s| GoldenProfile::parse(s))
                .transpose()?
                .unwrap_or(GoldenProfile::Dense);
            Ok(serde_json::to_value(compress_looped05_golden_ratio(
                Path::new(input),
                Path::new(output),
                &GoldenPackOptions {
                    profile,
                    ..Default::default()
                },
            )?)?)
        }
        ("golden-verify", [input]) => Ok(serde_json::to_value(
            GoldenRatioArchive::open(Path::new(input))?.verify_all_parallel()?,
        )?),
        ("golden-query", [input, coord, rest @ ..]) => query(Path::new(input), coord, rest),
        _ => bail!("invalid arguments for {cmd}; see loope-compile --help"),
    }
}

fn query(path: &Path, coord: &str, args: &[String]) -> Result<Value> {
    let coords = coord
        .split(',')
        .map(|s| s.trim().parse::<u8>())
        .collect::<Result<Vec<_>, _>>()?;
    let [x, y, z]: [u8; 3] = coords
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected X,Y,Z in 0..255"))?;
    let wave = StorageCoord { x, y, z }.wave_index();
    let mut axes = BTreeMap::new();
    let mut radius = 48;
    let mut limit = 5;
    let mut it = args.iter();
    while let Some(opt) = it.next() {
        let value = it
            .next()
            .with_context(|| format!("missing value for {opt}"))?;
        match opt.as_str() {
            "--radius" => radius = value.parse()?,
            "--limit" => {
                limit = value.parse()?;
                ensure!(limit > 0, "limit must be positive");
            }
            "--di" => {
                let (axis, sign) = value.split_once(':').context("expected --di AXIS:SIGN")?;
                let sign: i8 = sign.parse()?;
                ensure!(matches!(sign, -1 | 1), "DI sign must be +1 or -1");
                ensure!(
                    axes.insert(axis.parse::<u32>()?, sign).is_none(),
                    "duplicate DI axis {axis}"
                );
            }
            _ => bail!("unknown option {opt}"),
        }
    }
    let report = match compressed_flag(path)? {
        Some(true) => {
            GoldenRatioArchive::open(path)?.query_wave_neighborhood(wave, &axes, radius, limit)?
        }
        Some(false) => RawArchive::open(path)?.query(wave, &axes, radius, limit)?,
        None => bail!("golden-query requires a LOOPED05 database"),
    };
    let mut hits = Vec::new();
    for (atom, index, bytes) in report.decoded_payloads {
        hits.push(json!({"atom":atom,"wave_idx":index,"payload":serde_json::from_slice::<Value>(&bytes)?}));
    }
    Ok(
        json!({"status":if hits.is_empty() {"Break"} else {"Output"}, "wave_idx":wave,"hits":hits,
        "examined":report.scanned_atoms, "di_rejected":report.cancelled_zero_io,
        "blocks_decoded":report.unique_blocks_decompressed, "total_blocks":report.total_blocks}),
    )
}
