use loope::vector_compiler::{ArticleCodec, compile};
use std::io::{self, BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [jsqnl, source, output, count] = args.as_slice() else {
        return Err("usage: loope-vector JSQNL INPUT.jsqnl OUTPUT.loope CATEGORY_COUNT".into());
    };
    let source = Path::new(source);
    let output = Path::new(output);
    if source.extension().is_none_or(|ext| ext != "jsqnl")
        || output.extension().is_none_or(|ext| ext != "loope")
    {
        return Err("input must end in .jsqnl and output in .loope".into());
    }
    let count: usize = count.to_str().ok_or("invalid category count")?.parse()?;
    if count == 0 {
        return Err("category count must be positive".into());
    }
    let mut reader = Command::new(jsqnl)
        .arg("exec")
        .arg(source)
        .arg("SELECT archive_row, name, description, abstract, main_entity, additional_entities, url, license, in_language FROM enwiki;")
        .stdout(Stdio::piped())
        .spawn()?;
    let stdout = reader.stdout.take().expect("piped stdout");
    let rows = BufReader::new(stdout)
        .lines()
        .enumerate()
        .map(|(index, line)| {
            serde_json::from_str(&line?).map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("JSQNL output row {}: {error}", index + 1),
                )
            })
        });
    let result = compile(rows, &source.to_string_lossy(), count);
    if result.is_err() {
        let _ = reader.kill();
    }
    let status = reader.wait()?;
    let (database, report) = result?;
    if !status.success() {
        return Err(format!("JSQNL exited with {status}").into());
    }
    database.save(output, &ArticleCodec)?;
    serde_json::to_writer_pretty(io::stdout().lock(), &report)?;
    println!();
    Ok(())
}
