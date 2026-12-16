//! Only export native source locations and timings. The message body can contain
//! raw OCR, including inside nested event JSON without an OCR or UID marker.
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

pub fn is_maafw_log_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let name = name.to_ascii_lowercase();
    (name.starts_with("maafw") || name.starts_with("maa."))
        && (name.ends_with(".log") || name.contains(".log."))
}

// [timestamp][level][Px...][Tx...][file][L...][function] message
// Unknown records, continuations and the first partial line of a tail are unsafe.
fn framework_metadata(line: &[u8]) -> Option<&str> {
    let line = std::str::from_utf8(line).ok()?.trim_end();
    let mut fields = line.strip_prefix('[')?.splitn(7, "][");
    let stamp = fields.next()?;
    let level = fields.next()?;
    let pid = fields.next()?.strip_prefix("Px")?;
    let tid = fields.next()?.strip_prefix("Tx")?;
    let file = fields.next()?;
    fields.next()?.strip_prefix('L')?.parse::<u32>().ok()?;
    let (function, body) = fields.next()?.split_once(']')?;
    if stamp.len() != 23
        || !stamp.bytes().all(|c| c.is_ascii_digit() || b"- :.".contains(&c))
        || level.len() != 3 || !level.bytes().all(|c| c.is_ascii_uppercase())
        || !pid.bytes().chain(tid.bytes()).all(|c| c.is_ascii_hexdigit())
        || !matches!(file.rsplit_once('.')?.1, "cpp" | "hpp" | "h" | "cc")
        || file.contains(['=', '[', ']']) || function.contains(['=', '['])
    {
        return None;
    }
    let timing = body.strip_prefix(" | leave, ").and_then(|s| s.strip_suffix("ms"));
    if timing.is_some_and(|ms| ms.parse::<u32>().is_ok()) {
        Some(line)
    } else {
        Some(&line[..line.len() - body.len()])
    }
}

pub fn copy_for_diagnostics(
    path: &Path,
    mut reader: impl Read,
    writer: &mut impl Write,
) -> io::Result<()> {
    if !is_maafw_log_path(path) {
        return io::copy(&mut reader, writer).map(|_| ());
    }
    // A single log record may contain an entire image. Bound the prefix kept in memory.
    let mut reader = BufReader::new(reader);
    let mut writer = BufWriter::new(writer);
    let mut line = Vec::new();
    while reader.by_ref().take(4096).read_until(b'\n', &mut line)? != 0 {
        if !line.ends_with(b"\n") {
            reader.skip_until(b'\n')?;
        }
        if let Some(metadata) = framework_metadata(&line) {
            writeln!(writer, "{metadata}")?;
        }
        line.clear();
    }
    writer.flush()
}
