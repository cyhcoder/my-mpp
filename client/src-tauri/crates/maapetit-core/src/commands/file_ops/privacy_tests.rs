use super::*;
use std::io::{Cursor, Read};

#[test]
fn framework_privacy_whole_and_tail_never_copy_raw_ocr() {
    let root = std::env::temp_dir().join(format!("mxu-private-export-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let _cleanup = TempExportDir(root.clone());
    let name = "maafw.bak.2026.12.16-14.25.49.801.log";
    let path = root.join(name);
    let raw = concat!(
        "[2026-12-16 14:25:49.801][TRC][Px1][Tx2][Ctrl.cpp][L100][Ctrl::screencap] | leave, 26ms\r\n",
        "[2026-12-16 14:25:49.802][WRN][Px1][Tx2][OCRer.cpp][L191][OCRer::predict] [ocr_result.text=[\"UID 123456789\"]]\n",
        "[2026-12-16 14:25:49.803][INF][Px1][Tx2][Event.cpp][L21][emit] [details={\"text\":\"123456789\"}]\n",
        "{\"hits\":[{\"text\":\"123456789\"}]}\n",
    );
    std::fs::write(&path, raw).unwrap();
    let entry = ExportEntry {
        source_path: path.clone(),
        archive_name: format!("agent/{name}"),
    };
    let mut output = Vec::new();
    let mut archive = BudgetedZip::new(Cursor::new(&mut output));
    assert!(matches!(archive.add_log_or_tail(&entry, MAX_ARCHIVE_BYTES), LogFit::Whole));
    // Force a cut in the first record, exercising the actual tail writer separately.
    let limit = archive.used_bytes() + MIN_LOG_TAIL_BYTES + 1024;
    assert!(archive.add_log_tail(&entry, MIN_LOG_TAIL_BYTES, limit).unwrap());
    archive.finish("test").unwrap();
    let mut zip = zip::ZipArchive::new(Cursor::new(output)).unwrap();
    for key in [entry.archive_name.clone(), tail_archive_name(&entry.archive_name)] {
        let mut text = String::new();
        zip.by_name(&key).unwrap().read_to_string(&mut text).unwrap();
        assert!(!text.contains("123456789"), "raw OCR in {key}");
        assert!(text.contains("OCRer.cpp"));
        if key == entry.archive_name {
            assert!(text.contains("| leave, 26ms"));
        }
    }
    assert_eq!(std::fs::read_to_string(path).unwrap(), raw);
}
