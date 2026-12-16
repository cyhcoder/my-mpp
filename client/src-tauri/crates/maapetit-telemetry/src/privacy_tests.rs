use super::task_diagnostics::{
    build_diagnostic_logs, build_image_bundle, capture_task_end, capture_task_start,
};
use std::fs;
use std::io::{Cursor, Read};

#[test]
fn framework_privacy_masks_old_error_png_even_below_game_frame_threshold() {
    let root = std::env::temp_dir().join(format!("mxu-private-images-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    fs::create_dir(root.join("on_error")).unwrap();
    let start = capture_task_start(&root);
    let frames = [(1280, 720, 1140, 700), (640, 400, 570, 390)];
    for (width, height, _, _) in frames {
        let image = image::RgbImage::from_pixel(width, height, image::Rgb([255; 3]));
        image.save(root.join(format!("on_error/{width}.png"))).unwrap();
    }
    let bundle = build_image_bundle(capture_task_end(start), "test", 1).unwrap();
    let original = image::open(root.join("on_error/640.png")).unwrap().to_rgb8();
    fs::remove_dir_all(root).unwrap();
    assert_eq!(original.get_pixel(639, 399).0, [255; 3]);
    let mut zip = zip::ZipArchive::new(Cursor::new(bundle.buffer)).unwrap();
    for (width, height, left, top) in frames {
        let mut bytes = Vec::new();
        zip.by_name(&format!("on_error/{width}.png"))
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        let clean = image::load_from_memory(&bytes).unwrap().to_rgb8();
        assert_eq!(clean.get_pixel(left - 1, top).0, [255; 3]);
        assert_eq!(clean.get_pixel(left, top).0, [0; 3]);
        assert_eq!(clean.get_pixel(width - 1, height - 1).0, [0; 3]);
    }
}

#[test]
fn framework_privacy_rejects_unknown_headers_and_oversized_continuations() {
    let input = format!(
        "[2026-12-16 14:25:49.801][INF][Px1][Tx2][ocr_result.text=123456789][L1][predict] bad\n\
         [2026-12-16 14:25:49.802][INF][Px1][Tx2][OCRer.cpp][L2][predict]\t[text=123456789] {}\n\
         [2026-12-16 14:25:49.803][INF][Px1][Tx2][Ctrl.cpp][L3][capture] | leave, 42ms\n",
        "123456789".repeat(1000),
    );
    let mut bytes = Vec::new();
    super::copy_for_diagnostics("maafw.log".as_ref(), input.as_bytes(), &mut bytes).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    assert!(!text.contains("123456789"));
    assert!(text.contains("| leave, 42ms"));
}

#[test]
fn framework_privacy_covers_rotations_and_partial_telemetry_records() {
    let root = std::env::temp_dir().join(format!("mxu-private-logs-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    fs::create_dir(root.join("agent")).unwrap();
    let start = capture_task_start(&root);
    let names = [
        "maafw.log",
        "agent/MaaFW.bak.2026.12.16.log",
        "maafw.log.1",
        "maa.log",
    ];
    for name in names {
        fs::write(root.join(name), concat!(
            "123456789\"}]}\n",
            "[2026-12-16 14:25:49.801][TRC][Px1][Tx2][OCRer.cpp][L1][predict] [text=123456789]\n",
        )).unwrap();
    }
    fs::write(root.join("client.log"), "normal diagnostic").unwrap();
    let raw_bytes = names
        .iter()
        .map(|name| fs::metadata(root.join(name)).unwrap().len())
        .sum::<u64>();
    let mut selection = capture_task_end(start);
    let logs = build_diagnostic_logs(&mut selection);
    drop(selection);
    fs::remove_dir_all(root).unwrap();
    assert_eq!(logs.selected_raw_bytes, raw_bytes + "normal diagnostic".len() as u64);
    for name in names {
        let log = logs.entries.iter().find(|entry| entry.source == name).unwrap();
        assert!(!log.content.contains("123456789"), "raw OCR in {name}");
        assert!(log.content.contains("OCRer.cpp"));
    }
    assert!(logs.entries.iter().any(|entry| entry.content == "normal diagnostic"));
}
