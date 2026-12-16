"""Offline checks for guarded pond catch pages, using the real catch OCR parser."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from maapetit.agent import fishing_vision as vision
from maapetit.agent.daily.runtime import OCRHit
from maapetit.agent.inland_recovery import PondFrameChanged
from maapetit.agent.task_control import TaskStopped

from ._fishing_fakes import FakeFishingVision, FakeRuntime, make_blank_frame


def texts(*labels):
    return [OCRHit(text, (440, 580, 240, 28)) for text in labels]


def finish(runtime, page, detect, **kwargs):
    return vision.finish_catch_dialogue(
        runtime, FakeFishingVision(), detect, dialogue_frame=page, recognize_name=True, guard_pages=True, **kwargs,
    )


@pytest.mark.parametrize("switch", ["capture", "ocr"])
def test_catch_receipt_cannot_authorize_a_new_ordinary_dialogue(switch):
    first, other = make_blank_frame(), make_blank_frame()
    other[570:600, 490:660] = 160
    runtime = FakeRuntime(frames=[other if switch == "capture" else first])

    def ocr(roi, frame):
        if roi == vision.FULL_ROI:
            runtime.frames = [other]
        return texts("钓到了草鱼。" if frame is first else "今天过得怎么样？")

    runtime.ocr_fn = ocr
    info = finish(runtime, first, lambda _: None if runtime.pressed_keys else SimpleNamespace(kind="waiting"))
    assert not runtime.pressed_keys
    assert info == vision.CatchOcrResult("草鱼", dialogue_blocked=True)


def test_other_species_on_later_page_cannot_override_the_confirmed_catch():
    first, other, idle = (make_blank_frame() for _ in range(3))
    runtime = FakeRuntime(ocr_fn=lambda _, f: texts("钓到了草鱼。" if f is first else "第一次钓到了食蚊鱼的焕彩个体。"))
    runtime.capture = lambda: (first, other, idle)[len(runtime.pressed_keys)]
    info = finish(runtime, first, lambda f: None if f is idle else SimpleNamespace(kind="teardrop"))
    assert info == vision.CatchOcrResult("草鱼", dialogue_blocked=True)
    assert runtime.pressed_keys == ["skip"]
    assert any("第 2 页" in line and "鱼名" in line for line in runtime.logs)


def test_choice_appearing_during_full_screen_ocr_never_receives_skip():
    page, choice = make_blank_frame(), make_blank_frame()
    runtime = FakeRuntime(frames=[page])

    def ocr(roi, frame):
        if roi == vision.FULL_ROI:
            runtime.frames = [choice]
            return []
        return texts("钓到了草鱼。")

    runtime.ocr_fn = ocr
    info = finish(runtime, page, lambda f: SimpleNamespace(kind="choice" if f is choice else "waiting"))
    assert not runtime.pressed_keys
    assert info == vision.CatchOcrResult("草鱼", dialogue_blocked=True)


@pytest.mark.parametrize("labels,blocked", [
    (["可以前往河边观察它。"], False), (["可以出售给商人。"], False),
    (["可以 前 往 河边观察它。"], False), (["它常常前往河口觅食。"], False),
    (["You can sell it to a merchant."], False), (["常见于河流。"], False),
    (["可以前往河边观察它。", "前往"], True), (["出售"], True),
    (["是否可以出售给商人？"], True), (["是否前往河边？"], True),
    (["确定"], True), (["Confirm"], True),
    (["确认购买"], True), (["確認購買"], True), (["確 認", "購", "買"], True),
    (["购", "买"], True), (["Confirm", "purchase"], True), (["Pur", "chase"], True),
])
def test_unnamed_follow_up_distinguishes_prose_from_decisions(labels, blocked):
    first, second, idle = make_blank_frame(), make_blank_frame(), make_blank_frame()
    runtime = FakeRuntime(ocr_fn=lambda roi, f: texts("钓到了草鱼。") if f is first else texts(*labels))
    runtime.capture = lambda: (first, second, idle)[len(runtime.pressed_keys)]
    info = finish(runtime, first, lambda f: None if f is idle else SimpleNamespace(kind="waiting"))
    assert info == vision.CatchOcrResult("草鱼", dialogue_blocked=blocked)
    assert runtime.pressed_keys == ["skip"] * (1 if blocked else 2)


@pytest.mark.parametrize("width,height", [(16, 16), (48, 16), (112, 40)])
def test_unrelated_animation_during_both_full_screen_scans_allows_one_skip(width, height):
    first, moving, final, idle = (make_blank_frame() for _ in range(4))
    moving[64:64 + height, 64:64 + width] = 50
    final[64:64 + height, 64:64 + width] = 100
    runtime = FakeRuntime(frames=[first, moving, final, idle], ocr_fn=lambda *_: texts("钓到了草鱼。"))
    info = finish(runtime, first, lambda f: None if f is idle else SimpleNamespace(kind="waiting"))
    assert info == vision.CatchOcrResult("草鱼")
    assert runtime.pressed_keys == ["skip"]


@pytest.mark.parametrize("event", ["settled", "shimmer", "choice", "purchase", "new_button", "changed_name",
                                    "changed_text", "focus", "unknown", "panel", "shift", "labeled"])
def test_pond_rechecks_animated_radiant_receipt_before_input(event):
    # The display fish moves during both full-screen scans, not the text/controls.
    first, moving, third, final, idle = (make_blank_frame() for _ in range(5))
    for n, frame in enumerate((moving, third, final), 1):
        frame[288:304, 640:656] = 20 * n
    if event == "shift":
        import numpy as np

        texture = np.random.default_rng(8).integers(0, 255, (144, 140, 3), dtype=np.uint8)
        for n, frame in enumerate((first, moving, third, final)):
            frame[256:400, 608:736] = texture[:, 4 * n:4 * n + 128]
    if event == "settled":
        final[:] = third
    elif event == "new_button":
        final[422:464, 905:1120] = 255
    elif event == "panel":
        final[124:338, 325:725] = 255
    scans = 0
    runtime = FakeRuntime()
    runtime._viewport_generation = 0
    runtime.capture = lambda: idle if runtime.pressed_keys else (first, moving, third, final)[scans]

    def ocr(roi, frame):
        nonlocal scans
        fish = "草鱼" if frame is third and event == "changed_name" else "食蚊鱼"
        hits = [OCRHit("更好的生态让生物焕发了新光彩！", (483, 573, 301, 21)),
                OCRHit(f"钓到了不止会食蚊的{fish}的焕彩个体。", (450, 611, 369, 21))]
        if roi == vision.FULL_ROI:
            scans += 1
            hits.append(OCRHit("38.1", (204, 52, 45, 20)))  # Performance overlay, outside the modal.
            if scans == 1:  # The first full scan missed the exclamation mark.
                hits[0] = OCRHit("更好的生态让生物焕发了新光彩", (483, 573, 301, 21))
            if event == "unknown":
                return []
            if event == "labeled" and scans == 3:
                hits.append(OCRHit("再来一次", (480, 402, 140, 31)))
            if scans == 3:
                if event == "purchase":
                    hits.append(OCRHit("确认购买", (920, 430, 175, 38)))
                if event == "changed_text":
                    hits[0] = OCRHit("你还想做什么？", (483, 573, 301, 21))
                if event == "focus":
                    runtime._viewport_generation += 1
        return hits

    def detect(frame):
        if frame is idle:
            return None
        return SimpleNamespace(kind="choice" if event == "choice" and frame is final else "teardrop")

    runtime.ocr_fn = ocr
    info = finish(runtime, first, detect)
    assert info.name == "食蚊鱼" and info.is_radiant
    if event in ("settled", "shimmer", "shift"):
        assert not info.dialogue_blocked and runtime.pressed_keys == ["skip"]
        assert scans == 3
    else:
        assert info.dialogue_blocked == (event != "focus") and not runtime.pressed_keys
        assert runtime.logs
    assert scans <= 3


def test_button_outside_unchanged_bubble_during_ocr_blocks_skip():
    first, prompt = make_blank_frame(), make_blank_frame()
    prompt[430:468, 920:1095] = 200
    runtime = FakeRuntime(frames=[first])

    def ocr(roi, frame):
        if roi == vision.FULL_ROI:
            runtime.frames = [prompt]
        if frame is prompt:
            return [OCRHit("確認購買", (920, 430, 175, 38))]
        return texts("钓到了草鱼。")

    runtime.ocr_fn = ocr
    info = finish(runtime, first, lambda _: None if runtime.pressed_keys else SimpleNamespace(kind="waiting"))
    assert not runtime.pressed_keys
    assert info == vision.CatchOcrResult("草鱼", dialogue_blocked=True)


def test_choice_during_second_full_screen_scan_also_blocks_skip():
    first, moving, choice = (make_blank_frame() for _ in range(3))
    moving[120:165, 510:570] = 125
    runtime = FakeRuntime(frames=[first])

    def ocr(roi, frame):
        if roi == vision.FULL_ROI:
            runtime.frames = [moving if frame is first else choice]
        return texts("钓到了草鱼。")

    runtime.ocr_fn = ocr
    info = finish(runtime, first, lambda f: SimpleNamespace(kind="choice" if f is choice else "waiting"))
    assert not runtime.pressed_keys and info.dialogue_blocked


def test_new_button_over_previously_moving_background_is_not_exempt():
    first, moving, prompt = (make_blank_frame() for _ in range(3))
    moving[400:500, 900:1100] = 70
    prompt[:] = moving
    prompt[430:468, 920:1095] = 210
    runtime = FakeRuntime(frames=[first])

    def ocr(roi, frame):
        if roi == vision.FULL_ROI:
            runtime.frames = [moving if frame is first else prompt]
        if frame is prompt:
            return [OCRHit("确认购买", (920, 430, 175, 38))]
        return texts("钓到了草鱼。")

    runtime.ocr_fn = ocr
    info = finish(runtime, first, lambda _: None if runtime.pressed_keys else SimpleNamespace(kind="waiting"))
    assert not runtime.pressed_keys and info.dialogue_blocked


def test_independent_button_outside_dialogue_controls_during_second_ocr_blocks_skip():
    first, moving, prompt = (make_blank_frame() for _ in range(3))
    moving[64:80, 64:80] = 50
    prompt[64:80, 64:80] = 100
    prompt[580:618, 1020:1195] = 210
    runtime = FakeRuntime(frames=[first])

    def ocr(roi, frame):
        if roi == vision.FULL_ROI:
            runtime.frames = [moving if frame is first else prompt]
            if frame is prompt:
                return [OCRHit("确认", (1020, 580, 175, 38))]
        return texts("钓到了草鱼。")

    runtime.ocr_fn = ocr
    info = finish(runtime, first, lambda f: None if runtime.pressed_keys else SimpleNamespace(kind="waiting"))
    assert info.dialogue_blocked and not runtime.pressed_keys


def test_prose_rule_does_not_whitelist_an_action_outside_the_bubble():
    assert vision._catch_page_unsafe([OCRHit("可以出售给商人", (920, 430, 175, 38))])


def test_vanished_typing_page_keeps_original_radiant_frame_when_the_capture_buffer_is_reused():
    page = make_blank_frame()
    page.fill(42)
    runtime = FakeRuntime(frames=[page], on_capture=lambda _, f: f.fill(0),
                          ocr_fn=lambda _, f: texts("钓到了草鱼的焕彩个体！") if f[0, 0, 0] else [])
    with patch.object(vision, "save_image") as save:
        info = finish(runtime, page, lambda f: SimpleNamespace(kind="typing") if f[0, 0, 0] else None,
                      screenshot_dir=Path("screenshots"))
    assert info == vision.CatchOcrResult("草鱼", True)
    assert not runtime.pressed_keys
    save.assert_called_once()
    assert save.call_args.args[1][0, 0, 0] == 42 and save.call_args.kwargs["full_frame"]


@pytest.mark.parametrize("stage", ["typing", "skip", "next"])
def test_focus_change_keeps_one_confirmed_catch_without_more_input_or_toast_ocr(stage):
    first, second = make_blank_frame(), make_blank_frame()
    runtime = FakeRuntime()
    runtime.capture = lambda: second if runtime.pressed_keys else first

    def ocr(roi, frame):
        assert frame is first or frame is second, "no toast fallback after losing focus"
        return texts("钓到了草鱼。") if frame is first else texts("焕彩个体！")

    def press(key, **kwargs):
        if stage == "next" and not runtime.pressed_keys:
            runtime.pressed_keys.append(key)
            return True
        raise PondFrameChanged()

    runtime.ocr_fn = ocr
    runtime.press_key = press
    if stage == "typing":
        runtime.on_sleep = lambda _: press("skip")
    kind = "typing" if stage == "typing" else "waiting"
    info = finish(runtime, first, lambda _: SimpleNamespace(kind=kind),
                  toast_frames=[make_blank_frame()], detect_radiant=True)
    assert info == vision.CatchOcrResult("草鱼", stage == "next")
    assert runtime.pressed_keys == (["skip"] if stage == "next" else [])


@pytest.mark.parametrize("stage", ["typing", "ocr", "after_skip"])
def test_recapture_after_focus_change_cannot_reuse_a_verified_page(stage):
    page, toast = make_blank_frame(), make_blank_frame()
    runtime = FakeRuntime(frames=[page])
    runtime._viewport_generation = 0

    def ocr(roi, frame):
        assert frame is not toast
        if stage == "ocr" and roi == vision.FULL_ROI:
            runtime.on_capture = lambda *_: setattr(runtime, "_viewport_generation", 1)
        return texts("钓到了草鱼。")

    def capture(idx, frame):
        if stage == "typing" or (stage == "after_skip" and runtime.pressed_keys):
            runtime._viewport_generation = 1

    runtime.ocr_fn = ocr
    runtime.on_capture = capture
    kind = "typing" if stage == "typing" else "waiting"
    info = finish(runtime, page, lambda _: SimpleNamespace(kind=kind), toast_frames=[toast], detect_radiant=True)
    assert runtime.pressed_keys == (["skip"] if stage == "after_skip" else [])
    assert info == vision.CatchOcrResult("草鱼")


@pytest.mark.parametrize("guard,exception", [(False, PondFrameChanged), (True, TaskStopped)])
def test_non_pond_or_task_stop_still_propagates(guard, exception):
    page = make_blank_frame()
    runtime = FakeRuntime(frames=[page], ocr_fn=lambda *_: texts("钓到了草鱼。"))
    with patch.object(runtime, "press_key", side_effect=exception), pytest.raises(exception):
        vision.finish_catch_dialogue(runtime, FakeFishingVision(), lambda _: SimpleNamespace(kind="waiting"),
                                     dialogue_frame=page, recognize_name=True, guard_pages=guard)


@pytest.mark.parametrize("text,blocked", [("確認購買", True), ("可以出售给商人。", False)])
def test_text_change_during_full_screen_ocr_rechecks_decision_but_allows_prose(text, blocked):
    first, changed = make_blank_frame(), make_blank_frame()
    changed[570:580, 500:520] = 200
    runtime = FakeRuntime(frames=[first])

    def ocr(roi, frame):
        if roi == vision.FULL_ROI:
            runtime.frames = [changed]
        # The opening catch is still visible; only its next line changes.
        return texts("钓到了草鱼。", text) if frame is changed else texts("钓到了草鱼。")

    runtime.ocr_fn = ocr
    info = finish(runtime, first, lambda _: None if runtime.pressed_keys else SimpleNamespace(kind="waiting"))
    assert info == vision.CatchOcrResult("草鱼", dialogue_blocked=blocked)
    assert runtime.pressed_keys == ([] if blocked else ["skip"])


def test_unguarded_dialogue_keeps_original_ocr_and_skip_count():
    page, idle = make_blank_frame(), make_blank_frame()

    def ocr(roi, frame):
        assert roi != vision.FULL_ROI and frame is page
        return texts("钓到了草鱼。")

    runtime = FakeRuntime(frames=[idle], ocr_fn=ocr)
    info = vision.finish_catch_dialogue(
        runtime, FakeFishingVision(), lambda f: SimpleNamespace(kind="waiting") if f is page else None,
        dialogue_frame=page, recognize_name=True,
    )
    assert info == vision.CatchOcrResult("草鱼") and runtime.pressed_keys == ["skip"]


def test_focus_change_before_identification_does_not_create_a_receipt():
    runtime = FakeRuntime()
    with patch.object(runtime, "sleep", side_effect=PondFrameChanged), pytest.raises(PondFrameChanged):
        finish(runtime, make_blank_frame(), lambda _: SimpleNamespace(kind="typing"))
    assert not runtime.pressed_keys
