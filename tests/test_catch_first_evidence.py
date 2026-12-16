"""A catch bubble is a receipt, not proof of a new catalog entry."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from maapetit.agent import fishing_shared as shared, fishing_vision as vision
from maapetit.agent.daily import exploration
from maapetit.agent.daily.runtime import OCRHit
from maapetit.agent.game_keys import GameKeys

from ._fishing_fakes import FakeDialogueDetector, FakeFishingVision, FakeRuntime, make_blank_frame


@pytest.mark.parametrize("record_names", [True, False])
@pytest.mark.parametrize("pages,first,radiant", [
    (["钓到了草鱼。"], False, False),
    (["上钩了！第 一 次钓到了草鱼。"], True, False),
    (["钓到了草鱼。", "更好的生态让生物焕发了新光彩！"], False, True),
    (["第一次钓到了草鱼。", "钓到了草鱼的焕彩个体！"], True, True),
    (["钓到了草鱼的焕彩个体！", "首次钓到了草鱼。", "首次钓到了草鱼。"], True, True),
    (["钓到了草鱼。", "已解锁新图鉴！"], True, False),
    (["What a catch! My first Grass Carp!", "A new radiant glow!"], True, True),
    (["I caught a Grass Carp for the first time!"], True, False),
    (["钓到了草鱼。", "第一次来这里吗？"], False, False),
    (["钓到了草鱼。", "已更新图鉴。"], False, False),
    (["这不是第一次钓到了草鱼。"], False, False),
    (["钓到了草鱼。", "第一次钓到了鲫鱼。"], False, False),
])
def test_settle_reads_each_page_once_and_keeps_independent_flags(pages, first, radiant, record_names):
    frames = [make_blank_frame() for _ in pages]
    idle = make_blank_frame()
    ocr = Mock(side_effect=[[OCRHit(text, (430, 580, 380, 28))] for text in pages])
    runtime = FakeRuntime(frames=[*frames[1:], idle], ocr_fn=ocr)
    detector = FakeDialogueDetector(lambda f: None if f is idle else exploration.DialogueHit("teardrop", "", 0, 1))
    result = shared.settle_catch_outcome(
        runtime, FakeFishingVision(), detector, reel_outcome="new_catch", cast_idx=1,
        red_pauses=0, record_harvest=record_names, dialogue_frame=frames[0],
    )
    assert result == shared.CastCaught(name="草鱼" if record_names else None, is_new=first, is_radiant=radiant)
    assert ("【新图鉴】" in runtime.logs[-1]) == first
    assert ocr.call_count == len(pages)
    assert runtime.pressed_keys == ["skip"] * len(pages)


def test_focus_interruption_preserves_both_confirmed_flags():
    page = make_blank_frame()
    hits = [OCRHit("第一次钓到了草鱼的焕彩个体！", (440, 580, 310, 28))]
    runtime = FakeRuntime(frames=[page], ocr_fn=lambda *_: hits)
    runtime.press_key = Mock(side_effect=vision.CatchPageInterrupted())
    result = vision.finish_catch_dialogue(
        runtime, FakeFishingVision(), lambda _: exploration.DialogueHit("teardrop", "", 0, 1),
        dialogue_frame=page, guard_pages=True, recognize_name=True,
    )
    assert result == vision.CatchOcrResult("草鱼", is_radiant=True, is_new=True)
    runtime.press_key.assert_called_once()


def test_dialogue_first_cue_survives_an_independent_toast_name_and_radiance():
    page, toast = make_blank_frame(), make_blank_frame()
    runtime = FakeRuntime(ocr_fn=lambda _, f: (
        [OCRHit("第一次钓到了", (440, 580, 220, 28))] if f is page else [OCRHit("草鱼（焕彩）", (69, 400, 140, 24))]
    ))
    result = vision.recognize_catch_info(runtime, dialogue_frame=page, toast_frames=(toast,), live_fallback=False)
    assert result == vision.CatchOcrResult("草鱼", is_radiant=True, is_new=True)


@pytest.mark.parametrize("text,first", [("钓到了草鱼的焕彩个体！", False), ("第一次钓到了草鱼的焕彩个体！", True)])
def test_resident_auto_reel_records_first_from_dialogue_not_reel_status(text, first):
    frame = make_blank_frame()
    assist = object.__new__(exploration.Exploration)
    assist.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False), get_node_data=lambda _: {})
    assist.game_keys = GameKeys()
    assist.frame_viewport = None
    assist.display_profile = exploration.DisplayProfile.WINDOWED
    assist._feature_enabled = lambda node, default=True: node == "MaaPetit_Assist_Fishing"
    assist._foreground_input = lambda: SimpleNamespace(
        capture_requires_foreground=True, window_alive=lambda: True, minimized=lambda: False,
        foreground=lambda: True, release=lambda: None,
    )
    assist._detector = SimpleNamespace(ready=False)
    assist._food_vision = assist._collection_vision = None
    assist._capture_assist = lambda: frame
    assist._assist_pause = lambda _: False
    assist._is_tab_hud_visible = lambda _: True
    assist._run_auto_reel = lambda *_: vision.ReelResult("new_catch", 0, False, dialogue_frame=frame)
    assist.ocr = Mock(return_value=[OCRHit(text, (440, 580, 360, 28))])
    assist.log = Mock()
    rod = SimpleNamespace(bite_ready=True, detect_assist_bite=lambda *a, **kw: object())
    with (patch.object(exploration, "active_session", return_value=None),
          patch.object(vision, "FishingVision", return_value=rod),
          patch("maapetit.agent.telemetry.record_task_metrics"),
          patch("maapetit.agent.resident_harvest.ResidentHarvestCoordinator") as coordinator):
        record = coordinator.return_value.record_assist_fishing_catch
        record.side_effect = lambda *a, **kw: setattr(assist.context.tasker, "stopping", True)
        assist.run_assist()
    record.assert_called_once()
    assert record.call_args.kwargs["caught_name"] == "草鱼"
    assert record.call_args.kwargs["is_radiant"]
    assert record.call_args.kwargs["is_new"] == first
    assist.ocr.assert_called_once()
