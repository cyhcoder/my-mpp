"""Offline pond-only bite fallback checks; no capture backend, real mouse or model needed."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from maapetit.agent import fishing_shared as fs, fishing_vision as fv
from maapetit.agent.action.inland_lake_fishing import _INLAND_CAST_REEL_POLICY
from ._fishing_fakes import FakeDialogueDetector, FakeFoodVision, FakeForegroundInput, FakeRuntime


IMAGES = Path(__file__).resolve().parents[1] / "resource" / "image" / "fishing"


def _scene(scale=1.0, light=0.7, *, x=641, y=281, active=True, squeeze=1.0):
    frame = np.empty((720, 1280, 3), np.uint8)
    frame[:, :420] = (90, 130, 185)
    frame[:, 420:] = (140, 110, 20)
    if scale:
        icon = cv2.imdecode(np.fromfile(IMAGES / "bite_icon.png", np.uint8), cv2.IMREAD_UNCHANGED)
        h, w = icon.shape[:2]
        w, h = round(w * scale * squeeze), round(h * scale)
        interp = cv2.INTER_AREA if scale < 1 or squeeze < 1 else cv2.INTER_CUBIC
        icon = cv2.resize(icon, (w, h), interpolation=interp)
        alpha = icon[:, :, 3:].astype(np.float32) / 255
        roi = frame[y:y + h, x:x + w]
        roi[:] = icon[:, :, :3] * alpha + roi * (1 - alpha)
    frame = cv2.convertScaleAbs(frame, alpha=light)
    if active:
        rod = cv2.imdecode(np.fromfile(IMAGES / "rod_action_icon.png", np.uint8), cv2.IMREAD_GRAYSCALE)
        h, w = rod.shape
        frame[630:630 + h, 1203:1203 + w] = rod[:, :, None]
    return frame


@pytest.mark.parametrize("scale", fv.BITE_SCALES)
@pytest.mark.parametrize("light", [0.50, 0.60, 0.70, 0.80])
def test_dim_hook_uses_existing_templates_without_mutating_capture(scale, light):
    vision = fv.FishingVision(IMAGES)
    frame = _scene(scale, light)
    frame.flags.writeable = False
    assert vision.detect_bite(frame) is None
    hit = vision.detect_dim_bite(frame)
    assert hit and hit.scale == scale and hit.box[:2] == (641, 281)
    assert hit.cc_score >= 0.955 and hit.sq_score >= 0.92


def test_dim_hook_squeeze_and_clipped_search_edge():
    vision = fv.FishingVision(IMAGES, horizontal_scale_fn=lambda: 0.8)
    hit = vision.detect_dim_bite(_scene(x=80, y=40, squeeze=0.8))
    assert hit and hit.box[:2] == (80, 40)
    assert vision.detect_dim_bite(_scene(x=12, y=20, squeeze=0.8)) is None


def test_gold_disks_and_sunset_do_not_match_and_template_work_is_bounded():
    vision = fv.FishingVision(IMAGES)
    frame = _scene(scale=0)
    frame[:, :420] = (65, 144, 176)
    for x in range(450, 1120, 35):
        cv2.circle(frame, (x, 252), 10, (65, 144, 176), -1)
    with patch.object(vision, "_match_bite_in_crop", wraps=vision._match_bite_in_crop) as match:
        assert vision.detect_dim_bite(frame) is None
        assert 0 < match.call_count <= 4
        assert all(max(call.args[0].shape[:2]) < 90 for call in match.call_args_list)
    assert vision.detect_dim_bite(np.zeros_like(frame)) is None
    assert vision.detect_dim_bite(_scene(light=0.3)) is None
    frame[:] = (65, 144, 176)
    frame[280:300, 640:660] = 0  # A small background hole is not a golden component.
    assert vision.detect_dim_bite(frame) is None


def test_probe_respects_throttle_hud_blockers_and_stop():
    frame, vision, rt = _scene(), fv.FishingVision(IMAGES), FakeRuntime()
    probe = fs._DimBiteProbe(vision, ready_at=0.85)
    with patch.object(vision, "detect_dim_bite", wraps=vision.detect_dim_bite) as detect:
        assert probe.check(rt, frame, 0.84) is None
        assert probe.check(rt, frame, 0.85) is not None
        assert probe.check(rt, frame, 0.96) is None
        rt.stopped = True
        assert probe.check(rt, frame, 1.5) is None
        detect.assert_called_once()
    rt.stopped = False
    assert probe.check(rt, _scene(active=False), 2.0) is None
    with patch.object(vision, "is_tool_visible", return_value=True):
        assert probe.check(rt, frame, 2.2) is None
    with patch.object(vision, "is_fishing_rod_equipped", return_value=True):
        assert probe.check(rt, frame, 2.4) is None
    with patch.object(fv, "has_fishing_blocking_popup_cue", return_value=True):
        assert probe.check(rt, frame, 2.6) is None


MEDIUM = fv.BiteHit(1.0, 0.91, 0.87, (640, 282, 21, 22))


def test_medium_needs_fresh_pixels_even_on_recycled_capture_buffers():
    frame, vision, rt = _scene(), fv.FishingVision(IMAGES), FakeRuntime()
    probe = fs._DimBiteProbe(vision, ready_at=0)
    with patch.object(vision, "detect_dim_bite", return_value=MEDIUM):
        assert probe.check(rt, frame, 1.0) is None
        assert probe.check(rt, frame.copy(), 1.2) is None
        frame[300, 600] += 1
        assert probe.check(rt, frame, 1.4) == MEDIUM


@pytest.mark.parametrize("break_chain", ["expired", "jumped", "viewport", "idle", "missing"])
def test_medium_does_not_survive_unrelated_observations(break_chain):
    frame, vision, rt = _scene(), fv.FishingVision(IMAGES), FakeRuntime()
    probe = fs._DimBiteProbe(vision, ready_at=0)
    with patch.object(vision, "detect_dim_bite", return_value=MEDIUM) as detect:
        assert probe.check(rt, frame, 1.0) is None
        if break_chain == "jumped":
            detect.return_value = replace(MEDIUM, box=(450, 282, 21, 22))
        elif break_chain == "viewport":
            rt._viewport_generation = 1
        elif break_chain == "idle":
            assert probe.check(rt, _scene(active=False), 1.2) is None
        elif break_chain == "missing":
            detect.return_value = None
            assert probe.check(rt, frame, 1.2) is None
            detect.return_value = MEDIUM
        elif break_chain == "expired":
            assert probe.check(rt, frame.copy(), 1.2) is None
        frame[300, 600] += 1
        assert probe.check(rt, frame, 1.5 if break_chain == "expired" else 1.4) is None


def _finish(vision, frame, late, policy=_INLAND_CAST_REEL_POLICY, *, on_escape=None, deadline=30.0, first_at=0.90):
    # The pre-retraction capture can be just 50ms after the last regular probe.
    clock = 0.0

    def capture(index, _):
        nonlocal clock
        clock += first_at if not index else 0.05

    rt = FakeRuntime(frames=[frame, late], on_capture=capture)
    with (
        patch.object(fs.task_time, "monotonic", side_effect=lambda: clock),
        patch.object(fs, "confirm_cast_entered", return_value=fs.CastConfirmed(frame)),
        patch.object(fv, "run_reel_loop", return_value=fv.ReelResult("caught", 0, False)) as reel,
    ):
        result = fs.finish_cast_and_reel(
            rt, FakeForegroundInput(), vision, FakeDialogueDetector(), FakeFoodVision(),
            policy=policy, bite_timeout=20, reel_timeout=30, record_harvest=False, cast_idx=1,
            check_escape=lambda *_: True, retract_fn=lambda: None, on_escape=on_escape,
            duration_expired_fn=lambda: clock >= deadline,
        )
        assert reel.call_count == int(isinstance(result, fs.CastCaught) and not result.is_new)
        return result


def test_only_opted_in_cast_uses_dim_fallback_and_normal_bite_still_wins():
    vision, frame, bright = fv.FishingVision(IMAGES), _scene(), _scene(light=1.0)
    default = fs.CastReelPolicy("", "", "", fv.RED_LINE_ROI)
    with patch.object(vision, "detect_dim_bite", wraps=vision.detect_dim_bite) as detect:
        assert isinstance(_finish(vision, frame, frame, default), fs.CastEscaped)
        assert isinstance(_finish(vision, bright, bright), fs.CastCaught)
        detect.assert_not_called()
        assert isinstance(_finish(vision, frame, frame), fs.CastCaught)
        detect.assert_called_once()


def test_final_check_at_50ms_skips_throttle_but_not_warmup_or_freshness():
    vision, a, b = fv.FishingVision(IMAGES), _scene(), _scene(x=644)
    with patch.object(vision, "detect_dim_bite", return_value=MEDIUM) as detect:
        assert isinstance(_finish(vision, a, b, first_at=0.75), fs.CastEscaped)
        detect.assert_not_called()
        assert isinstance(_finish(vision, a, a), fs.CastEscaped)
        assert isinstance(_finish(vision, b, b), fs.CastEscaped)
        assert isinstance(_finish(vision, a, b), fs.CastCaught)


@pytest.mark.parametrize("early", [False, True])
def test_fresh_check_before_retraction_honours_duration_limit(early):
    vision, a, b = fv.FishingVision(IMAGES), _scene(), _scene(x=644)
    before_pull = (lambda _: pytest.fail("must not click")) if early else None
    with patch.object(vision, "detect_dim_bite", return_value=MEDIUM):
        assert isinstance(_finish(vision, a, b, on_escape=before_pull, deadline=0.93), fs.CastDurationReached)
        assert isinstance(_finish(vision, a, b, on_escape=before_pull), fs.CastCaught)


@pytest.mark.parametrize("early", [False, True])
def test_late_dialogue_still_settles_when_task_limit_expires_during_capture(early):
    vision, frame = fv.FishingVision(IMAGES), _scene(scale=0)
    before_pull = (lambda _: pytest.fail("must not click")) if early else None
    with (
        patch.object(FakeDialogueDetector, "detect", side_effect=[None, object()]),
        patch.object(fs, "settle_catch_outcome", return_value=fs.CastCaught(is_new=True)) as settle,
    ):
        result = _finish(vision, frame, frame, on_escape=before_pull, deadline=0.93)
        assert isinstance(result, fs.CastCaught) and result.is_new
        assert settle.call_args.kwargs["dialogue_frame"] is frame


def test_dialogue_precedes_dim_fallback():
    vision, rt = fv.FishingVision(IMAGES), FakeRuntime(frames=[_scene()])
    with patch.object(vision, "detect_dim_bite") as dim:
        result = fs.wait_for_bite(
            rt, FakeForegroundInput(), vision, FakeDialogueDetector(detect_fn=lambda _: object()), FakeFoodVision(),
            initial_frame=None, bite_timeout=2, dim_probe=fs._DimBiteProbe(vision, ready_at=0),
        )
        assert isinstance(result, fs.BiteEarlyDialogue)
        dim.assert_not_called()


def test_stop_during_probe_cannot_report_a_bite():
    vision, rt = fv.FishingVision(IMAGES), FakeRuntime(frames=[_scene()])

    def stop(_):
        rt.stopped = True
        return replace(MEDIUM, cc_score=0.99, sq_score=0.98)

    with patch.object(vision, "detect_dim_bite", side_effect=stop):
        result = fs.wait_for_bite(
            rt, FakeForegroundInput(), vision, FakeDialogueDetector(), FakeFoodVision(),
            initial_frame=None, bite_timeout=2, dim_probe=fs._DimBiteProbe(vision, ready_at=0),
        )
        assert isinstance(result, fs.BiteStopped)
