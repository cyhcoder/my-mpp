"""Replay the paired pond scanner against a live, deliberately reused capture buffer."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from maapetit.agent import fishing_shared as shared, fishing_vision as vision
from maapetit.agent.action import inland_lake_fishing as pond

from ._fishing_fakes import FakeDialogueDetector, FakeFishingVision, FakeFoodVision, FakeForegroundInput, FakeRuntime
from .test_inland_lake_fishing import _right_bank, _shadow


FLOAT = (860, 400)
DAY = (110, 135, 75)


class Water:
    def __init__(self, *, color=DAY, edge=710):
        self.background = np.full((720, 1280, 3), color, np.uint8)
        self.frame = self.background.copy()
        self.seg = _right_bank(edge)
        self.hits = []
        self.times = []
        self.check, self.reset = pond._make_inland_escape_checker(lambda _: [], FLOAT, scan_escape=self.scan)

    def scan(self, frame, crc):
        self.times.append(self.now)
        return self.seg, self.hits

    def render(self, now, *, bobber=FLOAT, shadow=None, ripple=False):
        self.now = now
        np.copyto(self.frame, self.background)
        self.frame[0, 0, 0] = round(now * 20) % 256
        if bobber:
            cv2.circle(self.frame, bobber, 14, (225, 225, 225), 2)
            cv2.circle(self.frame, bobber, 7, (50, 75, 195), -1)
            if ripple:
                cv2.circle(self.frame, bobber, 30, (220, 220, 220), 5)
        if shadow:
            cv2.ellipse(self.frame, shadow, (18, 8), 10, 0, 360, (59, 79, 42), -1)
        return self.frame

    def trigger(self, scene=lambda t: {}, until=15):
        for tick in range(20, int(until * 20) + 1):
            t = tick / 20
            options = scene(t)
            self.hits = options.pop("hits", [])
            if self.check(self.render(t, **options), t, 0.0):
                return t
        return None


def test_clear_empty_starts_observing_before_the_gate_without_pulling_before_six_seconds():
    water = Water()
    assert 6 <= water.trigger() <= 6.5
    assert len(water.times) <= 18  # Baseline: 18 paired scans to 7.35s at 20 Hz.
    assert min(np.diff(water.times[:7])) >= 0.34
    assert water.times[-1] - water.times[-2] < 0.3


def test_one_splash_then_clear_water_allows_a_late_recheck_not_a_full_timeout():
    water = Water()
    pull = water.trigger(lambda t: {"ripple": t < 1.3}, until=19)
    assert pull is not None and 12.9 <= pull < 15
    assert len(water.times) <= 22  # No burst inference while watching the float.
    assert len([t for t in water.times if t >= 11.5]) >= 5


def test_landing_ring_across_two_scans_requires_sustained_clear_water_late_in_cast():
    water = Water()
    pull = water.trigger(lambda t: {"ripple": t <= 1.45}, until=19)
    assert pull is not None and 12.9 <= pull < 15
    assert len([t for t in water.times if t >= 11.5]) >= 5


@pytest.mark.parametrize("scene", ["separate", "persistent", "neighbor", "unstable", "late_shadow", "interrupted"])
def test_two_scan_landing_never_overrides_vetoes(scene):
    water = Water()
    runtime = FakeRuntime()
    water.check, water.reset = pond._make_inland_escape_checker(lambda _: [], FLOAT, scan_escape=water.scan, runtime=runtime)

    def render(t):
        if scene == "interrupted" and t == 1.3:
            water.reset()
        return {
            "ripple": (t <= (1.9 if scene == "persistent" else 1.45)
                       and not (scene == "separate" and 1.10 <= t < 1.30)),
            "hits": [_shadow(920, 405)] if scene == "neighbor" and t <= 1.5 else [],
            "bobber": None if scene == "unstable" and 1.30 <= t <= 1.55 else FLOAT,
            "shadow": (916, 415) if scene == "late_shadow" and t > 11.5 else None,
        }

    assert water.trigger(render, until=19) is None
    assert any("继续等咬钩" in text and "原因=" in text for text in runtime.logs)


def test_brief_second_ripple_between_paired_scans_vetoes_a_pull():
    water = Water()
    # The model runs at 3.60s and 4.35s, but the bite loop sees more frames.
    assert water.trigger(lambda t: {"ripple": t < 1.3 or 3.85 <= t <= 4.15}, until=19) is None
    assert water.times[-1] < 4.35


def test_splash_may_hide_a_previously_visible_fish():
    def scene(t):
        return {"ripple": 1.3 <= t < 1.7, "hits": [_shadow(990, 400)] if t < 1.3 else []}

    assert Water().trigger(scene, until=19) is None


@pytest.mark.parametrize("scene", [
    "repeat", "echo", "late", "contact", "return", "shadow", "drift", "lost", "dark", "bank",
])
def test_ripple_protects_the_entire_cast_on_any_further_bite_or_visibility_risk(scene):
    water = Water(color=(24, 22, 20) if scene == "dark" else DAY, edge=815 if scene == "bank" else 710)

    def render(t):
        if scene == "late":
            return {"ripple": 5.4 <= t < 6.5}
        if t < 1.3:
            return {"ripple": True, "hits": [_shadow(875, 400)] if scene == "contact" else []}
        if scene == "echo":
            return {"ripple": 1.65 <= t < 2}
        if 2 <= t <= 3:
            return {
                "repeat": {"ripple": True}, "return": {"hits": [_shadow(990, 400)]},
                "shadow": {"shadow": (916, 415)}, "drift": {"bobber": (874, 400)},
                "lost": {"bobber": None},
            }.get(scene, {})
        return {}

    assert water.trigger(render, until=19) is None
    assert water.times[-1] < 7  # Confirmed or uncertain ripples no longer need paired scans.


@pytest.mark.parametrize("event", ["duplicate", "gap", "popup", "missing_water"])
def test_interruption_after_splash_does_not_turn_it_into_a_clean_miss(event):
    water = Water()
    seg = water.seg
    assert not water.check(water.render(1, ripple=True), 1, 0)
    if event == "popup":
        water.reset()
    if event == "missing_water":
        water.seg = None
    t = 2.2 if event == "gap" else 1.4
    frame = water.frame if event == "duplicate" else water.render(t)
    assert not water.check(frame, t, 0)
    water.seg = seg
    for tick in range(1, 43):
        now = t + tick * 0.4
        assert not water.check(water.render(now), now, 0)


@pytest.mark.parametrize("event", ["bite", "fish", "ripple", "empty"])
def test_splash_recheck_still_yields_to_late_bites_and_new_evidence(event):
    water = Water()
    now = 0.0
    runtime = FakeRuntime()
    hook = SimpleNamespace(scale=1.0)

    def sleep(seconds):
        nonlocal now
        now += seconds

    def capture():
        water.hits = [_shadow(880, 400)] if event == "fish" and now >= 12.8 else []
        return water.render(now, ripple=now < 1.3 or (event == "ripple" and now >= 12.8))

    runtime.sleep, runtime.capture = sleep, capture
    fishing = FakeFishingVision(detect_bite_fn=lambda _: hook if event == "bite" and now >= 12.8 else None)
    with patch.object(shared.task_time, "monotonic", side_effect=lambda: now):
        result = shared.wait_for_bite(
            runtime, FakeForegroundInput(), fishing, FakeDialogueDetector(), FakeFoodVision(),
            initial_frame=None, bite_timeout=20, check_escape=water.check, reset_escape=water.reset,
        )
    if event == "empty":
        assert isinstance(result, shared.BiteEscaped) and 12.9 <= now < 15
    elif event == "bite":
        assert isinstance(result, shared.BiteDetected) and 12.8 <= now < 13
    else:
        assert isinstance(result, shared.BiteTimeout) and 20 <= now < 20.1


def test_partly_open_daylight_has_a_separate_conservative_window():
    water = Water(edge=815)
    assert 8 <= water.trigger() <= 10


@pytest.mark.parametrize("color", [(24, 22, 20), (35, 75, 70)])
def test_low_visibility_never_takes_the_daylight_shortcut(color):
    assert Water(color=color).trigger() >= 12.9
    assert Water(color=color).trigger(lambda t: {"hits": [_shadow(884, 400)]} if t >= 10.8 else {}) is None


def test_continuous_departure_is_faster_than_a_stationary_distant_shadow():
    def retreat(t):
        return {"hits": [_shadow(980 + round(38 * (t - 1)), 400)]}

    leaving = Water().trigger(retreat)
    still = Water().trigger(lambda t: {"hits": [_shadow(1060, 405)]})
    assert 2.6 <= leaving <= 3.15 and leaving < still
    # When a fish leaves the frame, several clean empty scans are still necessary.
    assert 4.5 <= Water().trigger(lambda t: retreat(t) if t < 2.5 else {}) <= 5.6


@pytest.mark.parametrize("scene", ["approach", "contact", "last_moment", "shadow", "lost", "drift"])
def test_new_evidence_vetoes_the_fast_pull(scene):
    water = Water()

    def render(t):
        if scene == "approach" and t >= 5.6:
            return {"hits": [_shadow(860 + max(30, round(154 - (t - 5.6) * 100)), 400)]}
        if scene == "contact" and t < 1.5:
            return {"hits": [_shadow(889, 400)]}
        if scene == "last_moment" and t >= 6:
            return {"hits": [_shadow(884, 400)]}
        if scene == "shadow":
            return {"shadow": (920 + round(9 * np.sin(t * 3)), 410)}
        if scene == "lost" and t >= 5.8:
            return {"bobber": None}
        if scene == "drift":
            return {"bobber": (860 + (round(t * 20) % 3) * 32, 400)}
        return {}

    assert water.trigger(render, until=9) is None


def test_last_fresh_scan_can_cancel_a_departure_on_the_original_bite_clock():
    reference = Water()
    pull_at = reference.trigger(lambda t: {"hits": [_shadow(1060, 405)]})
    assert pull_at is not None
    water = Water()
    assert water.trigger(lambda t: {"hits": [_shadow(1060 if t < pull_at else 910, 405)]}) is None
    assert water.times[-1] == pull_at


def test_reset_or_capture_gap_discards_an_almost_complete_empty_run():
    for reset in (False, True):
        water = Water()
        assert water.trigger(until=5.95) is None
        if reset:
            water.reset()
        when = 6.2 if reset else 7.1
        assert not water.check(water.render(when), when, 0)
        assert not water.check(water.render(when + 0.4), when + 0.4, 0)


def test_replacement_in_outer_ring_cannot_inherit_another_fish_miss_streak():
    pull_at = Water().trigger(lambda t: {"hits": [_shadow(1060, 405)]})
    assert pull_at is not None

    def replacement(t):
        if t < pull_at:
            return {"hits": [_shadow(1060, 405)]}
        return {"hits": [_shadow(max(895, 980 - round(85 * (t - pull_at))), 405)]}

    assert Water().trigger(replacement) is None


def test_local_motion_catches_faint_shadow_without_treating_every_ripple_as_a_fish():
    water = Water()
    watch = pond.FloatWaterWatch()
    mask = water.seg.water_mask.copy()
    assert watch.inspect(water.render(1), mask, FLOAT) == "open"
    frame = water.render(2)
    cv2.ellipse(frame, (930, 421), (13, 7), 0, 0, 360, (100, 125, 65), -1)
    assert watch.inspect(frame, mask, FLOAT) == "near_shadow"
    # Neither the foreground pixels nor the segmentation buffer may be mutated by the check.
    np.testing.assert_array_equal(mask, water.seg.water_mask)
    assert tuple(frame[421, 930]) == (100, 125, 65)
    assert watch.inspect(water.render(3), mask, FLOAT) == "open"


@pytest.mark.parametrize("event", ["late_bite", "new_fish", "empty", "stop"])
def test_final_recheck_uses_real_bite_loop_without_resetting_deadline(event):
    water = Water()
    now = 0.0
    runtime = FakeRuntime()
    adapter = FakeForegroundInput()
    retract = Mock(return_value=None)
    hook = SimpleNamespace(scale=1.0)

    def sleep(seconds):
        nonlocal now
        now += seconds
        if event == "stop" and now >= 6.21:
            runtime.stopped = True

    def capture():
        water.hits = [_shadow(884, 400)] if event == "new_fish" and now >= 6.21 else []
        return water.render(now)

    runtime.sleep, runtime.capture = sleep, capture
    fishing = FakeFishingVision(detect_bite_fn=lambda _: hook if event == "late_bite" and now >= 6.21 else None)
    with (patch.object(shared.task_time, "monotonic", side_effect=lambda: now),
          patch.object(vision, "run_reel_loop", return_value=vision.ReelResult("stopped", 0, False)) as reel):
        result = shared.finish_cast_and_reel(
            runtime, adapter, fishing, FakeDialogueDetector(), FakeFoodVision(), policy=pond._INLAND_CAST_REEL_POLICY,
            bite_timeout=20, reel_timeout=45, record_harvest=False, cast_idx=1, check_escape=water.check,
            reset_escape=water.reset, retract_fn=retract,
        )
    if event == "empty":
        assert isinstance(result, shared.CastEscaped) and 6 <= now <= 6.6
        retract.assert_called_once()
    elif event == "new_fish":
        assert isinstance(result, shared.CastMiss) and result.cause == "bite_timeout"
        assert 20 <= now < 20.1
    else:
        assert isinstance(result, shared.CastStopped)
        retract.assert_not_called()
    assert reel.call_count == int(event == "late_bite")
    assert not adapter.mouse_clicks


def test_known_fish_is_not_a_second_unclassified_shadow():
    def seen(t):
        x = 980 + round(38 * (t - 1))
        return {"hits": [_shadow(x, 400)], "shadow": (x, 400)} if t < 2.5 else {}

    assert 4.5 <= Water().trigger(seen) <= 5.6
    assert 7.5 <= Water().trigger(lambda _: {"hits": [_shadow(951, 400)], "shadow": (951, 400)}) <= 10
    # Another, unclassified silhouette near the bobber must still override the distant AI hit.
    assert Water().trigger(lambda _: {"hits": [_shadow(990, 400)], "shadow": (913, 405)}, until=9) is None


def test_unclassified_shadow_disappearing_at_float_prevents_fast_empty_pull():
    def scene(t):
        return {"shadow": (max(888, 998 - round(t * 20)), 408)} if t <= 5.8 else {}

    assert Water().trigger(scene, until=11.5) is None


@pytest.mark.parametrize("enabled,headroom", [(False, True), (True, False)])
def test_disabled_or_busy_does_not_burst(enabled, headroom):
    water = Water()
    perf = pond._PondPerformance(enabled, inference=SimpleNamespace(has_headroom=headroom))
    water.check, water.reset = pond._make_inland_escape_checker(
        lambda _: [], FLOAT, scan_escape=water.scan, performance=perf,
    )
    elapsed = water.trigger()
    assert 6 <= elapsed < 8
    if not enabled:
        assert elapsed >= 7
    assert min(np.diff(water.times)) >= 0.34


@pytest.mark.parametrize("start", [140, 185, 205])
def test_slow_inbound_shadow_survives_shorter_scan_intervals(start):
    def approach(t):
        x = FLOAT[0] + max(35, round(start - 10 * (t - 1)))
        return {"hits": [_shadow(x, 405)], "shadow": (x, 405)}

    assert Water().trigger(approach, until=10) is None


@pytest.mark.parametrize("interruption", ["pause", "duplicate", "missing_water"])
def test_final_vote_does_not_survive_interruption(interruption):
    water = Water()
    runtime = SimpleNamespace(_viewport_generation=0)
    water.check, water.reset = pond._make_inland_escape_checker(
        lambda _: [], FLOAT, scan_escape=water.scan, runtime=runtime,
    )
    assert water.trigger(until=6.2) is None
    if interruption == "pause":
        runtime._viewport_generation += 1
    if interruption == "missing_water":
        water.seg = None
    # The capture buffer also receives frames between paired scans. Replay the last analyzed pixels.
    frame = water.render(water.times[-1] if interruption == "duplicate" else 6.45)
    assert not water.check(frame, 6.45, 0)
    water.seg = _right_bank(710)
    assert not water.check(water.render(6.85), 6.85, 0)
