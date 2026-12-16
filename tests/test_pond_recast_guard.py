"""Pond reel guards: check delayed catch evidence without any extra mouse input."""
from types import SimpleNamespace

import numpy as np
import pytest

from maapetit.agent.fishing_vision import run_reel_loop


class _Adapter:
    generation = 0
    now = 0.0

    def __init__(self):
        self.buttons = set()
        self.events = []

    def window_alive(self):
        return True

    def foreground(self):
        return True

    def bg_left_up(self):
        return True

    def mouse_down(self, button):
        self.buttons.add(button)
        self.events.append(("down", self.now))

    def release_mouse(self, button):
        self.buttons.discard(button)
        self.events.append(("up", self.now))

    def sleep(self, seconds):
        self.now += seconds
        return True


def _reel(adapter, *, active, idle_at=float("inf"), **overrides):
    vision = SimpleNamespace(
        tool_tab_ready=True,
        rod_action_ready=True,
        is_tool_visible=lambda _: adapter.now >= idle_at,
        is_fishing_rod_equipped=lambda _: False,
        is_fishing_rod_active=active,
        detect_red_line=lambda _, region=None: None,
    )
    options = dict(
        capture_frame=lambda: np.zeros((4, 4, 3), np.uint8),
        sleep_fn=adapter.sleep, now_fn=lambda: adapter.now, is_stopped=lambda: False,
        guard_recast=True, allow_background=False, hdr_guard=False, reel_timeout=6.0,
    )
    options.update(overrides)
    return run_reel_loop(adapter, vision, **options)


def _toast_frame():
    toast = np.zeros((720, 1280, 3), np.uint8)
    toast[399:421:2, 72:146] = 255  # Bright text and badge edges on a dark gain banner.
    toast[398:424, 30:56] = 255
    return toast


@pytest.mark.parametrize(("cue", "hdr"), [
    ("rod", False), ("reticle", False), ("rod", True), ("reticle", True),
    ("released_rod", True), ("released_reticle", True),
    ("lingering_rod", False), ("lingering_rod", True),
])
def test_pond_lift_releases_immediately_but_accepts_late_catch(cue, hdr):
    adapter = _Adapter()
    blank = np.zeros((720, 1280, 3), np.uint8)
    toast = _toast_frame()
    suspect = blank.copy()

    def capture():
        if cue == "lingering_rod" and 1.1 <= adapter.now < 2.3:
            return suspect  # The active slot can outlast mouse-up by over a second.
        if 1.1 <= adapter.now < 1.3 and cue.startswith("released_") == (not adapter.buttons):
            return suspect
        return toast if 2.6 <= adapter.now < 3.4 else blank

    result = _reel(
        adapter, capture_frame=capture, idle_at=4.2, hdr_guard=hdr,
        active=lambda img: img is suspect and cue.endswith("rod"),
        detect_reticle=lambda img: object() if img is suspect and cue.endswith("reticle") else None,
    )
    assert result.outcome == "caught"
    assert result.toast_detected and result.catch_toast_frames[0] is toast
    assert [action for action, _ in adapter.events] == ["down", "up"]
    assert adapter.events[1][1] < 1.3
    assert adapter.now >= 4.2


@pytest.mark.parametrize("cue", ["rod", "reticle", "idle", "none"])
def test_pond_recast_stays_released_and_requires_a_receipt(cue):
    adapter = _Adapter()
    result = _reel(
        adapter, active=lambda _: cue == "rod" or (cue != "reticle" and adapter.now < 1.3),
        detect_reticle=lambda _: object() if cue == "reticle" else None,
        idle_at=1.5 if cue == "idle" else float("inf"),
    )
    assert result.outcome == "recast"
    assert [action for action, _ in adapter.events] == ["down", "up"]
    assert adapter.events[1][1] < 1.3
    assert adapter.now < (2.0 if cue in ("idle", "reticle") else 3.3)


def test_pond_single_toast_flash_then_idle_is_not_a_receipt():
    adapter = _Adapter()
    toast = _toast_frame()
    blank = np.zeros_like(toast)
    result = _reel(
        adapter, active=lambda _: adapter.now < 1.3, idle_at=1.8,
        capture_frame=lambda: toast if 1.35 <= adapter.now < 1.48 else blank,
    )
    assert result.toast_detected
    assert result.outcome == "recast"
    assert [action for action, _ in adapter.events] == ["down", "up"]


@pytest.mark.parametrize("event", ["stopped", "focus_lost", "new_catch"])
def test_pond_recast_observation_preserves_interrupts_and_dialogue(event):
    adapter = _Adapter()

    def sleep(seconds):
        adapter.sleep(seconds)
        if adapter.now >= 1.4 and event == "focus_lost":
            adapter.generation += 1
        return True

    result = _reel(
        adapter, active=lambda _: adapter.now < 1.3, sleep_fn=sleep,
        is_stopped=lambda: event == "stopped" and adapter.now >= 1.4,
        detect_dialogue=lambda _: object() if event == "new_catch" and adapter.now >= 1.4 else None,
    )
    assert result.outcome == event
    assert [action for action, _ in adapter.events] == ["down", "up"]
    assert adapter.now < 1.6


@pytest.mark.parametrize("event", ["stopped", "focus_lost", "recast"])
def test_delayed_capture_cannot_confirm_a_stale_dialogue(event):
    adapter = _Adapter()
    interrupted = False

    def capture():
        nonlocal interrupted
        if adapter.now >= 1.4:
            interrupted = True
            if event == "focus_lost":
                adapter.generation += 1
            if event == "recast":
                adapter.now += 2.0
        return np.zeros((4, 4, 3), np.uint8)

    result = _reel(adapter, active=lambda _: adapter.now < 1.3, capture_frame=capture,
                   is_stopped=lambda: interrupted and event == "stopped",
                   detect_dialogue=lambda _: object() if interrupted else None)
    assert result.outcome == event
    assert [action for action, _ in adapter.events] == ["down", "up"]


@pytest.mark.parametrize("hdr", [False, True])
def test_idle_immediately_after_the_lift_is_not_a_catch_without_evidence(hdr):
    adapter = _Adapter()
    result = _reel(adapter, active=lambda _: 0.72 <= adapter.now < 1.1, idle_at=1.12, hdr_guard=hdr)
    assert result.outcome == "recast" and not result.toast_detected
    assert [action for action, _ in adapter.events] == ["down", "up"]


def test_pond_popup_during_recast_observation_never_restarts_input(monkeypatch):
    adapter = _Adapter()
    monkeypatch.setattr("maapetit.agent.fishing_vision.has_fishing_blocking_popup_cue",
                        lambda _: adapter.now >= 1.5)

    def dismiss(_):
        pytest.fail("the observation window must not click or dismiss a popup")

    result = _reel(adapter, active=lambda _: adapter.now < 1.3, dismiss_blocking_popup=dismiss, idle_at=2.0)
    assert result.outcome == "recast"
    assert [action for action, _ in adapter.events] == ["down", "up"]


def test_pond_disconnect_overrides_idle_during_recast_observation(monkeypatch):
    adapter = _Adapter()
    monkeypatch.setattr("maapetit.agent.network_recovery.detect_center_prompt_modal",
                        lambda _: adapter.now >= 1.5)
    result = _reel(
        adapter, active=lambda _: adapter.now < 1.3, idle_at=1.5,
        check_network_disconnect=lambda _: "failed",
    )
    assert result.outcome == "network_failed"
    assert [action for action, _ in adapter.events] == ["down", "up"]


def test_coast_sdr_does_not_enter_pond_recast_observation():
    adapter = _Adapter()
    result = _reel(adapter, active=lambda _: True, detect_reticle=lambda _: object(),
                   idle_at=2.0, guard_recast=False)
    assert result.outcome == "caught"
    assert [action for action, _ in adapter.events] == ["down", "up"]
    assert adapter.events[1][1] >= 2.0
