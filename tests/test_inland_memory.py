"""Feed verified ground and camera observations, not simulated key durations."""
from __future__ import annotations

import pytest

from maapetit.agent.inland_memory import RouteMemory
from maapetit.agent.inland_motion import Bank
from maapetit.agent.navigation.line_contour import LineContour2DPlan


STRAIGHT = LineContour2DPlan(True, False, mask_px=4000, reach_px=350)


def edge(route, sign=1, steps=25, *, turn=1500, gap=120, stalled=False):
    bank = Bank(sign, gap, 0)
    for n in range(steps):
        route.observe(STRAIGHT, bank, None if stalled else (20, 0.1), running=n < 5)
    bend = LineContour2DPlan(True, False, bearing_deg=sign * 38, preview_bearing_deg=sign * 48,
                             reach_px=540, mask_px=5200)
    for _ in range(10):
        route.observe(bend, None, None, running=False)
        route.steer(sign * (turn // 10))
    for _ in range(2):
        route.observe(STRAIGHT, bank, None, running=False)


@pytest.mark.parametrize("sign", [1, -1])
def test_middle_start_and_verified_motion_only(sign):
    route = RouteMemory()
    edge(route, sign, steps=5)
    for _ in range(3):
        edge(route, sign)
    assert route.laps == 0
    edge(route, sign)
    assert route.laps == 1
    assert route.direction == sign
    assert route.edge_index == 0
    assert route.length == pytest.approx(500)
    assert route.valid_seconds == pytest.approx(10.5)
    for _ in range(4):
        edge(route, sign, steps=26)
    assert route.laps == 2
    assert 500 <= route.length <= 520


@pytest.mark.parametrize("bad", [{"turn": 700}, {"turn": 2800}, {"steps": 50}, {"stalled": True}, {"sign": -1}])
def test_outlier_breaks_unverified_lap(bad):
    route = RouteMemory()
    edge(route)
    edge(route)
    edge(route, **bad)
    for _ in range(2):
        edge(route)
    assert route.laps == 0
    assert route.length == 0


def loop(route, **kwargs):
    for _ in range(5):
        edge(route, **kwargs)


def test_restart_never_resumes_position_and_validates_new_geometry(tmp_path):
    first = RouteMemory(tmp_path)
    assert not first.matched
    loop(first)
    first.flush()
    restored = RouteMemory(tmp_path)
    assert restored.length == 0 and restored.edge_index == 0
    edge(restored, steps=4)
    assert not restored.matched
    edge(restored)
    assert restored.matched and restored.length == pytest.approx(500)
    assert restored.laps == 0
    other = RouteMemory(tmp_path)
    loop(other, steps=45)
    assert other.length == pytest.approx(900)
    other.flush()
    again = RouteMemory(tmp_path)
    edge(again, sign=-1)
    edge(again, sign=-1)
    assert again.length == pytest.approx(500)
    assert again.direction == -1
    shifted = RouteMemory(tmp_path)
    edge(shifted, gap=190)
    edge(shifted, gap=190)
    assert not shifted.matched
    changed_model = RouteMemory(tmp_path, model="new-model")
    edge(changed_model)
    edge(changed_model)
    assert not changed_model.matched



def test_device_reset_and_relearn_do_not_erase_existing_route(tmp_path):
    route = RouteMemory(tmp_path, device="a")
    loop(route)
    route.flush(force=True)
    assert RouteMemory(tmp_path, device="a").prior_period == pytest.approx(0.1)
    other = RouteMemory(tmp_path, device="b")
    assert other.prior_period is None
    edge(other)
    edge(other)
    assert other.matched
    fresh = RouteMemory(tmp_path, relearn=True)
    edge(fresh)
    edge(fresh)
    assert not fresh.matched


def test_guidance_needs_both_progress_and_live_turn_evidence():
    route = RouteMemory()
    loop(route)
    bank = Bank(1, 120, 0)
    early = LineContour2DPlan(True, False, preview_bearing_deg=9, reach_px=400)
    assert not route.corner_hint(early)
    for _ in range(22):
        route.observe(STRAIGHT, bank, (20, 0.1), running=False)
    assert not route.corner_hint(STRAIGHT)
    assert route.corner_hint(early)
    route.interrupt()
    assert not route.corner_hint(early)



def test_recovery_preference_needs_repeated_success_and_loses_to_relapses(tmp_path):
    route = RouteMemory(tmp_path)
    key = route.scenario("return")
    for _ in range(3):
        route.record(key, "shore", 1.5, True)
    assert not route.preference(key)
    route.record(key, "shore", 2.0, True)
    route.flush(force=True)
    loaded = RouteMemory(tmp_path)
    assert loaded.preference(key) == "shore"
    assert not loaded.preference(loaded.scenario("missing"))
    for _ in range(2):
        loaded.record(key, "shore", 1.5, True)
        loaded.relapse()
    assert not loaded.preference(key)
    for _ in range(20):
        loaded.record(key, "shore", 1000, True)
    assert not loaded.preference(key)



def test_corrupt_map_and_incompatible_schema_restore_last_valid_copy(tmp_path):
    import json
    first = RouteMemory(tmp_path)
    loop(first)
    first.flush(force=True)
    loop(first)
    first.flush(force=True)
    path = tmp_path / "routes.json"
    healthy = json.loads(path.read_text(encoding="utf-8"))
    for invalid in (dict(healthy, schema_version=0), {"schema_version": 1, "maps": [{}]},
                    dict(healthy, recovery_statistics={"bad": [[True, 1]]})):
        path.write_text(json.dumps(invalid), encoding="utf-8")
        loaded = RouteMemory(tmp_path)
        assert loaded.maps[0]["completed_laps"] == 1
    healthy["maps"][0]["geometry_profile"]["straight_px"] = 50000
    path.write_text(json.dumps(healthy), encoding="utf-8")
    assert RouteMemory(tmp_path).maps[0]["completed_laps"] == 1


def test_conflicting_direction_or_invalid_lap_disables_assistance():
    route = RouteMemory()
    loop(route)
    assert route.matched
    edge(route, -1)
    assert not route.matched


def test_uninterrupted_patrol_persists_first_lap_without_waiting_for_exit(tmp_path):
    route = RouteMemory(tmp_path)
    loop(route)
    assert (tmp_path / "routes.json").exists()
    for _ in range(8):
        edge(route)
    assert not (tmp_path / "routes.backup.json").exists()
    route.flush(force=True)
    assert (tmp_path / "routes.backup.json").exists()



def test_one_long_side_cannot_pollute_established_square():
    route = RouteMemory()
    loop(route)
    for count in (25, 25, 25, 31):
        edge(route, steps=count)
    assert route.maps[0]["reliable_samples"] == 4
    assert route.laps == 1



def test_device_cadence_can_only_brake_after_live_revalidation(tmp_path):
    first = RouteMemory(tmp_path, device="a")
    loop(first)
    first.flush(force=True)
    restored = RouteMemory(tmp_path, device="a")
    assert not restored.overloaded(0.3)
    edge(restored)
    assert not restored.overloaded(0.1)
    assert restored.overloaded(0.3)
    changed = RouteMemory(tmp_path, device="b")
    edge(changed)
    assert not changed.overloaded(0.3)
