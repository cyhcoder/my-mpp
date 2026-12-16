"""Deterministic pond scheduling checks; no actual GPU, game, or timing assumptions."""
from collections import Counter
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from maapetit.agent import inland_tuning as tune
from maapetit.agent.action import inland_lake_fishing as pond
from maapetit.agent.fishing_stats import FishingSessionTracker, stats_path
from maapetit.agent.inland_tuning import PondPlan
from maapetit.agent.task_control import TaskStopped

from . import test_inland_lake_fishing as lake
from ._fishing_fakes import FakeRuntime


@pytest.fixture
def system(monkeypatch, tmp_path):
    model = tmp_path / "fish.onnx"
    model.write_bytes(b"v1")
    fish = SimpleNamespace(device="dml:0", model_path=model)
    water = SimpleNamespace(device="dml:0")
    cpu_fish = SimpleNamespace(device="cpu", model_path=model)
    cpu_water = SimpleNamespace(device="cpu")
    monkeypatch.setattr(tune.ort_ctypes, "_dml_enabled", lambda: True)
    monkeypatch.setattr(tune.ort_ctypes, "dml_hardware_key", lambda: ((0, 100, 200),))
    monkeypatch.setattr(tune.PondInference, "sample_headroom", lambda _: True)
    monkeypatch.setattr(tune, "get_fish_detector", Mock(return_value=cpu_fish))
    monkeypatch.setattr(tune, "get_inland_segmenter", Mock(return_value=cpu_water))
    return SimpleNamespace(
        default=PondPlan(fish, water), cpu=PondPlan(cpu_fish, cpu_water),
        frame=np.zeros((64, 64, 3), np.uint8),
        args=dict(root=tmp_path, water_digest="v1", frame_size=(1280, 720), relearn=False,
                  cancelled=lambda: False, log=lambda _: None),
        profile=tmp_path / "inference_profile.json",
    )


def test_backend_combinations_cache_and_invalidation(monkeypatch, system):
    chosen = PondPlan(system.default.fish, system.cpu.water)
    trials = Counter()

    def measure(plan, *_):
        trials[plan.label] += 1
        if trials[plan.label] == 1:
            return 1000  # Cold starts are not scored.
        if plan == chosen:
            return 12
        if plan == system.cpu:
            return 80 if trials[plan.label] == 4 else 10  # A lower median but severe stalls.
        return 25

    monkeypatch.setattr(tune, "_measure", measure)

    def choose(**kw):
        return tune.choose_pond_plan(system.default, system.frame, **(system.args | kw))

    assert choose() == chosen
    assert len(trials) == 8 and set(trials.values()) == {4}
    assert set(json.loads(system.profile.read_text())) == {
        "schema_version", "fingerprint", "parallel", "fish_cpu", "water_cpu",
    }
    trials.clear()
    tune.get_fish_detector.reset_mock()
    assert choose() == chosen and not trials
    tune.get_fish_detector.assert_not_called()
    tune.get_inland_segmenter.assert_called_with(use_dml=False)
    for change in ({"frame_size": (1920, 1080)}, {"water_digest": "v2"}, {"relearn": True}):
        assert choose(**change) == chosen and len(trials) == 8
        trials.clear()
    system.default.fish.model_path.write_bytes(b"v2")
    assert choose() == chosen and trials
    trials.clear()
    monkeypatch.setattr(tune.ort_ctypes, "dml_hardware_key", lambda: ((0, 100, 201),))
    assert choose() == chosen and trials


def test_cpu_only_never_probes_gpu_and_can_choose_serial(monkeypatch, system):
    monkeypatch.setattr(tune.ort_ctypes, "_dml_enabled", lambda: False)
    measure = Mock(side_effect=lambda plan, *_: 30 if plan.parallel else 20)
    monkeypatch.setattr(tune, "_measure", measure)
    for _ in range(2):
        result = tune.choose_pond_plan(system.cpu, system.frame, **system.args)
        assert not result.parallel and result.fish is system.cpu.fish and result.water is system.cpu.water
    assert measure.call_count == 8
    tune.get_fish_detector.assert_not_called()
    tune.get_inland_segmenter.assert_not_called()


@pytest.mark.parametrize("cause", ["stopped", "timeout", "pressure", "vision", "missing", "cancelled"])
def test_incomplete_probe_never_saves_partial_results(monkeypatch, system, cause):
    def measure(*_):
        if cause == "stopped":
            raise TaskStopped()
        if cause == "vision":
            raise cv2.error("backend failed")
        if cause == "missing":
            return None
        pytest.fail("inference should not run")

    monkeypatch.setattr(tune, "_measure", measure)
    if cause == "timeout":
        monkeypatch.setattr(tune, "_PROBE_SECONDS", 0.0)
    if cause == "pressure":
        monkeypatch.setattr(tune.PondInference, "sample_headroom", lambda _: False)
    if cause == "cancelled":
        system.args["cancelled"] = lambda: True
    if cause == "stopped":
        with pytest.raises(TaskStopped):
            tune.choose_pond_plan(system.default, system.frame, **system.args)
    else:
        assert tune.choose_pond_plan(system.default, system.frame, **system.args) is system.default
    assert not system.profile.exists()


def test_same_frame_probe_and_near_tie_keep_default(monkeypatch, system):
    seen = []
    system.cpu.fish.predict = lambda frame: seen.append(frame) or object()
    system.cpu.water.segment = lambda frame: seen.append(frame) or object()
    monkeypatch.setattr(tune.PondInference, "_can_overlap", lambda _: True)
    system.args["root"] = None
    tune.choose_pond_plan(system.cpu, system.frame, **system.args)
    assert len(seen) == 16 and all(img is system.frame for img in seen)
    assert not system.profile.exists()
    monkeypatch.setattr(tune, "_measure", lambda plan, *_: 30 if plan.parallel else 29)
    assert tune.choose_pond_plan(system.cpu, system.frame, **system.args) == system.cpu


@pytest.mark.parametrize(("parallel", "headroom"), [(False, True), (True, True), (True, False)])
def test_patrol_uses_selected_detector_and_records_observed_execution(monkeypatch, tmp_path, parallel, headroom):
    world = lake._VirtualTileWorld({(0, i): "path" for i in range(-7, 1)}, route_style="line")
    first = SimpleNamespace(backend="onnxruntime", device="dml:0", segment=Mock(return_value=lake._right_bank(755)))
    chosen = SimpleNamespace(backend="onnxruntime", device="cpu", segment=Mock(return_value=lake._right_bank(755)))
    fish = SimpleNamespace(device="dml:1" if parallel else "cpu", predict=Mock(return_value=object()))
    seen = []

    def detect(img, **kwargs):
        seen.append(kwargs["detector"])
        return [lake._shadow(850, 410)]

    monkeypatch.setenv("MAAPETIT_POND_PERFORMANCE", "1")
    monkeypatch.setattr(pond, "get_inland_segmenter", lambda: first)
    monkeypatch.setattr(pond, "get_fish_detector", lambda: SimpleNamespace(device="dml:0"))
    monkeypatch.setattr(pond, "get_reticle_classifier", lambda: None)
    monkeypatch.setattr(pond, "detect_inland_fish_shadows", detect)
    monkeypatch.setattr(pond.PondInference, "_can_overlap", lambda _: headroom)
    pick = Mock(return_value=PondPlan(fish, chosen, parallel=parallel))
    monkeypatch.setattr(pond, "choose_pond_plan", pick)
    tracker = FishingSessionTracker("inland_lake", root=tmp_path, meta={"maa_task_id": 42})
    result = lake.InlandLakeFishingLoopTests()._run_world(
        world, params={"max_grid_steps": 1, "max_catches": 1}, fish_detector_fn=None, stats_tracker=tracker,
        aim_side_effect=lambda *_a, **_kw: lake.AimResult("hit_cast", world.capture(), drop_xy=(850, 410)),
        reel_side_effect=lambda *_a, **_kw: lake.CastCaught(name="test"),
    )
    assert result.catches == 1 and pick.call_count == 1
    assert first.segment.called and chosen.segment.called
    assert len(seen) >= 2 and all(model is fish for model in seen)
    ledger = json.loads(stats_path(tmp_path).read_text(encoding="utf-8"))
    meta = ledger["days"][tracker.day_key]["sessions"][0]["meta"]
    assert meta["maa_task_id"] == 42
    assert meta["pond_fish_device"] == fish.device and meta["pond_water_device"] == "cpu"
    assert meta["pond_parallel"] is (parallel and headroom)
    assert meta["pond_scan_ms"] >= 0


def test_empty_only_ocr_cache_rechecks_new_text_and_periodically_refreshes(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(pond.task_time, "monotonic", lambda: now[0])
    runtime = FakeRuntime()
    runtime.capture_horizontal_scale = 1.0
    frame = np.zeros((720, 1280, 3), np.uint8)
    state = pond._PatrolPopupState()
    hit = lake.OCRHit("inventory is full", (0, 0, 100, 20))
    with patch.object(runtime, "ocr", side_effect=[[], [], [hit], [hit]]) as ocr:
        def check():
            return pond._pond_stop_cue(runtime, frame, crop=True, state=state)
        assert check() is None
        now[0] = 0.1
        assert check() is None
        frame[:] = (110, 120, 85)
        frame[:, 635:645] = 255
        assert check() is None and ocr.call_count == 1
        now[0] = 0.26
        assert check() is None and ocr.call_count == 2
        cv2.putText(frame, "inventory is full", (450, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        assert check() == "背包已满"
        assert check() == "背包已满" and ocr.call_count == 4


@pytest.mark.parametrize("initial,reuse", [("1", True), ("Y/", True), ("背包", False), ("bag", False), ("生机", False),
                                          ("unknown", False)])
def test_walking_ocr_short_noise_never_masks_a_stop_cue(monkeypatch, initial, reuse):
    now = [1.0]
    monkeypatch.setattr(pond.task_time, "monotonic", lambda: now[0])
    runtime = FakeRuntime()
    runtime.capture_horizontal_scale = 1.0
    frame = np.zeros((720, 1280, 3), np.uint8)
    state = pond._PatrolPopupState()
    short = lake.OCRHit(initial, (0, 0, 16, 16))
    full = lake.OCRHit("背包已满", (0, 0, 130, 28))
    exhausted = lake.OCRHit("联机生机值已耗尽", (0, 0, 210, 28))
    with patch.object(runtime, "ocr", side_effect=[[short], [short], [full], [exhausted]]) as ocr:
        def check():
            return pond._pond_stop_cue(runtime, frame, crop=True, state=state)
        assert check() is None
        now[0] += 0.16
        assert check() is None and ocr.call_count == (1 if reuse else 2)
        if reuse:
            now[0] += 0.10
            assert check() is None and ocr.call_count == 2
        cv2.putText(frame, "bag is full", (450, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        assert check() == "背包已满"
        assert check() == "联机生机值已耗尽"


def test_faster_scan_tier_requires_steady_low_cost_straights():
    load = SimpleNamespace(has_headroom=True)
    perf = pond._PondPerformance(True, load)

    def interval(cost=0.008, **options):
        params = dict(straight=True, sprint=False, tracking=False, repeated=False, gentle_bend=False)
        return cost + perf.patrol_wait(cost, **(params | options))

    for _ in range(7):
        assert interval() >= 1 / 15
    assert interval() == pytest.approx(1 / 20)
    assert interval(sprint=True) == pytest.approx(1 / 25)
    assert interval(tracking=True) == pytest.approx(1 / 40)
    assert interval(0.040) >= 1 / 15
    assert interval() >= 1 / 15
    assert interval(repeated=True) == pytest.approx(0.1)
    for _ in range(8):
        interval()
    assert interval(straight=False) > 0.1
    assert interval() >= 1 / 15
    load.has_headroom = False
    assert interval() == pytest.approx(0.1)
    assert perf.fast_straights == 0
