from collections import Counter
from contextlib import closing
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from maapetit.agent import inland_fishing_vision as vision
from maapetit.agent import inland_inference as inference
from maapetit.agent.coastal_ai import FishDetection, FishDetectorAI, FishPrediction
from maapetit.agent.inland_ai import InlandSegResult
from maapetit.agent.task_control import TaskStopped


WARM = (35, 67, 64)


def _predict(frame):
    return FishPrediction(frame, np.empty((0,), np.float32), 1.0, 0, 0)


@pytest.fixture
def pond(monkeypatch):
    monkeypatch.setattr(inference, "os", SimpleNamespace(cpu_count=lambda: 8))
    monkeypatch.setattr(inference, "_system_load", lambda: (100, 90, 40))
    frame = np.full((48, 64, 3), WARM, np.uint8)
    water = np.full(frame.shape[:2], 255, np.uint8)
    detector = Mock(spec=FishDetectorAI)
    detector.predict.side_effect = _predict
    detector.detect.return_value = []
    return frame, InlandSegResult(water, water, 0, water.size), detector


def _detect(runner, pond, prediction=None):
    frame, seg, detector = pond
    counts = Counter()
    hits = vision.detect_inland_fish_shadows(
        frame, water_mask=seg.water_mask, detector=detector, prediction=prediction,
        sunset=runner.sunset, diagnostics=counts,
    )
    return hits, counts


def test_opt_in_overlaps_all_three_and_preserves_both_passes(pond, monkeypatch):
    frame, seg, detector = pond
    primary = FishDetection(25, 20, (15, 10, 20, 20), 400, 0.6, False, 10)
    extra = FishDetection(26, 20, (16, 10, 20, 20), 400, 0.8, False, 11)
    detector.detect.side_effect = lambda img, **kw: [primary] if img is frame else [extra]
    normalize = vision._normalize_water_for_fish_det
    workers = []
    barrier = threading.Barrier(3, timeout=3)

    def overlap(fn, img, **kwargs):
        workers.append(threading.current_thread())
        barrier.wait()
        return fn(img, **kwargs)

    def segment(_):
        barrier.wait()
        return seg

    with closing(inference.PondInference(detector)) as runner:
        assert runner.sunset is None
        _, prediction = runner.scan(frame, lambda _: seg)
        reference = _detect(runner, pond, prediction)
        assert reference[1]["extra_merged"] == 1 and reference[0][0].cx == extra.cx
        runner.enable_sunset()
        _detect(runner, pond)  # A direct detection can supply the first lighting hint.
        detector.predict.side_effect = lambda img: overlap(_predict, img)
        monkeypatch.setattr(vision, "_normalize_water_for_fish_det", lambda img, **kw: overlap(normalize, img, **kw))
        detector.detect.reset_mock()
        masks, prediction = runner.scan(frame, segment)
        assert masks is seg and prediction.frame is frame
        assert len(set(workers)) == 2 and threading.current_thread() not in workers
        assert _detect(runner, pond, prediction) == reference
        first, second = detector.detect.call_args_list
        assert first.args[0] is frame and first.kwargs["prediction"] is prediction
        assert second.kwargs["prediction"] is None
        np.testing.assert_array_equal(second.args[0], normalize(frame, is_warm_sunset=True))
    assert not any(thread.is_alive() for thread in workers)


def test_current_water_decides_even_after_a_missing_mask_or_lighting_change(pond, monkeypatch):
    frame, seg, detector = pond
    normalize = vision._normalize_water_for_fish_det
    work = []

    def record(img, *, is_warm_sunset):
        work.append((is_warm_sunset, threading.current_thread() is not threading.main_thread()))
        return normalize(img, is_warm_sunset=is_warm_sunset)

    monkeypatch.setattr(vision, "_normalize_water_for_fish_det", record)
    night, day = (45, 45, 45), (125, 140, 115)
    with closing(inference.PondInference(detector)) as runner:
        runner.enable_sunset()
        for color, water, expected in (
            (WARM, True, [(True, False)]),
            (WARM, False, [(True, True)]),  # Not a valid new lighting observation.
            (night, True, [(True, True), (False, False)]),
            (night, True, [(False, False)]),
            (WARM, True, [(True, False)]),
            (day, True, [(True, True)]),
            (day, True, []),
        ):
            frame[:] = color
            seg.water_mask.fill(255 if water else 0)
            work.clear()
            detector.detect.reset_mock()
            _, prediction = runner.scan(frame, lambda _: seg)
            _, counts = _detect(runner, pond, prediction)
            assert work == expected
            assert counts["extra_passes"] == int(water and color != day)
            if counts["extra_passes"]:
                np.testing.assert_array_equal(detector.detect.call_args.args[0], normalize(frame, is_warm_sunset=color == WARM))


@pytest.mark.parametrize("mode", ["direct", "changed", "old_prediction"])
def test_recycled_capture_buffer_never_reuses_old_pixels(pond, mode):
    frame, seg, detector = pond
    with closing(inference.PondInference(detector)) as runner:
        runner.enable_sunset()
        _detect(runner, pond)
        _, prediction = runner.scan(frame, lambda _: seg)
        frame[-1, -1] = (180, 240, 120)  # Outside the lighting sample grid.
        if mode == "old_prediction":
            runner.scan(frame, lambda _: seg)  # Same ndarray, different paired proposal.
        detector.detect.reset_mock()
        _detect(runner, pond, None if mode == "direct" else prediction)
        first, second = detector.detect.call_args_list
        assert first.kwargs["prediction"] is None
        np.testing.assert_array_equal(second.args[0], vision._normalize_water_for_fish_det(frame, is_warm_sunset=True))
        assert runner.sunset.ready is None


@pytest.mark.parametrize("stage", ["create", "submit", "normalize"])
def test_failed_enhancement_retries_inline_without_retiring_detector(pond, stage):
    frame, seg, detector = pond
    segment = Mock(return_value=seg)
    normalize = vision._normalize_water_for_fish_det
    with closing(inference.PondInference(detector)) as runner:
        runner.enable_sunset()
        _, prediction = runner.scan(frame, segment)
        _detect(runner, pond, prediction)
        executor = inference.ThreadPoolExecutor
        with patch.object(inference, "ThreadPoolExecutor") as pool, patch.object(
            vision, "_normalize_water_for_fish_det", wraps=normalize,
        ) as prepare:
            if stage == "normalize":
                pool.side_effect = executor
                prepare.side_effect = [cv2.error(), normalize(frame, is_warm_sunset=True)]
            else:
                failing = pool if stage == "create" else pool.return_value.submit
                failing.side_effect = RuntimeError("can't start new thread")
            _, prediction = runner.scan(frame, segment)
            assert prediction.frame is frame and runner.has_headroom
            assert _detect(runner, pond, prediction)[1]["extra_passes"] == 1
            assert prepare.call_count == 1 + int(stage == "normalize")
            runner.scan(frame, segment)
            assert segment.call_count == detector.predict.call_count == 3
            assert pool.call_count == 1


@pytest.mark.parametrize("stop", ["predict", "segment", "normalize"])
def test_concurrent_failures_propagate_stop_after_both_workers_exit(pond, monkeypatch, stop):
    frame, _, detector = pond
    barrier = threading.Barrier(3, timeout=3)
    workers = []
    stopped = TaskStopped()

    def fail(stage):
        if stage != "segment":
            workers.append(threading.current_thread())
        barrier.wait()
        if stage == stop:
            raise stopped
        raise OSError(stage)

    with closing(inference.PondInference(detector)) as runner:
        runner.enable_sunset()
        _detect(runner, pond)
        detector.predict.side_effect = lambda _: fail("predict")
        monkeypatch.setattr(vision, "_normalize_water_for_fish_det", lambda *a, **kw: fail("normalize"))
        with pytest.raises(TaskStopped) as raised:
            runner.scan(frame, lambda _: fail("segment"))
        assert raised.value is stopped
        assert not any(thread.is_alive() for thread in workers)
        assert runner.sunset.ready is None


def test_load_pressure_drains_sunset_and_discards_unconsumed_preparation(pond, monkeypatch):
    frame, seg, detector = pond
    monkeypatch.setattr(inference, "time", SimpleNamespace(monotonic=iter(range(2)).__next__))
    samples = iter([(100, 90, 40), (200, 180, 80)])
    monkeypatch.setattr(inference, "_system_load", lambda: next(samples))
    normalize = vision._normalize_water_for_fish_det
    callers = []

    def record(img, **kw):
        callers.append(threading.current_thread())
        return normalize(img, **kw)

    with closing(inference.PondInference(detector)) as runner:
        runner.enable_sunset()
        _detect(runner, pond)
        monkeypatch.setattr(vision, "_normalize_water_for_fish_det", record)
        runner.scan(frame, lambda _: seg)
        assert runner.sunset.ready is not None
        assert runner.scan(frame, lambda _: seg) == (seg, None)
        assert not runner.has_headroom and runner.sunset.ready is None
        assert not callers[0].is_alive()
        _detect(runner, pond)
        assert callers[1:] == [threading.current_thread()]


def test_serial_preference_samples_load_without_starting_workers(pond, monkeypatch):
    frame, seg, detector = pond
    monkeypatch.setattr(inference, "time", SimpleNamespace(monotonic=iter(range(3)).__next__))
    samples = iter([(100, 90, 40), (200, 180, 40), (300, 190, 40)])
    monkeypatch.setattr(inference, "_system_load", lambda: next(samples))
    with (
        closing(inference.PondInference(detector, parallel=False)) as runner,
        patch.object(inference, "ThreadPoolExecutor") as pool,
    ):
        runner.enable_sunset()
        assert runner.sample_headroom()
        _detect(runner, pond)
        for allowed in (True, False):
            assert runner.scan(frame, lambda _: seg) == (seg, None)
            assert runner.has_headroom is allowed
        pool.assert_not_called()
