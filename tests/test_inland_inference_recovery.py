from concurrent.futures import BrokenExecutor, CancelledError
from contextlib import closing
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from maapetit.agent import inland_inference as inference
from maapetit.agent.coastal_ai import FishDetectorAI, FishPrediction
from maapetit.agent.inland_ai import InlandSegResult
from maapetit.agent.navigation.models import NavigationError
from maapetit.agent.ort_ctypes import OrtCtypesError
from maapetit.agent.task_control import TaskStopped


@pytest.fixture(autouse=True)
def headroom(monkeypatch):
    monkeypatch.setattr(inference, "os", SimpleNamespace(name="posix", cpu_count=lambda: 8))
    monkeypatch.setattr(inference, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(inference, "_mac_load", lambda: (100, 80, 40))


def test_parallel_scans_charge_the_current_action_not_the_worker(monkeypatch):
    from maapetit.agent import model_metrics

    monkeypatch.setenv("MAAPETIT_MODEL_METRICS", "1")
    frame = np.zeros((48, 64, 3), np.uint8)
    detector = Mock(spec=FishDetectorAI)
    detector.predict.side_effect = lambda _: model_metrics.run_with_metrics("fish", "cv2", lambda: None)
    with closing(inference.PondInference(detector)) as runner:
        for action in ("first", "second"):
            with model_metrics.model_metrics_scope(action, flush=lambda _: None) as scope:
                runner.scan(frame, lambda _: None)
            assert scope.snapshot()[("fish", "cv2")]["success"] == 1


def test_load_sampling_does_not_treat_stop_as_unavailable_metrics(monkeypatch):
    monkeypatch.setattr(inference, "_mac_load", Mock(side_effect=TaskStopped()))
    frame = np.zeros((48, 64, 3), np.uint8)
    with closing(inference.PondInference(Mock(spec=FishDetectorAI))) as runner:
        with pytest.raises(TaskStopped):
            runner.scan(frame, lambda _: pytest.fail("unexpected segmentation"))


@pytest.mark.parametrize("error", [
    OrtCtypesError("provider failed"), cv2.error("forward failed"), OSError(), MemoryError(),
    BrokenExecutor(), CancelledError(),
])
def test_worker_failure_hands_same_frame_to_serial_detector_once(error):
    frame = np.zeros((48, 64, 3), np.uint8)
    mask = np.zeros(frame.shape[:2], np.uint8)
    seg = InlandSegResult(mask, mask, 0, 0)
    segment = Mock(return_value=seg)
    callers = []

    def predict(img):
        callers.append(threading.current_thread())
        if len(callers) == 1:
            raise error
        return FishPrediction(img, np.zeros((1, 6, 10), np.float32), 1.0, 0, 0)

    with patch("maapetit.agent.coastal_ai._load_onnx_net", return_value=object()):
        detector = FishDetectorAI()
    with patch.object(detector, "predict", side_effect=predict), closing(inference.PondInference(detector)) as runner:
        for i in range(3):
            img = frame.copy()
            masks, prediction = runner.scan(img, segment)
            assert masks is seg and prediction is None
            assert segment.call_count == i + 1
            assert segment.call_args.args[0] is img
            assert not runner.has_headroom and not callers[0].is_alive()
            assert detector.detect(img, prediction=prediction) == []
        assert callers[1:] == [threading.current_thread()] * 3


@pytest.mark.parametrize("stage", ["create", "submit"])
def test_executor_failure_does_not_recreate_pool_or_repeat_segment(stage):
    frame = np.zeros((48, 64, 3), np.uint8)
    detector = Mock()
    segment = Mock(return_value=None)
    with patch.object(inference, "ThreadPoolExecutor") as pool, closing(inference.PondInference(detector)) as runner:
        failing = pool if stage == "create" else pool.return_value.submit
        failing.side_effect = RuntimeError("can't start new thread")
        for _ in range(2):
            assert runner.scan(frame, segment) == (None, None)
        assert segment.call_count == 2
        assert pool.call_count == 1
        if stage == "submit":
            pool.return_value.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
        assert not runner.has_headroom


def test_unexpected_submit_error_drains_already_enqueued_work(monkeypatch):
    frame = np.zeros((48, 64, 3), np.uint8)
    workers = []
    started = threading.Event()
    submit = inference.ThreadPoolExecutor.submit

    def predict(_):
        workers.append(threading.current_thread())
        started.set()

    def interrupted(pool, fn, *args):
        submit(pool, fn, *args)
        assert started.wait(timeout=3)
        raise TaskStopped()

    monkeypatch.setattr(inference.ThreadPoolExecutor, "submit", interrupted)
    with closing(inference.PondInference(Mock(spec=FishDetectorAI, predict=predict))) as runner:
        with pytest.raises(TaskStopped):
            runner.scan(frame, lambda _: pytest.fail("unexpected segmentation"))
        assert not workers[0].is_alive()


def test_load_pressure_retires_worker_and_recovers_only_below_threshold(monkeypatch):
    frame = np.zeros((48, 64, 3), np.uint8)
    workers = []
    samples = iter([(100, 90, 40), (200, 110, 40), (300, 200, 75), (400, 290, 74)])
    monkeypatch.setattr(inference, "_system_load", lambda: next(samples))
    monkeypatch.setattr(inference, "time", SimpleNamespace(monotonic=iter(range(4)).__next__))
    detector = Mock(spec=FishDetectorAI, predict=lambda _: workers.append(threading.current_thread()))
    with closing(inference.PondInference(detector)) as runner:
        for allowed in (True, False, False, True):
            runner.scan(frame, lambda _: None)
            assert runner.has_headroom is allowed
            assert workers[-1].is_alive() is allowed
        assert len(workers) == 2
    assert not any(thread.is_alive() for thread in workers)


@pytest.mark.parametrize("error", [
    TaskStopped(), NavigationError(), AssertionError(), TypeError(), ValueError(), RuntimeError(),
])
@pytest.mark.parametrize("stage", ["segment", "predict"])
def test_control_and_programming_errors_propagate_after_worker_is_joined(error, stage):
    frame = np.zeros((48, 64, 3), np.uint8)
    workers = []
    started = threading.Event()

    def predict(_):
        workers.append(threading.current_thread())
        started.set()
        if stage == "predict":
            raise error

    def segment(_):
        assert started.wait(timeout=3)
        if stage == "segment":
            raise error

    with closing(inference.PondInference(Mock(spec=FishDetectorAI, predict=predict))) as runner:
        with pytest.raises(type(error)) as raised:
            runner.scan(frame, segment)
        assert raised.value is error
        assert not workers[0].is_alive()


@pytest.mark.parametrize("worker_error", [TaskStopped(), NavigationError(), TypeError()])
def test_worker_error_remains_visible_if_segmentation_also_fails(worker_error):
    frame = np.zeros((48, 64, 3), np.uint8)
    started = threading.Event()

    def predict(_):
        started.set()
        raise worker_error

    def segment(_):
        assert started.wait(timeout=3)
        raise OrtCtypesError("segment failed")

    with closing(inference.PondInference(Mock(spec=FishDetectorAI, predict=predict))) as runner:
        with pytest.raises(type(worker_error)) as raised:
            runner.scan(frame, segment)
        assert raised.value is worker_error
        assert isinstance(raised.value.__cause__, OrtCtypesError)
