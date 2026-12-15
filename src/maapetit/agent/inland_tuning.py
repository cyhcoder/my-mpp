"""Choose a task-local fish/water pair without changing shared session settings."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, closing
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import platform
from statistics import median
import time

import cv2

from maapetit.agent import ort_ctypes
from maapetit.agent.coastal_ai import FishDetectorAI, get_fish_detector
from maapetit.agent.img_types import Frame
from maapetit.agent.inland_ai import INLAND_SEG_V4_MODEL_PATH, InlandSegmenterAI, get_inland_segmenter
from maapetit.agent.inland_inference import PondInference
from maapetit.agent.inland_store import PondStore
from maapetit.agent.navigation.models import NavigationError


# Soft budget: finish an in-flight native call, never dispatch another one after expiry.
_PROBE_SECONDS = 2.5
_PROFILE = "inference_profile"


@dataclass(frozen=True)
class PondPlan:
    fish: FishDetectorAI
    water: InlandSegmenterAI
    parallel: bool = True

    @property
    def label(self) -> str:
        mode = "同帧并行" if self.parallel else "串行"
        return f"鱼影 {self.fish.device}，水面 {self.water.device}，{mode}"


def model_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()[:20]


def _fingerprint(default: PondPlan, water_digest: str, frame_size: tuple[int, int] | None) -> str:
    dml = ort_ctypes._dml_enabled()
    key = (
        platform.system(), platform.machine(), os.getenv("PROCESSOR_IDENTIFIER"), os.cpu_count(),
        cv2.__version__, frame_size, model_digest(default.fish.model_path), water_digest,
        default.fish.device, default.water.device, dml,
        os.getenv("MAAPETIT_DML_DEVICE") if dml else None,
        ort_ctypes.dml_hardware_key() if dml else (),
    )
    return hashlib.sha256(repr(key).encode()).hexdigest()[:24]


def _valid(data: dict[str, object]) -> bool:
    return (data.get("schema_version") == 1 and isinstance(data.get("fingerprint"), str)
            and isinstance(data.get("parallel"), bool)
            and isinstance(data.get("fish_cpu"), bool) and isinstance(data.get("water_cpu"), bool))


def _measure(
    plan: PondPlan, runner: PondInference, frame: Frame, interrupted: Callable[[], bool],
) -> float | None:
    start = time.perf_counter()
    if plan.parallel:
        seg, pred = runner.scan(frame, plan.water.segment)
    else:
        seg = plan.water.segment(frame)
        measured_until = time.perf_counter()
        if interrupted():
            return None
        start += time.perf_counter() - measured_until  # Exclude the stop query from serial latency.
        pred = plan.fish.predict(frame)
    if seg is None or pred is None:
        return None  # Includes an overloaded or failed parallel worker.
    return (time.perf_counter() - start) * 1000


def _race(
    plans: list[PondPlan], frame: Frame, interrupted: Callable[[], bool], log: Callable[[str], None],
) -> PondPlan | None:
    samples: list[list[float]] = [[] for _ in plans]
    with ExitStack() as stack:
        runners = [stack.enter_context(closing(PondInference(p.fish))) for p in plans]
        # Warm once, then alternate order so the last backend doesn't always run hot.
        for lap in range(4):
            order = range(len(plans))
            for i in (order if lap % 2 else reversed(order)):
                if interrupted() or not runners[i].sample_headroom():
                    return None
                ms = _measure(plans[i], runners[i], frame, interrupted)
                if ms is None:
                    return None
                if lap:
                    samples[i].append(ms)
    if interrupted():
        return None
    # Penalize stalls, but don't switch away from the default for small timing noise.
    scores = [0.75 * median(times) + 0.25 * max(times) for times in samples]
    for plan, times in zip(plans, samples):
        log(f"[鱼塘测速] {plan.label}：中位 {median(times):.1f}ms，最慢 {max(times):.1f}ms。")
    best = min(range(len(plans)), key=scores.__getitem__)
    return plans[best] if scores[best] < scores[0] * 0.95 else plans[0]


def choose_pond_plan(
    default: PondPlan, frame: Frame, *, root: Path | None, water_digest: str,
    frame_size: tuple[int, int] | None, relearn: bool, cancelled: Callable[[], bool], log: Callable[[str], None],
) -> PondPlan:
    """Benchmark only already authorized backends. A cache can request CPU, never enable a GPU."""
    deadline = time.perf_counter() + _PROBE_SECONDS

    def interrupted() -> bool:
        return time.perf_counter() >= deadline or cancelled()

    try:
        if interrupted() or not PondInference(default.fish).sample_headroom():
            return default
        store = PondStore(root, log) if root is not None else None
        key = _fingerprint(default, water_digest, frame_size) if store else ""
        saved = store.load(_PROFILE, _valid) if store else None
        if relearn or (saved and saved["fingerprint"] != key):
            saved = None
        fish, water = default.fish, default.water
        if fish.device.startswith("dml:") and (not saved or saved["fish_cpu"]):
            if interrupted():
                return default
            cpu_fish = get_fish_detector(use_dml=False)
            if cpu_fish is None or cpu_fish.device != "cpu":
                return default
            fish = cpu_fish
        if water.device.startswith("dml:") and (not saved or saved["water_cpu"]):
            if interrupted():
                return default
            if getattr(water, "model_path", None) == INLAND_SEG_V4_MODEL_PATH:
                cpu_water = get_inland_segmenter("v4", use_dml=False)
            else:
                cpu_water = get_inland_segmenter(use_dml=False)
            if cpu_water is None or cpu_water.device != "cpu":
                return default
            water = cpu_water
        if interrupted():
            return default
        if saved:
            selected = PondPlan(fish, water, bool(saved["parallel"]))
            log(f"[鱼塘测速] 复用本机方案：{selected.label}。")
            return selected

        plans = [PondPlan(f, w, parallel)
                 for f in ([default.fish, fish] if fish is not default.fish else [fish])
                 for w in ([default.water, water] if water is not default.water else [water])
                 for parallel in (True, False)]
        selected = _race(plans, frame, interrupted, log)
        if selected is None or interrupted():
            log("[鱼塘测速] 中断、负载过高或超出预算，沿用默认调度。")
            return default
        if store:
            store.save(_PROFILE, {
                "schema_version": 1, "fingerprint": key, "parallel": selected.parallel,
                "fish_cpu": selected.fish is not default.fish, "water_cpu": selected.water is not default.water,
            }, _valid)
        log(f"[鱼塘测速] 选用：{selected.label}。")
        return selected
    except NavigationError:
        raise
    except (OSError, ValueError, MemoryError, cv2.error, ort_ctypes.OrtCtypesError) as exc:
        log(f"[鱼塘测速] {type(exc).__name__}，沿用默认调度。")
        return default
