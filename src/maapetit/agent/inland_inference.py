"""Overlap pond models and optional same-frame preprocessing, never capture or input."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import BrokenExecutor, CancelledError, Future, ThreadPoolExecutor
from contextvars import copy_context
import ctypes
import logging
import os
import sys
import time
from typing import TYPE_CHECKING

import cv2

from maapetit.agent.coastal_ai import FishDetectorAI, FishPrediction
from maapetit.agent.img_types import Frame
from maapetit.agent.inland_ai import InlandSegResult
from maapetit.agent.navigation.models import NavigationError
from maapetit.agent.ort_ctypes import OrtCtypesError
from maapetit.agent.task_control import TaskStopped

if TYPE_CHECKING:
    from maapetit.agent.inland_fishing_vision import SunsetPreparation


# Cumulative CPU ticks (total, idle) and physical memory load in percent.
type _Load = tuple[int, int, float]
_WORKER_ERRORS = (BrokenExecutor, CancelledError, OrtCtypesError, cv2.error, OSError, MemoryError)


def _failure_priority(error: BaseException) -> int:
    """Do not let a retryable model error mask a stop or a bug in the other model."""
    if not isinstance(error, Exception) or isinstance(error, TaskStopped):
        return 3
    if isinstance(error, NavigationError):
        return 2
    return 0 if isinstance(error, _WORKER_ERRORS) else 1


def _windows_load() -> _Load | None:
    kernel = ctypes.windll.kernel32
    idle, system, user = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
    # MEMORYSTATUSEX starts with two DWORDs (length, load) followed by seven DWORDLONGs.
    memory = (ctypes.c_uint32 * 16)()
    memory[0] = ctypes.sizeof(memory)
    if not kernel.GlobalMemoryStatusEx(memory):
        return None
    if not kernel.GetSystemTimes(ctypes.byref(idle), ctypes.byref(system), ctypes.byref(user)):
        return None
    return system.value + user.value, idle.value, float(memory[1])


def _mac_load() -> _Load | None:
    libc = ctypes.CDLL(None)

    def number(name: bytes) -> int:
        value = ctypes.c_uint64()
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if libc.sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0):
            raise OSError("sysctlbyname failed")
        return value.value

    ticks = (ctypes.c_uint32 * 4)()  # HOST_CPU_LOAD_INFO: user, system, idle, nice.
    count = ctypes.c_uint32(len(ticks))
    host = libc.mach_host_self()
    try:
        if libc.host_statistics(host, 3, ticks, ctypes.byref(count)):
            return None
    finally:
        libc.mach_port_deallocate(ctypes.c_uint32.in_dll(libc, "mach_task_self_"), host)
    # File-backed and purgeable pages are reclaimable, not a reason to throttle.
    available = sum(number(name) for name in (
        b"vm.page_free_count", b"vm.page_pageable_external_count", b"vm.page_purgeable_count",
    ))
    return sum(ticks), int(ticks[2]), 100 * (1 - available * number(b"hw.pagesize") / number(b"hw.memsize"))


def _system_load() -> _Load | None:
    try:
        if os.name == "nt":
            return _windows_load()
        if sys.platform == "darwin":
            return _mac_load()
    except NavigationError:  # Includes TaskStopped; both are ValueErrors.
        raise
    except (AttributeError, OSError, ValueError, ZeroDivisionError):
        pass
    return None


class PondInference:
    """A single in-flight frame. Back off at 80% system load; resume below 75%."""

    def __init__(self, detector: FishDetectorAI | None, *, parallel: bool = True) -> None:
        self._detector = detector
        self._parallel = parallel
        self._worker: ThreadPoolExecutor | None = None
        self._sunset_worker: ThreadPoolExecutor | None = None
        self.sunset: SunsetPreparation | None = None
        self._previous: _Load | None = None
        self._next_sample = 0.0
        self._overlap = False

    def enable_sunset(self) -> None:
        """Opt in after benchmarking. The extra worker is lazy and independent of the detector."""
        if self._parallel and self._detector is not None and self.sunset is None:
            from maapetit.agent.inland_fishing_vision import SunsetPreparation

            self.sunset = SunsetPreparation()

    def sample_headroom(self) -> bool:
        return self._can_overlap()

    def _can_overlap(self) -> bool:
        now = time.monotonic()
        if now >= self._next_sample:
            self._next_sample = now + 1.0
            previous, self._previous = self._previous, _system_load()
            if self._previous is None or (os.cpu_count() or 1) < 4:
                self._overlap = False
            else:
                total, idle, memory = self._previous
                cpu = 0.0
                if previous is not None and total > previous[0]:
                    cpu = 100 * (1 - (idle - previous[1]) / (total - previous[0]))
                limit = 80 if self._overlap or previous is None else 75
                self._overlap = max(cpu, memory) < limit
        return self._overlap

    @property
    def has_headroom(self) -> bool:
        """Reuse the paired scan's load sample, including its recovery hysteresis."""
        return self._overlap

    def scan(
        self, frame: Frame, segment: Callable[[Frame], InlandSegResult | None],
    ) -> tuple[InlandSegResult | None, FishPrediction | None]:
        sunset = self.sunset
        if sunset is not None:
            sunset.ready = None  # A scan need not be followed by detection.
        if self._detector is None or not self._can_overlap():
            self.close()
            return segment(frame), None  # The normal detector will run inline.
        if not self._parallel:
            return segment(frame), None
        try:
            if self._worker is None:
                self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pond-fish")
            # The worker outlives individual scans; bind metrics to the submitting action.
            proposal = self._worker.submit(copy_context().run, self._detector.predict, frame)
        except (OSError, MemoryError, RuntimeError) as error:
            # Thread creation/submission can raise RuntimeError; model code must not get that exemption.
            self._disable_overlap(error)
            return segment(frame), None
        except BaseException:
            # submit() may have enqueued the frame before starting the thread.
            self.close()
            raise

        enhancement = None
        images = None
        try:
            if sunset is not None and sunset.expected:
                enhancement = self._submit_sunset(sunset, frame)
            masks = segment(frame)
            if enhancement is not None:
                try:
                    images = enhancement.result()
                except _WORKER_ERRORS as error:
                    self._stop_sunset(error)
        except BaseException as error:
            # Drain both readers before the capture buffer can be reused, even on a stop.
            self.close()
            failures = [
                exc for task in (proposal, enhancement) if task is not None and not task.cancelled()
                and (exc := task.exception()) is not None and exc is not error
            ]
            if failures:
                other = max(failures, key=_failure_priority)
                if _failure_priority(other) > _failure_priority(error):
                    raise other from error
                raise error from other
            raise

        try:
            prediction = proposal.result()
        except _WORKER_ERRORS as error:
            self._disable_overlap(error)
            return masks, None
        except BaseException:
            self.close()
            raise

        if sunset is not None and images is not None and prediction is not None:
            sunset.ready = prediction, *images
        return masks, prediction

    def _submit_sunset(self, sunset: SunsetPreparation, frame: Frame) -> Future[tuple[Frame, Frame]] | None:
        try:
            if self._sunset_worker is None:
                self._sunset_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pond-sunset")
            return self._sunset_worker.submit(sunset.prepare, frame)
        except (OSError, MemoryError, RuntimeError) as error:
            self._stop_sunset(error)
            return None

    def _stop_sunset(self, error: Exception | None = None) -> None:
        if self._sunset_worker is not None:
            self._sunset_worker.shutdown(wait=True, cancel_futures=True)
            self._sunset_worker = None
        if self.sunset is not None:
            self.sunset.ready = None
        if error is not None:
            self.sunset = None  # Keep both models parallel; normalize inline as before.
            logging.getLogger(__name__).warning("Pond sunset preprocessing switched to inline (%s)", type(error).__name__)

    def _disable_overlap(self, error: Exception) -> None:
        # One failed parallel attempt per task. Leave the shared detector and its backend alone.
        self.close()
        self._detector = None
        self.sunset = None
        logging.getLogger(__name__).warning("Pond scan switched to serial inference (%s)", type(error).__name__)

    def close(self) -> None:
        self._overlap = False
        if self._worker is not None:
            self._worker.shutdown(wait=True, cancel_futures=True)
            self._worker = None
        if self.sunset is not None:
            self._stop_sunset()
