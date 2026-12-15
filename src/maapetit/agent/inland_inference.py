"""Overlap only the two independent pond models, never capture or input."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import sys
import time

from maapetit.agent.coastal_ai import FishDetectorAI, FishPrediction
from maapetit.agent.img_types import Frame
from maapetit.agent.inland_ai import InlandSegResult


# Cumulative CPU ticks (total, idle) and physical memory load in percent.
type _Load = tuple[int, int, float]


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
    except (AttributeError, OSError, ValueError, ZeroDivisionError):
        pass
    return None


class PondInference:
    """A single in-flight frame. Back off at 80% system load; resume below 75%."""

    def __init__(self, detector: FishDetectorAI | None) -> None:
        self._detector = detector
        self._worker: ThreadPoolExecutor | None = None
        self._previous: _Load | None = None
        self._next_sample = 0.0
        self._overlap = False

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
        if self._detector is None or not self._can_overlap():
            return segment(frame), None  # The normal detector will run inline.
        if self._worker is None:
            self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pond-fish")
        proposal = self._worker.submit(self._detector.predict, frame)
        masks = segment(frame)
        return masks, proposal.result()

    def close(self) -> None:
        if self._worker is not None:
            self._worker.shutdown(wait=True, cancel_futures=True)
            self._worker = None
