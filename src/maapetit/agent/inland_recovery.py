"""Pond-only recovery. No input is inferred from a missing HUD alone."""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
import zlib

import numpy as np

from maapetit.agent.coastal_vision import CastReticle
from maapetit.agent.daily.exploration import DialogueDetector
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.fishing_shared import CastCaught, settle_catch_outcome
from maapetit.agent.fishing_vision import (
    INITIAL_LIFT_HOLD_S, CatchPageInterrupted, FishingVision, _is_known_fish_name, _read_catch_dialogue,
    detect_incoming_call_popup, dismiss_fishing_blocking_popup, has_fishing_blocking_popup_cue, is_map_overlay_frame,
    run_reel_loop, score_catch_toast_frame,
)
from maapetit.agent.img_types import Frame
from maapetit.agent.inland_motion import Bank, GroundMotion
from maapetit.agent.navigation.controller import ForegroundInput
from maapetit.agent.navigation.models import NavigationError
from maapetit.agent.task_control import active_session, task_time


RECOVERY_SECONDS = 55.0
MAX_CONSECUTIVE_SCHOOL_FAILURES = 2
_MAX_VETOES = 8
_MAX_UNVERIFIED_STEPS = 40
_RESUME_TRAVEL_PX = 15.0


class PullDeferred(Exception):
    """A fresh water observation vetoed an early click, not a failed retraction."""


class PondFrameChanged(CatchPageInterrupted):
    """The input guard resumed after the screenshot used to choose an action."""


class PondFault(NavigationError):
    def __init__(self, kind: str, message: str, *, frozen_crc: int | None = None) -> None:
        super().__init__(message)
        self.frozen_crc = frozen_crc
        self.kind = kind


class FailureClass(StrEnum):
    NORMAL = "A"
    LOCAL = "B"
    TARGET = "C"
    TASK = "D"
    FATAL = "E"


class Action(StrEnum):
    VERIFY = "复核画面"
    SKIP = "放弃本次目标"
    RESET = "重置钓鱼模块"
    RESTART = "软重启"
    LOCATE = "重新定位"
    RESUMED = "已恢复巡逻"
    STOP = "安全停止"


@dataclass(frozen=True)
class Checkpoint:
    phase: str
    elapsed: float
    catches: int
    casts: int
    steps: int
    bearing: float | None
    bank: Bank | None
    generation: int


@dataclass
class PatrolProgress:
    """One per task. Only failed work consumes budget, never a normal bite/reel wait."""
    vetoes: int = 0
    verify_idle: bool = False
    failed_targets: int = 0
    motion: GroundMotion = field(default_factory=GroundMotion)
    travel: float = 0.0
    walk_checks: int = 0

    @property
    def needs_travel(self) -> bool:
        return self.failed_targets >= MAX_CONSECUTIVE_SCHOOL_FAILURES

    @property
    def stalled(self) -> bool:
        return self.needs_travel and self.walk_checks >= _MAX_UNVERIFIED_STEPS

    @property
    def blocked(self) -> bool:
        return self.vetoes >= _MAX_VETOES

    def veto(self) -> None:
        self.verify_idle = True
        self.vetoes += 1

    def invalidate_view(self) -> None:
        self.travel = 0.0
        self.motion.reset()

    def advanced(self) -> None:
        self.vetoes = self.failed_targets = self.walk_checks = 0
        self.verify_idle = False
        self.invalidate_view()

    def observe_walk(self, frame: Frame, water: Frame | None, now: float, *, walking: bool) -> None:
        # Measure only after an unsuccessful session. Neither camera rotation,
        # elapsed time nor an issued key-down proves we left the old target.
        if not self.failed_targets and not self.vetoes:
            return
        if not walking:
            self.motion.reset()
        step = self.motion.sample(frame, now, water)
        if walking:
            # Earlier, uneventful scans must not exhaust a future recovery.
            if self.needs_travel:
                self.walk_checks += 1
            if step is not None and step[1] <= 0.6:
                self.travel += step[0]
                if self.travel >= _RESUME_TRAVEL_PX:
                    self.advanced()


@dataclass
class Recovery:
    """One per task, outside the restart boundary. Time is foreground-active time."""
    phase: str = "初始化"
    checkpoint: Checkpoint | None = None
    counts: Counter[str] = field(default_factory=Counter)
    restarts: deque[float] = field(default_factory=deque)
    successes: int = 0
    restart_count: int = 0
    seconds: float = 0.0
    streak: int = 0
    stable_seconds: float = 0.0
    last_stable: float | None = None
    started: float | None = None
    deadline: float = 0.0
    kind: str = ""
    cause: str = ""
    level: int = 0
    terminal: str = ""
    restarted: bool = False
    reset: bool = False
    locating: bool = False
    awaiting_motion: int | None = None
    checks: int = 0

    def begin(self, runtime: Runtime, kind: str, cause: str, *, since: float | None = None) -> None:
        if self.started is not None:
            return
        self.started = task_time.monotonic() if since is None else since
        self.deadline = self.started + RECOVERY_SECONDS
        self.counts[kind] += 1
        self.kind, self.cause = kind, cause
        self.streak += 1
        self.stable_seconds = 0.0
        self.last_stable = None
        self.level = self.checks = 0
        self.reset = self.restarted = self.locating = False
        self.awaiting_motion = None
        runtime.log(f"[鱼塘异常] {self.phase}/{kind}：{cause}", detail=True)

    def expired(self, now: float) -> bool:
        return self.started is not None and (now >= self.deadline or self.streak > 5 or self.checks >= 120)

    def escalate(self, now: float) -> Action:
        if self.expired(now):
            return Action.STOP
        if not self.reset:
            self.reset = True
            return Action.RESET
        while self.restarts and self.restarts[0] <= now - 600:
            self.restarts.popleft()
        if self.restarted or len(self.restarts) >= 3:
            return Action.STOP
        self.restarted = True
        self.restarts.append(now)
        self.restart_count += 1
        return Action.RESTART

    def event(self, runtime: Runtime, rod: RodRecovery, level: int, action: Action) -> None:
        self.level = level
        category = (FailureClass.FATAL if level >= 6 else FailureClass.TASK if level >= 4
                    else FailureClass.TARGET if level == 3 else FailureClass.LOCAL)
        now = task_time.monotonic()
        elapsed = now - self.started if self.started is not None else 0.0
        detail = (f"{self.phase}/{self.kind} {category} L{level} {action}，画面={rod.screen}，收竿={rod.attempts}，"
                  f"耗时={elapsed:.1f}s，剩余={max(0.0, self.deadline-now):.1f}s")
        runtime.log(f"[鱼塘恢复] {detail}", detail=action not in (Action.RESTART, Action.STOP))
        session = active_session()
        if session is not None:
            session.evidence.observe("pond_recovery", event=detail, cause=self.cause)

    def stable(self, runtime: Runtime, rod: RodRecovery, now: float, *, walking: bool = True) -> None:
        if self.started is not None:
            self.event(runtime, rod, self.level, Action.RESUMED)
            self.successes += 1
            self.seconds += max(0.0, now - self.started)
            self.started = None
            self.locating = False
            self.awaiting_motion = None
        # Only adjacent walking observations earn time. A fishing break pauses it.
        if walking and self.last_stable is not None and 0 < now - self.last_stable <= 1.5:
            self.stable_seconds += now - self.last_stable
            if self.stable_seconds >= 20:
                self.streak = 0
        self.last_stable = now if walking else None

    def failed(self, reason: str, rod: RodRecovery) -> None:
        self.terminal = reason
        if self.started is None:
            self.kind = "fatal"
            self.counts[self.kind] += 1
            self.cause = reason
        session = active_session()
        now = session.active_seconds() if session is not None else 0.0
        if session is not None:
            session.evidence.save("pond_recovery", reason, details={
                "phase": self.phase, "kind": self.kind, "cause": self.cause, "level": 6,
                "screen": rod.screen.value, "attempts": rod.attempts, "checkpoint": str(self.checkpoint),
                "counts": dict(self.counts), "restarts": self.restart_count, "successes": self.successes,
                "elapsed_s": now - self.started if self.started is not None else 0.0,
                "remaining_s": max(0.0, self.deadline - now), "resumed": False,
            }, generation=session.generation)

    def summary(self) -> str:
        total = self.counts.total()
        return (f"[鱼塘恢复] 异常 {total} 次 {dict(self.counts)}，恢复巡逻 {self.successes} 次"
                f"（{self.successes/max(1, total):.1%}），软重启 {self.restart_count} 次，"
                f"成功平均 {self.seconds/max(1, self.successes):.2f}s，最终异常：{self.terminal or '无'}。")


class Screen(StrEnum):
    UNKNOWN = "unknown"
    IDLE = "idle"
    AIM = "aim"
    LINE = "line"
    REEL = "reel"
    RED = "red"
    TOAST = "caught"
    BOOK = "new_catch"
    POPUP = "popup"
    BLOCKED = "blocked"
    TRANSITION = "transition"


@dataclass
class RodRecovery:
    detect_reticle: Callable[[Frame], CastReticle | None] | None = None
    on_catch: Callable[[CastCaught], None] | None = None
    done: Callable[[], bool] | None = None
    reel_timeout: float = 45.0
    record_harvest: bool = True
    attempts: int = 0
    next_click: float = 0.0
    last_click_crc: int | None = None
    nested_until: float | None = None
    screen: Screen = Screen.UNKNOWN
    handled: set[Screen] = field(default_factory=set)
    recovery: Recovery = field(default_factory=Recovery)
    # A pending cast is a receipt, not a target. A late settlement consumes it once.
    pending: tuple[int, bool] | None = None
    cast_generation: int | None = None
    timed_cancelled: bool = False
    dialogue_safe: Callable[[Frame], bool] | None = None

    def new_cast(self) -> None:
        self.timed_cancelled = False
        self.attempts = 0
        self.handled.clear()
        self.last_click_crc = None
        self.screen = Screen.UNKNOWN

    @staticmethod
    def catch_page(runtime: Runtime, detector: DialogueDetector, frame: Frame) -> bool:
        hit = detector.detect(frame)
        return hit is not None and hit.kind != "choice" and _is_known_fish_name(_read_catch_dialogue(runtime, frame).name)

    def observe(
        self, runtime: Runtime, vision: FishingVision, detector: DialogueDetector, frame: Frame,
        red_roi: tuple[int, int, int, int],
    ) -> Screen:
        if is_map_overlay_frame(frame) or detect_incoming_call_popup(frame) is not None:
            return Screen.BLOCKED
        dialogue = detector.detect(frame)
        if dialogue is not None:
            if dialogue.kind != "choice" and _is_known_fish_name(_read_catch_dialogue(runtime, frame).name):
                return Screen.BOOK
            return Screen.BLOCKED
        if has_fishing_blocking_popup_cue(frame):
            return Screen.POPUP
        if score_catch_toast_frame(frame) > 0:
            return Screen.TOAST
        tab = vision.tool_tab_ready and vision.is_tool_visible(frame)
        equipped = vision.rod_action_ready and vision.is_fishing_rod_equipped(frame)
        active = vision.rod_action_ready and vision.is_fishing_rod_active(frame)
        if self.detect_reticle is not None and self.detect_reticle(frame) is not None:
            return Screen.AIM
        if not tab and not equipped:
            if vision.detect_bite(frame) is not None:
                return Screen.REEL
            if self.pending is not None and vision.detect_red_line(frame, region=red_roi) is not None:
                return Screen.RED
        if not active and (equipped or (tab and not vision.rod_action_ready)):
            return Screen.IDLE
        if active and not tab and not equipped:
            return Screen.LINE
        # No positive animation template: treat this as a waiting state, never as idle.
        return Screen.TRANSITION if self.attempts and not active else Screen.UNKNOWN

    def _land(
        self, runtime: Runtime, adapter: ForegroundInput, vision: FishingVision,
        detector: DialogueDetector, frame: Frame, red_roi: tuple[int, int, int, int], deadline: float,
    ) -> None:
        outcome: str = self.screen.value
        dialogue = frame if self.screen == Screen.BOOK else None
        toasts = (frame.copy(),) if self.screen == Screen.TOAST else ()
        pauses = 0
        if self.screen in (Screen.REEL, Screen.RED):
            self.handled.update((Screen.REEL, Screen.RED))
            reel = run_reel_loop(
                adapter, vision, capture_frame=runtime.capture, sleep_fn=runtime.sleep,
                is_stopped=lambda: runtime.stopped or self.finished() or task_time.monotonic() >= deadline,
                now_fn=task_time.monotonic, detect_dialogue=detector.detect, detect_reticle=self.detect_reticle,
                guard_recast=True, allow_background=False, red_line_bounds=red_roi,
                initial_lift_s=0.0 if self.screen == Screen.RED else INITIAL_LIFT_HOLD_S,
                reel_timeout=min(self.reel_timeout, deadline - task_time.monotonic()),
            )
            outcome, pauses = reel.outcome, reel.red_events
            dialogue, toasts = reel.dialogue_frame, tuple(reel.catch_toast_frames)
            # The standard loop can also infer "caught" from a returning HUD. In recovery
            # that can simply mean a successful retract; do not invent a receipt.
            if outcome == "caught" and not reel.toast_detected:
                return
        if outcome not in ("new_catch", "caught") or runtime.stopped or self.finished():
            return
        if task_time.monotonic() >= deadline:
            return
        if outcome == "new_catch":
            if dialogue is None:
                return
            if not self.catch_page(runtime, detector, dialogue):
                return
            self.handled.add(Screen.BOOK)
        self.handled.add(Screen.TOAST)
        result = settle_catch_outcome(
            runtime, vision, detector, reel_outcome=outcome, cast_idx=self.pending[0] if self.pending else 0,
            red_pauses=pauses, record_harvest=self.record_harvest, dialogue_frame=dialogue, toast_frames=toasts,
            guard_pages=True,
        )
        if isinstance(result, CastCaught):
            if self.pending and self.on_catch:
                self.on_catch(result)
            if result.dialogue_blocked:
                raise NavigationError("渔获结算后出现未确认的对话，已停止自动操作。")

    def finished(self) -> bool:
        return self.done is not None and self.done()

    def finish_timed_cast(
        self, runtime: PondRuntime, adapter: ForegroundInput, vision: FishingVision,
        detector: DialogueDetector, *, capture: Callable[[], Frame | None], red_roi: tuple[int, int, int, int],
    ) -> bool:
        """A timed stop may retract once, never restart, land a fish or dismiss a dialog."""
        adapter.release()
        if self.recovery.started is not None or not vision.rod_action_ready:
            return False
        deadline = task_time.monotonic() + 4.0
        previous = Screen.UNKNOWN
        for _ in range(28):
            if runtime.stopped or task_time.monotonic() >= deadline or adapter.generation != self.cast_generation:
                return False
            frame = capture()
            if frame is None or runtime.stopped:
                return False
            self.screen = self.observe(runtime, vision, detector, frame, red_roi)
            now = task_time.monotonic()
            if runtime.stopped or now >= deadline or adapter.generation != self.cast_generation:
                return False
            if self.screen not in (Screen.IDLE, Screen.LINE, Screen.UNKNOWN, Screen.TRANSITION):
                return False
            if self.screen == previous == Screen.IDLE:
                self.pending = None
                return True
            if (self.screen == previous == Screen.LINE and not self.timed_cancelled
                    and not self.attempts and not self.handled and now >= self.next_click):
                self.attempts += 1
                runtime.retract()
            previous = self.screen
            runtime.sleep(0.15)
        return False

    def confirm(
        self, runtime: Runtime, adapter: ForegroundInput, vision: FishingVision,
        detector: DialogueDetector, first: Frame, *, capture: Callable[[], Frame | None],
        red_roi: tuple[int, int, int, int], deadline: float, allow_pull: bool = True,
        can_pull: Callable[[Frame], bool] | None = None,
    ) -> Frame | None:
        """Wait through transitions; a failed pulse never authorizes the next pulse."""
        adapter.release()
        start = task_time.monotonic()
        until = min(deadline, start + 10.0)
        generation = getattr(adapter, "generation", 0)
        if runtime.stopped or self.finished() or start >= deadline:
            return None
        previous = self.observe(runtime, vision, detector, first, red_roi)
        handled = self.handled
        allow_pull = allow_pull and not handled.intersection((Screen.BOOK, Screen.REEL, Screen.TOAST))
        for _ in range(70):
            if runtime.stopped or self.finished() or task_time.monotonic() >= until:
                break
            runtime.sleep(0.15)
            if runtime.stopped or self.finished():
                break
            frame = capture()
            if frame is None or generation != getattr(adapter, "generation", 0):
                previous = Screen.UNKNOWN
                generation = getattr(adapter, "generation", 0)
                continue
            self.screen = self.observe(runtime, vision, detector, frame, red_roi)
            now = task_time.monotonic()
            if runtime.stopped or self.finished() or now >= until:
                break
            if generation != getattr(adapter, "generation", 0):
                previous = Screen.UNKNOWN
                generation = getattr(adapter, "generation", 0)
                continue
            if self.screen != previous:
                previous = self.screen
                continue
            if self.screen == Screen.IDLE:
                if self.last_click_crc is not None and self.last_click_crc == zlib.crc32(np.ascontiguousarray(frame)):
                    continue
                runtime.log("[鱼塘恢复] 空闲状态已连续确认。", detail=True)
                return frame
            if self.screen in (Screen.BOOK, Screen.TOAST, Screen.REEL, Screen.RED) and self.screen not in handled:
                handled.add(self.screen)
                allow_pull = False
                runtime.log(f"[鱼塘恢复] 识别到 {self.screen}，转入收线或结算。", detail=True)
                self.nested_until = deadline
                try:
                    self._land(runtime, adapter, vision, detector, frame, red_roi, deadline)
                finally:
                    self.nested_until = None
                until = min(deadline, task_time.monotonic() + 5.0)
                previous = Screen.UNKNOWN
            elif self.screen == Screen.POPUP and self.screen not in handled:
                handled.add(self.screen)
                self.nested_until = deadline
                try:
                    dismiss_fishing_blocking_popup(runtime, frame, max_steps=1, defer_monthly_card_with_skip=True)
                finally:
                    self.nested_until = None
                previous = Screen.UNKNOWN
            elif self.screen == Screen.LINE and allow_pull and self.attempts < 2 and now >= self.next_click:
                crc = zlib.crc32(np.ascontiguousarray(frame))
                if crc == self.last_click_crc:
                    continue  # The capture backend may still be serving the pre-click frame.
                # Only the first, voluntary pull may be cancelled. Once sent,
                # bounded rod recovery must still verify its outcome.
                if not self.attempts and can_pull is not None:
                    if not can_pull(frame):
                        raise PullDeferred
                    if (runtime.stopped or self.finished() or task_time.monotonic() >= until
                            or generation != getattr(adapter, "generation", 0)):
                        break
                self.last_click_crc = crc
                self.attempts += 1
                runtime.log(f"[鱼塘恢复] 已复核激活鱼竿，收竿 {self.attempts}/2。", detail=True)
                if runtime.stopped or self.finished() or generation != getattr(adapter, "generation", 0):
                    break
                self.next_click = now + 2.8
                sent = runtime.retract() if isinstance(runtime, PondRuntime) else adapter.click_mouse(0, seconds=0.08)
                if not sent:
                    adapter.release()
                    runtime.log("[鱼塘恢复] 收竿输入未确认送达，等待画面反馈。", detail=True)
                self.next_click = task_time.monotonic() + 2.8
                previous = Screen.UNKNOWN
        return None


class PondRuntime(Runtime):
    """Apply one active-clock deadline to nested dialog, network and settlement helpers."""
    rod: RodRecovery | None = None
    _alt_click = False

    def _remaining(self) -> float:
        rod = self.rod
        if rod is None:
            return float("inf")
        deadline = rod.nested_until
        if rod.recovery.started is not None:
            deadline = rod.recovery.deadline
        if deadline is None:
            return float("inf")
        left = deadline - task_time.monotonic()
        if left <= 0 or rod.finished():
            raise PondFault("deadline", "达到任务或恢复时限，停止本次恢复。")
        return left

    def _foreground_guard(self, *, require_foreground: bool = False) -> None:
        super()._foreground_guard(require_foreground=require_foreground)
        self._remaining()
        self._check_frame_generation()

    def _foreground_input(self) -> ForegroundInput:
        adapter = super()._foreground_input()
        adapter.verify_press = self._check_frame_generation
        return adapter

    def _check_frame_generation(self) -> None:
        session = active_session()
        if session is not None and self._viewport_generation is not None and session.generation != self._viewport_generation:
            raise PondFrameChanged("游戏已恢复前台，丢弃暂停前的操作。")

    def click(self, x: int, y: int, *, post_delay: float = 0.45, hold_alt: bool = False) -> bool:
        self._alt_click = hold_alt
        try:
            return super().click(x, y, post_delay=post_delay, hold_alt=hold_alt)
        finally:
            self._alt_click = False

    def sleep(self, seconds: float) -> None:
        super().sleep(min(seconds, self._remaining()))
        # Runtime.click waits after pressing Alt. Abort before the positional click;
        # its finally block still releases the cursor key.
        if self._alt_click:
            self._check_frame_generation()

    def capture(self, *, stop_on_bad_frame: bool = True) -> Frame:
        self._remaining()
        return super().capture(stop_on_bad_frame=stop_on_bad_frame)

    def retract(self) -> bool:
        # A positional click would warp the cursor and can turn the camera.
        self._foreground_guard(require_foreground=True)
        return not self.stopped and self._foreground_input().click_mouse(0, seconds=0.08)
