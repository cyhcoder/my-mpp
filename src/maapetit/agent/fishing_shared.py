"""Shared runtime helpers for pond, coastal patrol, and bazaar bridge fishing actions.

Centralizes shared runtime mechanics across `inland_lake_fishing`, `coastal_fishing`, and
`bazaar_bridge_fishing` while preserving all mode-specific vision thresholds,
HSV/ROI boxes, timing constants, and public action registrations.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, assert_never
import zlib

from maapetit.agent import debug_hud, fishing_vision as _fv, food_vision as _food_v
from maapetit.agent.fishing_vision import (
    BiteHit,
    CENTER_TOAST_ROI,
    MAX_EAT_ATTEMPTS,
    NO_STAMINA_KEYWORDS,
    ReelNetworkStatus,
)
from maapetit.agent.img_types import Frame
from maapetit.agent.navigation import controller as _nav_ctrl
from maapetit.agent.network_recovery import (
    NetworkFatal,
    NetworkOk,
    NetworkReconnectGuard,
    NetworkRecovered,
    NetworkRecoveryOutcome,
    NetworkStopped,
)
from maapetit.agent.protocols import (
    CoastalVisionProtocol,
    DialogueDetectorProtocol,
    FishingVisionProtocol,
    FoodVisionProtocol,
    ForegroundInputProtocol,
    RuntimeProtocol,
)
from maapetit.agent.task_control import task_time
from maapetit.agent.time_budget import timed

if TYPE_CHECKING:
    from maapetit.agent.coastal_vision import CastReticle


@dataclass(frozen=True)
class FishingModeConfig:
    """Immutable per-mode configuration passed to shared fishing runtime helpers."""

    mode_label: str
    pitch_steps: int = 12
    pitch_dy: int = 240
    pitch_settle_s: float = 0.12


def _never_expired() -> bool:
    return False


def _never_escaped(_frame: Frame, _now: float, _start: float) -> bool:
    return False


def _noop() -> None:
    return None


def is_zero_hunger(food_vision: FoodVisionProtocol, frame: Frame) -> bool:
    """Return True when the food HUD is visible and hunger is depleted."""
    if not food_vision.ready:
        return False
    st = food_vision.inspect(frame)
    return bool(st.hud_visible and st.hunger_zero)


def pitch_to_top_down(
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    mode: FishingModeConfig,
    *,
    steps: int | None = None,
    dy_step: int | None = None,
    settle_s: float | None = None,
) -> None:
    """Push third-person camera pitch smoothly down to the maximum top-down angle."""
    resolved_steps = mode.pitch_steps if steps is None else steps
    resolved_dy = mode.pitch_dy if dy_step is None else dy_step
    resolved_settle_s = mode.pitch_settle_s if settle_s is None else settle_s
    adapter.check()
    for _ in range(resolved_steps):
        if runtime.stopped:
            return
        # Already a paced multi-step push (own `steps`/`dy_step`/sleep cadence); skip the
        # humanize sub-stepping so recalibration doesn't balloon from a few 0.03s ticks.
        _nav_ctrl.relative_camera(runtime.controller, 0, resolved_dy, humanize=False)
        runtime.sleep(0.03)
    runtime.sleep(resolved_settle_s)


@dataclass(frozen=True)
class StaminaReady:
    frame: Frame
    eats_added: int = 0
    released: bool = False


@dataclass(frozen=True)
class StaminaExhausted:
    frame: Frame


EnsureStaminaOutcome = StaminaReady | StaminaExhausted


def _perform_fishing_eat(
    runtime: RuntimeProtocol,
    food_vision: FoodVisionProtocol,
    frame: Frame,
    fishing_vision: FishingVisionProtocol,
    dialogue_detector: DialogueDetectorProtocol | None,
    *,
    toast_check: Callable[[Frame], bool] | None = None,
) -> tuple[bool, int, Frame]:
    return _food_v.perform_safe_eat(
        runtime, food_vision, frame,
        max_attempts=MAX_EAT_ATTEMPTS,
        stamina_toast_active_fn=toast_check,
        eat_rejected_fn=food_vision.eat_rejected if food_vision.ready else None,
        idle_hud_ready_fn=_fv.make_idle_hud_ready_fn(fishing_vision),
        pre_eat_ready_fn=_fv.make_pre_eat_ready_fn(
            fishing_vision, dialogue_detector=dialogue_detector
        ),
        pre_eat_timeout_s=5.2,
        pre_eat_settle_s=0.35,
    )


def ensure_stamina(
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    food_vision: FoodVisionProtocol,
    frame: Frame,
    *,
    auto_eat: bool,
    mode: FishingModeConfig,
    fishing_vision: FishingVisionProtocol,
    dialogue_detector: DialogueDetectorProtocol | None = None,
) -> EnsureStaminaOutcome:
    """Ensure character is not at 0 hunger, returning a typed stamina outcome."""
    if not food_vision.ready:
        return StaminaReady(frame=frame)
    food_st = food_vision.inspect(frame)
    if not (food_st.hud_visible and food_st.hunger_zero):
        return StaminaReady(frame=frame)
    adapter.release()
    if not auto_eat:
        runtime.log(f"检测到饥饿值为 0 且未开启自动吃食物，{mode.mode_label}安全停止。")
        return StaminaExhausted(frame=frame)
    if not food_st.food_configured:
        runtime.log(f"检测到饥饿值为 0，但快捷栏未配置食物，{mode.mode_label}安全停止。")
        return StaminaExhausted(frame=frame)
    with timed("eat"):
        ate_ok, eaten_now, latest = _perform_fishing_eat(
            runtime, food_vision, frame, fishing_vision, dialogue_detector,
        )
    if ate_ok:
        if eaten_now > 0:
            runtime.log("检测到饥饿值为 0，已自动按 Z 补充食物。", detail=True)
        return StaminaReady(frame=latest, eats_added=eaten_now, released=True)
    if not runtime.stopped:
        final = food_vision.inspect(latest)
        if final.hud_visible and not final.food_configured:
            reason = "快捷栏已无食物"
        elif (fishing_vision.tool_tab_ready or fishing_vision.rod_action_ready) and not _fv.is_idle_hud(
            fishing_vision, latest
        ):
            reason = "进食时未能等到工具空闲或界面恢复"
        else:
            reason = "自动进食未能确认体力恢复，请检查界面遮挡和快捷食物状态"
        runtime.log(f"{reason}，{mode.mode_label}安全停止。")
    return StaminaExhausted(frame=latest)


@dataclass(frozen=True)
class FallbackEatRecovered:
    eaten: int
    next_recoveries: int


@dataclass(frozen=True)
class FallbackEatUnconfirmed:
    eaten: int
    next_recoveries: int


@dataclass(frozen=True)
class FallbackEatBlocked:
    next_recoveries: int


@dataclass(frozen=True)
class FallbackEatStopped:
    next_recoveries: int


FallbackEatOutcome = (
    FallbackEatRecovered
    | FallbackEatUnconfirmed
    | FallbackEatBlocked
    | FallbackEatStopped
)


def try_fallback_eat(
    runtime: RuntimeProtocol,
    food_vision: FoodVisionProtocol,
    ref_frame: Frame,
    *,
    auto_eat: bool,
    exhausted_recoveries: int,
    reason: str,
    mode: FishingModeConfig,
    fishing_vision: FishingVisionProtocol,
    adapter: ForegroundInputProtocol | None = None,
    dialogue_detector: DialogueDetectorProtocol | None = None,
    retract_fn: Callable[[], Frame | None] | None = None,
) -> FallbackEatOutcome:
    """Attempt one fallback `[Z]` eat after a stamina toast."""
    if adapter is not None:
        adapter.release()
    if not auto_eat or exhausted_recoveries >= MAX_EAT_ATTEMPTS:
        runtime.log(f"{reason}，{mode.mode_label}安全停止。")
        return FallbackEatBlocked(next_recoveries=exhausted_recoveries)
    st_now = food_vision.inspect(ref_frame) if food_vision.ready else None
    if st_now is not None and st_now.hud_visible and not st_now.food_configured:
        runtime.log(f"检测到角色没有力气且快捷栏未配置食物，{mode.mode_label}安全停止。")
        return FallbackEatBlocked(next_recoveries=exhausted_recoveries)
    if retract_fn is not None:
        idle = retract_fn()
        if idle is None:
            return FallbackEatBlocked(next_recoveries=exhausted_recoveries)
        ref_frame = idle
    else:
        ref_frame = _fv.retract_if_line_still_active(
            runtime, adapter, fishing_vision, ref_frame, retract_fn=_fv.retract_cast_and_wait,
        )
    if runtime.stopped:
        return FallbackEatStopped(next_recoveries=exhausted_recoveries)
    next_recoveries = exhausted_recoveries + 1
    toast_chk = (
        lambda f: runtime.find_text(
            NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=f, ignore_case=True
        )
        is not None
    )
    recovered, eaten, _ = _perform_fishing_eat(
        runtime, food_vision, ref_frame, fishing_vision, dialogue_detector, toast_check=toast_chk,
    )
    if runtime.stopped:
        return FallbackEatStopped(next_recoveries=next_recoveries)
    if recovered:
        return FallbackEatRecovered(eaten=int(eaten), next_recoveries=next_recoveries)
    return FallbackEatUnconfirmed(eaten=int(eaten), next_recoveries=next_recoveries)


def make_overlay_dismisser(
    runtime: RuntimeProtocol,
) -> Callable[[Frame], bool]:
    """Build a single-arg overlay dismisser for `NetworkReconnectGuard` and `run_reel_loop`."""
    return lambda img: _fv.dismiss_fishing_blocking_popup(runtime, img)[0]


def check_network_guard(
    network_guard: NetworkReconnectGuard,
    runtime: RuntimeProtocol,
    frame: Frame,
    vision: FishingVisionProtocol,
    adapter: ForegroundInputProtocol,
    *,
    require_visual_hint: bool = True,
    dismiss_overlay_fn: Callable[[Frame], bool] | None = None,
) -> NetworkRecoveryOutcome:
    """Run `network_guard.check_and_recover` with the standard fishing overlay dismisser."""
    overlay_fn = (
        dismiss_overlay_fn
        if dismiss_overlay_fn is not None
        else make_overlay_dismisser(runtime)
    )
    return network_guard.check_and_recover(
        runtime,
        frame,
        fishing_vision=vision,
        adapter=adapter,
        require_visual_hint=require_visual_hint,
        dismiss_overlay_fn=overlay_fn,
    )


def make_reel_network_checker(
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    vision: FishingVisionProtocol,
    network_guard: NetworkReconnectGuard | None,
    *,
    on_fatal: Callable[[str], None] | None = None,
    dismiss_overlay_fn: Callable[[Frame], bool] | None = None,
) -> Callable[[Frame], ReelNetworkStatus | None] | None:
    """Build the `check_network_disconnect` callback passed to `run_reel_loop`."""
    if network_guard is None:
        return None
    overlay_fn = (
        dismiss_overlay_fn
        if dismiss_overlay_fn is not None
        else make_overlay_dismisser(runtime)
    )

    def _check(img: Frame) -> ReelNetworkStatus | None:
        net_res = check_network_guard(
            network_guard,
            runtime,
            img,
            vision,
            adapter,
            require_visual_hint=True,
            dismiss_overlay_fn=overlay_fn,
        )
        match net_res:
            case NetworkFatal(message=msg):
                if on_fatal is not None:
                    on_fatal(msg)
                return "failed"
            case NetworkRecovered():
                return "recovered"
            case NetworkStopped():
                return "stopped"
            case NetworkOk():
                return None
            case _ as unreachable:
                assert_never(unreachable)

    return _check


@dataclass(frozen=True)
class CastConfirmed:
    frame: Frame


@dataclass(frozen=True)
class CastConfirmStamina:
    frame: Frame


@dataclass(frozen=True)
class CastUnconfirmed:
    frame: Frame


@dataclass(frozen=True)
class CastConfirmStopped:
    pass


CastConfirmOutcome = (
    CastConfirmed | CastConfirmStamina | CastUnconfirmed | CastConfirmStopped
)


def confirm_cast_entered(
    runtime: RuntimeProtocol,
    vision: FishingVisionProtocol,
    *,
    initial_frame: Frame | None = None,
    timeout_s: float = 2.2,
    poll_s: float = 0.12,
    defer_capture: bool = False,
) -> CastConfirmOutcome:
    """Confirm that a cast entered the fishing state (bottom-right Tab disappears)."""
    # With a Tab template the first meaningful observation is after the settle wait.
    if not defer_capture or not vision.tool_tab_ready:
        check_frame = initial_frame if initial_frame is not None else runtime.capture()
        if runtime.stopped:
            return CastConfirmStopped()
        if not vision.tool_tab_ready:
            return CastConfirmed(frame=check_frame)
    cast_confirm_deadline = task_time.monotonic() + timeout_s
    while task_time.monotonic() < cast_confirm_deadline and not runtime.stopped:
        runtime.sleep(poll_s)
        if defer_capture and runtime.stopped:
            return CastConfirmStopped()
        check_frame = runtime.capture()
        if not vision.is_tool_visible(check_frame):
            has_stamina_toast = (
                runtime.find_text(
                    NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame, ignore_case=True
                )
                is not None
            )
            if runtime.stopped:
                return CastConfirmStopped()
            if has_stamina_toast:
                return CastConfirmStamina(frame=check_frame)
            return CastConfirmed(frame=check_frame)
    if runtime.stopped:
        return CastConfirmStopped()
    check_frame = runtime.capture()
    if (
        runtime.find_text(
            NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=check_frame, ignore_case=True
        )
        is not None
    ):
        return CastConfirmStamina(frame=check_frame)
    return CastUnconfirmed(frame=check_frame)


@dataclass(frozen=True)
class BiteDetected:
    hit: BiteHit
    frame: Frame


@dataclass(frozen=True)
class BiteEarlyDialogue:
    frame: Frame


@dataclass(frozen=True)
class BiteTimeout:
    frame: Frame | None


@dataclass(frozen=True)
class BiteEscaped:
    frame: Frame | None
    retracted: bool = False


@dataclass(frozen=True)
class BiteCancelled:
    frame: Frame


@dataclass(frozen=True)
class BiteStamina:
    frame: Frame


@dataclass(frozen=True)
class BiteDurationReached:
    frame: Frame | None
    cast_cancelled: bool = False


@dataclass(frozen=True)
class BiteNetworkRecovered:
    frame: Frame | None


@dataclass(frozen=True)
class BiteNetworkFailed:
    message: str
    frame: Frame


@dataclass(frozen=True)
class BiteStopped:
    pass


BiteWaitOutcome = (
    BiteDetected
    | BiteEarlyDialogue
    | BiteTimeout
    | BiteEscaped
    | BiteCancelled
    | BiteStamina
    | BiteDurationReached
    | BiteNetworkRecovered
    | BiteNetworkFailed
    | BiteStopped
)


@dataclass(frozen=True)
class _DimBiteEvidence:
    at: float
    cx: int
    cy: int
    signature: int
    generation: int | None


@dataclass
class _DimBiteProbe:
    """One confirmed cast, shared by regular polls and the final pre-retract capture."""

    vision: _fv.FishingVision
    ready_at: float
    next_at: float = 0.0
    pending: _DimBiteEvidence | None = None

    def check(self, runtime: RuntimeProtocol, frame: Frame, now: float, *, final: bool = False) -> BiteHit | None:
        # The last chance before a pull may skip the poll interval, never the splash delay.
        if now < self.ready_at or (not final and now < self.next_at) or runtime.stopped:
            return None
        self.next_at = now + 0.135
        previous, self.pending = self.pending, None
        if not self.vision.rod_action_ready or not self.vision.tool_tab_ready:
            return None
        hit = self.vision.detect_dim_bite(frame)
        # Only pay for the additional HUD checks on a plausible template match.
        if (hit is None or runtime.stopped or not _fv.is_cast_line_active(self.vision, frame)
                or _fv.has_fishing_blocking_popup_cue(frame) or _fv.is_map_overlay_frame(frame)
                or _fv.detect_incoming_call_popup(frame) is not None):
            return None
        if hit.cc_score >= 0.955 and hit.sq_score >= 0.92:
            return hit

        # A capture buffer may be overwritten in place or a frozen frame copied verbatim.
        signature = zlib.crc32(frame if frame.flags.c_contiguous else frame.tobytes())
        generation = getattr(runtime, "_viewport_generation", None)
        x, y, w, h = hit.box
        cx, cy = x + w // 2, y + h // 2
        if previous is not None and generation == previous.generation:
            if signature == previous.signature:
                self.pending = previous  # A duplicate must not renew the confirmation window.
                return None
            if 0 < now - previous.at <= 0.42 and (cx - previous.cx) ** 2 + (cy - previous.cy) ** 2 <= 30 ** 2:
                return hit
        self.pending = _DimBiteEvidence(now, cx, cy, signature, generation)
        return None


def _late_bite(
    runtime: RuntimeProtocol, vision: FishingVisionProtocol, detector: DialogueDetectorProtocol,
    dim_probe: _DimBiteProbe | None, duration_expired_fn: Callable[[], bool],
) -> BiteDetected | BiteEarlyDialogue | BiteStopped | BiteDurationReached | None:
    if runtime.stopped:
        return BiteStopped()
    latest = runtime.capture()
    if runtime.stopped:
        return BiteStopped()
    hit = vision.detect_bite(latest)
    if hit is None:
        if detector.detect(latest) is not None:
            return BiteEarlyDialogue(latest)  # Settle a catch already received even at the deadline.
        if dim_probe is not None:
            hit = dim_probe.check(runtime, latest, task_time.monotonic(), final=True)
    if runtime.stopped:
        return BiteStopped()
    if dim_probe is not None and duration_expired_fn():
        return BiteDurationReached(frame=latest)
    return BiteDetected(hit, latest) if hit is not None else None


def wait_for_bite(
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    vision: FishingVisionProtocol,
    detector: DialogueDetectorProtocol,
    food_vision: FoodVisionProtocol,
    *,
    initial_frame: Frame | None,
    bite_timeout: float,
    duration_expired_fn: Callable[[], bool] = _never_expired,
    network_guard: NetworkReconnectGuard | None = None,
    check_escape: Callable[[Frame, float, float], bool] = _never_escaped,
    reset_escape: Callable[[], None] = _noop,
    poll_period_s: float | None = None,
    dim_probe: _DimBiteProbe | None = None,
    on_escape: Callable[[float], BiteEscaped | None] | None = None,
) -> BiteWaitOutcome:
    """Wait for the golden hook bite icon while monitoring popups, network disconnects, and escape."""
    bite_deadline = task_time.monotonic() + bite_timeout
    bite_start = task_time.monotonic()
    tab_return_streak = occluded_hud_streak = 0
    last_popup_check_at = last_net_check_at = bite_start
    frame = initial_frame
    dismiss_overlay = make_overlay_dismisser(runtime)

    def _map_network_outcome(
        outcome: NetworkRecoveryOutcome,
        current_frame: Frame,
    ) -> BiteWaitOutcome | None:
        match outcome:
            case NetworkFatal(message=msg):
                return BiteNetworkFailed(message=msg, frame=current_frame)
            case NetworkStopped():
                return BiteStopped()
            case NetworkRecovered(frame=rec_frame):
                return BiteNetworkRecovered(frame=rec_frame)
            case NetworkOk():
                return None
            case _ as unreachable:
                assert_never(unreachable)

    while task_time.monotonic() < bite_deadline and not runtime.stopped:
        if duration_expired_fn():
            return BiteStopped() if runtime.stopped else BiteDurationReached(frame=frame)
        scan_started = task_time.monotonic() if poll_period_s is not None else 0.0
        frame = runtime.capture()
        now_b = task_time.monotonic()
        if network_guard is not None and (now_b - last_net_check_at) >= 1.0:
            last_net_check_at = now_b
            net_res = check_network_guard(
                network_guard, runtime, frame, vision, adapter, dismiss_overlay_fn=dismiss_overlay,
            )
            early_net = _map_network_outcome(net_res, frame)
            if early_net is not None:
                return early_net

        hit = vision.detect_bite(frame)
        if hit is None and detector.detect(frame) is not None:
            return BiteStopped() if runtime.stopped else BiteEarlyDialogue(frame=frame)
        if hit is None and dim_probe is not None:
            hit = dim_probe.check(runtime, frame, now_b)
            if runtime.stopped:
                return BiteStopped()
            if hit is not None and duration_expired_fn():
                return BiteDurationReached(frame=frame)
        if hit is not None:
            if debug_hud.is_active():
                cc_v = float(getattr(hit, "cc_score", 0.0) or 0.0)
                sq_v = float(getattr(hit, "sq_score", 0.0) or 0.0)
                sc_v = float(getattr(hit, "scale", 1.0) or 1.0)
                debug_hud.update_fishing(
                    phase="bite_detected",
                    phase_label="检测到咬钩",
                    detail=f"咬钩命中 (cc={cc_v:.2f}, sq={sq_v:.2f}, scale={sc_v:.2f})",
                    bite={
                        "elapsed_s": max(0.0, now_b - bite_start),
                        "timeout_s": bite_timeout,
                        "cc_score": cc_v,
                        "sq_score": sq_v,
                        "scale": sc_v,
                        "hit": True,
                        "fish_present": True,
                    },
                    force=True,
                )
            return BiteStopped() if runtime.stopped else BiteDetected(hit=hit, frame=frame)

        if (now_b - last_popup_check_at) >= 1.2:
            last_popup_check_at = now_b
            popup_hit = _fv.has_fishing_blocking_popup_cue(frame)
            rod_occluded = False
            if (
                not popup_hit
                and vision.rod_action_ready
                and not _fv.is_idle_hud(vision, frame)
                and not _fv.is_cast_line_active(vision, frame)
            ):
                occluded_hud_streak += 1
                rod_occluded = occluded_hud_streak >= 2
            else:
                occluded_hud_streak = 0
            if popup_hit or rod_occluded:
                if dim_probe is not None:
                    dim_probe.pending = None
                cleared, after_pop = _fv.dismiss_fishing_blocking_popup(runtime, frame)
                occluded_hud_streak = 0
                if cleared:
                    tab_return_streak = 0
                    reset_escape()
                    frame = after_pop
                    continue
                last_popup_check_at = now_b + 3.8

        if vision.tool_tab_ready and (now_b - bite_start) >= 1.8:
            if vision.is_tool_visible(frame):
                if dim_probe is not None:
                    dim_probe.pending = None
                tab_return_streak += 1
                if tab_return_streak >= 3:
                    if network_guard is not None:
                        tab_net = check_network_guard(
                            network_guard,
                            runtime,
                            frame,
                            vision,
                            adapter,
                            dismiss_overlay_fn=dismiss_overlay,
                        )
                        early_tab = _map_network_outcome(tab_net, frame)
                        if early_tab is not None:
                            return early_tab
                    if vision.rod_action_ready and not vision.is_fishing_rod_equipped(frame):
                        cleared_tab, _ = _fv.dismiss_fishing_blocking_popup(runtime, frame)
                        if cleared_tab:
                            tab_return_streak = occluded_hud_streak = 0
                            continue
                    cancelled_by_stamina = (
                        is_zero_hunger(food_vision, frame)
                        or runtime.find_text(
                            NO_STAMINA_KEYWORDS, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True
                        )
                        is not None
                    )
                    if runtime.stopped:
                        return BiteStopped()
                    if duration_expired_fn():
                        return BiteDurationReached(frame=frame, cast_cancelled=True)
                    if cancelled_by_stamina:
                        return BiteStamina(frame=frame)
                    return BiteCancelled(frame=frame)
            else:
                tab_return_streak = 0

        if check_escape(frame, now_b, bite_start):
            if debug_hud.is_active():
                debug_hud.update_fishing(
                    phase="retreating",
                    phase_label="丢失鱼影回退",
                    detail="落点附近鱼影已游走，提前收竿重寻",
                    clear_timer=True,
                    fish_shadow={"state": "retreating", "retreat_reason": "鱼影游走"},
                    force=True,
                )
            if runtime.stopped:
                return BiteStopped()
            if duration_expired_fn():
                return BiteDurationReached(frame=frame)
            if on_escape is not None:
                late = _late_bite(runtime, vision, detector, dim_probe, duration_expired_fn)
                if runtime.stopped:
                    return BiteStopped()
                if late is not None:
                    return late
                escaped = on_escape(bite_start)
                if escaped is None:
                    # The pond guard vetoed the click. Keep this cast's deadline,
                    # network cadence and popup state instead of starting a new wait.
                    continue
                return escaped
            return BiteEscaped(frame=frame)

        if debug_hud.is_active():
            debug_hud.update_fishing(
                phase="waiting_bite",
                phase_label="等待咬钩中",
                detail="监控咬钩图标与落点鱼影中",
                timer_label="等咬钩超时",
                elapsed_s=max(0.0, now_b - bite_start),
                timeout_s=bite_timeout,
                bite={
                    "elapsed_s": max(0.0, now_b - bite_start),
                    "timeout_s": bite_timeout,
                    "tab_streak": tab_return_streak,
                    "hit": False,
                },
            )
        # Do not compress the three-frame Tab return guard into a transient HUD flash.
        if poll_period_s is None or tab_return_streak:
            runtime.sleep(0.06)
        else:
            runtime.sleep(max(0.015, poll_period_s - (task_time.monotonic() - scan_started)))

    if runtime.stopped:
        return BiteStopped()
    if duration_expired_fn():
        return BiteDurationReached(frame=frame)
    if debug_hud.is_active():
        debug_hud.update_fishing(
            phase="bite_timeout",
            phase_label="等咬钩超时",
            detail=f"等待 {bite_timeout:.0f}s 未咬钩，收竿重寻",
            clear_timer=True,
            fish_shadow={"state": "retreating", "retreat_reason": "等咬钩超时"},
            force=True,
        )
    return BiteTimeout(frame=frame)


@dataclass(frozen=True)
class CastReelPolicy:
    unconfirmed_cast_log_fmt: str
    escaped_retract_log_fmt: str
    incomplete_reel_log_fmt: str
    red_line_bounds: tuple[int, int, int, int]
    recheck_before_retract: bool = False
    guard_recast: bool = False
    defer_cast_capture: bool = False
    bite_poll_period_s: float | None = None
    dim_bite_fallback: bool = False


@dataclass(frozen=True)
class CastCaught:
    name: str | None = None
    rarity: str | None = None
    badge_bgr: tuple[int, int, int] | None = None
    is_radiant: bool = False
    is_new: bool = False
    stopped: bool = False
    dialogue_blocked: bool = False


@dataclass(frozen=True)
class CastMiss:
    frame: Frame | None = None
    stopped: bool = False
    after_bite: bool = field(default=False, compare=False)
    cause: str = field(default="", compare=False)


@dataclass(frozen=True)
class CastEscaped:
    frame: Frame | None = None


@dataclass(frozen=True)
class CastStamina:
    frame: Frame | None


@dataclass(frozen=True)
class CastDurationReached:
    cast_cancelled: bool = False


@dataclass(frozen=True)
class CastNetworkRecovered:
    frame: Frame | None = None


@dataclass(frozen=True)
class CastNetworkFailed:
    message: str
    frame: Frame | None = None


@dataclass(frozen=True)
class CastStopped:
    pass


SettleCatchOutcome = CastCaught | CastMiss

CastReelOutcome = (
    CastCaught
    | CastMiss
    | CastEscaped
    | CastStamina
    | CastDurationReached
    | CastNetworkRecovered
    | CastNetworkFailed
    | CastStopped
)


def settle_catch_outcome(
    runtime: RuntimeProtocol,
    vision: FishingVisionProtocol,
    detector: DialogueDetectorProtocol,
    *,
    reel_outcome: str,
    cast_idx: int,
    red_pauses: int,
    record_harvest: bool,
    detect_radiant: bool = False,
    dialogue_frame: Frame | None = None,
    toast_frames: Sequence[Frame] = (),
    new_catch_log_suffix: str = "",
    screenshot_dir: Path | None = None,
    mask_screenshot_uid: bool = True,
    incomplete_reel_log_fmt: str | None = None,
    guard_pages: bool = False,
    verify_dialogue: Callable[[Frame], bool] | None = None,
) -> SettleCatchOutcome:
    """Settle a completed reel (`new_catch` / `caught` / incomplete) without mutating harvest counters."""
    if reel_outcome == "new_catch":
        if verify_dialogue is not None and dialogue_frame is None:
            return CastMiss(after_bite=True, cause="dialogue_unconfirmed")
        catch_rarity, catch_badge_bgr = _fv.inspect_catch_toast_rarity(toast_frames)
        catch_info = _fv.finish_catch_dialogue(
            runtime,
            vision,
            detector.detect,
            dialogue_frame=dialogue_frame,
            toast_frames=toast_frames,
            recognize_name=record_harvest or verify_dialogue is not None,
            detect_radiant=detect_radiant,
            screenshot_dir=screenshot_dir,
            mask_screenshot_uid=mask_screenshot_uid,
            guard_pages=guard_pages or verify_dialogue is not None,
            verify_dialogue=verify_dialogue,
        )
        if verify_dialogue is not None and catch_info.name is None:
            return CastMiss(stopped=runtime.stopped, after_bite=True, cause="dialogue_unconfirmed")
        caught_name, caught_radiant = catch_info.name if record_harvest else None, catch_info.is_radiant
        name_tag = f"「{caught_name}」" if caught_name else ""
        new_tag = "【新图鉴】" if catch_info.is_new else ""
        radiant_tag = "【焕彩】" if caught_radiant else ""
        runtime.log(
            f"第 {cast_idx} 竿触发渔获气泡{name_tag}{new_tag}{radiant_tag}（红线控线 {red_pauses} 次）{new_catch_log_suffix}。",
            detail=True,
        )
        return CastCaught(
            name=caught_name,
            rarity=catch_rarity,
            badge_bgr=catch_badge_bgr,
            is_radiant=caught_radiant,
            is_new=catch_info.is_new,
            stopped=bool(runtime.stopped),
            dialogue_blocked=(guard_pages or verify_dialogue is not None) and catch_info.dialogue_blocked,
        )

    if reel_outcome == "caught":
        catch_rarity, catch_badge_bgr = _fv.inspect_catch_toast_rarity(toast_frames)
        caught_name, caught_radiant = None, False
        if record_harvest or screenshot_dir is not None or detect_radiant:
            if not toast_frames:
                runtime.sleep(0.25)
            catch_info = _fv.recognize_catch_info(
                runtime,
                toast_frames=toast_frames,
                live_fallback=not bool(toast_frames),
                screenshot_dir=screenshot_dir,
                mask_screenshot_uid=mask_screenshot_uid,
            )
            caught_name = catch_info.name if record_harvest else None
            caught_radiant = catch_info.is_radiant
        name_tag = f"（{caught_name}）" if caught_name else ""
        radiant_tag = "【焕彩】" if caught_radiant else ""
        runtime.log(
            f"第 {cast_idx} 竿成功收竿{name_tag}{radiant_tag}（红线控线 {red_pauses} 次）。",
            detail=True,
        )
        return CastCaught(
            name=caught_name,
            rarity=catch_rarity,
            badge_bgr=catch_badge_bgr,
            is_radiant=caught_radiant,
            is_new=False,
            stopped=bool(runtime.stopped),
        )

    if incomplete_reel_log_fmt is not None:
        runtime.log(
            incomplete_reel_log_fmt.format(cast_idx=cast_idx, reel_outcome=reel_outcome),
            detail=True,
        )
    return CastMiss(stopped=bool(runtime.stopped), after_bite=True, cause="reel_incomplete")


def finish_cast_and_reel(
    runtime: RuntimeProtocol,
    adapter: ForegroundInputProtocol,
    vision: FishingVisionProtocol,
    detector: DialogueDetectorProtocol,
    food_vision: FoodVisionProtocol,
    *,
    policy: CastReelPolicy,
    bite_timeout: float,
    reel_timeout: float,
    record_harvest: bool,
    cast_idx: int,
    detect_radiant: bool = False,
    detect_reticle: Callable[[Frame], CastReticle | None] | None = None,
    duration_expired_fn: Callable[[], bool] = _never_expired,
    screenshot_dir: Path | None = None,
    mask_screenshot_uid: bool = True,
    network_guard: NetworkReconnectGuard | None = None,
    check_escape: Callable[[Frame, float, float], bool] = _never_escaped,
    reset_escape: Callable[[], None] = _noop,
    on_timeout: Callable[[], None] = _noop,
    retract_fn: Callable[[], Frame | None] | None = None,
    verify_dialogue: Callable[[Frame], bool] | None = None,
    on_escape: Callable[[float], BiteEscaped | None] | None = None,
) -> CastReelOutcome:
    """Confirm cast, wait for bite, reel in with red-line guard, and settle catch dialogue/OCR."""
    with timed("cast"):
        confirm = confirm_cast_entered(runtime, vision, defer_capture=policy.defer_cast_capture)
    if isinstance(confirm, CastConfirmStopped):
        return CastStopped()
    if isinstance(confirm, CastConfirmStamina):
        return CastStamina(frame=confirm.frame)
    if isinstance(confirm, CastUnconfirmed):
        runtime.log(policy.unconfirmed_cast_log_fmt.format(cast_idx=cast_idx), detail=True)
        runtime.sleep(0.45)
        return CastMiss(cause="cast_unconfirmed")

    dim_probe = None
    if policy.dim_bite_fallback and isinstance(vision, _fv.FishingVision):
        dim_probe = _DimBiteProbe(vision, ready_at=task_time.monotonic() + 0.85)
    with timed("bite_wait"):
        bite_res = wait_for_bite(
            runtime,
            adapter,
            vision,
            detector,
            food_vision,
            initial_frame=confirm.frame,
            bite_timeout=bite_timeout,
            duration_expired_fn=duration_expired_fn,
            network_guard=network_guard,
            check_escape=check_escape,
            reset_escape=reset_escape,
            poll_period_s=policy.bite_poll_period_s,
            dim_probe=dim_probe,
            on_escape=on_escape,
        )
    if isinstance(bite_res, BiteStopped):
        return CastStopped()
    if isinstance(bite_res, BiteNetworkFailed):
        return CastNetworkFailed(message=bite_res.message, frame=bite_res.frame)
    if isinstance(bite_res, BiteNetworkRecovered):
        return CastNetworkRecovered(frame=bite_res.frame)
    if isinstance(bite_res, BiteStamina):
        return CastStamina(frame=bite_res.frame)
    if isinstance(bite_res, BiteCancelled):
        return CastMiss(cause="bite_cancelled")
    if isinstance(bite_res, BiteDurationReached):
        if not bite_res.cast_cancelled and retract_fn is None:
            _fv.retract_cast_and_wait(runtime, adapter, vision)
        # The pond must verify idle outside the expired task loop, not call
        # its normal retract callback (which correctly refuses further work).
        return CastDurationReached(cast_cancelled=bite_res.cast_cancelled)
    if isinstance(bite_res, BiteEscaped) and bite_res.retracted:
        runtime.log(policy.escaped_retract_log_fmt.format(cast_idx=cast_idx), detail=True)
        return CastEscaped(frame=bite_res.frame)
    if policy.recheck_before_retract and isinstance(bite_res, (BiteEscaped, BiteTimeout)):
        # Segmentation can span the first bite frame. Never click on the older verdict alone.
        late = _late_bite(runtime, vision, detector, dim_probe, duration_expired_fn)
        if runtime.stopped or isinstance(late, BiteStopped):
            return CastStopped()
        if isinstance(late, BiteDurationReached):
            return CastDurationReached()
        if late is not None:
            bite_res = late
    if isinstance(bite_res, (BiteEscaped, BiteTimeout)):
        escaped_retract = isinstance(bite_res, BiteEscaped)
        runtime.log(
            policy.escaped_retract_log_fmt.format(cast_idx=cast_idx)
            if escaped_retract
            else f"第 {cast_idx} 竿等待 {bite_timeout:.0f}s 未咬钩，收竿重寻。",
            detail=True,
        )
        idle_frame: Frame | None = None
        if retract_fn is not None:
            idle_frame = retract_fn()
        elif _fv.retract_cast_and_wait(runtime, adapter, vision) and not runtime.stopped:
            captured = runtime.capture()
            if _fv.is_idle_hud(vision, captured):
                idle_frame = captured
        if escaped_retract:
            return CastEscaped(frame=idle_frame)
        on_timeout()
        return CastMiss(frame=idle_frame, cause="bite_timeout")

    reel_outcome: str
    red_pauses = 0
    dialogue_catch_frame: Frame | None = None
    toast_catch_frames: Sequence[Frame] = ()
    network_error = ""

    if isinstance(bite_res, BiteEarlyDialogue):
        reel_outcome = "new_catch"
        dialogue_catch_frame = bite_res.frame
    else:
        bite_hit = bite_res.hit
        runtime.log(
            f"第 {cast_idx} 竿检测到咬钩图标（scale={bite_hit.scale:.2f}），自动收线。",
            detail=True,
        )
        dismiss_overlay = make_overlay_dismisser(runtime)

        def _on_fatal(msg: str) -> None:
            nonlocal network_error
            network_error = msg

        with timed("reel"):
            reel_result = _fv.run_reel_loop(
                adapter,
                vision,
                capture_frame=runtime.capture,
                sleep_fn=runtime.sleep,
                is_stopped=lambda: runtime.stopped,
                now_fn=task_time.monotonic,
                detect_dialogue=detector.detect,
                detect_reticle=detect_reticle,
                guard_recast=policy.guard_recast,
                reel_timeout=reel_timeout,
                allow_background=False,
                red_line_bounds=policy.red_line_bounds,
                dismiss_blocking_popup=dismiss_overlay,
                check_network_disconnect=make_reel_network_checker(
                    runtime,
                    adapter,
                    vision,
                    network_guard,
                    on_fatal=_on_fatal,
                    dismiss_overlay_fn=dismiss_overlay,
                ),
            )
        reel_outcome = reel_result.outcome
        red_pauses = reel_result.red_events
        if reel_result.dialogue_frame is not None:
            dialogue_catch_frame = reel_result.dialogue_frame
        toast_catch_frames = reel_result.catch_toast_frames

    if runtime.stopped or reel_outcome == "stopped":
        return CastStopped()
    if reel_outcome == "network_failed":
        return CastNetworkFailed(message=network_error)
    if reel_outcome == "network_recovered":
        return CastNetworkRecovered()
    if reel_outcome == "timeout":
        on_timeout()

    with timed("settle"):
        return settle_catch_outcome(
            runtime,
            vision,
            detector,
            reel_outcome=reel_outcome,
            cast_idx=cast_idx,
            red_pauses=red_pauses,
            record_harvest=record_harvest,
            detect_radiant=detect_radiant,
            dialogue_frame=dialogue_catch_frame,
            toast_frames=toast_catch_frames,
            screenshot_dir=screenshot_dir,
            mask_screenshot_uid=mask_screenshot_uid,
            incomplete_reel_log_fmt=policy.incomplete_reel_log_fmt,
            verify_dialogue=verify_dialogue,
        )
