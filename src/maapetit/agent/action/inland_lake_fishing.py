"""White-line 2D Pure Pursuit inland-lake auto-fishing state machine for 《星布谷地》(Petit Planet).

Combines two high-cohesion subsystems without requiring inland water segmentation:
1. `plan_white_line_contour_2d` (`maapetit.agent.navigation.line_contour`): continuous
   Pure Pursuit along a 耕种土路 + 绿茵场 white line in top-down view — holds `W`
   continuously, smoothly glides diagonally across shoreline staircases and bends,
   automatically engages `Shift` sprint on verified straight stretches (braking ahead
   of corners, fish sightings, and dead ends), and performs a smooth closed-loop 180°
   turnaround at open route ends.
2. `detect_inland_fish_shadows` + `aim_and_cast_reticle(mode="strict")` + `finish_cast_and_reel`:
   continuously scans the top-down frame for fish shadows / gold-rimmed fish while
   patrolling, slows from sprint to walk when approaching distant fish, stops cleanly
   when a fish enters comfortable cast reach, chains nearby school catches before
   resuming patrol, and suppresses failed targets without blinding the opposite bank.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
import hashlib
import math
import os
from pathlib import Path
from typing import Any, Literal, assert_never
from threading import Lock
import time as wall_time
import zlib

import cv2
import numpy as np
import numpy.typing as npt
from maa.custom_action import CustomAction

from maapetit.agent import debug_hud
from maapetit.agent.claim_assist import (
    CollectionAssistVision,
    HudFootprintsClaimState,
    is_scheduled_footprints_claim_due,
    maybe_claim_hud_footprints,
    warn_if_invalid_scheduled_footprints_time,
)
from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.coastal_ai import FishDetectorAI, FishPrediction, get_fish_detector, get_reticle_classifier
from maapetit.agent.coastal_samples import CoastalSampleCollector, submit_aim_samples
from maapetit.agent.coastal_vision import (
    COAST_RED_LINE_ROI,
    PLAYER_SCREEN_CENTER,
    AimResult,
    CoastalAdaptiveTracker,
    CoastalVision,
    FishShadow,
    ReticleApproachTuning,
    RouteRecast,
    TrackingFishDetector,
    aim_and_cast_reticle,
    detect_runtime_reticle,
    match_fish_shadow,
    normalize_fish_target_quality,
    reacquire_nearby_fish,
    resolve_coastal_cast_strategy,
)
from maapetit.agent.daily.exploration import DialogueDetector
from maapetit.agent.file_io import read_json, write_json
from maapetit.agent.fishing_shared import (
    BiteEscaped,
    CastCaught,
    CastDurationReached,
    CastEscaped,
    CastMiss,
    CastNetworkFailed,
    CastNetworkRecovered,
    CastReelOutcome,
    CastReelPolicy,
    CastStamina,
    CastStopped,
    FallbackEatBlocked,
    FallbackEatStopped,
    FallbackEatUnconfirmed,
    FishingModeConfig,
    StaminaExhausted,
    check_network_guard,
    ensure_stamina,
    finish_cast_and_reel,
    try_fallback_eat,
)
from maapetit.agent.fishing_stats import FishingSessionTracker, normalize_account_key
from maapetit.agent.fishing_stop import (
    FishingStopController,
    format_stop_reason_tag,
    parse_fishing_stop_policy,
)
from maapetit.agent.fishing_vision import (
    CENTER_TOAST_ROI,
    MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS,
    FishingVision,
    pond_dialogue_action,
    detect_incoming_call_popup,
    dismiss_fishing_blocking_popup,
    ensure_fishing_rod_equipped,
    finish_catch_dialogue,
    format_harvest_summary,
    has_fishing_blocking_popup_cue,
    inspect_catch_toast_rarity,
    is_cast_line_active,
    is_idle_hud,
    is_map_overlay_frame,
    make_idle_hud_ready_fn,
    make_pre_eat_ready_fn,
    radiant_screenshot_dir,
    recognize_catch_info,
    recover_unknown_fishing_overlay,
    score_catch_toast_frame,
    run_reel_loop,
)
from maapetit.agent.food_vision import FoodVision, dismiss_overeat_confirm, perform_safe_eat
from maapetit.agent.game_keys import Binding
from maapetit.agent.game_view import DisplayProfile
from maapetit.agent.img_types import Frame
from maapetit.agent.inland_ai import (
    InlandSegmenterAI,
    InlandSegResult,
    extract_soil_sandwich_white_line,
    get_inland_segmenter,
    intensity_percentile,
    normalize_inland_line_model,
    pond_road_connects,
    pond_road_water_mask,
)
from maapetit.agent.inland_fishing_vision import (
    INLAND_AI_CONF_FISH,
    INLAND_AI_ESCAPE_CONF_FISH,
    INLAND_MIN_WATER_PX,
    INLAND_READY_MIN_Y,
    SKIP_ZONE_OUT_OF_RANGE_TTL_S,
    SKIP_ZONE_TTL_S,
    FishCooldown,
    FloatView,
    FloatWaterWatch,
    SkipZone,
    at_inland_frame_edge,
    clear_inland_water_for_empty_check,
    detect_inland_bobber,
    detect_inland_bobber_ripple,
    detect_inland_fish_shadows,
    filter_castable_inland_fishes,
    infer_cancel_hint,
    inland_cancel_cooldown_s,
    inland_cast_limit_px,
    is_fish_separated_by_land_barrier,
    is_ready_to_cast_inland,
    shift_skip_zones,
    similar_inland_fish,
)
from maapetit.agent.inland_inference import PondInference
from maapetit.agent.inland_memory import RouteMemory
from maapetit.agent.inland_motion import GroundMotion, shoreline
from maapetit.agent.inland_patrol import Decision, PatrolGuide, Phase, is_parallel_lane
from maapetit.agent.inland_recovery import (
    MAX_CONSECUTIVE_SCHOOL_FAILURES, RECOVERY_SECONDS, Action, Checkpoint, PatrolProgress,
    PondFault, PondFrameChanged, PullDeferred, RodRecovery,
)
from maapetit.agent.inland_recovery import PondRuntime as Runtime
from maapetit.agent.inland_tuning import PondPlan, choose_pond_plan, model_digest
from maapetit.agent.navigation.beacon_nav import SPRINT_GLOW_ROI, VK_LSHIFT, _is_sprinting
from maapetit.agent.navigation.controller import ForegroundInput, relative_camera
from maapetit.agent.navigation.line_contour import (
    DEFAULT_LOOKAHEAD_PX,
    LineContour2DPlan,
    plan_white_line_contour_2d,
    should_white_line_sprint,
    smooth_white_line_turnaround,
    white_line_steer_step,
)
from maapetit.agent.navigation.line_route import (
    ensure_walk_mode,
    light_zh,
    pitch_to_top_down,
    release_binding,
)
from maapetit.agent.navigation.models import NavigationError
from maapetit.agent.network_recovery import (
    NetworkFatal,
    NetworkOk,
    NetworkReconnectGuard,
    NetworkRecovered,
    NetworkStopped,
)
from maapetit.agent.ort_ctypes import OrtCtypesError
from maapetit.agent.performance import count, measure
from maapetit.agent.registration import agent_action
from maapetit.agent.task_control import TaskStopped, active_clock, task_time
from maapetit.agent.time_budget import TimeBudget, start_budget, stop_budget, timed, timed_fn
from maapetit.agent.tree_chopping_line import (
    GAME_DEFAULT_SUNRISE_H,
    GAME_DEFAULT_SUNSET_H,
    LineLight,
    LineRouteView,
    detect_route_line,
    game_hour_now,
    line_light,
    observe_line_route,
    parse_sun_hours,
    set_line_light,
)
from maapetit.agent.tree_chopping_vision import GRID_STEP_X, GRID_STEP_Y, PLAYER_TILE_CENTER_XY
from maapetit.paths import app_root

PATROL_TICK_S: float = 0.12
STEP_UNIT_S: float = 0.24
FISH_CONFIRM_SETTLE_S: float = 0.12
FISH_CONFIRM_MATCH_PX: float = 95.0
SCHOOL_MATCH_PX: float = 45.0
FISH_RECHECK_S: float = 0.050
SHORE_RECHECK_S: float = 0.075
PATROL_WALK_PERIOD_S: float = 0.100
PATROL_SPRINT_PERIOD_S: float = 0.080
PATROL_FISH_PERIOD_S: float = 0.060
PATROL_MIN_WAIT_S: float = 0.015
SPRINT_PX_PER_TICK: float = 52.0
SHORE_APPROACH_REACH_PX: float = 45.0
DIRECT_CAST_MAX_SHORE_PX: float = 120.0
DIRECT_CAST_MAX_DISTANCE_PX: float = 240.0
LINE_ONLY_CAST_LIMIT_PX: float = 4 * GRID_STEP_Y
SHORE_POST_STEP_CLOSE_PX: float = 260.0
FLOAT_WATCH_AFTER_S: float = 1.0
ESCAPE_CHECK_AFTER_S: float = 2.6
ESCAPE_CLEAR_EMPTY_AFTER_S: float = 6.0
ESCAPE_CLEAR_EMPTY_STREAK: int = 4
ESCAPE_EMPTY_CHECK_AFTER_S: float = 11.5
ESCAPE_STALE_CHECK_AFTER_S: float = 7.5
ESCAPE_CHECK_INTERVAL_S: float = 0.35
ESCAPE_SPLASH_WATCH_INTERVAL_S: float = 0.70
ESCAPE_LANDING_RING_END_S: float = 1.55
ESCAPE_BURST_INTERVAL_S: float = 0.20
ESCAPE_VERIFY_INTERVAL_S: float = 0.12
ESCAPE_DEPARTED_EMPTY_S: float = 4.7
ESCAPE_BANK_EMPTY_S: float = 8.8
ESCAPE_CHECK_RADIUS_PX: float = 105.0
ESCAPE_STALE_RADIUS_PX: float = 75.0
FLOAT_CONTACT_RADIUS_PX: float = 60.0
ESCAPE_APPROACHING_MAX_RADIUS_PX: float = 165.0
ESCAPE_OUTER_WATCH_PX: float = 210.0
ESCAPE_APPROACHING_MIN_STEP_PX: float = 12.0
ESCAPE_TREND_WINDOW_S: float = 0.65
ESCAPE_MISS_STREAK: int = 3
ESCAPE_EMPTY_MISS_STREAK: int = 5
ESCAPE_MIN_WATER_PX_FOR_EMPTY: int = 10000
RECAST_SEARCH_RADIUS_PX: float = 300.0
RANGE_SWITCH_NEAR_PX = 285.0
RANGE_SWITCH_SEPARATION_PX = 145.0  # Must cover RouteRecast.observe's association radius.
MAX_AIM_INPUT_FAILURES: int = 3
SCHOOL_GUARD_INTERVAL: int = 5
MAX_MISSING_LINE_TICKS: int = 12
MAX_BLIND_WALK_TICKS: int = 6
MAX_TURNAROUND_STREAK: int = 2
MAX_PIVOT_TICKS: int = 18
FROZEN_PATROL_S: float = 4.0
FROZEN_PATROL_FRAMES: int = 6
DEAD_END_CONFIRM_TICKS: int = 3
SHORE_APPROACH_PULSE_S: float = 0.24
SHORE_FACE_TAP_S: float = 0.07
SHORE_LIP_CLEARANCE_PX: float = 40.0
SHORE_APPROACH_SETTLE_S: float = 0.12
SHORE_TRIM_MIN_S: float = 0.08
SHORE_TRIM_MAX_S: float = 0.16
SHORE_TRIM_SETTLE_S: float = 0.09
SHORE_TRIM_REACH_PX: float = 30.0
SHORE_MOVE_MIN_PX: float = 9.0
SHORE_ALREADY_AT_EDGE_PX: float = 90.0
SHORE_NEAR_EDGE_PX: float = 105.0
SHORE_MIN_PROGRESS_PX: float = 6.0
SHORE_REACQUIRE_PX: float = 185.0
SHORE_APPROACH_MAX_DISPLACEMENT_PX: float = 220.0
SHORE_APPROACH_MAX_LINE_DIST_PX: float = 290.0
SHORE_APPROACH_CLOSE_FISH_PX: float = 155.0
SHORE_RETURN_PULSE_S: float = 0.22
SHORE_RETURN_DONE_LINE_DIST_PX: float = 55.0
_OPPOSITE_MOVE_KEY: dict[str, str] = {
    "left": "right",
    "right": "left",
    "forward": "backward",
    "backward": "forward",
}
_LSHIFT_BINDING = Binding("key", VK_LSHIFT)

_INLAND_AIM_TUNING = ReticleApproachTuning(
    first_fraction=0.86,
    far_scale=0.90,
    far_caps=(420, 250),
    mid_scale=0.74,
    mid_caps=(300, 210),
    relock_s=0.04,
    direct_settle_s=0.105,
    step_settle_s=0.055,
    track_initial_target=True,
    close_target_px=SHORE_APPROACH_CLOSE_FISH_PX,
    red_stall_frames=3,
)

_INLAND_MODE_CONFIG = FishingModeConfig(
    mode_label="鱼塘自动钓鱼",
    pitch_steps=7,
    pitch_dy=200,
    pitch_settle_s=0.10,
)

_INLAND_CAST_REEL_POLICY = CastReelPolicy(
    unconfirmed_cast_log_fmt="第 {cast_idx} 次抛竿未确认入水，继续沿白线巡逻。",
    escaped_retract_log_fmt="第 {cast_idx} 竿落点附近鱼影已游走，提前收竿重寻。",
    incomplete_reel_log_fmt="第 {cast_idx} 竿收线未完成（{reel_outcome}），继续沿白线巡逻。",
    red_line_bounds=COAST_RED_LINE_ROI,
    recheck_before_retract=True,
    guard_recast=True,
    dim_bite_fallback=True,
)


def _safe_is_sprinting(frame: Frame, *, vertical_scale: float = 1.0) -> bool:
    if frame.ndim != 3 or frame.size == 0:
        return False
    rx, ry, rw, rh = SPRINT_GLOW_ROI
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    return bool(_is_sprinting(frame, vertical_scale=vertical_scale))


@dataclass(frozen=True)
class InlandLakeFishingResult:
    succeeded: bool
    catches: int
    casts: int
    eats: int
    grid_steps: int
    stop_reason: str


def _retryable_operation(error: NavigationError) -> Literal["capture", "input"] | None:
    # Only plain, transient controller failures; never a closed window or a release error.
    if type(error) is NavigationError:
        if str(error) == "未获取到游戏画面。":
            return "capture"
        if str(error) in ("宏按键输入失败。", "鼠标动作输入失败。", "该鼠标按键正在按住，不能重复点击。"):
            return "input"
    return None


@dataclass
class _SessionCounters:
    casts: int = 0
    catches: int = 0
    eats: int = 0
    gold_catches: int = 0
    new_catches: int = 0
    aim_cancels: int = 0
    aim_input_failures: int = 0
    cancel_reasons: Counter[str] = field(default_factory=Counter)
    escaped: int = 0
    misses: int = 0
    stop_reason: str = ""
    telemetry_stop_reason: str = ""
    timeouts: int = 0
    post_eat_grace_until: float = 0.0
    diagnostics: Counter[str] | None = None
    range_retry: RouteRecast | None = None
    range_switch_at_catch: int = -1
    fish_retry_pending: bool = False
    hud_recheck_false_stops: int = 0

    rod: RodRecovery = field(default_factory=RodRecovery)
    progress: PatrolProgress = field(default_factory=PatrolProgress)
    guide: PatrolGuide | None = None

    def note_timeout(self) -> None:
        self.timeouts += 1

    @contextmanager
    def aiming(self) -> Generator[None, None, None]:
        try:
            yield
        except NavigationError as exc:
            if isinstance(exc, PondFrameChanged) or _retryable_operation(exc) == "input":
                self.note_aim_input_failure()
            raise

    def note_aim_input_failure(self) -> None:
        # Shared by failed controller sends and interrupted holds, across resets.
        self.aim_input_failures += 1
        if self.aim_input_failures >= MAX_AIM_INPUT_FAILURES:
            raise NavigationError("连续无法保持抛竿输入，请检查游戏焦点或鼠标连接。")


@dataclass
class _PondFlickProfile:
    """Only normalized, confirmed mouse gains persist; never targets or movement history."""

    path: Path
    x: float | None = None
    y: float | None = None

    @staticmethod
    def _gain(value: object) -> float | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool) and 0.5 <= value <= 10.0:
            return float(value)
        return None

    def restore(self, tracker: CoastalAdaptiveTracker, runtime: Runtime) -> None:
        try:
            data: object = read_json(self.path)
        except (OSError, RecursionError):
            return
        if not isinstance(data, dict) or data.get("version") != 1:
            return
        self.x = self._gain(data.get("x"))
        self.y = self._gain(data.get("y"))
        if self.x is not None or self.y is not None:
            tracker.seed_reticle_gain(self.x, self.y)
            runtime.log("已加载本机鱼塘甩狙校准。", detail=True)

    def save_confirmed(self, tracker: CoastalAdaptiveTracker, runtime: Runtime) -> None:
        x, y = tracker.confirmed_reticle_gain()
        x = self.x if x is None else x
        y = self.y if y is None else y
        if (x, y) == (self.x, self.y):
            return
        try:
            write_json(self.path, {"version": 1, "x": x, "y": y})
        except OSError:
            runtime.log("无法保存鱼塘甩狙校准，本次任务仍会继续学习。", detail=True)
            return
        self.x, self.y = x, y
        runtime.log("已更新本机鱼塘甩狙校准。", detail=True)

@dataclass
class _PatrolPopupState:
    """Per-session popup and HUD-occlusion guard state aligned with coastal patrol."""

    consecutive_skip_ticks: int = 0
    dialogue_recovery_failures: int = 0
    last_incoming_call_check_at: float = -999.0
    next_social_popup_check_at: float = -999.0
    blurred_rod_occluded_streak: int = 0
    next_blurred_recovery_at: float = -999.0
    hidden_hud_miss_streak: int = 0
    hidden_hud_diag_logged: bool = False
    empty_toast: Frame | None = None
    toast_checked_at: float = 0.0
    toast_generation: int = -1


@dataclass(frozen=True)
class _FishAttemptOutcome:
    status: Literal[
        "caught", "approach", "retry_route", "cancelled", "miss", "stop", "stopped", "network_recovered", "network_failed",
        "recheck", "overlay_blocked",
    ]
    cancel_reason: str | None = None
    deferred_cooldown: FishCooldown | None = None


@dataclass(frozen=True)
class _ShoreApproachResult:
    target: FishShadow | None
    frame: Frame
    keys: tuple[str, ...]
    moved_pulses: int
    cum_dx: float
    cum_dy: float
    hit_airwall: bool
    trim_s: float = 0.0
    first_s: float = SHORE_APPROACH_PULSE_S
    missing_bank: bool = False
    stationary_turn: bool = False


def _frame_crc(frame: Frame) -> int:
    # Some capture backends write the next screenshot into the same ndarray.
    return zlib.crc32(np.ascontiguousarray(frame))


def _measure_ground_shift_px(prev_frame: Frame, cur_frame: Frame) -> tuple[float, float] | None:
    """Measure signed world shift `(dx, dy)` in 1280×720 px via phase correlation (excluding HUD & player)."""
    if prev_frame.ndim < 2 or cur_frame.ndim < 2 or prev_frame.shape[:2] != cur_frame.shape[:2]:
        return None
    h, w = prev_frame.shape[:2]
    y0, y1 = int(round(h * 120.0 / 720.0)), int(round(h * 600.0 / 720.0))
    x0, x1 = int(round(w * 200.0 / 1280.0)), int(round(w * 1080.0 / 1280.0))
    if y1 <= y0 + 20 or x1 <= x0 + 20:
        return None

    def _prep(img: Frame) -> npt.NDArray[np.float32]:
        crop = img[y0:y1, x0:x1]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        small = cv2.resize(gray, (440, 240), interpolation=cv2.INTER_AREA)
        # Preserve fractional medians when suppressing the player's animated silhouette.
        med = intensity_percentile(small, 50)
        signal = small.astype(np.float32)
        signal[92:182, 182:258] = med
        return signal

    p1 = _prep(prev_frame)
    p2 = _prep(cur_frame)
    win = cv2.createHanningWindow((440, 240), cv2.CV_32F)
    (sx, sy), response = cv2.phaseCorrelate(p1, p2, window=win)
    if not (math.isfinite(sx) and math.isfinite(sy)) or not math.isfinite(response) or response < 0.05:
        return None
    scale_x = float(x1 - x0) / 440.0 * (1280.0 / max(1, w))
    scale_y = float(y1 - y0) / 240.0 * (720.0 / max(1, h))
    return (float(sx) * scale_x, float(sy) * scale_y)


def _hold_keys_pulse(adapter: ForegroundInput, keys: tuple[str, ...], duration_s: float) -> None:
    """Simultaneously hold 1–2 logical movement bindings for `duration_s`, always releasing cleanly."""
    if not keys or duration_s <= 0.0:
        return
    generation = getattr(adapter, "generation", 0)
    adapter.check()
    if generation != getattr(adapter, "generation", 0):
        return
    bindings = [adapter.bindings.get(k) for k in keys]
    held: list[Binding] = []
    try:
        for b in bindings:
            adapter._down(b)
            held.append(b)
            if generation != getattr(adapter, "generation", 0):
                return
        adapter.wait(duration_s, restore=False)
    finally:
        for b in reversed(held):
            release_binding(adapter, b)


def _cast_facing_keys(fish: FishShadow) -> tuple[str, ...]:
    """Face the fish from the player's feet without rotating the patrol camera."""
    dx, dy = fish.cx - PLAYER_TILE_CENTER_XY[0], fish.cy - PLAYER_TILE_CENTER_XY[1]
    horizontal = "right" if dx > 0 else "left"
    vertical = "backward" if dy > 0 else "forward"
    # Split the eight movement directions halfway between their bearings.
    slope = math.tan(math.pi / 8)
    if abs(dy) <= abs(dx) * slope:
        return (horizontal,)
    if abs(dx) <= abs(dy) * slope:
        return (vertical,)
    return (horizontal, vertical)


def _facing_matches(keys: tuple[str, ...], fish: FishShadow) -> bool:
    # Allow some drift across the 22.5-degree sector boundary between catches.
    ux, uy = _shore_direction(keys)
    dx, dy = fish.cx - PLAYER_TILE_CENTER_XY[0], fish.cy - PLAYER_TILE_CENTER_XY[1]
    return dx * ux + dy * uy >= math.hypot(dx, dy) * math.cos(math.radians(32))


def _at_shore_lip(fish: FishShadow, shore: float) -> bool:
    return math.dist(PLAYER_TILE_CENTER_XY, (fish.cx, fish.cy)) - shore < SHORE_LIP_CLEARANCE_PX


def _choose_shore_approach_keys(
    target: FishShadow,
    water_mask: Frame | None = None,
) -> tuple[str, ...]:
    """Choose logical W/A/S/D key(s) pointing from player `(640, 450)` toward the nearest water edge of `target`."""
    aim_x, aim_y = float(target.cx), float(target.cy)
    if water_mask is not None and water_mask.ndim >= 2 and water_mask.size > 0:
        h, w = water_mask.shape[:2]
        for i in range(1, 25):
            t = i / 25.0
            rx = 640.0 + (aim_x - 640.0) * t
            ry = 450.0 + (aim_y - 450.0) * t
            ix = max(0, min(w - 1, int(round(rx * w / 1280.0))))
            iy = max(0, min(h - 1, int(round(ry * h / 720.0))))
            if water_mask[iy, ix] > 0:
                aim_x, aim_y = rx, ry
                break

    dx = aim_x - 640.0
    dy = aim_y - 450.0
    keys: list[str] = []
    if dx < -65.0:
        keys.append("left")
    elif dx > 65.0:
        keys.append("right")
    if dy < -125.0:
        # When stepping sideways already reaches the adjacent bank, avoid stepping forward
        # prematurely so lower/beside fish do not scroll off the bottom of the frame.
        if (not keys) or (dy < -165.0 and abs(dy) > abs(dx) * 0.75):
            keys.append("forward")
    elif dy > 105.0:
        keys.append("backward")
    if not keys:
        if abs(dx) >= abs(dy):
            keys.append("left" if dx < 0.0 else "right")
        else:
            keys.append("forward" if dy <= 0.0 else "backward")
    return tuple(keys)


def _measure_shore_distance_px(
    target_xy: tuple[float, float],
    water_mask: Frame | None,
    *,
    player_xy: tuple[float, float] = (640.0, 450.0),
) -> float | None:
    """Measure 1280×720 pixel distance from `player_xy` to the first water pixel along the ray to `target_xy`."""
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return None
    h, w = water_mask.shape[:2]
    px, py = float(player_xy[0]), float(player_xy[1])
    tx, ty = float(target_xy[0]), float(target_xy[1])
    total = math.hypot(tx - px, ty - py)
    if total < 1.0:
        return 0.0
    def in_water(t: float) -> bool:
        rx = px + (tx - px) * t
        ry = py + (ty - py) * t
        ix = max(0, min(w - 1, int(round(rx * w / 1280.0))))
        iy = max(0, min(h - 1, int(round(ry * h / 720.0))))
        return bool(water_mask[iy, ix] > 0)

    for i in range(1, 33):
        hi = i / 32.0
        if in_water(hi):
            # Refine only the first land/water interval; don't round up by a whole ray step.
            lo = (i - 1) / 32.0
            while (hi - lo) * total > 1.0:
                mid = (lo + hi) / 2
                if in_water(mid):
                    hi = mid
                else:
                    lo = mid
            return total * hi
    return None


def _water_mask(seg: InlandSegResult | None) -> Frame | None:
    return seg.water_mask if seg is not None and seg.water_px >= INLAND_MIN_WATER_PX else None


def _shore_direction(keys: tuple[str, ...]) -> tuple[float, float]:
    scale = math.sqrt(len(keys))
    return ((int("right" in keys) - int("left" in keys)) / scale,
            (int("backward" in keys) - int("forward" in keys)) / scale)


def _in_range_after_step(fish: FishShadow, direction: tuple[float, float], travel: float) -> bool:
    # A vertical step can change casting bands, not just the radial distance.
    x = fish.cx - direction[0] * travel
    y = fish.cy - direction[1] * travel
    return math.dist((x, y), PLAYER_SCREEN_CENTER) <= inland_cast_limit_px(y)


def _can_approach_inland(fish: FishShadow, water: Frame | None) -> bool:
    """Shortlist a reachable bank; only a live post-step check can authorize a trim."""
    if water is None or fish.cy < INLAND_READY_MIN_Y - 25 or is_fish_separated_by_land_barrier(fish, water):
        return False
    shore = _measure_shore_distance_px((fish.cx, fish.cy), water)
    if shore is None or shore <= SHORE_ALREADY_AT_EDGE_PX:
        return False
    direction = _shore_direction(_choose_shore_approach_keys(fish, water))
    room = shore - SHORE_ALREADY_AT_EDGE_PX
    first = min(SHORE_APPROACH_REACH_PX, room)
    if _in_range_after_step(fish, direction, first):
        return True
    return room > first and _in_range_after_step(fish, direction, min(room, first + SHORE_TRIM_REACH_PX))


def _has_direct_cast_margin(fish: FishShadow, water: Frame | None) -> bool:
    """Extra checks for an already castable fish; keep the original approach for upper, occluded banks."""
    if water is None or fish.cy < 310 or abs(fish.cx - 640) < 90 or fish.dist_to_player > DIRECT_CAST_MAX_DISTANCE_PX:
        return False
    shore = _measure_shore_distance_px((fish.cx, fish.cy), water)
    if shore is None or not SHORE_ALREADY_AT_EDGE_PX < shore <= DIRECT_CAST_MAX_SHORE_PX:
        return False
    # The detector tolerates grass-edge offsets; a shortcut needs the actual target in water.
    h, w = water.shape[:2]
    x, y = int(fish.cx * w / 1280), int(fish.cy * h / 720)
    if not (0 <= x < w and 0 <= y < h and water[y, x] > 0):
        return False
    return not _at_shore_lip(fish, shore)


def _brake_for_fish(fishes: list[FishShadow], *, scan_s: float, approach_shore: bool) -> bool:
    """Reserve a full scan and movement tick before the first reachable casting band."""
    # Keep the original braking margin even at high FPS; budget another slow scan on loaded machines.
    next_period = max(PATROL_TICK_S, scan_s + PATROL_MIN_WAIT_S)
    travel = SPRINT_PX_PER_TICK * (next_period + max(0.0, scan_s)) / PATROL_TICK_S
    extra = SHORE_APPROACH_REACH_PX + SHORE_TRIM_REACH_PX if approach_shore else 0.0
    for fish in fishes:
        # The forward key stays down during inference. Braking too late can skip the entire upper band.
        y = fish.cy + travel
        if y < INLAND_READY_MIN_Y - (25.0 if approach_shore else 0.0):
            continue
        if abs(fish.cx - 640) <= inland_cast_limit_px(max(y, INLAND_READY_MIN_Y)) + extra:
            return True
    return False


def _same_school_bank(anchor: FishShadow, fish: FishShadow, water: Frame | None) -> bool:
    dx, dy = anchor.cx - 640.0, anchor.cy - 450.0
    if abs(dx) >= abs(dy):
        same_side = dx * (fish.cx - 640.0) > 0
    else:
        same_side = dy * (fish.cy - 450.0) > 0
    return same_side and not is_fish_separated_by_land_barrier(fish, water, player_xy=(anchor.cx, anchor.cy))


def _recheck_wait(period: float, last_frame_at: float | None) -> float:
    # First let movement settle in full. Thereafter, inference already spent part of the interval.
    if last_frame_at is None:
        return period
    return max(PATROL_MIN_WAIT_S, period - (task_time.monotonic() - last_frame_at))


def _straight_for_trim(plan: LineContour2DPlan) -> bool:
    # A distance-only line estimate is enough to stop, never enough to take another step.
    if not isinstance(plan, LineContour2DPlan):
        return False
    return (
        plan.found and not plan.at_dead_end and plan.reach_px >= DEFAULT_LOOKAHEAD_PX
        and plan.dist_to_line_px <= 100.0 and abs(plan.bearing_deg) <= 24.0
        and abs(plan.preview_bearing_deg) <= 20.0 and abs(plan.bearing_deg - plan.preview_bearing_deg) <= 12.0
    )


def _shore_trim_seconds(
    fish: FishShadow, keys: tuple[str, ...], shift: tuple[float, float],
    original_shore: float, water: Frame, plan: LineContour2DPlan, *, face_fish: bool,
    close_limit: float = DIRECT_CAST_MAX_DISTANCE_PX,
) -> float:
    direction = _shore_direction(keys)
    advance = -(shift[0] * direction[0] + shift[1] * direction[1])
    if advance < SHORE_MOVE_MIN_PX or advance < 0.8 * math.hypot(*shift):
        return 0.0  # Turning in place or sliding along the bank.
    h, w = water.shape[:2]
    x, y = int(fish.cx * w / 1280), int(fish.cy * h / 720)
    if not (0 <= x < w and 0 <= y < h and water[y, x] > 0):
        return 0.0
    shore = _measure_shore_distance_px((fish.cx, fish.cy), water)
    desired_keys = _cast_facing_keys(fish) if face_fish else _choose_shore_approach_keys(fish, water)
    if (shore is None or shore <= SHORE_NEAR_EDGE_PX or original_shore - shore < SHORE_MIN_PROGRESS_PX
            or desired_keys != keys or is_fish_separated_by_land_barrier(fish, water)
            or not _straight_for_trim(plan)):
        return 0.0
    # When barely out of range, stop at the first viable tap. For an already
    # reachable but distant fish, use the spare room up to the near-bank margin.
    reachable = fish.dist_to_player <= inland_cast_limit_px(fish.cy)
    # A fish just inside the water can be in range while the bank hides the hook.
    at_lip = _at_shore_lip(fish, shore)
    if (reachable and not at_lip
            and (shore <= DIRECT_CAST_MAX_SHORE_PX or fish.dist_to_player <= close_limit)):
        return 0.0
    speed = advance / SHORE_APPROACH_PULSE_S
    margin = SHORE_NEAR_EDGE_PX if reachable and not at_lip else SHORE_ALREADY_AT_EDGE_PX
    room = min(SHORE_TRIM_REACH_PX, shore - margin)
    best = 0.0
    for ms in range(round(SHORE_TRIM_MIN_S * 1000), round(SHORE_TRIM_MAX_S * 1000) + 1, 10):
        travel = speed * ms / 1000
        if travel > room:
            break
        if _in_range_after_step(fish, direction, travel):
            best = ms / 1000
            if not reachable:
                break
    return best


@timed_fn("shore")
def _approach_shore_airwall(
    runtime: Runtime,
    adapter: ForegroundInput,
    target: FishShadow,
    frame: Frame,
    *,
    detect_fish: FishDetectorFn,
    plan_line_fn: PlanLineFn,
    target_quality: str,
    skip_zones: list[SkipZone],
    water_mask: Frame | None = None,
    segment_frame: Callable[[Frame], InlandSegResult | None] | None = None,
    scan_bank: BankScanFn | None = None,
    face_fish: bool = False,
    turn_only: bool = False,
    skip_safe_trim: bool = False,
    can_move: Callable[[Frame], bool] | None = None,
    on_departure: Callable[[tuple[str, ...]], None] | None = None,
) -> _ShoreApproachResult:
    """Take a measured step, then at most one shorter correction for the same fish."""
    if runtime.stopped:
        return _ShoreApproachResult(None, frame, (), 0, 0.0, 0.0, False)
    init_shore_dist = _measure_shore_distance_px((target.cx, target.cy), water_mask)
    if init_shore_dist is not None:
        face_fish = face_fish or _at_shore_lip(target, init_shore_dist)
        if init_shore_dist <= SHORE_ALREADY_AT_EDGE_PX:
            if not face_fish:
                return _ShoreApproachResult(target, frame, (), 0, 0.0, 0.0, True)
            turn_only = True
    else:
        # A shadow indicates a bearing, not that it is safe to walk in that direction.
        close = not turn_only and target.dist_to_player <= SHORE_APPROACH_CLOSE_FISH_PX
        return _ShoreApproachResult(target if close else None, frame, (), 0, 0.0, 0.0, False, missing_bank=not close)

    # The walk itself sets facing. At the air wall tap only, then reacquire
    # on a fresh frame even if the character turned without translating.
    keys = _cast_facing_keys(target) if face_fish else _choose_shore_approach_keys(target, water_mask)
    first_s = SHORE_FACE_TAP_S if turn_only else SHORE_APPROACH_PULSE_S
    started = wall_time.perf_counter()
    generation = getattr(adapter, "generation", 0)
    moved = 0
    measured = True
    cum_dx = cum_dy = trim_s = 0.0
    matched = None
    hit_airwall = False
    for trimming in (False, True):
        if (runtime.stopped or getattr(adapter, "generation", 0) != generation
                or (can_move is not None and not can_move(frame))):
            return _ShoreApproachResult(None, frame, (), moved, cum_dx, cum_dy, False)
        before_step = np.copy(frame)
        if not trimming and on_departure is not None:
            # Even a partial pulse can move the player. Register before waiting for
            # release; focus loss invalidates the direction, not the need to re-lock.
            on_departure(keys)
        _hold_keys_pulse(adapter, keys, trim_s if trimming else first_s)
        runtime.sleep(SHORE_TRIM_SETTLE_S if trimming else SHORE_APPROACH_SETTLE_S)
        settled = None if runtime.stopped else runtime.capture()
        if settled is None or getattr(adapter, "generation", 0) != generation:
            return _ShoreApproachResult(None, frame, (), moved, cum_dx, cum_dy, False)

        frame = settled
        last_frame_at = task_time.monotonic()
        shift = _measure_ground_shift_px(before_step, settled)
        measured = measured and shift is not None
        dx, dy = shift if shift is not None else (0.0, 0.0)
        distance = math.hypot(dx, dy)
        progressed = distance >= (SHORE_MIN_PROGRESS_PX if trimming else SHORE_MOVE_MIN_PX)
        moved += int(progressed)
        cum_dx += dx
        cum_dy += dy
        skip_zones[:] = shift_skip_zones(skip_zones, shift_dx=dx, shift_dy=dy, now=task_time.monotonic())
        if math.hypot(cum_dx, cum_dy) >= SHORE_APPROACH_MAX_DISPLACEMENT_PX:
            break
        expected = replace(target, cx=target.cx + dx, cy=target.cy + dy)
        if scan_bank is not None:
            plan, settled_hits = scan_bank(settled, expected)
        else:
            plan, settled_hits = plan_line_fn(settled), None
        if plan.found and plan.dist_to_line_px > SHORE_APPROACH_MAX_LINE_DIST_PX:
            break

        for attempt in range(3 if at_inland_frame_edge(target.cx, target.cy) else 2):
            if attempt:
                runtime.sleep(_recheck_wait(SHORE_RECHECK_S, last_frame_at))
                fresh = None if runtime.stopped else runtime.capture()
                if fresh is None:
                    break
                last_frame_at = task_time.monotonic()
                frame = fresh
            if not attempt and settled_hits is not None:
                hits = settled_hits
            elif isinstance(detect_fish, TrackingFishDetector):
                hits = detect_fish.scan(frame, (expected,))
            else:
                hits = detect_fish(frame)
            fishes = filter_castable_inland_fishes(
                hits, target_quality=target_quality, skip_zones=skip_zones, now=task_time.monotonic(),
            )
            if not fishes:
                continue
            post_water = _water_mask(segment_frame(frame)) if segment_frame is not None else None
            if water_mask is not None and post_water is None:
                continue
            nearby = [
                f for f in fishes if f.is_gold == target.is_gold
                and math.hypot(f.cx - expected.cx, f.cy - expected.cy) <= SHORE_REACQUIRE_PX
                and _same_school_bank(expected, f, post_water)
            ]
            nearby.sort(key=lambda f: math.hypot(f.cx - expected.cx, f.cy - expected.cy))
            same_target = [
                f for f in nearby if similar_inland_fish(expected, f)
                and math.hypot(f.cx - expected.cx, f.cy - expected.cy) <= SCHOOL_MATCH_PX
            ]
            # Do not transfer a deliberate turn to a nearby fish on the same bank.
            if (trimming or turn_only) and len(same_target) != 1:
                continue
            choices = same_target if trimming or turn_only else nearby
            if post_water is None:
                choices = choices[:1]
            for candidate in choices:
                if not is_ready_to_cast_inland(candidate, water_mask=post_water):
                    continue
                if post_water is not None:
                    shore = _measure_shore_distance_px((candidate.cx, candidate.cy), post_water)
                    if shore is None:
                        continue
                    if not turn_only and shore > SHORE_NEAR_EDGE_PX and candidate.dist_to_player > SHORE_POST_STEP_CLOSE_PX:
                        if not progressed or init_shore_dist is None or init_shore_dist - shore < SHORE_MIN_PROGRESS_PX:
                            continue
                    hit_airwall = shore <= SHORE_ALREADY_AT_EDGE_PX
                matched = candidate
                break
            if (not turn_only and not trimming and not attempt and len(same_target) == 1 and post_water is not None
                    and init_shore_dist is not None and shift is not None
                    and (matched is None or matched is same_target[0])):
                # Only widen the no-trim band after a live, reachable match. Lip protection stays intact.
                close = skip_safe_trim and matched is not None and progressed
                trim_s = _shore_trim_seconds(
                    same_target[0], keys, shift, init_shore_dist, post_water, plan, face_fish=face_fish,
                    close_limit=SHORE_POST_STEP_CLOSE_PX if close else DIRECT_CAST_MAX_DISTANCE_PX,
                )
                if trim_s:
                    target = same_target[0]
                    matched = None  # Only a post-trim scan can authorize the cast.
                    break
            if matched is not None:
                break
        if matched is not None or not trim_s:
            break

    if getattr(adapter, "generation", 0) != generation:
        return _ShoreApproachResult(None, frame, (), moved, cum_dx, cum_dy, False)
    displacement = math.hypot(cum_dx, cum_dy)
    movement = f"位移 {displacement:.0f}px" if measured else "位移未测得"
    runtime.log(
        f"鱼塘{'转身' if turn_only else '靠岸'}：方向 {'+'.join(keys)}，短按 {1 + int(bool(trim_s))} 次，"
        f"{movement}，"
        f"耗时 {(wall_time.perf_counter() - started) * 1000:.0f}ms，{'已确认可抛' if matched else '未重新锁定可达鱼影'}。",
        detail=True,
    )
    return _ShoreApproachResult(
        matched, frame, keys, moved, cum_dx, cum_dy, hit_airwall, trim_s, first_s,
        stationary_turn=turn_only and measured and displacement <= 2.0,
    )


@timed_fn("return")
def _return_to_white_line(
    runtime: Runtime,
    adapter: ForegroundInput,
    approach: _ShoreApproachResult,
    *,
    plan_line_fn: PlanLineFn,
    skip_zones: list[SkipZone],
    diagnostics: Counter[str] | None = None,
    guide: PatrolGuide | None = None,
    can_move: Callable[[Frame], bool] | None = None,
) -> None:
    """Step cleanly back toward the white line after leaving it to fish from the shoreline air-wall."""
    if diagnostics is not None:
        diagnostics["return_checks"] += 1
    if runtime.stopped or not approach.keys:
        return
    generation = getattr(adapter, "generation", 0)
    if approach.stationary_turn:
        if guide:
            guide.recheck_facing()
        return  # The next guarded patrol frame checks the new camera view.
    if guide and not guide.approach:
        guide.return_to_line(approach.keys)
    frame = _patrol_capture(runtime)
    if frame is None or getattr(adapter, "generation", 0) != generation:
        return
    plan = plan_line_fn(frame)
    if guide and (not plan.found or plan.at_dead_end or plan.mask_px < 600 or plan.reach_px < 130):
        # The guarded patrol loop can use the live bank. Never undo stale keys blindly.
        return
    if plan.found and plan.dist_to_line_px <= SHORE_RETURN_DONE_LINE_DIST_PX:
        return
    # A visible offset is useful independent evidence if ground tracking failed.
    if not plan.found and approach.moved_pulses <= 0 and math.hypot(approach.cum_dx, approach.cum_dy) < 15.0:
        return

    back_keys = tuple(_OPPOSITE_MOVE_KEY[k] for k in approach.keys if k in _OPPOSITE_MOVE_KEY)
    if not back_keys:
        return
    # Aim inside the steering tolerance, not past the center of the road.
    if guide and guide.checkpoint:
        if abs(plan.bearing_deg - guide.checkpoint.bearing) > 65:
            return
        horizontal = int("right" in back_keys) - int("left" in back_keys)
        if horizontal * (plan.seed_xy[0] - PLAYER_TILE_CENTER_XY[0]) < -40:
            return  # The visible line contradicts the old bank movement.
    distance = math.hypot(approach.cum_dx, approach.cum_dy)
    duration = min(SHORE_RETURN_PULSE_S, approach.first_s + approach.trim_s)
    if approach.first_s == SHORE_FACE_TAP_S and not approach.moved_pulses:
        return
    if plan.found and distance >= SHORE_MOVE_MIN_PX:
        speed = distance / (approach.first_s + approach.trim_s)
        desired = min(distance, plan.dist_to_line_px - SHORE_RETURN_DONE_LINE_DIST_PX / 2)
        duration = min(duration, max(SHORE_TRIM_MIN_S, desired / speed))

    undone_x = undone_y = 0.0
    for step in range(2):
        if runtime.stopped or getattr(adapter, "generation", 0) != generation:
            return
        if can_move is not None and not can_move(frame):
            return
        may_trim = not step and approach.moved_pulses >= 2 and _straight_for_trim(plan)
        before = frame.copy() if skip_zones or may_trim else frame
        _hold_keys_pulse(adapter, back_keys, duration)
        if diagnostics is not None:
            diagnostics["return_pulses"] += 1
        runtime.sleep(SHORE_TRIM_SETTLE_S if step else SHORE_APPROACH_SETTLE_S)
        nxt = None if runtime.stopped else runtime.capture()
        if nxt is None or getattr(adapter, "generation", 0) != generation or not (skip_zones or may_trim):
            return
        shift = _measure_ground_shift_px(before, nxt)
        # Do not undo a measured displacement twice if the second reading fails.
        if shift is None or (approach.moved_pulses and shift[0] * approach.cum_dx + shift[1] * approach.cum_dy >= 0):
            returned = plan_line_fn(nxt)
            if not (approach.moved_pulses and returned.found and returned.dist_to_line_px <= SHORE_RETURN_DONE_LINE_DIST_PX):
                return
            shift = (-approach.cum_dx - undone_x, -approach.cum_dy - undone_y)
            may_trim = False
        if skip_zones:
            skip_zones[:] = shift_skip_zones(
                skip_zones, shift_dx=shift[0], shift_dy=shift[1], now=task_time.monotonic()
            )
        if not may_trim or distance < SHORE_MOVE_MIN_PX:
            return
        returned = plan_line_fn(nxt)
        offset = returned.dist_to_line_px
        progress = -(shift[0] * approach.cum_dx + shift[1] * approach.cum_dy) / distance
        remaining = distance - progress
        if (not _straight_for_trim(returned) or offset <= SHORE_RETURN_DONE_LINE_DIST_PX
                or plan.dist_to_line_px - offset < SHORE_MIN_PROGRESS_PX
                or progress < SHORE_MIN_PROGRESS_PX or remaining < SHORE_MIN_PROGRESS_PX
                or progress < 0.8 * math.hypot(*shift)
                or (plan.seed_xy[0] - PLAYER_TILE_CENTER_XY[0]) * (returned.seed_xy[0] - PLAYER_TILE_CENTER_XY[0]) < 0):
            return
        desired = min(remaining, offset - SHORE_RETURN_DONE_LINE_DIST_PX / 2)
        duration = min(SHORE_TRIM_MAX_S, max(SHORE_TRIM_MIN_S, desired * duration / progress))
        undone_x, undone_y = shift
        frame = nxt


FishDetectorFn = Callable[[Frame], list[FishShadow]]
PondScanFn = Callable[[Frame, int], tuple[InlandSegResult | None, list[FishShadow]]]
BankScanFn = Callable[[Frame, FishShadow], tuple[LineContour2DPlan, list[FishShadow]]]
PlanLineFn = Callable[[Frame], LineContour2DPlan]
RouteEndMode = Literal["turnaround", "stop"]


@measure("pond.capture")
def _patrol_capture(runtime: Runtime) -> Frame | None:
    """Only parse_game_frame's empty-capture error is transient, not a bad viewport or input."""
    try:
        return runtime.capture()
    except TaskStopped:
        raise
    except NavigationError as error:
        if _retryable_operation(error) == "capture":
            return None
        raise


def _matches_covered_track(
    frame: Frame, mask: Frame, water: Frame | None, plan: LineContour2DPlan, *, tracking_straight: bool,
) -> bool:
    """Check a long sprite occlusion against a full tile behind the feet in this frame."""
    px, py = PLAYER_TILE_CENTER_XY
    sx, sy = plan.seed_xy
    tx, ty = plan.target_xy
    vx, vy = plan.preview_xy
    gap = py - sy
    extended = gap > DEFAULT_LOOKAHEAD_PX + GRID_STEP_Y / 2
    if extended and (not tracking_straight or gap > DEFAULT_LOOKAHEAD_PX + GRID_STEP_Y):
        return False

    # The seed is the closest edge, not the center of the paint. Project the two
    # centerline samples instead of looking directly below the seed on a tilted road.
    if ty - vy < (GRID_STEP_Y if extended else GRID_STEP_Y / 3) or abs(plan.bearing_deg) > 15:
        return False
    slope = (tx - vx) / (ty - vy)
    foot_x = tx + (py - ty) * slope
    # A short occlusion at the sprite's edge can put the line half a tile off-center.
    max_offset = 40 if gap > DEFAULT_LOOKAHEAD_PX else GRID_STEP_X * 0.6
    if abs(slope) > 1 / 3 or abs(foot_x - px) > max_offset or abs(foot_x - gap * slope - sx) > 18:
        return False

    rear_y = py + 24
    rows = np.arange(round(sy), rear_y + GRID_STEP_Y)
    xs = np.rint(foot_x + (rows - py) * slope).astype(np.intp)
    if rows[-1] >= mask.shape[0] or xs.min() < 18 or xs.max() + 18 >= mask.shape[1]:
        return False
    if water is not None and water.shape == mask.shape and np.any(water[rows, xs]):
        return False
    if extended:
        # A whole tile of exposed dirt or grass is a break, not the player's outfit.
        # Sample the shoulders and lawn beside the visible line in the same lighting.
        probes = round(tx) + np.array([-3, -1, 1, 3]) * (GRID_STEP_X // 4)
        if probes[0] < 0 or probes[-1] >= frame.shape[1]:
            return False
        ground = np.median(frame[round(ty) - 5:round(ty) + 6, probes], axis=0)
        covered = frame[rows[:GRID_STEP_Y], xs[:GRID_STEP_Y]]
        matches = np.max(np.abs(covered[:, None] - ground), axis=2) <= 10
        if np.count_nonzero(np.any(matches, axis=1)) >= GRID_STEP_Y * 0.8:
            return False
    cols = xs[-GRID_STEP_Y:, None] + np.arange(-18, 19)
    rear = mask[rows[-GRID_STEP_Y:, None], cols]
    return np.count_nonzero(np.count_nonzero(rear, axis=1) >= 6) >= GRID_STEP_Y * 0.8


def _plan_pond_line(
    frame: Frame, seg: InlandSegResult | None, preferred_side_sign: int, *, tracking_straight: bool = False,
    fuse_cv_white_line: bool = False,
) -> LineContour2DPlan:
    ai_mask = seg.white_line_mask if seg is not None and seg.white_line_px >= 600 else None
    water = seg.water_mask if seg is not None else None

    def contour(
        mask: Frame, water: Frame | None, *, verify_gap: bool = True, side: int = preferred_side_sign,
        visible: Frame | None = None,
    ) -> LineContour2DPlan:
        candidate = plan_white_line_contour_2d(frame, line_mask=mask, preferred_side_sign=side)
        # The last HSV fallback can be the only result when the model sees nothing.
        # It must not bypass the same gap check as the soil-based fallback.
        if not verify_gap or not candidate.found or candidate.at_dead_end or candidate.dist_to_line_px > 90.0:
            return candidate
        px, py = PLAYER_TILE_CENTER_XY
        sx, sy = candidate.seed_xy
        gap = py - sy
        if gap > DEFAULT_LOOKAHEAD_PX:
            # A neural guess behind the player cannot on its own bridge a long gap.
            rear = mask if visible is None else visible
            if not _matches_covered_track(frame, rear, water, candidate, tracking_straight=tracking_straight):
                return LineContour2DPlan(False, False, rear_px=candidate.rear_px, mask_px=candidate.mask_px)
        elif (gap >= 1.5 * GRID_STEP_Y and water is not None and water.shape == mask.shape
              and py <= water.shape[0] and px < water.shape[1]):
            # A visible water crossing cannot be explained by the avatar.
            ys = np.arange(round(sy), py)
            xs = np.rint(np.linspace(sx, px, len(ys))).astype(np.intp)
            if np.count_nonzero(water[ys, xs]) >= GRID_STEP_Y / 4:
                return LineContour2DPlan(False, False, rear_px=candidate.rear_px, mask_px=candidate.mask_px)
        return candidate

    if fuse_cv_white_line and seg is not None:
        # Apply the pond gap guard to the actual v4 ribbon, not just its neural half.
        visible = detect_route_line(frame)
        fused = cv2.bitwise_or(visible, seg.white_line_mask)
        plan = contour(cv2.subtract(fused, seg.water_mask), seg.water_mask, visible=visible)
        if not plan.found or plan.at_dead_end or plan.reach_px >= 130:
            return plan
    elif seg is None:
        plan = contour(detect_route_line(frame), water)
    else:
        plan = contour(ai_mask, water, verify_gap=False) if ai_mask is not None else None
    # A partial neural ribbon can report a long reach just from the hidden
    # span under the player. Check that a tile is actually visible ahead.
    near = (plan is not None and plan.found and not plan.at_dead_end and plan.dist_to_line_px <= 90.0
            and (ai_mask is None or abs(plan.bearing_deg) > 30.0
                 or math.dist(plan.seed_xy, plan.preview_xy) >= GRID_STEP_Y))

    def dry_approach(candidate: LineContour2DPlan, water: Frame | None) -> bool:
        px, py = PLAYER_TILE_CENTER_XY
        sx, sy = candidate.seed_xy
        if water is None or water.shape != frame.shape[:2] or py >= water.shape[0] or px >= water.shape[1]:
            return False
        samples = math.ceil(math.hypot(sx - px, sy - py)) + 1
        xs = np.rint(np.linspace(px, sx, samples)).astype(np.intp)
        ys = np.rint(np.linspace(py, sy, samples)).astype(np.intp)
        return not np.any(water[ys, xs])

    def nearby_route(
        mask: Frame, water: Frame | None, *, soil_verified: bool = False, side: int = preferred_side_sign,
    ) -> LineContour2DPlan | None:
        candidate = contour(mask, water, side=side)
        px, py = PLAYER_TILE_CENTER_XY
        sx, sy = candidate.seed_xy
        # The forward contour penalizes seeds beside the boots. On a long lateral
        # bend, measure from the feet instead, but never attach across water.
        if soil_verified and candidate.dist_to_line_px > 90.0:
            gap = math.dist((px, py), (sx, sy))
            lateral = candidate.preview_xy[0] - sx
            if (gap > 90.0 or candidate.reach_px < DEFAULT_LOOKAHEAD_PX
                    or abs(lateral) < GRID_STEP_X / 2 or (sx - px) * lateral <= 0
                    or candidate.bearing_deg * lateral <= 0 or not dry_approach(candidate, water)):
                return None
            candidate = replace(candidate, dist_to_line_px=gap)
        if (candidate.found and not candidate.at_dead_end and candidate.rear_px >= 900
                and abs(sx - px) <= 65 and sy >= py - GRID_STEP_Y
                and math.dist(candidate.seed_xy, candidate.preview_xy) < GRID_STEP_Y):
            # The rear stripe can peek out beside a boot and win the nearest-seed
            # search. Re-solve without that stub, but verify against the original pixels.
            front = mask.copy()
            front[py - GRID_STEP_Y * 3 // 2:py + 24, px - GRID_STEP_X:px + GRID_STEP_X] = 0
            ahead = contour(front, water, side=side)
            if (ahead.found and not ahead.at_dead_end and GRID_STEP_Y <= py - ahead.seed_xy[1] <= DEFAULT_LOOKAHEAD_PX
                    and ahead.reach_px >= 3 * GRID_STEP_Y
                    and _matches_covered_track(frame, mask, water, ahead, tracking_straight=tracking_straight)):
                candidate = ahead
        # reach_px credits the hidden span under the player. Require a visible tile as well,
        # so a short reflection beyond the end or a distant parallel track cannot restart patrol.
        if (not candidate.found or candidate.at_dead_end
                or candidate.mask_px < 600 or candidate.dist_to_line_px > 90.0
                or math.dist(candidate.seed_xy, candidate.preview_xy) < GRID_STEP_Y):
            return None
        return candidate

    if seg is not None and plan is not None and plan.found and not plan.at_dead_end and plan.reach_px < 130:
        # Check even sub-tile fragments before the general fallback can substitute another road.
        stripe = extract_soil_sandwich_white_line(frame, water_mask=water)
        extended = nearby_route(stripe, water, soil_verified=True)
        if (extended is None or extended.reach_px < DEFAULT_LOOKAHEAD_PX
                or extended.bearing_deg * preferred_side_sign < 0 or not dry_approach(extended, water)):
            return plan
        if (math.dist(plan.seed_xy, extended.seed_xy) <= GRID_STEP_X / 3
                and abs(extended.bearing_deg - plan.bearing_deg) <= 22):
            return extended
        # A rear-only stub beside the boots may conceal a continuing straight under the sprite.
        if (not preferred_side_sign and plan.preview_xy[1] >= PLAYER_TILE_CENTER_XY[1]
                and abs(extended.bearing_deg) <= 15 and extended.dist_to_line_px <= 40
                and extended.preview_xy[1] < PLAYER_TILE_CENTER_XY[1] - GRID_STEP_Y):
            return extended
        return plan
    if near and plan is not None and abs(plan.bearing_deg) <= 55:
        return plan

    # A partial side arm can point backwards even when its seed is close.
    # Resolve conflicting road evidence before committing to a pivot.
    if water is not None and (road_water := pond_road_water_mask(frame, water)) is not None:
        stripe = extract_soil_sandwich_white_line(frame, water_mask=road_water)
        dry = cv2.subtract(stripe, water)
        recovered = nearby_route(dry, road_water, soil_verified=True)
        if recovered is not None and recovered.reach_px >= DEFAULT_LOOKAHEAD_PX:
            # At startup the sprite can split a transverse road into two arms.
            # Prefer the one running forward, but never override a locked turn.
            if not preferred_side_sign and recovered.preview_xy[1] >= PLAYER_TILE_CENTER_XY[1]:
                opposite = -1 if recovered.bearing_deg > 0 else 1
                other = nearby_route(dry, road_water, soil_verified=True, side=opposite)
                if (other is not None and other.reach_px >= DEFAULT_LOOKAHEAD_PX
                        and other.bearing_deg * opposite > 0
                        and other.preview_xy[1] < PLAYER_TILE_CENTER_XY[1] - GRID_STEP_Y / 2):
                    return other
            return recovered
    # A short stripe ending behind us is weak evidence of a turn. Only a
    # longer, independently verified forward track can overrule it.
    if near and plan is not None and (
        plan.reach_px >= DEFAULT_LOOKAHEAD_PX or plan.preview_xy[1] < PLAYER_TILE_CENTER_XY[1]
    ):
        return plan
    recovered = nearby_route(extract_soil_sandwich_white_line(frame, water_mask=water), water, soil_verified=True)
    if near and (recovered is None or recovered.reach_px < DEFAULT_LOOKAHEAD_PX or abs(recovered.bearing_deg) > 55):
        return plan
    if recovered is not None:
        return recovered
    if seg is None and plan is not None:
        return plan
    visible = detect_route_line(frame)
    if water is not None and water.shape == visible.shape:
        visible = cv2.subtract(visible, water)
    return contour(visible, water) if plan is None else nearby_route(visible, water) or plan


def _normalize_route_end_mode(raw: object) -> RouteEndMode:
    val = str(raw or "turnaround").strip().lower()
    return "stop" if val == "stop" else "turnaround"


def _timed_stop_label(stop_ctrl: FishingStopController) -> str:
    if stop_ctrl.timed_stop() == "no_catch_reached":
        return stop_ctrl.no_catch_reason_label()
    return stop_ctrl.duration_reason_label()


@dataclass
class _ScanCache:
    """At most one frame per detector. A water-only pass cannot provide a refined line."""

    last_image: Frame | None = None
    segment_crc: int | None = None
    last_seg: InlandSegResult | None = None
    last_refined: bool = False
    fish_frame: Frame | None = None
    fish_crc: int | None = None
    fish_hits: list[FishShadow] = field(default_factory=list)

    def clear(self) -> None:
        self.last_image = self.fish_frame = self.last_seg = None
        self.fish_hits = []


@dataclass
class _PondPerformance:
    """One task's policy. Never modify process-wide model or input settings."""

    enabled: bool
    inference: PondInference | None = None
    scan_cost_s: float = 0.0
    fresh_scans: int = 0
    fast_straights: int = 0
    target_scan_at: float = 0.0

    @property
    def responsive(self) -> bool:
        return self.enabled and self.inference is not None and self.inference.has_headroom

    @property
    def reel_policy(self) -> CastReelPolicy:
        if not self.enabled:
            return _INLAND_CAST_REEL_POLICY
        return replace(
            _INLAND_CAST_REEL_POLICY, defer_cast_capture=True,
            bite_poll_period_s=1 / 30 if self.responsive else None,
        )

    @property
    def aim_tuning(self) -> ReticleApproachTuning:
        if not self.responsive:
            return _INLAND_AIM_TUNING
        return replace(_INLAND_AIM_TUNING, early_feedback_s=1 / 30)

    def reset(self) -> None:
        self.scan_cost_s = 0.0
        self.fresh_scans = 0
        self.fast_straights = 0

    def patrol_wait(
        self, elapsed: float, *, straight: bool, sprint: bool, tracking: bool,
        repeated: bool, gentle_bend: bool,
    ) -> float:
        period = PATROL_SPRINT_PERIOD_S if sprint else PATROL_WALK_PERIOD_S
        if tracking:
            period = PATROL_FISH_PERIOD_S
        original = max(PATROL_MIN_WAIT_S, period - elapsed) if straight else PATROL_TICK_S
        if not self.responsive or repeated or elapsed >= PATROL_TICK_S:
            self.reset()
            return original

        # Recover gradually after a stall. Count the entire scan, including OCR and input.
        self.scan_cost_s = elapsed if not self.fresh_scans else 0.8 * self.scan_cost_s + 0.2 * elapsed
        self.fresh_scans += 1
        self.fast_straights = self.fast_straights + 1 if straight and elapsed <= 0.035 else 0
        if self.fresh_scans < 4:
            return original
        if not straight:
            # Keep the steering time base and a post-turn settling floor. Never accelerate pivots.
            return max(0.080, PATROL_TICK_S - elapsed) if gentle_bend else original
        # Raise the ceiling only on sustained fresh, cheap straight scans.
        # A single slow frame, bend, pause or repeat drops the extra tier.
        if self.fast_straights >= 8:
            target = 1 / 40 if tracking else (1 / 25 if sprint else 1 / 20)
        else:
            target = 1 / 30 if tracking else (1 / 20 if sprint else 1 / 15)
        budget = min(period, max(target, 1.35 * self.scan_cost_s))
        return max(PATROL_MIN_WAIT_S, budget - elapsed)


class _ContinuousLinePatrol:
    """Continuous `W` + Pure Pursuit + smart `Shift` sprint controller for white-line routes."""

    def __init__(
        self,
        *,
        plan_fn: PlanLineFn = plan_white_line_contour_2d,
        camera_move_fn: Callable[..., object] | None = None,
        sunrise_h: float = GAME_DEFAULT_SUNRISE_H,
        sunset_h: float = GAME_DEFAULT_SUNSET_H,
        performance: _PondPerformance | None = None,
        dead_end_confirm_ticks: int = DEAD_END_CONFIRM_TICKS,
    ) -> None:
        self.performance = performance or _PondPerformance(enabled=False)
        self.guide: PatrolGuide | None = None
        self._plan_fn = plan_fn
        self._cam = camera_move_fn
        self._sunrise_h: float = float(sunrise_h)
        self._sunset_h: float = float(sunset_h)
        self._dead_end_confirm_ticks: int = max(1, int(dead_end_confirm_ticks))
        self.walking: bool = False
        self.walk_seconds: float = 0.0
        self._leg_start_s = 0.0
        self._recent_reach: deque[int] = deque(maxlen=3)
        self._short_end_logged = False
        self._walk_sample: Frame | None = None
        self._unchanged_since = 0.0
        self._unchanged_frames = 0
        self.last_bearing_deg: float = 0.0
        self.straight_ticks: int = 0
        self.straight_since: float = 0.0
        self._cautious_start = False
        self.missing_ticks: int = 0
        self._missing_since = 0.0
        self.dead_end_ticks: int = 0
        self.turnaround_streak: int = 0
        self.last_sprint_toggle_at: float = -999.0
        self.last_sprint_stop_at: float = -999.0
        self.last_sprint_frame: Frame | None = None
        self.currently_sprinting: bool = False
        self._sprint_started: float | None = None
        self.sprint_starts = self.short_sprints = 0
        self.pivot_lock_sign: int = 0
        self._pivot_lock_ticks: int = 0
        self.wait_for_line = False
        self._pivot_cum_dx: int = 0
        self._pivot_streak = 0

    @property
    def grid_steps(self) -> int:
        return int(round(self.walk_seconds / STEP_UNIT_S))

    @property
    def forward_px_per_s(self) -> float:
        return (SPRINT_PX_PER_TICK if self.currently_sprinting else 30.0) / PATROL_TICK_S

    def refresh_lighting(self) -> LineLight:
        light = line_light(game_hour_now(), self._sunrise_h, self._sunset_h)
        set_line_light(light)
        return light

    def start_walk(self, adapter: ForegroundInput) -> None:
        if self.walking:
            return
        generation = getattr(adapter, "generation", 0)
        adapter.check()
        if getattr(adapter, "generation", 0) != generation:
            return
        adapter._down(adapter.bindings.get("forward"))
        self.walking = True
        if getattr(adapter, "generation", 0) != generation:
            self.stop_walk(adapter)

    def stop_walk(self, adapter: ForegroundInput, *, already_released: bool = False) -> None:
        if not self.walking:
            return
        if not already_released:
            release_binding(adapter, adapter.bindings.get("forward"))
        self.walking = False
        self.straight_ticks = 0
        self._cautious_start = True
        self._walk_sample = None
        self.performance.reset()

    def check_walk_frame(self, frame: Frame, now: float) -> None:
        # Exact repeats only. Low ground-motion confidence alone is common on uniform paths.
        if not self.walking:
            return
        sample = frame[::12, ::12]
        if self._walk_sample is None or not np.array_equal(sample, self._walk_sample):
            self._walk_sample = sample.copy()
            self._unchanged_since = now
            self._unchanged_frames = 0
            return
        self._unchanged_frames += 1
        if self._unchanged_frames >= FROZEN_PATROL_FRAMES and now - self._unchanged_since >= FROZEN_PATROL_S:
            raise PondFault("frozen", "持续前进时画面长时间没有变化，请检查游戏画面或截图连接。", frozen_crc=_frame_crc(frame))

    def restore_default_end_check(self) -> None:
        self._dead_end_confirm_ticks = DEAD_END_CONFIRM_TICKS
        self.dead_end_ticks = 0

    def reset_transient(self) -> None:
        self._recent_reach.clear()
        self.performance.reset()
        self.currently_sprinting = False
        self.last_sprint_frame = None
        self.last_bearing_deg = 0.0
        self.straight_ticks = self.missing_ticks = self.dead_end_ticks = 0
        self.pivot_lock_sign = self._pivot_lock_ticks = 0
        self._pivot_cum_dx = self._pivot_streak = 0
        self.wait_for_line = True

    def reset_after_pause(self, adapter: ForegroundInput) -> None:
        if self.guide:
            self.guide.interrupt()
        # ForegroundSession released our keys. Do not resume a blind step or a pending turn.
        self.stop_walk(adapter)
        self.reset_transient()

    def _camera_for(self, generation: int) -> Callable[..., object]:
        # Bind before the first input wait, including multi-pulse searches and U-turns.
        return self._cam or partial(relative_camera, expected_generation=generation)

    def steer(self, runtime: Runtime, adapter: ForegroundInput, dx: int, generation: int) -> None:
        if self._camera_for(generation)(runtime.controller, dx, 0) is False:
            if adapter.generation == generation and not runtime.stopped:
                raise PondFault("camera", "鱼塘转向镜头输入失败。")
        elif self.guide and self.guide.route and self.guide.phase in (Phase.PATROL, Phase.TURN):
            self.guide.route.steer(dx)


    def recover_tick(
        self, runtime: Runtime, adapter: ForegroundInput, frame: Frame, decision: Decision,
        now: float, *, align_camera: bool,
    ) -> None:
        generation = adapter.generation
        self.stop_walk(adapter)
        if runtime.stopped:
            return
        self.sync_sprint(runtime, adapter, frame, now, want=False, reason="回线复核")
        self.straight_ticks = self.dead_end_ticks = self.missing_ticks = 0
        self.pivot_lock_sign = self._pivot_lock_ticks = self._pivot_cum_dx = 0
        self._pivot_streak = 0
        self.last_bearing_deg = 0.0
        self.wait_for_line = True
        adapter.check()
        if runtime.stopped or generation != adapter.generation:
            return
        if decision.pulse:
            runtime.log(f"[鱼塘恢复] {'转角短退' if decision.pulse == 'backward' else '水岸辅助定位'}，单步后复查。", detail=True)
            _hold_keys_pulse(adapter, (decision.pulse,), 0.12)
        elif align_camera and decision.yaw:
            if self._camera_for(generation)(runtime.controller, decision.yaw, 0) is False and adapter.generation == generation:
                raise PondFault("camera", "鱼塘定位镜头输入失败。")
        elif align_camera and decision.pitch:
            self.restore_pitch_quick(runtime, adapter)
        runtime.sleep(0.08)

    def sync_sprint(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        frame: Frame,
        now: float,
        *,
        want: bool,
        reason: str = "巡逻保护",
    ) -> bool:
        # Capture backends can mutate a single ndarray across successive scans.
        if runtime.stopped or (frame is self.last_sprint_frame and now == self.last_sprint_toggle_at):
            return False
        sprinting_now = _safe_is_sprinting(frame, vertical_scale=runtime.capture_vertical_scale)
        self.currently_sprinting = sprinting_now
        if sprinting_now == want:
            return False
        if want and (now - self.last_sprint_toggle_at) < 1.8:
            return False
        if (not want) and (now - self.last_sprint_stop_at) < 0.40:
            return False
        if not adapter.foreground():
            return False

        sprint_b = adapter.bindings.get("sprint")
        bind = sprint_b if sprint_b.kind == "key" else _LSHIFT_BINDING
        adapter._down(bind)
        try:
            wall_time.sleep(0.04)
        finally:
            release_binding(adapter, bind)
        self.last_sprint_frame = frame
        self.last_sprint_toggle_at = now
        self.currently_sprinting = want
        if want:
            self._sprint_started = now
            self.sprint_starts += 1
            runtime.log("鱼塘沿线巡逻自动开启奔跑。", detail=True)
        else:
            self.last_sprint_stop_at = now
            if self._sprint_started is not None:
                duration = now - self._sprint_started
                self.short_sprints += int(0 <= duration < 1)
                reason += f"，持续 {duration:.2f}s"
                self._sprint_started = None
            runtime.log(f"鱼塘沿线巡逻自动退出奔跑（{reason}）。", detail=True)
        return True

    def restore_pitch_quick(self, runtime: Runtime, adapter: ForegroundInput) -> None:
        pitch_to_top_down(runtime, adapter, steps=3, dy_step=180, camera_move_fn=self._camera_for(adapter.generation))

    def startup(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        *,
        align_camera: bool,
        before_recheck: Callable[[], None] | None = None,
    ) -> tuple[bool, str, Frame | None, LineLight]:
        light = self.refresh_lighting()
        pitch_to_top_down(runtime, adapter, camera_move_fn=self._camera_for(adapter.generation))
        if runtime.stopped:
            return (False, "stopped", None, light)
        generation = adapter.generation
        frame = _patrol_capture(runtime)
        for _ in range(3):
            if frame is not None or runtime.stopped:
                break
            runtime.sleep(0.1)
            frame = _patrol_capture(runtime)
        if frame is None:
            return (False, "empty_frame", None, light)
        ensure_walk_mode(runtime, adapter, frame)

        plan = self._plan_fn(frame)
        # Let a transient startup occlusion clear before changing an unknown heading.
        started = task_time.monotonic()
        if self.guide:
            for _ in range(5):
                if runtime.stopped or (plan.found and not plan.at_dead_end):
                    break
                runtime.sleep(0.08)
                if before_recheck is not None:
                    before_recheck()
                if runtime.stopped:
                    return (False, "stopped", None, light)
                frame = runtime.capture()
                if frame is None:
                    return (False, "empty_frame", None, light)
                plan = self._plan_fn(frame)
        # Correct a consistent diagonal before walking. A parallel offset instead
        # needs the stationary bank and road checks in PatrolGuide.observe.
        diagonal = (self.guide is not None and plan.found and not plan.at_dead_end
                    and plan.dist_to_line_px <= 65 and plan.reach_px >= DEFAULT_LOOKAHEAD_PX
                    and 28 <= abs(plan.bearing_deg) <= 40 and plan.mask_px >= 600
                    and abs(plan.preview_bearing_deg - plan.bearing_deg) <= 6)
        offset_lane = self.guide is not None and not plan.at_dead_end and is_parallel_lane(plan)
        needs_sweep = not plan.found or plan.at_dead_end or abs(plan.bearing_deg) > 40
        if align_camera and not offset_lane and (needs_sweep or diagonal):
            scanned = 0
            self.pivot_lock_sign = (
                (1 if plan.bearing_deg >= 0.0 else -1)
                if plan.found and not plan.at_dead_end
                else 1
            )
            self._pivot_lock_ticks = 0
            while scanned < 24 and not runtime.stopped and task_time.monotonic() - started < 30:
                adapter.check()
                if generation != adapter.generation:
                    generation = adapter.generation
                    self.pivot_lock_sign = 0
                    scanned += 1
                    frame = _patrol_capture(runtime)
                    if frame is None:
                        return (False, "empty_frame", None, light)
                    plan = self._plan_fn(frame)
                    continue
                if self.guide and not plan.at_dead_end and is_parallel_lane(plan):
                    break
                if diagonal and scanned:
                    break  # One correction only; let the live patrol take over.
                if plan.found and not plan.at_dead_end and abs(plan.bearing_deg) <= 22.0 and plan.reach_px >= 90.0:
                    break
                if plan.found and not plan.at_dead_end:
                    dx = int(max(-240, min(240, round(plan.bearing_deg * 8.5))))
                    if self.pivot_lock_sign != 0 and abs(plan.bearing_deg) > 40.0 and dx * self.pivot_lock_sign < 0:
                        dx = self.pivot_lock_sign * max(160, abs(dx))
                    if abs(dx) < 30:
                        dx = 30 if plan.bearing_deg >= 0.0 else -30
                else:
                    dx = 210 * (self.pivot_lock_sign if self.pivot_lock_sign != 0 else 1)
                if self._camera_for(generation)(runtime.controller, dx, 0) is False and generation == adapter.generation:
                    raise PondFault("camera", "鱼塘启动转向失败。")
                runtime.sleep(0.07)
                scanned += 1
                nxt = runtime.capture()
                if nxt is None:
                    return (False, "empty_frame", None, light)
                frame = nxt
                plan = self._plan_fn(frame)
            self.pivot_lock_sign = 0
            self._pivot_lock_ticks = 0
            pitch_to_top_down(runtime, adapter, steps=2, dy_step=160, camera_move_fn=self._camera_for(generation))
            if not runtime.stopped:
                frame = runtime.capture()
                if frame is None:
                    return (False, "empty_frame", None, light)
                plan = self._plan_fn(frame)

        if runtime.stopped:
            return (False, "stopped", None, light)
        if not plan.found or plan.at_dead_end:
            runtime.log(
                "未在角色脚下找到白线。鱼塘自动钓鱼需要在鱼塘岸边铺设「耕种土路」并在路中间印上"
                "「印花 → 绿茵场」白线（可铺成环湖闭环，也可沿湖岸铺成往返折返线）；"
                "请站在白线上并确认前方一段不被树冠挡住后重试。"
            )
            return (False, "no_start_line", frame, light)
        if not align_camera and abs(plan.bearing_deg) > 45.0:
            runtime.log("白线没有朝屏幕上方延伸，且未开启自动转镜头：请把镜头转到白线朝前的方向再启动。")
            return (False, "no_camera", frame, light)

        self.last_bearing_deg = plan.bearing_deg
        return (True, "", frame, light)

    @timed_fn("patrol")
    def step(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        frame: Frame,
        plan: LineContour2DPlan,
        *,
        now: float,
        align_camera: bool,
        loop_at_end: bool,
        brake: bool,
        enable_sprint: bool,
        scan_started: float,
        tracking_fish: bool,
    ) -> tuple[Literal[
        "moved", "pivoted", "turned_around", "route_end", "corner_needs_camera", "line_lost",
        "interrupted", "rechecking",
    ], float]:
        """Execute one continuous Pure Pursuit step; returns `(status, approx_forward_px)`."""
        generation = adapter.generation
        was_straight = self.walking and self.straight_ticks >= 2
        if plan.at_dead_end:
            self.pivot_lock_sign = 0
            self._pivot_lock_ticks = 0
            self._pivot_cum_dx = self._pivot_streak = 0
            # Stop on the first sudden disappearance and verify from rest.
            if was_straight:
                self.wait_for_line = True
            self.dead_end_ticks += 1
            self.straight_ticks = 0
            self.sync_sprint(runtime, adapter, frame, now, want=False, reason="终点")
            if self.dead_end_ticks < self._dead_end_confirm_ticks:
                self.stop_walk(adapter)
                runtime.sleep(0.06)
                return ("pivoted", 0.0)
            self.stop_walk(adapter)
            # Walk duration is only a diagnostic hint, never a reason to keep moving.
            leg_s = self.walk_seconds - self._leg_start_s
            if not self._short_end_logged and 0 < leg_s <= 3 * STEP_UNIT_S:
                self._short_end_logged = True
                runtime.log(
                    f"[鱼塘诊断] 疑似短线或起点接近终点：本段行走 {leg_s:.2f}s，"
                    f"近期前向长度 {list(self._recent_reach)}px，当前 {plan.reach_px:.0f}px，"
                    f"脚后白线 {plan.rear_px}px，掩膜 {plan.mask_px}px，动作={'掉头' if loop_at_end else '停止'}。",
                    detail=True,
                )
            if loop_at_end:
                if not align_camera:
                    return ("corner_needs_camera", 0.0)
                if self.turnaround_streak >= MAX_TURNAROUND_STREAK:
                    return ("line_lost", 0.0)
                self.turnaround_streak += 1
                self.dead_end_ticks = 0
                self.missing_ticks = 0
                self.last_bearing_deg = 0.0
                runtime.log("已到达白线终点，平滑旋转 180° 掉头沿白线往返巡逻。", detail=True)
                locked = smooth_white_line_turnaround(
                    runtime,
                    adapter,
                    plan_fn=self._plan_fn,
                    camera_move_fn=self._camera_for(generation),
                )
                if runtime.stopped or adapter.generation != generation:
                    return ("interrupted", 0.0)
                if not locked:
                    runtime.log("鱼塘掉头后未能重新锁定前方白线。", detail=True)
                    return ("line_lost", 0.0)
                if self.guide:
                    self.guide.interrupt()  # A 180-degree turn reverses both the tangent and the bank.
                self._leg_start_s = self.walk_seconds
                self._recent_reach.clear()
                return ("turned_around", 0.0)
            return ("route_end", 0.0)

        if plan.found:
            self._recent_reach.append(round(plan.reach_px))
        self.dead_end_ticks = 0
        # A distant ribbon running straight ahead but far to the side is not a bend.
        # Recheck without steering towards it while the original line is obscured.
        parallel_jump = (was_straight or self.wait_for_line) and is_parallel_lane(plan)
        if not plan.found or parallel_jump:
            self.pivot_lock_sign = 0
            self._pivot_lock_ticks = 0
            self._pivot_cum_dx = self._pivot_streak = 0
            if not self.missing_ticks:
                self._missing_since = scan_started
            self.missing_ticks += 1
            self.straight_ticks = 0
            self.sync_sprint(runtime, adapter, frame, now, want=False, reason="平行线" if parallel_jump else "丢线")
            if parallel_jump:
                self.stop_walk(adapter)
                self.wait_for_line = True
                if self.missing_ticks > MAX_MISSING_LINE_TICKS:
                    return ("line_lost", 0.0)
                runtime.sleep(0.06)
                return ("rechecking", 0.0)
            if self.missing_ticks <= MAX_BLIND_WALK_TICKS:
                # Forward remains held during capture and inference. Budget those too,
                # and never start walking from rest on an unverified frame.
                elapsed = wall_time.perf_counter() - self._missing_since
                remaining = MAX_BLIND_WALK_TICKS * PATROL_TICK_S - elapsed
                if self.wait_for_line or not self.walking or remaining < PATROL_MIN_WAIT_S:
                    self.stop_walk(adapter)
                    runtime.sleep(PATROL_TICK_S)
                    return ("rechecking", 0.0)
                wait_s = min(PATROL_TICK_S, remaining)
                adapter.wait(wait_s, restore=False)
                if adapter.generation != generation:
                    return ("interrupted", 0.0)
                if remaining <= PATROL_TICK_S:
                    self.stop_walk(adapter)
                self.walk_seconds += wait_s
                return ("moved", 26.0 * wait_s / PATROL_TICK_S)
            self.stop_walk(adapter)
            if align_camera and self.missing_ticks <= 10:
                peek_dx = 110 if (self.missing_ticks % 2 == 1) else -140
                self._camera_for(generation)(runtime.controller, peek_dx, 0)
                runtime.sleep(0.07)
                return ("pivoted", 0.0)
            if self.missing_ticks > MAX_MISSING_LINE_TICKS:
                return ("line_lost", 0.0)
            runtime.sleep(0.06)
            return ("pivoted", 0.0)

        self.missing_ticks = 0
        self.wait_for_line = False
        if plan.reach_px >= 120.0:
            self.turnaround_streak = 0

        bearing = plan.bearing_deg
        if self.guide and not self.guide.searching:
            # Suppress alternating sub-tile corrections, never smooth a hard turn.
            if abs(bearing) < 9 and abs(plan.preview_bearing_deg) < 10 and abs(self.last_bearing_deg) < 9:
                bearing = 0.7 * bearing + 0.3 * self.last_bearing_deg
            elif (plan.reach_px < 135 and abs(self.last_bearing_deg) > 25
                    and self.last_bearing_deg * bearing < 0 and abs(bearing) < 30):
                bearing = 0.0  # A one-frame rear stub inside a bend.
        need_pivot, yaw_dx = white_line_steer_step(bearing, self.last_bearing_deg)
        if need_pivot and was_straight and align_camera:
            # Confirm a sudden side arm from rest before turning away from a long straight.
            self.stop_walk(adapter)
            self.straight_ticks = 0
            self.sync_sprint(runtime, adapter, frame, now, want=False, reason="转角复核")
            runtime.sleep(0.06)
            return ("rechecking", 0.0)
        self.last_bearing_deg = plan.bearing_deg
        if need_pivot:
            if not align_camera:
                self.pivot_lock_sign = 0
                self._pivot_lock_ticks = 0
                self._pivot_cum_dx = 0
                self.stop_walk(adapter)
                return ("corner_needs_camera", 0.0)
            if self.pivot_lock_sign == 0:
                self.pivot_lock_sign = 1 if plan.bearing_deg >= 0.0 else -1
                self._pivot_lock_ticks = 0
                self._pivot_cum_dx = 0
            self._pivot_lock_ticks += 1
            if yaw_dx * self.pivot_lock_sign < 0:
                # Only hold monotonic direction during genuine ~80-90° symmetric horizontal-line
                # flip-flops within a single corner budget (~700 dx / <= 5 ticks). Beyond that,
                # unlock immediately so Z-bends (L->R) or slight 90° overshoots NEVER spin 180°!
                if abs(plan.bearing_deg) >= 75.0 and self._pivot_cum_dx < 700 and self._pivot_lock_ticks <= 5:
                    yaw_dx = self.pivot_lock_sign * max(160, abs(yaw_dx))
                else:
                    self.pivot_lock_sign = 1 if plan.bearing_deg >= 0.0 else -1
                    self._pivot_lock_ticks = 1
                    self._pivot_cum_dx = 0
            self._pivot_cum_dx += abs(yaw_dx)
            if self._pivot_lock_ticks >= 6 or self._pivot_cum_dx >= 900:
                self.pivot_lock_sign = 0
                self._pivot_lock_ticks = 0
                self._pivot_cum_dx = 0
            self.stop_walk(adapter)
            self.straight_ticks = 0
            self.sync_sprint(runtime, adapter, frame, now, want=False, reason="原地转角")
            # Changing the steering lock must not reset the continuous spin limit.
            self._pivot_streak += 1
            if self._pivot_streak > MAX_PIVOT_TICKS:
                runtime.log("鱼塘连续原地转向后白线仍未回到前方。", detail=True)
                return ("line_lost", 0.0)
            self.steer(runtime, adapter, yaw_dx, generation)
            runtime.sleep(0.055)
            return ("pivoted", 0.0)

        self._pivot_streak = 0
        if abs(plan.bearing_deg) <= 38.0:
            self.pivot_lock_sign = 0
            self._pivot_lock_ticks = 0
            self._pivot_cum_dx = 0

        move_started = scan_started if self.walking else wall_time.perf_counter()
        self.start_walk(adapter)
        if generation != adapter.generation or runtime.stopped:
            return ("interrupted", 0.0)
        straight = (
            abs(plan.bearing_deg) <= 10.0 and abs(plan.preview_bearing_deg) <= 16.0 and plan.reach_px >= 235.0
        )
        if straight and not brake and plan.dist_to_line_px <= 75.0:
            if not self.straight_ticks:
                self.straight_since = scan_started
            self.straight_ticks += 1
        else:
            self.straight_ticks = 0

        # A slow scan or an interrupted run needs a longer clear stretch. This
        # gates starting only; never extend a sprint to meet a minimum duration.
        if not self.straight_ticks or tracking_fish or wall_time.perf_counter() - scan_started >= PATROL_TICK_S:
            self._cautious_start = True
        if tracking_fish:
            self.straight_since = scan_started
        min_frames, min_span = (5, 0.8) if self._cautious_start else (4, 0.30)
        stable = self.straight_ticks >= min_frames and scan_started - self.straight_since >= min_span
        want_sprint = enable_sprint and should_white_line_sprint(
            walking=self.walking,
            plan=plan,
            has_fish_candidate=brake,
            turn_in_place=False,
            stall_ticks=0,
            currently_sprinting=self.currently_sprinting,
            straight_ticks=self.straight_ticks if stable else 0,
        )
        scan_speed = self.forward_px_per_s
        before_sync = wall_time.perf_counter()
        if self.currently_sprinting and not want_sprint:
            if tracking_fish:
                reason = "鱼影复查"
            elif self.guide and (self.guide.searching or self.guide.phase == Phase.RETURN):
                reason = "回线复核"
            elif self.guide and self.guide.anticipating:
                reason = "前方转角"
            else:
                reason = "巡逻保护" if brake else "转弯或直道不足"
            self.sync_sprint(runtime, adapter, frame, now, want=False, reason=reason)
        else:
            self.sync_sprint(runtime, adapter, frame, now, want=want_sprint)
        if generation != adapter.generation or runtime.stopped:
            return ("interrupted", 0.0)
        if yaw_dx != 0 and align_camera:
            self.steer(runtime, adapter, yaw_dx, generation)

        before_wait = wall_time.perf_counter()
        wait_s = self.performance.patrol_wait(
            before_wait - scan_started, straight=straight, sprint=self.currently_sprinting,
            tracking=tracking_fish, repeated=self._unchanged_frames > 0,
            gentle_bend=not straight and _straight_for_trim(plan),
        )
        adapter.wait(wait_s, restore=False)
        if adapter.generation != generation:
            return ("interrupted", 0.0)
        scan_move_s = before_sync - move_started
        post_move_s = before_wait - before_sync + wait_s
        self.walk_seconds += scan_move_s + post_move_s
        approx_px = scan_speed * scan_move_s + self.forward_px_per_s * post_move_s
        return ("moved", approx_px)

    def close(self, adapter: ForegroundInput) -> None:
        self.stop_walk(adapter)
        set_line_light(LineLight())


def _ready_from_here(fish: FishShadow, water: Frame | None) -> bool:
    # Without a segmentation model, never use the extended lower-screen casting band.
    if water is None and fish.dist_to_player > LINE_ONLY_CAST_LIMIT_PX:
        return False
    return is_ready_to_cast_inland(fish, water_mask=water)


def _split_inland_targets(
    fishes: list[FishShadow], water: Frame | None, approach_shore: bool,
) -> tuple[list[FishShadow], list[FishShadow]]:
    ready: list[FishShadow] = []
    nearby: list[FishShadow] = []
    for fish in fishes:
        if _ready_from_here(fish, water):
            ready.append(fish)
        elif approach_shore and _can_approach_inland(fish, water):
            nearby.append(fish)
    return ready, nearby


def _patrol_targets(fishes: list[FishShadow], water: Frame | None, approach_shore: bool) -> list[FishShadow]:
    ready, nearby = _split_inland_targets(fishes, water, approach_shore)
    if approach_shore and water is not None and len(ready) > 1:
        # A very close fish at the grass lip can require a step that a clearer
        # same-grade neighbour does not. Keep normal school ordering otherwise.
        first = ready[0]
        if first.dist_to_player <= SHORE_APPROACH_CLOSE_FISH_PX:
            shore = _measure_shore_distance_px((first.cx, first.cy), water)
            if shore is not None and shore > SHORE_ALREADY_AT_EDGE_PX and not _has_direct_cast_margin(first, water):
                for index, other in enumerate(ready[1:], 1):
                    if (other.is_gold == first.is_gold and _has_direct_cast_margin(other, water)
                            and _same_school_bank(first, other, water)):
                        ready.insert(0, ready.pop(index))
                        break
    return ready + nearby


@dataclass
class _RangeSwitch:
    origin: FishShadow
    stationary: bool = False


def _range_alternatives(
    origin: FishShadow, visible: list[FishShadow], water: Frame | None, *, stationary: bool = False,
) -> list[FishShadow]:
    """A returning or approaching fish takes precedence over a new same-bank target."""
    if origin.is_gold or water is None or water.ndim != 2 or not water.size:
        return []
    h, w = water.shape
    choices = []
    found_original = False
    for fish in visible:
        if math.hypot(fish.cx - origin.cx, fish.cy - origin.cy) <= RANGE_SWITCH_SEPARATION_PX:
            if (not stationary or found_original or not similar_inland_fish(origin, fish)
                    or fish.dist_to_player < origin.dist_to_player):
                return []
            found_original = True
            continue
        if (fish.dist_to_player > RANGE_SWITCH_NEAR_PX or at_inland_frame_edge(fish.cx, fish.cy)
                or not _ready_from_here(fish, water) or not _same_school_bank(origin, fish, water)):
            continue
        x, y = round(fish.cx * w / 1280), round(fish.cy * h / 720)
        if not (6 <= x < w - 6 and 6 <= y < h - 6 and water[y, x]):
            continue
        patch = water[y - 6:y + 7, x - 6:x + 7]
        if np.count_nonzero(patch) >= 0.90 * patch.size:
            choices.append(fish)
    return choices


def _confirm_inland_fish(
    runtime: Runtime,
    candidate: FishShadow | list[FishShadow],
    detect_fish: FishDetectorFn,
    *,
    target_quality: str,
    skip_zones: list[SkipZone],
    moving_frame: Frame | None = None,
    segment_frame: Callable[[Frame], InlandSegResult | None] | None = None,
    approach_shore: bool = False,
    require_water: bool = False,
    switch_from: _RangeSwitch | None = None,
) -> tuple[FishShadow, Frame] | None:
    """Confirm the patrol shortlist together; a direct-cast retry still locks one fish."""
    candidates: list[FishShadow] = [candidate] if isinstance(candidate, FishShadow) else candidate
    edge_retry = any(at_inland_frame_edge(f.cx, f.cy) for f in candidates)
    boundary_retry = False
    last_frame_at = None
    for attempt, delay in enumerate((FISH_CONFIRM_SETTLE_S, FISH_RECHECK_S, FISH_RECHECK_S)):
        if attempt == 2 and not (boundary_retry or edge_retry):
            break
        runtime.sleep(_recheck_wait(delay, last_frame_at))
        if runtime.stopped:
            return None
        frame = runtime.capture()
        last_frame_at = task_time.monotonic()
        if frame is None:
            continue
        if switch_from is not None and (moving_frame is None or segment_frame is None
                or np.array_equal(moving_frame[120:600:4, 200:1080:4], frame[120:600:4, 200:1080:4])):
            continue  # A repeated capture cannot confirm a different target.
        # Project before filtering weak proposals. Once the ground has moved,
        # the only strong detection at the old coordinates may be a neighbour.
        shift = _measure_ground_shift_px(moving_frame, frame) if moving_frame is not None else None
        if shift is not None and abs(shift[0]) <= 40.0 and 15.0 <= shift[1] <= 120.0:
            dx, dy = shift
            expected = [replace(f, cx=f.cx + dx, cy=f.cy + dy) for f in candidates]
        else:
            shift = None
            expected = candidates
        tracked = expected
        origin = switch_from.origin if switch_from is not None else None
        if origin is not None:
            # Project both sides of the hand-off. A weak returning fish must remain detectable.
            if shift is not None:
                origin = replace(origin, cx=origin.cx + shift[0], cy=origin.cy + shift[1])
            tracked = [*expected, origin]
        hits = detect_fish.scan(frame, tracked) if isinstance(detect_fish, TrackingFishDetector) else detect_fish(frame)
        fishes = filter_castable_inland_fishes(
            hits, target_quality=target_quality, skip_zones=skip_zones, now=task_time.monotonic(),
        )
        if fishes and segment_frame is not None:
            water = _water_mask(segment_frame(frame))
            if require_water and water is None:
                continue  # Only a new capture can confirm a missing shoreline.
            live = fishes
            if switch_from is not None and origin is not None:
                fishes = _range_alternatives(origin, live, water, stationary=switch_from.stationary)
                if not fishes:
                    return None  # Keep the original retry live if the alternate lost its clearance.
            else:
                fishes = _patrol_targets(live, water, approach_shore)
            if attempt == 1 and not fishes and water is not None:
                # A one-pixel Y change can switch casting bands. Wait once, but never
                # authorize a cast from the previous band's larger radius.
                boundary_retry = any(
                    abs(prev.cy - cur.cy) <= 2 and abs(prev.cx - cur.cx) <= SCHOOL_MATCH_PX
                    and similar_inland_fish(prev, cur)
                    and inland_cast_limit_px(cur.cy) < cur.dist_to_player <= inland_cast_limit_px(prev.cy)
                    and not is_fish_separated_by_land_barrier(cur, water)
                    for prev in candidates for cur in live
                )
        if not fishes:
            continue
        strict = shift is not None or switch_from is not None
        for fish in expected:
            matched = match_fish_shadow(
                [f for f in fishes if similar_inland_fish(fish, f)] if strict else fishes,
                (fish.cx, fish.cy), max_distance=SCHOOL_MATCH_PX if strict else FISH_CONFIRM_MATCH_PX,
                is_gold=fish.is_gold,
            )
            if matched is not None:
                if switch_from is not None and origin is not None:
                    switch_from.origin = origin  # Cool down the original in the stopped view.
                return matched, frame
    return None


def _closing_on_float(
    fish: FishShadow, distance: float, ref: tuple[int, int], now: float,
    history: deque[tuple[float, list[FishShadow]]], *, outer_watch: bool = False,
) -> bool:
    """Follow one compatible shadow, not the minimum distance of a changing school."""
    if distance > (ESCAPE_OUTER_WATCH_PX if outer_watch else ESCAPE_APPROACHING_MAX_RADIUS_PX):
        return False
    previous, radius = fish, distance
    missed = False
    for timestamp, scan in reversed(history):
        if now - timestamp > 1.1:
            break
        match = match_fish_shadow(
            (f for f in scan if similar_inland_fish(previous, f)),
            (previous.cx, previous.cy), max_distance=65.0,
        )
        if match is None:
            if missed:
                break
            missed = True
            continue
        older_radius = math.dist((match.cx, match.cy), ref)
        # In a burst, a slow approach can move just 1-2 px per sample. Require
        # sustained progress over time rather than a large jump in each frame.
        if older_radius - radius < (0.5 if outer_watch else 3.0):
            break
        gain = older_radius - distance
        if gain >= ESCAPE_APPROACHING_MIN_STEP_PX or (gain >= (6 if outer_watch else 8) and now - timestamp >= ESCAPE_TREND_WINDOW_S):
            return True
        previous, radius = match, older_radius
    return False


def _leaving_float(
    fish: FishShadow, ref: tuple[int, int], now: float, history: deque[tuple[float, list[FishShadow]]],
) -> bool:
    """Require a single continuous, outward track beyond the feeding radius."""
    distance = math.dist((fish.cx, fish.cy), ref)
    if len(history) < 2 or distance < 150 or now - history[-2][0] > 1.0:
        return False
    for _, scan in (history[-1], history[-2]):
        if len(scan) != 1 or not similar_inland_fish(fish, scan[0]):
            return False
        prior = scan[0]
        older = math.dist((prior.cx, prior.cy), ref)
        if (older <= ESCAPE_CHECK_RADIUS_PX or distance - older < 6
                or math.hypot(fish.cx - prior.cx, fish.cy - prior.cy) > 45):
            return False
        fish, distance = prior, older
    return True


@dataclass(slots=True)
class _FloatApproach:
    """A near approach is not contact. Only continuous outward travel can disprove it."""

    fish: FishShadow
    started: float
    retreat: int = 0

    def update(
        self, fishes: list[FishShadow], ref: tuple[int, int], now: float,
    ) -> Literal["watch", "protect", "left"]:
        # Never infer a departure from a ripple, a second fish, or a jump.
        if now - self.started > 2.4:
            return "protect"
        matches = [f for f in fishes if similar_inland_fish(self.fish, f)
                   and math.hypot(f.cx - self.fish.cx, f.cy - self.fish.cy) <= 40.0]
        if len(matches) != 1:
            return "protect"
        current = matches[0]
        if any(f is not current and math.dist((f.cx, f.cy), ref) <= ESCAPE_CHECK_RADIUS_PX for f in fishes):
            return "protect"
        distance = math.dist((current.cx, current.cy), ref)
        before = math.dist((self.fish.cx, self.fish.cy), ref)
        self.retreat = self.retreat + 1 if distance - before >= 6.0 else 0
        self.fish = current
        return "left" if self.retreat >= 3 and distance >= 140.0 else "watch"


type _MissReason = Literal["clear", "empty", "far", "leaving"]


@dataclass(slots=True)
class _FloatEvidence:
    """Disposable evidence for one uninterrupted view of a float, not the bite timeout."""

    water: FloatWaterWatch = field(default_factory=FloatWaterWatch)
    view: FloatView | None = None
    stable: int = 0
    far: int = 0
    far_since: float = 0.0
    clear: int = 0
    empty: int = 0
    departed_at: float | None = None
    interval: float = ESCAPE_CHECK_INTERVAL_S
    pending: _MissReason | None = None
    confirming: _MissReason | None = None
    burst: bool = False

    def observe(self, view: FloatView, *, fast: bool, burst: bool) -> None:
        self.interval = ESCAPE_CHECK_INTERVAL_S
        self.burst = burst
        self.confirming, self.pending = self.pending, None
        if view != self.view:
            self.stable = self.clear = 0
            self.confirming = None
            self.departed_at = None
            self.view = view
        self.stable = self.stable + 1 if fast else 0

    def propose(self, reason: _MissReason, *, paired: bool) -> bool:
        # Keep the same bite deadline. The ordinary bite/dialogue checks run
        # before the next fresh model scan, which can still veto the pull.
        self.pending = reason
        if not paired or self.confirming == reason:
            # The rod confirmation samples a final frame immediately before mouse-down.
            self.interval = 0.0
            return True
        if self.burst:
            self.interval = ESCAPE_VERIFY_INTERVAL_S
        return False


def _make_inland_escape_checker(
    detect_fish: FishDetectorFn,
    drop_xy: tuple[int, int] | None,
    *,
    segment_frame: Callable[[Frame], InlandSegResult | None] | None = None,
    detect_fish_with_water: Callable[[Frame, Frame | None], list[FishShadow]] | None = None,
    scan_escape: PondScanFn | None = None,
    runtime: Runtime | None = None,
    performance: _PondPerformance | None = None,
) -> tuple[Callable[[Frame, float, float], bool], Callable[[], None]]:
    """Build `(check_escape, reset_escape)` for `finish_cast_and_reel` on an inland lake.

    Anchors distance measurements on the *actual* floating red-and-white bobber detected in
    `water_mask` whenever available (falling back to `drop_xy`), so even a false-positive reticle
    hit with a drifted `drop_xy` retracts quickly (~3.4–3.8 s) instead of waiting out the full
    bite timeout. Tightens the required proximity radius after `ESCAPE_STALE_CHECK_AFTER_S` so
    unalerted fish lingering ~80–105 px away also retract cleanly. Only a single early splash
    over continuously clear water may be reconsidered, using the late empty-water window.
    """
    uses_water = segment_frame is not None or scan_escape is not None
    paired = scan_escape is not None
    evidence = _FloatEvidence()
    fish_was_close = False
    suspect_near = False
    contact_xy: tuple[int, int] | None = None
    approach: _FloatApproach | None = None
    last_check_at: float | None = None
    last_scan_crc: int | None = None
    history: deque[tuple[float, list[FishShadow]]] = deque(maxlen=4 if paired else 2)
    anchored_bobber_xy: tuple[int, int] | None = None
    pending_bobber_xy: tuple[int, int] | None = None
    splash: Literal["clear", "uncertain", "watching", "protected"] = "clear"
    splash_water: Frame | None = None
    last_ring_at: float | None = None
    uncertain_reason = ""
    generation = getattr(runtime, "_viewport_generation", None)

    def _protect(reason: str) -> None:
        nonlocal splash
        splash = "protected"
        if runtime is not None:
            runtime.log(f"浮漂保护：原因={reason}，本竿继续等咬钩。", detail=True)

    def _discard_evidence() -> None:
        nonlocal evidence, pending_bobber_xy
        if splash == "watching":
            _protect("连续观察中断")
        evidence = _FloatEvidence()
        pending_bobber_xy = None
        history.clear()

    def _reset() -> None:
        nonlocal anchored_bobber_xy, last_scan_crc, last_check_at
        _discard_evidence()
        last_check_at = None
        last_scan_crc = None
        anchored_bobber_xy = None

    def _check(frame: Frame, now_b: float, bite_start: float) -> bool:
        nonlocal last_check_at, anchored_bobber_xy, pending_bobber_xy, last_scan_crc
        nonlocal fish_was_close, suspect_near, contact_xy, approach, generation
        nonlocal splash, splash_water, last_ring_at, uncertain_reason
        if splash == "protected":
            return False
        current_generation = getattr(runtime, "_viewport_generation", None)
        if current_generation != generation:
            generation = current_generation
            _reset()
        if contact_xy is not None and (anchored_bobber_xy is not None or not uses_water):
            return False
        if drop_xy is None and anchored_bobber_xy is None and not uses_water:
            return False
        elapsed = now_b - bite_start
        # Watch the first approach before escape decisions are allowed: ripples
        # can already hide the entire shadow by the time the grace period ends.
        if elapsed < FLOAT_WATCH_AFTER_S:
            return False
        if last_check_at is not None and now_b - last_check_at < evidence.interval:
            # Only throttle the model scans. A brief second ripple between scans
            # can veto a pull, but cached water must never prove an empty cast.
            if splash == "watching" and splash_water is not None and anchored_bobber_xy is not None:
                if not detect_inland_bobber_ripple(frame, splash_water, anchored_bobber_xy):
                    last_ring_at = None
                elif last_ring_at is None or now_b - last_ring_at > 0.25 or elapsed > ESCAPE_LANDING_RING_END_S:
                    _protect("波纹再次出现或持续过久")
                else:
                    last_ring_at = now_b
            return False
        if last_check_at is not None and now_b - last_check_at > 1.0:
            _discard_evidence()
        last_check_at = now_b
        fast = paired and (performance is None or performance.enabled)
        if scan_escape is not None:
            # A frozen capture is neither another empty observation nor a
            # second fix of a moving float. Still check the bite icon upstream.
            crc = _frame_crc(frame)
            if crc == last_scan_crc:
                _discard_evidence()
                return False
            last_scan_crc = crc
            started = wall_time.perf_counter()
            seg, detected = scan_escape(frame, crc)
            fast = fast and wall_time.perf_counter() - started < ESCAPE_VERIFY_INTERVAL_S
        else:
            seg = segment_frame(frame) if segment_frame is not None else None
            water = _water_mask(seg)
            detected = (detect_fish_with_water(frame, water)
                        if detect_fish_with_water is not None and water is not None else detect_fish(frame))
        water_mask = _water_mask(seg)
        water_px = seg.water_px if seg is not None else 0
        cand = detect_inland_bobber(frame, water_mask) if water_mask is not None else None
        if cand is None:
            pending_bobber_xy = None
        elif anchored_bobber_xy is None or math.dist(cand, anchored_bobber_xy) > 20.0:
            near_drop = drop_xy is not None and math.dist(cand, drop_xy) <= 90.0
            confirmed_static = pending_bobber_xy is not None and math.dist(cand, pending_bobber_xy) <= 30.0
            if (anchored_bobber_xy is None and near_drop) or confirmed_static:
                anchored_bobber_xy = cand
                _discard_evidence()
                if runtime is not None and drop_xy is not None and not near_drop:
                    runtime.log(
                        f"实测浮标位置 ({cand[0]},{cand[1]}) 与瞄准落点 ({drop_xy[0]},{drop_xy[1]}) 偏差较大，已改用真实浮标监控脱钩。",
                        detail=True,
                    )
            else:
                pending_bobber_xy = cand
        else:
            pending_bobber_xy = None

        ref_xy = anchored_bobber_xy if anchored_bobber_xy is not None else drop_xy
        if ref_xy is None:
            return False
        # Ripples can hide a fish on the float while unrelated fish stay visible.
        # Only a corrected float position can invalidate contact for this cast.
        if contact_xy is not None:
            if math.dist(contact_xy, ref_xy) <= FLOAT_CONTACT_RADIUS_PX:
                return False
            contact_xy = None
            fish_was_close = False
        dx0, dy0 = ref_xy
        if anchored_bobber_xy is not None and water_mask is not None and water_px >= ESCAPE_MIN_WATER_PX_FOR_EMPTY:
            detected = [f for f in detected if not is_fish_separated_by_land_barrier(f, water_mask, player_xy=ref_xy)]
        # A submerged or displaced float is not evidence of an empty pond.
        # Keep looking for contact, but never advance a miss streak on an old fix.
        can_retract = elapsed >= ESCAPE_CHECK_AFTER_S and (
            not uses_water or (
                water_px >= ESCAPE_MIN_WATER_PX_FOR_EMPTY and anchored_bobber_xy is not None
                and cand is not None and math.dist(cand, anchored_bobber_xy) <= 20.0
            )
        )
        view: FloatView = "uncertain"
        if (scan_escape is not None and cand is not None and anchored_bobber_xy is not None
                and water_mask is not None and water_px >= ESCAPE_MIN_WATER_PX_FOR_EMPTY
                and math.dist(cand, ref_xy) <= 8.0):
            view = evidence.water.inspect(frame, water_mask, ref_xy, detected)
        else:
            evidence.water.previous = None
        ripple = anchored_bobber_xy is not None and detect_inland_bobber_ripple(frame, water_mask, anchored_bobber_xy)
        # A ripple can hide a fish already approaching before the flash.
        if splash == "protected":  # The scan itself can lose the previous anchor.
            return False
        watching = splash == "watching"
        if watching or (splash == "clear" and elapsed < ESCAPE_CHECK_AFTER_S):
            if cand is None or math.dist(cand, ref_xy) > 8.0:
                uncertain_reason = "浮漂位置不稳"
            elif any(math.dist((f.cx, f.cy), ref_xy) <= ESCAPE_OUTER_WATCH_PX for f in detected):
                uncertain_reason = "附近有鱼影"
            elif not fast or view != "open":
                uncertain_reason = "水面不清晰或采样过慢"
            if uncertain_reason:
                splash = "uncertain"
        if ripple or watching:
            if uncertain_reason or fish_was_close or approach is not None:
                _protect(uncertain_reason or "鱼影已接近浮漂")
                return False
            if ripple:
                # Only a continuous landing ring seen between paired scans may
                # span a second scan. A gap, a returning ripple or a late ring vetoes it.
                if elapsed >= ESCAPE_CHECK_AFTER_S or (watching and (
                    last_ring_at is None or now_b - last_ring_at > 0.25 or elapsed > ESCAPE_LANDING_RING_END_S
                )):
                    _protect("持续或再次出现波纹")
                    return False
                last_ring_at = now_b
                splash_water = water_mask
                splash = "watching"
                if runtime is not None and not watching:
                    runtime.log(f"浮漂周围首次出现水波纹（{elapsed:.1f}s），暂缓提前收竿，继续复核。", detail=True)
                return False
            last_ring_at = None
            splash_water = water_mask
            evidence.observe(view, fast=False, burst=False)
            if elapsed < ESCAPE_EMPTY_CHECK_AFTER_S:
                # Watch for a second short ring at normal cadence during landing.
                if elapsed >= ESCAPE_CHECK_AFTER_S:
                    evidence.interval = ESCAPE_SPLASH_WATCH_INTERVAL_S
                return False
            evidence.empty += 1
            return evidence.empty >= ESCAPE_EMPTY_MISS_STREAK - 1 and evidence.propose("empty", paired=True)
        if view == "near_shadow":
            suspect_near = fish_was_close = True
        # A second, distant fish must not cancel the conservative wait for an
        # unresolved silhouette at the float, even if it looks stationary.
        if view in ("shadow", "near_shadow") or (suspect_near and elapsed < ESCAPE_EMPTY_CHECK_AFTER_S):
            can_retract = False
        visible = fast and not fish_was_close and view in ("open", "bank")
        burst = visible and (performance is None or performance.responsive)
        evidence.observe(view, fast=visible, burst=burst)
        if not can_retract:
            evidence.far = evidence.empty = evidence.clear = 0
            evidence.confirming = None

        if approach is not None:
            # Lost evidence protects the cast, just like actual contact. Even a
            # proven departure must pass the normal stable-float miss streak.
            state = approach.update(detected, ref_xy, now_b) if history and can_retract else "protect"
            if state == "protect":
                approach = None
                contact_xy = ref_xy
                return False
            if state == "left":
                approach = None

        leaving = False
        if not visible:
            evidence.departed_at = None
        elif detected:
            leaving = (evidence.stable >= 3 and len(detected) == 1
                       and _leaving_float(detected[0], ref_xy, now_b, history))
            evidence.departed_at = now_b if leaving else None

        if not detected:
            history.append((now_b, []))
            evidence.far = 0
            if not can_retract:
                return False
            # Start collecting evidence before the time gate. An unseen fish
            # can arrive late; only a positively tracked departure earns the earlier gate.
            if visible:
                gate = ESCAPE_BANK_EMPTY_S if view == "bank" else ESCAPE_CLEAR_EMPTY_AFTER_S
                if view == "open" and evidence.departed_at is not None and now_b - evidence.departed_at <= 3.5:
                    gate = ESCAPE_DEPARTED_EMPTY_S
                evidence.clear += 1
                if burst and gate - 0.65 <= elapsed < gate:
                    evidence.interval = ESCAPE_BURST_INTERVAL_S
                if elapsed >= gate and evidence.clear >= ESCAPE_CLEAR_EMPTY_STREAK - 1:
                    return evidence.propose("clear", paired=paired)
            elif (elapsed >= ESCAPE_CLEAR_EMPTY_AFTER_S and not fish_was_close
                  and anchored_bobber_xy is not None and water_mask is not None
                  and clear_inland_water_for_empty_check(frame, water_mask, anchored_bobber_xy)):
                evidence.clear += 1
                if evidence.clear >= ESCAPE_CLEAR_EMPTY_STREAK - int(paired):
                    return evidence.propose("clear", paired=paired)
            else:
                evidence.clear = 0
            if elapsed < ESCAPE_EMPTY_CHECK_AFTER_S:
                return False
            evidence.empty += 1
            required = ESCAPE_EMPTY_MISS_STREAK - int(paired)
            return evidence.empty >= required and evidence.propose("empty", paired=paired)

        evidence.empty = evidence.clear = 0
        # A large fish can reach the float even if a smaller fish has the
        # nearest center. Limit the box allowance to close, same-water fish.
        nearest_dist = math.inf
        approaching = False
        previous = history[-1][1] if history else []
        watch_radius = ESCAPE_OUTER_WATCH_PX if scan_escape is not None else ESCAPE_APPROACHING_MAX_RADIUS_PX
        for fish in detected:
            distance = math.hypot(fish.cx - dx0, fish.cy - dy0)
            nearest_dist = min(nearest_dist, distance)
            if _closing_on_float(fish, distance, ref_xy, now_b, history, outer_watch=paired):
                approaching = True
                if distance <= ESCAPE_CHECK_RADIUS_PX and approach is None:
                    approach = _FloatApproach(fish, now_b)
            # A newly arrived bystander gets its own three checks, not the
            # misses accumulated while a different fish was swimming away.
            if distance <= watch_radius and evidence.far and not any(
                similar_inland_fish(fish, other) and math.hypot(fish.cx - other.cx, fish.cy - other.cy) <= 65.0
                and (not evidence.confirming or distance + 3 >= math.dist((other.cx, other.cy), ref_xy))
                for other in previous
            ):
                evidence.far = 0
            if distance > 90.0:
                continue
            x, y, w, h = fish.box
            edge_dist = math.hypot(max(x - dx0, dx0 - x - w, 0), max(y - dy0, dy0 - y - h, 0))
            if distance <= FLOAT_CONTACT_RADIUS_PX or edge_dist <= 45.0:
                contact_xy = ref_xy
                return False
        eff_radius = ESCAPE_STALE_RADIUS_PX if elapsed >= ESCAPE_STALE_CHECK_AFTER_S else ESCAPE_CHECK_RADIUS_PX
        history.append((now_b, detected))
        if nearest_dist <= eff_radius or approaching or approach is not None:
            fish_was_close = True
            evidence.far = 0
            return False
        if not can_retract:
            return False
        if evidence.confirming == "leaving" and visible and len(previous) == len(detected) == 1:
            old, current = previous[0], detected[0]
            if (similar_inland_fish(old, current) and nearest_dist >= math.dist((old.cx, old.cy), ref_xy)
                    and math.hypot(current.cx - old.cx, current.cy - old.cy) <= 45):
                return evidence.propose("leaving", paired=paired)
        if leaving:
            return evidence.propose("leaving", paired=paired)
        if not evidence.far:
            evidence.far_since = now_b
        evidence.far += 1
        # Dense polling must not decide a newly arrived fish is stationary
        # before the slow-approach detector has seen its full time window.
        if (evidence.confirming == "far" and nearest_dist <= watch_radius
                and now_b - evidence.far_since < ESCAPE_TREND_WINDOW_S):
            evidence.pending = "far"
            return False
        if burst and nearest_dist > ESCAPE_APPROACHING_MAX_RADIUS_PX:
            evidence.interval = ESCAPE_BURST_INTERVAL_S
        required = ESCAPE_MISS_STREAK - int(paired and not burst)
        return evidence.far >= required and evidence.propose("far", paired=paired)

    return (_check, _reset)


def _aim_cooldown(
    fish: FishShadow, school: list[FishShadow], frame: Frame, aim: AimResult, expires_at: float,
) -> FishCooldown:
    cooldown = FishCooldown.from_fish(fish, expires_at, school)
    if not aim.target_live_synced or aim.target_box is None or aim.target_is_gold != fish.is_gold or aim.aim_frame is None:
        return cooldown
    # Aiming can pan the camera. Only project the final detection back when ground motion is reliable.
    shift = _measure_ground_shift_px(frame, aim.aim_frame)
    if shift is not None:
        x, y, w, h = aim.target_box
        cx, cy = x + w / 2 - shift[0], y + h / 2 - shift[1]
        if math.hypot(cx - fish.cx, cy - fish.cy) <= SHORE_REACQUIRE_PX:
            cooldown.cx, cooldown.cy = cx, cy
    return cooldown


def _record_pond_catch(
    counters: _SessionCounters, caught: CastCaught, gold: bool, stop_ctrl: FishingStopController,
    tracker: FishingSessionTracker, runtime: Runtime, harvest: Counter[str], record: bool,
) -> None:
    counters.rod.pending = None
    # Success ends a streak, but must not renew an in-flight deadline or restart quota.
    counters.rod.recovery.streak = 0
    if counters.guide:
        counters.guide.note_catch()
    counters.progress.advanced()
    counters.catches += 1
    counters.gold_catches += int(gold)
    counters.new_catches += int(caught.is_new)
    stop_ctrl.note_catch()
    if record and caught.name:
        harvest[caught.name] += 1
    tracker.try_detect_account(runtime)
    tracker.record_catch(
        caught.name, is_gold=gold, rarity=caught.rarity, is_radiant=caught.is_radiant,
        is_new=caught.is_new, casts=counters.casts, eats=counters.eats, timeouts=counters.timeouts,
    )


def _flick_aim_budget(fish: FishShadow, performance: _PondPerformance | None) -> float | None:
    """Shorten only uncomplicated flicks; the servo owns the unchanged hard deadline."""
    if (fish.is_gold or performance is None or not performance.responsive
            or wall_time.perf_counter() - performance.target_scan_at > FISH_CONFIRM_SETTLE_S
            or at_inland_frame_edge(fish.cx, fish.cy)
            or fish.dist_to_player + SHORE_APPROACH_REACH_PX >= inland_cast_limit_px(fish.cy)):
        return None
    if fish.dist_to_player <= DIRECT_CAST_MAX_DISTANCE_PX:
        return 3.4
    return 3.9 if fish.dist_to_player <= 340.0 else None


def _fish_confirmed_target(
    runtime: Runtime,
    adapter: ForegroundInput,
    coastal_vision: CoastalVision,
    fishing_vision: FishingVision,
    detector: DialogueDetector,
    food_vision: FoodVision,
    adaptive_tracker: CoastalAdaptiveTracker,
    stop_ctrl: FishingStopController,
    network_guard: NetworkReconnectGuard,
    stats_tracker: FishingSessionTracker,
    harvest_counts: Counter[str],
    counters: _SessionCounters,
    skip_zones: list[SkipZone],
    *,
    target: FishShadow,
    target_frame: Frame,
    can_act: Callable[[Frame], bool],
    require_water: bool,
    detect_fish: FishDetectorFn,
    segment_frame: Callable[[Frame], InlandSegResult | None] | None = None,
    scan_escape: PondScanFn,
    target_quality: str,
    verify_fish_before_release: bool,
    predictive_lead: bool,
    direct_first_move: bool = False,
    bite_timeout: float,
    reel_timeout: float,
    auto_eat: bool,
    record_harvest: bool,
    screenshot_dir: Path | None = None,
    mask_screenshot_uid: bool = True,
    footprints_vision: CollectionAssistVision | None,
    footprints_state: HudFootprintsClaimState,
    sampler: CoastalSampleCollector | None = None,
    cast_strategy_key: str = "",
    allow_shore_retry: bool = False,
    flick_facing: tuple[str, ...] = (),
    performance: _PondPerformance | None = None,
    recast_used: bool = False,
) -> _FishAttemptOutcome:
    """Run strict reticle aim -> cast -> bite wait -> reel -> settle for one confirmed inland fish."""
    exhausted_recoveries = 0
    cur_target = target
    cur_frame = target_frame

    def _timed_stop_pending() -> bool:
        return stop_ctrl.timed_stop() is not None

    def retract(*, can_pull: Callable[[Frame], bool] | None = None) -> Frame | None:
        nonlocal timeout_frame
        rod = counters.rod
        if runtime.stopped or rod.finished():
            return None
        if not fishing_vision.rod_action_ready:
            raise NavigationError("缺少鱼竿模板，无法安全确认收竿动作。")
        start = task_time.monotonic()
        first = _patrol_capture(runtime)
        if first is None:
            raise PondFault("capture", "收竿前截图为空。")
        # Keep the pre-retraction view across capture-buffer reuse. Only a
        # confirmed timeout may publish it through the UID-masking diagnostic path.
        if can_pull is None and counters.diagnostics is not None and counters.timeouts < 2:
            timeout_frame = first.copy()
        state = rod.recovery
        deadline = state.deadline if state.started is not None else start + RECOVERY_SECONDS
        latest = rod.confirm(
            runtime, adapter, fishing_vision, detector, first, capture=lambda: _patrol_capture(runtime),
            red_roi=COAST_RED_LINE_ROI, deadline=deadline, can_pull=can_pull,
        )
        if runtime.stopped or rod.finished():
            return None
        if latest is None or rod.attempts > 1:
            state.begin(runtime, "retract", "收竿首次未确认空闲", since=start)
            state.locating = True
            state.event(runtime, rod, 2, Action.LOCATE if latest is not None else Action.VERIFY)
        if latest is None:
            raise PondFault("retract", f"抛竿后仍未确认空闲（{rod.screen}）。")
        return latest

    def _retry_candidates(img: Frame) -> list[FishShadow]:
        candidates = filter_castable_inland_fishes(
            detect_fish(img),
            target_quality=target_quality,
            skip_zones=skip_zones,
            now=task_time.monotonic(),
        )
        water = _water_mask(segment_frame(img)) if segment_frame is not None else None
        if require_water and water is None:
            return []
        return [
            fish for fish in candidates
            if _ready_from_here(fish, water) and _same_school_bank(cur_target, fish, water)
            and (not flick_facing or _facing_matches(flick_facing, fish))
        ]

    gold_tag = "金边高品质" if cur_target.is_gold else ""
    runtime.log(
        f"沿线发现并确认{gold_tag}鱼影（位置 {int(cur_target.cx)},{int(cur_target.cy)}，距 {int(cur_target.dist_to_player)}px），开始闭环瞄准抛竿。",
        detail=True,
    )

    while True:
        if _timed_stop_pending():
            counters.stop_reason = _timed_stop_label(stop_ctrl)
            return _FishAttemptOutcome("stop")

        school = detect_fish(cur_frame)
        cur_frame = cur_frame.copy()  # Preserve pre-aim geometry for cancellation and cooldowns.
        # Reuse the settled frame, not the moving patrol image. Retries need a fresh HUD.
        retry = recast_used or exhausted_recoveries > 0
        stale = performance is None or wall_time.perf_counter() - performance.target_scan_at > FISH_CONFIRM_SETTLE_S
        live = _patrol_capture(runtime) if retry or stale else cur_frame
        if live is None:
            return _FishAttemptOutcome("recheck")
        ocr_started = wall_time.perf_counter()
        if _check_pond_limit(runtime, live, counters, crop=bool(performance and performance.enabled)):
            return _FishAttemptOutcome("stop")
        # OCR may span another capture interval even when inference was fast.
        if wall_time.perf_counter() - ocr_started >= PATROL_MIN_WAIT_S:
            live = _patrol_capture(runtime)
        if live is None or not can_act(live):
            return _FishAttemptOutcome("recheck")
        ocean_side, cancel_dir = infer_cancel_hint(cur_target)
        if direct_first_move:
            adaptive_tracker.begin_flick(runtime, "pond", account_profile=True)
        aim_generation = adapter.generation
        with counters.aiming(), timed("aim"), measure("pond.aim"):
            aim_res: AimResult = aim_and_cast_reticle(
                runtime,
                adapter,
                coastal_vision,
                fishing_vision,
                mode="strict",
                initial_target=cur_target,
                soft_timeout_s=(
                    _flick_aim_budget(cur_target, performance)
                    if direct_first_move and not retry and target_quality != "gold_only" else None
                ),
                ocean_side=ocean_side,
                cancel_direction=cancel_dir,
                target_quality=target_quality,
                fish_detector=detect_fish,
                tracker=adaptive_tracker,
                abort_check=lambda _frame, _ret: stop_ctrl.timed_stop(),
                verify_fish_before_release=verify_fish_before_release,
                predictive_lead=predictive_lead,
                direct_first_move=direct_first_move,
                unhide_upward_on_miss=True,
                approach_tuning=performance.aim_tuning if performance else _INLAND_AIM_TUNING,
                initial_evidence_frame=cur_frame,
            )
        # A solid lock is not a catch. Keep its gain provisional through the reel and any late receipt.
        pending_flick = direct_first_move and aim_res.status == "hit_cast" and not runtime.stopped
        if direct_first_move and not pending_flick:
            adaptive_tracker.finish_flick(runtime, aim_res)
        if counters.diagnostics is not None:
            counters.diagnostics["aim_attempts"] += 1
            counters.diagnostics["aim_released"] += int(aim_res.status == "hit_cast")
        if aim_res.status == "stopped" or runtime.stopped:
            counters.stop_reason = "手动停止"
            return _FishAttemptOutcome("stopped")
        if aim_res.status == "hit_cast":
            counters.aim_input_failures = 0
        if aim_res.status == "cancelled" and aim_res.cancel_reason in ("duration_reached", "no_catch_reached"):
            counters.stop_reason = _timed_stop_label(stop_ctrl)
            return _FishAttemptOutcome("stop")
        if aim_res.status == "cancelled":
            counters.aim_cancels += 1
            reason = aim_res.cancel_reason or "timeout"
            counters.cancel_reasons[reason] += 1
            if reason == "input_interrupted":
                counters.note_aim_input_failure()
                return _FishAttemptOutcome("cancelled", cancel_reason=reason)
            if sampler is not None:
                submit_aim_samples(
                    sampler,
                    aim_res,
                    pre_aim_frame=cur_frame,
                    target=cur_target,
                    extra_meta={"cast_strategy": cast_strategy_key or None},
                    miss_event="inland_reticle_miss",
                )
            if reason == "out_of_range" and not recast_used and not exhausted_recoveries:
                if allow_shore_retry:
                    runtime.log("原地直抛距离不足，重新确认鱼影后尝试靠岸一次。", detail=True)
                    until = task_time.monotonic() + SKIP_ZONE_OUT_OF_RANGE_TTL_S
                    pending = _aim_cooldown(cur_target, school, cur_frame, aim_res, until)
                    return _FishAttemptOutcome("approach", deferred_cooldown=pending)
                # Keep the target detectable until the route retry expires.
                return _FishAttemptOutcome("retry_route", cancel_reason=reason)
            runtime.log(
                f"鱼塘鱼影瞄准未锁定实线（{reason}），暂时跳过该位置。",
                detail=True,
            )
            if reason == "out_of_range":
                skip_ttl = SKIP_ZONE_OUT_OF_RANGE_TTL_S
            elif reason in ("target_lost", "no_reticle", "red_stalled"):
                skip_ttl = inland_cancel_cooldown_s(reason)
            else:
                skip_ttl = SKIP_ZONE_TTL_S
            skip_zones.append(_aim_cooldown(cur_target, school, cur_frame, aim_res, task_time.monotonic() + skip_ttl))
            return _FishAttemptOutcome("cancelled", cancel_reason=reason)

        timeout_frame: Frame | None = None
        loop_outcome: CastReelOutcome
        if aim_res.status == "stamina":
            loop_outcome = CastStamina(frame=aim_res.frame)
        else:
            check_escape, reset_escape = _make_inland_escape_checker(
                detect_fish,
                aim_res.drop_xy,
                scan_escape=scan_escape,
                runtime=runtime,
                performance=performance,
            )
            def early_retract(bite_start: float) -> BiteEscaped | None:
                try:
                    idle = retract(can_pull=lambda img: check_escape(img, task_time.monotonic(), bite_start))
                except PullDeferred:
                    return None
                return BiteEscaped(frame=idle, retracted=True)

            counters.rod.recovery.phase = "抛竿/收线"
            counters.rod.pending = (counters.casts + 1, cur_target.is_gold)
            counters.rod.cast_generation = aim_generation
            counters.rod.new_cast()
            before_catch = counters.catches

            def note_timeout() -> None:
                # Rod confirmation can land a late bite instead of retracting.
                if counters.catches != before_catch:
                    return
                counters.note_timeout()
                if timeout_frame is not None and not runtime.stopped and adapter.generation == aim_generation:
                    runtime.diagnostic("pond_bite_timeout", "等待结束时未识别到咬钩图标", image=timeout_frame,
                                       details={"cast": counters.casts + 1, "drop": aim_res.drop_xy, "timeout_s": bite_timeout})

            loop_outcome = finish_cast_and_reel(
                runtime,
                adapter,
                fishing_vision,
                detector,
                food_vision,
                policy=performance.reel_policy if performance else _INLAND_CAST_REEL_POLICY,
                bite_timeout=bite_timeout,
                reel_timeout=reel_timeout,
                record_harvest=record_harvest,
                cast_idx=counters.casts + 1,
                screenshot_dir=screenshot_dir,
                mask_screenshot_uid=mask_screenshot_uid,
                detect_reticle=(
                    (lambda img: detect_runtime_reticle(coastal_vision, runtime, img))
                    if coastal_vision.reticle_ready
                    else None
                ),
                duration_expired_fn=_timed_stop_pending,
                network_guard=network_guard,
                check_escape=check_escape,
                reset_escape=reset_escape,
                on_escape=early_retract,
                on_timeout=note_timeout,
                retract_fn=retract, verify_dialogue=counters.rod.dialogue_safe,
            )
            if pending_flick:
                caught = isinstance(loop_outcome, CastCaught) or counters.catches > before_catch
                if caught and adapter.generation == aim_generation:
                    adaptive_tracker.finish_flick(runtime, aim_res)
                else:
                    adaptive_tracker.discard_flick()
            if not isinstance(loop_outcome, CastMiss) or loop_outcome.cause != "cast_unconfirmed":
                counters.progress.advanced()
            if counters.catches > before_catch:
                # A late bite was settled by the pond retraction guard, not a second cast.
                return _FishAttemptOutcome("stopped" if runtime.stopped else "caught")

        if isinstance(loop_outcome, CastStopped) or (runtime.stopped and not isinstance(loop_outcome, CastCaught)):
            counters.stop_reason = "手动停止"
            return _FishAttemptOutcome("stopped")
        if isinstance(loop_outcome, CastNetworkFailed):
            counters.stop_reason = loop_outcome.message
            return _FishAttemptOutcome("network_failed")
        if isinstance(loop_outcome, CastNetworkRecovered):
            return _FishAttemptOutcome("network_recovered")
        if isinstance(loop_outcome, CastDurationReached):
            # A returning Tab prevents another click, but does not prove idle.
            counters.rod.timed_cancelled = loop_outcome.cast_cancelled
            if not loop_outcome.cast_cancelled:
                counters.casts += 1
            counters.stop_reason = _timed_stop_label(stop_ctrl)
            return _FishAttemptOutcome("stop")

        if isinstance(loop_outcome, CastMiss) and loop_outcome.cause == "dialogue_unconfirmed":
            raise PondFault("settle", "渔获对话未确认，等待文字和图鉴稳定。")
        if isinstance(loop_outcome, CastStamina):
            counters.rod.pending = None
            counters.rod.recovery.phase = "进食"
            eat_res = try_fallback_eat(
                runtime,
                food_vision,
                loop_outcome.frame if loop_outcome.frame is not None else cur_frame,
                auto_eat=auto_eat,
                exhausted_recoveries=exhausted_recoveries,
                reason="抛竿时检测到角色没有力气",
                mode=_INLAND_MODE_CONFIG,
                fishing_vision=fishing_vision,
                adapter=adapter,
                dialogue_detector=detector,
                retract_fn=retract,
            )
            if _timed_stop_pending() and not runtime.stopped:
                counters.stop_reason = _timed_stop_label(stop_ctrl)
                return _FishAttemptOutcome("stop")
            exhausted_recoveries = eat_res.next_recoveries
            if isinstance(eat_res, FallbackEatStopped) or runtime.stopped:
                counters.stop_reason = "手动停止"
                return _FishAttemptOutcome("stopped")
            if isinstance(eat_res, (FallbackEatBlocked, FallbackEatUnconfirmed)):
                if isinstance(eat_res, FallbackEatUnconfirmed):
                    runtime.log(f"进食后未能确认体力恢复，{_INLAND_MODE_CONFIG.mode_label}安全停止。")
                counters.stop_reason = "体力耗尽"
                return _FishAttemptOutcome("stop")
            counters.eats += eat_res.eaten
            counters.post_eat_grace_until = task_time.monotonic() + 5.0
            if counters.rod.recovery.started is not None or counters.fish_retry_pending:
                return _FishAttemptOutcome("recheck")  # Verify idle and finish any model change before retrying.
            runtime.log("体力已恢复，原地重新确认刚才的鱼影。", detail=True)
            refreshed = reacquire_nearby_fish(runtime, cur_target, _retry_candidates)
            if refreshed is None:
                skip_zones.append(FishCooldown.from_fish(cur_target, task_time.monotonic() + 1.0, school))
                return _FishAttemptOutcome("miss")
            cur_target, cur_frame = refreshed
            continue

        counters.casts += 1
        if isinstance(loop_outcome, CastCaught):
            _record_pond_catch(counters, loop_outcome, cur_target.is_gold, stop_ctrl, stats_tracker,
                               runtime, harvest_counts, record_harvest)
            if sampler is not None:
                submit_aim_samples(
                    sampler,
                    aim_res,
                    pre_aim_frame=cur_frame,
                    target=cur_target,
                    bite_outcome="new_catch" if loop_outcome.is_new else "caught",
                    catch_name=loop_outcome.name,
                    catch_rarity=loop_outcome.rarity,
                    catch_badge_bgr=loop_outcome.badge_bgr,
                    extra_meta={"cast_strategy": cast_strategy_key or None},
                    miss_event="inland_reticle_miss",
                )
            if loop_outcome.stopped or runtime.stopped:
                counters.stop_reason = "手动停止"
                return _FishAttemptOutcome("stopped")
            if loop_outcome.dialogue_blocked:
                counters.stop_reason = "渔获结算后出现未确认的对话，已停止自动操作"
                return _FishAttemptOutcome("overlay_blocked")
            if footprints_vision is not None and not runtime.stopped:
                cap = runtime.capture()
                if cap is not None and can_act(cap):
                    if _check_pond_limit(runtime, cap, counters, crop=bool(performance and performance.enabled)):
                        return _FishAttemptOutcome("stop")
                    acct: object = getattr(stats_tracker, "account_key", None)
                    fp_account = acct if (isinstance(acct, str) and acct and acct != "default") else None
                    maybe_claim_hud_footprints(
                        runtime,
                        cap,
                        footprints_vision,
                        footprints_state,
                        adapter=adapter,
                        now_fn=task_time.monotonic,
                        account_key=fp_account,
                    )
            return _FishAttemptOutcome("caught")

        if isinstance(loop_outcome, CastEscaped):
            if loop_outcome.frame is None and _timed_stop_pending():
                counters.stop_reason = _timed_stop_label(stop_ctrl)
                return _FishAttemptOutcome("stop")
            counters.rod.pending = None
            counters.escaped += 1
            bite_out_tag = "escaped"
        else:
            counters.misses += 1
            bite_out_tag = "miss"
        # The return frame may be the only one showing a short-lived stop cue.
        # Inspect it before another capture can overwrite the controller buffer.
        limit_seen = loop_outcome.frame is not None and _check_pond_limit(
            runtime, loop_outcome.frame, counters, crop=bool(performance and performance.enabled),
        )
        # 补抛可能紧接着开始，先保存本竿结果，避免等到下一次钓获才更新。
        stats_tracker.try_detect_account(runtime, frame=cur_frame)
        stats_tracker.sync(
            casts=counters.casts, eats=counters.eats,
            escaped=counters.escaped, timeouts=counters.timeouts,
        )
        stats_tracker.flush(force=True)
        if sampler is not None:
            submit_aim_samples(
                sampler,
                aim_res,
                pre_aim_frame=cur_frame,
                target=cur_target,
                bite_outcome=bite_out_tag,
                extra_meta={"cast_strategy": cast_strategy_key or None},
                miss_event="inland_reticle_miss",
            )
        if limit_seen:
            return _FishAttemptOutcome("stop")
        if (
            not recast_used
            and not counters.fish_retry_pending
            and not counters.rod.recovery.locating
            and not _timed_stop_pending()
            and (isinstance(loop_outcome, CastEscaped) or loop_outcome.frame is not None)
        ):
            refreshed = reacquire_nearby_fish(
                runtime,
                cur_target,
                _retry_candidates,
                first_frame=loop_outcome.frame,
                search_radius_px=RECAST_SEARCH_RADIUS_PX,
            )
            idle_ready = make_idle_hud_ready_fn(fishing_vision)
            if refreshed is not None and (idle_ready is None or idle_ready(refreshed[1])):
                recast_used = True
                if counters.diagnostics is not None:
                    counters.diagnostics["recasts"] += 1
                runtime.log("鱼影游离落点，收竿后原地快速补抛一次。", detail=True)
                cur_target, cur_frame = refreshed
                continue
        skip_zones.append(_aim_cooldown(cur_target, school, cur_frame, aim_res, task_time.monotonic() + SKIP_ZONE_TTL_S))
        return _FishAttemptOutcome("miss")


def _dismiss_stuck_map_overlay(runtime: Runtime, frame: Frame) -> bool:
    """Close an accidentally lingering `M` world map safely: press `M` first, click close only if OCR re-confirms."""
    if not is_map_overlay_frame(frame):
        return False
    from maapetit.agent.navigation.beacon_nav import MAP_CLOSE_PT, VK_M, _is_map_open

    if not _is_map_open(runtime, frame):
        return False
    runtime.log("检测到 M 地图意外滞留（OCR 二次确认），优先按 M 键关闭恢复巡逻。", detail=True)
    runtime.press_key(VK_M, post_delay=0.38)
    if not runtime.stopped:
        after_m = runtime.capture()
        if after_m is not None and _is_map_open(runtime, after_m):
            runtime.click(MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=0.32)
    return True


def _is_blurred_rod_occluded(f_vision: FishingVision, frame: Frame) -> bool:
    """Detect translucent/blurred modals (e.g. monthly/season card) where Tab stays visible while the rod icon disappears."""
    return (
        bool(getattr(f_vision, "tool_tab_ready", False))
        and bool(getattr(f_vision, "rod_action_ready", False))
        and f_vision.is_tool_visible(frame)
        and not f_vision.is_fishing_rod_equipped(frame)
    )


def _reset_patrol_after_overlay(
    patrol: _ContinuousLinePatrol,
    popup_state: _PatrolPopupState,
) -> None:
    patrol.missing_ticks = 0
    patrol.dead_end_ticks = 0
    popup_state.consecutive_skip_ticks = 0
    popup_state.dialogue_recovery_failures = 0
    popup_state.blurred_rod_occluded_streak = 0
    popup_state.hidden_hud_miss_streak = 0
    popup_state.hidden_hud_diag_logged = False


def _equip_pond_rod(
    runtime: Runtime, adapter: ForegroundInput, vision: FishingVision,
    detector: DialogueDetector, rod: RodRecovery,
) -> bool:
    if not getattr(vision, "rod_action_ready", False):
        return ensure_fishing_rod_equipped(runtime, adapter, vision)
    # The shared equip helper retracts an active rod immediately. Do not open the wheel
    # on a missing HUD or use that shortcut in the pond, including after reconnect.
    for attempt in range(3):
        if runtime.stopped or rod.finished():
            return False
        frame = _patrol_capture(runtime)
        if frame is not None:
            if vision.is_fishing_rod_active(frame) and not vision.is_fishing_rod_equipped(frame):
                recovery = rod.recovery
                recovery.begin(runtime, "equip", "装备复核发现鱼竿仍激活")
                frame = rod.confirm(
                    runtime, adapter, vision, detector, frame, capture=lambda: _patrol_capture(runtime),
                    red_roi=COAST_RED_LINE_ROI, deadline=recovery.deadline, allow_pull=not recovery.locating,
                )
                recovery.locating = True
                if frame is None:
                    return False
            if (not is_idle_hud(vision, frame) or is_map_overlay_frame(frame)
                    or has_fishing_blocking_popup_cue(frame) or detector.detect(frame) is not None):
                return False
            return ensure_fishing_rod_equipped(runtime, adapter, vision, frame=frame)
        adapter.release()
        runtime.sleep(0.10 * (attempt + 1))
    return False


def _recover_stuck_hidden_hud(
    runtime: Runtime,
    adapter: ForegroundInput,
    patrol: _ContinuousLinePatrol,
    frame: Frame,
    *,
    f_vision: FishingVision,
    net_guard: NetworkReconnectGuard,
    counters: _SessionCounters,
    skip_zones: list[SkipZone],
    state: _PatrolPopupState,
    detector: DialogueDetector,
    include_blurred_occlusion: bool = False,
) -> tuple[
    Literal["continue", "stopped", "rod_equip_failed", "network_disconnected", "overlay_blocked"],
    Frame,
]:
    """Run force-OCR network check + full-screen unknown-overlay recovery, converging to `overlay_blocked` on failure."""
    state.hidden_hud_diag_logged = True
    fallback_net = net_guard.check_and_recover(
        runtime,
        frame,
        fishing_vision=f_vision,
        adapter=adapter,
        force_ocr=True,
        dismiss_overlay_fn=lambda img: bool(
            dismiss_fishing_blocking_popup(
                runtime, img, defer_monthly_card_with_skip=True
            )[0]
        ),
    )
    match fallback_net:
        case NetworkFatal(message=msg):
            counters.stop_reason = msg
            counters.telemetry_stop_reason = "network_disconnected"
            return ("network_disconnected", frame)
        case NetworkStopped():
            counters.stop_reason = "手动停止"
            return ("stopped", frame)
        case NetworkRecovered() | NetworkOk() if runtime.stopped:
            counters.stop_reason = "手动停止"
            return ("stopped", frame)
        case NetworkRecovered():
            if not _equip_pond_rod(runtime, adapter, f_vision, detector, counters.rod):
                return ("rod_equip_failed", frame)
            patrol.restore_pitch_quick(runtime, adapter)
            _reset_patrol_after_overlay(patrol, state)
            skip_zones.clear()
            return ("continue", frame)
        case NetworkOk():
            pass
        case _ as unreachable:
            assert_never(unreachable)
    if callable(getattr(runtime, "diagnostic", None)):
        runtime.diagnostic("inland_hidden_hud_stuck", "主界面工具栏持续被未知界面遮挡")
    recovered = recover_unknown_fishing_overlay(
        runtime,
        frame,
        is_blocked=lambda img: (
            not is_cast_line_active(f_vision, img)
            and (
                not is_idle_hud(f_vision, img)
                or (include_blurred_occlusion and _is_blurred_rod_occluded(f_vision, img))
            )
        ),
    )
    if runtime.stopped:
        counters.stop_reason = "手动停止"
        return ("stopped", frame)
    if not recovered:
        counters.stop_reason = "页面被阻挡,无法继续运行"
        counters.telemetry_stop_reason = "overlay_blocked"
        runtime.log(counters.stop_reason)
        return ("overlay_blocked", frame)
    patrol.restore_pitch_quick(runtime, adapter)
    _reset_patrol_after_overlay(patrol, state)
    runtime.log("界面已恢复，继续鱼塘巡逻。", detail=True)
    after_rec = runtime.capture()
    return ("continue", after_rec if after_rec is not None else frame)


def _clear_startup_blocking_popup(
    runtime: Runtime,
    f_vision: FishingVision,
    *,
    allow_blurred_rod_hint: bool = False,
) -> bool:
    """Clear incoming calls, stuck map, or daily card/guide popups before startup scan or rod-equip retry."""
    if runtime.stopped or not callable(getattr(runtime, "capture", None)):
        return False
    init_frame = runtime.capture()
    if init_frame is None:
        return False
    cleared_any = False

    call_xy = detect_incoming_call_popup(init_frame)
    if call_xy is not None and not runtime.stopped:
        runtime.log("寻线前检测到友邻来电，挂断后重新获取游戏画面。")
        runtime.click(call_xy[0], call_xy[1], post_delay=0.45, hold_alt=True)
        if runtime.stopped:
            return True
        cleared_any = True
        nxt = runtime.capture()
        if nxt is not None:
            init_frame = nxt

    if not runtime.stopped and _dismiss_stuck_map_overlay(runtime, init_frame):
        if runtime.stopped:
            return True
        cleared_any = True
        nxt = runtime.capture()
        if nxt is not None:
            init_frame = nxt

    hud_checkable = bool(getattr(f_vision, "tool_tab_ready", False)) or bool(
        getattr(f_vision, "rod_action_ready", False)
    )
    blurred_hint = allow_blurred_rod_hint and _is_blurred_rod_occluded(f_vision, init_frame)
    if (
        has_fishing_blocking_popup_cue(init_frame)
        or (hud_checkable and not is_idle_hud(f_vision, init_frame))
        or blurred_hint
    ):
        cleared, refreshed = dismiss_fishing_blocking_popup(
            runtime, init_frame, defer_monthly_card_with_skip=True
        )
        latest = refreshed if refreshed is not None else init_frame
        if runtime.stopped:
            return True
        if cleared:
            return True
        still_blocked = hud_checkable and (
            not is_idle_hud(f_vision, latest)
            or (allow_blurred_rod_hint and _is_blurred_rod_occluded(f_vision, latest))
        )
        if still_blocked and not is_cast_line_active(f_vision, latest):
            recovered = recover_unknown_fishing_overlay(
                runtime,
                latest,
                is_blocked=lambda img: (
                    not is_cast_line_active(f_vision, img)
                    and (
                        not is_idle_hud(f_vision, img)
                        or (allow_blurred_rod_hint and _is_blurred_rod_occluded(f_vision, img))
                    )
                ),
            )
            if recovered:
                return True
    return cleared_any


_BAG_FULL = ("背包已满", "背包空间不足", "背包已經滿", "背包已滿", "bag is full", "inventory is full", "backpack is full")


def _quiet_toast_region(region: Frame) -> bool:
    # A single vertical road stripe has edges too. Even a short label has many
    # horizontal contrast changes on the same row, regardless of text colour.
    delta = cv2.absdiff(region[:, 2:], region[:, :-2])
    flat = cv2.inRange(delta, np.zeros(3, np.uint8), np.full(3, 16, np.uint8))
    return bool(np.count_nonzero(flat, axis=1).min() > flat.shape[1] - 10)


def _pond_stop_cue(
    runtime: Runtime, frame: Frame, *, crop: bool, state: _PatrolPopupState | None = None,
) -> str | None:
    def reason(text: str) -> str | None:
        normalized = text.casefold()
        if any(word in normalized for word in _BAG_FULL):
            return "背包已满"
        if any(word.casefold() in normalized for word in MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS):
            return "联机生机值已耗尽"
        return None

    # Only the presence of the text matters. Send the same pixels over IPC, not the whole frame.
    # Ultrawide OCR must still expand the original image before applying its anchored ROI.
    if crop and frame.shape[:2] == (720, 1280) and getattr(runtime, "capture_horizontal_scale", None) == 1.0:
        x, y, w, h = CENTER_TOAST_ROI
        region = frame[y:y + h, x:x + w].copy()
        now = task_time.monotonic()
        if (state is not None and state.empty_toast is not None and 0 <= now - state.toast_checked_at < 0.25
                and (np.array_equal(state.empty_toast, region) or _quiet_toast_region(region))):
            count("pond.stop_ocr_skipped")
            return None
        with measure("pond.stop_ocr"):
            hits = runtime.ocr(roi=(0, 0, w, h), frame=region)
        message = next((msg for hit in hits if (msg := reason(hit.text))), None)
        if state is not None:
            # Only walking ticks pass a state. Never cache partial stop words,
            # and never extend the refresh deadline on a cache hit.
            words = _BAG_FULL + MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS
            fragments = [hit.text.strip().casefold() for hit in hits if hit.text.strip()]
            noise = sum(map(len, fragments)) <= 3 and not any(
                part in word for part in fragments for word in words
            )
            state.empty_toast = region if noise and not message else None
            state.toast_checked_at = now
            count("pond.stop_ocr_walk")
            if hits and noise:
                count("pond.stop_ocr_noise")
        if message:
            count("pond.stop_ocr_matched")
        return message
    hit = runtime.find_text(
        MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS + _BAG_FULL, roi=CENTER_TOAST_ROI, frame=frame, ignore_case=True,
    )
    return reason(hit.text) if hit is not None else None


def _check_pond_limit(
    runtime: Runtime, frame: Frame, counters: _SessionCounters, *, crop: bool, state: _PatrolPopupState | None = None,
) -> bool:
    reason = _pond_stop_cue(runtime, frame, crop=crop, state=state)
    if not reason:
        return False
    counters.stop_reason = reason
    runtime.log(f"检测到「{reason}」提示，鱼塘自动钓鱼安全停止。")
    return True


@timed_fn("guard")
@measure("pond.guard")
def _guard_patrol_frame(
    runtime: Runtime,
    adapter: ForegroundInput,
    patrol: _ContinuousLinePatrol,
    frame: Frame,
    *,
    f_vision: FishingVision,
    fd_vision: FoodVision,
    detector: DialogueDetector,
    net_guard: NetworkReconnectGuard,
    counters: _SessionCounters,
    skip_zones: list[SkipZone],
    auto_eat: bool,
    popup_state: _PatrolPopupState | None = None,
) -> tuple[
    Literal["ok", "continue", "stop", "stopped", "rod_equip_failed", "network_disconnected", "overlay_blocked"],
    Frame,
]:
    """Handle network reconnect, dialogue/popups, vitality limit, and stamina checks on one patrol frame."""
    state = popup_state if popup_state is not None else _PatrolPopupState()
    generation = getattr(adapter, "generation", 0)

    net_res = check_network_guard(net_guard, runtime, frame, f_vision, adapter)
    match net_res:
        case NetworkOk():
            pass
        case NetworkRecovered():
            patrol.stop_walk(adapter)
            if not _equip_pond_rod(runtime, adapter, f_vision, detector, counters.rod):
                return ("rod_equip_failed", frame)
            patrol.restore_pitch_quick(runtime, adapter)
            _reset_patrol_after_overlay(patrol, state)
            skip_zones.clear()
            return ("continue", frame)
        case NetworkFatal(message=msg):
            counters.stop_reason = msg
            counters.telemetry_stop_reason = "network_disconnected"
            return ("network_disconnected", frame)
        case NetworkStopped():
            counters.stop_reason = "手动停止"
            return ("stopped", frame)
        case _ as unreachable:
            assert_never(unreachable)

    now = task_time.monotonic()
    # Both network checks and the active clock can wait through a focus change.
    if getattr(adapter, "generation", 0) != generation:
        return ("continue", frame)
    hud_checkable = f_vision.tool_tab_ready or f_vision.rod_action_ready
    d_hit = detector.detect(frame)
    awaiting_catch = counters.rod.pending is not None and f_vision.rod_action_ready
    if awaiting_catch and (d_hit is not None or score_catch_toast_frame(frame) > 0):
        raise PondFault("settle", "检测到上一竿迟到的结算或对话，先确认渔获。")
    if d_hit is not None:
        patrol.stop_walk(adapter)
        adapter.release()
        if d_hit.kind == "choice" and dismiss_overeat_confirm(runtime, frame):
            _reset_patrol_after_overlay(patrol, state)
            refreshed = runtime.capture()
            return ("continue", refreshed if refreshed is not None else frame)
        if d_hit.kind == "choice":
            counters.stop_reason = "检测到需要人工确认的对话，未进行操作"
            return ("overlay_blocked", frame)
        state.consecutive_skip_ticks += 1
        if state.consecutive_skip_ticks > 12:
            counters.stop_reason = "对话持续遮挡，无法安全确认操作"
            return ("overlay_blocked", frame)
        if state.consecutive_skip_ticks >= 3 and state.consecutive_skip_ticks % 3 == 0:
            # Throttled every 3rd skip tick: if repeated skip keys didn't clear the overlay
            # (e.g. warm-colored monthly/season card modal falsely matching DialogueDetector),
            # attempt full blocking-popup dismissal instead of looping the skip key forever.
            cleared_d, after_d = dismiss_fishing_blocking_popup(
                runtime, frame, defer_monthly_card_with_skip=True
            )
            after_frame = after_d if after_d is not None else frame
            if runtime.stopped:
                counters.stop_reason = "手动停止"
                return ("stopped", after_frame)
            if cleared_d:
                _reset_patrol_after_overlay(patrol, state)
                patrol.restore_pitch_quick(runtime, adapter)
                return ("continue", after_frame)
            if (
                state.consecutive_skip_ticks >= 6
                and state.consecutive_skip_ticks % 6 == 0
                and hud_checkable
                and (
                    not is_idle_hud(f_vision, after_frame)
                    or _is_blurred_rod_occluded(f_vision, after_frame)
                )
                and not is_cast_line_active(f_vision, after_frame)
            ):
                if state.dialogue_recovery_failures >= 1:
                    # 2nd consecutive full-screen recovery failure (12 skip ticks with HUD still
                    # blocked): run force-OCR network check + final recovery and converge to
                    # `overlay_blocked` so unrecoverable risky modals never loop `skip` forever.
                    return _recover_stuck_hidden_hud(
                        runtime,
                        adapter,
                        patrol,
                        after_frame,
                        f_vision=f_vision,
                        net_guard=net_guard,
                        counters=counters,
                        skip_zones=skip_zones,
                        state=state,
                        detector=detector, include_blurred_occlusion=True,
                    )
                recovered_d = recover_unknown_fishing_overlay(
                    runtime,
                    after_frame,
                    is_blocked=lambda img: (
                        not is_cast_line_active(f_vision, img)
                        and (
                            not is_idle_hud(f_vision, img)
                            or _is_blurred_rod_occluded(f_vision, img)
                        )
                    ),
                )
                if runtime.stopped:
                    counters.stop_reason = "手动停止"
                    return ("stopped", after_frame)
                if recovered_d:
                    _reset_patrol_after_overlay(patrol, state)
                    patrol.restore_pitch_quick(runtime, adapter)
                    runtime.log("界面已恢复，继续鱼塘巡逻。", detail=True)
                    refreshed = runtime.capture()
                    return ("continue", refreshed if refreshed is not None else after_frame)
                state.dialogue_recovery_failures += 1
        if state.consecutive_skip_ticks <= 2 and d_hit.kind in ("typing", "waiting", "teardrop"):
            action = pond_dialogue_action(runtime, detector.detect, initial_frame=frame)
            if runtime.stopped:
                return ("stopped", frame)
            if getattr(adapter, "generation", 0) != generation or action == "closed":
                return ("continue", frame)
            if action == "blocked":
                counters.stop_reason = "检测到需要人工确认的对话，未进行操作"
                return ("overlay_blocked", frame)
            runtime.press_key("skip", post_delay=0.45)
        else:
            runtime.sleep(0.25)
        refreshed = runtime.capture()
        return ("continue", refreshed if refreshed is not None else frame)
    state.consecutive_skip_ticks = 0
    state.dialogue_recovery_failures = 0

    # Auto-dismiss top-right incoming friend-call capsule (1.5s throttled, <0.1ms OpenCV).
    if (now - state.last_incoming_call_check_at) >= 1.5:
        state.last_incoming_call_check_at = now
        call_xy = detect_incoming_call_popup(frame)
        if call_xy is not None:
            patrol.stop_walk(adapter)
            patrol.sync_sprint(runtime, adapter, frame, now, want=False)
            runtime.log("检测到右上角「友邻来电」弹窗，自动按住 Alt 点击挂断恢复巡逻。")
            runtime.click(call_xy[0], call_xy[1], post_delay=0.45, hold_alt=True)
            if runtime.stopped:
                counters.stop_reason = "手动停止"
                return ("stopped", frame)
            patrol.restore_pitch_quick(runtime, adapter)
            _reset_patrol_after_overlay(patrol, state)
            refreshed = runtime.capture()
            return ("continue", refreshed if refreshed is not None else frame)

    # Guard against blocking popups (06:00 monthly/season card, stacked guide, reward, friend
    # summary, overeat confirm) or lingering cast line BEFORE checking hunger HUD / white line.
    popup_hint = has_fishing_blocking_popup_cue(frame)
    if popup_hint and now < state.next_social_popup_check_at:
        # Throttle the expensive dismissal, not the visual interlock.
        patrol.stop_walk(adapter)
        adapter.release()
        runtime.sleep(0.15)
        return ("continue", frame)
    if patrol.performance.enabled and f_vision.tool_tab_ready and f_vision.rod_action_ready:
        # Both the blur guard and idle predicate inspect these same HUD regions.
        tab = f_vision.is_tool_visible(frame)
        equipped = f_vision.is_fishing_rod_equipped(frame)
        blurred = tab and not equipped
        idle = tab or equipped
    else:
        blurred = _is_blurred_rod_occluded(f_vision, frame)
        idle = not hud_checkable or is_idle_hud(f_vision, frame)
    if blurred:
        state.blurred_rod_occluded_streak += 1
    else:
        state.blurred_rod_occluded_streak = 0
    blurred_modal_hint = state.blurred_rod_occluded_streak >= 4

    if blurred and not blurred_modal_hint and not popup_hint:
        patrol.stop_walk(adapter)
        adapter.release()
        runtime.sleep(0.15)
        return ("continue", frame)
    if not idle or popup_hint or blurred_modal_hint:
        # Stop held movement without toggling sprint over an unidentified dialog.
        line_active = f_vision.rod_action_ready and is_cast_line_active(f_vision, frame)
        patrol.stop_walk(adapter)
        adapter.release()
        runtime.sleep(0.22)
        if runtime.stopped:
            counters.stop_reason = "手动停止"
            return ("stopped", frame)
        rechk = runtime.capture()
        if rechk is None:
            raise PondFault("capture", "复核工具栏时截图为空。")
        if _dismiss_stuck_map_overlay(runtime, rechk):
            _reset_patrol_after_overlay(patrol, state)
            return ("continue", rechk)
        if not line_active and not awaiting_catch and detector.detect(rechk) is not None:
            return ("continue", rechk)
        rechk_popup = has_fishing_blocking_popup_cue(rechk)
        # A hidden Tab alone is not proof of a late cast. Confirm the shifted
        # rod on a fresh frame before each click, and never click over a popup.
        if (line_active or awaiting_catch) and not rechk_popup:
            if is_idle_hud(f_vision, rechk) and f_vision.is_fishing_rod_active(rechk):
                # Do not authorize any input on a single conflicting transition frame.
                return ("continue", rechk)
            state.hidden_hud_miss_streak = 0
            recovery = counters.rod.recovery
            recovery.begin(runtime, "retract", "巡逻前未确认鱼竿空闲，重新核验。")
            if recovery.expired(task_time.monotonic()):
                raise PondFault("retract", "反复收竿，恢复预算已耗尽。")
            recovery.event(runtime, counters.rod, 1, Action.VERIFY)
            latest = counters.rod.confirm(
                runtime, adapter, f_vision, detector, rechk, capture=lambda: _patrol_capture(runtime),
                red_roi=COAST_RED_LINE_ROI, deadline=recovery.deadline, allow_pull=not recovery.locating,
            )
            if counters.diagnostics is not None:
                counters.diagnostics["retract_recoveries"] += counters.rod.attempts
            if runtime.stopped:
                counters.stop_reason = "手动停止"
                return ("stopped", rechk)
            if counters.rod.finished():
                return ("continue", rechk)
            if latest is None:
                raise PondFault("retract", f"收竿后仍未确认空闲（{counters.rod.screen}）。")
            counters.rod.pending = None
            recovery.locating = True
            recovery.event(runtime, counters.rod, 2, Action.LOCATE)
            _reset_patrol_after_overlay(patrol, state)
            return ("continue", latest)

        if (hud_checkable and not is_idle_hud(f_vision, rechk)) or rechk_popup or blurred_modal_hint:
            cleared, refreshed = dismiss_fishing_blocking_popup(
                runtime, rechk, defer_monthly_card_with_skip=True
            )
            if refreshed is not None:
                rechk = refreshed
            if runtime.stopped:
                counters.stop_reason = "手动停止"
                return ("stopped", rechk)
            if cleared:
                patrol.restore_pitch_quick(runtime, adapter)
                _reset_patrol_after_overlay(patrol, state)
                return ("continue", rechk)
            if popup_hint or rechk_popup:
                state.next_social_popup_check_at = task_time.monotonic() + 5.0

            if not hud_checkable or is_idle_hud(f_vision, rechk):
                # Translucent/blurred modal (e.g. stacked Skip guide over monthly/season card)
                # where Tab stays visible while the rod icon disappears: try bounded full-screen
                # recovery without false-aborting if the player simply unequipped the rod.
                if (
                    hud_checkable
                    and blurred_modal_hint
                    and _is_blurred_rod_occluded(f_vision, rechk)
                    and now >= state.next_blurred_recovery_at
                ):
                    recovered_blur = recover_unknown_fishing_overlay(
                        runtime,
                        rechk,
                        is_blocked=lambda img: (
                            not is_cast_line_active(f_vision, img)
                            and (
                                not is_idle_hud(f_vision, img)
                                or _is_blurred_rod_occluded(f_vision, img)
                            )
                        ),
                    )
                    if runtime.stopped:
                        counters.stop_reason = "手动停止"
                        return ("stopped", rechk)
                    if recovered_blur:
                        patrol.restore_pitch_quick(runtime, adapter)
                        _reset_patrol_after_overlay(patrol, state)
                        runtime.log("界面已恢复，继续鱼塘巡逻。", detail=True)
                        after_rec = runtime.capture()
                        return ("continue", after_rec if after_rec is not None else rechk)
                    state.next_blurred_recovery_at = task_time.monotonic() + 8.0
                if _is_blurred_rod_occluded(f_vision, rechk) or has_fishing_blocking_popup_cue(rechk):
                    if state.blurred_rod_occluded_streak >= 12:
                        counters.stop_reason = "无法确认被遮挡的鱼竿和游戏界面"
                        return ("overlay_blocked", rechk)
                    return ("continue", rechk)
                state.hidden_hud_miss_streak = 0
                state.hidden_hud_diag_logged = False
                state.blurred_rod_occluded_streak = 0
                counters.hud_recheck_false_stops += 1
                frame = rechk
            elif not f_vision.rod_action_ready or not is_cast_line_active(f_vision, rechk):
                state.hidden_hud_miss_streak += 1
                if state.hidden_hud_miss_streak == 12 and not state.hidden_hud_diag_logged:
                    return _recover_stuck_hidden_hud(
                        runtime,
                        adapter,
                        patrol,
                        rechk,
                        f_vision=f_vision,
                        net_guard=net_guard,
                        counters=counters,
                        skip_zones=skip_zones,
                        state=state, detector=detector,
                    )
                runtime.sleep(0.25)
                return ("continue", rechk)
            else:
                state.hidden_hud_miss_streak = 0
                # First sighting of an active line: confirm it on the next pass.
                return ("continue", rechk)
        else:
            state.hidden_hud_miss_streak = 0
            state.hidden_hud_diag_logged = False
            state.blurred_rod_occluded_streak = 0
            counters.hud_recheck_false_stops += 1
            frame = rechk
    else:
        state.hidden_hud_miss_streak = 0
        state.hidden_hud_diag_logged = False

    if awaiting_catch and is_idle_hud(f_vision, frame):
        counters.rod.pending = None
    # Only a normal walking tick can skip OCR. Force a fresh check after a
    # catch, input interruption, popup, or any change in the capture mapping.
    generation = getattr(adapter, "generation", 0)
    walking = (patrol.walking and not awaiting_catch and generation == state.toast_generation
               and frame.shape == (720, 1280, 3) and getattr(runtime, "capture_horizontal_scale", None) == 1.0)
    if not walking:
        state.empty_toast = None
    state.toast_generation = generation
    if _check_pond_limit(runtime, frame, counters, crop=patrol.performance.enabled, state=state if walking else None):
        return ("stop", frame)

    # 与海岸巡逻一致，忽略进食动画尾部短暂重现的 0；抛竿时的体力不足提示仍正常处理。
    if task_time.monotonic() < counters.post_eat_grace_until:
        return ("ok", frame)
    stam = ensure_stamina(
        runtime,
        adapter,
        fd_vision,
        frame,
        auto_eat=auto_eat,
        mode=_INLAND_MODE_CONFIG,
        fishing_vision=f_vision,
        dialogue_detector=detector,
    )
    if isinstance(stam, StaminaExhausted):
        patrol.stop_walk(adapter)
        if runtime.stopped:
            counters.stop_reason = "手动停止"
            return ("stopped", stam.frame)
        counters.stop_reason = "体力耗尽"
        return ("stop", frame)
    # 即使未消耗食物（例如取消过饱确认），ensure_stamina 也已释放前进键。
    if stam.released or stam.eats_added > 0:
        patrol.stop_walk(adapter, already_released=stam.released)
        patrol.straight_ticks = 0
        counters.post_eat_grace_until = task_time.monotonic() + 5.0
    counters.eats += stam.eats_added
    return ("ok", stam.frame)


def _next_school_target(
    runtime: Runtime,
    anchor: FishShadow,
    *,
    detect_fish: FishDetectorFn,
    segment_frame: Callable[[Frame], InlandSegResult | None],
    target_quality: str,
    skip_zones: list[SkipZone],
    require_water: bool,
    allow_approach: bool = False,
) -> tuple[FishShadow, Frame] | None:
    """Confirm the whole shortlist together so a vanished first choice cannot hide its neighbours."""
    candidates: list[FishShadow] = []
    last_frame_at = None
    for delay in (0.0, FISH_CONFIRM_SETTLE_S, FISH_RECHECK_S):
        if delay:
            runtime.sleep(_recheck_wait(delay, last_frame_at))
        if runtime.stopped:
            break
        frame = runtime.capture()
        last_frame_at = task_time.monotonic()
        if frame is None:
            continue
        # Paired inference also populates this frame's water cache.
        detected = detect_fish(frame)
        water = _water_mask(segment_frame(frame))
        if water is None and require_water:
            continue
        require_water = require_water or water is not None
        fishes = filter_castable_inland_fishes(
            detected, target_quality=target_quality, skip_zones=skip_zones, now=task_time.monotonic(),
        )
        same_bank = [f for f in fishes if _same_school_bank(anchor, f, water)]
        ready, nearby = _split_inland_targets(same_bank, water, allow_approach)
        # Prefer fish already in range; a bank step still needs a second sighting.
        shortlist = ready + nearby
        for fish in shortlist:
            if any(
                similar_inland_fish(prev, fish) and math.hypot(prev.cx - fish.cx, prev.cy - fish.cy) <= SCHOOL_MATCH_PX
                for prev in candidates
            ):
                return fish, frame
        candidates.extend(shortlist)
        if delay and not candidates:
            break  # A single remaining frame cannot establish a new target.
    return None


@timed_fn("school")
def _run_confirmed_school_session(
    runtime: Runtime,
    adapter: ForegroundInput,
    patrol: _ContinuousLinePatrol,
    *,
    initial_target: FishShadow,
    initial_frame: Frame,
    water_mask: Frame | None,
    approach_shore: bool,
    segment_frame: Callable[[Frame], InlandSegResult | None],
    plan_frame: Callable[[Frame], LineContour2DPlan],
    detect_fish: TrackingFishDetector,
    scan_bank: BankScanFn,
    scan_escape: PondScanFn,
    c_vision: CoastalVision,
    f_vision: FishingVision,
    detector: DialogueDetector,
    fd_vision: FoodVision,
    adaptive_tracker: CoastalAdaptiveTracker,
    stop_ctrl: FishingStopController,
    net_guard: NetworkReconnectGuard,
    tracker: FishingSessionTracker,
    harvest_counts: Counter[str],
    counters: _SessionCounters,
    popup_state: _PatrolPopupState,
    skip_zones: list[SkipZone],
    target_quality: str,
    verify_fish_before_release: bool,
    predictive_lead: bool,
    direct_first_move: bool = False,
    bite_timeout: float,
    reel_timeout: float,
    auto_eat: bool,
    record_harvest: bool,
    screenshot_dir: Path | None = None,
    mask_screenshot_uid: bool = True,
    footprints_vision: CollectionAssistVision | None,
    footprints_state: HudFootprintsClaimState,
    sampler: CoastalSampleCollector | None = None,
    cast_strategy_key: str = "",
    flick_profile: _PondFlickProfile | None = None,
) -> tuple[Literal["continue", "stop", "stopped", "network_disconnected", "rod_equip_failed", "overlay_blocked"], float]:
    """Share one bounded shore approach and return across the entire school."""
    retrying_range = counters.range_retry is not None
    counters.range_retry = None
    retry_target: FishShadow | None = None
    cur_target, cur_frame = initial_target, initial_frame
    generation = adapter.generation
    approach_res: _ShoreApproachResult | None = None
    facing: tuple[str, ...] = ()
    next_skip_until = 0.0

    ready = _ready_from_here(cur_target, water_mask)
    if not ready and not (approach_shore and _can_approach_inland(cur_target, water_mask)):
        until = task_time.monotonic() + 1.2
        skip_zones.append(FishCooldown.from_fish(cur_target, until, detect_fish(cur_frame)))
        return ("continue", until)
    # The first long flick depends on the avatar's facing, not just cast range.
    direct = (
        approach_shore and ready and not direct_first_move and not retrying_range
        and _has_direct_cast_margin(cur_target, water_mask)
    )
    if direct:
        if counters.diagnostics is not None:
            counters.diagnostics["direct_ready"] += 1
        runtime.log("近岸鱼影可达，原地直抛。", detail=True)
    need_approach = approach_shore and water_mask is not None and not direct
    anchor = initial_target
    idle_ready = make_idle_hud_ready_fn(f_vision)
    chained = failures = 0
    safe_to_move = make_pre_eat_ready_fn(f_vision, dialogue_detector=detector)

    def can_act(img: Frame) -> bool:
        if runtime.stopped or stop_ctrl.timed_stop() is not None or adapter.generation != generation:
            return False
        return (safe_to_move is None or safe_to_move(img)) and not _is_blurred_rod_occluded(f_vision, img)

    def can_step(img: Frame) -> bool:
        if wall_time.perf_counter() - patrol.performance.target_scan_at > FISH_CONFIRM_SETTLE_S:
            fresh = _patrol_capture(runtime)
            return fresh is not None and can_act(fresh)
        return can_act(img)

    while not runtime.stopped:
        if adapter.generation != generation:
            return ("continue", next_skip_until)
        if stop_ctrl.timed_stop() is not None:
            break
        if need_approach:
            need_approach = False
            before_approach = detect_fish(cur_frame)
            step = _approach_shore_airwall(
                runtime, adapter, cur_target, cur_frame,
                detect_fish=detect_fish, plan_line_fn=plan_frame, target_quality=target_quality,
                skip_zones=skip_zones, water_mask=water_mask, segment_frame=segment_frame, scan_bank=scan_bank,
                face_fish=direct_first_move, turn_only=approach_res is not None,
                skip_safe_trim=patrol.performance.responsive, can_move=can_step,
                on_departure=patrol.guide.return_to_line if patrol.guide and approach_res is None else None,
            )
            if runtime.stopped:
                counters.stop_reason = "手动停止"
                return ("stopped", next_skip_until)
            if step.missing_bank:
                # The land-barrier test tolerates a few pixels of shore jitter, but
                # a missing exact ray must not keep reselecting this same shadow.
                next_skip_until = task_time.monotonic() + 1.2
                skip_zones.append(FishCooldown.from_fish(cur_target, next_skip_until, before_approach))
                break
            if step.target is None and not step.keys:
                counters.progress.veto()
                if step.moved_pulses or adapter.generation != generation or (patrol.guide and patrol.guide.approach):
                    # Re-localise on guarded frames; never reverse a stale movement here.
                    counters.progress.failed_targets = MAX_CONSECUTIVE_SCHOOL_FAILURES
                    if patrol.guide and adapter.generation == generation:
                        patrol.guide.begin(task_time.monotonic(), "return")
                return ("continue", next_skip_until)
            if counters.diagnostics is not None:
                counters.diagnostics["shore_checks"] += 1
                counters.diagnostics["shore_pulses"] += int(bool(step.keys)) + int(step.trim_s > 0)
                counters.diagnostics["shore_lost"] += int(step.target is None)
            facing = step.keys
            if approach_res is None:
                approach_res = step
            elif not step.keys:
                return ("continue", next_skip_until)  # Lost input focus: no reverse movement.
            else:
                # A change of bearing consumes the unused second pulse. Return
                # along the original approach, not opposite the final facing tap.
                approach_res = replace(
                    approach_res, trim_s=step.first_s, moved_pulses=approach_res.moved_pulses + step.moved_pulses,
                    cum_dx=approach_res.cum_dx + step.cum_dx, cum_dy=approach_res.cum_dy + step.cum_dy,
                    stationary_turn=approach_res.stationary_turn and step.stationary_turn,
                )
            if step.target is None:
                until = task_time.monotonic() + 1.2
                failed = FishCooldown.from_fish(cur_target, until, before_approach)
                failed.cx += step.cum_dx
                failed.cy += step.cum_dy
                skip_zones.append(failed)
                _return_to_white_line(
                    runtime, adapter, approach_res, plan_line_fn=plan_frame, guide=patrol.guide,
                    skip_zones=skip_zones, diagnostics=counters.diagnostics, can_move=can_act,
                )
                return ("continue", until)
            cur_target, cur_frame = step.target, step.frame
            if idle_ready is not None and not idle_ready(cur_frame):
                return ("continue", next_skip_until)
            anchor = cur_target

        if direct_first_move and facing and approach_res is not None and not _facing_matches(facing, cur_target):
            water_mask = _water_mask(segment_frame(cur_frame))
            if approach_res.trim_s or water_mask is None:
                # Don't start the same two-step approach again on the next patrol frame.
                next_skip_until = task_time.monotonic() + 1.2
                break
            need_approach = True
            continue

        outcome = _fish_confirmed_target(
            runtime,
            adapter,
            c_vision,
            f_vision,
            detector,
            fd_vision,
            adaptive_tracker,
            stop_ctrl,
            net_guard,
            tracker,
            harvest_counts,
            counters,
            skip_zones,
            target=cur_target,
            target_frame=cur_frame,
            can_act=can_act,
            require_water=water_mask is not None,
            detect_fish=detect_fish,
            segment_frame=segment_frame,
            scan_escape=scan_escape,
            target_quality=target_quality,
            verify_fish_before_release=verify_fish_before_release,
            predictive_lead=predictive_lead,
            direct_first_move=direct_first_move,
            bite_timeout=bite_timeout,
            reel_timeout=reel_timeout,
            auto_eat=auto_eat,
            record_harvest=record_harvest,
            screenshot_dir=screenshot_dir,
            mask_screenshot_uid=mask_screenshot_uid,
            footprints_vision=footprints_vision,
            footprints_state=footprints_state,
            sampler=sampler,
            cast_strategy_key=cast_strategy_key,
            recast_used=retrying_range,
            allow_shore_retry=direct,
            flick_facing=facing if direct_first_move else (),
            performance=patrol.performance,
        )
        direct = False
        retrying_range = False
        if outcome.status == "recheck" or outcome.cancel_reason == "input_interrupted":
            counters.progress.veto()
            return ("continue", next_skip_until)
        if outcome.status in ("stopped", "overlay_blocked"):
            return (outcome.status, next_skip_until)
        if outcome.status == "network_failed":
            return ("network_disconnected", next_skip_until)
        if outcome.status == "stop":
            return ("stop", next_skip_until)
        if adapter.generation != generation:
            return ("continue", next_skip_until)
        if outcome.status == "network_recovered":
            if not _equip_pond_rod(runtime, adapter, f_vision, detector, counters.rod):
                return ("rod_equip_failed", next_skip_until)
            skip_zones.clear()
            patrol.restore_pitch_quick(runtime, adapter)
            break
        if outcome.status == "caught" and flick_profile is not None:
            flick_profile.save_confirmed(adaptive_tracker, runtime)
        if counters.rod.recovery.locating and counters.rod.attempts >= 2:
            return ("continue", next_skip_until)
        if counters.rod.finished():
            break  # Normal goal: finish a verified return to the line, never start another cast.
        if outcome.status in ("caught", "miss") and f_vision.rod_action_ready:
            # Recover even on the last fish, before changing pitch or leaving the bank.
            after_reel = runtime.capture()
            if after_reel is None:
                raise PondFault("capture", "抛竿后未能复核游戏画面。")
            if _check_pond_limit(runtime, after_reel, counters, crop=patrol.performance.enabled):
                return ("stop", next_skip_until)
            if adapter.generation != generation:
                return ("continue", next_skip_until)
            if (not is_idle_hud(f_vision, after_reel) or has_fishing_blocking_popup_cue(after_reel)
                    or detector.detect(after_reel) is not None
                    or (counters.rod.pending and score_catch_toast_frame(after_reel) > 0)):
                guard, _ = _guard_patrol_frame(
                    runtime, adapter, patrol, after_reel, f_vision=f_vision, fd_vision=fd_vision,
                    detector=detector, net_guard=net_guard, counters=counters, skip_zones=skip_zones,
                    auto_eat=auto_eat, popup_state=popup_state,
                )
                if guard not in ("ok", "continue"):
                    return (guard, next_skip_until)
                if (runtime.stopped or counters.rod.finished() or counters.rod.attempts >= 2
                        or counters.rod.handled or (patrol.guide and patrol.guide.approach)):
                    return ("continue", next_skip_until)
                idle = runtime.capture()
                if idle is None or not can_act(idle):
                    return ("continue", next_skip_until)
        patrol.restore_pitch_quick(runtime, adapter)
        if counters.fish_retry_pending:
            break  # No new target until the guarded patrol has switched models.
        if counters.rod.recovery.started is not None:
            # Idle proves the rod is clear, not that the route is safe. Let the patrol
            # verify the line and close the recovery budget before the next cast.
            return ("continue", next_skip_until)
        if runtime.stopped or stop_ctrl.check(counters.catches) is not None or stop_ctrl.timed_stop() is not None:
            break
        if outcome.status == "retry_route":
            # Compare distances in the patrol view, not at the water's edge.
            retry_target = initial_target if not chained and not failures else cur_target
            break
        if outcome.deferred_cooldown is not None:
            pending = outcome.deferred_cooldown
            refreshed = _confirm_inland_fish(
                runtime, cur_target, detect_fish, target_quality=target_quality, skip_zones=skip_zones,
            )
            if refreshed is not None:
                fish, frame = refreshed
                water = _water_mask(segment_frame(frame))
                shore = _measure_shore_distance_px((fish.cx, fish.cy), water)
                if (
                    shore is not None and shore > SHORE_ALREADY_AT_EDGE_PX
                    and (idle_ready is None or idle_ready(frame))
                    and _same_school_bank(anchor, fish, water)
                    and (is_ready_to_cast_inland(fish, water_mask=water) or _can_approach_inland(fish, water))
                ):
                    cur_target, cur_frame, water_mask = fish, frame, water
                    retrying_range = True  # The bank and the route share one retry.
                    need_approach = True
                    continue
            skip_zones.append(pending)

        if outcome.status == "caught":
            chained += 1
            failures = 0
            # The old five-catch cap returned to patrol for HUD, vitality and stamina checks.
            # Keep those checks on long schools without making the character walk back.
            if chained % SCHOOL_GUARD_INTERVAL == 0:
                guard_frame = runtime.capture()
                if guard_frame is None:
                    break
                guard, _ = _guard_patrol_frame(
                    runtime, adapter, patrol, guard_frame, f_vision=f_vision, fd_vision=fd_vision,
                    detector=detector, net_guard=net_guard, counters=counters, skip_zones=skip_zones, auto_eat=auto_eat,
                    popup_state=popup_state,
                )
                if guard == "continue":
                    break
                if guard != "ok":
                    return (guard, next_skip_until)
        else:
            failures += 1
            reason = "out_of_range" if outcome.status == "approach" else outcome.cancel_reason
            delay = 1.0 if outcome.status == "miss" else inland_cancel_cooldown_s(reason)
            next_skip_until = task_time.monotonic() + delay
            counters.progress.failed_targets += 1
            if failures >= MAX_CONSECUTIVE_SCHOOL_FAILURES or counters.progress.needs_travel:
                break

        can_approach = approach_shore and approach_res is None
        next_confirmed = _next_school_target(
            runtime, anchor, detect_fish=detect_fish, segment_frame=segment_frame,
            target_quality=target_quality, skip_zones=skip_zones, require_water=water_mask is not None or failures > 0,
            allow_approach=can_approach and outcome.status == "caught",
        )
        if next_confirmed is None:
            break
        cur_target, cur_frame = next_confirmed
        if idle_ready is not None and not idle_ready(cur_frame):
            # A just-landed fish can leave a second line in the water. Return
            # to the patrol guard for a fresh rod check before any more input.
            return ("continue", next_skip_until)
        if can_approach:
            # A near first fish can be cast directly from the line. Its more
            # distant neighbour still gets the school's one bank approach.
            water_mask = _water_mask(segment_frame(cur_frame))
            if water_mask is not None:
                direct = _has_direct_cast_margin(cur_target, water_mask)
                need_approach = not direct and _can_approach_inland(cur_target, water_mask)

    if approach_res is not None and adapter.generation == generation:
        _return_to_white_line(
            runtime, adapter, approach_res, plan_line_fn=plan_frame, guide=patrol.guide,
            skip_zones=skip_zones, diagnostics=counters.diagnostics, can_move=can_act,
        )
    if (retry_target is not None and adapter.generation == generation and not runtime.stopped
            and stop_ctrl.timed_stop() is None):
        counters.range_retry = RouteRecast(retry_target, patrol.walk_seconds, task_time.monotonic())
        runtime.log("鱼塘抛竿越界，继续沿白线巡逻，靠近原鱼影后再试。", detail=True)
    return ("continue", next_skip_until)


def _resolve_inland_segmenter(
    req_model: str,
    *,
    inland_segmenter: InlandSegmenterAI | None,
    fish_detector_fn: FishDetectorFn | None,
    runtime: Runtime,
) -> tuple[InlandSegmenterAI | None, str, str]:
    """Resolve the active white-line segmenter, effective model tag, and backend name."""
    if inland_segmenter is not None:
        return (inland_segmenter, req_model, str(inland_segmenter.backend))
    if fish_detector_fn is not None:
        return (None, "cv", "cv")
    if req_model == "v4":
        try:
            seg = get_inland_segmenter("v4")
        except (OSError, OrtCtypesError, cv2.error) as exc:
            runtime.log(f"[鱼塘异常] v4 加载失败：{type(exc).__name__}。", detail=True)
            seg = None
        if seg is not None:
            return (seg, "v4", str(seg.backend))
        runtime.log("经典轻量白线模型（v4）不可用，已自动回退至默认 4 类模型（v6）。")
        fallback = get_inland_segmenter()
        if fallback is not None:
            return (fallback, "v4_fallback_v6", str(fallback.backend))
        return (None, "cv", "cv")
    seg = get_inland_segmenter()
    if seg is not None:
        return (seg, "v6", str(seg.backend))
    return (None, "cv", "cv")


def _format_inland_seg_label(active_line_model: str, seg: InlandSegmenterAI | None) -> str:
    if seg is None:
        return "纯白线视觉"
    if active_line_model == "v4":
        return f"AI 语义分割 v4 320×192 经典混合({seg.backend})"
    return f"AI 语义分割 v6 480×288({seg.backend})"


def _emit_inland_telemetry(
    counters: _SessionCounters,
    *,
    runtime: Runtime,
    patrol: _ContinuousLinePatrol,
    budget: TimeBudget | None,
    target_quality: str,
    cast_strategy_key: str,
    route_end_mode: str,
    enable_sprint: bool,
    line_model: str,
    seg_backend: str,
) -> None:
    from maapetit.agent.telemetry import record_task_metrics

    t_stop_reason = counters.telemetry_stop_reason or (
        "stopped" if runtime.stopped else ("user_goal" if counters.stop_reason else "completed")
    )
    extra: dict[str, object] = {}
    if budget is not None:
        seg_stats = budget.stats("segment")
        if int(seg_stats["count"]) > 0:
            extra["seg_ms_p50"] = round(float(seg_stats["p50_ms"]), 1)
            extra["seg_ms_p95"] = round(float(seg_stats["p95_ms"]), 1)
        patrol_s = round(budget.get("patrol"), 1)
        approach_s = round(budget.get("shore") + budget.get("return"), 1)
        aim_s = round(budget.get("aim"), 1)
        bite_s = round(budget.get("bite_wait") + budget.get("settle"), 1)
        eat_s = round(budget.get("eat"), 1)
        if patrol_s > 0.0:
            extra["patrol_s"] = patrol_s
        if approach_s > 0.0:
            extra["approach_s"] = approach_s
        if aim_s > 0.0:
            extra["aim_s"] = aim_s
        if bite_s > 0.0:
            extra["bite_s"] = bite_s
        if eat_s > 0.0:
            extra["eat_s"] = eat_s
    if counters.hud_recheck_false_stops > 0:
        extra["hud_recheck_false_stops"] = counters.hud_recheck_false_stops
    record_task_metrics(
        mode="inland_lake",
        casts=counters.casts,
        catches=counters.catches,
        gold_catches=counters.gold_catches,
        eats=counters.eats,
        grid_steps=patrol.grid_steps,
        aim_cancels=counters.aim_cancels,
        cancel_reasons=dict(counters.cancel_reasons),
        escaped=counters.escaped,
        misses=counters.misses,
        timeouts=counters.timeouts,
        target_quality=target_quality,
        cast_strategy=cast_strategy_key,
        route_end_mode=route_end_mode,
        enable_sprint=enable_sprint,
        line_model=line_model,
        seg_backend=seg_backend,
        stop_reason=t_stop_reason,
        **extra,
    )


def run_inland_lake_fishing(
    runtime: Runtime,
    adapter: ForegroundInput,
    params: dict[str, Any],
    *,
    context: Any = None,
    fishing_vision: FishingVision | None = None,
    coastal_vision: CoastalVision | None = None,
    food_vision: FoodVision | None = None,
    dialogue_detector: DialogueDetector | None = None,
    network_guard: NetworkReconnectGuard | None = None,
    observe_route: Callable[[Frame], LineRouteView] = observe_line_route,
    plan_line_fn: PlanLineFn = plan_white_line_contour_2d,
    fish_detector_fn: FishDetectorFn | None = None,
    inland_segmenter: InlandSegmenterAI | None = None,
    stats_tracker: FishingSessionTracker | None = None,
    maa_task_id: int | None = None,
) -> InlandLakeFishingResult:
    """Execute smooth 2D Pure Pursuit white-line inland-lake auto-fishing loop."""
    del observe_route  # retained in signature for backwards compatibility
    f_vision = (
        FishingVision(
            fullscreen=runtime.display_profile == DisplayProfile.FULLSCREEN,
            horizontal_scale_fn=lambda: runtime.capture_horizontal_scale,
        )
        if fishing_vision is None
        else fishing_vision
    )
    c_vision = CoastalVision() if coastal_vision is None else coastal_vision
    fd_vision = (
        FoodVision(horizontal_scale_fn=lambda: runtime.capture_horizontal_scale)
        if food_vision is None else food_vision
    )
    detector = (
        DialogueDetector(
            vertical_scale_fn=lambda: runtime.capture_vertical_scale,
            horizontal_scale_fn=lambda: runtime.capture_horizontal_scale,
        )
        if dialogue_detector is None
        else dialogue_detector
    )
    net_guard = (
        NetworkReconnectGuard.from_context(context, params=params)
        if network_guard is None and context is not None
        else (NetworkReconnectGuard() if network_guard is None else network_guard)
    )
    adaptive_tracker = CoastalAdaptiveTracker()

    try:
        stop_policy = parse_fishing_stop_policy(params, mode="inland_lake")
        _ = stop_policy.max_duration_seconds
    except NavigationError:
        raise
    except (ValueError, OverflowError, TypeError):
        runtime.log("鱼塘停止条件不是有效数值，未启动任务。")
        return InlandLakeFishingResult(False, 0, 0, 0, 0, "invalid_custom_stop")
    if stop_policy.is_invalid_custom:
        runtime.log("已启用自定义停止条件，但未设置有效的钓获条数或最长执行时长，鱼塘自动钓鱼安全停止。")
        return InlandLakeFishingResult(False, 0, 0, 0, 0, "invalid_custom_stop")
    if fishing_vision is None and getattr(f_vision, "rod_action_ready", None) is False:
        runtime.log("缺少鱼竿状态模板，无法安全复核收竿，未启动鱼塘自动钓鱼。")
        return InlandLakeFishingResult(False, 0, 0, 0, 0, "missing_rod_template")
    if not f_vision.bite_ready:
        runtime.log("缺少咬钩图标模板 resource/image/fishing/bite_icon.png，无法启动鱼塘自动钓鱼。")
        return InlandLakeFishingResult(False, 0, 0, 0, 0, "missing_bite_template")
    if not c_vision.reticle_ready:
        runtime.log("缺少抛竿落点指示器模板，无法启动鱼塘自动钓鱼。")
        return InlandLakeFishingResult(False, 0, 0, 0, 0, "missing_reticle_template")

    try:
        bite_timeout = float(params.get("bite_timeout", 20.0))
        reel_timeout = float(params.get("reel_timeout", 45.0))
        max_grid_steps = max(0, int(params.get("max_grid_steps", 0)))
        if not math.isfinite(bite_timeout) or not math.isfinite(reel_timeout):
            raise ValueError("nonfinite timeout")
    except NavigationError:
        raise
    except (ValueError, TypeError, OverflowError):
        runtime.log("鱼塘超时或最大步数配置无效，请检查任务设置。")
        return InlandLakeFishingResult(False, 0, 0, 0, 0, "invalid_config")
    bite_timeout = max(8.0, min(40.0, bite_timeout))
    reel_timeout = max(15.0, min(60.0, reel_timeout))
    req_line_model = normalize_inland_line_model(params.get("line_model"))
    try:
        inland_seg, active_line_model, seg_backend = _resolve_inland_segmenter(
            req_line_model, inland_segmenter=inland_segmenter, fish_detector_fn=fish_detector_fn, runtime=runtime,
        )
    except (OSError, OrtCtypesError, cv2.error) as exc:
        runtime.log(f"[鱼塘异常] 分割加载失败，准备尝试兼容模式：{type(exc).__name__}。")
        inland_seg, active_line_model, seg_backend = None, "cv", "cv"
    water_retry_pending = inland_seg is None and fish_detector_fn is None
    water_retried = False
    cpu_segmenter: InlandSegmenterAI | None = None
    use_default_plan = plan_line_fn is plan_white_line_contour_2d
    scan_counts: Counter[str] = Counter()
    diagnostics = scan_counts if os.environ.get("PI_MAAPETIT_DEV_MODE", "0").strip() == "1" else None

    cache = _ScanCache()

    def _segment_frame(img: Frame, *, refine: bool = True, crc: int | None = None) -> InlandSegResult | None:
        nonlocal water_retry_pending
        if inland_seg is None or water_retry_pending:
            return None
        if crc is None:
            crc = _frame_crc(img)
        if img is not cache.last_image or crc != cache.segment_crc or (refine and not cache.last_refined):
            with timed("segment"):
                try:
                    cache.last_seg = inland_seg.segment(img) if refine else inland_seg.segment(
                        img, refine_white_line_cv=False, water_only=True,
                    )
                except (OSError, OrtCtypesError, cv2.error) as exc:
                    cache.last_seg = None
                    runtime.log(f"[鱼塘异常] 水面推理失败：{type(exc).__name__}。", detail=True)
                if cache.last_seg is None:
                    # The paired fish worker or an in-flight cast can still own this frame.
                    # Defer all model changes until the next guarded idle boundary.
                    cache.clear()
                    water_retry_pending = True
                    return None
            if diagnostics is not None:
                diagnostics["segment_calls"] += 1
            cache.last_image, cache.segment_crc, cache.last_refined = img, crc, refine
        return cache.last_seg

    def _segment_water_only(img: Frame) -> InlandSegResult | None:
        return _segment_frame(img, refine=False)

    patrol_ref: list[_ContinuousLinePatrol] = []

    def _plan_frame(img: Frame, seg_res: InlandSegResult | None = None) -> LineContour2DPlan:
        if not use_default_plan:
            return plan_line_fn(img)
        sr = _segment_frame(img) if seg_res is None else seg_res
        pref = patrol_ref[0].pivot_lock_sign if patrol_ref else 0
        if not pref and patrol_ref and (guide := patrol_ref[0].guide) and guide.phase != Phase.FISH:
            pref = guide.preferred_side(task_time.monotonic())
        tracking = bool(patrol_ref and patrol_ref[0].walking and patrol_ref[0].straight_ticks)
        return _plan_pond_line(
            img, sr, pref, tracking_straight=tracking, fuse_cv_white_line=active_line_model == "v4",
        )

    cpu_detector: FishDetectorAI | None = None
    try:
        fish_ai = get_fish_detector() if fish_detector_fn is None else None
    except (OSError, OrtCtypesError, cv2.error):
        try:
            cpu_detector = FishDetectorAI(prefer_ort=False)
            fish_ai = cpu_detector if cpu_detector.ready else None
        except (OSError, cv2.error):
            fish_ai = None
    if fish_detector_fn is None and fish_ai is None:
        runtime.log("缺少鱼影识别 ONNX 模型 resource/model/fish/fish_det.onnx，无法启动鱼塘自动钓鱼。")
        return InlandLakeFishingResult(False, 0, 0, 0, 0, "missing_fish_model")

    fast = os.environ.get("MAAPETIT_POND_PERFORMANCE", "1").strip().lower() not in ("0", "off", "false", "no")
    inference = PondInference(fish_ai if fast and inland_seg is not None else None)
    performance = _PondPerformance(enabled=fast, inference=inference)

    @timed_fn("detect")
    @measure("pond.scan")
    def _scan_frame(
        img: Frame, *, refine: bool, tracked: Sequence[FishShadow] = (), for_escape: bool = False,
        crc: int | None = None,
    ) -> tuple[InlandSegResult | None, list[FishShadow]]:
        # Share a fingerprint only inside this synchronous scan. A later capture can mutate img.
        nonlocal inference
        started = wall_time.perf_counter() if refine else None
        seg, prediction = inference.scan(img, lambda frame: _segment_frame(frame, refine=refine, crc=crc))
        if inland_seg is None and performance.inference is not None:
            inference.close()
            inference = PondInference(None)
            performance.inference = None
        if prediction is not None and diagnostics is not None:
            diagnostics["parallel_scans"] += 1
        hits = _detect_fish_with_water(
            img, _water_mask(seg), prediction=prediction, tracked=tracked, for_escape=for_escape,
        )
        # Publish only with the next normal ledger write. A parallel plan may have run inline.
        if started is not None and fish_detector_fn is None and not water_retry_pending:
            tracker.meta.update(
                pond_scan_ms=round((wall_time.perf_counter() - started) * 1000, 1),
                pond_fish_device=getattr(cpu_detector or fish_ai, "device", "none"),
                pond_water_device=getattr(inland_seg, "device", "none"),
                pond_parallel=prediction is not None,
            )
        return seg, hits

    def _scan_bank(img: Frame, expected: FishShadow) -> tuple[LineContour2DPlan, list[FishShadow]]:
        # The first frame after stepping needs both a refined line and the
        # projected fish. Share the result with cooldowns and aim setup.
        performance.target_scan_at = wall_time.perf_counter()
        seg, cache.fish_hits = _scan_frame(img, refine=True, tracked=(expected,))
        cache.fish_frame = img
        cache.fish_crc = cache.segment_crc if performance.enabled and cache.last_image is img else _frame_crc(img)
        return _plan_frame(img, seg), cache.fish_hits

    def _detect_tracked(img: Frame, tracked: Sequence[FishShadow]) -> list[FishShadow]:
        crc = _frame_crc(img)
        if img is not cache.fish_frame or crc != cache.fish_crc:
            performance.target_scan_at = wall_time.perf_counter()
            if img is cache.last_image and crc == cache.segment_crc:
                cache.fish_hits = _detect_fish_with_water(img, _water_mask(cache.last_seg), tracked=tracked)
            else:
                _, cache.fish_hits = _scan_frame(img, refine=False, tracked=tracked, crc=crc if performance.enabled else None)
            cache.fish_frame, cache.fish_crc = img, crc
        return cache.fish_hits

    detect_fish = TrackingFishDetector(_detect_tracked, frame_crc=lambda: cache.fish_crc)

    @timed_fn("detect")
    def _detect_fish_with_water(
        img: Frame,
        water_mask: Frame | None = None,
        *,
        for_escape: bool = False,
        prediction: FishPrediction | None = None,
        tracked: Sequence[FishShadow] = (),
    ) -> list[FishShadow]:
        if diagnostics is not None:
            diagnostics["detect_calls"] += 1
        if fish_detector_fn is not None:
            return fish_detector_fn(img)
        try:
            return detect_inland_fish_shadows(
                img, conf_fish=INLAND_AI_ESCAPE_CONF_FISH if for_escape else INLAND_AI_CONF_FISH,
                mask_route_line=not for_escape, water_mask=water_mask, use_inland_seg=False,
                detector=cpu_detector or fish_ai, prediction=prediction, tracked=tracked, diagnostics=diagnostics,
                sunset=inference.sunset,
            )
        except (OSError, OrtCtypesError, cv2.error) as exc:
            if for_escape:
                raise  # The bite loop owns the active line until settlement or retraction.
            switch_fish_model()
            raise PondFault("vision", f"鱼影推理异常（{type(exc).__name__}），切换 OpenCV CPU。") from exc

    def _scan_escape(img: Frame, crc: int) -> tuple[InlandSegResult | None, list[FishShadow]]:
        if not counters.fish_retry_pending and not runtime.stopped:
            try:
                return _scan_frame(img, refine=False, for_escape=True, crc=crc)
            except (OSError, OrtCtypesError, cv2.error) as exc:
                counters.fish_retry_pending = True
                runtime.log(f"鱼影推理异常（{type(exc).__name__}），本竿按正常时限等待咬钩，空闲后再切换模型。")
        # Withhold water too: a missing prediction must never count as a clear, empty float.
        return None, []

    def switch_fish_model() -> None:
        nonlocal cpu_detector, inference
        if cpu_detector is not None:
            raise NavigationError("鱼塘鱼影兼容推理也不可用。")
        adapter.release()
        patrol.stop_walk(adapter, already_released=True)
        cache.clear()
        inference.close()
        inference = PondInference(None)
        performance.inference = inference
        if runtime.stopped:
            raise TaskStopped("任务已停止。")
        try:
            cpu_detector = FishDetectorAI(prefer_ort=False)
        except (OSError, OrtCtypesError, cv2.error) as error:
            raise NavigationError("鱼塘鱼影兼容模型无法加载。") from error
        if not cpu_detector.ready:
            raise NavigationError("鱼塘鱼影兼容模型缺失。")
        counters.fish_retry_pending = False

    auto_eat = bool(params.get("auto_eat", True))
    record_harvest = bool(params.get("record_harvest", True))
    screenshot_dir: Path | None = None
    mask_screenshot_uid = params.get("radiant_screenshot_mask_uid") is not False
    if params.get("auto_radiant_screenshot") is True:
        try:
            screenshot_dir = radiant_screenshot_dir(params.get("radiant_screenshot_dir"))
        except NavigationError:
            raise
        except (ValueError, RuntimeError) as exc:
            runtime.log(f"焕彩截图目录无效，本次不保存截图：{exc}")
    align_camera = bool(params.get("align_camera", True))
    enable_sprint = bool(params.get("enable_sprint", True))
    approach_shore = bool(params.get("approach_shore", True))
    target_quality = normalize_fish_target_quality(params.get("target_quality", "all"))
    cast_strategy = resolve_coastal_cast_strategy(params.get("cast_strategy"))
    route_end_mode = _normalize_route_end_mode(params.get("route_end_mode", "turnaround"))
    footprints_vision = CollectionAssistVision() if bool(params.get("auto_claim_footprints", False)) else None
    footprints_state = HudFootprintsClaimState.from_params(params)
    if footprints_vision is not None:
        warn_if_invalid_scheduled_footprints_time(runtime, footprints_state)
    sunrise_h, sunset_h, sun_ok = parse_sun_hours(params.get("sunrise"), params.get("sunset"))
    if not sun_ok:
        runtime.log(
            f"游戏日照设置无效（日出 {params.get('sunrise')!s}，日落 {params.get('sunset')!s}），"
            "按游戏默认日出 07:00、日落 16:00 识别。"
        )

    patrol = _ContinuousLinePatrol(
        plan_fn=_plan_frame,
        sunrise_h=sunrise_h,
        sunset_h=sunset_h,
        performance=performance,
        dead_end_confirm_ticks=2 if active_line_model == "v4" else DEAD_END_CONFIRM_TICKS,
    )
    guide = PatrolGuide(align_camera=align_camera) if os.getenv("MAAPETIT_POND_RECOVERY", "1") != "0" else None
    patrol.guide = guide
    patrol_ref.append(patrol)
    counters = _SessionCounters(diagnostics=diagnostics, guide=guide)
    harvest_counts: Counter[str] = Counter()
    skip_zones: list[SkipZone] = []
    cooldown_until = 0.0
    scan_seconds = 0.0
    session_clock = active_clock()
    session_start = session_clock()
    tracker = (
        FishingSessionTracker(
            "inland_lake",
            record_harvest=record_harvest,
            meta={
                "target_quality": target_quality,
                "cast_strategy": cast_strategy.key,
                "route_end_mode": route_end_mode,
                "line_model": active_line_model,
                "patrol_profile": "line_contour_2d",
                "maa_task_id": maa_task_id,
            },
            clock=session_clock,
        )
        if stats_tracker is None
        else stats_tracker
    )
    stop_ctrl = FishingStopController(stop_policy)
    def late_catch(caught: CastCaught) -> None:
        receipt = counters.rod.pending
        if receipt is None:
            return
        index, gold = receipt
        if counters.casts == index:
            counters.misses = max(0, counters.misses - 1)
        counters.casts = max(counters.casts, index)
        _record_pond_catch(counters, caught, gold, stop_ctrl, tracker, runtime, harvest_counts, record_harvest)

    counters.rod = RodRecovery(
        detect_reticle=(lambda img: detect_runtime_reticle(c_vision, runtime, img))
        if callable(getattr(c_vision, "detect_cast_reticle", None)) else None,
        on_catch=late_catch, record_harvest=record_harvest, reel_timeout=reel_timeout,
        dialogue_safe=lambda frame: RodRecovery.catch_page(runtime, detector, frame),
        done=lambda: stop_ctrl.check(counters.catches) is not None or stop_ctrl.timed_stop() is not None,
    )
    sampler = CoastalSampleCollector(mode="inland_lake", controller=runtime.controller)

    def retry_water_model() -> None:
        nonlocal water_retry_pending, water_retried, inland_seg, cpu_segmenter, seg_backend, active_line_model, inference
        if not water_retry_pending or runtime.stopped:
            return
        cache.clear()
        water_retry_pending = False
        if inland_seg is not None and not water_retried:
            water_retried = True
            runtime.log("[鱼塘水面] 暂停靠岸，用新画面复核原模型。", detail=True)
            return

        # The initial and benchmark-selected models belong to the shared cache.
        # Only the private OpenCV fallback is owned (and closed) by this task.
        inference.close()
        inference = PondInference(None)
        performance.inference = None
        inland_seg = None
        seg_backend = "cv"
        if cpu_segmenter is None:
            water_retried = True
            try:
                if active_line_model == "v4":
                    cpu_segmenter = InlandSegmenterAI.for_model("v4", prefer_ort=False)
                else:
                    cpu_segmenter = InlandSegmenterAI(prefer_ort=False)
            except (OSError, OrtCtypesError, cv2.error) as exc:
                runtime.log(f"[鱼塘异常] 兼容水面模型加载失败：{type(exc).__name__}。", detail=True)
            if cpu_segmenter is not None and cpu_segmenter.ready:
                inland_seg = cpu_segmenter
                seg_backend = inland_seg.backend
                if active_line_model == "cv":
                    active_line_model = "v4_fallback_v6" if req_line_model == "v4" else "v6"
                runtime.log("[鱼塘水面] 已切换到 OpenCV CPU 兼容模型，重新确认水面。")
                return
        if cpu_segmenter is not None:
            cpu_segmenter.close()
            cpu_segmenter = None
        if active_line_model == "v4" and not runtime.stopped:
            patrol.restore_default_end_check()
            try:
                inland_seg = get_inland_segmenter()
            except (OSError, OrtCtypesError, cv2.error) as exc:
                runtime.log(f"[鱼塘异常] v6 加载失败：{type(exc).__name__}。", detail=True)
            if inland_seg is not None:
                active_line_model = "v4_fallback_v6"
                seg_backend = inland_seg.backend
                runtime.log("[鱼塘水面] v4 持续不可用，已回退至 v6，重新确认水面。")
                return
        active_line_model = "cv"
        runtime.log("[鱼塘水面] 模型不可用，本次按保守模式沿白线巡逻，仅尝试近距离原地抛竿，不再靠岸。")

    def _summary(ending: str) -> str:
        reason_tag = "" if ending == "已停止" else format_stop_reason_tag(counters.stop_reason)
        eat_note = f"，自动进食 {counters.eats} 次" if counters.eats > 0 else ""
        fp_note = f"，顺手领足迹 {footprints_state.total_claimed} 项" if footprints_state.total_claimed > 0 else ""
        harvest_summary = format_harvest_summary(
            harvest_counts, counters.catches, fish_rarity=tracker.fish_rarity
        )
        harvest_note = f"；渔获统计：{harvest_summary}" if harvest_summary else ""
        elapsed = session_clock() - session_start
        rate = f"，折合 {3600 * counters.catches / elapsed:.1f} 条/小时" if elapsed >= 180 else ""
        return (
            f"鱼塘自动钓鱼{ending}{reason_tag}：沿白线走 {patrol.grid_steps} 步，"
            f"共抛竿 {counters.casts} 次，完成收竿 {counters.catches} 条{rate}{eat_note}{fp_note}{harvest_note}。"
        )

    def _footprints_account_key() -> str | None:
        acct: object = getattr(tracker, "account_key", None)
        if isinstance(acct, str) and acct and acct != "default":
            return acct
        return None

    rod = counters.rod
    recovery = rod.recovery
    runtime.rod = rod

    def checkpoint(phase: str) -> None:
        recovery.phase = phase
        generation = adapter.generation
        observed = guide.history[-1] if guide and guide.history else None
        recovery.checkpoint = Checkpoint(
            phase, stop_ctrl.elapsed_seconds(), counters.catches, counters.casts, patrol.grid_steps,
            observed.bearing if observed else None, observed.bank if observed else None, generation,
        )

    popup_state = _PatrolPopupState()
    progress = counters.progress
    completed = False

    def recover(fault: PondFault) -> Action:
        nonlocal adaptive_tracker, popup_state, cooldown_until, patrol
        recovery.begin(runtime, fault.kind, str(fault))
        if fault.frozen_crc is not None:
            recovery.awaiting_motion = fault.frozen_crc
        action = recovery.escalate(task_time.monotonic())
        if action == Action.STOP or fault.kind == "deadline":
            action = Action.STOP
            recovery.event(runtime, rod, 6, action)
            return action
        patrol.stop_walk(adapter)
        adapter.release()
        if action == Action.RESET and rod.pending is not None:
            recovery.event(runtime, rod, 3, Action.SKIP)
        recovery.event(runtime, rod, 5 if action == Action.RESTART else 4, action)
        cache.clear()
        skip_zones.clear()
        counters.range_retry = None
        cooldown_until = max(cooldown_until, task_time.monotonic() + 1.0)
        adaptive_tracker = CoastalAdaptiveTracker()
        if flick_profile is not None:
            flick_profile.restore(adaptive_tracker, runtime)
        if action == Action.RESTART and guide and guide.expired(task_time.monotonic()):
            return Action.STOP
        if action == Action.RESTART:
            # Replace transient controllers only. Keep the guide's route, checkpoint and loss budget.
            inference.close()
            popup_state = _PatrolPopupState()
            reset = _ContinuousLinePatrol(
                plan_fn=_plan_frame, camera_move_fn=patrol._cam, sunrise_h=sunrise_h,
                sunset_h=sunset_h, performance=performance, dead_end_confirm_ticks=patrol._dead_end_confirm_ticks,
            )
            reset.walk_seconds = patrol.walk_seconds
            reset.guide = guide
            patrol = patrol_ref[0] = reset
        patrol.reset_transient()
        if guide:
            # Do not replay old approach keys or renew a search that has already expired.
            guide.interrupt()
        if runtime.stopped or rod.finished():
            return Action.VERIFY
        runtime.sleep(0.28 if action == Action.RESET else 0.6)
        frame = None if runtime.stopped or rod.finished() else _patrol_capture(runtime)
        if frame is None:
            return action
        if not f_vision.rod_action_ready and not f_vision.tool_tab_ready:
            return Action.STOP  # No verifiable HUD; never drive on geometry alone.
        fresh = rod.confirm(
            runtime, adapter, f_vision, detector, frame, capture=lambda: _patrol_capture(runtime),
            red_roi=COAST_RED_LINE_ROI, deadline=recovery.deadline, allow_pull=False,
        )
        if fresh is None or runtime.stopped or rod.finished():
            return action
        if recovery.awaiting_motion == _frame_crc(fresh):
            return action
        if recovery.expired(task_time.monotonic()):
            return Action.STOP
        if not ensure_fishing_rod_equipped(runtime, adapter, f_vision, frame=fresh, max_attempts=1):
            return action
        if runtime.stopped or rod.finished():
            return Action.VERIFY
        rod.pending = None
        if align_camera and action == Action.RESTART:
            patrol.restore_pitch_quick(runtime, adapter)
        cooldown_until = max(cooldown_until, task_time.monotonic() + 1.0)
        recovery.locating = True
        if guide and not guide.searching:
            guide.begin(task_time.monotonic(), "return")
            if recovery.checkpoint and recovery.checkpoint.generation == adapter.generation:
                # Focus can change inside a failed scan, before the patrol gets to reset.
                guide.reference = recovery.checkpoint.bank
        recovery.event(runtime, rod, recovery.level, Action.LOCATE)
        return Action.LOCATE

    def invalidate_view() -> None:
        recovery.checkpoint = None
        recovery.last_stable = None
        progress.invalidate_view()
        counters.range_retry = None
        cache.clear()
        skip_zones.clear()

    def reset_after_pause() -> None:
        nonlocal popup_state
        if guide and guide.approach:
            progress.failed_targets = MAX_CONSECUTIVE_SCHOOL_FAILURES
        patrol.reset_after_pause(adapter)
        invalidate_view()
        popup_state = _PatrolPopupState()

    def patrol_loop() -> InlandLakeFishingResult | None:
        nonlocal completed, scan_seconds, skip_zones, cooldown_until
        patrol_generation = adapter.generation
        last_checkpoint = task_time.monotonic()
        empty_frames = 0
        water_rechecked = False
        switch_motion: GroundMotion | None = None
        switch_sample_at = 0.0
        recheck_since: float | None = None
        fast_recheck_until = 0.0
        recovery_trace: deque[str] = deque(maxlen=33)
        logged_loss = 0
        while not runtime.stopped:
            if max_grid_steps > 0 and patrol.grid_steps >= max_grid_steps:
                completed = True
                counters.stop_reason = "达到最大步数上限"
                runtime.log(f"已达到最大步数保护上限（{max_grid_steps} 步），鱼塘自动钓鱼完成。")
                return InlandLakeFishingResult(
                    True, counters.catches, counters.casts, counters.eats, patrol.grid_steps, "max_steps_reached"
                )

            reached_reason = stop_ctrl.check(counters.catches)
            if reached_reason is None and stop_ctrl.timed_stop() is not None:
                reached_reason = _timed_stop_label(stop_ctrl)
            if reached_reason is not None:
                counters.stop_reason = reached_reason
                runtime.log(f"已满足停止条件（{reached_reason}），鱼塘自动钓鱼安全收尾。")
                break

            if recovery.started is not None:
                recovery.checks += 1
                if recovery.expired(task_time.monotonic()):
                    raise PondFault(recovery.kind, "本次异常恢复预算已耗尽。")
            recovery.phase = "回线" if guide and guide.approach else "巡逻"
            scan_started = wall_time.perf_counter()
            patrol.refresh_lighting()
            frame = _patrol_capture(runtime)
            if frame is None:
                # Only an explicitly empty capture is retryable. Frame/session errors raise TaskStopped.
                patrol.stop_walk(adapter)
                empty_frames += 1
                if runtime.stopped:
                    break
                recovery.begin(runtime, "capture", "巡逻截图为空")
                if empty_frames <= 3:
                    if guide:
                        guide.begin(task_time.monotonic(), "capture")
                        guide.interrupt()
                    cache.clear()
                    if not guide or not guide.expired(task_time.monotonic()):
                        runtime.sleep(0.1)
                        continue
                counters.telemetry_stop_reason = "empty_frame"
                counters.stop_reason = "无法获取有效画面"
                return InlandLakeFishingResult(
                    False, counters.catches, counters.casts, counters.eats, patrol.grid_steps, "empty_frame"
                )
            empty_frames = 0
            if adapter.generation != patrol_generation:
                patrol_generation = adapter.generation
                reset_after_pause()
                recheck_since = None
                fast_recheck_until = 0.0
                continue

            guard_status, frame = _guard_patrol_frame(
                runtime,
                adapter,
                patrol,
                frame,
                f_vision=f_vision,
                fd_vision=fd_vision,
                detector=detector,
                net_guard=net_guard,
                counters=counters,
                skip_zones=skip_zones,
                auto_eat=auto_eat,
                popup_state=popup_state,
            )
            if guard_status in ("continue", "ok") and adapter.generation != patrol_generation:
                continue  # Discard the old frame without starting overlay recovery.
            if guard_status == "continue":
                if recovery.started is None:
                    recovery.begin(runtime, "overlay", "暂时不能确认巡逻界面")
                adapter.release()
                cache.clear()
                if guide:
                    if not (recovery.locating and guide.approach):
                        guide.interrupt()
                    if guide.expired(task_time.monotonic()):
                        counters.stop_reason = "恢复时界面持续不可用"
                        counters.telemetry_stop_reason = "overlay_blocked"
                        return InlandLakeFishingResult(
                            False, counters.catches, counters.casts, counters.eats, patrol.grid_steps, "overlay_blocked"
                        )
                continue
            if guard_status == "stop":
                break
            if guard_status in ("stopped", "rod_equip_failed", "network_disconnected", "overlay_blocked"):
                counters.telemetry_stop_reason = guard_status
                return InlandLakeFishingResult(
                    False, counters.catches, counters.casts, counters.eats, patrol.grid_steps, guard_status
                )

            now_t = task_time.monotonic()
            if adapter.generation != patrol_generation:
                continue
            if recovery.started is not None and rod.finished():
                continue
            if progress.verify_idle:
                # A patrol HUD alone cannot overrule a stricter pre-cast veto.
                patrol.stop_walk(adapter)
                adapter.release()
                if progress.blocked:
                    counters.stop_reason = "连续复核仍无法确认鱼竿或界面安全，停止鱼塘操作"
                    counters.telemetry_stop_reason = "overlay_blocked"
                    runtime.log(counters.stop_reason)
                    return InlandLakeFishingResult(
                        False, counters.catches, counters.casts, counters.eats, patrol.grid_steps, "overlay_blocked"
                    )
                safe_after_veto = make_pre_eat_ready_fn(f_vision, dialogue_detector=detector)
                if ((safe_after_veto is not None and not safe_after_veto(frame))
                        or _is_blurred_rod_occluded(f_vision, frame)):
                    progress.veto()
                    runtime.sleep(0.15)
                    continue
                progress.verify_idle = False
            patrol.check_walk_frame(frame, now_t)
            if (
                footprints_vision is not None
                and footprints_vision.ready
                and is_scheduled_footprints_claim_due(
                    footprints_state,
                    now_fn=lambda: now_t,
                    account_key=_footprints_account_key(),
                )
            ):
                patrol.stop_walk(adapter)
                patrol.sync_sprint(runtime, adapter, frame, now_t, want=False)
                fp_res = maybe_claim_hud_footprints(
                    runtime,
                    frame,
                    footprints_vision,
                    footprints_state,
                    adapter=adapter,
                    now_fn=task_time.monotonic,
                    account_key=_footprints_account_key(),
                )
                if runtime.stopped:
                    counters.stop_reason = "手动停止"
                    return InlandLakeFishingResult(
                        False, counters.catches, counters.casts, counters.eats, patrol.grid_steps, "stopped"
                    )
                if fp_res.triggered:
                    if guide:
                        guide.interrupt()
                    patrol.restore_pitch_quick(runtime, adapter)
                    continue

            if counters.fish_retry_pending:
                if not runtime.stopped and not rod.finished():
                    switch_fish_model()
                continue  # Loading invalidates the current HUD and target observations.
            if water_retry_pending:
                patrol.stop_walk(adapter)
                if runtime.stopped or rod.finished():
                    continue
                retry_water_model()
                runtime.sleep(FISH_CONFIRM_SETTLE_S)
                continue  # Re-enter through the HUD and focus guards after loading.
            # The settling wait still belongs to this step's sampling period.
            rechecking_line = recheck_since is not None
            step_started = scan_started if recheck_since is None else recheck_since
            recheck_since = None
            if rechecking_line or progress.needs_travel or (guide and guide.searching):
                seg_res, detected = _segment_frame(frame), []
            else:
                seg_res, detected = _scan_frame(frame, refine=True)
            if water_retry_pending:
                patrol.stop_walk(adapter)
                continue
            water_mask = _water_mask(seg_res)
            with timed("patrol_plan"), measure("pond.patrol_plan"):
                plan = _plan_frame(frame, seg_res=seg_res)
            if runtime.stopped or adapter.generation != patrol_generation:
                continue
            if rechecking_line and guide and (not plan.found or plan.at_dead_end or plan.dist_to_line_px > 110):
                if not plan.at_dead_end:
                    guide.begin(task_time.monotonic(), "missing")
                continue
            if guide:
                previous = guide.phase
                with timed("pond_guide"):
                    bank = shoreline(water_mask)
                    connected = (
                        guide.searching and guide.reason == "parallel" and not guide.shore_step
                        and plan.found and bank is not None and not patrol.walking
                        and pond_road_connects(frame, water_mask, plan.seed_xy[0])
                    )
                    decision = guide.observe(
                        plan, task_time.monotonic(), walking=patrol.walking, bank=bank, road_connected=connected,
                    )
                    if guide.route and not guide.searching and guide.phase != Phase.RETURN:
                        try:
                            route = guide.route
                            hint = route.corner_hint(plan)
                            if hint and not guide.anticipating and patrol.currently_sprinting:
                                runtime.log("[鱼塘巡逻] 边长和前瞻点均提示转角，提前减速。", detail=True)
                            guide.anticipating = hint
                            route.track(frame, water_mask, plan, bank, now_t,
                                        walking=patrol.walking, running=patrol.currently_sprinting)
                        except NavigationError:  # Includes TaskStopped.
                            raise
                        except (ValueError, TypeError, ArithmeticError, OSError, cv2.error) as exc:
                            runtime.log(f"[鱼塘记忆] 暂停学习，继续实时巡逻（{type(exc).__name__}）。")
                            guide.route = None
                            guide.anticipating = False
                if runtime.stopped or adapter.generation != patrol_generation:
                    continue
                if guide.searching and recovery.started is None:
                    recovery.begin(runtime, "route", guide.reason, since=guide.started)
                    recovery.event(runtime, rod, 4, Action.LOCATE)
                if guide.phase != previous:
                    if guide.phase == Phase.UNCERTAIN and guide.ticks <= 1:
                        runtime.log(
                            f"[鱼塘恢复] 停步复核白线（{guide.reason}）。"
                            f"上次转向 {patrol.last_bearing_deg:.1f}°，本帧方向 {plan.bearing_deg:.1f}°，"
                            f"前向 {plan.reach_px:.0f}px，脚后 {plan.rear_px}，掩膜 {plan.mask_px}，"
                            f"分割白线 {seg_res.white_line_px if seg_res is not None else 'n/a'}。",
                            detail=True,
                        )
                    elif guide.phase == Phase.SEARCH and guide.ticks == 6:
                        runtime.log("[鱼塘恢复] 开始有限搜索。", detail=True)
                    elif previous == Phase.VERIFY and not guide.searching:
                        runtime.log(f"[鱼塘恢复] 已通过低速验证（{guide.strategy}）。", detail=True)
                        # The frame that completed verification ran segmentation only.
                        # Check it before walking past the school; confirmation still uses a fresh frame.
                        if not (plan.at_dead_end or rechecking_line or progress.needs_travel):
                            detected = _detect_fish_with_water(frame, water_mask)
                            if runtime.stopped or adapter.generation != patrol_generation:
                                continue
                if guide.searching:
                    # Keep the failed episode, not a frame-by-frame log of normal patrol.
                    if logged_loss != guide.losses:
                        logged_loss = guide.losses
                        recovery_trace.clear()
                        verified = guide.last_verified
                        if verified and guide.started is not None and guide.just_recovered(guide.started):
                            old_gap = round(verified.bank.side * verified.bank.gap) if verified.bank else "-"
                            new_gap = round(bank.side * bank.gap) if bank else "-"
                            runtime.log(
                                f"[鱼塘恢复] 2 秒内复发（{guide.started - verified.time:.2f}s，"
                                f"{guide.last_strategy} yaw={guide.last_yaw_cost} -> {guide.reason}），"
                                f"方向/前瞻/偏移/有向岸距：{verified.bearing:.0f}/{verified.preview:.0f}/"
                                f"{verified.offset:.0f}/{old_gap} -> {plan.bearing_deg:.0f}/{plan.preview_bearing_deg:.0f}/"
                                f"{plan.dist_to_line_px:.0f}/{new_gap}，检出={int(plan.found)}。", detail=True,
                            )
                    action = decision.pulse or (str(decision.yaw) if decision.yaw else "")
                    if not action:
                        action = "pitch" if decision.pitch else "hold" if decision.hold else "verify"
                    bank_gap = round(bank.side * bank.gap) if bank else "-"
                    recovery_trace.append(
                        f"{guide.ticks}:{int(plan.found)}/{plan.bearing_deg:.0f}/{plan.dist_to_line_px:.0f}/"
                        f"{plan.reach_px:.0f}/{bank_gap}/{int(connected)}/{guide.turn_sign}/{action}"
                    )
                    detected = []
                    fast_recheck_until = 0.0
                    if decision.hold and guide.phase != Phase.FAILED:
                        if diagnostics is not None:
                            diagnostics["recovery_checks"] += 1
                            diagnostics["missing_frames"] += int(not plan.found)
                            diagnostics["missing_episodes"] += int(guide.ticks == 1)
                        if debug_hud.is_active():
                            debug_hud.update_fishing(
                                mode="inland_lake", phase="patrolling", phase_label=f"鱼塘 · {guide.phase}",
                                detail=f"{guide.strategy} #{guide.ticks} yaw={guide.yaw_cost}",
                                cast_no=counters.casts, catches=counters.catches,
                            )
                        if decision.yaw or decision.pitch or decision.pulse:
                            skip_zones.clear()
                            cache.clear()
                        patrol.recover_tick(runtime, adapter, frame, decision, now_t, align_camera=align_camera)
                        continue
                elif guide.phase == Phase.RETURN and decision.hold:
                    # Recheck a sudden side arm from rest before walking, turning or targeting another fish.
                    recovery_trace.clear()
                    fast_recheck_until = 0.0
                    patrol.recover_tick(runtime, adapter, frame, decision, now_t, align_camera=False)
                    continue
                elif plan.at_dead_end or guide.phase == Phase.RETURN:
                    detected = []
            if plan.found and not plan.at_dead_end and (not guide or (not guide.searching and guide.phase != Phase.RETURN)):
                if recovery.started is not None:
                    if recovery.locating and (plan.dist_to_line_px > 95 or plan.reach_px < 130 or plan.mask_px < 600):
                        patrol.stop_walk(adapter)
                        if guide:
                            guide.begin(now_t, "return")
                        continue
                    checkpoint("回线确认")
                progress.observe_walk(frame, water_mask, now_t, walking=patrol.walking)
                if progress.stalled:
                    patrol.stop_walk(adapter)
                    counters.stop_reason = "连续目标失败后无法确认沿线位移，停止重复瞄准"
                    counters.telemetry_stop_reason = "no_progress"
                    runtime.log(counters.stop_reason)
                    return InlandLakeFishingResult(
                        False, counters.catches, counters.casts, counters.eats, patrol.grid_steps, "no_progress"
                    )
                recovery.stable(runtime, rod, now_t, walking=patrol.walking)
                if rod.pending is None and (rod.attempts or rod.handled):
                    rod.new_cast()
                if recovery.checkpoint is None or now_t - last_checkpoint >= 5:
                    checkpoint("巡逻")
                    last_checkpoint = now_t
            if recovery.started is not None:
                detected = []  # Keep locating even when a fish is visible but the line is not.
            cooling = now_t < cooldown_until
            castable = filter_castable_inland_fishes(
                detected, target_quality=target_quality, skip_zones=skip_zones, now=now_t, diagnostics=diagnostics,
            )
            if water_mask is not None:
                water_rechecked = False
            elif inland_seg is not None and castable:
                # A dry mask is normal when walking past land. Only pause once per
                # gap, and only if a fish would otherwise trigger a bank decision.
                if not water_rechecked:
                    water_rechecked = True
                    patrol.stop_walk(adapter)
                    patrol.sync_sprint(runtime, adapter, frame, now_t, want=False)
                    cache.clear()
                    runtime.sleep(FISH_CONFIRM_SETTLE_S)
                    continue
                castable = []
            retry = counters.range_retry
            switch_from = None
            if retry is not None:
                if retry.expired(patrol.walk_seconds, now_t):
                    runtime.log("沿白线未能靠近原鱼影，结束本次越界追踪。", detail=True)
                    skip_zones.append(FishCooldown.from_fish(
                        retry.target, now_t + SKIP_ZONE_OUT_OF_RANGE_TTL_S, castable,
                    ))
                    counters.range_retry = None
                    progress.failed_targets += 1  # No recast was attempted; count this abandoned target once.
                    castable = []
                else:
                    visible = castable
                    matches = (f for f in visible if similar_inland_fish(retry.target, f))
                    closer = retry.observe(matches, patrol.walk_seconds)
                    castable = [closer] if closer is not None else []
                    if switch_motion is not None and closer is None and now_t >= switch_sample_at:
                        if not patrol.walking:
                            switch_motion.reset()
                        # At 40 Hz a single frame can be below GroundMotion's 5 px noise floor.
                        switch_sample_at = now_t + PATROL_WALK_PERIOD_S
                        step = switch_motion.sample(frame, now_t, water_mask)
                        if (step is not None and step[1] <= 0.6 and now_t - retry.started_at >= 0.50
                                and patrol.walk_seconds - retry.start_walk >= 0.16
                                and not cooling and plan.found and not plan.at_dead_end):
                            stationary = retry.target in visible and retry.target.dist_to_player >= retry.start_distance
                            castable = _range_alternatives(retry.target, visible, water_mask, stationary=stationary)
                            if castable:
                                switch_from = _RangeSwitch(retry.target, stationary)
                                switch_motion = None  # One stop for a possible hand-off per retry.
            scan_counts["frames"] += 1
            scan_counts["detected"] += len(detected)
            scan_counts["filtered"] += len(detected) - len(castable)
            scan_counts["cooldown"] += int(cooling)
            scan_s = wall_time.perf_counter() - scan_started
            scan_seconds += scan_s
            # Retain only the scan cadence across one missed sighting, never an old target.
            fast_recheck = not castable and scan_started < fast_recheck_until
            fast_recheck_until = 0.0
            brake = (
                progress.needs_travel or rechecking_line or cooling or fast_recheck or counters.range_retry is not None
                or _brake_for_fish(castable, scan_s=scan_s, approach_shore=approach_shore and water_mask is not None)
            )
            if guide and guide.route and guide.route.overloaded(scan_s):
                brake = True
            if castable:
                ready_fishes = _patrol_targets(castable, water_mask, approach_shore)
                if not ready_fishes and water_mask is not None and not cooling:
                    # Stop for a borderline shadow, but require the next live frame to
                    # satisfy the normal cast/approach limits before acting on it.
                    ready_fishes = [
                        f for f in castable
                        if f.dist_to_player <= inland_cast_limit_px(f.cy + 6) + 6
                        and not is_fish_separated_by_land_barrier(f, water_mask)
                    ]
                if diagnostics is not None:
                    diagnostics["reject_unreachable"] += len(castable) - len(ready_fishes)
                    diagnostics["shortlisted"] += len(ready_fishes)
                if ready_fishes:
                    patrol.straight_ticks = 0
                    moving_frame = frame.copy() if patrol.walking else None
                    patrol.stop_walk(adapter)
                    if diagnostics is not None:
                        diagnostics["stop_checks"] += 1
                    patrol.sync_sprint(runtime, adapter, frame, now_t, want=False, reason="发现可达鱼影")
                    confirmed = _confirm_inland_fish(
                        runtime,
                        ready_fishes,
                        detect_fish,
                        moving_frame=moving_frame,
                        switch_from=switch_from,
                        segment_frame=_segment_water_only,
                        approach_shore=approach_shore,
                        require_water=inland_seg is not None,
                        target_quality=target_quality,
                        skip_zones=skip_zones,
                    )
                    if runtime.stopped:
                        counters.stop_reason = "手动停止"
                        return InlandLakeFishingResult(
                            False, counters.catches, counters.casts, counters.eats, patrol.grid_steps, "stopped"
                        )
                    if water_retry_pending:
                        continue
                    if confirmed is not None:
                        if diagnostics is not None:
                            diagnostics["confirmed"] += 1
                        if adapter.generation != patrol_generation:
                            continue
                        if switch_from is not None and retry is not None:
                            now = task_time.monotonic()
                            if retry.expired(patrol.walk_seconds, now):
                                continue  # Expire through the existing failure and cooldown path.
                            skip_zones.append(FishCooldown.from_fish(
                                switch_from.origin, now + SKIP_ZONE_OUT_OF_RANGE_TTL_S,
                            ))
                            counters.range_retry = None  # The new fish owns its own retry, not the old one's.
                            counters.range_switch_at_catch = counters.catches
                            progress.failed_targets += 1
                            runtime.log("越界原鱼影尚未靠近，已复核同岸近鱼，切换目标。", detail=True)
                        elif counters.range_retry is not None:
                            runtime.log("沿白线已靠近原鱼影，复核通过，补抛一次。", detail=True)
                        checkpoint("离线前")
                        progress.invalidate_view()
                        recovery.phase = "靠岸/瞄准"
                        if guide:
                            guide.leave_line()
                        school_status, new_skip_until = _run_confirmed_school_session(
                            runtime,
                            adapter,
                            patrol,
                            initial_target=confirmed[0],
                            initial_frame=confirmed[1],
                            water_mask=_water_mask(_segment_water_only(confirmed[1])),
                            approach_shore=approach_shore,
                            segment_frame=_segment_water_only,
                            plan_frame=_plan_frame,
                            detect_fish=detect_fish,
                            scan_bank=_scan_bank,
                            scan_escape=_scan_escape,
                            c_vision=c_vision,
                            f_vision=f_vision,
                            detector=detector,
                            fd_vision=fd_vision,
                            adaptive_tracker=adaptive_tracker,
                            stop_ctrl=stop_ctrl,
                            net_guard=net_guard,
                            tracker=tracker,
                            harvest_counts=harvest_counts,
                            counters=counters,
                            popup_state=popup_state,
                            skip_zones=skip_zones,
                            target_quality=target_quality,
                            verify_fish_before_release=cast_strategy.verify_fish_before_release,
                            # Flick controls only first-move speed; aim at the measured fish, not its projected path.
                            predictive_lead=False,
                            direct_first_move=cast_strategy.direct_first_move,
                            bite_timeout=bite_timeout,
                            reel_timeout=reel_timeout,
                            auto_eat=auto_eat,
                            record_harvest=record_harvest,
                            screenshot_dir=screenshot_dir,
                            mask_screenshot_uid=mask_screenshot_uid,
                            footprints_vision=footprints_vision,
                            footprints_state=footprints_state,
                            sampler=sampler,
                            cast_strategy_key=cast_strategy.key,
                            flick_profile=flick_profile,
                        )
                        # Another failure cannot start a chain of substitutions without a real catch.
                        retry = counters.range_retry
                        switch_motion = (
                            GroundMotion() if retry is not None and not retry.target.is_gold
                            and target_quality != "gold_only" and counters.range_switch_at_catch != counters.catches
                            and not progress.failed_targets else None
                        )
                        if adapter.generation == patrol_generation and counters.catches > (
                            recovery.checkpoint.catches if recovery.checkpoint else 0
                        ):
                            checkpoint("结算后")
                        cooldown_until = max(cooldown_until, new_skip_until)
                        if school_status == "stop":
                            break
                        if school_status in ("stopped", "network_disconnected", "rod_equip_failed", "overlay_blocked"):
                            counters.telemetry_stop_reason = school_status
                            return InlandLakeFishingResult(
                                False,
                                counters.catches,
                                counters.casts,
                                counters.eats,
                                patrol.grid_steps,
                                school_status,
                            )
                        continue
                    # Re-enter via the full HUD/network/stop guards. Check the line once
                    # without selecting the same unconfirmed shadow from rest again.
                    scan_counts["unconfirmed"] += 1
                    if guide and guide.route:
                        guide.route.motion.reset()
                    recheck_since = scan_started
                    continue
                else:
                    scan_counts["outside"] += len(castable)
                    if brake and not cooling:
                        fast_recheck_until = scan_started + 2 * PATROL_FISH_PERIOD_S

            if diagnostics is not None:
                if plan.found and not plan.at_dead_end:
                    diagnostics["line_frames"] += 1
                    diagnostics["abs_bearing_deg_sum"] += round(abs(plan.bearing_deg))
                    diagnostics["line_offset_px_sum"] += round(plan.dist_to_line_px)
                diagnostics["end_frames"] += int(plan.at_dead_end)
                if not plan.found and not plan.at_dead_end:
                    diagnostics["missing_frames"] += 1
                    diagnostics["missing_episodes"] += int(patrol.missing_ticks == 0)
            if debug_hud.is_active():
                debug_hud.update_fishing(
                    mode="inland_lake",
                    phase="patrolling",
                    phase_label=f"鱼塘 · {guide.phase}" if guide else "鱼塘 2D 沿线巡逻",
                    detail=(
                        f"bearing={plan.bearing_deg:+.1f}° preview={plan.preview_bearing_deg:+.1f}° "
                        f"reach={int(plan.reach_px)}px {'RUN' if patrol.currently_sprinting else 'WALK'}"
                    ),
                    cast_no=counters.casts,
                    catches=counters.catches,
                )

            if guide and guide.phase == Phase.FAILED:
                step_status, fwd_px = "line_lost", 0.0
            else:
                step_status, fwd_px = patrol.step(
                    runtime,
                    adapter,
                    frame,
                    plan,
                    now=now_t,
                    align_camera=align_camera,
                    loop_at_end=(route_end_mode == "turnaround"),
                    brake=brake or bool(guide and (guide.searching or guide.anticipating or guide.phase == Phase.RETURN)),
                    enable_sprint=(enable_sprint and counters.range_retry is None
                                   and not (guide and guide.just_recovered(now_t))),
                    scan_started=step_started,
                    tracking_fish=rechecking_line or bool(castable) or fast_recheck or counters.range_retry is not None,
                )
            if diagnostics is not None:
                diagnostics[f"step_{step_status}"] += 1
            if step_status == "moved":
                skip_zones = shift_skip_zones(skip_zones, shift_dy=fwd_px, now=task_time.monotonic())
            elif step_status == "turned_around":
                invalidate_view()
                cooldown_until = 0.0
            elif step_status == "corner_needs_camera":
                counters.stop_reason = "需要自动转镜头"
                counters.telemetry_stop_reason = "corner_needs_camera"
                runtime.log("白线在此转弯或到达终点，但未开启自动转镜头，鱼塘自动钓鱼停止。")
                return InlandLakeFishingResult(
                    False, counters.catches, counters.casts, counters.eats, patrol.grid_steps, "corner_needs_camera"
                )
            elif step_status == "line_lost":
                patrol.stop_walk(adapter)
                if guide and not guide.searching:
                    guide.begin(task_time.monotonic(), "spin")
                    skip_zones.clear()
                    continue
                if guide and recovery_trace:
                    runtime.log(
                        f"[鱼塘回线轨迹] {guide.reason} 帧:检出/方向/偏移/前向/有向岸距/同路/锁向/决策 "
                        + " ".join(recovery_trace), detail=True,
                    )
                visible_line = plan.found and not plan.at_dead_end
                counters.stop_reason = "白线可见但回线未通过验证" if visible_line else "丢失白线"
                counters.telemetry_stop_reason = "line_lost"
                sampler.submit(
                    frame,
                    "inland_line_lost",
                    meta={"frame_kind": "patrol", "grid_steps": patrol.grid_steps,
                          "line_model": active_line_model, "seg_backend": seg_backend},
                    priority=True,
                )
                if visible_line:
                    runtime.log(
                        f"白线可见，但未能确认安全回线，鱼塘自动钓鱼停止（共钓获 {counters.catches} 条）。"
                        "请站回白线上，沿白线方向再启动。"
                    )
                else:
                    runtime.log(
                        f"看不到脚下的白线，鱼塘自动钓鱼停止（共钓获 {counters.catches} 条）。"
                        "请检查白线是否连续、有没有被物件挡住。"
                    )
                return InlandLakeFishingResult(
                    False, counters.catches, counters.casts, counters.eats, patrol.grid_steps, "line_lost"
                )
            elif step_status == "route_end":
                counters.stop_reason = "到达路线终点"
                counters.telemetry_stop_reason = "route_end"
                break
        return None

    budget = start_budget()
    try:
        if not _equip_pond_rod(runtime, adapter, f_vision, detector, counters.rod):
            if not runtime.stopped and _clear_startup_blocking_popup(
                runtime, f_vision, allow_blurred_rod_hint=False
            ):
                if runtime.stopped:
                    counters.stop_reason = "手动停止"
                    counters.telemetry_stop_reason = "stopped"
                    return InlandLakeFishingResult(False, 0, 0, 0, 0, "stopped")
                if not _equip_pond_rod(runtime, adapter, f_vision, detector, counters.rod):
                    counters.telemetry_stop_reason = "rod_equip_failed"
                    return InlandLakeFishingResult(False, 0, 0, 0, 0, "rod_equip_failed")
            else:
                counters.telemetry_stop_reason = "rod_equip_failed"
                return InlandLakeFishingResult(False, 0, 0, 0, 0, "rod_equip_failed")

        if footprints_vision is not None and not runtime.stopped:
            init_cap = runtime.capture()
            if init_cap is not None:
                tracker.try_detect_account(runtime, frame=init_cap)
                maybe_claim_hud_footprints(
                    runtime,
                    init_cap,
                    footprints_vision,
                    footprints_state,
                    adapter=adapter,
                    now_fn=task_time.monotonic,
                    account_key=_footprints_account_key(),
                )

        if not runtime.stopped:
            _clear_startup_blocking_popup(runtime, f_vision, allow_blurred_rod_hint=True)
        if runtime.stopped:
            counters.stop_reason = "手动停止"
            counters.telemetry_stop_reason = "stopped"
            return InlandLakeFishingResult(False, 0, 0, 0, 0, "stopped")

        retry_water_model()
        ok, start_reason, start_frame, light = patrol.startup(
            runtime, adapter, align_camera=align_camera, before_recheck=retry_water_model,
        )
        if not ok:
            if start_reason == "empty_frame":
                runtime.log("未获取到游戏画面，鱼塘自动钓鱼停止。")
            counters.telemetry_stop_reason = start_reason or "no_start_line"
            return InlandLakeFishingResult(False, 0, 0, 0, 0, counters.telemetry_stop_reason)

        sampler.submit(
            start_frame,
            "inland_startup",
            meta={
                "frame_kind": "startup",
                "line_model": active_line_model,
                "seg_backend": seg_backend,
                "route_end_mode": route_end_mode,
            },
        )

        if performance.enabled and fish_detector_fn is None and not runtime.stopped:
            # Resolve the lazy classifier (including any DML warmup) before holding LMB.
            try:
                get_reticle_classifier()
            except (OSError, cv2.error, OrtCtypesError) as exc:
                runtime.log(f"鱼塘落点模型预加载失败，将按原流程加载：{exc}", detail=True)
        memory_enabled = guide is not None and os.getenv("MAAPETIT_POND_MEMORY", "1") != "0"
        relearn = os.getenv("MAAPETIT_POND_RELEARN") == "1"
        frame_size = getattr(getattr(runtime, "viewport", None), "frame_size", None)
        plan_label = ""
        try:
            root = (getattr(tracker, "root", None) or app_root()) / "config" / "pond_memory" if memory_enabled else None
            model_path = getattr(inland_seg, "model_path", None)
            model = model_digest(Path(model_path)) if root and model_path is not None else seg_backend
            if (performance.enabled and inland_segmenter is None and fish_detector_fn is None
                    and cpu_detector is None and fish_ai is not None and inland_seg is not None
                    and cpu_segmenter is None and not water_retry_pending and not water_retried
                    and start_frame is not None and not runtime.stopped):
                generation = adapter.generation
                selected = choose_pond_plan(
                    PondPlan(fish_ai, inland_seg), start_frame, root=root, water_digest=model,
                    frame_size=frame_size, relearn=relearn,
                    cancelled=lambda: runtime.stopped or generation != adapter.generation,
                    log=lambda message: runtime.log(message, detail=True),
                )
                fish_ai, inland_seg = selected.fish, selected.water
                seg_backend, plan_label = inland_seg.backend, selected.label
                inference.close()
                inference = PondInference(fish_ai, parallel=selected.parallel)
                if selected.parallel:
                    inference.enable_sunset()
                performance.inference = inference
                cache.clear()  # Do not carry startup masks across a change of model.
            if guide and root:
                device = (model, seg_backend, frame_size, os.cpu_count(), os.getenv("MAAPETIT_HUMANIZE_MOUSE"),
                          performance.enabled, plan_label)
                guide.route = RouteMemory(
                    root, model=model, device=hashlib.sha256(str(device).encode()).hexdigest()[:20],
                    relearn=relearn, log=lambda message: runtime.log(message, detail=True, after_stop=True),
                )
        except NavigationError:  # Includes TaskStopped.
            raise
        except (OSError, ValueError, TypeError) as exc:
            runtime.log(f"[鱼塘记忆] 初始化失败，改用实时巡逻（{type(exc).__name__}）。")
        if runtime.stopped:
            counters.stop_reason = "手动停止"
            counters.telemetry_stop_reason = "stopped"
            return InlandLakeFishingResult(False, 0, 0, 0, 0, "stopped")
        stop_ctrl.start()
        checkpoint("初始化完成")
        account = tracker.try_detect_account(runtime, frame=start_frame)
        flick_profile = None
        if cast_strategy.direct_first_move:
            key = normalize_account_key(account).replace(":", "_")
            path = (tracker.root or app_root()) / "config" / "inland_flick" / f"{key}.json"
            flick_profile = _PondFlickProfile(path)
            flick_profile.restore(adaptive_tracker, runtime)
        end_mode_zh = "终点自动掉头往返" if route_end_mode == "turnaround" else "到达白线终点停止"
        quality_zh = {
            "all": "全部鱼影",
            "gold_priority": "优先金边",
            "gold_only": "仅钓金边",
        }.get(target_quality, target_quality)
        sprint_zh = "直道自动奔跑" if enable_sprint else "全程步行"
        seg_zh = _format_inland_seg_label(active_line_model, inland_seg)
        if plan_label:
            seg_zh += f"，{plan_label}"
        if footprints_vision is not None and footprints_vision.ready:
            fp_zh = (
                f"，每日 {footprints_state.normalized_scheduled_time} 定时领足迹"
                if footprints_state.is_scheduled_mode
                else "，自动领足迹"
            )
        else:
            fp_zh = ""
        runtime.log(
            f"鱼塘自动钓鱼已启动（{stop_policy.startup_target_note()}，抛竿策略：{cast_strategy.label_zh}，"
            f"{quality_zh}，{end_mode_zh}，{sprint_zh}{fp_zh}；"
            f"2D 连续沿线追踪 + {seg_zh}，{light_zh(light, sunrise_h, sunset_h)}）。"
        )

        fault: PondFault | None = None
        while not runtime.stopped:
            try:
                if fault is not None and not rod.finished():
                    outcome = recover(fault)
                    if outcome == Action.STOP:
                        raise NavigationError(f"{fault}（恢复预算耗尽或无法安全验证）")
                    if outcome in (Action.RESET, Action.RESTART):
                        continue
                fault = None
                result = patrol_loop()
                if result is not None:
                    return result
                break
            except TaskStopped:
                raise
            except PondFrameChanged:
                reset_after_pause()
            except PondFault as exc:
                fault = exc
            except NavigationError as exc:
                kind = _retryable_operation(exc)
                if kind is None:
                    raise
                fault = PondFault(kind, str(exc))
            except (cv2.error, OrtCtypesError) as exc:
                fault = PondFault("vision", str(exc))

        if not runtime.stopped and rod.pending is not None and stop_ctrl.timed_stop() is not None:
            # No recovery loop or new cast may follow this terminal check.
            idle = rod.finish_timed_cast(
                runtime, adapter, f_vision, detector, capture=lambda: _patrol_capture(runtime), red_roi=COAST_RED_LINE_ROI,
            )
            if not idle and not runtime.stopped:
                counters.stop_reason = "达到停止时限，但未能确认鱼竿空闲，请检查游戏画面"
                counters.telemetry_stop_reason = "rod_not_idle"
                runtime.log(counters.stop_reason)
                return InlandLakeFishingResult(
                    False, counters.catches, counters.casts, counters.eats, patrol.grid_steps, "rod_not_idle"
                )
        if runtime.stopped:
            counters.stop_reason = "手动停止"
            counters.telemetry_stop_reason = "stopped"
            return InlandLakeFishingResult(
                False, counters.catches, counters.casts, counters.eats, patrol.grid_steps, "stopped"
            )
        if not counters.telemetry_stop_reason:  # No action error reached the boundary.
            counters.telemetry_stop_reason = "user_goal" if counters.stop_reason else "completed"
        completed = True
        return InlandLakeFishingResult(
            True,
            counters.catches,
            counters.casts,
            counters.eats,
            patrol.grid_steps,
            counters.stop_reason or "completed",
        )
    except TaskStopped:
        counters.stop_reason = "手动停止"
        counters.telemetry_stop_reason = "stopped"
        raise
    except NavigationError as exc:
        if runtime.stopped:
            counters.stop_reason = "手动停止"
            counters.telemetry_stop_reason = "stopped"
            return InlandLakeFishingResult(
                False, counters.catches, counters.casts, counters.eats, patrol.grid_steps, "stopped"
            )
        patrol.stop_walk(adapter)
        counters.stop_reason = counters.stop_reason or str(exc)
        counters.telemetry_stop_reason = "navigation_error"
        runtime.log(f"鱼塘自动钓鱼因操作异常安全停止：{exc}")
        return InlandLakeFishingResult(
            False, counters.catches, counters.casts, counters.eats, patrol.grid_steps, "navigation_error"
        )
    finally:
        stop_budget()
        if diagnostics is not None:
            scan_counts["active_ms"] = round(budget.total() * 1000)
        try:
            try:
                patrol.close(adapter)
            finally:
                adapter.release()
        finally:
            inference.close()
            if cpu_detector is not None:
                cpu_detector.close()
            if cpu_segmenter is not None:
                cpu_segmenter.close()
        finish_status = "completed" if completed and not runtime.stopped else "stopped"
        if not runtime.stopped and counters.telemetry_stop_reason in ("overlay_blocked", "network_disconnected"):
            finish_status = "interrupted"
        if not completed and not runtime.stopped and counters.telemetry_stop_reason not in ("", "stopped"):
            recovery.failed(counters.stop_reason or counters.telemetry_stop_reason, rod)
        if recovery.counts:
            runtime.log(recovery.summary(), detail=True, after_stop=True)
            count("pond.recovery_attempts", recovery.counts.total())
            count("pond.recovery_successes", recovery.successes)
            count("pond.soft_restarts", recovery.restart_count)
        saved_stats = tracker.finish(
            status=finish_status,
            stop_reason=counters.stop_reason,
            casts=counters.casts,
            catches=counters.catches,
            gold_catches=counters.gold_catches,
            eats=counters.eats,
            escaped=counters.escaped,
            timeouts=counters.timeouts,
            fish=harvest_counts,
        )
        if saved_stats is False and (counters.casts or counters.catches):
            runtime.log("[鱼塘异常] 统计写入未确认，请检查本地存储。", after_stop=True)
        if diagnostics is not None:
            # Local profile: aim includes detection; paired scans time segmentation inside detection.
            for name, value in scan_counts.items():
                count(f"pond.{name}", value)
            count("pond.catches", counters.catches)
            count("pond.aim_cancels", counters.aim_cancels)
            count("pond.escaped", counters.escaped)
            count("pond.misses", counters.misses)
            for stage in (
                "guard", "segment", "detect", "patrol_plan", "pond_guide", "school", "shore", "aim", "return",
                "cast", "bite_wait", "reel", "eat", "capture", "recognition",
            ):
                count(f"pond.{stage}_ms", round(budget.get(stage) * 1000))
        _emit_inland_telemetry(
            counters,
            runtime=runtime,
            patrol=patrol,
            budget=budget,
            target_quality=target_quality,
            cast_strategy_key=cast_strategy.key,
            route_end_mode=route_end_mode,
            enable_sprint=enable_sprint,
            line_model=active_line_model,
            seg_backend=seg_backend,
        )
        if guide:
            elapsed = max(1.0, session_clock() - session_start)
            runtime.log(
                f"[鱼塘恢复] 丢线 {guide.losses} 次（{guide.losses * 3600 / elapsed:.1f}/小时），"
                f"恢复 {guide.successes} 次，失败 {int(guide.phase == Phase.FAILED)} 次，"
                f"成功平均 {guide.recovery_s / max(1, guide.successes):.2f}s，回线 {guide.return_successes}/{guide.returns}，"
                f"靠岸回线升级 {guide.return_escalations} 次，原地转身复核 {guide.facing_checks} 次，"
                f"2 秒内复发 {guide.quick_relapses} 次。",
                detail=True, after_stop=True,
            )
            if guide.attempts:
                ratios = "，".join(f"{s} {guide.outcomes[s]}/{n}" for s, n in guide.attempts.items())
                runtime.log(f"[鱼塘恢复] 策略成功/尝试：{ratios}。", detail=True, after_stop=True)
            if guide.route:
                route = guide.route
                route.flush(force=True)
                runtime.log(
                    f"[鱼塘记忆] 有效直行 {route.valid_seconds:.1f}s，闭环 {route.laps} 圈，"
                    f"直角确认 {route.corners}/{route.bends}，历史匹配 {route.matches}/{route.comparisons}。",
                    detail=True, after_stop=True,
                )
        if patrol.sprint_starts:
            runtime.log(
                f"鱼塘奔跑：开启 {patrol.sprint_starts} 次，不足 1 秒退出 {patrol.short_sprints} 次。",
                detail=True, after_stop=True,
            )
        if scan_counts["frames"]:
            runtime.log(
                f"鱼塘巡逻：{scan_counts['frames']} 帧，平均截图至筛选 {1000 * scan_seconds / scan_counts['frames']:.0f}ms，"
                f"检出 {scan_counts['detected']}，品质/范围/跳过区过滤 {scan_counts['filtered']}，"
                f"不可达 {scan_counts['outside']}，复查失败 {scan_counts['unconfirmed']}，冷却扫描 {scan_counts['cooldown']} 帧。",
                detail=True,
            )
        if runtime.stopped or counters.telemetry_stop_reason == "stopped":
            runtime.log(_summary("已停止"), after_stop=True)
        elif not completed:
            runtime.log(_summary("异常停止"))
        else:
            runtime.log(_summary("已完成"))


_POND_RUNNING = Lock()


@agent_action("maapetit.inland_lake_fishing")
class InlandLakeFishingAction(CustomAction):
    """CustomAction entry for white-line inland-lake patrol auto-fishing."""

    def run(self, context, argv) -> bool:
        runtime = Runtime(context)
        adapter = runtime._foreground_input()
        params = parse_custom_param(argv.custom_action_param)
        if not _POND_RUNNING.acquire(blocking=False):
            runtime.log("本 Agent 已在执行鱼塘任务，拒绝重复启动。")
            return False
        try:
            result = run_inland_lake_fishing(
                runtime, adapter, params, context=context,
                maa_task_id=getattr(getattr(argv, "task_detail", None), "task_id", None),
            )
            return bool(result.succeeded)
        finally:
            _POND_RUNNING.release()
