"""Inland lake fish detection, land-barrier filtering, and bobber localization helpers for 《星布谷地》(Petit Planet).

Combines the bundled YOLOv8n fish shadow detector (`FishDetectorAI`, `resource/model/fish/fish_det.onnx`)
with the lightweight 3-class inland semantic segmenter (`InlandSegmenterAI`,
`resource/model/inland/inland_seg.onnx`, outputting `land / white_line / inland_water`) while masking out
HUD overlays, the player sprite/nickname strip, and the white-line soil road directly beneath the player.
Also provides ray-based grass land-bridge / peninsula barrier rejection, asymmetric cast-ready gating
(tight upper window for sunken ponds, wide lower window leveraging downward camera pan), and real
red-and-white floating bobber detection inside the inland water mask.

Registration-free module safe to import from actions and unit tests.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
import math

import cv2
import numpy as np

from maapetit.agent.coastal_ai import FishDetection, FishPrediction, get_fish_detector
from maapetit.agent.coastal_vision import (
    PLAYER_SCREEN_CENTER,
    FishShadow,
    _fish_hud_mask,
    _has_nearby_bullseye_beacon,
    select_fish_shadows,
)
from maapetit.agent.img_types import Frame
from maapetit.agent.inland_ai import get_inland_segmenter
from maapetit.agent.tree_chopping_line import detect_route_line
from maapetit.agent.tree_chopping_vision import PLAYER_TILE_CENTER_XY, build_player_sprite_mask

INLAND_FISH_MIN_Y: float = 115.0
INLAND_FISH_MAX_DIST_PX: float = 560.0
INLAND_READY_MIN_Y: float = 255.0
INLAND_READY_MAX_DIST_PX: float = 355.0
INLAND_SIDE_READY_MIN_Y: float = 275.0
INLAND_SIDE_READY_MAX_DIST_PX: float = 395.0
INLAND_LOWER_READY_MIN_Y: float = 430.0
INLAND_LOWER_READY_MAX_DIST_PX: float = 520.0
INLAND_BOTTOM_FIRST_Y_WEIGHT: float = 1.5

INLAND_AI_CONF_FISH: float = 0.30
INLAND_AI_EDGE_CONF_FISH: float = 0.26
INLAND_AI_CONF_GOLD: float = 0.36
INLAND_AI_ESCAPE_CONF_FISH: float = 0.22
INLAND_MIN_WATER_PX: int = 2000
INLAND_WATER_MAX_DIST_PX: float = 28.0
INLAND_LAND_BARRIER_MAX_SPAN_PX: float = 180.0
_BARRIER_RAY_SAMPLES: int = 32

SKIP_ZONE_RADIUS_PX: float = 40.0
SKIP_ZONE_TTL_S: float = 14.0
SKIP_ZONE_OUT_OF_RANGE_TTL_S: float = 8.0
AHEAD_CANCEL_HALF_W_PX: float = 90.0
AHEAD_CANCEL_MAX_Y_PX: float = 380.0


@dataclass(slots=True)
class FishCooldown:
    cx: float
    cy: float
    expires_at: float
    is_gold: bool
    area_px: int
    match_radius: float = SKIP_ZONE_RADIUS_PX

    @classmethod
    def from_fish(cls, fish: FishShadow, expires_at: float, school: Sequence[FishShadow] = ()) -> FishCooldown:
        # Do not let a vanished target's cooldown jump onto a neighbour already visible before aiming.
        radius = SKIP_ZONE_RADIUS_PX
        for other in school:
            if other.is_gold == fish.is_gold and other.box != fish.box:
                radius = min(radius, math.hypot(other.cx - fish.cx, other.cy - fish.cy) / 2)
        return cls(fish.cx, fish.cy, expires_at, fish.is_gold, fish.area_px, radius)


# Coordinate-only entries are still accepted by the public filter and shift helpers.
SkipZone = FishCooldown | tuple[float, float, float]


def _zone_coordinates(zone: SkipZone) -> tuple[float, float, float]:
    if isinstance(zone, FishCooldown):
        return zone.cx, zone.cy, zone.expires_at
    return zone


def similar_inland_fish(reference: FishShadow | FishCooldown, fish: FishShadow) -> bool:
    return reference.is_gold == fish.is_gold and reference.area_px * 0.5 <= fish.area_px <= reference.area_px * 2.0


_ROAD_RADIUS = 24
_ROAD_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * _ROAD_RADIUS + 1,) * 2)


@lru_cache(maxsize=2)
def _player_exclusion(h: int, w: int, px: int, py: int) -> Frame:
    # Only fixed geometry is reusable. The quest HUD, road and water can change every frame.
    mask = build_player_sprite_mask(h, w)
    cv2.circle(mask, (px, py), 52, (255,), -1)
    mask[max(0, py - 128):max(0, py - 88), max(0, px - 72):min(w, px + 72)] = 255
    mask.flags.writeable = False
    return mask


@dataclass(slots=True, eq=False)
class _InlandExclusionMask:
    """Evaluate the original HUD + dilated road only at candidate centers, before NMS."""

    bgr: Frame
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER
    mask_route_line: bool = True
    water_mask: Frame | None = None
    _hud: Frame | None = field(default=None, init=False)
    _road: Frame | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        h, w = self.bgr.shape[:2]
        water = self.water_mask
        if water is not None:
            if water.ndim < 2 or not water.size:
                self.water_mask = None
            elif water.shape[:2] != (h, w):
                self.water_mask = cv2.resize(water, (w, h), interpolation=cv2.INTER_NEAREST)

    def __getitem__(self, yx: tuple[int, int]) -> int:
        h, w = self.bgr.shape[:2]
        if _player_exclusion(h, w, round(self.player_xy[0]), round(self.player_xy[1]))[yx]:
            return 255
        if self._hud is None:
            self._hud = _fish_hud_mask(self.bgr)
        if self._hud[yx]:
            return 255
        water = self.water_mask
        if not self.mask_route_line or (water is not None and water[yx] > 0):
            return 0
        if self._road is None:
            line = detect_route_line(self.bgr)
            if water is not None:
                line = line.copy()
                line[water > 0] = 0
            self._road = line
        # Crop the same 49x49 ellipse at image edges, without dilating the entire frame.
        y, x = yx
        top, left = y - _ROAD_RADIUS, x - _ROAD_RADIUS
        y0, x0 = max(0, top), max(0, left)
        y1, x1 = min(h, y + _ROAD_RADIUS + 1), min(w, x + _ROAD_RADIUS + 1)
        kernel = _ROAD_KERNEL[y0 - top:y1 - top, x0 - left:x1 - left]
        return 255 if np.any(cv2.bitwise_and(self._road[y0:y1, x0:x1], kernel)) else 0


def _classify_water_lighting(bgr: Frame, water_mask: Frame | None) -> tuple[bool, bool]:
    """Return `(is_warm_sunset, is_dim_night)` from pixels strictly inside `water_mask`."""
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0 or bgr.ndim != 3:
        return (False, False)
    h, w = bgr.shape[:2]
    wm = water_mask if water_mask.shape[:2] == (h, w) else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    # Subsample by 4x for <0.1 ms latency
    sub_mask = wm[::4, ::4] > 0
    if int(np.count_nonzero(sub_mask)) < 120:
        return (False, False)
    pix = bgr[::4, ::4][sub_mask]
    mean_b = float(pix[:, 0].mean())
    mean_g = float(pix[:, 1].mean())
    mean_r = float(pix[:, 2].mean())
    is_warm_sunset = mean_b < mean_g * 0.78 and mean_b < 72.0 and mean_g >= 30.0
    is_dim_night = max(mean_b, mean_g, mean_r) < 88.0
    return (is_warm_sunset, is_dim_night)


def clear_inland_water_for_empty_check(bgr: Frame, water_mask: Frame, bobber_xy: tuple[int, int]) -> bool:
    """Only trust an empty detection in well-lit, mostly open water around the bobber."""
    if bgr.ndim != 3 or water_mask.shape[:2] != bgr.shape[:2]:
        return False
    x, y = bobber_xy
    radius = 90
    if x < radius or y < radius or x + radius > bgr.shape[1] or y + radius > bgr.shape[0]:
        return False
    roi = np.s_[y - radius:y + radius, x - radius:x + radius]
    water = water_mask[roi]
    return np.count_nonzero(water) >= 0.80 * water.size and not any(_classify_water_lighting(bgr[roi], water))


def _water_lut(gain: float, blue_gain: float) -> Frame:
    values = np.arange(256, dtype=np.float32)
    return np.clip(values * gain + values[:, None] * blue_gain, 0, 255).astype(np.uint8)


_SUNSET_BLUE = _water_lut(1.45, 0.25)
_SUNSET_GREEN = _water_lut(1.25, 0.15)
_SUNSET_RED = _water_lut(0.72, 0.15)
_NIGHT = np.clip(np.arange(256, dtype=np.float32) * 1.42 + 14, 0, 255).astype(np.uint8)


def _normalize_water_for_fish_det(bgr: Frame, *, is_warm_sunset: bool) -> Frame:
    """Keep the original float32 truncation without full-frame float buffers."""
    if not is_warm_sunset:
        return cv2.LUT(bgr, _NIGHT)
    b, g, r = cv2.split(bgr)
    # Integer remap is an exact two-channel lookup, parallelized by OpenCV.
    gb = cv2.merge((g, b)).astype(np.int16)
    rb = cv2.merge((r, b)).astype(np.int16)
    empty = np.empty((0, 0), np.uint16)  # No fractional coordinates for nearest-neighbor lookup.
    return cv2.merge((
        cv2.remap(_SUNSET_BLUE, gb, empty, cv2.INTER_NEAREST),
        cv2.remap(_SUNSET_GREEN, gb, empty, cv2.INTER_NEAREST),
        cv2.remap(_SUNSET_RED, rb, empty, cv2.INTER_NEAREST),
    ))


def at_inland_frame_edge(cx: float, cy: float) -> bool:
    """Outer strips where the pond runs into the side and bottom HUD."""
    return abs(cx - PLAYER_SCREEN_CENTER[0]) >= 420 or cy >= 600


def detect_inland_fish_shadows(
    bgr: Frame,
    *,
    conf_fish: float = INLAND_AI_CONF_FISH,
    conf_gold: float = INLAND_AI_CONF_GOLD,
    max_y: int | None = None,
    player_xy: tuple[float, float] = PLAYER_SCREEN_CENTER,
    exclude_xy: tuple[float, float] | None = None,
    mask_route_line: bool = True,
    water_mask: Frame | None = None,
    use_inland_seg: bool = True,
    prediction: FishPrediction | None = None,
    diagnostics: Counter[str] | None = None,
) -> list[FishShadow]:
    """Detect fish shadows and gold-rimmed fish on an inland lake (using `inland_seg` water mask if present)."""
    fish_ai = get_fish_detector()
    if fish_ai is None or bgr.size == 0:
        return []

    eff_water = water_mask
    if eff_water is None and use_inland_seg:
        seg = get_inland_segmenter()
        if seg is not None:
            seg_res = seg.segment(bgr)
            if seg_res is not None and seg_res.water_px >= INLAND_MIN_WATER_PX:
                eff_water = seg_res.water_mask

    hud_and_land = _InlandExclusionMask(
        bgr,
        player_xy=player_xy,
        mask_route_line=mask_route_line,
        water_mask=eff_water,
    )
    eff_max_y = int(bgr.shape[0]) if max_y is None else int(max_y)
    # Keep weak edge candidates from the same inference, not a second full-frame
    # scan. Unlike normal detections they must actually be on segmented water.
    edge_rescue = eff_water is not None and conf_fish == INLAND_AI_CONF_FISH

    def detect(img: Frame) -> list[FishDetection]:
        hits = fish_ai.detect(
            img,
            conf_fish=INLAND_AI_EDGE_CONF_FISH if edge_rescue else conf_fish,
            conf_gold=conf_gold,
            prediction=prediction if img is bgr else None,
            class_thresholds_before_nms=True,
            spatial_filters_before_nms=True,
            min_y=65,
            max_y=eff_max_y,
            hud_mask=hud_and_land,
            exclude_xy=exclude_xy,
            water_mask=eff_water,
            max_water_dist_px=INLAND_WATER_MAX_DIST_PX if eff_water is not None else None,
            pier_mask=None,
            player_xy=player_xy,
        )
        if not edge_rescue or eff_water is None:
            return hits
        return [
            d for d in hits if d.is_gold or d.confidence >= conf_fish
            or (at_inland_frame_edge(d.cx, d.cy) and eff_water[int(d.cy), int(d.cx)] > 0)
        ]

    ai_hits = detect(bgr)
    if diagnostics is not None:
        # These are post-NMS hits, not raw model proposals. Include all fishing phases.
        diagnostics["primary_hits"] += len(ai_hits)
    is_warm_sunset, is_dim_night = _classify_water_lighting(bgr, eff_water)
    if eff_water is not None and (is_warm_sunset or is_dim_night):
        norm_bgr = _normalize_water_for_fish_det(bgr, is_warm_sunset=is_warm_sunset)
        extra_hits = detect(norm_bgr)
        if diagnostics is not None:
            diagnostics["extra_passes"] += 1
            diagnostics["extra_hits"] += len(extra_hits)
        # Match between passes only. Nearby disjoint boxes and two separate fish
        # from one pass are not duplicates. Resolve the closest pairs first.
        pairs: list[tuple[float, int, int]] = []
        for i, primary in enumerate(ai_hits):
            for j, extra in enumerate(extra_hits):
                dx, dy = abs(primary.cx - extra.cx), abs(primary.cy - extra.cy)
                if 2 * dx >= primary.box[2] + extra.box[2] or 2 * dy >= primary.box[3] + extra.box[3]:
                    continue
                distance = math.hypot(dx, dy)
                if distance <= 38.0:
                    pairs.append((distance, i, j))
        used_primary: set[int] = set()
        used_extra: set[int] = set()
        for _, i, j in sorted(pairs):
            if i in used_primary or j in used_extra:
                continue
            used_primary.add(i)
            used_extra.add(j)
            if diagnostics is not None:
                diagnostics["extra_merged"] += 1
                diagnostics["extra_cross_grade"] += int(extra_hits[j].is_gold != ai_hits[i].is_gold)
            if extra_hits[j].confidence > ai_hits[i].confidence:
                ai_hits[i] = extra_hits[j]
        ai_hits.extend(hit for j, hit in enumerate(extra_hits) if j not in used_extra)

    if not ai_hits:
        return []

    hsv_ai = (
        cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        if any(d.is_gold and max(d.box[2], d.box[3]) <= 45 for d in ai_hits)
        else None
    )
    filtered: list[FishShadow] = []
    for d in ai_hits:
        if (
            d.is_gold
            and hsv_ai is not None
            and max(d.box[2], d.box[3]) <= 45
            and _has_nearby_bullseye_beacon(
                hsv_ai[:, :, 0], hsv_ai[:, :, 1], hsv_ai[:, :, 2], d.cx, d.cy
            )
        ):
            continue
        filtered.append(
            FishShadow(
                cx=d.cx,
                cy=d.cy,
                area_px=d.area_px,
                peak_contrast=round(d.confidence * 100.0, 1),
                box=d.box,
                dist_to_player=d.dist_to_player,
                is_gold=d.is_gold,
                source="ai_gold" if d.is_gold else "ai_fish",
            )
        )
    if diagnostics is not None:
        diagnostics["reject_beacon"] += len(ai_hits) - len(filtered)
    return filtered


def _inland_cast_priority_key(fish: FishShadow, *, prioritize_gold: bool) -> tuple[int, float, float]:
    """Rank ready inland fish bottom-to-top within each quality tier.

    Patrol always advances upward (`-y`), so fish lower on screen (larger `cy`) will scroll out
    of view first if we step forward, whereas fish higher on screen lie along our upcoming path.
    """
    tier = 0 if (prioritize_gold and fish.is_gold) else 1
    score = float(fish.dist_to_player) - float(fish.cy) * INLAND_BOTTOM_FIRST_Y_WEIGHT
    return (tier, score, float(fish.dist_to_player))


def filter_castable_inland_fishes(
    fishes: Sequence[FishShadow],
    *,
    target_quality: str = "all",
    skip_zones: Iterable[SkipZone] = (),
    now: float = 0.0,
    skip_radius_px: float = SKIP_ZONE_RADIUS_PX,
    diagnostics: Counter[str] | None = None,
) -> list[FishShadow]:
    """Suppress at most one compatible shadow per failure, then rank castable fish bottom-to-top."""
    ranked = select_fish_shadows(list(fishes), target_quality=target_quality)
    blocked: set[int] = set()
    for zone in skip_zones:
        zx, zy, expires_at = _zone_coordinates(zone)
        if expires_at <= now:
            continue
        nearest = None
        best = min(zone.match_radius, skip_radius_px) if isinstance(zone, FishCooldown) else skip_radius_px
        for i, fish in enumerate(ranked):
            if i in blocked:
                continue
            if isinstance(zone, FishCooldown) and not similar_inland_fish(zone, fish):
                continue
            distance = math.hypot(fish.cx - zx, fish.cy - zy)
            if distance <= best:
                nearest, best = i, distance
        if nearest is not None:
            blocked.add(nearest)
            if isinstance(zone, FishCooldown):
                zone.cx, zone.cy = ranked[nearest].cx, ranked[nearest].cy
    kept = [
        fish for i, fish in enumerate(ranked)
        if i not in blocked and fish.cy >= INLAND_FISH_MIN_Y and fish.dist_to_player <= INLAND_FISH_MAX_DIST_PX
    ]
    if diagnostics is not None:
        # Attribute each rejection once, in the same order as the actual filters.
        diagnostics["reject_quality"] += len(fishes) - len(ranked)
        diagnostics["reject_cooldown"] += len(blocked)
        diagnostics["reject_range"] += len(ranked) - len(blocked) - len(kept)
    prioritize_gold = str(target_quality or "all").strip().lower() == "gold_priority"
    kept.sort(key=lambda f: _inland_cast_priority_key(f, prioritize_gold=prioritize_gold))
    return kept


def is_fish_separated_by_land_barrier(
    fish: FishShadow,
    water_mask: Frame | None,
    *,
    player_xy: tuple[float, float] = (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1])),
) -> bool:
    """Return True when a grass bridge or wide land peninsula separates the player from `fish`'s pond.

    Checks the straight ray from `player_xy` to `(fish.cx, fish.cy)` against `water_mask`:
    1. Water -> Land (>= 3 consecutive samples) -> Water crossing: a land bridge between two ponds.
    2. Wide initial land span (> 180 px before first water): the fish sits in the *next* pond ahead
       across a peninsula rather than in the pond immediately beside the player.
    """
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return False
    h, w = water_mask.shape[:2]
    px, py = float(player_xy[0]), float(player_xy[1])
    fx, fy = float(fish.cx), float(fish.cy)
    total_dist = math.hypot(fx - px, fy - py)
    if total_dist < 60.0:
        return False

    samples: list[bool] = []
    for i in range(_BARRIER_RAY_SAMPLES):
        t = 0.06 + (0.90 * i / max(1, _BARRIER_RAY_SAMPLES - 1))
        sx = int(round((px + (fx - px) * t) * w / 1280.0))
        sy = int(round((py + (fy - py) * t) * h / 720.0))
        x0, x1 = max(0, sx - 2), min(w, sx + 3)
        y0, y1 = max(0, sy - 2), min(h, sy + 3)
        if x1 <= x0 or y1 <= y0:
            samples.append(False)
            continue
        samples.append(bool(np.any(water_mask[y0:y1, x0:x1] > 0)))

    # 1. Detect water -> land (>=3) -> water crossing (land bridge separating two ponds).
    state = 0  # 0=init_land, 1=first_water, 2=mid_land
    w1_run = 0
    land_run = 0
    w2_run = 0
    for in_w in samples:
        if state == 0:
            if in_w:
                w1_run += 1
                if w1_run >= 2:
                    state = 1
            else:
                w1_run = 0
        elif state == 1:
            if not in_w:
                land_run += 1
                if land_run >= 3:
                    state = 2
            else:
                land_run = 0
        else:
            if in_w:
                w2_run += 1
                if w2_run >= 2:
                    return True
            else:
                w2_run = 0

    # 2. Detect wide land peninsula separating player from the next pond ahead.
    first_w_idx = next((idx for idx, v in enumerate(samples) if v), None)
    if first_w_idx is None:
        # The last ray sample is at 96%. A close fish can sit just inside the water lip.
        x, y = round(fx * w / 1280), round(fy * h / 720)
        return not (total_dist <= INLAND_LAND_BARRIER_MAX_SPAN_PX
                    and 0 <= x < w and 0 <= y < h and water_mask[y, x] > 0)
    first_t = 0.06 + (0.90 * first_w_idx / max(1, _BARRIER_RAY_SAMPLES - 1))
    land_span_px = first_t * total_dist
    if land_span_px > INLAND_LAND_BARRIER_MAX_SPAN_PX:
        return True
    return False


def inland_cast_limit_px(y: float) -> float:
    """Safe casting radius in the current camera band; negative above the sunken-pond limit."""
    if y >= INLAND_LOWER_READY_MIN_Y:
        return INLAND_LOWER_READY_MAX_DIST_PX
    if y >= INLAND_SIDE_READY_MIN_Y:
        return INLAND_SIDE_READY_MAX_DIST_PX
    return INLAND_READY_MAX_DIST_PX if y >= INLAND_READY_MIN_Y else -1.0


def is_ready_to_cast_inland(fish: FishShadow, *, water_mask: Frame | None = None) -> bool:
    return fish.dist_to_player <= inland_cast_limit_px(fish.cy) and not is_fish_separated_by_land_barrier(fish, water_mask)


def inland_cancel_cooldown_s(cancel_reason: str | None) -> float:
    """Briefly avoid sprinting after a cancellation without blocking other targets."""
    if cancel_reason in ("out_of_range", "on_target_miss"):
        return 2.2
    if cancel_reason in ("no_reticle", "target_lost"):
        return 1.4
    return 1.8


def infer_cancel_hint(target: FishShadow) -> tuple[str | None, str | None]:
    """Infer `(ocean_side, cancel_direction)` so a cancelled aim pulls the reticle back onto the white-line bank."""
    px = float(PLAYER_SCREEN_CENTER[0])
    if abs(target.cx - px) < AHEAD_CANCEL_HALF_W_PX and target.cy < AHEAD_CANCEL_MAX_Y_PX:
        return (None, "down")
    return ("left" if target.cx < px else "right", None)


def detect_inland_bobber(
    bgr: Frame,
    water_mask: Frame | None,
) -> tuple[int, int] | None:
    """Locate the floating red-and-white fishing bobber inside `water_mask` (returns `(cx, cy)` or `None`).

    Used during `wait_for_bite` so escape detection anchors on the *actual* bobber in the water
    even if a false-positive reticle hit produced a drifted `drop_xy`.
    """
    if bgr.ndim != 3 or bgr.size == 0 or water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return None
    h, w = bgr.shape[:2]
    wm = water_mask if water_mask.shape[:2] == (h, w) else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    wm_roi = wm.copy()
    wm_roi[: int(round(h * 110.0 / 720.0)), :] = 0
    wm_roi[int(round(h * 635.0 / 720.0)) :, :] = 0
    wm_roi[:, : int(round(w * 160.0 / 1280.0))] = 0
    wm_roi[:, int(round(w * 1160.0 / 1280.0)) :] = 0
    # Exclude bottom-right [Z] food & [Tab] tool HUD slots so food icons never match as a bobber.
    wm_roi[int(round(h * 525.0 / 720.0)) :, int(round(w * 1005.0 / 1280.0)) :] = 0
    # Exclude the character sprite & hands/cuffs so pinkish sleeves near the bank never match as a bobber.
    player_excl = build_player_sprite_mask(h, w).copy()
    pcx = int(round(float(PLAYER_TILE_CENTER_XY[0]) * w / 1280.0))
    pcy = int(round(float(PLAYER_TILE_CENTER_XY[1]) * h / 720.0))
    cv2.circle(player_excl, (pcx, pcy), int(round(78.0 * min(w / 1280.0, h / 720.0))), (255,), -1)
    wm_roi[player_excl > 0] = 0
    if int(np.count_nonzero(wm_roi)) < 1500:
        return None

    # Dilate moderately so a small non-water cutout right on the bobber stays included, without reaching shore/player.
    wm_dilated = cv2.dilate(wm_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
    wm_dilated[player_excl > 0] = 0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red = (
        ((h_ch <= 15) | (h_ch >= 166))
        & (s_ch >= 75)
        & (v_ch >= 85)
        & (wm_dilated > 0)
    ).astype(np.uint8) * 255
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    num, _labels, stats, centroids = cv2.connectedComponentsWithStats(red)

    best_xy: tuple[int, int] | None = None
    best_score = 0.0
    for lbl in range(1, num):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if not (35 <= area <= 380 and 6 <= bw <= 30 and 6 <= bh <= 30):
            continue
        if max(bw, bh) / max(1.0, float(min(bw, bh))) > 2.2:
            continue
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        ix, iy = int(round(cx)), int(round(cy))
        x0, x1 = max(0, ix - 56), min(w, ix + 57)
        y0, y1 = max(0, iy - 56), min(h, iy + 57)
        water_ring = float(np.mean(wm_roi[y0:y1, x0:x1] > 0))
        if water_ring < 0.52:
            continue
        # Require open water on all 4 cardinal sides so a character sleeve/hand at the bank edge never matches.
        sides_in_water = 0
        for sx0, sx1, sy0, sy1 in (
            (max(0, ix - 56), max(0, ix - 14), max(0, iy - 18), min(h, iy + 19)),
            (min(w, ix + 14), min(w, ix + 56), max(0, iy - 18), min(h, iy + 19)),
            (max(0, ix - 18), min(w, ix + 19), max(0, iy - 56), max(0, iy - 14)),
            (max(0, ix - 18), min(w, ix + 19), min(h, iy + 14), min(h, iy + 56)),
        ):
            if sx1 > sx0 and sy1 > sy0 and float(np.mean(wm_roi[sy0:sy1, sx0:sx1] > 0)) >= 0.22:
                sides_in_water += 1
        if sides_in_water < 4:
            continue
        lx0, lx1 = max(0, int(cx) - 24), min(w, int(cx) + 25)
        ly0, ly1 = max(0, int(cy) - 24), min(h, int(cy) + 25)
        white_px = int(np.count_nonzero((s_ch[ly0:ly1, lx0:lx1] <= 70) & (v_ch[ly0:ly1, lx0:lx1] >= 155)))
        if white_px < 40:
            continue
        score = min(float(area), 180.0) + min(float(white_px), 240.0) + water_ring * 120.0
        if score > best_score:
            best_score = score
            best_xy = (int(round(cx)), int(round(cy)))
    return best_xy


def shift_skip_zones(
    zones: list[SkipZone],
    *,
    shift_dx: float = 0.0,
    shift_dy: float = 0.0,
    now: float = 0.0,
) -> list[SkipZone]:
    """Translate active skip zones by on-screen ground motion and prune expired / off-screen entries."""
    kept: list[SkipZone] = []
    for zone in zones:
        zx, zy, exp = _zone_coordinates(zone)
        if exp <= now:
            continue
        nx = zx + float(shift_dx)
        ny = zy + float(shift_dy)
        if -80.0 <= nx <= 1360.0 and -40.0 <= ny <= 740.0:
            kept.append(replace(zone, cx=nx, cy=ny) if isinstance(zone, FishCooldown) else (nx, ny, exp))
    return kept
