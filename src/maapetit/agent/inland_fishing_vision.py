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
from typing import Literal

import cv2
import numpy as np

from maapetit.agent.coastal_ai import FishDetection, FishDetectorAI, FishPrediction, get_fish_detector
from maapetit.agent.coastal_vision import (
    PLAYER_SCREEN_CENTER,
    FishShadow,
    _fish_hud_mask,
    _has_nearby_bullseye_beacon,
    select_fish_shadows,
)
from maapetit.agent.img_types import Frame
from maapetit.agent.inland_ai import InlandSegmenterAI, get_inland_segmenter
from maapetit.agent.tree_chopping_line import detect_route_line
from maapetit.agent.tree_chopping_vision import PLAYER_TILE_CENTER_XY, build_player_sprite_mask

INLAND_FISH_MIN_Y: float = 115.0
INLAND_FISH_MAX_DIST_PX: float = 560.0
INLAND_READY_MIN_Y: float = 255.0
INLAND_NEAR_BANK_MIN_Y: float = 200.0
INLAND_NEAR_BANK_MAX_DIST_PX: float = 270.0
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
_BARRIER_T = 0.06 + 0.90 * np.arange(_BARRIER_RAY_SAMPLES) / (_BARRIER_RAY_SAMPLES - 1)
_BARRIER_OFFSETS = np.arange(-2, 3)

SKIP_ZONE_RADIUS_PX: float = 40.0
SKIP_ZONE_TTL_S: float = 14.0
SKIP_ZONE_OUT_OF_RANGE_TTL_S: float = 8.0
AHEAD_CANCEL_HALF_W_PX: float = 90.0
AHEAD_CANCEL_MAX_Y_PX: float = 380.0

# 浮漂周围水波纹：亮白色环带（低饱和、高亮度）落在浮漂外侧的窄环内。
_RIPPLE_INNER_RADIUS_PX: float = 14.0
_RIPPLE_OUTER_RADIUS_PX: float = 45.0
_RIPPLE_WHITE_S_MAX: int = 120
_RIPPLE_WHITE_V_MIN: int = 140
_RIPPLE_MIN_RATIO: float = 0.11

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


@dataclass(slots=True, eq=False)
class SunsetPreparation:
    """Last valid lighting hint plus one enhancement for a specific primary prediction."""

    expected: bool = False
    ready: tuple[FishPrediction, Frame, Frame] | None = None

    @staticmethod
    def prepare(bgr: Frame) -> tuple[Frame, Frame]:
        # The capture backend can overwrite the same array after scan() returns.
        source = bgr.copy()
        return source, _normalize_water_for_fish_det(source, is_warm_sunset=True)

    def take(self, bgr: Frame, prediction: FishPrediction | None) -> tuple[FishPrediction | None, Frame | None]:
        ready, self.ready = self.ready, None
        if ready is None:
            return prediction, None
        owner, source, enhanced = ready
        if prediction is not owner or owner.frame is not bgr:
            return None, None
        if bgr.dtype != source.dtype or not np.array_equal(bgr, source):
            return None, None  # Neither result is valid for a recycled buffer.
        return prediction, enhanced


def _classify_water_lighting(
    bgr: Frame, water_mask: Frame | None, sunset: SunsetPreparation | None = None,
) -> tuple[bool, bool]:
    """Return `(is_warm_sunset, is_dim_night)` from pixels strictly inside `water_mask`."""
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0 or bgr.ndim != 3:
        return (False, False)
    h, w = bgr.shape[:2]
    wm = water_mask if water_mask.shape[:2] == (h, w) else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    # Nearest-neighbour decimation is exactly [::4, ::4] on normalized
    # captures. Retain the same sampling origin for odd-sized crops.
    if h % 4 == 0 and w % 4 == 0 and h and w:
        size = (w // 4, h // 4)
        sub_mask = cv2.resize(wm, size, interpolation=cv2.INTER_NEAREST)
        pixels = cv2.resize(bgr, size, interpolation=cv2.INTER_NEAREST)
    else:
        sub_mask, pixels = wm[::4, ::4], bgr[::4, ::4]
    if sub_mask.dtype != np.uint8:
        sub_mask = (sub_mask > 0).astype(np.uint8)
    count = cv2.countNonZero(sub_mask)
    if count < 120:
        return (False, False)
    # Divide exact channel sums instead of multiplying by a rounded reciprocal
    # (cv2.mean can turn the night boundary of 88 into 87.99999999999999).
    b, g, r, _ = cv2.sumElems(cv2.bitwise_and(pixels, pixels, mask=sub_mask))
    mean_b, mean_g, mean_r = b / count, g / count, r / count
    is_warm_sunset = mean_b < mean_g * 0.78 and mean_b < 72.0 and mean_g >= 30.0
    is_dim_night = max(mean_b, mean_g, mean_r) < 88.0
    if sunset is not None:
        sunset.expected = is_warm_sunset
    return (is_warm_sunset, is_dim_night)


type FloatView = Literal["open", "bank", "uncertain", "shadow", "near_shadow"]
_FLOAT_KERNEL = np.ones((3, 3), np.uint8)


def _float_water_view(bgr: Frame, water_mask: Frame, bobber_xy: tuple[int, int]) -> FloatView:
    if bgr.ndim != 3 or water_mask.shape[:2] != bgr.shape[:2]:
        return "uncertain"
    x, y = bobber_xy
    radius = 90
    if x < radius or y < radius or x + radius > bgr.shape[1] or y + radius > bgr.shape[0]:
        return "uncertain"
    roi = np.s_[y - radius:y + radius, x - radius:x + radius]
    water = water_mask[roi]
    fraction = np.count_nonzero(water) / water.size
    if fraction < 0.65 or any(_classify_water_lighting(bgr[roi], water)):
        return "uncertain"
    if fraction >= 0.80:
        return "open"
    # A bank can clip the outer window, but not the immediate feeding area.
    core = water[50:130, 50:130]
    return "bank" if np.count_nonzero(core) >= 0.9 * core.size else "uncertain"


def clear_inland_water_for_empty_check(bgr: Frame, water_mask: Frame, bobber_xy: tuple[int, int]) -> bool:
    return _float_water_view(bgr, water_mask, bobber_xy) == "open"


@dataclass(slots=True)
class FloatWaterWatch:
    """Local shadows can veto a miss, never establish a bite or a cast target."""

    previous: Frame | None = None
    stationary: Frame | None = None
    observations: int = 0

    def inspect(
        self, bgr: Frame, water_mask: Frame, anchor: tuple[int, int], detected: Sequence[FishShadow] = (),
    ) -> FloatView:
        view = _float_water_view(bgr, water_mask, anchor)
        x, y = anchor
        radius = 144
        if (view == "uncertain" or x < radius or y < radius
                or x + radius > bgr.shape[1] or y + radius > bgr.shape[0]):
            self.previous = None
            return "uncertain"

        # Sample a fixed patch at half resolution. cvtColor owns its output even
        # when the capture backend reuses the same input buffer for every frame.
        roi = np.s_[y - radius:y + radius:2, x - radius:x + radius:2]
        gray = cv2.cvtColor(bgr[roi], cv2.COLOR_BGR2GRAY)
        previous, self.previous = self.previous, gray
        valid = cv2.erode(water_mask[roi], _FLOAT_KERNEL, iterations=2)
        cv2.circle(valid, (radius // 2, radius // 2), 11, (0,), -1)  # Bobber plus ripple rim.
        # Bright banks, highlights and the ripple rim must not turn ordinary
        # neighbouring water into a dark silhouette through the blur kernel.
        level = round(cv2.mean(gray, mask=valid)[0])
        background = np.minimum(gray, min(255, level + 8))
        background[valid == 0] = level
        contrast = cv2.subtract(cv2.blur(background, (25, 25)), gray)
        dark = contrast >= 14
        if previous is not None:
            # Weaker silhouettes need coherent darkening, not a global change of light.
            dark |= (contrast >= 5) & (cv2.subtract(previous, gray) >= 8)
        blobs = cv2.morphologyEx((dark & (valid > 0)).astype(np.uint8), cv2.MORPH_OPEN, _FLOAT_KERNEL)
        # Only absorb pixels present since the first observation. A fish that
        # arrives later and stops moving is not part of the initial background.
        if previous is None or self.stationary is None:
            self.stationary = blobs.copy()
            self.observations = 1
        else:
            self.stationary = cv2.bitwise_and(self.stationary, blobs)
            self.observations += 1
            if self.observations >= 4:
                blobs = cv2.subtract(blobs, self.stationary)
        if cv2.countNonZero(blobs) < 20:
            return view
        _, _, stats, centers = cv2.connectedComponentsWithStats(blobs)
        for component, center in zip(stats[1:], centers[1:]):
            if component[cv2.CC_STAT_AREA] < 20:
                continue
            dx, dy = 2 * center[0] - radius, 2 * center[1] - radius
            # A recognized silhouette already participates in the trajectory checks.
            if any(left <= x + dx <= left + w and top <= y + dy <= top + h
                   for left, top, w, h in (fish.box for fish in detected)):
                continue
            if _separated_by_land((x + dx, y + dy), water_mask, anchor):
                continue
            if math.hypot(dx, dy) <= 80:
                return "near_shadow"
            view = "shadow"
        return view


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
    detector: FishDetectorAI | None = None,
    tracked: Sequence[FishShadow] = (),
    diagnostics: Counter[str] | None = None,
    sunset: SunsetPreparation | None = None,
    inland_segmenter: InlandSegmenterAI | None = None,
) -> list[FishShadow]:
    """Detect fish shadows and gold-rimmed fish on an inland lake (using `inland_seg` water mask if present)."""
    prepared = None
    if sunset is not None:
        prediction, prepared = sunset.take(bgr, prediction)
    fish_ai = detector if detector is not None else get_fish_detector()
    if fish_ai is None or bgr.size == 0:
        return []

    eff_water = water_mask
    if eff_water is None and use_inland_seg:
        seg = inland_segmenter if inland_segmenter is not None else get_inland_segmenter()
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
    # Reuse weak proposals from this inference. Away from the frame edges
    # they may only continue a known, similarly sized fish on actual water.
    rescue = eff_water is not None and conf_fish == INLAND_AI_CONF_FISH

    def detect(img: Frame) -> list[FishDetection]:
        hits = fish_ai.detect(
            img,
            conf_fish=INLAND_AI_EDGE_CONF_FISH if rescue else conf_fish,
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
        if not rescue or eff_water is None:
            return hits
        return [
            d for d in hits if d.is_gold or d.confidence >= conf_fish
            or (eff_water[int(d.cy), int(d.cx)] > 0 and (
                at_inland_frame_edge(d.cx, d.cy) or any(
                    not prev.is_gold and prev.area_px * 0.5 <= d.area_px <= prev.area_px * 2.0
                    and math.hypot(prev.cx - d.cx, prev.cy - d.cy) <= 45.0
                    for prev in tracked
                )
            ))
        ]

    ai_hits = detect(bgr)
    if diagnostics is not None:
        # These are post-NMS hits, not raw model proposals. Include all fishing phases.
        diagnostics["primary_hits"] += len(ai_hits)
    is_warm_sunset, is_dim_night = _classify_water_lighting(bgr, eff_water, sunset)
    if eff_water is not None and (is_warm_sunset or is_dim_night):
        norm_bgr = prepared if is_warm_sunset and prepared is not None else _normalize_water_for_fish_det(
            bgr, is_warm_sunset=is_warm_sunset,
        )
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
    return _separated_by_land((fish.cx, fish.cy), water_mask, player_xy)


def _separated_by_land(
    target_xy: tuple[float, float], water_mask: Frame | None, player_xy: tuple[float, float],
    *, require_near_bank: bool = False,
) -> bool:
    if water_mask is None or water_mask.ndim < 2 or water_mask.size == 0:
        return require_near_bank
    h, w = water_mask.shape[:2]
    px, py = player_xy
    fx, fy = target_xy
    total_dist = math.hypot(fx - px, fy - py)
    if total_dist < 60.0:
        return False

    # Gather all 32 five-pixel neighbourhoods at once. Clipping only
    # duplicates edge samples within a patch, which does not affect any().
    sx = np.rint((px + (fx - px) * _BARRIER_T) * w / 1280.0).astype(np.intp)
    sy = np.rint((py + (fy - py) * _BARRIER_T) * h / 720.0).astype(np.intp)
    valid = (sx >= -2) & (sx < w + 2) & (sy >= -2) & (sy < h + 2)
    xs = np.clip(sx[:, None] + _BARRIER_OFFSETS, 0, w - 1)
    ys = np.clip(sy[:, None] + _BARRIER_OFFSETS, 0, h - 1)
    patches = water_mask[ys[:, :, None], xs[:, None, :]]
    samples = valid & (patches > 0).any(axis=(1, 2))
    if require_near_bank and np.count_nonzero(samples) < 0.75 * _BARRIER_RAY_SAMPLES:
        return True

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
    first_t = float(_BARRIER_T[first_w_idx])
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
    if fish.cy >= INLAND_READY_MIN_Y:
        return fish.dist_to_player <= inland_cast_limit_px(fish.cy) and not is_fish_separated_by_land_barrier(fish, water_mask)

    # A fish straight ahead can be high on screen even at the near bank. Keep
    # the normal cut-off unless the centre and most of the ray are in water.
    if (fish.cy < INLAND_NEAR_BANK_MIN_Y or fish.dist_to_player > INLAND_NEAR_BANK_MAX_DIST_PX
            or water_mask is None or water_mask.ndim != 2 or not water_mask.size):
        return False
    h, w = water_mask.shape
    x, y = round(fish.cx * w / 1280), round(fish.cy * h / 720)
    if not (0 <= x < w and 0 <= y < h and water_mask[y, x] > 0):
        return False
    return not _separated_by_land((fish.cx, fish.cy), water_mask, PLAYER_TILE_CENTER_XY, require_near_bank=True)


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
    # Mask the HUD (including food/tool slots) and the player's sleeves.
    wm_roi = wm.copy()
    wm_roi[:round(h * 110 / 720)] = 0
    wm_roi[round(h * 635 / 720):] = 0
    wm_roi[:, :round(w * 160 / 1280)] = 0
    wm_roi[:, round(w * 1160 / 1280):] = 0
    wm_roi[round(h * 525 / 720):, round(w * 1005 / 1280):] = 0
    player_excl = build_player_sprite_mask(h, w)
    pcx = round(PLAYER_TILE_CENTER_XY[0] * w / 1280)
    pcy = round(PLAYER_TILE_CENTER_XY[1] * h / 720)
    cv2.circle(player_excl, (pcx, pcy), round(78 * min(w / 1280, h / 720)), (255,), -1)
    wm_roi = cv2.subtract(wm_roi, player_excl)
    if cv2.countNonZero(wm_roi) < 1500:
        return None

    # Find red first. Only dilate water around actual candidates, including the
    # original 14px halo so a cutout in the mask cannot hide the float.
    x, y, width, height = cv2.boundingRect(wm_roi)
    left, top = max(0, x - 14), max(0, y - 14)
    region = np.s_[top:y + height + 14, left:x + width + 14]
    hsv = cv2.cvtColor(bgr[region], cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, np.array((0, 75, 85), np.uint8), np.array((15, 255, 255), np.uint8)),
        cv2.inRange(hsv, np.array((166, 75, 85), np.uint8), np.array((179, 255, 255), np.uint8)),
    )
    red = cv2.subtract(red, player_excl[region])
    x, y, width, height = cv2.boundingRect(red)
    if not width:
        return None
    rx, ry = max(0, x - 14), max(0, y - 14)
    crop = np.s_[ry:y + height + 14, rx:x + width + 14]
    red = red[crop]
    water = wm_roi[region][crop]
    if cv2.countNonZero(cv2.subtract(red, water)):
        dilated = cv2.dilate(water, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
        red = cv2.bitwise_and(red, red, mask=dilated)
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
        cx = float(centroids[lbl][0]) + rx + left
        cy = float(centroids[lbl][1]) + ry + top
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
        ring = cv2.cvtColor(bgr[ly0:ly1, lx0:lx1], cv2.COLOR_BGR2HSV)
        white = cv2.inRange(ring, np.array((0, 0, 155), np.uint8), np.array((179, 70, 255), np.uint8))
        white_px = cv2.countNonZero(white)
        if white_px < 40:
            continue
        score = min(float(area), 180.0) + min(float(white_px), 240.0) + water_ring * 120.0
        if score > best_score:
            best_score = score
            best_xy = (int(round(cx)), int(round(cy)))
    return best_xy


def detect_inland_bobber_ripple(
    bgr: Frame,
    water_mask: Frame | None,
    bobber_xy: tuple[int, int],
) -> bool:
    """Detect bright water-ripple rings around the floating bobber.

    The bobber itself is excluded by the inner radius; only bright, low-saturation
    pixels on water inside the surrounding annulus count toward the ripple score.
    """
    if (
        bgr.ndim != 3
        or bgr.size == 0
        or water_mask is None
        or water_mask.ndim != 2
        or water_mask.size == 0
    ):
        return False
    h, w = bgr.shape[:2]
    wm = (
        water_mask
        if water_mask.shape[:2] == (h, w)
        else cv2.resize(water_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    )
    scale = float(h) / 720.0
    rin = _RIPPLE_INNER_RADIUS_PX * scale
    rout = _RIPPLE_OUTER_RADIUS_PX * scale
    cx, cy = bobber_xy
    x0 = max(0, int(math.floor(cx - rout)))
    x1 = min(w, int(math.ceil(cx + rout)) + 1)
    y0 = max(0, int(math.floor(cy - rout)))
    y1 = min(h, int(math.ceil(cy + rout)) + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    roi = bgr[y0:y1, x0:x1]
    wm_roi = wm[y0:y1, x0:x1] > 0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    annulus = (dist2 >= rin * rin) & (dist2 <= rout * rout) & wm_roi
    total = int(np.count_nonzero(annulus))
    # A sliver of water or uniform glare is not evidence of a ripple.
    if total < max(64, 0.4 * math.pi * (rout * rout - rin * rin)):
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    white = (s <= _RIPPLE_WHITE_S_MAX) & (v >= _RIPPLE_WHITE_V_MIN) & annulus
    count = int(np.count_nonzero(white))
    return _RIPPLE_MIN_RATIO <= count / total < 0.75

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
