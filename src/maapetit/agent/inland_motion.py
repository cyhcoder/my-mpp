"""Local bank geometry and forward ground travel in 1280x720 patrol coordinates."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from maapetit.agent.img_types import Frame, MaskBool
from maapetit.agent.tree_chopping_vision import PLAYER_TILE_CENTER_XY, build_chop_hud_mask


@dataclass(frozen=True)
class Bank:
    """Water side (+1 right), horizontal gap at the feet and screen-space dx/dy."""

    side: int
    gap: float
    slope: float


def shoreline(water: Frame | None) -> Bank | None:
    """Fit the local land/water boundary in a narrow band around the feet."""
    if water is None or water.ndim != 2 or not water.size:
        return None
    px, py = PLAYER_TILE_CENTER_XY
    h = water.shape[0]
    strip = water[round((py - 72) * h / 720) : round((py + 72) * h / 720)]
    if not strip.size:
        return None
    # Preserve horizontal pixels. A bank needs roughly one tile of water behind it;
    # opening removes glints, and a mixed land/water row alone is not enough.
    binary = (strip > 0).astype(np.uint8) * 255
    band = cv2.resize(binary, (1280, 72), interpolation=cv2.INTER_LINEAR)
    opened = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((3, 95), np.uint8), borderValue=(0,))
    wet = opened >= 190
    left, right = wet[:, :px][:, ::-1], wet[:, px:]
    has_left = left.any()
    if has_left == right.any():
        return None
    side, half = (-1, left) if has_left else (1, right)
    # Require continuous support through the feet, not two banks across a land bridge.
    if not half[12:60].any(axis=1).all():
        return None
    rows = half.any(axis=1)
    dy = np.arange(-71, 72, 2)[rows]
    gap = half[rows].argmax(axis=1)
    slope, offset = np.polyfit(dy, gap, 1)
    if offset < 12 or abs(slope) > 1 or np.max(np.abs(gap - offset - slope * dy)) > 12:
        return None
    return Bank(side, float(offset), side * float(slope))


# Quarter-scale ROI (256,120)..(1024,632) keeps the start of the route below the character.
_X0, _Y0, _X1, _Y1 = 64, 30, 256, 158
_SIZE = (_X1 - _X0, _Y1 - _Y0)
_FEET = np.array(PLAYER_TILE_CENTER_XY, np.float32) / 4 - np.array((_X0, _Y0), np.float32)
_EXCLUDED = build_chop_hud_mask(180, 320)[_Y0:_Y1, _X0:_X1].copy()
_EXCLUDED[42:86, 74:118] = 255  # Animated sprite and held tool at (552,288)..(728,464).


def _ground_crop(image: Frame) -> Frame:
    h, w = image.shape[:2]
    return image[round(_Y0 * h / 180) : round(_Y1 * h / 180), round(_X0 * w / 320) : round(_X1 * w / 320)]


class GroundMotion:
    """Measure successive forward steps from the downward motion of the ground."""

    def __init__(self) -> None:
        self._previous: tuple[Frame, MaskBool, float] | None = None

    def reset(self) -> None:
        self._previous = None

    def sample(self, frame: Frame, now: float, water: Frame | None = None) -> tuple[float, float] | None:
        """Return (forward pixels, elapsed seconds) only for a visually verified step."""
        if (
            not math.isfinite(now) or frame.ndim not in (2, 3) or min(frame.shape[:2]) < 32
            or frame.dtype != np.uint8 or (frame.ndim == 3 and frame.shape[2] not in (3, 4))
            or (water is not None and (water.ndim != 2 or min(water.shape) < 8))
        ):
            self.reset()
            return None
        # A bilinear pre-pass avoids costly arbitrary-area resampling on native 16:10 frames.
        half = cv2.resize(_ground_crop(frame), (2 * _SIZE[0], 2 * _SIZE[1]), interpolation=cv2.INTER_LINEAR)
        small = cv2.resize(half, _SIZE, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        excluded = _EXCLUDED
        if water is not None:
            mask = _ground_crop(water).astype(np.uint8, copy=False)
            wet = cv2.resize(mask, _SIZE, interpolation=cv2.INTER_NEAREST)
            excluded = cv2.bitwise_or(excluded, wet)
        # Never track a corner synthesized by the cropped image's reflected border.
        land = cv2.dilate(excluded, np.ones((9, 9), np.uint8), borderValue=(255,)) == 0
        previous = self._previous
        self._previous = gray, land, now
        if previous is None:
            return None
        prev, prev_land, then = previous
        if now <= then or np.array_equal(prev, gray):
            return None
        points = cv2.goodFeaturesToTrack(
            prev, maxCorners=48, qualityLevel=0.015, minDistance=8, mask=prev_land.astype(np.uint8),
        )
        if points is None or len(points) < 2:
            return None
        found, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, points, np.empty_like(points), winSize=(15, 15))
        x, y = np.rint(found.reshape(-1, 2)).astype(int).T
        valid = (status.ravel() > 0) & (x >= 0) & (y >= 0) & (x < _SIZE[0]) & (y < _SIZE[1])
        valid[valid] &= land[y[valid], x[valid]]
        if np.count_nonzero(valid) < 2:
            return None
        # Measure at the feet, not at the centroid of a possibly one-sided patch of land.
        transform, inliers = cv2.estimateAffinePartial2D(
            points[valid] - _FEET, found[valid] - _FEET, ransacReprojThreshold=1.5, maxIters=100,
        )
        if transform is None or inliers is None:
            return None
        support = points[valid][inliers.ravel() > 0].reshape(-1, 2)
        if len(support) < max(len(points) / 3, len(inliers) / 2):
            return None
        # Even a sparse road end spans almost a tile; a lone moving sparkle does not.
        if np.ptp(support, axis=0).max() < 20:
            return None
        a, b = transform[0, :2]
        dx, dy = transform[:, 2] * 4
        if not (0.95 <= np.hypot(a, b) <= 1.05 and abs(b) <= 0.14):
            return None
        if not (5 <= dy <= 128 and abs(dx) <= 0.5 * dy + 3):
            return None
        return float(dy), now - then
