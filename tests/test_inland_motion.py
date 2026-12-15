from __future__ import annotations

import cv2
import numpy as np
import pytest

from maapetit.agent.inland_motion import Bank, GroundMotion, shoreline
from maapetit.agent.tree_chopping_vision import PLAYER_TILE_CENTER_XY

from .test_tree_chopping import _VirtualTileWorld


@pytest.mark.parametrize(("side", "size"), [(1, (1280, 720)), (-1, (1920, 1200))])
def test_shoreline_fits_horizontal_gap_and_signed_dx_dy_at_feet(side, size):
    x, y = PLAYER_TILE_CENTER_XY
    rows, cols = np.ogrid[:720, :1280]
    edge = x + side * 110 + (rows - y) / 4
    water = np.where(side * (cols - edge) >= 0, 255, 0).astype(np.uint8)
    mask = cv2.resize(water, size, interpolation=cv2.INTER_NEAREST)

    bank = shoreline(mask)

    assert isinstance(bank, Bank)
    assert bank.side == side
    assert bank.gap == pytest.approx(110, abs=2)
    assert bank.slope == pytest.approx(0.25, abs=0.02)


@pytest.mark.parametrize(("edge", "gap"), [(755, 115), (710, 70)])
def test_straight_right_bank_preserves_native_pixel_gap(edge, gap):
    mask = np.zeros((720, 1280), np.uint8)
    mask[:, edge:] = 255
    bank = shoreline(mask)
    assert bank is not None and bank.side == 1
    assert bank.gap == pytest.approx(gap)
    assert bank.slope == pytest.approx(0)


@pytest.mark.parametrize("case", ["both", "underfoot", "glint", "streaks", "short", "split", "far"])
def test_shoreline_needs_one_continuous_body_of_water_beside_the_feet(case):
    mask = np.zeros((720, 1280), np.uint8)
    mask[300:600, 740:] = 255
    if case == "both":
        mask[360:530, :400] = 255
    elif case == "underfoot":
        mask[300:600, 610:740] = 255
    elif case == "glint":
        mask[:, 758:] = 0
    elif case == "streaks":
        mask[::2] = 0
    elif case == "short":
        mask[:420] = mask[480:] = 0
    elif case == "split":
        mask[438:462] = 0
    elif case == "far":
        mask[400:] = 0

    assert shoreline(mask) is None


@pytest.mark.parametrize("boundary", ["corner", "steep", "no_land"])
def test_shoreline_rejects_unreliable_local_heading(boundary):
    x, y = PLAYER_TILE_CENTER_XY
    rows, cols = np.ogrid[:720, :1280]
    if boundary == "corner":
        edge = x + 95 + np.abs(rows - y)
    elif boundary == "steep":
        edge = x + 180 + (rows - y) * 2
    else:
        edge = x
    mask = np.broadcast_to(cols >= edge, (720, 1280)).astype(np.uint8)

    assert shoreline(mask) is None


def test_ground_motion_tracks_virtual_line_start_through_reused_capture_buffer():
    world = _VirtualTileWorld({(0, y): "path" for y in range(-7, 1)}, route_style="line")
    world._down(world.bindings.get("forward"))
    water = np.zeros((720, 1280), np.uint8)
    water[:, 755:] = 255
    motion = GroundMotion()
    frame = world.capture()
    assert motion.sample(frame, 0.0, water) is None
    travel = 0.0
    for tick in range(1, 5):
        world.wait(0.12)
        frame[:] = world.capture()
        measured = motion.sample(frame, 0.12 * tick, water)
        assert measured is not None
        step, seconds = measured
        assert seconds == pytest.approx(0.12)
        assert step == pytest.approx(19.35, abs=3)
        travel += step
    assert travel == pytest.approx(77.4, abs=4)


def test_ground_motion_ignores_moving_water_sprite_and_hud_on_still_land():
    motion = GroundMotion()
    water = np.zeros((720, 1280), np.uint8)
    water[:, 710:] = 255
    texture = np.random.default_rng(42).integers(0, 256, water.shape, dtype=np.uint8)
    scene = np.full_like(water, 130)
    moving = water.copy()
    moving[305:461, 590:700] = 255
    moving[:265, :380] = 255
    moving[520:, 955:] = 255
    for i in range(5):
        cv2.copyTo(np.roll(texture, 20 * i, axis=0), moving, scene)
        assert motion.sample(scene, i * 0.1, water) is None


def _grass(seed=17):
    patches = np.random.default_rng(seed).integers(30, 180, (180, 320), np.uint8)
    return cv2.resize(patches, (1280, 720))


def _shift(frame, *, dx=0, dy=0, yaw=0):
    affine = cv2.getRotationMatrix2D(PLAYER_TILE_CENTER_XY, yaw, 1.0)
    affine[:, 2] += (dx, dy)
    return cv2.warpAffine(frame, affine, (1280, 720), borderMode=cv2.BORDER_REFLECT)


@pytest.mark.parametrize(("dy", "yaw"), [(24, -2), (52, 3)])
def test_ground_motion_measures_at_feet_despite_yaw_and_asymmetric_texture(dy, yaw):
    motion = GroundMotion()
    water = np.zeros((720, 1280), np.uint8)
    water[:, 710:] = 255
    frame = _grass()
    after = _shift(frame, dy=dy, dx=4, yaw=yaw)
    assert motion.sample(frame, 1.0, water) is None
    measured = motion.sample(after, 1.12, water)
    assert measured is not None
    assert measured[0] == pytest.approx(dy, abs=3)


@pytest.mark.parametrize(
    "change",
    [{}, {"dy": 2}, {"dy": -26}, {"dy": 7, "dx": 26}, {"yaw": 3}, None],
    ids=["same", "jitter", "backward", "sideways", "turn", "cut"],
)
def test_ground_motion_reports_nothing_without_clear_forward_travel(change):
    motion = GroundMotion()
    frame = _grass()
    after = _grass(42) if change is None else _shift(frame, **change)
    assert motion.sample(frame, 4.0) is None
    assert motion.sample(after, 4.12) is None


def test_reset_discards_distance_and_time_across_an_interruption():
    motion = GroundMotion()
    frame = _grass()
    assert motion.sample(frame, 1.0) is None
    motion.reset()
    assert motion.sample(_shift(frame, dy=40), 9.0) is None
    measured = motion.sample(_shift(frame, dy=60), 9.15)
    assert measured is not None
    assert measured[0] == pytest.approx(20, abs=1)
    assert measured[1] == pytest.approx(0.15)


@pytest.mark.parametrize("now", [1.0, 0.9, float("nan")])
def test_ground_motion_requires_a_positive_interval(now):
    motion = GroundMotion()
    frame = _grass()
    assert motion.sample(frame, 1.0) is None
    assert motion.sample(_shift(frame, dy=20), now) is None


def test_ground_motion_rejects_one_small_animated_patch_on_still_ground():
    frame = np.full((720, 1280), 80, np.uint8)
    frame[220:268, 430:478] = _grass()[220:268, 430:478]
    motion = GroundMotion()
    assert motion.sample(frame, 1.0) is None
    assert motion.sample(_shift(frame, dy=25), 1.1) is None


@pytest.mark.parametrize("missing", ["frame", "mask"])
def test_blank_capture_breaks_the_ground_reference(missing):
    motion = GroundMotion()
    frame = _grass()
    empty = np.empty((0, 0), np.uint8)
    assert motion.sample(frame, 0.0) is None
    if missing == "frame":
        assert motion.sample(empty, 0.1) is None
    else:
        assert motion.sample(frame, 0.1, empty) is None
    assert motion.sample(_shift(frame, dy=32), 0.2) is None


def test_fullscreen_motion_uses_720p_pixels_with_a_lower_resolution_water_mask():
    water = np.zeros((270, 480), np.uint8)
    water[:, 280:] = 255
    frame = _grass()
    motion = GroundMotion()
    for tick in range(4):
        image = _shift(frame, dy=tick * 28, yaw=tick * 1.4)
        large = cv2.resize(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), (1920, 1200))
        step = motion.sample(large, 0.1 * tick, water)
        if tick == 0:
            assert step is None
        else:
            assert step is not None and step[0] == pytest.approx(28, abs=2)


def test_virtual_line_yaw_without_a_landmark_is_not_a_step():
    world = _VirtualTileWorld(
        {(0, y): "path" for y in range(-14, 3)}, route_style="line", enable_camera_yaw=True,
    )
    water = np.zeros((720, 1280), np.uint8)
    water[:, 710:] = 255
    motion = GroundMotion()
    for tick, angle in enumerate((8, 10, 12)):
        world.camera_yaw_deg = angle
        assert motion.sample(world.capture(), tick * 0.12, water) is None
