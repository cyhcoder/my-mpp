"""End-to-end pond replays through the real task, contour solver and input adapter."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from . import test_inland_lake_fishing as lake
from .test_tree_chopping import _VirtualTileWorld


def straight():
    return _VirtualTileWorld({(0, y): "path" for y in range(-8, 4)}, route_style="line")


def replay(world, **kwargs):
    return lake.InlandLakeFishingLoopTests()._run_world(
        world, params={"max_grid_steps": 5, "enable_sprint": False},
        aim_side_effect=None, fish_detector_fn=lambda _: [], **kwargs,
    )


@pytest.mark.parametrize(("yaw", "top", "period", "shadow"), [
    (0, 225, 1, False), (8, 245, 4, False), (-8, 245, 4, False), (0, 225, 1, True),
])
def test_walking_keeps_aligned_ribbons_across_sprite(yaw, top, period, shadow):
    from types import SimpleNamespace
    import numpy as np

    world = straight()
    world.enable_camera_yaw = True
    world.camera_yaw_deg = yaw
    render, move = world.capture, world.wait
    captures = 0

    def capture():
        nonlocal captures
        frame = render()
        if shadow:
            # The model misses both halves in shadow; only the soil-based fallback sees them.
            frame[frame[:, :, 0] == 238] = (104, 107, 110)
            frame[frame[:, :, 1] == 81] = (19, 44, 79)
            frame[frame[:, :, 1] == 146] = (24, 71, 30)
        captures += 1
        # Startup and two clear walking scans, then the animation covers the middle.
        if captures >= 5 and (captures - 5) % period == 0:
            frame[top:465, 575:705] = (35, 105, 92)
        return frame

    def segment(frame, **_):
        line = (frame[:, :, 0] == 238).astype(np.uint8) * 255
        line[:465] = 0  # The model only picked up the ribbon behind the player.
        return lake.InlandSegResult(line, np.zeros_like(line), int(np.count_nonzero(line)), 0)

    with (lake._patrol_clock(world) as clock, patch.object(world, "capture", side_effect=capture),
          patch.object(lake.ilf, "game_hour_now", return_value=12.0)):
        world.wait.side_effect = lambda s, **kw: (move(s, **kw), clock.sleep(s))
        result = replay(world, inland_segmenter=SimpleNamespace(backend="test", segment=segment))
    assert result.stop_reason == "max_steps_reached"
    assert len(world.forward_yaws) == 1
    assert world.wy < -2 and not world._active_key_codes


@pytest.mark.parametrize("model_has_rear", [True, False])
@pytest.mark.parametrize("scene", ["startup", "shifted", "water", "too_far", "no_rear", "grass", "bare_soil"])
def test_extended_sprite_gap_needs_the_same_dry_track(scene, model_has_rear):
    import numpy as np

    frame = straight().capture()
    top = 180 if scene == "too_far" else 225
    frame[top:465, 575:705] = (35, 105, 92)
    water = np.zeros(frame.shape[:2], np.uint8)
    if scene == "shifted":
        frame[465:] = np.roll(frame[465:], 50, axis=1)
    elif scene == "water":
        water[260:300, 580:700] = 255
    elif scene == "no_rear":
        frame[465:] = (32, 146, 120)
    elif scene == "grass":
        frame[top:305] = (32, 146, 120)
    elif scene == "bare_soil":
        frame[top:305, 590:691] = (32, 81, 133)
    rear = np.zeros_like(water)
    if model_has_rear:
        rear[470:, 630:651] = 255
    seg = lake.InlandSegResult(rear, water, int(np.count_nonzero(rear)), int(np.count_nonzero(water)))
    for fuse in (False, True):
        plan = lake.ilf._plan_pond_line(frame, seg, 0, tracking_straight=scene != "startup", fuse_cv_white_line=fuse)
        assert not plan.found or plan.at_dead_end


def _snow_lane(rear_y):
    import numpy as np

    # Snow and stripe have nearly the same colour. At the right edge of the
    # avatar a little more paint appears as the walking animation changes.
    frame = np.full((720, 1280, 3), (234, 187, 148), np.uint8)
    frame[:, 617:744] = (104, 78, 88)
    frame[:, 671:689] = (234, 188, 150)
    frame[305:rear_y, 605:691] = (110, 88, 130)
    frame[rear_y:457, 605:678] = (110, 88, 130)
    return frame


def test_snow_lane_does_not_lose_forward_line_to_short_tail_after_one_step():
    from types import SimpleNamespace
    import numpy as np

    world = straight()
    clear, moving = _snow_lane(390), _snow_lane(363)
    empty = np.zeros(clear.shape[:2], np.uint8)
    seg = lake.InlandSegResult(empty, empty, 0, 0)
    with (lake._patrol_clock(world), patch.object(lake.ilf, "game_hour_now", return_value=22.75),
          patch.object(world, "capture", side_effect=[clear] * 4 + [moving] * 55)):
        result = replay(world, inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: seg))
    assert result.stop_reason == "max_steps_reached"
    assert len(world.forward_yaws) == 1 and not world._active_key_codes
    assert abs(world.camera_yaw_deg) < 20


def test_snow_lane_keeps_visible_fish_on_the_first_short_tail_frame():
    from types import SimpleNamespace

    world = straight()
    clear, moving = _snow_lane(390), _snow_lane(363)
    seg = lake._right_bank(780)
    aims = []

    def aim(*_, **kwargs):
        aims.append((kwargs["initial_target"].cx, kwargs["direct_first_move"]))
        return lake.AimResult("hit_cast", world.capture(), drop_xy=(860, 410))

    with (lake._patrol_clock(world), patch.object(lake.ilf, "game_hour_now", return_value=22.75),
          patch.object(world, "capture", side_effect=[clear] * 4 + [moving] * 55)):
        result = lake.InlandLakeFishingLoopTests()._run_world(
            world, params={"max_grid_steps": 5, "max_catches": 1, "cast_strategy": "flick_cast"},
            inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: seg),
            fish_detector_fn=lambda frame: [lake._shadow(860, 410)] if frame is moving else [],
            aim_side_effect=aim, reel_side_effect=lambda *_a, **_kw: lake.CastCaught(name="test"),
        )
    assert aims == [(860, True)]
    assert result.succeeded and result.casts == result.catches == 1
    assert not world._active_key_codes


@pytest.mark.parametrize("block", ["end", "water", "other_lane"])
def test_snow_lane_short_tail_cannot_reconnect_to_an_unrelated_line(block):
    import numpy as np

    frame = _snow_lane(363)
    water = np.zeros(frame.shape[:2], np.uint8)
    if block == "end":
        frame[:305] = (234, 187, 148)
    elif block == "water":
        water[323:350, 610:740] = 255
    else:
        frame[:305] = np.roll(frame[:305], -65, axis=1)
    seg = lake.InlandSegResult(np.zeros_like(water), water, 0, int(np.count_nonzero(water)))
    plan = lake.ilf._plan_pond_line(frame, seg, 0, tracking_straight=True)
    assert not plan.found or plan.at_dead_end


def _snow_corner(sign, *, turning=False, crossing=False):
    import cv2
    import numpy as np

    # Only the far end of the stripe survives segmentation on a snowy bend.
    frame = np.full((720, 1280, 3), (234, 187, 148), np.uint8)
    points = [(990, 705), (665, 540), (915, 36)] if turning else [(836, 719), (625, 531), (1279, 96)]
    path = np.array(points, dtype=np.int32)
    path[:, 0] = 640 + sign * (path[:, 0] - 640)
    cv2.polylines(frame, [path], False, (104, 78, 88), 150)
    cv2.polylines(frame, [path], False, (234, 188, 150), 14)
    ai = np.zeros(frame.shape[:2], np.uint8)
    dx, y = (170, 245) if turning else (280, 335)
    cv2.line(ai, (640 + sign * dx, y), tuple(path[-1]), 255, 14)
    water = np.zeros_like(ai)
    if crossing:
        water[418:484, 609:672] = 255
    return frame, lake.InlandSegResult(ai, water, cv2.countNonZero(ai), cv2.countNonZero(water))


@pytest.mark.parametrize("sign", [-1, 1])
def test_snow_corner_prefers_near_dry_paint_over_distant_ai_fragment(sign):
    from maapetit.agent.inland_patrol import PatrolGuide

    frame, seg = _snow_corner(sign)
    plan = lake.ilf._plan_pond_line(frame, seg, sign)
    assert plan.found and not plan.at_dead_end and plan.dist_to_line_px <= 90
    assert plan.bearing_deg * sign > 55
    guide = PatrolGuide()
    guide.begin(0, "abrupt_end")
    assert not guide.observe(plan, 0.2, walking=False).yaw
    assert guide.observe(plan, 0.4, walking=False).yaw * sign > 0

    # The same arm must remain attached after the camera starts turning.
    frame, seg = _snow_corner(sign, turning=True)
    aligned = lake.ilf._plan_pond_line(frame, seg, sign)
    assert aligned.found and not aligned.at_dead_end and aligned.dist_to_line_px <= 90
    assert guide.observe(aligned, 0.6, walking=False).hold
    assert not guide.observe(aligned, 0.8, walking=False).hold
    guide.observe(aligned, 1.0, walking=True)
    guide.observe(aligned, 1.2, walking=True)
    assert not guide.searching

    frame, seg = _snow_corner(sign, crossing=True)
    across = lake.ilf._plan_pond_line(frame, seg, sign)
    assert not across.found or across.dist_to_line_px > 225


def _snowy_bank_view(yaw, sign=1, *, reflection=False):
    import cv2
    import numpy as np

    # A blue-white stripe on a wide, shaded dirt road. The segmenter sees
    # only its far end and mislabels the dark shoulder below it as water.
    yy, xx = np.indices((720, 1280), dtype=np.float32)
    offset = yy - 416 + sign * (xx - 640) * 0.135
    bgr = np.full((720, 1280, 3), (239, 191, 145), np.uint8)
    bgr[offset < -90] = (105, 94, 25)
    bgr[(offset >= -36) & (offset < 108)] = (86, 77, 97)
    bgr[np.abs(offset) < 6] = (224, 174, 123)
    water = ((offset < -90) | ((offset > 14) & (offset < 100))).astype(np.uint8) * 255
    stripe = ((np.abs(offset) < 6) & (sign * (xx - 640) < -300)).astype(np.uint8) * 255
    if reflection:
        water[offset < 100] = 255
        stripe.fill(0)

    rotation = cv2.getRotationMatrix2D((0, 0), yaw, 1)[:, :2]
    rotation[0, 1] /= 0.75
    rotation[1, 0] *= 0.75
    pivot = np.array([640, 450])
    matrix = np.column_stack((rotation, pivot - rotation @ pivot))

    def project(img):
        return cv2.warpAffine(img, matrix, (1280, 720), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

    frame, stripe, water = map(project, (bgr, stripe, water))
    frame[310:461, 610:670] = (101, 68, 101)
    return frame, lake.InlandSegResult(stripe, water, cv2.countNonZero(stripe), cv2.countNonZero(water))


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("angle", [0, 56])
def test_snow_bank_keeps_both_sideways_and_forward_line_without_changing_fishing_water(sign, angle):
    import numpy as np

    frame, seg = _snowy_bank_view(angle * sign, sign)
    water_before = seg.water_mask.copy()
    plan = lake.ilf._plan_pond_line(frame, seg, sign)
    assert plan.found and not plan.at_dead_end and plan.dist_to_line_px <= 90
    assert plan.reach_px >= 180
    assert 0 < sign * plan.bearing_deg < (85 if angle == 0 else 30)
    np.testing.assert_array_equal(seg.water_mask, water_before)


def test_snow_bank_short_rear_fragment_does_not_turn_away_from_a_long_forward_line():
    import cv2
    import numpy as np

    frame = straight().capture()
    stripe = np.zeros(frame.shape[:2], np.uint8)
    cv2.line(stripe, (670, 412), (695, 465), 255, 16)
    seg = lake.InlandSegResult(stripe, np.zeros_like(stripe), cv2.countNonZero(stripe), 0)
    plan = lake.ilf._plan_pond_line(frame, seg, 0)
    assert plan.found and not plan.at_dead_end and plan.reach_px > 300
    assert abs(plan.bearing_deg) < 5


def test_snow_bank_never_accepts_a_stripe_inside_water():
    frame, seg = _snowy_bank_view(0, reflection=True)
    assert not lake.ilf._plan_pond_line(frame, seg, 1).found


@pytest.mark.parametrize("sign", [-1, 1])
def test_snow_bank_startup_turns_to_the_forward_arm_and_keeps_walking(sign):
    from types import SimpleNamespace

    world = straight()
    world.enable_camera_yaw = True
    segmenter = SimpleNamespace(backend="test")

    def capture():
        frame, seg = _snowy_bank_view(world.camera_yaw_deg, sign)
        segmenter.segment = lambda *_a, **_kw: seg
        return frame

    with (lake._patrol_clock(world), patch.object(world, "capture", side_effect=capture),
          patch.object(lake.ilf, "game_hour_now", return_value=23.4)):
        result = replay(world, inland_segmenter=segmenter)
    assert result.stop_reason == "max_steps_reached"
    assert len(world.forward_yaws) == 1 and 40 < world.forward_yaws[0] * sign < 90
    assert not world._active_key_codes


def test_upper_pond_shadows_need_nearby_unbroken_water():
    import numpy as np

    fish = [lake._shadow(600, 220), lake._shadow(781, 205)]
    water = np.zeros((720, 1280), np.uint8)
    water[:415] = 255
    assert lake.ilf._patrol_targets(fish, water, True) == fish
    assert not lake.ilf._patrol_targets(fish, None, True)
    assert not lake.ilf._patrol_targets([lake._shadow(640, 170), lake._shadow(890, 210)], water, True)
    water[300:338] = 0  # A bridge separates the ponds.
    assert not lake.ilf._patrol_targets(fish, water, True)
    water[300:338] = 255
    water[350:] = 0  # Behind a broad bank, not standing at the water's edge.
    assert not lake.ilf._patrol_targets(fish, water, True)
    water[350:415] = 255
    water[180:245] = 0  # The reported centres themselves are on land.
    assert not lake.ilf._patrol_targets(fish, water, True)


def test_first_verified_frame_scans_fish_before_moving_on():
    from types import SimpleNamespace

    world = straight()
    clear = world.capture()
    blank = clear.copy()
    blank[:] = (32, 146, 120)
    sighting = clear.copy()
    bank = lake._right_bank(710)
    line = bank.white_line_mask.copy()
    line[:, 632:649] = 255
    visible = lake.InlandSegResult(line, bank.water_mask, 720 * 17, bank.water_px)
    # Two missing frames, then stationary confirmation and two trial steps.
    # The fish is visible only on the verified frame and its fresh confirmation.
    frames = [clear] * 4 + [blank] * 2 + [clear] * 3 + [sighting] * 2 + [clear] * 45
    segmenter = SimpleNamespace(backend="test", segment=lambda f, **kw: bank if f is blank else visible)

    def aim(*_, **kwargs):
        assert kwargs["initial_target"].cx == 860
        return lake.AimResult("hit_cast", clear, drop_xy=(860, 410))

    with lake._patrol_clock(world), patch.object(world, "capture", side_effect=frames):
        result = lake.InlandLakeFishingLoopTests()._run_world(
            world, params={"max_grid_steps": 5, "max_catches": 1, "enable_sprint": False, "approach_shore": False},
            inland_segmenter=segmenter,
            fish_detector_fn=lambda frame: [lake._shadow(860, 410)] if frame is sighting else [],
            aim_side_effect=aim, reel_side_effect=lambda *_a, **_kw: lake.CastCaught(name="test"),
        )
    assert result.succeeded and result.catches == 1
    assert not world._active_key_codes


def test_sudden_pivot_stops_and_rechecks_before_camera_input():
    world = straight()
    world.generation = 0
    moves = []
    patrol = lake.ilf._ContinuousLinePatrol(camera_move_fn=lambda _, dx, dy: moves.append(dx))
    frame = world.capture()
    line = lake.LineContour2DPlan(True, False, reach_px=410, mask_px=4500)
    side = lake.LineContour2DPlan(True, False, bearing_deg=82, preview_bearing_deg=85, reach_px=300, mask_px=4100)

    def step(plan, now):
        return patrol.step(world, world, frame, plan, now=now, align_camera=True, loop_at_end=True,
                           brake=False, enable_sprint=False, scan_started=now, tracking_fish=False)[0]

    with lake._patrol_clock(world):
        step(line, 0)
        step(line, 0.2)
        assert step(side, 0.4) == "rechecking"
        assert not moves and not world._active_key_codes
        assert step(side, 0.6) == "pivoted"
        assert moves == [260]


@pytest.mark.parametrize("improving", [True, False])
def test_late_corner_after_search_only_finishes_a_converging_turn(improving):
    from maapetit.agent.inland_patrol import PatrolGuide, Phase

    guide = PatrolGuide()
    lost = lake.LineContour2DPlan(False, False)
    guide.begin(0, "missing")
    actions = []
    for i in range(1, 19):
        actions.append(guide.observe(lost, i * 0.26, walking=False).yaw)
    assert [dx for dx in actions if dx] == [100, -200, 100, 190]

    def arm(angle):
        return lake.LineContour2DPlan(True, False, bearing_deg=angle, preview_bearing_deg=angle + 4,
                                      reach_px=460, mask_px=4800, dist_to_line_px=48)

    for i in range(19, 25):
        actions.append(guide.observe(arm(75 if improving else 62), i * 0.26, walking=False).yaw)
    assert actions[-5:] == [230] * 5
    follow = guide.observe(arm(62), 25 * 0.26, walking=False)
    assert follow.hold and follow.yaw == (230 if improving else 0)
    for i in range(26, 32):
        decision = guide.observe(arm(49 if improving else 62), i * 0.26, walking=improving and i >= 28)
        assert not decision.yaw
        if not improving or i == 26:
            assert decision.hold
    assert guide.phase == (Phase.TURN if improving else Phase.FAILED)


def test_occlusion_outlasts_old_frame_limit_without_blind_walking():
    world = straight()
    clear = world.capture()
    hidden = clear.copy()
    hidden[:] = (32, 146, 120)
    frames = iter([clear] * 4 + [hidden] * 14 + [clear] * 35)
    held = []

    def capture():
        frame = next(frames)
        if frame is hidden:
            held.append(bool(world._active_key_codes))
        return frame

    with lake._patrol_clock(world), patch.object(world, "capture", side_effect=capture):
        result = replay(world)
    assert result.stop_reason == "max_steps_reached"
    assert held == [True] + [False] * 13
    assert not world._active_key_codes


def test_bounded_recovery_and_focus_changes_do_not_refresh_deadline():
    from maapetit.agent.inland_patrol import PatrolGuide, Phase

    guide = PatrolGuide()
    lost = lake.LineContour2DPlan(False, False)
    assert guide.observe(lost, 0, walking=True).hold
    guide.interrupt()
    assert guide.observe(lost, 30, walking=False).hold
    assert guide.phase == Phase.FAILED


def test_turnaround_relocks_opposite_bank_after_brief_miss_without_renewing_budget():
    from maapetit.agent.inland_motion import Bank
    from maapetit.agent.inland_patrol import PatrolGuide

    world = straight()
    world.generation = 0
    line = lake.LineContour2DPlan(True, False, reach_px=170, mask_px=4000)
    lost = lake.LineContour2DPlan(False, False)
    end = lake.LineContour2DPlan(False, True, rear_px=2400, mask_px=2400)
    patrol = lake.ilf._ContinuousLinePatrol(plan_fn=lambda _: line, camera_move_fn=lambda *_: True)
    guide = patrol.guide = PatrolGuide()
    guide.observe(lost, 0, walking=True)
    for n in range(1, 6):
        guide.observe(line, n / 10, walking=n > 2, bank=Bank(1, 130, 0))
    assert not guide.searching and guide.streak == 1

    for n in range(lake.ilf.DEAD_END_CONFIRM_TICKS):
        now = 0.6 + n / 10
        status, _ = patrol.step(world, world, world.capture(), end, now=now, align_camera=True,
                                loop_at_end=True, brake=True, enable_sprint=False, scan_started=now,
                                tracking_fish=False)
    assert status == "turned_around"
    assert guide.observe(lost, 1.0, walking=False).hold
    assert guide.streak == 2
    for n in range(4):
        decision = guide.observe(line, 1.1 + n / 10, walking=n >= 2, bank=Bank(-1, 130, 0))
        assert not decision.pulse and not decision.yaw
    assert not guide.searching


def test_return_uses_live_shore_and_will_not_lock_on_wrong_side():
    from maapetit.agent.inland_motion import Bank
    from maapetit.agent.inland_patrol import PatrolGuide, Phase

    guide = PatrolGuide()
    straight_line = lake.LineContour2DPlan(True, False, reach_px=320, mask_px=5200)
    lost = lake.LineContour2DPlan(False, False)
    right = Bank(1, 130, 0.02)
    guide.observe(straight_line, 0, walking=True, bank=right)
    guide.leave_line()
    guide.return_to_line(("right",))
    actions = [guide.observe(lost, 45 + n * 0.1, walking=False, bank=Bank(1, 68, 0)) for n in range(9)]
    assert [a.pulse for a in actions if a.pulse] == ["left"]
    for n in range(3):
        assert guide.observe(straight_line, 46 + n * 0.1, walking=False, bank=Bank(-1, 130, 0)).hold
    for n in range(4):
        guide.observe(straight_line, 47 + n * 0.1, walking=n >= 2, bank=right)
    assert guide.phase == Phase.PATROL
    assert guide.return_successes == 1


def test_interrupted_approach_begins_search_before_keys_and_uses_only_live_bank():
    from maapetit.agent.inland_motion import Bank
    from maapetit.agent.inland_patrol import PatrolGuide

    guide = PatrolGuide()
    line = lake.LineContour2DPlan(True, False, reach_px=310, mask_px=4000)
    guide.observe(line, 0, walking=True, bank=Bank(1, 130, 0))
    guide.leave_line()
    guide.begin(10, "return")
    guide.return_to_line(("right",))
    lost = lake.LineContour2DPlan(False, False)
    for n in range(5):
        decision = guide.observe(lost, 10.1 + n / 10, walking=False)
        assert decision.hold and not decision.pulse
    for n in range(3):
        assert guide.observe(line, 10.6 + n / 10, walking=False, bank=Bank(-1, 130, 0)).hold
    for n in range(4):
        guide.observe(line, 11 + n / 10, walking=n >= 2, bank=Bank(1, 130, 0))
    assert not guide.searching and not guide.approach and guide.return_successes == 1


def test_corner_reacquisition_requires_consistent_live_arm_not_wrong_turn():
    from maapetit.agent.inland_patrol import PatrolGuide

    guide = PatrolGuide()
    bend = lake.LineContour2DPlan(True, False, bearing_deg=22, preview_bearing_deg=42, reach_px=350, mask_px=4000)
    guide.observe(bend, 0, walking=True)
    guide.observe(lake.LineContour2DPlan(False, False), 0.12, walking=True)
    arm = lake.LineContour2DPlan(True, False, bearing_deg=92, preview_bearing_deg=92, dist_to_line_px=95,
                                 reach_px=180, mask_px=3800)
    from dataclasses import replace
    wrong = replace(arm, bearing_deg=-92, preview_bearing_deg=-92)
    assert not guide.observe(wrong, 0.21, walking=False).yaw
    assert not guide.observe(arm, 0.32, walking=False).yaw
    assert guide.observe(arm, 0.44, walking=False).yaw > 0



def test_full_task_learns_square_from_live_motion_and_restarts(tmp_path):
    import json
    import math
    from types import SimpleNamespace
    import cv2
    import numpy as np

    def run(steps):
        size = 14
        cells = {(x, y): "path" for x in range(size + 1) for y in range(-size, 1)
                 if x in (0, size) or y in (-size, 0)}
        world = _VirtualTileWorld(cells, start_xy=(0, -5), route_style="line", enable_camera_yaw=True)
        original, move = world.capture, world.wait
        rng = np.random.default_rng(23)
        spots = rng.uniform((-5, -19), (19, 5), size=(660, 2))
        pond = np.array([[1.2, -1.2], [12.8, -1.2], [12.8, -12.8], [1.2, -12.8]])

        def project(xy):
            a = math.radians(world.camera_yaw_deg)
            c, s = math.cos(a), math.sin(a)
            return np.rint((xy - (world.wx, world.wy)) @ [[100*c, -75*s], [100*s, 75*c]] + (640, 450)).astype(np.int32)

        def capture():
            frame = original()
            for x, y in project(spots):
                if 0 <= x < 1280 and 0 <= y < 720 and frame[y, x, 0] == 32:
                    cv2.circle(frame, (int(x), int(y)), 6, (24, 84, 68), -1)
            return frame

        def segment(frame, **_):
            white = lake.ilf.detect_route_line(frame)
            water = cv2.fillConvexPoly(np.zeros_like(white), project(pond), 255)
            return lake.InlandSegResult(white, water, cv2.countNonZero(white), cv2.countNonZero(water))

        tracker = lake.FishingSessionTracker("inland_lake", root=tmp_path, record_harvest=False)
        with lake._patrol_clock(world) as clock, patch.object(world, "capture", side_effect=capture):
            world.wait.side_effect = lambda s, **kw: (move(s, **kw), clock.sleep(s))
            result = lake.InlandLakeFishingLoopTests()._run_world(
                world, params={"max_grid_steps": steps, "enable_sprint": False}, stats_tracker=tracker,
                inland_segmenter=SimpleNamespace(backend="test", segment=segment),
                fish_detector_fn=lambda _: [], aim_side_effect=None,
            )
        assert result.stop_reason == "max_steps_reached", world.logs[-5:]
        assert not world._active_key_codes
        return world.logs

    logs = run(155)
    path = tmp_path / "config/pond_memory/routes.json"
    assert path.exists(), logs[-5:]
    profile = json.loads(path.read_text(encoding="utf-8"))["maps"][0]
    assert profile["completed_laps"] >= 1
    next_logs = run(65)
    assert any("历史地图匹配成功" in msg for msg in next_logs), next_logs



def test_shore_probe_in_task_uses_live_bank_then_waits_for_new_line():
    from types import SimpleNamespace
    world = straight()
    clear = world.capture()
    hidden = clear.copy()
    hidden[:] = (32, 146, 120)
    frames = [clear] * 5 + [hidden] * 8 + [clear] * 25

    def segment(frame, **kwargs):
        return lake._right_bank(700 if frame is hidden else 775)

    with lake._patrol_clock(world), patch.object(world, "capture", side_effect=frames):
        result = replay(world, inland_segmenter=SimpleNamespace(backend="test", segment=segment))
    assert result.succeeded
    assert world.stand_lateral == [ord("A")]
    assert not world._active_key_codes


def test_missing_everything_exhausts_budget_without_movement():
    from itertools import chain, repeat
    world = straight()
    clear = world.capture()
    blank = clear.copy()
    blank[:] = (32, 146, 120)
    with lake._patrol_clock(world), patch.object(world, "capture", side_effect=chain([clear]*4, repeat(blank, 40))):
        result = replay(world)
    assert not result.succeeded and result.stop_reason == "line_lost"
    assert world.forward_yaws == [0.0]
    assert not world.stand_lateral and not world._active_key_codes
    assert abs(world.camera_yaw_deg) < 1


def test_task_stopped_during_recovery_propagates_and_releases_input():
    import pytest
    world = straight()
    clear = world.capture()
    hidden = clear.copy()
    hidden[:] = (32, 146, 120)
    with (lake._patrol_clock(world), patch.object(world, "capture", side_effect=[clear] * 4 + [hidden] * 6 +
                                                [lake.ilf.TaskStopped("stop")]), pytest.raises(lake.ilf.TaskStopped)):
        replay(world)
    assert not world._active_key_codes


def test_confirmed_catch_resets_only_recovery_streak():
    from maapetit.agent.inland_patrol import PatrolGuide

    guide = PatrolGuide()
    guide.observe(lake.LineContour2DPlan(True, False, reach_px=350, mask_px=4000), 0, walking=True)
    guide.observe(lake.LineContour2DPlan(False, False), 1, walking=True)
    assert guide.streak == 1
    guide.note_catch()
    assert guide.streak == 0 and list(guide.events) == [1]
    assert guide.recent(1.1) is not None and guide.expired(31)


def test_sustained_reloss_exhausts_streak_and_history_is_bounded():
    from maapetit.agent.inland_patrol import PatrolGuide, Phase
    guide = PatrolGuide()
    valid = lake.LineContour2DPlan(True, False, mask_px=4000, reach_px=350)
    for n in range(5000):
        guide.observe(valid, n * 0.01, walking=True)
    assert len(guide.history) <= 48
    for n in range(4):
        guide.observe(lake.LineContour2DPlan(False, False), 50+n, walking=True)
        if n == 3:
            assert guide.phase == Phase.FAILED
            break
        for tick in range(4):
            guide.observe(valid, 50+n+0.1*(tick+1), walking=tick > 1)
        assert not guide.searching


def test_failed_capture_never_continues_to_hold_forward():
    world = straight()
    frames = [world.capture()] * 4 + [None] * 8
    with lake._patrol_clock(world), patch.object(world, "capture", side_effect=frames) as capture:
        result = replay(world)
    assert result.stop_reason == "empty_frame"
    assert not world._active_key_codes
    assert capture.call_count <= 8


def test_transient_null_capture_release_and_recheck():
    world = straight()
    clear = world.capture()
    with lake._patrol_clock(world), patch.object(world, "capture", side_effect=[clear]*4 + [None] + [clear]*35):
        result = replay(world)
    assert result.succeeded
    assert world.forward_yaws == [0.0, 0.0]
    assert not world._active_key_codes



@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("scene", ["road", "water", "grass", "other_bank", "stalled"])
def test_parallel_recovery_without_history_requires_the_same_dry_road(side, scene):
    from types import SimpleNamespace
    import numpy as np

    world = straight()
    clear = world.capture()
    frame = np.full_like(clear, (78, 77, 87))
    line = np.zeros(frame.shape[:2], np.uint8)
    x = 640 + side * 110
    line[:, x - 7:x + 8] = 255
    frame[line > 0] = (234, 188, 150)
    water = np.zeros_like(line)
    bank_side = -side if scene == "other_bank" else side
    water[:, (np.arange(1280) - 640) * bank_side >= 219] = 255
    mid = 640 + side * 60
    if scene == "water":
        water[:, mid - 6:mid + 6] = 255
    if scene == "grass":
        frame[:, mid - 8:mid + 8] = (32, 146, 120)
    seg = lake.InlandSegResult(line, water, int(np.count_nonzero(line)), int(np.count_nonzero(water)))
    empty_bank = lake._right_bank(1280)
    captures = 0

    def capture():
        nonlocal captures
        captures += 1
        if captures <= 3 or (world.stand_lateral and scene == "road"):
            return clear
        return frame

    def segment(img, **kwargs):
        return seg if img is frame else empty_bank

    with (lake._patrol_clock(world) as clock, patch.object(world, "capture", side_effect=capture),
          patch.object(world, "sleep", side_effect=clock.sleep)):
        result = replay(world, inland_segmenter=SimpleNamespace(backend="test", segment=segment))
    assert result.succeeded == (scene == "road")
    expected = [ord("D" if side > 0 else "A")] if scene in ("road", "stalled") else []
    assert world.stand_lateral == expected and not world._active_key_codes
    if scene == "stalled":
        assert result.stop_reason == "line_lost" and len(world.forward_yaws) == 1
        assert any("白线可见" in msg for msg in world.logs)
        assert sum("[鱼塘回线轨迹] parallel" in msg for msg in world.logs) == 1


@pytest.mark.parametrize("side", [-1, 1])
def test_return_turn_keeps_confirmed_side_through_partial_arc_and_dropped_frame(side):
    from maapetit.agent.inland_patrol import PatrolGuide

    guide = PatrolGuide()
    guide.return_to_line(("left", "forward"))
    guide.begin(0, "return")
    guide.preferred = "scan"
    missing = lake.LineContour2DPlan(False, False)

    def arc(angle, offset):
        return lake.LineContour2DPlan(
            True, False, bearing_deg=angle * side, preview_bearing_deg=(angle - 4) * side,
            seed_xy=(640 + 55 * side, 464), preview_xy=(640 + 116 * side, 380),
            dist_to_line_px=offset, reach_px=188, mask_px=4426, rear_px=3888,
        )

    # Two confirmed turns, then the angle has narrowed but the offset still
    # exceeds the walking tolerance. A timed sweep used to undo this turn.
    frames = [arc(90, 146), arc(84, 115), arc(70, 100), arc(60, 103), arc(51, 107), missing, missing]
    decisions = [guide.observe(f, i * 0.23, walking=False) for i, f in enumerate(frames, 1)]
    assert all(d.hold and not d.pulse for d in decisions)
    assert 0 < decisions[4].yaw * side < 230
    assert not decisions[5].yaw and not decisions[6].yaw
    assert guide.preferred_side(1.7) == side
    assert guide.preferred_side(3.0) == 0  # Don't keep turning on stale evidence.
    for i in range(4):
        guide.observe(arc(30, 76), 3.0 + i * 0.2, walking=i >= 2)
    assert not guide.searching and guide.return_successes == 1


@pytest.mark.parametrize("side", [-1, 1])
def test_return_scan_cannot_reverse_a_recent_turn_on_missing_frames(side):
    from maapetit.agent.inland_patrol import PatrolGuide

    guide = PatrolGuide()
    guide.return_to_line(("forward",))
    guide.begin(0, "return")
    guide.preferred = "scan"
    arm = lake.LineContour2DPlan(True, False, bearing_deg=side * 80, preview_bearing_deg=side * 80,
                                 dist_to_line_px=115, reach_px=180, mask_px=4400)
    missing = lake.LineContour2DPlan(False, False)
    actions = [guide.observe(arm if i in (1, 2, 3, 6, 7) else missing, i * 0.22, walking=False)
               for i in range(1, 10)]
    assert [d.yaw for d in actions if d.yaw] == [230 * side] * 3
    guide.interrupt()
    assert not guide.preferred_side(2.1) and not guide.approach


@pytest.mark.parametrize("after_gap", [199, 218, 120])
def test_parallel_small_correction_requires_progress_in_both_stripe_and_bank(after_gap):
    from maapetit.agent.inland_motion import Bank
    from maapetit.agent.inland_patrol import PatrolGuide

    guide = PatrolGuide()
    lane = lake.LineContour2DPlan(True, False, seed_xy=(744, 424), preview_xy=(762, 236),
                                 reach_px=412, dist_to_line_px=117, mask_px=12464, rear_px=5840,
                                 bearing_deg=37, preview_bearing_deg=23)
    probes = [guide.observe(lane, 0.23 * i, walking=False, bank=Bank(1, 219, 0.07), road_connected=True)
              for i in range(5)]
    assert [d.pulse for d in probes if d.pulse] == ["right"]
    moved = lake.LineContour2DPlan(True, False, seed_xy=(724, 428), preview_xy=(742, 236),
                                  reach_px=412, dist_to_line_px=102, mask_px=12464, rear_px=5840,
                                  bearing_deg=33, preview_bearing_deg=21)
    for i in range(4):
        d = guide.observe(moved, 1.2 + 0.23 * i, walking=i >= 2, bank=Bank(1, after_gap, 0.07))
        assert not d.pulse
    assert guide.searching == (after_gap != 199)


def test_visible_sideways_offset_needs_agreeing_bank_before_one_correction():
    from maapetit.agent.inland_motion import Bank
    from maapetit.agent.inland_patrol import PatrolGuide
    for gap, expected in ((235, ["right"]), (130, [])):
        guide = PatrolGuide()
        for i in range(3):
            guide.observe(lake.LineContour2DPlan(True, False, reach_px=350, mask_px=4200), i / 10,
                          walking=True, bank=Bank(1, 130, 0))
        offset = lake.LineContour2DPlan(True, False, seed_xy=(780, 410), preview_xy=(780, 165),
                                        reach_px=350, mask_px=3400, dist_to_line_px=140)
        probes = [guide.observe(offset, i / 10, walking=False, bank=Bank(1, gap, 0)).pulse for i in range(3, 12)]
        assert [p for p in probes if p] == expected


def test_a_miss_just_before_real_open_end_still_stops_normally():
    from maapetit.agent.inland_patrol import PatrolGuide
    guide = PatrolGuide()
    guide.observe(lake.LineContour2DPlan(True, False, reach_px=170, mask_px=3000), 0, walking=True)
    guide.observe(lake.LineContour2DPlan(False, False), 0.1, walking=True)
    end = lake.LineContour2DPlan(False, True, rear_px=2400, mask_px=2400)
    for i in range(3):
        result = guide.observe(end, 0.2 + 0.1*i, walking=False)
    assert not result.hold and not guide.searching


_SHORT_RETURN = lake.LineContour2DPlan(True, False, reach_px=155, dist_to_line_px=10, mask_px=8100, rear_px=8100)
_REAR_END = lake.LineContour2DPlan(False, True, rear_px=9200, mask_px=9300)


def _fast_return(origin=_SHORT_RETURN, trial=_SHORT_RETURN, route=None):
    from maapetit.agent.inland_patrol import PatrolGuide

    guide = PatrolGuide()
    guide.route = route
    guide.observe(origin, 0, walking=True)
    guide.leave_line()
    guide.return_to_line(("right",))
    return guide, guide.observe(trial, 10, walking=False)


@pytest.mark.parametrize("side", [-1, 1])
def test_single_side_arm_after_fishing_waits_at_rest_then_checks_the_original_line(side):
    from dataclasses import replace
    from maapetit.agent.inland_motion import Bank
    from maapetit.agent.inland_patrol import PatrolGuide, Phase

    guide = PatrolGuide()
    bank = Bank(side, 130, 0)
    line = lake.LineContour2DPlan(True, False, bearing_deg=11.5 * side, preview_bearing_deg=12 * side,
                                  reach_px=360, dist_to_line_px=35, mask_px=7400, rear_px=2700)
    guide.observe(line, 0, walking=True, bank=bank)
    guide.leave_line()
    guide.return_to_line(("right" if side > 0 else "left",))
    arm = replace(line, bearing_deg=76.9 * side, preview_bearing_deg=80 * side,
                  reach_px=665, mask_px=14720, rear_px=4992)
    stop = guide.observe(arm, 10, walking=False, bank=bank)
    assert stop.hold and not stop.yaw and not stop.pulse and not stop.pitch
    assert guide.phase == Phase.RETURN and not guide.searching
    walk = guide.observe(line, 10.2, walking=False, bank=bank)
    assert not walk.hold and guide.phase == Phase.RETURN and not guide.return_successes
    guide.observe(replace(line, dist_to_line_px=25), 10.4, walking=True, bank=bank)
    assert guide.phase == Phase.PATROL and guide.return_successes == 1
    assert not guide.searching and not guide.losses


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("scene", ["corner", "opposite", "stale", "duplicate", "lost", "preview", "interrupted"])
def test_return_arm_reuses_only_a_fresh_consistent_vote(side, scene):
    from dataclasses import replace
    from maapetit.agent.inland_patrol import Phase

    line = replace(_SHORT_RETURN, reach_px=320)
    arm = replace(line, bearing_deg=92 * side, preview_bearing_deg=92 * side, dist_to_line_px=95, reach_px=180)
    guide, stop = _fast_return(line, arm)
    assert stop.hold and not stop.yaw and not guide.searching
    if scene == "interrupted":
        guide.interrupt()
        guide.leave_line()
        guide.return_to_line(("right",))
    second = {
        "opposite": replace(arm, bearing_deg=-92 * side, preview_bearing_deg=-92 * side),
        "lost": lake.LineContour2DPlan(False, False),
        "preview": replace(arm, preview_bearing_deg=-70 * side),
    }.get(scene, arm)
    now = {"stale": 10.7, "duplicate": 10.0}.get(scene, 10.2)
    decision = guide.observe(second, now, walking=False)
    assert guide.searching and decision.hold and not decision.pulse
    assert decision.yaw == (230 * side if scene == "corner" else 0)
    assert guide.losses == 1 and guide.return_successes == 0
    if scene == "corner":
        assert guide.observe(arm, 40, walking=False).hold
        assert guide.phase == Phase.FAILED  # The held frame must not extend the deadline.


@pytest.mark.parametrize("switch", ["first", "recheck", "walk", "missing_recheck"])
def test_return_arm_never_uses_a_conflicting_live_bank(switch):
    from dataclasses import replace
    from maapetit.agent.inland_motion import Bank
    from maapetit.agent.inland_patrol import PatrolGuide

    guide = PatrolGuide()
    bank, wrong = Bank(1, 130, 0), Bank(-1, 130, 0)
    line = replace(_SHORT_RETURN, reach_px=320)
    arm = replace(line, bearing_deg=80, preview_bearing_deg=80)
    guide.observe(line, 0, walking=True, bank=bank if switch == "first" else None)
    guide.leave_line()
    guide.return_to_line(("right",))
    decision = guide.observe(arm, 10, walking=False, bank=wrong if switch == "first" else bank)
    if switch != "first":
        assert decision.hold and not guide.searching
        shore = {"recheck": wrong, "missing_recheck": None}.get(switch, bank)
        decision = guide.observe(line, 10.2, walking=False, bank=shore)
    if switch in ("walk", "missing_recheck"):
        assert not decision.hold and not guide.searching
        decision = guide.observe(line, 10.4, walking=True, bank=wrong)
    assert guide.searching and decision.hold and not decision.yaw and not guide.return_successes
    for tick in range(3):
        # Recovery must not certify the opposite shore on the next clear frame either.
        decision = guide.observe(line, 10.6 + tick * 0.2, walking=False, bank=wrong)
        assert decision.hold and guide.searching and not guide.return_successes


def test_return_side_arm_cannot_restart_the_wait_after_a_clear_recheck():
    from dataclasses import replace

    line = replace(_SHORT_RETURN, reach_px=320)
    arm = replace(line, bearing_deg=-76, preview_bearing_deg=-80)
    guide, stop = _fast_return(line, arm)
    assert stop.hold and not guide.searching
    assert not guide.observe(line, 10.2, walking=False).hold
    again = guide.observe(arm, 10.4, walking=False)
    assert again.hold and not again.yaw and guide.searching and not guide.return_successes


@pytest.mark.parametrize("side", [-1, 1])
def test_return_to_same_bank_finishes_when_walk_straightens_past_old_heading(side):
    from maapetit.agent.inland_motion import Bank
    from maapetit.agent.inland_patrol import PatrolGuide, Phase

    def lane(angle, offset):
        return lake.LineContour2DPlan(True, False, bearing_deg=angle * side, preview_bearing_deg=angle * side,
                                      dist_to_line_px=offset, reach_px=390, mask_px=8100, rear_px=3200)

    guide = PatrolGuide()
    bank = Bank(side, 130, 0)
    guide.observe(lane(54, 40), 0, walking=True, bank=bank)
    guide.leave_line()
    guide.return_to_line(("right" if side > 0 else "left",))
    first = guide.observe(lane(18, 33), 10, walking=False, bank=bank)
    assert not first.hold and guide.phase == Phase.RETURN and not guide.searching
    assert guide.return_successes == 0

    # Steering made the ribbon straighter, but it is now 46 degrees from the pre-cast view.
    next_step = guide.observe(lane(8, 22), 10.2, walking=True, bank=bank)
    assert not next_step.hold and not guide.searching
    assert guide.phase == Phase.PATROL and guide.return_successes == 1 and not guide.approach


@pytest.mark.parametrize("scene", [
    "no_trial", "not_walking", "stale", "same_frame", "no_progress", "wrong_bank", "no_bank",
    "other_lane", "fork", "corner", "lost", "no_rear", "short", "end",
])
def test_return_heading_exception_needs_fresh_progress_on_the_same_arm(scene):
    from dataclasses import replace
    from maapetit.agent.inland_motion import Bank
    from maapetit.agent.inland_patrol import PatrolGuide

    guide = PatrolGuide()
    bank = Bank(1, 130, 0)
    line = lake.LineContour2DPlan(True, False, bearing_deg=8, preview_bearing_deg=8,
                                  dist_to_line_px=22, reach_px=390, mask_px=8100, rear_px=3200)
    guide.observe(replace(line, bearing_deg=54, preview_bearing_deg=54), 0, walking=True, bank=bank)
    guide.leave_line()
    guide.return_to_line(("right",))
    if scene != "no_trial":
        trial = replace(line, bearing_deg=18, dist_to_line_px=33)
        assert not guide.observe(trial, 10, walking=False, bank=bank).hold

    live = {
        "no_progress": replace(line, dist_to_line_px=33),
        "fork": replace(line, preview_bearing_deg=-7),
        "corner": replace(line, bearing_deg=-76.9, preview_bearing_deg=-78),
        "lost": lake.LineContour2DPlan(False, False),
        "no_rear": replace(line, rear_px=0),
        "short": replace(line, reach_px=150),
        "end": replace(line, at_dead_end=True),
    }.get(scene, line)
    shore = {"wrong_bank": Bank(-1, 130, 0), "no_bank": None, "other_lane": Bank(1, 225, 0)}.get(scene, bank)
    now = {"same_frame": 10.0, "stale": 10.7}.get(scene, 10.2)
    decision = guide.observe(live, now, walking=scene not in ("no_trial", "not_walking"), bank=shore)
    assert guide.searching and decision.hold and not decision.yaw and not decision.pulse
    assert not guide.return_successes and guide.losses == 1


@pytest.mark.parametrize("interval", [0.1, 0.25])
def test_fast_return_walk_to_rear_only_end_needs_consecutive_confirmation(interval):
    guide, trial = _fast_return()
    assert not trial.hold
    for n in range(3):
        decision = guide.observe(_REAR_END, 10 + (n + 1) * interval, walking=n == 0)
        assert not decision.pulse and not decision.yaw
        if n < 2:
            assert decision.hold and guide.searching and not guide.return_successes
    assert not decision.hold and not guide.searching
    assert guide.return_successes == 1 and not guide.approach
    assert not guide.observe(_REAR_END, 10 + 4 * interval, walking=False).hold


@pytest.mark.parametrize("frames", [3, 4], ids=["last-trial", "just-recovered"])
def test_closed_route_cannot_end_during_or_just_after_return_verification(frames):
    from maapetit.agent.inland_memory import RouteMemory
    from maapetit.agent.inland_patrol import PatrolGuide
    from .test_inland_memory import loop

    for closed in (False, True):
        guide = PatrolGuide()
        guide.route = RouteMemory()
        if closed:
            loop(guide.route)
        guide.observe(_SHORT_RETURN, 0, walking=True)
        guide.leave_line()
        guide.return_to_line(("right",))
        guide.begin(10, "return")
        for n in range(frames):
            guide.observe(_SHORT_RETURN, 10.1 + n / 10, walking=n >= 2)
        assert guide.searching == (frames == 3)
        for n in range(3):
            decision = guide.observe(_REAR_END, 10.5 + n / 10, walking=n == 0)
            assert decision.hold == closed, (frames, closed)
            assert guide.searching == closed


def test_closed_route_miss_never_counts_short_end_votes():
    from maapetit.agent.inland_memory import RouteMemory
    from maapetit.agent.inland_patrol import PatrolGuide
    from .test_inland_memory import loop

    guide = PatrolGuide()
    guide.route = RouteMemory()
    loop(guide.route)
    guide.observe(_SHORT_RETURN, 0, walking=True)
    guide.observe(lake.LineContour2DPlan(False, False), 0.1, walking=True)
    for n in range(3):
        assert guide.observe(_REAR_END, 0.2 + n / 10, walking=False).hold
    assert guide.searching


def test_fast_return_rejects_stale_or_contradictory_end_evidence():
    from dataclasses import replace
    from maapetit.agent.inland_memory import RouteMemory
    from maapetit.agent.inland_motion import Bank
    from .test_inland_memory import loop

    line, end = _SHORT_RETURN, _REAR_END
    long = replace(line, reach_px=350)
    bend = replace(line, preview_bearing_deg=32)
    parallel = replace(line, dist_to_line_px=145, seed_xy=(785, 420), preview_xy=(785, 170))
    bank = Bank(1, 130, 0)
    route = RouteMemory()
    loop(route)
    for origin, trial, memory in (
        (long, line, None), (line, long, None), (bend, line, None), (line, bend, None),
        (line, parallel, None), (line, replace(line, rear_px=0), None), (line, line, route),
    ):
        guide, _ = _fast_return(origin, trial, memory)
        for n in range(3):
            assert guide.observe(end, 10.1 + n / 10, walking=n == 0).hold, (origin, trial, memory)
        assert guide.searching and not guide.return_successes

    for walking, late, middle, shore in (
        (False, 0, end, bank), (True, 1, end, bank), (True, 0, end, Bank(-1, 130, 0)),
        (True, 0, parallel, bank), (True, 0, replace(end, rear_px=1000), bank),
        (True, 0, replace(end, rear_px=950, mask_px=1000), bank),
        (True, 0, lake.LineContour2DPlan(False, False), bank),
    ):
        guide, _ = _fast_return()
        for n, plan in enumerate((end, middle, end, end, end)):
            decision = guide.observe(plan, 10.1 + late + n / 10, walking=walking and n == 0,
                                     bank=shore if n == 1 else bank)
            assert decision.hold and not decision.pulse, (walking, late, middle, shore)
        assert guide.searching and not guide.return_successes


@pytest.mark.parametrize("times", [(10.1, 10.1, 10.1), (10.1, 10.8, 10.9), (10.1, 10.2, 10.9)])
def test_rear_only_votes_must_be_fresh_and_distinct(times):
    guide, _ = _fast_return()
    for n, now in enumerate(times):
        assert guide.observe(_REAR_END, now, walking=n == 0).hold
    assert guide.searching and not guide.return_successes


def test_return_rejects_single_weak_fragment():
    from maapetit.agent.inland_patrol import PatrolGuide
    guide = PatrolGuide()
    guide.observe(lake.LineContour2DPlan(True, False, reach_px=310, mask_px=4000), 0, walking=True)
    guide.leave_line()
    guide.return_to_line(("right",))
    weak = lake.LineContour2DPlan(True, False, reach_px=60, mask_px=180)
    assert guide.observe(weak, 40, walking=False).hold
    assert not guide.return_successes



def test_real_frame_parser_missing_capture_is_transient_but_invalid_input_is_fatal():
    from maapetit.agent.game_view import parse_game_frame
    from maapetit.agent.navigation.models import NavigationError
    import pytest

    with pytest.raises(NavigationError) as error:
        parse_game_frame(None)
    for failure, expected in ((error.value, "max_steps_reached"), (NavigationError("input failed"), "navigation_error")):
        world = straight()
        clear = world.capture()
        with lake._patrol_clock(world), patch.object(world, "capture", side_effect=[clear]*4 + [failure] + [clear]*35):
            result = replay(world)
        assert result.stop_reason == expected
        assert not world._active_key_codes


def test_startup_drops_side_arm_when_focus_changes_in_adapter_check():
    world = straight()
    world.generation = 0
    clear = world.capture()
    side = _VirtualTileWorld({(x, 0): "path" for x in range(6)}, route_style="line").capture()
    moved = []
    pending = False

    def capture():
        nonlocal pending
        pending = True
        return clear if world.generation else side

    def check():
        if pending:
            world.generation = 1

    patrol = lake.ilf._ContinuousLinePatrol(camera_move_fn=lambda _, x, y: moved.append(x))
    with patch.object(world, "capture", side_effect=capture), patch.object(world, "check", side_effect=check):
        ok, *_ = patrol.startup(world, world, align_camera=True)
    assert ok
    assert not any(moved)



def test_quiet_stable_walking_can_be_interleaved_with_fishing():
    from maapetit.agent.inland_patrol import PatrolGuide
    guide = PatrolGuide()
    valid = lake.LineContour2DPlan(True, False, mask_px=4000, reach_px=340)
    guide.observe(lake.LineContour2DPlan(False, False), 0, walking=False)
    for n in range(4):
        guide.observe(valid, 0.1 + n / 10, walking=n >= 2)
    for session in range(3):
        for n in range(42):
            guide.observe(valid, 1 + 60 * session + n / 10, walking=True)
        if session < 2:
            assert guide.streak == 1
        guide.leave_line()
    assert guide.streak == 0


def test_reused_sprint_frame_does_not_prevent_braking():
    world = straight()
    frame = world.capture()
    patrol = lake.ilf._ContinuousLinePatrol()
    with patch.object(lake.ilf, "_safe_is_sprinting", side_effect=[False, True]), lake._patrol_clock(world):
        assert patrol.sync_sprint(world, world, frame, 1, want=True)
        frame[20:30, :10] = 0
        assert patrol.sync_sprint(world, world, frame, 2, want=False)
    assert not world._active_key_codes


def test_disabled_memory_keeps_visual_patrol_and_does_not_write(tmp_path, monkeypatch):
    monkeypatch.setenv("MAAPETIT_POND_MEMORY", "0")
    world = straight()
    tracker = lake.FishingSessionTracker("inland_lake", root=tmp_path, record_harvest=False)
    with lake._patrol_clock(world):
        result = replay(world, stats_tracker=tracker)
    assert result.succeeded and world.forward_yaws == [0.0]
    assert not (tmp_path / "config/pond_memory").exists()



def test_detected_square_does_not_treat_truncated_corner_as_turnaround():
    from maapetit.agent.inland_patrol import PatrolGuide
    from maapetit.agent.inland_memory import RouteMemory
    from .test_inland_memory import loop
    guide = PatrolGuide()
    guide.route = RouteMemory()
    loop(guide.route)
    guide.observe(lake.LineContour2DPlan(True, False, preview_bearing_deg=32, reach_px=234, mask_px=3500),
                  1.0, walking=True)
    end = lake.LineContour2DPlan(False, True, rear_px=2200, mask_px=2500)
    actions = [guide.observe(end, 1.1 + 0.1*i, walking=False if i else True) for i in range(12)]
    assert all(d.hold for d in actions)
    assert [d.pulse for d in actions if d.pulse] == ["backward"]


def test_no_probe_after_generation_change_during_recovery():
    world = straight()
    clear = world.capture()
    hidden = clear.copy()
    hidden[:] = (32, 146, 120)
    times = 0

    def check():
        if times == 10:
            world.generation += 1
            world.release()

    def capture():
        nonlocal times
        times += 1
        return hidden if 5 <= times <= 10 else clear

    with (lake._patrol_clock(world), patch.object(world, "capture", side_effect=capture),
          patch.object(world, "check", side_effect=check)):
        result = replay(world)
    assert result.succeeded
    assert world.camera_yaw_deg == 0
    assert not world._active_key_codes
