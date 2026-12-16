from __future__ import annotations

from collections import Counter
import contextlib
import json
import math
import os
from types import SimpleNamespace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from maapetit.agent.action import inland_lake_fishing as ilf
from maapetit.agent.action.inland_lake_fishing import (
    InlandLakeFishingAction,
    run_inland_lake_fishing,
)
from maapetit.agent.coastal_ai import FishDetection, FishDetectorAI
from maapetit.agent.coastal_vision import (
    COASTAL_CAST_STRATEGY_SPECS,
    DEFAULT_COASTAL_CAST_STRATEGY,
    AimResult,
    CastReticle,
    CoastalAdaptiveTracker,
    FishShadow,
    TrackingFishDetector,
    aim_and_cast_reticle,
)
from maapetit.agent.daily.runtime import FULL_ROI, OCRHit
from maapetit.agent.fishing_shared import CastCaught, CastEscaped, StaminaReady
from maapetit.agent.fishing_stats import VALID_MODES, FishingSessionTracker
from maapetit.agent.fishing_stop import parse_fishing_stop_policy
from maapetit.agent.fishing_vision import (
    BLOCKING_MODAL_ROI,
    BLOCKING_PROMPT_ROI,
    radiant_screenshot_dir,
)
from maapetit.agent.inland_ai import (
    InlandSegResult,
    _gate_cv_components_by_neural_seed,
    extract_soil_guided_white_line,
    extract_soil_sandwich_white_line,
)
from maapetit.agent.inland_fishing_vision import (
    FishCooldown,
    detect_inland_bobber,
    detect_inland_bobber_ripple,
    detect_inland_fish_shadows,
    filter_castable_inland_fishes,
    infer_cancel_hint,
    inland_cancel_cooldown_s,
    is_fish_separated_by_land_barrier,
    is_ready_to_cast_inland,
    shift_skip_zones,
)
from maapetit.agent.navigation.line_contour import (
    LineContour2DPlan,
    plan_white_line_contour_2d,
    should_white_line_sprint,
    white_line_steer_step,
)
from maapetit.agent.performance import action_profile
from maapetit.agent.time_budget import stop_budget
from maapetit.agent.tree_chopping_vision import PLAYER_TILE_CENTER_XY

from ._fishing_fakes import FakeFishingVision
from .test_tree_chopping import _VirtualTileWorld

ROOT = Path(__file__).resolve().parents[1]
OX, OY = PLAYER_TILE_CENTER_XY


class _DummyFishingVision:
    bite_ready = True
    tool_tab_ready = False
    rod_action_ready = False

    def detect_bite(self, _frame):
        return None

    def is_tool_visible(self, _frame, _runtime=None, **_kw) -> bool:
        return True

    def is_fishing_rod_equipped(self, _frame, _runtime=None) -> bool:
        return True


class _DummyCoastalVision:
    reticle_ready = True


class _DummyFoodVision:
    ready = False


class _DummyDialogueDetector:
    def detect(self, _frame):
        return None


class _DummyNetworkGuard:
    def check_and_recover(self, _runtime, frame, **_kwargs):
        from maapetit.agent.network_recovery import NetworkOk

        return NetworkOk(frame=frame)


class _FakeFishAI:
    def __init__(self, detections: list[FishDetection]) -> None:
        self.detections = detections
        self.calls: list[dict[str, object]] = []

    def detect(self, bgr, **kwargs) -> list[FishDetection]:
        self.calls.append({"shape": bgr.shape, **kwargs})
        hud = kwargs.get("hud_mask")
        out: list[FishDetection] = []
        for det in self.detections:
            ix, iy = int(round(det.cx)), int(round(det.cy))
            if hud is not None and hud[iy, ix] > 0:
                continue
            out.append(det)
        return out


class InlandFishingVisionTests(unittest.TestCase):
    def test_detect_inland_fish_runs_without_ocean_mask_and_excludes_player_and_line(self) -> None:
        world = _VirtualTileWorld(
            {(0, y): "path" for y in range(0, -6, -1)},
            start_xy=(0.0, -2.0),
            axe_equipped=True,
            route_style="line",
        )
        frame = world.capture()
        fake_ai = _FakeFishAI(
            [
                # Real lake fish on the left side -> kept.
                FishDetection(cx=340.0, cy=320.0, box=(310, 300, 60, 40), area_px=1320, confidence=0.72, is_gold=False, dist_to_player=316.2),
                # False positive right on the player's body -> masked out.
                FishDetection(cx=640.0, cy=410.0, box=(620, 390, 40, 40), area_px=880, confidence=0.80, is_gold=False, dist_to_player=10.0),
                # False positive right on the white line ahead -> masked out.
                FishDetection(cx=float(OX), cy=220.0, box=(OX - 15, 205, 30, 30), area_px=495, confidence=0.65, is_gold=False, dist_to_player=200.0),
            ]
        )
        with patch("maapetit.agent.inland_fishing_vision.get_fish_detector", return_value=fake_ai):
            found = detect_inland_fish_shadows(frame, use_inland_seg=False)

        self.assertEqual(len(fake_ai.calls), 1)
        self.assertIsNone(fake_ai.calls[0]["water_mask"])
        self.assertEqual([(round(f.cx), round(f.cy)) for f in found], [(340, 320)])

        # Also verify white aiming reticle / fishing line pixels INSIDE water_mask are NOT masked as route line,
        # and warm olive sunset water automatically triggers the daylight-normalized dual pass.
        sunset_frame = np.full((720, 1280, 3), (35, 67, 64), dtype=np.uint8)
        import cv2
        cv2.circle(sunset_frame, (860, 360), 28, (245, 245, 245), 3)  # bright white reticle ring on water
        wm = np.zeros((720, 1280), dtype=np.uint8)
        wm[150:650, 700:1200] = 255
        dual_calls: list[float] = []

        class _SunsetFishAI:
            def detect(self, bgr, **kwargs):
                mean_b = float(bgr[300:420, 800:920, 0].mean())
                dual_calls.append(mean_b)
                hud = kwargs.get("hud_mask")
                # Verify reticle center in water is NOT masked out!
                assert hud is None or hud[360, 860] == 0
                # Simulate sunset fish only being detected on the daylight-normalized pass (higher blue channel).
                if mean_b > 80.0:
                    return [
                        FishDetection(
                            cx=860.0, cy=360.0, box=(835, 340, 50, 40), area_px=1000,
                            confidence=0.88, is_gold=False, dist_to_player=228.0,
                        )
                    ]
                return []

        with patch("maapetit.agent.inland_fishing_vision.get_fish_detector", return_value=_SunsetFishAI()):
            sunset_found = detect_inland_fish_shadows(sunset_frame, water_mask=wm)
        self.assertEqual(len(dual_calls), 2)
        self.assertGreater(dual_calls[1], dual_calls[0] + 40.0)
        self.assertEqual([(round(f.cx), round(f.cy)) for f in sunset_found], [(860, 360)])

    def test_land_barrier_detects_grass_bridge_and_wide_peninsula_but_allows_adjacent_pond(self) -> None:
        # 1. Adjacent pond right next to player on the right (x >= 710): reachable!
        adj_mask = np.zeros((720, 1280), dtype=np.uint8)
        adj_mask[180:600, 710:1220] = 255
        adj_fish = FishShadow(
            cx=920.0, cy=420.0, area_px=900, peak_contrast=75.0,
            box=(890, 400, 60, 40), dist_to_player=280.0, is_gold=False, source="ai_fish",
        )
        self.assertFalse(is_fish_separated_by_land_barrier(adj_fish, adj_mask))
        self.assertTrue(is_ready_to_cast_inland(adj_fish, water_mask=adj_mask))

        # 2. Grass land bridge separating south pond (y=360..600) and north pond (y=120..260).
        bridge_mask = np.zeros((720, 1280), dtype=np.uint8)
        bridge_mask[360:600, 710:1200] = 255
        bridge_mask[120:260, 710:1200] = 255
        north_fish = FishShadow(
            cx=900.0, cy=210.0, area_px=900, peak_contrast=75.0,
            box=(870, 190, 60, 40), dist_to_player=354.0, is_gold=False, source="ai_fish",
        )
        self.assertTrue(is_fish_separated_by_land_barrier(north_fish, bridge_mask))
        self.assertFalse(is_ready_to_cast_inland(north_fish, water_mask=bridge_mask))

        # 3. Wide grass peninsula (> 180px of solid land before water ahead-right).
        peninsula_mask = np.zeros((720, 1280), dtype=np.uint8)
        peninsula_mask[80:230, 720:1200] = 255
        self.assertTrue(is_fish_separated_by_land_barrier(north_fish, peninsula_mask))
        self.assertFalse(is_ready_to_cast_inland(north_fish, water_mask=peninsula_mask))

    def test_aim_unhides_reticle_upward_when_occluded_by_grass_edge(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        world = _VirtualTileWorld({}, start_xy=(0.0, 0.0), axe_equipped=True, route_style="line")
        moves: list[tuple[int, int]] = []
        calls = [0]

        def _fake_move(_ctrl, dx: int, dy: int = 0, **_kw) -> bool:
            moves.append((int(dx), int(dy)))
            return True

        def _fake_detect(_coastal, _rt, _img, **_kw):
            calls[0] += 1
            # Hidden beneath grass lip until first upward nudge pulls it into view!
            if not any(dy < 0 for _, dy in moves):
                return None
            return CastReticle(
                cx=820, cy=360, state="hit", score=0.95, coverage=0.95, transitions=0, inner_bright=0.85,
            )

        target = FishShadow(
            cx=820.0, cy=360.0, area_px=900, peak_contrast=75.0,
            box=(790, 340, 60, 40), dist_to_player=190.0, is_gold=False, source="ai_fish",
        )
        with (
            patch.object(world, "capture", return_value=frame),
            patch("maapetit.agent.navigation.controller.relative_camera", side_effect=_fake_move),
            patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=_fake_detect),
            patch("maapetit.agent.fishing_vision.set_left_hold"),
        ):
            res = aim_and_cast_reticle(
                world,
                world,
                _DummyCoastalVision(),
                _DummyFishingVision(),
                mode="strict",
                initial_target=target,
                ocean_side="right",
                fish_detector=lambda _f: [target],
                unhide_upward_on_miss=True,
            )

        self.assertEqual(res.status, "hit_cast")
        self.assertTrue(any(dx == 0 and dy < 0 for dx, dy in moves))

    def test_aim_direct_first_move_works_for_straight_ahead_inland_target(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        target = FishShadow(
            cx=640.0, cy=180.0, area_px=900, peak_contrast=75.0,
            box=(610, 160, 60, 40), dist_to_player=240.0, is_gold=False, source="ai_fish",
        )
        ocean_side, cancel_dir = infer_cancel_hint(target)
        self.assertEqual((ocean_side, cancel_dir), (None, "down"))

        for enabled in (True, False):
            with self.subTest(direct_first_move=enabled):
                world = _VirtualTileWorld({}, start_xy=(0.0, 0.0), axe_equipped=True, route_style="line")
                tracker = CoastalAdaptiveTracker()
                tracker.record_reticle_gain(4.0, 4.0)
                moves: list[tuple[int, int]] = []
                rings = iter([
                    CastReticle("miss", 640, 500, 0.9, 0.4, 8, 50),
                    CastReticle("hit", 640, 180, 0.95, 0.97, 0, 195),
                ])

                def _fake_move(_ctrl, dx: int, dy: int = 0, **_kw) -> bool:
                    moves.append((int(dx), int(dy)))
                    return True

                with (
                    patch.object(world, "capture", return_value=frame),
                    patch("maapetit.agent.navigation.controller.relative_camera", side_effect=_fake_move),
                    patch(
                        "maapetit.agent.coastal_vision.detect_runtime_reticle",
                        side_effect=lambda *_a, **_kw: next(rings),
                    ),
                    patch("maapetit.agent.fishing_vision.set_left_hold"),
                ):
                    res = aim_and_cast_reticle(
                        world,
                        world,
                        _DummyCoastalVision(),
                        _DummyFishingVision(),
                        mode="strict",
                        initial_target=target,
                        ocean_side=ocean_side,
                        cancel_direction=cancel_dir,
                        tracker=tracker,
                        fish_detector=lambda _f: [target],
                        direct_first_move=enabled,
                        unhide_upward_on_miss=True,
                    )

                self.assertEqual(res.status, "hit_cast")
                total_dy = sum(dy for _, dy in moves)
                if enabled:
                    self.assertLessEqual(total_dy, -900)
                    self.assertTrue(any("瞄准[首段直达]" in msg for msg in world.logs))
                else:
                    self.assertGreaterEqual(total_dy, -320)
                    self.assertFalse(any("瞄准[首段直达]" in msg for msg in world.logs))

    def test_filter_castable_quality_skip_zones_and_cancel_hint(self) -> None:
        normal_left = FishShadow(cx=350.0, cy=340.0, area_px=900, peak_contrast=62.0, box=(320, 320, 60, 40), dist_to_player=300.0, is_gold=False, source="ai_fish")
        gold_right = FishShadow(cx=900.0, cy=300.0, area_px=1000, peak_contrast=74.0, box=(870, 280, 60, 40), dist_to_player=286.0, is_gold=True, source="ai_gold")
        far_ahead = FishShadow(cx=640.0, cy=140.0, area_px=800, peak_contrast=55.0, box=(620, 125, 40, 30), dist_to_player=280.0, is_gold=False, source="ai_fish")
        too_far = FishShadow(cx=90.0, cy=300.0, area_px=800, peak_contrast=60.0, box=(70, 280, 40, 40), dist_to_player=564.0, is_gold=False, source="ai_fish")

        self.assertEqual(
            [f.is_gold for f in filter_castable_inland_fishes([normal_left, gold_right, too_far], target_quality="gold_priority")],
            [True, False],
        )
        self.assertEqual(
            len(filter_castable_inland_fishes([normal_left, gold_right], target_quality="gold_only")),
            1,
        )
        self.assertEqual(
            len(filter_castable_inland_fishes([normal_left], skip_zones=[(355.0, 345.0, 100.0)], now=50.0)),
            0,
        )
        self.assertTrue(is_ready_to_cast_inland(normal_left))
        self.assertFalse(is_ready_to_cast_inland(far_ahead))
        # Asymmetric vertical band: high-up sunken pond fish (y=215) stays rejected, while
        # lower-half fish (y=659, dist=463) are reachable via downward camera pan!
        sunken_high = FishShadow(cx=840.0, cy=215.0, area_px=900, peak_contrast=70.0, box=(810, 195, 60, 40), dist_to_player=286.0, is_gold=False, source="ai_fish")
        lower_reachable = FishShadow(cx=1036.0, cy=710.0, area_px=1200, peak_contrast=68.0, box=(980, 650, 112, 70), dist_to_player=491.0, is_gold=False, source="ai_fish")
        lower_too_far = FishShadow(cx=1110.0, cy=700.0, area_px=1200, peak_contrast=68.0, box=(1060, 650, 100, 70), dist_to_player=547.0, is_gold=False, source="ai_fish")
        self.assertFalse(is_ready_to_cast_inland(sunken_high))
        self.assertTrue(is_ready_to_cast_inland(lower_reachable))
        self.assertFalse(is_ready_to_cast_inland(lower_too_far))
        self.assertEqual(infer_cancel_hint(normal_left), ("left", None))
        self.assertEqual(infer_cancel_hint(gold_right), ("right", None))
        self.assertEqual(infer_cancel_hint(far_ahead), (None, "down"))
        self.assertGreaterEqual(inland_cancel_cooldown_s("out_of_range"), 2.0)
        self.assertGreaterEqual(inland_cancel_cooldown_s("no_reticle"), 1.0)

        shifted = shift_skip_zones([(350.0, 300.0, 100.0), (200.0, 200.0, 10.0)], shift_dx=10.0, shift_dy=80.0, now=50.0)
        self.assertEqual(shifted, [(360.0, 380.0, 100.0)])

    def test_cooldowns_follow_distinct_fish_after_motion_and_expire_without_refresh(self) -> None:
        zones = shift_skip_zones([
            FishCooldown.from_fish(_shadow(840, 410), 12.0),
            FishCooldown.from_fish(_shadow(870, 410), 14.0),
        ], shift_dx=-40, shift_dy=55, now=10.0)
        left, right = _shadow(820, 465), _shadow(850, 465)
        gold = _shadow(800, 465, gold=True)
        large = FishShadow(cx=830, cy=465, area_px=2600, box=(790, 445, 80, 40), peak_contrast=80.0,
                           dist_to_player=195.0, is_gold=False, source="ai_fish")
        visible = [gold, large, left, right]
        self.assertEqual(filter_castable_inland_fishes(visible, skip_zones=zones, now=11), [gold, large])
        moved = _shadow(875, 465)
        self.assertEqual(filter_castable_inland_fishes([left, moved], skip_zones=zones, now=12), [left])
        self.assertEqual(filter_castable_inland_fishes([moved], skip_zones=zones, now=14), [moved])
        self.assertEqual(shift_skip_zones(zones, now=14), [])

    def test_bottom_to_top_fish_ordering_and_lateral_shore_approach(self) -> None:
        ahead_fish = FishShadow(
            cx=470.0, cy=290.0, area_px=900, peak_contrast=70.0,
            box=(440, 270, 60, 40), dist_to_player=214.0, is_gold=False, source="ai_fish",
        )
        lower_side_fish = FishShadow(
            cx=420.0, cy=510.0, area_px=900, peak_contrast=70.0,
            box=(390, 490, 60, 40), dist_to_player=238.0, is_gold=False, source="ai_fish",
        )
        same_band_far_fish = FishShadow(
            cx=230.0, cy=525.0, area_px=900, peak_contrast=70.0,
            box=(200, 505, 60, 40), dist_to_player=423.0, is_gold=False, source="ai_fish",
        )
        ordered = filter_castable_inland_fishes([ahead_fish, same_band_far_fish, lower_side_fish], target_quality="all")
        self.assertEqual([round(f.cy) for f in ordered], [510, 525, 290])

        # Side-ahead target should step purely sideways instead of walking forward past lower fish.
        self.assertEqual(ilf._choose_shore_approach_keys(ahead_fish), ("left",))
        far_ahead_center = FishShadow(
            cx=650.0, cy=240.0, area_px=900, peak_contrast=70.0,
            box=(620, 220, 60, 40), dist_to_player=180.0, is_gold=False, source="ai_fish",
        )
        self.assertEqual(ilf._choose_shore_approach_keys(far_ahead_center), ("forward",))

    def test_sprint_and_steering_rules_for_white_line_contour(self) -> None:
        straight = LineContour2DPlan(
            found=True, at_dead_end=False, bearing_deg=3.0, preview_bearing_deg=5.0,
            dist_to_line_px=12.0, reach_px=310.0, rear_px=1200, mask_px=12000,
        )
        bending = LineContour2DPlan(
            found=True, at_dead_end=False, bearing_deg=24.0, preview_bearing_deg=36.0,
            dist_to_line_px=20.0, reach_px=320.0, rear_px=1200, mask_px=12000,
        )
        near_end = LineContour2DPlan(
            found=True, at_dead_end=False, bearing_deg=2.0, preview_bearing_deg=2.0,
            dist_to_line_px=10.0, reach_px=150.0, rear_px=1200, mask_px=12000,
        )
        self.assertTrue(should_white_line_sprint(walking=True, plan=straight, straight_ticks=4))
        self.assertFalse(should_white_line_sprint(walking=True, plan=straight, straight_ticks=4, has_fish_candidate=True))
        self.assertFalse(should_white_line_sprint(walking=True, plan=bending, straight_ticks=4))
        self.assertFalse(should_white_line_sprint(walking=True, plan=near_end, straight_ticks=4))
        self.assertEqual(white_line_steer_step(2.0, 0.0), (False, 0))
        need_pivot, dx = white_line_steer_step(75.0, 20.0)
        self.assertTrue(need_pivot)
        self.assertGreater(dx, 200)

    def test_soil_sandwich_white_line_extracts_zbend_and_rejects_black_and_water(self) -> None:
        # Pure black frame must emit zero pixels.
        blk = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertEqual(int(np.count_nonzero(extract_soil_sandwich_white_line(blk))), 0)

        # Synthetic 90-degree Z-bend brown soil road on green grass with a bright white line in the middle,
        # plus an adjacent water pond containing a bright white aiming circle that must be ignored.
        frame = np.full((720, 1280, 3), (45, 130, 55), dtype=np.uint8)  # green grass (BGR)
        water = np.zeros((720, 1280), dtype=np.uint8)
        water[180:600, 740:1200] = 255
        frame[water > 0] = (120, 115, 65)  # pond water
        import cv2

        # Bright reticle over water (must NOT be labeled as white line!)
        cv2.circle(frame, (920, 360), 32, (240, 245, 245), 3)

        # L/Z-bend tilled brown soil corridor + 18px white center line on the left side of the pond
        pts = np.array([(340, 680), (340, 480), (490, 480), (490, 220), (340, 220), (340, 80)], dtype=np.int32)
        cv2.polylines(frame, [pts], False, (35, 80, 145), 76)  # warm brown tilled soil (BGR)
        cv2.polylines(frame, [pts], False, (225, 232, 238), 16)  # white route ribbon

        wl = extract_soil_sandwich_white_line(frame, water_mask=water)
        self.assertGreater(int(np.count_nonzero(wl)), 5000)
        # Both vertical and horizontal corner segments must be recovered
        self.assertGreater(int(np.count_nonzero(wl[465:495, 380:460])), 200)
        self.assertGreater(int(np.count_nonzero(wl[205:235, 380:460])), 200)
        # Zero leakage into water/reticle
        self.assertEqual(int(np.count_nonzero(wl[water > 0])), 0)

    def test_preferred_side_sign_prevents_horizontal_zbend_oscillation(self) -> None:
        # Symmetric horizontal line passing across the player's feet (split by player sprite mask into
        # left & right arms) where the left arm is slightly closer to the forward anchor point.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        line_mask = np.zeros((720, 1280), dtype=np.uint8)
        # Left arm slightly higher/closer to (640, 426), right arm slightly lower/further
        line_mask[395:415, 220:565] = 255
        line_mask[415:435, 725:1060] = 255
        neutral = plan_white_line_contour_2d(frame, line_mask=line_mask, preferred_side_sign=0)
        locked_right = plan_white_line_contour_2d(frame, line_mask=line_mask, preferred_side_sign=1)
        locked_left = plan_white_line_contour_2d(frame, line_mask=line_mask, preferred_side_sign=-1)
        self.assertTrue(neutral.found)
        self.assertTrue(locked_right.found)
        self.assertTrue(locked_left.found)
        self.assertLess(neutral.bearing_deg, -45.0)
        self.assertGreater(locked_right.bearing_deg, 45.0)
        self.assertLess(locked_left.bearing_deg, -45.0)

    def test_soil_guided_white_line_recovers_cool_blue_night_track_and_rejects_waterfall(self) -> None:
        import cv2

        # Large-water night scene (60% pond + bright cyan waterfall foam) where global grass percentiles fail.
        frame = np.full((720, 1280, 3), (42, 92, 48), dtype=np.uint8)
        water = np.zeros((720, 1280), dtype=np.uint8)
        water[:420, :] = 255
        frame[water > 0] = (110, 95, 45)
        # Bright cyan-white waterfall edge along the upper pond cliff (must yield 0 pixels!)
        cv2.line(frame, (120, 390), (1160, 390), (255, 200, 115), 22)

        # Bottom tilled soil corner + cool-blue night white line (HSV S ~ 105, BGR=(226, 175, 135))
        pts = np.array([(460, 710), (540, 580), (960, 680)], dtype=np.int32)
        cv2.polylines(frame, [pts], False, (78, 66, 72), 76)  # dark night charcoal-brown soil
        cv2.polylines(frame, [pts], False, (226, 175, 135), 16)  # cool-blue night white line

        soil_mask = np.zeros((720, 1280), dtype=np.uint8)
        cv2.polylines(soil_mask, [pts], False, 255, 76)
        # Carve out the centerline as neural tilled_soil (class 3) sits beside white_line (class 1)
        cv2.polylines(soil_mask, [pts], False, 0, 16)

        wl = extract_soil_guided_white_line(frame, soil_mask, water_mask=water)
        self.assertGreater(int(np.count_nonzero(wl[540:, :])), 3000)
        self.assertEqual(int(np.count_nonzero(wl[:440, :])), 0)

    def test_offtrack_reacquire_recovers_overshot_corner_but_preserves_true_dead_end(self) -> None:
        import cv2

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Case 1: Player overshot onto grass (~160 px above a 90-deg corner track below feet)
        corner_mask = np.zeros((720, 1280), dtype=np.uint8)
        pts = np.array([(480, 710), (560, 595), (980, 690)], dtype=np.int32)
        cv2.polylines(corner_mask, [pts], False, 255, 18)
        plan_reacq = plan_white_line_contour_2d(frame, seg_white_line_mask=corner_mask)
        self.assertTrue(plan_reacq.found)
        self.assertFalse(plan_reacq.at_dead_end)
        self.assertGreater(plan_reacq.bearing_deg, 60.0)
        self.assertGreater(plan_reacq.dist_to_line_px, 100.0)

        # Case 2: True straight dead-end (narrow vertical tail directly under feet, nothing ahead)
        dead_end_mask = np.zeros((720, 1280), dtype=np.uint8)
        dead_end_mask[465:710, 631:649] = 255
        plan_end = plan_white_line_contour_2d(frame, seg_white_line_mask=dead_end_mask)
        self.assertFalse(plan_end.found)
        self.assertTrue(plan_end.at_dead_end)

    def test_pivot_lock_does_not_force_180_uturn_on_zbend_or_overshoot(self) -> None:
        from types import SimpleNamespace
        from maapetit.agent.action.inland_lake_fishing import _ContinuousLinePatrol
        from maapetit.agent.navigation.line_contour import LineContour2DPlan

        cam_moves: list[int] = []
        patrol = _ContinuousLinePatrol(
            plan_fn=lambda _f: LineContour2DPlan(found=False, at_dead_end=False),
            camera_move_fn=lambda _c, dx, _dy=0: cam_moves.append(int(dx)),
        )
        runtime = SimpleNamespace(
            stopped=False, controller=object(), capture_vertical_scale=1.0, sleep=lambda _s: None, log=lambda *_a, **_kw: None,
        )
        adapter = SimpleNamespace(
            generation=0,
            foreground=lambda: True,
            bindings={},
            wait=lambda *_a, **_kw: None,
            _down=lambda *_a, **_kw: None,
            _up=lambda *_a, **_kw: None,
        )
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Tick 1: sharp left corner (-82 deg) locks left (-1)
        p_left = LineContour2DPlan(found=True, at_dead_end=False, bearing_deg=-82.0, preview_bearing_deg=-82.0, reach_px=180.0)
        patrol.step(runtime, adapter, blank, p_left, now=1.0, align_camera=True, loop_at_end=True, brake=False, enable_sprint=False, scan_started=1.0, tracking_fish=False)
        self.assertLess(cam_moves[-1], 0)
        # Tick 2: symmetric horizontal opposite arm (+82 deg) stays monotonic left (anti-oscillation)
        p_sym = LineContour2DPlan(found=True, at_dead_end=False, bearing_deg=82.0, preview_bearing_deg=82.0, reach_px=180.0)
        patrol.step(runtime, adapter, blank, p_sym, now=1.2, align_camera=True, loop_at_end=True, brake=False, enable_sprint=False, scan_started=1.2, tracking_fish=False)
        self.assertLess(cam_moves[-1], 0)
        # Tick 3: after corner completes, a Z-bend / overshoot arm at +65 deg (< 75 deg) MUST unlock and turn right (NOT keep spinning left 180°!)
        p_zbend = LineContour2DPlan(found=True, at_dead_end=False, bearing_deg=65.0, preview_bearing_deg=65.0, reach_px=180.0)
        patrol.step(runtime, adapter, blank, p_zbend, now=1.4, align_camera=True, loop_at_end=True, brake=False, enable_sprint=False, scan_started=1.4, tracking_fish=False)
        self.assertGreater(cam_moves[-1], 0)

    def test_issue_497_cv_spatial_gating_drops_disconnected_bridge_island_and_keeps_connected_corner(self) -> None:
        wl_nn = np.zeros((720, 1280), dtype=np.uint8)
        wl_nn[300:680, 632:648] = 255  # true neural white line along shore
        wl_cv = np.zeros((720, 1280), dtype=np.uint8)
        # Connected 90-deg corner extension touching wl_nn (must be kept!)
        wl_cv[300:316, 640:840] = 255
        # Standalone wooden teak bridge island far from wl_nn (must be dropped!)
        wl_cv[220:360, 200:240] = 255

        gated = _gate_cv_components_by_neural_seed(wl_cv, wl_nn)
        self.assertGreater(int(np.count_nonzero(gated[295:320, 660:830])), 1500)
        self.assertEqual(int(np.count_nonzero(gated[215:365, 195:245])), 0)

    def test_issue_497_short_forward_corner_stub_turns_into_side_arm_instead_of_false_dead_end(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        mask = np.zeros((720, 1280), dtype=np.uint8)
        # Rear vertical tail behind player feet (triggers rear_px >= 900)
        mask[465:700, 632:648] = 255
        # Tiny (<52 px) corner stub just ahead of feet so best_comp is NOT None
        mask[395:425, 632:658] = 255
        # Continuing 90-deg right side arm right beside/just behind feet
        mask[445:465, 730:920] = 255

        plan = plan_white_line_contour_2d(frame, seg_white_line_mask=mask)
        self.assertTrue(plan.found)
        self.assertFalse(plan.at_dead_end)
        self.assertGreater(plan.bearing_deg, 60.0)


def _shadow(x: float, y: float, *, gold: bool = False) -> FishShadow:
    return FishShadow(
        cx=x, cy=y, area_px=800, peak_contrast=80.0, box=(int(x) - 20, int(y) - 15, 40, 30),
        dist_to_player=math.hypot(x - 640, y - 420), is_gold=gold, source="ai_gold" if gold else "ai_fish",
    )


def _right_bank(edge: int) -> InlandSegResult:
    water = np.zeros((720, 1280), np.uint8)
    water[:, edge:] = 255
    return InlandSegResult(white_line_mask=np.zeros_like(water), white_line_px=0,
                           water_mask=water, water_px=int(np.count_nonzero(water)))


class InlandControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.world = _VirtualTileWorld({}, start_xy=(0.0, 0.0), axe_equipped=True, route_style="line")
        self.frame = np.zeros((720, 1280, 3), np.uint8)

    def test_diagnostics_count_rejections_without_reapplying_cooldowns(self) -> None:
        blocked, kept = _shadow(875, 405, gold=True), _shadow(905, 405, gold=True)
        fish = [_shadow(860, 405), blocked, kept, _shadow(930, 90, gold=True)]
        zones = [FishCooldown.from_fish(_shadow(870, 405, gold=True), 10.0)]
        counts = Counter()
        result = filter_castable_inland_fishes(
            fish, target_quality="gold_only", skip_zones=zones, now=1.0, diagnostics=counts,
        )
        self.assertEqual(result, [kept])
        self.assertEqual((zones[0].cx, zones[0].expires_at), (875, 10.0))
        self.assertEqual(counts, {"reject_quality": 1, "reject_cooldown": 1, "reject_range": 1})

    def test_diagnostics_distinguish_dark_second_pass_from_new_hits(self) -> None:
        plain = FishDetection(880, 420, (855, 405, 50, 30), 800, 0.78, False, 240)
        gold = FishDetection(914, 420, (889, 405, 50, 30), 800, 0.70, True, 274)
        counts = Counter()
        with patch("maapetit.agent.inland_fishing_vision.get_fish_detector") as detector:
            detector.return_value.detect.side_effect = [[plain], [gold], [plain], [gold]]
            water = _right_bank(755).water_mask
            original = detect_inland_fish_shadows(self.frame, water_mask=water)
            observed = detect_inland_fish_shadows(self.frame, water_mask=water, diagnostics=counts)
        self.assertEqual(original, observed)
        self.assertEqual(detector.return_value.detect.call_count, 4)
        self.assertEqual(counts["primary_hits"], 1)
        self.assertEqual(counts["extra_passes"], 1)
        self.assertEqual(counts["extra_hits"], 1)
        self.assertEqual(counts["extra_merged"], 1)
        self.assertEqual(counts["extra_cross_grade"], 1)

    def test_pond_water_only_pass_preserves_pixels_and_does_not_refine_a_route(self) -> None:
        from maapetit.agent import inland_ai

        rng = np.random.default_rng(20)
        for classes in (3, 4):
            scores = rng.normal(size=(1, classes, 48, 80)).astype(np.float32)
            scores[0, 2, :, 44:] = 2.1  # A contiguous bank must survive the 3x3 opening.
            original = scores.copy()
            with (
                self.subTest(classes=classes),
                patch.object(inland_ai, "_load_onnx_net", return_value=object()),
                patch.object(inland_ai, "_infer_net", return_value=scores),
                patch.object(inland_ai, "extract_soil_guided_white_line") as refine,
            ):
                model = inland_ai.InlandSegmenterAI()
                full = model.segment(self.frame, refine_white_line_cv=False)
                water = model.segment(self.frame, water_only=True)
                np.testing.assert_array_equal(water.water_mask, full.water_mask)
                self.assertEqual(water.water_px, full.water_px)
                self.assertGreater(water.water_px, 0)
                self.assertGreater(full.white_line_px, 0)
                self.assertIsNone(water.soil_mask)
                self.assertEqual(water.white_line_px, 0)
                self.assertFalse(np.any(water.white_line_mask))
                np.testing.assert_array_equal(scores, original)
                refine.assert_not_called()

    def test_pond_parallel_predictions_use_only_the_current_frame_and_keep_dark_pass(self) -> None:
        import threading
        from maapetit.agent import inland_fishing_vision as vision
        from maapetit.agent.inland_inference import PondInference

        frame = self.frame
        water = _right_bank(755)
        arrived = threading.Barrier(2, timeout=3)
        output = np.zeros((1, 10, 6), np.float32)
        output[0, 0] = (440, 222, 32, 15, 0.65, 0.02)
        threads = []

        def infer(_net, _blob):
            threads.append(threading.current_thread())
            if len(threads) == 1:
                arrived.wait()
            return output

        def segment(img):
            self.assertIs(img, frame)
            arrived.wait()
            return water

        with (
            patch("maapetit.agent.coastal_ai._load_onnx_net", return_value=object()),
            patch("maapetit.agent.coastal_ai._infer_net", side_effect=infer),
            patch.object(vision, "get_fish_detector", return_value=FishDetectorAI()) as get,
            patch.object(PondInference, "_can_overlap", return_value=True),
        ):
            runner = PondInference(get())
            try:
                seg, prediction = runner.scan(frame, segment)
                hits = detect_inland_fish_shadows(frame, water_mask=seg.water_mask, prediction=prediction)
                self.assertEqual([f.cx for f in hits], [880])
                self.assertEqual(len(threads), 2)  # No duplicate primary and no reuse on the normalized frame.
                with self.assertRaises(ValueError):
                    get().detect(frame.copy(), prediction=prediction)
            finally:
                runner.close()
            self.assertFalse(threads[0].is_alive())

    def test_pond_scan_backs_off_for_cpu_or_memory_and_propagates_worker_stop(self) -> None:
        from maapetit.agent import inland_inference as inference

        detector = SimpleNamespace(predict=lambda _frame: self.fail("unexpected inference"))
        samples = [(100, 80, 43), (200, 100, 43), (300, 190, 80), (400, 280, 77), (500, 370, 70)]
        with (
            patch.object(inference.os, "cpu_count", return_value=12),
            patch.object(inference, "_system_load", side_effect=samples),
            patch.object(inference.time, "monotonic", side_effect=range(0, 20, 2)),
        ):
            runner = inference.PondInference(detector)
            try:
                self.assertTrue(runner._can_overlap())
                for _ in range(3):
                    self.assertEqual(runner.scan(self.frame, lambda _: None), (None, None))
                def stop(_frame):
                    raise ilf.TaskStopped()
                detector.predict = stop
                with self.assertRaises(ilf.TaskStopped):
                    runner.scan(self.frame, lambda _: None)
            finally:
                runner.close()

    def test_pond_mask_skips_road_on_water_and_no_hits_without_changing_nms(self) -> None:
        from maapetit.agent import inland_fishing_vision as vision

        water = _right_bank(755).water_mask
        frame = np.full_like(self.frame, (135, 140, 65))
        output = np.zeros((1, 10, 6), np.float32)
        with (
            patch("maapetit.agent.coastal_ai._load_onnx_net", return_value=object()),
            patch("maapetit.agent.coastal_ai._infer_net", return_value=output),
            patch.object(vision, "get_fish_detector", return_value=FishDetectorAI()),
            patch.object(vision, "detect_route_line", return_value=np.zeros_like(water)) as road,
            patch.object(vision.cv2, "distanceTransform", wraps=vision.cv2.distanceTransform) as distance,
        ):
            self.assertEqual(detect_inland_fish_shadows(frame, water_mask=water), [])
            road.assert_not_called()
            output[0, 0] = (380, 222, 32, 15, 0.65, 0.02)
            hits = detect_inland_fish_shadows(frame, water_mask=water)
            self.assertEqual([f.cx for f in hits], [760])
            road.assert_not_called()
            distance.assert_not_called()
            # A higher-scoring box just on land intersects the line; it must not win NMS.
            road.return_value[420, 725] = 255
            output[0, 1] = (374, 222, 32, 15, 0.91, 0.02)
            hits = detect_inland_fish_shadows(frame, water_mask=water)
            self.assertEqual([f.cx for f in hits], [760])
            road.assert_called_once()

    def test_pond_point_mask_matches_full_dilation_at_frame_and_water_edges(self) -> None:
        import cv2
        from maapetit.agent import inland_fishing_vision as vision

        water = _right_bank(755).water_mask
        line = np.zeros_like(water)
        line[210, 0] = line[719, 502] = line[222, 769] = line[420, 745] = 255
        with patch.object(vision, "detect_route_line", return_value=line) as road:
            points = vision._InlandExclusionMask(self.frame, water_mask=water)
            expected = vision._InlandExclusionMask(self.frame, mask_route_line=False)
            strip = cv2.dilate(cv2.subtract(line, water), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49)))
            for x, y in ((0, 210), (502, 719), (769, 222), (745, 420), (640, 420), (1200, 600)):
                for dx in (-25, -24, -12, 0, 9, 17, 24, 25):
                    for dy in (-24, -12, 0, 12, 24):
                        pos = (min(719, max(0, y + dy)), max(0, x + dx))
                        excluded = bool(expected[pos] or (strip[pos] and not water[pos]))
                        self.assertEqual(bool(points[pos]), excluded, pos)
            road.assert_called_once()

    def test_pond_lighting_keeps_sampling_origin_and_exact_cutoffs(self) -> None:
        from maapetit.agent.inland_fishing_vision import _classify_water_lighting

        for h, w in ((180, 180), (181, 185)):
            water = np.zeros((h, w), np.uint8)
            water[::4, ::4] = 255
            water[0, 0] = 0
            frame = np.zeros((h, w, 3), np.uint8)
            for color, expected in (
                ((88, 88, 88), (False, False)), ((87, 87, 87), (False, True)),
                ((39, 50, 44), (False, True)), ((38, 50, 44), (True, True)),
            ):
                frame[::4, ::4] = color
                self.assertEqual(_classify_water_lighting(frame, water), expected)

    def test_pond_normalization_keeps_original_float_truncation(self) -> None:
        from maapetit.agent.inland_fishing_vision import _normalize_water_for_fish_det

        b, g = np.indices((256, 256), dtype=np.uint8)
        img = np.stack((b, g, 255 - g), axis=-1)
        bf, gf, rf = img.astype(np.float32).transpose(2, 0, 1)
        sunset = np.stack((gf * 1.45 + bf * 0.25, gf * 1.25 + bf * 0.15, rf * 0.72 + bf * 0.15), axis=-1)
        for warm, expected in ((False, img.astype(np.float32) * 1.42 + 14), (True, sunset)):
            actual = _normalize_water_for_fish_det(img, is_warm_sunset=warm)
            np.testing.assert_array_equal(actual, np.clip(expected, 0, 255).astype(np.uint8))

    def test_masked_high_score_box_cannot_suppress_nearby_pond_fish(self) -> None:
        output = np.zeros((1, 10, 6), dtype=np.float32)
        # The box at x=690 is inside the player mask; x=704 is not.
        output[0, 0] = (345, 222, 27, 15, 0.80, 0.05)
        output[0, 1] = (352, 222, 27, 15, 0.66, 0.06)
        output[0, 2] = (353, 222, 27, 15, 0.49, 0.02)
        hud = np.zeros(self.frame.shape[:2], np.uint8)
        hud[420, 690] = 255
        with (
            patch("maapetit.agent.coastal_ai._load_onnx_net", return_value=object()),
            patch("maapetit.agent.coastal_ai._infer_net", return_value=output),
        ):
            detector = FishDetectorAI()
            self.assertEqual(detector.detect(self.frame, hud_mask=hud), [])
            with patch("maapetit.agent.inland_fishing_vision.get_fish_detector", return_value=detector):
                found = detect_inland_fish_shadows(self.frame, use_inland_seg=False, mask_route_line=False)
            self.assertEqual([f.cx for f in found], [704])

    def test_dark_pass_keeps_disjoint_neighbours_and_matches_each_original_once(self) -> None:
        ordinary = FishDetection(880, 420, (865, 410, 30, 20), 330, 0.85, False, 240)
        duplicate = FishDetection(882, 420, (867, 410, 30, 20), 330, 0.70, False, 242)
        gold = FishDetection(914, 420, (899, 410, 30, 20), 330, 0.75, True, 274)
        for original, extra in (([ordinary], [gold]), ([], [ordinary, gold]), ([ordinary], [duplicate, gold])):
            with self.subTest(extra=extra), patch("maapetit.agent.inland_fishing_vision.get_fish_detector") as detector:
                detector.return_value.detect.side_effect = [original, extra]
                hits = detect_inland_fish_shadows(self.frame, water_mask=_right_bank(755).water_mask)
                self.assertEqual([f.cx for f in hits], [880, 914])
                self.assertEqual([f.cx for f in filter_castable_inland_fishes(hits, target_quality="gold_only")], [914])

    def test_only_pond_removes_below_threshold_gold_before_nms(self) -> None:
        output = np.zeros((1, 10, 6), dtype=np.float32)
        output[0, 0] = (450, 210, 24, 15, 0.01, 0.34)
        output[0, 1] = (450, 210, 24, 15, 0.32, 0.01)
        with (
            patch("maapetit.agent.coastal_ai._load_onnx_net", return_value=object()),
            patch("maapetit.agent.coastal_ai._infer_net", return_value=output),
        ):
            detector = FishDetectorAI()
            self.assertEqual(detector.detect(self.frame, conf_fish=0.30, conf_gold=0.36), [])
            with patch("maapetit.agent.inland_fishing_vision.get_fish_detector", return_value=detector):
                found = detect_inland_fish_shadows(self.frame, use_inland_seg=False, mask_route_line=False)
            self.assertEqual([f.is_gold for f in found], [False])

    def test_confirmation_recovers_one_missed_frame_without_switching_grade(self) -> None:
        target = _shadow(890, 405, gold=True)
        for second, third, success in [([], [target], True), ([_shadow(890, 405)], [target], True),
                                       ([], [_shadow(890, 405)], False), ([], [_shadow(990, 405, gold=True)], False)]:
            scans = iter([second, third])
            with patch.object(self.world, "capture", return_value=self.frame) as capture:
                result = ilf._confirm_inland_fish(self.world, target, lambda _: next(scans),
                                                  target_quality="all", skip_zones=[])
            self.assertEqual(result is not None, success)
            self.assertEqual(capture.call_count, 2)

    def test_braking_projects_weak_target_before_filtering_or_selecting_neighbour(self) -> None:
        from maapetit.agent.coastal_vision import TrackingFishDetector

        rng = np.random.default_rng(481)
        moving = rng.integers(40, 200, self.frame.shape, dtype=np.uint8)  # Daylight: one model pass.
        stopped = np.roll(moving, 86, axis=0)
        seg = _right_bank(710)
        initial = _shadow(864, 315)
        for present, neighbour in ((True, False), (True, True), (False, True)):
            output = np.zeros((1, 10, 6), np.float32)
            if present:
                output[0, 0] = (432, 212.5, 24, 16, 0.27, 0.02)
            if neighbour:
                output[0, 1] = (432, 169.5, 24, 16, 0.79, 0.02)
            with (
                self.subTest(present=present, neighbour=neighbour),
                patch.object(self.world, "capture", side_effect=stopped.copy),
                patch("maapetit.agent.coastal_ai._load_onnx_net", return_value=object()),
                patch("maapetit.agent.coastal_ai._infer_net", return_value=output) as infer,
                patch("maapetit.agent.inland_fishing_vision.get_fish_detector", return_value=FishDetectorAI()),
            ):
                detect = TrackingFishDetector(lambda f, refs: detect_inland_fish_shadows(
                    f, water_mask=seg.water_mask, tracked=refs,
                ))
                result = ilf._confirm_inland_fish(
                    self.world, initial, detect, target_quality="all", skip_zones=[], moving_frame=moving,
                    segment_frame=lambda _: seg,
                )
                self.assertEqual(result[0].cy if result else None, 401 if present else None)
                self.assertEqual(infer.call_count, 1 if present else 2)

    def test_stopping_motion_compensation_requires_matching_ground_and_grade(self) -> None:
        target = _shadow(890, 310, gold=True)
        for shift, gold, expected in [((0, 86), True, True), (None, True, False), ((0, 86), False, False),
                                      ((0, -86), True, False)]:
            with (
                patch.object(self.world, "capture", return_value=self.frame),
                patch.object(ilf, "_measure_ground_shift_px", return_value=shift),
            ):
                result = ilf._confirm_inland_fish(
                    self.world, target, lambda _: [_shadow(890, 415, gold=gold)], target_quality="all",
                    skip_zones=[], moving_frame=self.frame,
                )
            self.assertEqual(result is not None, expected)

    def _approach(self, shifts, edges, fish_scans, *, target=None):
        frames = iter(range(1, 12))
        masks = [_right_bank(x) for x in edges]
        steps = iter(shifts)
        scans = iter(fish_scans)
        with (
            patch.object(self.world, "capture", side_effect=lambda: next(frames)),
            patch.object(ilf, "_measure_ground_shift_px", side_effect=lambda *_: next(steps, (0.0, 0.0))),
            patch.object(ilf, "_hold_keys_pulse") as press,
        ):
            result = ilf._approach_shore_airwall(
                self.world, self.world, target or _shadow(910, 450), 0,
                detect_fish=lambda _: next(scans, []),
                plan_line_fn=lambda _: SimpleNamespace(found=True, dist_to_line_px=75),
                target_quality="all", skip_zones=[], water_mask=masks[0].water_mask,
                segment_frame=lambda idx: masks[min(idx, len(masks) - 1)],
            )
        return result, [c.args[2] for c in press.call_args_list]

    def test_early_stop_requires_progress_to_cast_band_and_unbroken_water(self) -> None:
        water = np.zeros((720, 1280), np.uint8)
        water[:350] = 255
        target = _shadow(740, 250)
        self.assertFalse(is_ready_to_cast_inland(target, water_mask=water))
        self.assertTrue(ilf._can_approach_inland(target, water))
        self.assertFalse(ilf._can_approach_inland(target, None))
        self.assertFalse(ilf._can_approach_inland(_shadow(740, 215), water))
        water[280:315] = 0
        self.assertFalse(ilf._can_approach_inland(target, water))
        self.assertFalse(ilf._can_approach_inland(_shadow(1190, 350), _right_bank(790).water_mask))

    def test_direct_cast_needs_close_side_fish_and_water_behind_grass(self) -> None:
        water = _right_bank(755).water_mask
        self.assertTrue(ilf._has_direct_cast_margin(_shadow(865, 410), water))
        self.assertFalse(ilf._has_direct_cast_margin(_shadow(865, 410), None))
        self.assertFalse(ilf._has_direct_cast_margin(_shadow(865, 410), _right_bank(800).water_mask))
        self.assertFalse(ilf._has_direct_cast_margin(_shadow(770, 445), water))
        self.assertFalse(ilf._has_direct_cast_margin(_shadow(885, 410), water))
        self.assertFalse(ilf._has_direct_cast_margin(_shadow(865, 410), _right_bank(780).water_mask))
        self.assertFalse(ilf._has_direct_cast_margin(_shadow(950, 440), water))
        self.assertFalse(ilf._has_direct_cast_margin(_shadow(805, 300), water))
        water[400:420, 860:870] = 0
        self.assertFalse(ilf._has_direct_cast_margin(_shadow(865, 410), water))

    def test_brake_uses_nearest_cast_window_and_scan_latency(self) -> None:
        far, near = _shadow(840, 130), _shadow(840, 185)
        self.assertFalse(ilf._brake_for_fish([far], scan_s=0.03, approach_shore=True))
        self.assertTrue(ilf._brake_for_fish([far], scan_s=0.15, approach_shore=True))
        self.assertTrue(ilf._brake_for_fish([far, near], scan_s=0.03, approach_shore=True))
        self.assertFalse(ilf._brake_for_fish([near], scan_s=0.03, approach_shore=False))
        self.assertFalse(ilf._brake_for_fish([_shadow(1140, 290)], scan_s=0.03, approach_shore=True))
        self.assertTrue(ilf._brake_for_fish([_shadow(1140, 380)], scan_s=0.03, approach_shore=True))

    def test_pond_rechecks_include_inference_time_but_keep_settle_and_fresh_frames(self) -> None:
        target = _shadow(875, 405)
        seg = _right_bank(755)
        for duration in (0.03, 0.16):
            with self.subTest(duration=duration), _patrol_clock(self.world) as clock:
                times = []

                def detect(_img):
                    times.append(clock.perf_counter())
                    clock.sleep(duration)
                    return [] if len(times) == 1 else [target]

                with (
                    patch.object(self.world, "capture", side_effect=self.frame.copy),
                    patch.object(self.world, "sleep", side_effect=clock.sleep),
                ):
                    found = ilf._confirm_inland_fish(
                        self.world, target, detect, target_quality="all", skip_zones=[],
                    )
                    self.assertIsNotNone(found)
                    self.assertAlmostEqual(times[0], ilf.FISH_CONFIRM_SETTLE_S)
                    retry = max(duration + ilf.PATROL_MIN_WAIT_S, ilf.FISH_RECHECK_S)
                    self.assertAlmostEqual(times[1] - times[0], retry)
                    times.clear()
                    confirmed = ilf._next_school_target(
                        self.world, target, detect_fish=detect, segment_frame=lambda _: seg,
                        target_quality="all", skip_zones=[], require_water=True,
                    )
                    self.assertIsNotNone(confirmed)
                    self.assertEqual(len(times), 3)
                    self.assertAlmostEqual(times[1] - times[0], max(duration + ilf.PATROL_MIN_WAIT_S, 0.12))
                    self.assertAlmostEqual(times[2] - times[1], retry)

    def test_next_school_target_checks_every_candidate_and_rejects_grass_or_opposite_bank(self) -> None:
        seg = _right_bank(730)
        seg.water_mask[:, :550] = 255
        seg.water_mask[345:380, 785:] = 0
        anchor = _shadow(860, 440)
        opposite, across_grass = _shadow(440, 440), _shadow(870, 305)
        vanished, remaining = _shadow(960, 435, gold=True), _shadow(830, 530)
        scans = iter([[opposite, across_grass, vanished, remaining], [opposite, across_grass, remaining]])
        with patch.object(self.world, "capture", return_value=self.frame):
            found = ilf._next_school_target(
                self.world, anchor, detect_fish=lambda _: next(scans), segment_frame=lambda _: seg,
                target_quality="gold_priority", skip_zones=[], require_water=True,
            )
        self.assertIsNotNone(found)
        self.assertEqual(found[0], remaining)
        self.assertFalse(ilf._same_school_bank(anchor, opposite, None))
        self.assertFalse(ilf._same_school_bank(anchor, across_grass, seg.water_mask))

    def test_school_keeps_in_range_fish_first_and_requires_an_unused_approach(self) -> None:
        anchor, far, near = _shadow(850, 410), _shadow(1045, 410), _shadow(880, 290)
        seg = _right_bank(755)
        for allow, hits, expected in (
            (False, [far], None),
            (True, [far, near], near),
            (True, [far], far),
            (True, [_shadow(1110, 410)], None),
        ):
            with self.subTest(allow=allow, hits=hits), patch.object(self.world, "capture", side_effect=self.frame.copy):
                found = ilf._next_school_target(
                    self.world, anchor, detect_fish=lambda _: hits, segment_frame=lambda _: seg,
                    target_quality="all", skip_zones=[], require_water=True, allow_approach=allow,
                )
                self.assertEqual(found[0] if found else None, expected)

    def test_short_empty_wait_requires_a_stable_bobber_and_clear_water_without_a_recent_fish(self) -> None:
        seg = _right_bank(710)
        bobber = (860, 400)
        daylight = np.full_like(self.frame, (110, 135, 75))
        sunset = np.full_like(self.frame, (35, 75, 70))
        close = [_shadow(890, 410)]
        for name, frame, first, fixes, expected in [
            ("empty", daylight, [], [bobber] * 5, True),
            ("night", self.frame, [], [bobber] * 5, False),
            ("sunset", sunset, [], [bobber] * 5, False),
            ("lost", daylight, [], [bobber, bobber, None, bobber, bobber], False),
            ("drift", daylight, [], [bobber, bobber, (900, 400), bobber, bobber], False),
            ("ripples", daylight, close, [bobber] * 5, False),
        ]:
            with self.subTest(name=name), patch.object(ilf, "detect_inland_bobber", side_effect=fixes):
                scans = iter([first, [], [], [], []])
                check, _ = ilf._make_inland_escape_checker(
                    lambda _: next(scans), bobber, segment_frame=lambda _: seg,
                )
                outcomes = [check(frame, t, 0.0) for t in (2.7, 6.1, 6.5, 6.9, 7.3)]
                self.assertEqual(outcomes, [False] * 4 + [expected])

    def test_late_bite_wins_over_pond_retraction(self) -> None:
        from maapetit.agent import fishing_shared as shared, fishing_vision as vision
        from ._fishing_fakes import FakeDialogueDetector, FakeFoodVision, FakeForegroundInput, FakeRuntime

        for outcome in (shared.BiteEscaped(self.frame), shared.BiteTimeout(self.frame)):
            fishing = FakeFishingVision()
            with (
                self.subTest(outcome=type(outcome)),
                patch.object(shared, "confirm_cast_entered", return_value=shared.CastConfirmed(self.frame)),
                patch.object(shared, "wait_for_bite", return_value=outcome),
                patch.object(fishing, "detect_bite", return_value=SimpleNamespace(scale=1.0)),
                patch.object(vision, "retract_cast_and_wait", return_value=False) as pull,
                patch.object(vision, "run_reel_loop", return_value=vision.ReelResult("stopped", 0, False)) as reel,
            ):
                shared.finish_cast_and_reel(
                    FakeRuntime(frames=[self.frame]), FakeForegroundInput(), fishing, FakeDialogueDetector(),
                    FakeFoodVision(), policy=ilf._INLAND_CAST_REEL_POLICY, bite_timeout=20.0, reel_timeout=45.0,
                    record_harvest=False, cast_idx=1,
                )
                pull.assert_not_called()
                reel.assert_called_once()

    def test_weak_edge_shadow_needs_water_and_must_not_bypass_hud_or_gold_thresholds(self) -> None:
        # Detector output is letterboxed at half scale with 12 px of top padding.
        output = np.zeros((1, 10, 6), dtype=np.float32)
        for i, (x, y) in enumerate([(1100, 480), (880, 420), (840, 650), (1160, 530), (1110, 580)]):
            output[0, i] = (x / 2, y / 2 + 12, 24, 16, 0.27, 0.03)
        output[0, 5] = (540, 202, 24, 16, 0.03, 0.33)
        water = _right_bank(710).water_mask
        water[570:590, 1100:1120] = 0
        day = np.full_like(self.frame, (110, 135, 75))
        with (
            patch("maapetit.agent.coastal_ai._load_onnx_net", return_value=object()),
            patch("maapetit.agent.coastal_ai._infer_net", return_value=output) as infer,
            patch("maapetit.agent.inland_fishing_vision.get_fish_detector", return_value=FishDetectorAI()),
        ):
            hits = detect_inland_fish_shadows(day, water_mask=water)
            self.assertEqual({(f.cx, f.cy) for f in hits}, {(1100, 480), (840, 650)})
            self.assertEqual(infer.call_count, 1)
            self.assertFalse(detect_inland_fish_shadows(day, use_inland_seg=False))

    def test_edge_shadow_can_reappear_after_stopping_or_a_single_bank_step(self) -> None:
        edge, shifted = _shadow(1110, 480), _shadow(1050, 480)
        scans = iter([[], [], [edge]])
        with patch.object(self.world, "capture", return_value=self.frame):
            result = ilf._confirm_inland_fish(
                self.world, edge, lambda _: next(scans), target_quality="all", skip_zones=[],
                segment_frame=lambda _: _right_bank(710),
            )
        self.assertIsNotNone(result)
        self.assertEqual(result[0], edge)
        approach, pulses = self._approach([(-60, 0)], [755, 695], [[], [], [shifted]], target=edge)
        self.assertEqual(approach.target, shifted)
        self.assertEqual(len(pulses), 1)

    def test_shallow_water_at_end_of_ray_is_not_a_land_barrier(self) -> None:
        fish = _shadow(766, 420)
        self.assertTrue(is_ready_to_cast_inland(fish, water_mask=_right_bank(765).water_mask))
        self.assertFalse(is_ready_to_cast_inland(fish, water_mask=_right_bank(769).water_mask))
        self.assertFalse(is_ready_to_cast_inland(_shadow(880, 420), water_mask=_right_bank(879).water_mask))

    def test_float_contact_protects_against_other_fish_and_long_occlusion(self) -> None:
        seg = _right_bank(710)
        for later in ([], [_shadow(1050, 400)]):
            scans = iter([[_shadow(866, 400)]])
            check, _ = ilf._make_inland_escape_checker(
                lambda _: next(scans, later), (860, 400), segment_frame=lambda _: seg,
            )
            with self.subTest(later=later), patch.object(ilf, "detect_inland_bobber", return_value=(860, 400)):
                for t in (3.0, 3.4, 3.8, 4.2, 11.6, 12.0, 12.4, 12.8, 13.2):
                    self.assertFalse(check(self.frame, t, 0.0), t)

    def test_pond_keeps_waiting_after_early_or_partial_float_contact(self) -> None:
        frame = np.full_like(self.frame, (110, 135, 75))
        seg = _right_bank(710)
        for times, xs in [([1.2], [866]), ([2.7], [923]), ([2.7, 3.1], [982, 948])]:
            for later in ([], [_shadow(1090, 400)]):
                with self.subTest(xs=xs, later=later), patch.object(ilf, "detect_inland_bobber", return_value=(860, 400)):
                    check, _ = ilf._make_inland_escape_checker(
                        lambda img: current, (860, 400), segment_frame=lambda _: seg,
                    )
                    for t, x in zip(times, xs):
                        current = [_shadow(x, 400)]
                        self.assertFalse(check(frame, t, 0.0))
                    current = later
                    for t in (3.5, 3.9, 4.3, 6.2, 6.6, 7.0, 7.4, 11.6, 12.0, 12.4, 12.8, 13.2):
                        self.assertFalse(check(frame, t, 0.0), t)

    def test_pond_large_fish_reaches_float_behind_a_closer_small_shadow(self) -> None:
        from dataclasses import replace

        seg = _right_bank(710)
        # The nearest center is not the nearest head.
        big = replace(_shadow(940, 400), box=(898, 380, 84, 40), area_px=1800)
        fish = iter([[_shadow(790, 400), big]])
        with patch.object(ilf, "detect_inland_bobber", return_value=(860, 400)):
            check, _ = ilf._make_inland_escape_checker(
                lambda _: self.fail("paired scan expected"), (860, 400),
                scan_escape=lambda _, _crc: (seg, next(fish, [_shadow(1090, 400)])),
            )
            for t in (2.7, 3.1, 3.5, 3.9):
                self.assertFalse(check(self.frame, t, 0.0))

    def test_pond_bobber_crop_preserves_coordinates_and_water_cutout(self) -> None:
        import cv2

        for height in (720, 800):
            frame = np.full((height, 1280, 3), (110, 135, 75), np.uint8)
            water = np.zeros(frame.shape[:2], np.uint8)
            water[180:620, 690:1120] = 255
            pos = (921, 387)
            cv2.circle(frame, pos, 14, (225, 225, 225), 2)
            cv2.circle(frame, pos, 7, (50, 75, 195), -1)
            cv2.circle(water, pos, 10, 0, -1)
            original = water.copy()
            self.assertEqual(detect_inland_bobber(frame, water), pos)
            np.testing.assert_array_equal(water, original)

    def test_repeated_pond_capture_does_not_count_as_fresh_empty_water(self) -> None:
        import cv2

        frame = np.full_like(self.frame, (110, 135, 75))
        bobber = (860, 400)
        cv2.circle(frame, bobber, 14, (225, 225, 225), 2)
        cv2.circle(frame, bobber, 7, (50, 75, 195), -1)
        seg = _right_bank(710)
        calls = []

        def scan(img, crc):
            self.assertEqual(crc, ilf._frame_crc(img))
            calls.append(int(img[350, 900, 0]))
            return seg, []

        check, reset = ilf._make_inland_escape_checker(lambda _: [], bobber, scan_escape=scan)
        for i in range(6):
            self.assertFalse(check(frame.copy(), 6.1 + i * 0.4, 0))
        self.assertEqual(calls, [110])
        for i in range(4):
            frame[350, 900, 0] += 1
            self.assertEqual(check(frame, 8.5 + i * 0.4, 0), i == 3)
        reset()
        self.assertFalse(check(frame, 10.2, 0))
        self.assertEqual(calls, [110, 111, 112, 113, 114, 114])

    def test_only_a_continuous_retreat_can_cancel_an_approach(self) -> None:
        seg = _right_bank(710)
        for name, xs, expected in (
            ("turn away", [1000, 965, 950, 966, 984, 1004, 1026, 1052, 1079], True),
            ("touched", [1000, 965, 900, 933, 960, 984, 1004, 1026, 1052], False),
            ("other fish", [1000, 965, 950, 1100, 1115, 1130, 1145], False),
            ("occluded", [1000, 965, 950, None, 984, 1004, 1026, 1052], False),
            ("turn back", [1000, 965, 950, 966, 984, 960, 935, 900], False),
        ):
            with self.subTest(scene=name), patch.object(ilf, "detect_inland_bobber", return_value=(860, 400)):
                scans = iter([[_shadow(x, 400)] if x else [] for x in xs])
                check, _ = ilf._make_inland_escape_checker(
                    lambda _: next(scans, [_shadow(1100, 400)]), (860, 400), segment_frame=lambda _: seg,
                )
                pull = next((i for i in range(30) if check(self.frame, 2.7 + i * 0.4, 0)), None)
                if expected:
                    self.assertIsNotNone(pull)
                    self.assertTrue(5 <= pull <= 9, pull)
                else:
                    self.assertIsNone(pull)

    def test_pond_does_not_pull_when_bobber_disappears_during_bite(self) -> None:
        seg = _right_bank(710)
        fixes = iter([(860, 400)])
        with patch.object(ilf, "detect_inland_bobber", side_effect=lambda *_: next(fixes, None)):
            check, _ = ilf._make_inland_escape_checker(
                lambda _: [], (860, 400), segment_frame=lambda _: seg,
            )
            for t in (2.7, 11.6, 12.0, 12.4, 12.8, 13.2):
                self.assertFalse(check(self.frame, t, 0.0))

    def test_slow_approach_survives_a_missed_frame_and_disappearing_shadow(self) -> None:
        seg = _right_bank(710)
        for offsets in (
            [150, 139, 128, 117, 106, 95],
            [117, 109, 101, 93, 85, 77],
            [108, 100, None, 89, 83, 78],
        ):
            with self.subTest(offsets=offsets), patch.object(ilf, "detect_inland_bobber", return_value=(860, 400)):
                scans = iter([[_shadow(860 + dx, 400)] if dx is not None else [] for dx in offsets])
                check, _ = ilf._make_inland_escape_checker(
                    lambda _: next(scans, [_shadow(1100, 400)]), (860, 400), segment_frame=lambda _: seg,
                )
                for i in range(22):
                    self.assertFalse(check(self.frame, 6.3 + i * 0.4, 0.0), i)

    def test_unrelated_shadows_do_not_fake_an_approach(self) -> None:
        # Switching sides, changing size or jitter at a fixed radius is not a bite.
        from dataclasses import replace

        still = _shadow(950, 400)
        for first in (_shadow(720, 400), replace(_shadow(990, 400), area_px=3000), _shadow(952, 400)):
            with self.subTest(first=first):
                scans = iter([[first], [still], [_shadow(952, 400)], [still]])
                check, _ = ilf._make_inland_escape_checker(lambda _: next(scans), (860, 400))
                self.assertEqual([check(self.frame, t, 0.0) for t in (7.2, 7.6, 8.0, 8.4)],
                                 [False, False, False, True])

    def test_approaching_fish_and_popup_interrupt_fast_empty_streak(self) -> None:
        seg = _right_bank(710)
        frame = np.full_like(self.frame, (110, 135, 75))
        with patch.object(ilf, "detect_inland_bobber", return_value=(860, 400)):
            check, reset = ilf._make_inland_escape_checker(lambda _: [], (860, 400), segment_frame=lambda _: seg)
            for t in (6.1, 6.5, 6.9):
                self.assertFalse(check(frame, t, 0.0))
            reset()
            self.assertFalse(check(frame, 7.3, 0.0))
            scans = iter([[_shadow(x, 400)] for x in (1010, 989, 964, 945)])
            check, _ = ilf._make_inland_escape_checker(lambda _: next(scans), (860, 400), segment_frame=lambda _: seg)
            for t in (7.6, 8.0, 8.4, 8.8):
                self.assertFalse(check(frame, t, 0.0))

    def test_no_pulse_at_edge_and_no_cast_if_target_moves_beyond_reach(self) -> None:
        result, durations = self._approach([], [700], [])
        self.assertIsNotNone(result.target)
        self.assertEqual(durations, [])
        far = _shadow(1080, 405)
        result, _ = self._approach([(-60, 0)], [755, 695], [[far], [far]], target=_shadow(1020, 405))
        self.assertIsNone(result.target)

    def test_unreliable_motion_does_not_confirm_airwall_or_authorize_short_cast(self) -> None:
        self.assertIsNone(ilf._measure_ground_shift_px(self.frame, self.frame))
        far = _shadow(1120, 450)
        result, durations = self._approach([None, None], [785, 785], [[far], [far]], target=far)
        self.assertEqual(durations, [ilf.SHORE_APPROACH_PULSE_S])
        self.assertFalse(result.hit_airwall)
        self.assertIsNone(result.target)

    def test_verified_edge_stops_after_first_successful_pulse(self) -> None:
        target = _shadow(850, 450)
        result, durations = self._approach([(-60, 0)], [755, 695], [[target]])
        self.assertEqual(result.target, target)
        self.assertEqual(len(durations), 1)
        self.assertEqual(result.moved_pulses, 1)

    def test_one_step_rechecks_reach_without_walking_all_the_way_to_the_edge(self) -> None:
        for fish, reachable in [(_shadow(1065, 450), True), (_shadow(1170, 450), False)]:
            with self.subTest(fish=fish.cx):
                result, durations = self._approach([(-50, 0)], [800, 750], [[fish], [fish]], target=_shadow(1115, 450))
                self.assertEqual(durations, [0.24])
                self.assertEqual(result.target, fish if reachable else None)
                self.assertFalse(result.hit_airwall)

    def test_sliding_along_bank_does_not_trigger_another_step(self) -> None:
        _, durations = self._approach([(0, 15)], [780, 780], [[_shadow(910, 490)]])
        self.assertEqual(durations, [ilf.SHORE_APPROACH_PULSE_S])

    def _adaptive_approach(self, *, first=1045, second=1030, shift=(-20, 0), edge=770,
                           plan=None, neighbour=None, start=1065, on_capture=None, skip_safe_trim=False):
        plan = plan or LineContour2DPlan(True, False, reach_px=360, dist_to_line_px=20)
        steps = []
        waits = []
        zones = [(810, 360, float("inf"))]

        def capture():
            if on_capture:
                on_capture()
            return self.frame.copy()

        def scan(_):
            x = first if len(steps) == 1 else second
            hits = [] if x is None else [_shadow(x, 405)]
            if neighbour is not None:
                hits.append(_shadow(neighbour, 405))
            return hits

        with (
            patch.object(self.world, "capture", side_effect=capture),
            patch.object(self.world, "sleep", side_effect=waits.append),
            patch.object(ilf, "_measure_ground_shift_px", side_effect=[shift, (-15, 0)]),
            patch.object(ilf, "_hold_keys_pulse", side_effect=lambda _a, keys, t: steps.append((keys, t))),
        ):
            result = ilf._approach_shore_airwall(
                self.world, self.world, _shadow(start, 405), self.frame,
                detect_fish=scan, plan_line_fn=lambda _: plan, target_quality="all", skip_zones=zones,
                water_mask=_right_bank(790).water_mask,
                segment_frame=lambda _: _right_bank(edge if len(steps) == 1 else edge - 15),
                skip_safe_trim=skip_safe_trim,
            )
        return result, steps, waits, zones

    def test_pond_turn_tap_requires_live_target_and_water_and_never_repeats(self) -> None:
        target = _shadow(735, 430)
        for scene in ("lip", "lost", "other", "dry", "focus"):
            with self.subTest(scene=scene):
                self.world.generation = 0
                hits = {"lost": [], "other": [_shadow(830, 430)]}.get(scene, [target])

                def capture():
                    if scene == "focus":
                        self.world.generation += 1
                    return self.frame.copy()

                with (
                    patch.object(self.world, "capture", side_effect=capture),
                    patch.object(ilf, "_hold_keys_pulse") as press,
                    patch.object(ilf, "_measure_ground_shift_px", return_value=(0.0, 0.0)),
                ):
                    result = ilf._approach_shore_airwall(
                        self.world, self.world, target, self.frame, detect_fish=lambda _: hits,
                        plan_line_fn=lambda _: LineContour2DPlan(True, False), target_quality="all",
                        skip_zones=[], water_mask=_right_bank(710).water_mask,
                        segment_frame=lambda _: None if scene == "dry" else _right_bank(710),
                        face_fish=scene != "lip",
                    )
                press.assert_called_once_with(self.world, ("right",), ilf.SHORE_FACE_TAP_S)
                self.assertEqual(result.target, target if scene == "lip" else None)
                if scene == "focus":
                    self.assertFalse(result.keys)

    def test_pond_fast_approach_only_skips_the_clear_close_trim(self) -> None:
        for fast, x, expected in ((False, 890, 2), (True, 890, 1), (True, 790, 2), (True, 965, 2)):
            with self.subTest(fast=fast, x=x):
                result, steps, _, _ = self._adaptive_approach(
                    start=x + 20, first=x, second=x - 15, edge=770, skip_safe_trim=fast,
                )
                self.assertEqual(len(steps), expected)
                self.assertEqual(result.target, _shadow(x if expected == 1 else x - 15, 405))

    def test_pond_lip_fish_gets_safe_bank_trim_even_when_in_range(self) -> None:
        result, steps, _, _ = self._adaptive_approach(start=810, first=790, second=775, edge=770)
        self.assertEqual(len(steps), 2)
        self.assertEqual(result.target, _shadow(775, 405))
        self.assertLess(steps[1][1], steps[0][1])

    def test_trim_closes_remaining_gap_only_with_safe_progress_on_original_fish(self) -> None:
        result, steps, _, _ = self._adaptive_approach(first=965, second=950, start=985)
        self.assertEqual(result.target, _shadow(950, 405))
        self.assertEqual(steps, [(("right",), 0.24), (("right",), 0.16)])
        for case in ({"edge": 745}, {"plan": LineContour2DPlan(True, True)}, {"shift": (0, 20)}):
            with self.subTest(case=case):
                _, steps, _, _ = self._adaptive_approach(first=965, start=985, **case)
                self.assertEqual(len(steps), 1)

    def test_adaptive_approach_only_trims_a_reachable_shortfall(self) -> None:
        result, steps, waits, zones = self._adaptive_approach()
        self.assertEqual(result.target, _shadow(1030, 405))
        self.assertEqual((result.moved_pulses, result.cum_dx, result.cum_dy), (2, -35, 0))
        self.assertEqual(steps[0], (("right",), 0.24))
        self.assertEqual(steps[1][0], ("right",))
        self.assertTrue(0.08 <= steps[1][1] <= 0.16)
        self.assertTrue(0.08 <= waits[1] <= 0.10)
        self.assertEqual(zones[0][0], 775)
        closer, shorter, _, _ = self._adaptive_approach(first=1037, second=1022, start=1057)
        self.assertEqual(closer.target, _shadow(1022, 405))
        self.assertLess(shorter[1][1], steps[1][1])

    def test_adaptive_approach_rejects_unsafe_trim_and_prefers_a_ready_neighbour(self) -> None:
        for options in (
            {"first": None}, {"first": 1080}, {"first": 1060}, {"shift": None},
            {"shift": (0, 20)}, {"shift": (20, 0)}, {"edge": 790}, {"edge": 735},
            {"plan": SimpleNamespace(found=True, dist_to_line_px=20)},
            {"plan": LineContour2DPlan(False, False)}, {"plan": LineContour2DPlan(True, True)},
            {"plan": LineContour2DPlan(True, False, reach_px=350, preview_bearing_deg=35)},
            {"plan": LineContour2DPlan(True, False, reach_px=350, bearing_deg=50)},
            {"plan": LineContour2DPlan(True, False, reach_px=100)},
        ):
            with self.subTest(options=options):
                result, steps, _, _ = self._adaptive_approach(**options)
                self.assertIsNone(result.target)
                self.assertEqual(len(steps), 1)
        result, steps, _, _ = self._adaptive_approach(neighbour=960)
        self.assertEqual(result.target, _shadow(960, 405))
        self.assertEqual(len(steps), 1)

    def test_adaptive_approach_never_uses_a_third_step_or_a_stale_target(self) -> None:
        for x in (None, 1042, 940):
            with self.subTest(last=x):
                result, steps, _, zones = self._adaptive_approach(second=x)
                self.assertEqual(len(steps), 2)
                self.assertIsNone(result.target)
                self.assertEqual(zones[0][0], 775)

    def test_adaptive_approach_drops_pending_input_after_focus_loss_or_stop(self) -> None:
        for attr in ("generation", "stopped"):
            with self.subTest(event=attr):
                self.world.generation = 0
                self.world.stopped = False
                result, steps, _, _ = self._adaptive_approach(on_capture=lambda: setattr(self.world, attr, 1))
                self.assertIsNone(result.target)
                self.assertEqual(len(steps), 1)
                self.assertFalse(result.keys)

    def test_adaptive_return_remeasures_instead_of_mirroring_both_steps(self) -> None:
        approach = ilf._ShoreApproachResult(None, self.frame, ("right",), 2, -82, 0, False)
        for after, shift, expected in ((40, 41, 1), (68, 32, 2), (100, 0, 1), (76, -15, 1), (None, 25, 1)):
            with self.subTest(offset=after, shift=shift):
                plans = iter([100, after, 30])
                steps = []
                zones = [(840, 360, float("inf"))]
                counts = Counter()

                def plan(_):
                    offset = next(plans)
                    return LineContour2DPlan(offset is not None, False, dist_to_line_px=offset or 0, reach_px=350)

                with (
                    patch.object(self.world, "capture", side_effect=self.frame.copy),
                    patch.object(ilf, "_measure_ground_shift_px", side_effect=[(shift, 0), (22, 0)]),
                    patch.object(ilf, "_hold_keys_pulse", side_effect=lambda _a, keys, t: steps.append((keys, t))),
                ):
                    ilf._return_to_white_line(self.world, self.world, approach, plan_line_fn=plan,
                                              skip_zones=zones, diagnostics=counts)
                self.assertEqual(len(steps), expected)
                self.assertEqual(counts["return_pulses"], expected)
                self.assertTrue(all(keys == ("left",) for keys, _ in steps))
                if expected == 2:
                    self.assertTrue(0.08 <= steps[1][1] <= 0.16)
                    self.assertEqual(zones[0][0], 894)

    def test_return_only_takes_one_reverse_step_even_if_line_is_still_offset(self) -> None:
        approach = ilf._ShoreApproachResult(None, self.frame, ("right",), 1, -50, 0, False)
        for offset, expected in [(45, 0), (140, 1)]:
            with (
                self.subTest(offset=offset),
                patch.object(self.world, "capture", return_value=self.frame),
                patch.object(ilf, "_hold_keys_pulse") as press,
                patch.object(ilf, "_measure_ground_shift_px", return_value=(40, 0)),
            ):
                zones = [(900, 400, float("inf"))]
                ilf._return_to_white_line(
                    self.world, self.world, approach, skip_zones=zones,
                    plan_line_fn=lambda _: SimpleNamespace(found=True, dist_to_line_px=offset),
                )
                self.assertEqual(press.call_count, expected)
                if expected:
                    press.assert_called_once_with(self.world, ("left",), ilf.SHORE_RETURN_PULSE_S)
                self.assertEqual(zones[0][0], 900 + 40 * expected)

    def test_stale_shore_target_retries_once_and_never_swaps_to_opposite_bank(self) -> None:
        other, original = _shadow(330, 410), _shadow(850, 450)
        result, _ = self._approach([(-60, 0)], [755, 695], [[other], [original]])
        self.assertEqual(result.target, original)
        result, _ = self._approach([(-60, 0)], [755, 695], [[other], [other]])
        self.assertIsNone(result.target)

    def test_pond_fast_aim_never_repeats_motion_on_a_late_frame(self) -> None:
        target = _shadow(850, 400)
        start = CastReticle("miss", 750, 400, 0.95, 0.45, 8, 60)
        hit = CastReticle("hit", 824, 400, 0.99, 0.98, 0, 195)
        for late in (False, True):
            tracker = CoastalAdaptiveTracker()
            tracker.seed_reticle_gain(3.2, 3.2)
            rings = [start, *([start] if late else []), hit, hit]
            seen = []
            with (
                self.subTest(late=late), _patrol_clock(self.world) as clock,
                patch.object(self.world, "sleep", side_effect=clock.sleep),
                patch.object(self.world, "capture", side_effect=self.frame.copy),
                patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
                patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=rings),
            ):
                result = aim_and_cast_reticle(
                    self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(),
                    initial_target=target, tracker=tracker, verify_fish_before_release=True,
                    fish_detector=lambda _: seen.append(clock.perf_counter()) or [target],
                    approach_tuning=ilf._PondPerformance(True, SimpleNamespace(has_headroom=True)).aim_tuning,
                )
                self.assertEqual(result.status, "hit_cast")
                move.assert_called_once()
                self.assertEqual(len(seen), 3)
                self.assertAlmostEqual(seen[1] - seen[0], 0.055 if late else 1 / 30)
                self.assertAlmostEqual(seen[2] - seen[1], 0.05)

    def test_pond_forward_center_recheck_keeps_original_target_when_gold_appears(self) -> None:
        target, other = _shadow(640, 260), _shadow(910, 450, gold=True)
        for pond in (True, False):
            with self.subTest(pond=pond):
                initial = CastReticle("miss", 640, 370, 0.9, 0.45, 8, 60)
                def ring(*_args, **_kwargs):
                    if not move.called:
                        return initial
                    x, y = (910, 450) if move.call_args.args[1] > 0 else (640, 260)
                    return CastReticle("hit", x, y, 0.95, 0.97, 0, 195)

                with (
                    patch.object(self.world, "capture", return_value=self.frame),
                    patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                    patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
                    patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=ring),
                ):
                    aim_and_cast_reticle(
                        self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(),
                        initial_target=target, fish_detector=lambda _: [target, other],
                        cancel_direction="down", verify_fish_before_release=True, predictive_lead=False,
                        approach_tuning=ilf._INLAND_AIM_TUNING if pond else None,
                    )
                first_dx, first_dy = move.call_args_list[0].args[1:3]
                if pond:
                    self.assertEqual(first_dx, 0)
                    self.assertLess(first_dy, 0)
                else:
                    self.assertGreater(first_dx, 0)

    def test_pond_stationary_red_center_exits_early_but_allows_a_late_solid_ring(self) -> None:
        target = _shadow(850, 415)
        red = CastReticle("red", 850, 415, 0.9, 0.4, 8, 50)
        solid = CastReticle("hit", 850, 415, 0.99, 0.98, 0, 190)
        for recovers in (True, False):
            rings = iter([red, red])
            with (
                self.subTest(recovers=recovers), _patrol_clock(self.world) as clock,
                patch.object(self.world, "sleep", side_effect=clock.sleep),
                patch.object(self.world, "capture", return_value=self.frame),
                patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True) as hold,
                patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
                patch("maapetit.agent.coastal_vision.detect_runtime_reticle",
                      side_effect=lambda *_a, **_kw: next(rings, solid if recovers else red)),
            ):
                result = aim_and_cast_reticle(
                    self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(),
                    initial_target=target, fish_detector=lambda _: [target], direct_first_move=True,
                    verify_fish_before_release=True, approach_tuning=ilf._INLAND_AIM_TUNING,
                )
                self.assertEqual(result.status, "hit_cast" if recovers else "cancelled")
                self.assertLess(clock.perf_counter(), 1.2)
                self.assertFalse(hold.call_args.args[1])
                move.assert_not_called()

    def test_pond_lost_left_hold_never_pans_the_camera_as_a_reticle(self) -> None:
        for pressed in (True, False):
            self.world.generation = 0

            def interrupt(seconds):
                clock.sleep(seconds)
                if pressed:
                    self.world.generation = 1

            with (
                self.subTest(pressed=pressed), _patrol_clock(self.world) as clock,
                patch.object(self.world, "sleep", side_effect=interrupt),
                patch.object(self.world, "capture", return_value=self.frame),
                patch("maapetit.agent.fishing_vision.set_left_hold", return_value=pressed) as hold,
                patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
                patch("maapetit.agent.coastal_vision.detect_runtime_reticle", return_value=None),
            ):
                result = aim_and_cast_reticle(
                    self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(),
                    initial_target=_shadow(850, 415), fish_detector=lambda _: [],
                    unhide_upward_on_miss=True, approach_tuning=ilf._INLAND_AIM_TUNING,
                )
                move.assert_not_called()
                self.assertFalse(hold.call_args.args[1])
                self.assertEqual(result.status, "cancelled")

    def test_pond_flick_discards_remaining_chunks_after_focus_change(self) -> None:
        self.world.generation = 0
        fish = _shadow(875, 405)
        ring = CastReticle("miss", 575, 405, 0.9, 0.4, 8, 50)

        def pause_after_first_move(seconds):
            clock.sleep(seconds)
            if move.called:
                self.world.generation = 1

        with (
            _patrol_clock(self.world) as clock,
            patch.object(self.world, "sleep", side_effect=pause_after_first_move),
            patch.object(self.world, "capture", return_value=self.frame),
            patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True) as hold,
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
            patch("maapetit.agent.coastal_vision.detect_runtime_reticle", return_value=ring),
        ):
            result = aim_and_cast_reticle(
                self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(),
                initial_target=fish, fish_detector=lambda _: [fish], direct_first_move=True,
                verify_fish_before_release=True, approach_tuning=ilf._INLAND_AIM_TUNING,
            )
        self.assertEqual(result.cancel_reason, "input_interrupted")
        self.assertEqual(move.call_count, 1)
        self.assertFalse(hold.call_args.args[1])

    def test_pond_steering_brakes_on_reversal_and_preserves_near_and_vertical_limits(self) -> None:
        from maapetit.agent.coastal_vision import _ReticleServo, _split_reticle_move

        ret = CastReticle("miss", 500, 400, 0.9, 0.4, 8, 50)
        for scale in (1.0, 0.9):
            tracker = CoastalAdaptiveTracker()
            pond = _ReticleServo(tracker, scale, tuning=ilf._INLAND_AIM_TUNING)
            default = _ReticleServo(tracker, scale)
            self.assertEqual(pond.approach_move(ret, 550, 420, 54), default.approach_move(ret, 550, 420, 54))
            self.assertEqual(pond.approach_move(ret, 800, 400, 300, live_synced=False), (320, 0))
            self.assertGreater(pond.approach_move(ret, 600, 400, 100)[0], default.approach_move(ret, 600, 400, 100)[0])
            dx, dy = pond.approach_move(ret, 500, 0, 400, direct=True)
            chunks = _split_reticle_move(dx, dy)
            self.assertLessEqual(len(chunks), 4)
            self.assertTrue(all(abs(y) <= 260 for _, y in chunks))
            self.assertEqual(sum(y for _, y in chunks), dy)
            pond.send_single(None, ret, 420, 0, move_fn=lambda *_a, **_kw: True)
            self.assertGreaterEqual(pond.approach_move(ret, 390, 400, 110)[0], -160)

    def test_pond_flick_profile_rejects_invalid_values_and_tolerates_write_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            for content in ("{", "[]", '{"version": 2, "x": 4}', '{"version": 1, "x": true, "y": 11}'):
                path.write_text(content, encoding="utf-8")
                tracker = CoastalAdaptiveTracker()
                ilf._PondFlickProfile(path).restore(tracker, self.world)
                self.assertIsNone(tracker.reticle_gain)
            profile = ilf._PondFlickProfile(path)
            tracker.record_reticle_gain(4.0, 4.0)
            tracker.record_reticle_gain(4.0, 4.0)
            with patch.object(ilf, "write_json", side_effect=PermissionError) as save:
                tracker.record_flick_result(overshot=True)
                profile.save_confirmed(tracker, self.world)
                save.assert_not_called()
                tracker.record_flick_result(overshot=False)
                profile.save_confirmed(tracker, self.world)
                save.assert_called_once()
            self.assertEqual(tracker.reticle_gain, (4.0, 4.0))
            self.assertIsNone(profile.x)

    def _capture_reused_frame(self) -> np.ndarray:
        self.frame[0, 0, 0] += 1
        return self.frame

    def test_pond_aim_keeps_live_target_frame_when_capture_reuses_buffer(self) -> None:
        start = CastReticle("miss", 640, 400, 0.9, 0.4, 8, 50)
        hit = CastReticle("hit", 850, 400, 0.95, 0.97, 0, 195)
        for direct in (False, True):
            rings = iter([start])
            self.frame[0, 0, 0] = 0

            def detect(frame):
                return [_shadow(850 + 3 * int(frame[0, 0, 0]), 400)]

            with (
                self.subTest(direct=direct), _patrol_clock(self.world) as clock,
                patch.object(self.world, "sleep", side_effect=clock.sleep),
                patch.object(self.world, "capture", side_effect=self._capture_reused_frame),
                patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
                patch("maapetit.agent.coastal_vision.detect_runtime_reticle",
                      side_effect=lambda *_a, **_kw: next(rings, hit)),
            ):
                result = aim_and_cast_reticle(
                    self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(),
                    initial_target=_shadow(850, 400), fish_detector=detect, direct_first_move=direct,
                    verify_fish_before_release=True, approach_tuning=ilf._INLAND_AIM_TUNING,
                    initial_evidence_frame=self.frame,
                )
                self.assertEqual(result.status, "hit_cast")
                self.assertTrue(result.target_live_synced)
                expected = 4 if direct else 3
                self.assertEqual(result.target_box, _shadow(850 + 3 * expected, 400).box)
                self.world.capture()
                self.assertEqual(result.aim_frame[0, 0, 0], expected)

    def test_pond_pull_keeps_live_target_frame_when_capture_reuses_buffer(self) -> None:
        moved = _shadow(870, 400)
        start = CastReticle("miss", 640, 400, 0.9, 0.4, 8, 50)
        hit = CastReticle("hit", 870, 400, 0.95, 0.97, 0, 195)
        red = CastReticle("red", 640, 440, 0.9, 0.4, 8, 50)
        for verify in (True, False):
            self.frame[0, 0, 0] = 0
            with (
                self.subTest(verify=verify), _patrol_clock(self.world) as clock,
                patch.object(self.world, "sleep", side_effect=clock.sleep),
                patch.object(self.world, "capture", side_effect=self._capture_reused_frame),
                patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
                patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=[start, hit, red]),
            ):
                # Time out after the first scan. Pull and settle captures no longer track the fish.
                result = aim_and_cast_reticle(
                    self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(),
                    initial_target=_shadow(850, 400), fish_detector=lambda _: [moved],
                    timeout_s=0.01, cancel_direction="down", verify_fish_before_release=verify,
                    approach_tuning=ilf._INLAND_AIM_TUNING, initial_evidence_frame=self.frame,
                )
                self.assertEqual(result.status, "cancelled" if verify else "hit_cast")
                self.assertTrue(result.target_live_synced)
                self.assertEqual(result.target_box, moved.box)
                self.assertGreater(result.frame[0, 0, 0], 1)
                self.assertEqual(result.aim_frame[0, 0, 0], 1)

    def test_pond_solid_ring_on_target_stops_steering(self) -> None:
        target = _shadow(850, 400)
        start = CastReticle("miss", 640, 370, 0.9, 0.45, 8, 60)
        solid = CastReticle("hit", 810, 400, 0.99, 0.98, 0, 190)
        for direct in (False, True):
            rings = iter([start])
            moves_after_hit = []
            locked = False

            def ring(*_a, **_kw):
                nonlocal locked
                ret = next(rings, solid)
                locked = ret is solid
                return ret

            def move(_controller, dx, dy, **_kw):
                if locked:
                    moves_after_hit.append((dx, dy))
                return True

            with (
                self.subTest(direct=direct), _patrol_clock(self.world) as clock,
                patch.object(self.world, "sleep", side_effect=clock.sleep),
                patch.object(self.world, "capture", side_effect=self.frame.copy),
                patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                patch("maapetit.agent.navigation.controller.relative_camera", side_effect=move),
                patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=ring),
            ):
                result = aim_and_cast_reticle(
                    self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(),
                    initial_target=target, fish_detector=lambda _: [target], direct_first_move=direct,
                    verify_fish_before_release=True, predictive_lead=direct, approach_tuning=ilf._INLAND_AIM_TUNING,
                )
                self.assertEqual(moves_after_hit, [])
                self.assertEqual(result.status, "hit_cast")
                self.assertEqual(result.drop_xy, (810, 400))

    def test_pond_flick_rechecks_before_probing_or_unhiding_an_acquired_ring(self) -> None:
        target = _shadow(850, 400)
        start = CastReticle("miss", 640, 370, 0.9, 0.45, 8, 60)
        hit = CastReticle("hit", 850, 400, 0.99, 0.98, 0, 190)
        dash = CastReticle("miss", 850, 400, 0.9, 0.45, 8, 60)
        red = CastReticle("red", 640, 440, 0.9, 0.4, 8, 50)
        for scene, gap, overrides in (
            ("single flash", [hit, dash], {}),
            ("double flash", [hit, hit, dash, dash], {}),
            ("missing ring", [hit, None, None], {}),
            ("late highlight", [dash, dash], {}),
            ("occluded before flash", [hit, hit, dash], {3: []}),
            ("occluded on arrival", [hit, dash], {2: []}),
            ("neighbour on arrival", [hit], {2: [_shadow(915, 400)]}),
            ("neighbour after flash", [hit, hit, dash, hit], {5: [_shadow(915, 400)]}),
        ):
            sequence = iter([start, *gap])
            samples = []
            scans = []
            stray = []

            def ring(*_a, **_kw):
                ret = red if stray else next(sequence, hit)
                samples.append(ret)
                return ret

            def move(_controller, dx, dy, **_kw):
                if len(samples) > 1:  # A single flick may be split into several input packets.
                    stray.append((dx, dy))
                return True

            def detect(_img):
                scans.append(len(samples))
                return overrides.get(len(samples), [target])

            with (
                self.subTest(scene=scene), _patrol_clock(self.world) as clock,
                patch.object(self.world, "sleep", side_effect=clock.sleep),
                patch.object(self.world, "capture", side_effect=self._capture_reused_frame),
                patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                patch("maapetit.agent.navigation.controller.relative_camera", side_effect=move),
                patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=ring),
            ):
                result = aim_and_cast_reticle(
                    self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(), initial_target=target,
                    fish_detector=detect, ocean_side="right", cancel_direction="down", direct_first_move=True,
                    verify_fish_before_release=True, predictive_lead=False, unhide_upward_on_miss=True,
                    approach_tuning=ilf._INLAND_AIM_TUNING, initial_evidence_frame=self.frame,
                )
                self.assertEqual((result.status, result.drop_xy, result.red_xy, stray), ("hit_cast", (850, 400), None, []))
                self.assertEqual(samples, [start, *gap, hit, hit, hit])
                self.assertEqual(scans, [1] + [i for i, ret in enumerate(samples, 1) if ret is hit])

    def test_pond_flick_fast_lock_still_checks_three_live_fish_before_release(self) -> None:
        target = _shadow(850, 400)
        hit = CastReticle("hit", 850, 400, 0.99, 0.98, 0, 190)
        for headroom, expected in ((False, 0.050), (True, 1 / 30)):
            scans = []
            perf = ilf._PondPerformance(True, SimpleNamespace(has_headroom=headroom))
            with (
                self.subTest(headroom=headroom), _patrol_clock(self.world) as clock,
                patch.object(self.world, "sleep", side_effect=clock.sleep),
                patch.object(self.world, "capture", side_effect=self._capture_reused_frame),
                patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
                patch("maapetit.agent.coastal_vision.detect_runtime_reticle", return_value=hit),
            ):
                result = aim_and_cast_reticle(
                    self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(), initial_target=target,
                    fish_detector=lambda _: scans.append(clock.perf_counter()) or [target],
                    direct_first_move=True, verify_fish_before_release=True, predictive_lead=False,
                    approach_tuning=perf.aim_tuning, initial_evidence_frame=self.frame,
                )
                self.assertEqual(result.status, "hit_cast")
                move.assert_not_called()
                self.assertEqual(len(scans), 3)
                self.assertAlmostEqual(scans[-1] - scans[0], 2 * expected)

    def _replay_pond_lock(self, initial, samples, *, quality="all", latency=0.0, fresh=False, **aim_options):
        # Each sample pairs the ring and the fish detections from the same camera frame.
        moves, seen = [], []
        def ring(*_args, **_kw):
            if moves and moves[-1] == (0, 240):
                return CastReticle("red", 640, 600, 0.9, 0.4, 8, 50)
            ret, fish = samples[min(len(seen), len(samples) - 1)]
            seen.append(fish)
            return ret

        with (
            _patrol_clock(self.world) as clock,
            patch.object(self.world, "sleep", side_effect=clock.sleep),
            patch.object(self.world, "capture", side_effect=self._capture_reused_frame if fresh else self.frame.copy),
            patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
            patch("maapetit.agent.navigation.controller.relative_camera",
                  side_effect=lambda _, dx, dy, **kw: moves.append((dx, dy)) or True),
            patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=ring),
        ):
            result = aim_and_cast_reticle(
                self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(), initial_target=initial,
                fish_detector=TrackingFishDetector(
                    lambda *_: clock.sleep(latency) or seen[-1], frame_crc=(lambda: int(self.frame[0, 0, 0])) if fresh else None,
                ), cancel_direction="down", target_quality=quality, direct_first_move=True,
                verify_fish_before_release=True, approach_tuning=ilf._INLAND_AIM_TUNING,
                initial_evidence_frame=self.frame, **aim_options,
            )
        return result, moves, len(seen)

    def test_flick_observation_refreshes_only_a_unique_live_shadow_without_new_input(self) -> None:
        # A long, moving first response followed by one occluded scan (M8, M317).
        # The release still needs three live hits after the gap.
        start = _shadow(938, 308)

        def ring(x, y, state="miss"):
            return CastReticle(state, x, y, 0.95, 0.97, 0, 195)

        for scene in ("visible", "missing", "ambiguous", "wrong_grade", "ring_glow", "frozen"):
            samples = [(ring(921, 458), [start])]
            for i, (x, y) in enumerate(((862, 387), (854, 395), (844, 392)), 1):
                fish = _shadow(938 - i * 12, 308)
                hits = {"missing": [], "ambiguous": [fish, _shadow(955, 310)],
                        "wrong_grade": [_shadow(fish.cx, fish.cy, gold=True)], "ring_glow": [_shadow(x, y)]}
                samples.append((ring(x, y), hits.get(scene, [fish])))
            samples += [(ring(843, 390), []), (ring(899, 309, "hit"), [_shadow(900, 308)])]
            with self.subTest(scene=scene):
                result, moves, count = self._replay_pond_lock(start, samples, latency=0.14, fresh=scene != "frozen")
                if scene == "visible":
                    self.assertEqual((result.status, result.drop_xy, count), ("hit_cast", (899, 309), 8))
                    self.assertEqual(sum(dx for dx, _ in moves), round(17 * 3.2 * 0.86))
                    self.assertEqual(sum(dy for _, dy in moves), round(-150 * 3.2 * 0.86))
                else:
                    self.assertEqual(result.cancel_reason, "target_lost")

    def test_pond_scene_motion_vetoes_flick_learning_without_moving_the_target(self) -> None:
        target = _shadow(850, 400)
        start = CastReticle("miss", 640, 400, 0.9, 0.45, 8, 60)
        hit = CastReticle("hit", 835, 400, 0.95, 0.97, 0, 195)
        water = np.random.default_rng(33).integers(0, 255, self.frame.shape, dtype=np.uint8)
        for shift in (0, -24):
            tracker = CoastalAdaptiveTracker()
            tracker.begin_flick(self.world, "pond", account_profile=True)
            moved = np.roll(water, shift, axis=1)
            index = 0

            def capture():
                nonlocal index
                self.frame[:] = water if not index else moved
                index += 1
                self.frame[0, 0, 0] = index
                return self.frame

            with self.subTest(shift=shift), patch.object(self, "_capture_reused_frame", side_effect=capture):
                samples = [(start, [target]), (hit, [_shadow(850 + shift, 400)])]
                result, moves, seen = self._replay_pond_lock(target, samples, tracker=tracker, fresh=True)
                self.assertEqual((result.drop_xy, seen), ((835, 400), 4))
                self.assertEqual(sum(dx for dx, _ in moves), round(210 * 3.2 * 0.86))
                tracker.finish_flick(self.world, result)
                self.assertEqual(tracker.reticle_gain is None, bool(shift))

    def test_pond_flick_rechecks_a_borderline_hit_before_steering(self) -> None:
        target = _shadow(912, 348)
        start = CastReticle("miss", 824, 315, 0.9, 0.45, 8, 60)
        solid = CastReticle("hit", 847, 330, 0.95, 0.97, 0, 195)
        samples = [(start, [target]), (solid, [target]), (solid, [_shadow(883, 338)])]
        result, moves, seen = self._replay_pond_lock(target, samples, fresh=True)
        self.assertEqual((result.status, seen), ("hit_cast", 5))
        self.assertEqual(len(moves), 1)  # Do not nudge before the second fresh view.
        result, _, _ = self._replay_pond_lock(target, samples[:2] + [(solid, [])], fresh=True)
        self.assertEqual(result.cancel_reason, "target_lost")

    def test_pond_flick_can_confirm_a_recent_unique_fish_under_two_fresh_solid_rings(self) -> None:
        target = _shadow(850, 400)
        start = CastReticle("miss", 640, 400, 0.9, 0.45, 8, 60)
        hit = CastReticle("hit", 842, 400, 0.95, 0.97, 0, 195)
        result, moves, count = self._replay_pond_lock(target, [(start, [target]), (hit, [])], fresh=True)
        self.assertEqual((result.status, result.drop_xy, count), ("hit_cast", (842, 400), 3))
        self.assertTrue(moves and all(x > 0 and y == 0 for x, y in moves))
        self.assertTrue(result.target_live_synced)

    def test_pond_covered_ring_rejects_stale_ambiguous_or_filtered_evidence(self) -> None:
        from dataclasses import replace

        target = _shadow(850, 400)
        gold = _shadow(850, 400, gold=True)
        start = CastReticle("miss", 640, 400, 0.9, 0.45, 8, 60)
        hit = CastReticle("hit", 842, 400, 0.95, 0.97, 0, 195)
        for scene, first, second, last, options in (
            ("never synced", [], [], hit, {}),
            ("no freshness", [target], [], hit, {"fresh": False}),
            ("slow", [target], [], hit, {"latency": 0.22}),
            ("gold only", [gold], [], hit, {"quality": "gold_only"}),
            ("moved", [target], [_shadow(918, 400)], hit, {}),
            ("other grade", [target], [gold], hit, {}),
            ("two choices", [target, _shadow(875, 400)], [], hit, {}),
            ("weak highlight", [target], [], replace(hit, coverage=0.52), {}),
            ("drift", [target], [], replace(hit, cx=868), {}),
            ("off-center", [target], [], replace(hit, cx=810), {}),
        ):
            with self.subTest(scene=scene):
                result, _, _ = self._replay_pond_lock(
                    gold if first == [gold] else target, [(start, first), (hit, second), (last, [])],
                    **({"fresh": True} | options),
                )
                self.assertEqual(result.status, "cancelled")

    def test_covered_ring_must_see_neighbours_even_inside_the_dashed_halo(self) -> None:
        target = _shadow(850, 400)
        start = CastReticle("miss", 790, 400, 0.9, 0.45, 8, 60)
        dash = CastReticle("miss", 823, 400, 0.9, 0.45, 8, 60)
        hit = CastReticle("hit", 842, 400, 0.95, 0.97, 0, 195)
        for neighbour in (_shadow(810, 400), _shadow(895, 400, gold=True)):
            with self.subTest(neighbour=neighbour):
                result, _, _ = self._replay_pond_lock(
                    target, [(start, [target]), (dash, [target, neighbour]), (hit, [])], fresh=True,
                )
                self.assertEqual(result.cancel_reason, "target_lost")

    def test_off_target_solid_cannot_steer_toward_a_lost_fish(self) -> None:
        target = _shadow(850, 400)
        start = CastReticle("miss", 480, 400, 0.9, 0.45, 8, 60)
        wrong = CastReticle("hit", 670, 400, 0.95, 0.97, 0, 195)
        dash = CastReticle("miss", 680, 400, 0.9, 0.45, 8, 60)
        result, moves, _ = self._replay_pond_lock(target, [(start, [target]), (wrong, []), (dash, [])], fresh=True)
        self.assertEqual(result.cancel_reason, "target_lost")
        self.assertEqual(moves[-1], (0, 240))
        self.assertEqual(sum(dx for dx, _ in moves), round((850 - 480) * 3.2 * 0.86))

    def test_partial_range_clamp_takes_priority_over_a_short_flick_budget(self) -> None:
        fish = _shadow(850, 400)
        xs = [480, 585, *range(585, 776, 10), 780, 785, 790]
        samples = [(CastReticle("miss", x, 400, 0.9, 0.45, 8, 60), [fish]) for x in xs]
        for budget in (None, 3.4):
            with self.subTest(budget=budget):
                result, _, _ = self._replay_pond_lock(fish, samples, fresh=True, latency=0.09, soft_timeout_s=budget)
                self.assertEqual(result.cancel_reason, "out_of_range")

    def test_pond_late_relock_is_limited_even_with_high_gain(self) -> None:
        target = _shadow(855, 405)
        tracker = CoastalAdaptiveTracker()
        for _ in range(2):
            tracker.record_reticle_gain(6, 6)
        start = CastReticle("miss", 500, 230, 0.9, 0.45, 8, 60)
        hit = CastReticle("hit", 855, 405, 0.95, 0.97, 0, 195)
        result, moves, _ = self._replay_pond_lock(
            target, [(start, []), (start, [target]), (hit, [target])], tracker=tracker,
        )
        self.assertEqual(result.status, "hit_cast")
        self.assertEqual(len(moves), 1)
        dx, dy = moves[0]
        self.assertTrue(0 < dx <= 320 and 0 < dy <= 210)
        self.assertAlmostEqual(dy, dx * (405 - 230) / (855 - 500), delta=1)

    def test_pond_soft_budget_yields_to_slow_frames_and_live_lock_but_not_hard_timeout(self) -> None:
        fish = _shadow(850, 400)
        start = CastReticle("miss", 640, 400, 0.9, 0.45, 8, 60)
        hit = CastReticle("hit", 850, 400, 0.95, 0.97, 0, 195)
        samples = [(start, [fish]), (hit, [fish])]
        for latency, hard, expected in [(0, 1.0, "hit_cast"), (0.21, 1.5, "hit_cast"), (0.21, 0.35, "cancelled")]:
            with self.subTest(latency=latency, hard=hard):
                result, _, _ = self._replay_pond_lock(
                    fish, samples, latency=latency, soft_timeout_s=0.09, timeout_s=hard,
                )
                self.assertEqual(result.status, expected)
        moved = CastReticle("miss", 705, 400, 0.9, 0.45, 8, 60)
        result, _, count = self._replay_pond_lock(fish, [(start, [fish]), (moved, [fish])], soft_timeout_s=0.09)
        self.assertEqual(result.cancel_reason, "timeout")
        self.assertLess(count, 10)
        # A still ring over changing ground needs the full response window for range classification.
        result, _, _ = self._replay_pond_lock(fish, [(start, [fish])], fresh=True, soft_timeout_s=0.2)
        self.assertEqual(result.cancel_reason, "out_of_range")

    def test_pond_camera_change_allows_one_local_recheck_but_not_a_neighbour(self) -> None:
        near = _shadow(758, 453)
        start = CastReticle("miss", 665, 402, 0.9, 0.45, 8, 60)
        solid = CastReticle("hit", 743, 436, 0.95, 0.97, 0, 195)
        for scene, hits in (("local", [near]), ("empty", []), ("ambiguous", [near, _shadow(748, 414)]),
                            ("other", [_shadow(890, 441)]), ("wrong grade", [_shadow(758, 453, gold=True)])):
            samples = [(start, [])] * 3 + [(solid, hits)]
            with self.subTest(scene=scene):
                result, moves, seen = self._replay_pond_lock(near, samples, fresh=True, latency=0.04)
                if scene == "local":
                    self.assertEqual((result.drop_xy, moves, seen), ((743, 436), [], 6))
                else:
                    self.assertEqual((result.cancel_reason, moves), ("target_lost", [(0, 240)]))
                    self.assertLessEqual(seen, 4)

    def test_pond_near_snap_waits_for_local_fish_instead_of_sweeping_across_player(self) -> None:
        initial = _shadow(694, 387)
        start = CastReticle("miss", 759, 300, 0.9, 0.45, 8, 60)
        hit = CastReticle("hit", 750, 290, 0.95, 0.97, 0, 195)
        for neighbour in (_shadow(264, 296), _shadow(608, 374), _shadow(980, 370)):
            samples = [(start, []), (start, [neighbour])]
            with self.subTest(neighbour=neighbour.cx):
                result, moves, _ = self._replay_pond_lock(initial, samples)
                self.assertEqual(result.cancel_reason, "target_lost")
                self.assertEqual(moves, [(0, 240)])  # Only the safe cancel pull.
                result, moves, _ = self._replay_pond_lock(initial, samples + [(hit, [_shadow(750, 290)])])
                self.assertEqual(result.drop_xy, (750, 290))
                self.assertFalse(moves)

        # A genuine zoom from a distant corner still needs the wide reacquisition.
        result, _, _ = self._replay_pond_lock(_shadow(1043, 522), [(start, []), (hit, [_shadow(750, 290)])])
        self.assertEqual(result.status, "hit_cast")

    def test_near_center_fish_cannot_relock_onto_the_opposite_bank(self) -> None:
        for side in (1, -1):
            near = _shadow(640 + side * 39, 375)
            other = _shadow(640 - side * 160, 375)
            hit = CastReticle("hit", int(other.cx), 375, 0.95, 0.97, 0, 195)
            with self.subTest(side=side):
                result, moves, _ = self._replay_pond_lock(near, [(hit, [other])])
                self.assertEqual((result.cancel_reason, moves), ("target_lost", [(0, 240)]))

    def test_pond_gold_rim_occlusion_requires_a_unique_live_body_under_the_ring(self) -> None:
        initial, gold = _shadow(769, 306, gold=True), _shadow(735, 299, gold=True)
        start = CastReticle("miss", 872, 355, 0.9, 0.45, 8, 60)
        hit = CastReticle("hit", 745, 322, 0.95, 0.97, 0, 195)
        body = _shadow(735, 299)
        result, _, count = self._replay_pond_lock(initial, [(start, [gold]), (hit, [body])])
        self.assertEqual(result.status, "hit_cast")
        self.assertEqual(count, 4)  # Three live, centered confirmations after the flick.
        for quality, first, visible in (
            ("gold_only", [gold], [body]), ("all", [body], [body]), ("all", [gold], []),
            ("all", [gold], [_shadow(768, 300)]), ("all", [gold], [body, _shadow(743, 301)]),
            ("all", [gold], [body, _shadow(775, 317, gold=True)]),
        ):
            with self.subTest(quality=quality, first=first, visible=visible):
                result, _, _ = self._replay_pond_lock(initial, [(start, first), (hit, visible)], quality=quality)
                self.assertEqual(result.cancel_reason, "target_lost")

    def test_pond_rim_occlusion_uses_last_gold_fix_not_a_chain_of_neighbours(self) -> None:
        gold = _shadow(735, 299, gold=True)
        start = CastReticle("miss", 872, 355, 0.9, 0.45, 8, 60)
        hit = CastReticle("hit", 745, 322, 0.95, 0.97, 0, 195)
        drifting = [(hit, [_shadow(x, 299)]) for x in (750, 765, 780)]
        result, _, _ = self._replay_pond_lock(gold, [(start, [gold]), *drifting])
        self.assertEqual(result.cancel_reason, "target_lost")

    def test_pond_rim_occlusion_ignores_gold_outside_tracking_range(self) -> None:
        gold = _shadow(735, 299, gold=True)
        start = CastReticle("miss", 872, 355, 0.9, 0.45, 8, 60)
        hit = CastReticle("hit", 745, 322, 0.95, 0.97, 0, 195)
        fish = [_shadow(735, 299), _shadow(1010, 450, gold=True)]
        result, _, _ = self._replay_pond_lock(gold, [(start, [gold]), (hit, fish)])
        self.assertEqual(result.status, "hit_cast")
        self.assertTrue(result.target_is_gold)

    def test_pond_slow_centered_flash_requires_new_votes_after_occlusion(self) -> None:
        fish = _shadow(735, 299)
        hit = CastReticle("hit", 745, 322, 0.95, 0.97, 0, 195)
        samples = [(hit, [fish]), (hit, []), (hit, [])]
        result, moves, count = self._replay_pond_lock(fish, samples + [(hit, [fish])], latency=0.20)
        self.assertEqual((result.status, moves, count), ("hit_cast", [], 6))
        result, _, count = self._replay_pond_lock(fish, samples, latency=0.20)
        self.assertEqual(result.cancel_reason, "target_lost")
        self.assertLessEqual(count, 5)

    def test_pond_flick_from_red_rechecks_local_templates_before_declaring_ring_missing(self) -> None:
        target = _shadow(831, 398)
        red = CastReticle("red", 908, 557, 0.95, 0.6, 0, 150)
        hit = CastReticle("hit", 831, 398, 0.95, 0.97, 0, 195)
        hints = []

        def ring(*args, hint_xy=None):
            hints.append(hint_xy)
            if len(hints) == 1 or (move.called and move.call_args.args[1:3] == (0, 240)):
                return red
            # A coarse full-frame search missed it. A local full-scale search can see it.
            return hit if hint_xy == (831, 398) else None

        with (
            _patrol_clock(self.world) as clock,
            patch.object(self.world, "sleep", side_effect=clock.sleep),
            patch.object(self.world, "capture", side_effect=self.frame.copy),
            patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
            patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
            patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=ring),
        ):
            result = aim_and_cast_reticle(
                self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(), initial_target=_shadow(891, 446),
                fish_detector=lambda _: [target], cancel_direction="down", direct_first_move=True,
                verify_fish_before_release=True, unhide_upward_on_miss=True, approach_tuning=ilf._INLAND_AIM_TUNING,
            )
        self.assertEqual(result.status, "hit_cast")
        self.assertEqual(hints, [None, (831, 398), (831, 398), (831, 398)])

    def test_pond_flick_rejects_solid_ring_in_front_of_player_for_side_fish(self) -> None:
        target = _shadow(850, 400)
        front = CastReticle("hit", 640, 310, 0.95, 0.97, 0, 195)
        start = CastReticle("miss", 640, 310, 0.9, 0.4, 8, 50)
        red = CastReticle("red", 640, 440, 0.9, 0.4, 8, 50)
        for first in (front, start):
            rings = iter([first])

            def ring(*_a, **_kw):
                if move.called and move.call_args.args[1] == 0 and move.call_args.args[2] > 0:
                    return red
                return next(rings, front)

            with (
                self.subTest(first=first), _patrol_clock(self.world) as clock,
                patch.object(self.world, "sleep", side_effect=clock.sleep),
                patch.object(self.world, "capture", return_value=self.frame),
                patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
                patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=ring),
            ):
                result = aim_and_cast_reticle(
                    self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(),
                    initial_target=target, fish_detector=lambda _: [target], ocean_side="right",
                    direct_first_move=True, verify_fish_before_release=True, approach_tuning=ilf._INLAND_AIM_TUNING,
                )
                self.assertEqual(result.status, "cancelled")
                self.assertEqual(result.red_xy, (640, 440))

    def test_pond_aim_recovers_two_missing_scans_but_never_casts_at_an_empty_ring(self) -> None:
        target = _shadow(850, 400)
        for direct in (False, True):
            for returns in (False, True):
                scans = iter([[], []])
                hit = CastReticle("hit", 850 if returns else 640, 400 if returns else 310, 0.95, 0.97, 0, 195)
                red = CastReticle("red", 640, 440, 0.9, 0.4, 8, 50)

                def ring(*_args, **_kw):
                    return red if move.called and move.call_args.args[2] > 0 else hit

                with (
                    self.subTest(direct=direct, returns=returns), _patrol_clock(self.world) as clock,
                    patch.object(self.world, "sleep", side_effect=clock.sleep),
                    patch.object(self.world, "capture", side_effect=self.frame.copy),
                    patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                    patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
                    patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=ring),
                ):
                    result = aim_and_cast_reticle(
                        self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(), initial_target=target,
                        fish_detector=lambda _: next(scans, [target] if returns else []), cancel_direction="down",
                        direct_first_move=direct, verify_fish_before_release=True, approach_tuning=ilf._INLAND_AIM_TUNING,
                    )
                    self.assertEqual(result.status, "hit_cast" if returns else "cancelled")
                    if returns:
                        self.assertEqual(result.drop_xy, (850, 400))

    def test_slow_aim_tracks_a_swimming_fish_beside_a_dashed_ring_not_its_glow(self) -> None:
        for direct in (False, True):
            for glow_only in (False, True):
                moves = []
                rings = []

                def ring(*_args, **_kw):
                    if moves and moves[-1][1] > 120:
                        return CastReticle("red", 640, 440, 0.9, 0.4, 8, 50)
                    i = len(rings)
                    if i < 5 or glow_only:
                        ret = CastReticle("miss", 830 + 15 * i, 400, 0.92, 0.48, 8, 50)
                    else:
                        ret = CastReticle("hit", 925, 400, 0.95, 0.97, 0, 195)
                    rings.append(ret)
                    return ret

                def fish(_img):
                    clock.sleep(0.085)
                    if glow_only and len(rings) > 1:
                        return [_shadow(rings[-1].cx, 400)]
                    return [_shadow(min(925, 850 + 15 * (len(rings) - 1)), 400)]

                with (
                    self.subTest(direct=direct, glow_only=glow_only), _patrol_clock(self.world) as clock,
                    patch.object(self.world, "sleep", side_effect=clock.sleep),
                    patch.object(self.world, "capture", side_effect=self.frame.copy),
                    patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                    patch("maapetit.agent.navigation.controller.relative_camera",
                          side_effect=lambda _, dx, dy, **kw: moves.append((dx, dy)) or True),
                    patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=ring),
                ):
                    result = aim_and_cast_reticle(
                        self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(),
                        initial_target=_shadow(850, 400), fish_detector=fish, cancel_direction="down",
                        direct_first_move=direct, verify_fish_before_release=True, predictive_lead=direct,
                        approach_tuning=ilf._INLAND_AIM_TUNING,
                    )
                    if glow_only:
                        self.assertEqual(result.cancel_reason, "target_lost")
                    else:
                        self.assertEqual(result.status, "hit_cast")
                        self.assertEqual(result.drop_xy, (925, 400))
                        self.assertTrue(all(0 < dx < 120 and dy == 0 for dx, dy in moves), moves)

    def test_pond_lock_requires_consecutive_matches_of_similar_size(self) -> None:
        from dataclasses import replace

        fish = _shadow(850, 400)
        large = replace(fish, area_px=3500, box=(810, 360, 80, 80))
        hit = CastReticle("hit", 850, 400, 0.95, 0.97, 0, 195)
        red = CastReticle("red", 640, 440, 0.9, 0.4, 8, 50)
        for direct in (False, True):
            for scene in ("changed", "missing", "flicker", "neighbour"):
                neighbour = _shadow(915, 400)
                single = [] if scene == "missing" else [neighbour] if scene == "neighbour" else [large]
                scans = iter([[fish], single])
                reads = []

                def detect(_frame):
                    clock.sleep(0.1)
                    reads.append(1)
                    if scene == "neighbour":
                        return next(scans, [fish, neighbour])
                    return next(scans, [large] if scene == "changed" else [fish])

                with (
                    self.subTest(direct=direct, scene=scene), _patrol_clock(self.world) as clock,
                    patch.object(self.world, "sleep", side_effect=clock.sleep),
                    patch.object(self.world, "capture", side_effect=self.frame.copy),
                    patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                    patch("maapetit.agent.navigation.controller.relative_camera", return_value=True) as move,
                    patch("maapetit.agent.coastal_vision.detect_runtime_reticle",
                          side_effect=lambda *_a, **_kw: red if move.called else hit),
                ):
                    result = aim_and_cast_reticle(
                        self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(), initial_target=fish,
                        fish_detector=detect, cancel_direction="down", direct_first_move=direct,
                        verify_fish_before_release=True, approach_tuning=ilf._INLAND_AIM_TUNING,
                    )
                    if scene == "changed":
                        self.assertEqual(result.cancel_reason, "target_lost")
                    else:
                        self.assertEqual(result.status, "hit_cast")
                        self.assertEqual(len(reads), 5 if direct else 4)

    def test_pond_flick_holds_through_motion_but_rechecks_a_real_last_frame_slip(self) -> None:
        for moving, latency in ((False, 0.0), (False, 0.14), (True, 0.0)):
            scans = iter([850, 860, 870] if moving else [850, 850, 915])
            final_x = 885 if moving else 915
            moves = []

            def steer(_controller, dx, dy, **_kw):
                moves.append((dx, dy))
                return True

            def ring(*_args, **_kw):
                return CastReticle("hit", final_x if moves else 850, 400, 0.95, 0.97, 0, 195)

            with (
                self.subTest(moving=moving, latency=latency), _patrol_clock(self.world) as clock,
                patch.object(self.world, "sleep", side_effect=clock.sleep),
                patch.object(self.world, "capture", return_value=self.frame) as capture,
                patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                patch("maapetit.agent.navigation.controller.relative_camera", side_effect=steer),
                patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=ring),
            ):
                result = aim_and_cast_reticle(
                    self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(),
                    initial_target=_shadow(850, 400),
                    fish_detector=lambda _: clock.sleep(latency) or [_shadow(next(scans, final_x), 400)],
                    direct_first_move=True, verify_fish_before_release=True, predictive_lead=True,
                    approach_tuning=ilf._INLAND_AIM_TUNING, initial_evidence_frame=self.frame,
                )
                self.assertEqual(result.status, "hit_cast")
                if moving:
                    # The moving fish remains inside the solid ring.
                    self.assertEqual(result.drop_xy, (850, 400))
                    self.assertEqual(capture.call_count, 3)
                    self.assertFalse(moves)
                else:
                    self.assertEqual(result.drop_xy, (final_x, 400))
                    self.assertGreaterEqual(capture.call_count, 6)
                    self.assertGreater(moves[0][0], 0)

    def test_pond_flick_waits_for_live_target_and_keeps_shared_defaults(self) -> None:
        target = _shadow(800, 400)
        for pond, direct, missing, expected in [
            (False, True, False, [374, 375]), (False, True, True, [320]),
            # Missing the first live fish consumes the long flick, not the chance to correct.
            (True, True, True, [320]), (True, False, False, [420]),
        ]:
            moves = []
            scans = iter([[], [target]] if missing else [[target]])
            start = CastReticle("miss", 500, 400, 0.9, 0.4, 8, 50)
            hit = CastReticle("hit", 800, 400, 0.95, 0.97, 0, 195)
            rings = iter([start] * (2 if pond and direct and missing else 1))
            def move(_ctrl, dx, dy, **kw):
                self.assertFalse(kw["humanize"])
                moves.append((dx, dy))
                return True
            with (
                patch.object(self.world, "capture", return_value=self.frame),
                patch("maapetit.agent.navigation.controller.relative_camera", side_effect=move),
                patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=lambda *_a, **_kw: next(rings, hit)),
                patch("maapetit.agent.fishing_vision.set_left_hold"),
            ):
                res = aim_and_cast_reticle(
                    self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(), initial_target=target,
                    fish_detector=lambda _: next(scans, [target]), ocean_side="right", direct_first_move=direct,
                    predictive_lead=False, verify_fish_before_release=True,
                    **({"approach_tuning": ilf._INLAND_AIM_TUNING} if pond else {}),
                )
            self.assertEqual(res.status, "hit_cast")
            self.assertEqual(moves, [(dx, 0) for dx in expected])


def _paint_rod_status(world, idle):
    # The tile simulator does not render a fishing HUD. Keep its pixels consistent with the
    # simulated rod predicate, including when an input succeeds without character movement.
    capture = world.capture

    def render():
        frame = capture()
        frame[-1, 0, 0] = int(idle(frame))
        return frame

    return patch.object(world, "capture", side_effect=render)


@contextlib.contextmanager
def _patrol_clock(world: _VirtualTileWorld):
    now = 0.0

    def advance(seconds, **_kw):
        nonlocal now
        now += seconds

    clock = SimpleNamespace(perf_counter=lambda: now, sleep=advance)
    with (
        patch.object(ilf, "wall_time", clock),
        patch.object(ilf.task_time, "monotonic", side_effect=clock.perf_counter),
        patch.object(world, "wait", side_effect=advance),
    ):
        yield clock


class InlandLakeFishingLoopTests(unittest.TestCase):
    def test_eat_releases_walk_and_ignores_lingering_zero_only_briefly(self) -> None:
        from ._fishing_fakes import FakeForegroundInput, FakeRuntime, make_blank_frame

        frame = make_blank_frame()
        patrol = ilf._ContinuousLinePatrol()
        patrol.walking = True
        counters = ilf._SessionCounters()
        runtime = FakeRuntime()
        adapter = FakeForegroundInput()
        with (
            patch.object(ilf, "ensure_stamina", return_value=StaminaReady(frame, released=True)) as check,
            patch.object(ilf, "task_time") as clock,
        ):
            for now, calls in ((1.0, 1), (2.0, 1), (6.1, 2)):
                clock.monotonic.return_value = now
                status, _ = ilf._guard_patrol_frame(
                    runtime, adapter, patrol, frame, f_vision=_DummyFishingVision(), fd_vision=_DummyFoodVision(),
                    detector=_DummyDialogueDetector(), net_guard=_DummyNetworkGuard(), counters=counters,
                    skip_zones=[], auto_eat=True,
                )
                self.assertEqual(status, "ok")
                self.assertFalse(patrol.walking)
                self.assertEqual(check.call_count, calls)
        self.assertEqual(counters.eats, 0)

    def _run_world(
        self,
        world: _VirtualTileWorld,
        *,
        params: dict[str, object],
        fish_detector_fn,
        aim_side_effect,
        reel_side_effect=None,
        inland_segmenter=None,
        fishing_vision=None,
        stats_tracker=None,
    ):
        world.generation = 0

        def _rot_cam(_ctrl, dx: int, dy: int = 0, **_kw):
            del dy
            if dx != 0:
                world.camera_yaw_deg += float(dx) / 17.2
            return True

        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = FishingSessionTracker("inland_lake", record_harvest=True, root=Path(tmpdir), min_flush_interval_s=999.0)
            stack = contextlib.ExitStack()
            with stack:
                stack.enter_context(patch("maapetit.agent.navigation.controller.relative_camera", side_effect=_rot_cam))
                stack.enter_context(patch("maapetit.agent.action.inland_lake_fishing.relative_camera", side_effect=_rot_cam))
                stack.enter_context(patch("maapetit.agent.action.inland_lake_fishing.ensure_fishing_rod_equipped", return_value=True))
                stack.enter_context(patch("maapetit.agent.action.inland_lake_fishing.aim_and_cast_reticle", side_effect=aim_side_effect))
                if reel_side_effect is not None:
                    stack.enter_context(
                        patch("maapetit.agent.action.inland_lake_fishing.finish_cast_and_reel", side_effect=reel_side_effect)
                    )
                return run_inland_lake_fishing(
                    world,
                    world,
                    dict(params),
                    fishing_vision=_DummyFishingVision() if fishing_vision is None else fishing_vision,
                    coastal_vision=_DummyCoastalVision(),
                    food_vision=_DummyFoodVision(),
                    dialogue_detector=_DummyDialogueDetector(),
                    network_guard=_DummyNetworkGuard(),
                    fish_detector_fn=fish_detector_fn,
                    inland_segmenter=inland_segmenter,
                    stats_tracker=stats_tracker or tracker,
                )

    def test_mutating_capture_buffer_refreshes_both_water_and_fish(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-7, 1)}, route_style="line", axe_equipped=True)
        frame = np.full((720, 1280, 3), (110, 135, 75), np.uint8)
        seg = _right_bank(755)
        seg.white_line_mask[:, 632:649] = 255
        route = InlandSegResult(seg.white_line_mask, seg.water_mask, 720 * 17, seg.water_px)
        masks, scans = [], []

        def capture():
            frame[313, 871, 1] += 1
            return frame

        def segment(img, **kwargs):
            masks.append(int(img[313, 871, 1]))
            return route

        def detect(img):
            scans.append(int(img[313, 871, 1]))
            return [_shadow(860 + len(scans), 400)]

        def aim(*args, **kwargs):
            xs = [kwargs["fish_detector"](world.capture())[0].cx for _ in range(3)]
            self.assertEqual(xs, [863, 864, 865])
            self.assertEqual(masks[-5:], scans)
            return AimResult("hit_cast", frame, drop_xy=(865, 400))

        with _patrol_clock(world), patch.object(world, "capture", side_effect=capture):
            result = self._run_world(
                world, params={"max_grid_steps": 1, "max_catches": 1}, fish_detector_fn=detect,
                inland_segmenter=SimpleNamespace(backend="test", segment=segment),
                aim_side_effect=aim, reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
            )
        self.assertEqual(result.catches, 1)

    def test_pond_weak_water_shadow_only_continues_an_existing_target(self) -> None:
        import threading
        from maapetit.agent import inland_fishing_vision as vision

        for phase in ("confirm", "shore", "aim", "camera", "unrelated", "wrong size", "weak only"):
            world = _VirtualTileWorld({(0, y): "path" for y in range(-7, 1)}, route_style="line", axe_equipped=True)
            frame = np.full((720, 1280, 3), (135, 140, 65), np.uint8)
            at_shore = phase == "shore"
            x = 960 if at_shore else 864
            strong_frames = {"weak only": 0, "shore": 2, "aim": 2, "camera": 3}.get(phase, 1)
            live_x = 900 if at_shore else 944 if phase == "camera" else x
            workers = []
            attempts = []

            def infer(*_args):
                workers.append(threading.current_thread())
                calls = len(workers)
                weak = calls > strong_frames
                cx = live_x if calls > 2 else x
                if phase == "unrelated" and weak:
                    cx += 80
                width = 60 if phase == "wrong size" and weak else 24
                output = np.zeros((1, 10, 6), np.float32)
                output[0, 0] = (cx / 2, 212, width, 16, 0.27 if weak else 0.80, 0.03)
                return output

            def segment(*_args, **_kwargs):
                seg = _right_bank(720 if world.stand_lateral else 755)
                seg.white_line_mask[:, 632:649] = 255
                return InlandSegResult(seg.white_line_mask, seg.water_mask, 720 * 17, seg.water_px)

            def aim(*args, **kw):
                attempts.append(kw["initial_target"].cx)
                hit = CastReticle("hit", live_x, 400, 0.95, 0.97, 0, 195)

                def live_frame():
                    shot = frame.copy()
                    shot[0, 0, 0] = len(workers)  # Model observations belong to distinct game frames.
                    return shot

                with (
                    patch.object(world, "capture", side_effect=live_frame),
                    patch.object(world, "sleep", side_effect=clock.sleep),
                    patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                    patch("maapetit.agent.coastal_vision.detect_runtime_reticle", return_value=hit),
                ):
                    result = aim_and_cast_reticle(*args, **kw)
                self.assertEqual(result.status, "hit_cast")
                self.assertEqual(result.drop_xy, (live_x, 400))
                return result

            with (
                self.subTest(phase=phase), _patrol_clock(world) as clock,
                patch.object(ilf.PondInference, "_can_overlap", return_value=True),
                patch.object(world, "capture", side_effect=frame.copy),
                patch.object(ilf, "_measure_ground_shift_px", return_value=(-60, 0)),
                patch("maapetit.agent.coastal_ai._load_onnx_net", return_value=object()),
                patch("maapetit.agent.coastal_ai._infer_net", side_effect=infer),
                patch.object(ilf, "get_fish_detector", return_value=FishDetectorAI()) as get,
                patch("maapetit.agent.coastal_ai._RETICLE_CLASSIFIERS", {}),
                patch.object(vision, "get_fish_detector", return_value=get.return_value),
            ):
                result = self._run_world(
                    world, params={"max_catches": 1, "max_grid_steps": 1}, fish_detector_fn=None,
                    inland_segmenter=SimpleNamespace(backend="test", segment=segment),
                    aim_side_effect=aim, reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
                )
                expected = phase in ("confirm", "shore", "aim", "camera")
                self.assertEqual(result.catches, int(expected))
                self.assertEqual(attempts, [900 if at_shore else x] if expected else [])
                self.assertEqual(world.stand_lateral.count(ord("D")), int(at_shore))
                if at_shore:
                    self.assertEqual(len(workers), 5)  # Patrol, stop, bank, two live locks.
                    self.assertNotIn(threading.current_thread(), workers)

    def test_pond_parallel_school_one_prediction_per_frame_and_active_catch_rate(self) -> None:
        from maapetit.agent import inland_fishing_vision as vision

        world = _VirtualTileWorld({(0, y): "path" for y in range(-7, 1)}, route_style="line",
                                  start_xy=(0.0, 0.0), axe_equipped=True)
        seg = _right_bank(755)
        seg.white_line_mask[:, 632:649] = 255
        seg = InlandSegResult(seg.white_line_mask, seg.water_mask, int(np.count_nonzero(seg.white_line_mask)), seg.water_px)
        frame = np.full((720, 1280, 3), (135, 140, 65), np.uint8)
        output = np.zeros((1, 10, 6), np.float32)
        output[0, 0] = (438, 215, 28, 15, 0.83, 0.02)

        def reel(*args, **kwargs):
            clock.sleep(60)
            return CastCaught(name="test")

        with (
            _patrol_clock(world) as clock,
            patch.object(ilf, "active_clock", return_value=clock.perf_counter),
            patch.object(world, "capture", side_effect=frame.copy),
            patch.object(ilf.PondInference, "_can_overlap", return_value=True),
            patch("maapetit.agent.coastal_ai._load_onnx_net", return_value=object()),
            patch("maapetit.agent.coastal_ai._infer_net", return_value=output) as infer,
            patch.object(ilf, "get_fish_detector", return_value=FishDetectorAI()) as get,
            patch("maapetit.agent.coastal_ai._RETICLE_CLASSIFIERS", {}),
            patch.object(vision, "get_fish_detector", return_value=get.return_value),
            patch.object(get.return_value, "predict", wraps=get.return_value.predict) as predict,
        ):
            result = self._run_world(
                world, params={"max_catches": 3, "max_grid_steps": 1}, fish_detector_fn=None,
                inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: seg),
                aim_side_effect=lambda *_a, **kw: AimResult("hit_cast", frame, drop_xy=(876, 406)),
                reel_side_effect=reel,
            )
            seen = [call.args[0] for call in predict.call_args_list]
        self.assertEqual(result.catches, 3)
        self.assertEqual(infer.call_count, 6)  # Patrol + confirmation, then two frames per new target.
        self.assertEqual(len({id(img) for img in seen}), 6)
        self.assertTrue(any("60.0 条/小时" in line for line in world.logs))
        self.assertFalse(world._active_key_codes)

    def test_pond_profile_preserves_patrol_inputs_and_capture_counts(self) -> None:
        def replay(scene: str, enabled: bool):
            world = _VirtualTileWorld({(0, y): "path" for y in range(-7, 1)}, route_style="line",
                                      start_xy=(0.0, 0.0), axe_equipped=True)
            target = _shadow(945 if scene in ("shore", "lost") else 875, 405)
            attempts = []
            scans = 0
            wait = world.wait

            def move(seconds, **kw):
                clock.sleep(seconds)
                wait(seconds, **kw)

            def detect(_frame):
                nonlocal scans
                scans += 1
                self.assertLessEqual(scans, 12)
                if attempts or (scene == "unconfirmed" and scans > 1) or (scene == "lost" and scans > 2):
                    return []
                return [target if scans <= 2 else _shadow(905, 405)]

            def aim(*_args, **kw):
                attempts.append(kw["initial_target"].cx)
                clock.sleep(0.25)
                if scene == "cancel":
                    return AimResult("cancelled", world.capture(), cancel_reason="no_reticle")
                return AimResult("hit_cast", world.capture(), drop_xy=(875, 405))

            def segment(_frame, **kw):
                return _right_bank(710 if scans >= 2 else 755)

            with (
                tempfile.TemporaryDirectory() as root,
                patch("maapetit.paths.app_root", return_value=Path(root)),
                patch.dict(os.environ, PI_MAAPETIT_DEV_MODE="1" if enabled else "0"),
                _patrol_clock(world) as clock,
                patch("maapetit.agent.task_control.active_clock", return_value=clock.perf_counter),
                patch.object(world, "sleep", side_effect=clock.sleep),
                patch.object(world, "capture", wraps=world.capture) as capture,
                patch.object(ilf, "_measure_ground_shift_px", return_value=(-40, 0)),
                action_profile("MaaPetit_InlandLakeFishing") as profile,
            ):
                world.wait.side_effect = move
                result = self._run_world(
                    world, params={"max_catches": 1, "max_grid_steps": 1, "enable_sprint": False,
                                   "target_quality": "gold_only" if scene == "filtered" else "all"},
                    fish_detector_fn=detect, aim_side_effect=aim,
                    reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
                    inland_segmenter=SimpleNamespace(backend="test", segment=segment),
                )
                snapshot = profile.snapshot()
                self.assertGreater(snapshot["stages"]["pond.capture"]["count"], 0)
                self.assertGreater(snapshot["stages"]["pond.guard"]["count"], 0)
                metrics = snapshot["counters"]
            self.assertIsNone(stop_budget())
            self.assertFalse(world._active_key_codes)
            return (capture.call_count, scans, attempts, world.key_holds, result), metrics

        # Include the startup popup check, before the line scan and the patrol itself.
        for scene, captures, scans, event in (
            ("direct", 6, 2, "direct_ready"), ("shore", 9, 3, "shore_pulses"),
            ("lost", 10, 6, "shore_lost"), ("cancel", 9, 6, "aim_cancels"),
            ("unconfirmed", 8, 5, "unconfirmed"), ("filtered", 4, 2, "reject_quality"),
        ):
            with self.subTest(scene=scene):
                original, off = replay(scene, False)
                observed, on = replay(scene, True)
                self.assertEqual(original[:2], (captures, scans))
                self.assertEqual(observed, original)
                self.assertFalse(any(key.startswith("pond.") for key in off))
                self.assertEqual(on["pond.detect_calls"], scans)
                self.assertEqual(on[f"pond.{event}"], 2 if scene == "filtered" else 1)
                self.assertEqual(on["pond.aim_ms"], 250 * len(original[2]))
                self.assertEqual(on.get("pond.return_pulses", 0), int(scene in ("shore", "lost")))

    def test_pond_profile_releases_inputs_and_budget_on_detection_error(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-7, 1)}, route_style="line")

        def detect(_frame):
            if world.forward_yaws:
                raise ilf.NavigationError("capture interrupted")
            return []

        with patch.dict(os.environ, PI_MAAPETIT_DEV_MODE="1"):
            result = self._run_world(world, params={"max_grid_steps": 2}, fish_detector_fn=detect,
                                     aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"))
        self.assertEqual(result.stop_reason, "navigation_error")
        self.assertFalse(world._active_key_codes)
        self.assertIsNone(stop_budget())

    def test_late_cast_is_retracted_before_patrol_resumes(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, route_style="line")
        cast_at = None
        clicks = []

        def aim(*_args, **_kwargs):
            nonlocal cast_at
            cast_at = clock.perf_counter()
            return AimResult("hit_cast", world.capture(), drop_xy=(875, 405))

        def idle(_frame):
            # The cast becomes visible only after the normal confirmation window closes.
            return cast_at is None or clock.perf_counter() - cast_at < 2.6 or bool(clicks)

        def retract(button, seconds):
            self.assertFalse(world.forward_yaws)
            clicks.append(button)
            return True

        vision = FakeFishingVision(
            tool_tab_ready=True, rod_action_ready=True, tool_visible_fn=idle,
            rod_equipped_fn=idle, rod_active_fn=lambda frame: not idle(frame),
        )
        with (
            _patrol_clock(world) as clock,
            patch.object(world, "sleep", side_effect=clock.sleep),
            patch.object(world, "click_mouse", side_effect=retract),
            _paint_rod_status(world, idle),
        ):
            result = self._run_world(
                world, params={"max_grid_steps": 1, "approach_shore": False}, fishing_vision=vision,
                fish_detector_fn=lambda _: [_shadow(875, 405)] if cast_at is None else [], aim_side_effect=aim,
            )
        self.assertTrue(result.succeeded)
        self.assertEqual((result.casts, result.catches, result.grid_steps), (1, 0, 1))
        self.assertEqual(clicks, [0])

    def test_delayed_idle_after_two_retracts_resumes_patrol(self) -> None:
        world = _VirtualTileWorld({}, route_style="line")
        capture = world.capture

        def live_frame():
            frame = capture()
            frame[1, 1, 0] = int(clock.perf_counter() * 10)
            return frame

        with (
            _patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
            patch.object(world, "capture", side_effect=live_frame),
        ):
            def idle(_frame):
                return clock.perf_counter() >= 6.2

            vision = FakeFishingVision(
                tool_tab_ready=True, rod_action_ready=True, tool_visible_fn=idle,
                rod_equipped_fn=idle, rod_active_fn=lambda frame: not idle(frame),
            )
            status, _ = ilf._guard_patrol_frame(
                world, world, ilf._ContinuousLinePatrol(), world.capture(), f_vision=vision,
                fd_vision=_DummyFoodVision(), detector=_DummyDialogueDetector(),
                net_guard=_DummyNetworkGuard(), counters=ilf._SessionCounters(), skip_zones=[], auto_eat=False,
            )
            self.assertEqual((status, world.swings), ("continue", 2))
            self.assertTrue(idle(None))

    def test_patrol_rechecks_the_active_rod_and_bounds_recovery_clicks(self) -> None:
        for state in ("idle_rod", "tab_only", "stuck", "stopped"):
            with self.subTest(state=state):
                world = _VirtualTileWorld({}, route_style="line")
                first = world.capture()
                vision = FakeFishingVision(
                    tool_tab_ready=True, rod_action_ready=state != "tab_only",
                    rod_equipped_fn=lambda frame: state == "idle_rod" and frame is not first,
                    rod_active_fn=lambda _: True,
                )
                patrol = ilf._ContinuousLinePatrol()
                patrol.start_walk(world)

                def sleep(seconds):
                    clock.sleep(seconds)
                    world.stopped = state == "stopped"

                with (
                    _patrol_clock(world) as clock,
                    patch.object(world, "sleep", side_effect=sleep),
                    self.assertRaises(ilf.NavigationError) if state == "stuck" else contextlib.nullcontext(),
                ):
                    status, _ = ilf._guard_patrol_frame(
                        world, world, patrol, first, f_vision=vision, fd_vision=_DummyFoodVision(),
                        detector=_DummyDialogueDetector(), net_guard=_DummyNetworkGuard(),
                        counters=ilf._SessionCounters(), skip_zones=[], auto_eat=False,
                    )
                    if state != "tab_only":
                        self.assertEqual(status, "stopped" if state == "stopped" else "continue")
                self.assertEqual(world.swings, 1 if state == "stuck" else 0)  # No second click on a frozen frame.
                if state != "tab_only":
                    self.assertFalse(patrol.walking)

    def test_school_does_not_aim_at_neighbour_over_an_accidental_cast(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, route_style="line")
        attempts = []

        def idle(_frame):
            return len(attempts) != 1 or world.swings > 0

        def aim(*_args, **kw):
            attempts.append((kw["initial_target"].cx, world.swings))
            return AimResult("hit_cast", world.capture(), drop_xy=(attempts[-1][0], 405))

        vision = FakeFishingVision(
            tool_tab_ready=True, rod_action_ready=True, tool_visible_fn=idle,
            rod_equipped_fn=idle, rod_active_fn=lambda frame: not idle(frame),
        )
        with (_patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
              _paint_rod_status(world, idle)):
            result = self._run_world(
                world, params={"max_grid_steps": 1, "max_catches": 2, "approach_shore": False},
                fishing_vision=vision, fish_detector_fn=lambda _: [_shadow(875 if not attempts else 935, 405)],
                aim_side_effect=aim, reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
            )
        self.assertEqual(attempts, [(875, 0), (935, 1)])
        self.assertEqual(result.catches, 2)
        self.assertEqual(result.grid_steps, 0)

    def test_escape_without_idle_hud_does_not_recast_over_an_active_line(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, route_style="line")
        attempts = []

        def aim(*_args, **kw):
            attempts.append(kw["initial_target"])
            return AimResult("hit_cast", world.capture(), drop_xy=(875, 405))

        def idle(_frame):
            return not attempts or world.swings > 0

        vision = FakeFishingVision(
            tool_tab_ready=True, rod_action_ready=True, tool_visible_fn=idle,
            rod_equipped_fn=idle, rod_active_fn=lambda frame: not idle(frame),
        )
        with (_patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
              _paint_rod_status(world, idle)):
            result = self._run_world(
                world, params={"max_grid_steps": 1, "approach_shore": False}, fishing_vision=vision,
                fish_detector_fn=lambda _: [] if world.swings else [_shadow(875, 405)], aim_side_effect=aim,
                reel_side_effect=lambda *_a, **_kw: CastEscaped(frame=None),
            )
        self.assertEqual(result.casts, 1)
        self.assertEqual(world.swings, 1)

    def test_resume_discards_interrupted_scan_and_walks_again_on_a_fresh_line(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-10, 1)}, route_style="line")
        capture = world.capture
        resumed_frames = 0

        def capture_with_pause():
            nonlocal resumed_frames
            if world.forward_yaws and not world.generation:
                world.release()
                world.generation += 1
                clock.sleep(12.0)  # Wall time across focus loss, not walking time.
            if world.generation:
                resumed_frames += 1
                self.assertLess(resumed_frames, 12)
            return capture()

        with _patrol_clock(world) as clock, patch.object(world, "capture", side_effect=capture_with_pause):
            result = self._run_world(
                world, params={"max_grid_steps": 2, "enable_sprint": False},
                fish_detector_fn=lambda _: [], aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"),
            )
        self.assertEqual(len(world.forward_yaws), 2)
        self.assertEqual(result.grid_steps, 2)
        self.assertGreaterEqual(resumed_frames, 2)
        self.assertFalse(world._active_key_codes)

    def test_interrupted_forward_hold_is_not_credited_as_a_completed_step(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-10, 1)}, route_style="line")
        completed = []

        def wait(seconds, **_kwargs):
            if not world.generation:
                world.release()
                world.generation += 1
                return
            self.assertIn(ord("W"), world._active_key_codes)
            completed.append(seconds)
            clock.sleep(seconds)

        with _patrol_clock(world) as clock:
            world.wait.side_effect = wait
            result = self._run_world(
                world, params={"max_grid_steps": 1, "enable_sprint": False},
                fish_detector_fn=lambda _: [], aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"),
            )
        self.assertEqual(completed, [0.1, 0.1])
        self.assertEqual(result.grid_steps, 1)

    def test_slow_missing_scans_cannot_reuse_the_six_fast_step_allowance(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 4)}, route_style="line")
        clear = world.capture()
        blank = np.zeros_like(clear)
        held = []

        def scan(frame):
            if frame is blank:
                held.append(ord("W") in world._active_key_codes)
                clock.sleep(0.45)
            return []

        with (
            _patrol_clock(world) as clock,
            patch.object(world, "capture", side_effect=[clear] * 3 + [blank] * 4 + [clear] * 30),
        ):
            self._run_world(
                world, params={"max_grid_steps": 5, "enable_sprint": False},
                fish_detector_fn=scan, aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"),
            )
        # The first miss now releases W immediately. Subsequent rechecks skip fish inference.
        self.assertEqual(held, [True])
        self.assertFalse(world._active_key_codes)

    def test_persistent_side_arm_cannot_rotate_the_camera_forever(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 4)}, route_style="line")
        side = _VirtualTileWorld({(x, 0): "path" for x in range(6)}, route_style="line").capture()
        self.assertGreater(plan_white_line_contour_2d(side).bearing_deg, 58)
        frames = iter([world.capture()] * 2 + [side] * 45)

        def capture():
            self.assertLess(abs(world.camera_yaw_deg), 360.0, "unbounded turn")
            return next(frames)

        with patch.object(world, "capture", side_effect=capture):
            result = self._run_world(
                world, params={"no_catch_stop_minutes": 0, "max_grid_steps": 1},
                fish_detector_fn=lambda _: [], aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"),
            )
        self.assertFalse(result.succeeded)
        self.assertFalse(world._active_key_codes)

    def test_frozen_straight_stops_even_with_no_catch_limit_disabled(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 4)}, route_style="line")
        frozen = world.capture()
        with _patrol_clock(world) as clock, patch.object(world, "capture", side_effect=frozen.copy):
            result = self._run_world(
                world, params={"no_catch_stop_minutes": 0, "max_grid_steps": 40, "enable_sprint": False},
                fish_detector_fn=lambda _: clock.sleep(0.35) or [],
                aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"),
            )
        self.assertFalse(result.succeeded)
        self.assertLess(result.grid_steps, 40)
        self.assertFalse(world._active_key_codes)
        self.assertNotIn("已完成", world.logs[-1])

    def test_patrol_resumes_when_food_precheck_released_keys_without_eating(self) -> None:
        from maapetit.agent.fishing_shared import StaminaReady

        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
        released = False

        def check(_runtime, adapter, _food, frame, **_kw):
            nonlocal released
            if world.forward_yaws and not released:
                released = True
                adapter.release()
                return StaminaReady(frame, eats_added=0, released=True)
            return StaminaReady(frame)

        with _patrol_clock(world), patch.object(ilf, "ensure_stamina", side_effect=check):
            result = self._run_world(
                world, params={"max_grid_steps": 2, "enable_sprint": False},
                fish_detector_fn=lambda _: [], aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"),
            )
        self.assertEqual(result.eats, 0)
        self.assertEqual(len(world.forward_yaws), 2)

    def test_one_missing_frame_keeps_a_fast_scan_but_never_casts_at_a_memory(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-10, 1)}, route_style="line")
        scans = []

        def detect(_frame):
            scans.append(round(clock.perf_counter() * 1000))
            return [_shadow(840, 210)] if len(scans) == 1 else []

        with _patrol_clock(world) as clock:
            result = self._run_world(
                world, params={"max_grid_steps": 2, "approach_shore": False},
                fish_detector_fn=detect, aim_side_effect=lambda *_a, **_kw: self.fail("stale fish used"),
            )
        self.assertEqual(scans[:4], [0, 60, 120, 220])
        self.assertEqual(result.casts, 0)

    def test_active_patrol_releases_inputs_and_propagates_task_stop(self) -> None:
        from maapetit.agent.task_control import TaskStopped

        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")

        def detect(_frame):
            if world.forward_yaws:
                raise TaskStopped("user stop")
            return []

        with _patrol_clock(world), self.assertRaises(TaskStopped):
            self._run_world(
                world, params={"max_grid_steps": 2}, fish_detector_fn=detect,
                aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"),
            )
        self.assertFalse(world._active_key_codes)
        self.assertFalse(any("操作异常" in msg or "已完成" in msg for msg in world.logs))

    def test_pond_fast_patrol_backs_off_on_load_repeats_and_pause(self) -> None:
        load = SimpleNamespace(has_headroom=True)
        policy = ilf._PondPerformance(enabled=True, inference=load)
        def period(cost=0.012, repeated=False, sprint=False, tracking=False):
            return cost + policy.patrol_wait(
                cost, straight=True, sprint=sprint, tracking=tracking, repeated=repeated, gentle_bend=False,
            )
        for _ in range(3):
            self.assertAlmostEqual(period(), 0.1)
        self.assertAlmostEqual(period(), 1 / 15)
        self.assertAlmostEqual(period(sprint=True), 1 / 20)
        self.assertAlmostEqual(period(tracking=True), 1 / 30)
        self.assertAlmostEqual(period(cost=0.095), 0.110)
        self.assertAlmostEqual(period(repeated=True), 0.1)
        self.assertAlmostEqual(period(), 0.1)
        load.has_headroom = False
        self.assertEqual(policy.aim_tuning, ilf._INLAND_AIM_TUNING)
        self.assertIsNone(policy.reel_policy.bite_poll_period_s)
        self.assertAlmostEqual(period(tracking=True), 0.06)
        load.has_headroom = True
        policy.enabled = False
        self.assertEqual(policy.reel_policy, ilf._INLAND_CAST_REEL_POLICY)
        self.assertAlmostEqual(period(sprint=True), 0.08)

    def test_pond_ocr_crop_preserves_center_pixels_and_ultrawide_mapping(self) -> None:
        from ._fishing_fakes import FakeRuntime
        runtime = FakeRuntime()
        frame = np.arange(720 * 1280 * 3, dtype=np.uint8).reshape(720, 1280, 3)
        x, y, w, h = ilf.CENTER_TOAST_ROI
        hit = OCRHit(ilf.MULTIPLAYER_VITALITY_EXHAUSTED_KEYWORDS[0], (0, 0, 10, 10))
        with patch.object(runtime, "ocr", return_value=[hit]) as ocr, patch.object(runtime, "find_text") as find:
            runtime.capture_horizontal_scale = 1.0
            self.assertTrue(ilf._pond_stop_cue(runtime, frame, crop=True))
            self.assertEqual(ocr.call_args.kwargs["roi"], (0, 0, w, h))
            np.testing.assert_array_equal(ocr.call_args.kwargs["frame"], frame[y:y + h, x:x + w])
            find.assert_not_called()
            runtime.capture_horizontal_scale = 0.8
            ilf._pond_stop_cue(runtime, frame, crop=True)
            self.assertIs(find.call_args.kwargs["frame"], frame)
            self.assertEqual(find.call_args.kwargs["roi"], ilf.CENTER_TOAST_ROI)
            ocr.assert_called_once()

    def test_straight_patrol_uses_total_scan_budget_and_a_minimum_wait_on_slow_frames(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-10, 1)}, start_xy=(0.0, 0.0),
                                  axe_equipped=True, route_style="line")
        scans = []

        def detect(_):
            scans.append(round(clock.perf_counter() * 1000))
            clock.sleep(0.090 if len(scans) == 3 else 0.020)
            return [] if len(scans) == 1 else [_shadow(840, 185)]

        with _patrol_clock(world) as clock:
            result = self._run_world(
                world, params={"max_grid_steps": 2, "no_catch_stop_minutes": 0, "enable_sprint": False},
                fish_detector_fn=detect, aim_side_effect=lambda *_a, **_kw: self.fail("fish still too far ahead"),
            )
        self.assertEqual(scans[:4], [0, 100, 160, 265])
        self.assertEqual(result.grid_steps, 2)
        # The forward key stays down during inference after the first scan.
        self.assertLessEqual(clock.perf_counter(), 0.48)

    def test_faster_scans_do_not_start_sprinting_early_or_sprint_into_a_slow_detection(self) -> None:
        for slow_fish in (False, True):
            with self.subTest(slow_fish=slow_fish):
                world = _VirtualTileWorld({(0, y): "path" for y in range(-10, 1)}, start_xy=(0.0, 0.0),
                                          axe_equipped=True, route_style="line")
                scans, sprints = [], []
                press = world._down

                def down(binding):
                    if binding.code == ilf.VK_LSHIFT:
                        sprints.append(round(clock.perf_counter() * 1000))
                    press(binding)

                def detect(_):
                    scans.append(round(clock.perf_counter() * 1000))
                    if slow_fish and len(scans) >= 4:
                        clock.sleep(0.130)
                        return [_shadow(840, 115)]
                    clock.sleep(0.020)
                    return []

                with _patrol_clock(world) as clock, patch.object(world, "_down", side_effect=down):
                    self._run_world(
                        world, params={"max_grid_steps": 3, "no_catch_stop_minutes": 0},
                        fish_detector_fn=detect, aim_side_effect=lambda *_a, **_kw: self.fail("not in range"),
                        inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(755)),
                    )
                self.assertEqual(sprints, [] if slow_fish else [320])
                self.assertEqual(scans[:5], [0, 100, 200, 300, 445 if slow_fish else 380])

    def test_patrol_confirms_other_visible_fish_before_walking_past_cast_limit(self) -> None:
        for quality, expected in [("gold_priority", 1), ("gold_only", 0)]:
            with self.subTest(quality=quality):
                world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, start_xy=(0.0, 0.0),
                                          axe_equipped=True, route_style="line")
                first = _shadow(875, 405, gold=True)
                edge = _shadow(1130, 590)
                scans = iter([[first, edge]])
                attempted = []

                def detect(_):
                    return next(scans, [_shadow(1130, 590 - round(75 * world.wy))])

                def aim(*_a, **kw):
                    attempted.append(kw["initial_target"])
                    return AimResult("hit_cast", world.capture(), drop_xy=(1130, 590))

                result = self._run_world(
                    world, params={"max_grid_steps": 2, "max_catches": 1, "no_catch_stop_minutes": 0,
                                   "target_quality": quality},
                    fish_detector_fn=detect, aim_side_effect=aim,
                    reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
                    inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(700)),
                )
                self.assertEqual(attempted, [edge] if expected else [])
                self.assertEqual(result.catches, expected)

    def test_adaptive_bank_steps_are_shared_by_the_school_on_either_side(self) -> None:
        texture = np.random.default_rng(504).integers(40, 200, (720, 1280, 3), np.uint8)
        for sign, outward, back in ((1, "D", "A"), (-1, "A", "D")):
            world = _VirtualTileWorld({(0, y): "path" for y in range(-7, 1)}, route_style="line", axe_equipped=True)
            attempts = []

            def displacement():
                return (0, 45, 60, 0)[len(world.stand_lateral)]

            def capture():
                return np.roll(texture, -sign * displacement(), axis=1)

            def segment(_img, **_kw):
                dx = displacement()
                water = _right_bank(805 - dx).water_mask
                if sign < 0:
                    water = np.fliplr(water).copy()
                line = np.zeros_like(water)
                line[:, 632 - sign * dx:649 - sign * dx] = 255
                return InlandSegResult(line, water, 720 * 17, int(np.count_nonzero(water)))

            def detect(_img):
                distance = 305 if attempts else 450 - displacement()
                return [_shadow(640 + sign * distance, 405)]

            def aim(*_args, **kw):
                attempts.append(kw["initial_target"].cx)
                return AimResult("hit_cast", capture(), drop_xy=(int(attempts[-1]), 405))

            with self.subTest(bank=sign), patch.object(world, "capture", side_effect=capture):
                result = self._run_world(
                    world, params={"max_catches": 2, "max_grid_steps": 2}, fish_detector_fn=detect,
                    inland_segmenter=SimpleNamespace(backend="test", segment=segment),
                    aim_side_effect=aim, reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
                )
                self.assertEqual(result.catches, 2)
                self.assertEqual(attempts, [640 + sign * 390, 640 + sign * 305])
                self.assertEqual(world.stand_lateral, [ord(outward), ord(outward), ord(back)])
                self.assertFalse(world._active_key_codes)

    def test_unreachable_nearest_after_step_does_not_hide_same_bank_fish(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, route_style="line")
        target = _shadow(1065, 410)
        near, good = _shadow(1045, 410), _shadow(960, 410)
        attempts = []
        scans = iter([[target], [target], [near, good], [near, good]])

        def aim(*_args, **kw):
            attempts.append(kw["initial_target"])
            return AimResult("hit_cast", world.capture(), drop_xy=(960, 410))

        def segment(*_args, **_kw):
            return _right_bank(735 if world.stand_lateral else 780)

        with patch.object(ilf, "_measure_ground_shift_px", return_value=(-45, 0)):
            result = self._run_world(
                world, params={"max_grid_steps": 1, "max_catches": 1},
                fish_detector_fn=lambda _: next(scans, []), aim_side_effect=aim,
                reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
                inland_segmenter=SimpleNamespace(backend="test", segment=segment),
            )
        self.assertEqual(attempts, [good])
        self.assertEqual(result.catches, 1)
        self.assertEqual(world.stand_lateral.count(ord("D")), 1)

    def test_inconsistent_return_shift_does_not_repeat_a_failed_bank_step(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
        wait = world.wait
        target = _shadow(945, 405)

        def detect(_frame):
            self.assertLessEqual(len(world.stand_lateral), 2, "repeated shore/return without patrol progress")
            return [target]

        def move(seconds, **kwargs):
            wait(seconds, **kwargs)
            clock.sleep(seconds)

        # Phase correlation mistakenly reports the same shift on the return as on approach.
        with _patrol_clock(world) as clock, patch.object(ilf, "_measure_ground_shift_px", return_value=(-40, 0)):
            world.wait.side_effect = move
            result = self._run_world(
                world, params={"max_grid_steps": 1, "enable_sprint": False},
                fish_detector_fn=detect, aim_side_effect=lambda *_a, **_kw: self.fail("no shore progress"),
                inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(755)),
            )
        self.assertEqual(result.grid_steps, 1)
        self.assertEqual(world.stand_lateral, [ord("D"), ord("A")])

    def test_stopping_between_two_fish_uses_the_ground_shift_before_switching_targets(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
        target, shifted, neighbour = _shadow(875, 335), _shadow(875, 415), _shadow(875, 340)
        scans = iter([[], [target], [neighbour, shifted]])
        attempts = []

        def aim(*_args, **kw):
            attempts.append(kw["initial_target"])
            return AimResult("hit_cast", world.capture(), drop_xy=(875, 415))

        with _patrol_clock(world), patch.object(ilf, "_measure_ground_shift_px", return_value=(0, 80)):
            self._run_world(
                world, params={"max_catches": 1, "max_grid_steps": 2, "approach_shore": False},
                fish_detector_fn=lambda _: next(scans, []), aim_side_effect=aim,
                reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
            )
        self.assertEqual(attempts, [shifted])

    def test_school_rechecks_bank_when_next_fish_is_farther_out(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
        aims = []

        def scan(_frame):
            if not aims:
                return [_shadow(850, 410)]
            return [_shadow(910 if world.stand_lateral else 955, 410)]

        def aim(*_a, **kw):
            aims.append(kw["initial_target"].cx)
            return AimResult("hit_cast", world.capture(), drop_xy=(aims[-1], 410))

        result = self._run_world(
            world, params={"max_catches": 2, "max_grid_steps": 1}, fish_detector_fn=scan,
            aim_side_effect=aim, reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
            inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(
                710 if world.stand_lateral else 755)),
        )
        self.assertEqual(aims, [850, 910])
        self.assertEqual(result.catches, 2)
        self.assertEqual(world.stand_lateral.count(ord("D")), 1)

    def test_school_uses_unspent_approach_without_restarting_patrol(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
        first, far, closer = _shadow(850, 410), _shadow(1045, 410), _shadow(1000, 410)
        aims = []

        def scan(_frame):
            if not aims:
                return [first]
            return [closer if world.stand_lateral else far]

        def aim(*_a, **kw):
            aims.append(kw["initial_target"])
            return AimResult("hit_cast", world.capture(), drop_xy=(int(aims[-1].cx), 410))

        with (
            patch.object(ilf, "_measure_ground_shift_px", return_value=(-45, 0)),
            patch.object(ilf, "_confirm_inland_fish", wraps=ilf._confirm_inland_fish) as confirm,
        ):
            result = self._run_world(
                world, params={"max_catches": 2, "max_grid_steps": 1}, fish_detector_fn=scan,
                aim_side_effect=aim, reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
                inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(
                    710 if world.stand_lateral else 755)),
            )
        self.assertEqual(result.catches, 2)
        self.assertEqual(aims, [first, closer])
        self.assertEqual(world.stand_lateral.count(ord("D")), 1)
        self.assertEqual(confirm.call_count, 1)

    def test_pond_flick_turns_for_changed_bearing_but_not_every_catch(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
        holds = []

        def scan(_frame):
            return [_shadow(850, 410) if not holds else _shadow(795, 300)]

        def aim(*_args, **kw):
            holds.append(list(world.key_holds))
            self.assertFalse(world._active_key_codes)
            target = kw["initial_target"]
            return AimResult("hit_cast", world.capture(), drop_xy=(target.cx, target.cy))

        with patch.object(ilf, "_measure_ground_shift_px", return_value=(0.0, 0.0)):
            result = self._run_world(
                world, params={"max_catches": 3, "max_grid_steps": 1, "cast_strategy": "flick_cast"},
                fish_detector_fn=scan, aim_side_effect=aim,
                reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
                inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(700)),
            )
        self.assertEqual(result.catches, 3)
        self.assertEqual(holds[0], [(ord("D"), ilf.SHORE_FACE_TAP_S)])
        self.assertCountEqual(holds[1][1:], [(ord("D"), ilf.SHORE_FACE_TAP_S), (ord("W"), ilf.SHORE_FACE_TAP_S)])
        self.assertEqual(holds[1], holds[2])

    def test_pond_flick_faces_side_fish_before_holding_and_uses_new_position(self) -> None:
        for edge in (755, 705):
            with self.subTest(edge=edge):
                world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
                world._facing = ord("W")
                attempts = []

                def scan(_frame):
                    return [_shadow(850 if world._facing == ord("D") else 865, 410)]

                def aim(*_args, **kw):
                    attempts.append((chr(world._facing), kw["initial_target"].cx))
                    self.assertFalse(world._active_key_codes)
                    return AimResult("hit_cast", world.capture(), drop_xy=(850, 410))

                result = self._run_world(
                    world, params={"max_catches": 1, "max_grid_steps": 1, "cast_strategy": "flick_cast"},
                    fish_detector_fn=scan, aim_side_effect=aim,
                    reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
                    inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(edge)),
                )
                self.assertEqual(attempts, [("D", 850)])
                duration = ilf.SHORE_FACE_TAP_S if edge == 705 else ilf.SHORE_APPROACH_PULSE_S
                self.assertIn((ord("D"), duration), world.key_holds)
                self.assertEqual(result.catches, 1)
                self.assertEqual(world.stand_lateral.count(ord("D")), 1)
                self.assertEqual(world.camera_yaw_deg, 0.0)

    def test_pond_steps_towards_distant_bank_before_first_cast(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
        distances = []

        def scan(_frame):
            return [_shadow(835 if ord("D") in world.stand_lateral else 885, 410)]

        def aim(*_a, **kw):
            fish = kw["initial_target"]
            distances.append(fish.cx)
            return AimResult("hit_cast", world.capture(), drop_xy=(fish.cx, fish.cy))

        result = self._run_world(
            world, params={"max_catches": 1, "max_grid_steps": 1}, fish_detector_fn=scan,
            aim_side_effect=aim, reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
            inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(
                730 if ord("D") in world.stand_lateral else 780)),
        )
        self.assertEqual(distances, [835])
        self.assertEqual(result.catches, 1)

    def test_one_pixel_bank_jitter_inside_direct_margin_does_not_cause_a_step(self) -> None:
        for edge in (756, 757, 790):
            with self.subTest(edge=edge):
                world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
                target = _shadow(865, 410)
                result = self._run_world(
                    world, params={"max_catches": 1, "max_grid_steps": 1},
                    fish_detector_fn=lambda _: [target],
                    aim_side_effect=lambda *_a, **_kw: AimResult("hit_cast", world.capture(), drop_xy=(865, 410)),
                    reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
                    inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(edge)),
                )
                self.assertEqual(result.catches, 1)
                self.assertEqual(world.stand_lateral.count(ord("D")), int(edge == 790))

    def test_confirmed_frame_only_seeds_evidence_and_flick_release_reads_three_live_frames(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
        target = _shadow(875, 405)
        events = []
        capture = world.capture

        def aim(*args, **kwargs):
            pixels = iter((1, 1, 2, 3))
            buffer = capture()

            def live():
                events.append("capture")
                buffer[0, 0, 0] = next(pixels)  # A reused buffer may also repeat an old frame.
                return buffer

            def hold(_adapter, pressed, **_kwargs):
                events.append("hold" if pressed else "release")
                return True

            with (
                patch.object(world, "capture", side_effect=live),
                patch("maapetit.agent.fishing_vision.set_left_hold", side_effect=hold),
                patch("maapetit.agent.coastal_vision.detect_runtime_reticle",
                      return_value=CastReticle("hit", 875, 405, 0.95, 0.97, 0, 195)),
            ):
                return aim_and_cast_reticle(*args, **kwargs)

        result = self._run_world(
            world, params={"max_catches": 1, "max_grid_steps": 1, "cast_strategy": "flick_cast"},
            fish_detector_fn=lambda _: [target], aim_side_effect=aim,
            reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
            inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(755)),
        )
        self.assertEqual(result.catches, 1)
        self.assertEqual(events, ["hold", "capture", "capture", "capture", "capture", "release"])

    def test_pond_statistics_separate_escape_cancellation_and_bite_timeout(self) -> None:
        from maapetit.agent.fishing_shared import BiteCancelled, BiteEscaped, BiteTimeout

        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
        frame = world.capture()
        for outcome, expected in ((BiteEscaped(frame), (1, 0)), (BiteCancelled(frame), (0, 0)),
                                  (BiteTimeout(frame), (0, 1))):
            with (
                self.subTest(outcome=type(outcome).__name__), tempfile.TemporaryDirectory() as tmp,
                patch("maapetit.agent.fishing_shared.wait_for_bite", return_value=outcome),
                patch.dict(os.environ, PI_MAAPETIT_DEV_MODE="1"),
                patch.object(world, "diagnostic", create=True) as diagnostic,
            ):
                tracker = FishingSessionTracker("inland_lake", record_harvest=False, root=Path(tmp))
                scans = iter([[_shadow(875, 405)]] * 2)
                self._run_world(
                    world, params={"max_grid_steps": 1, "approach_shore": False},
                    fish_detector_fn=lambda _: next(scans, []), stats_tracker=tracker,
                    fishing_vision=FakeFishingVision(rod_action_ready=True, rod_equipped_fn=lambda _: True),
                    aim_side_effect=lambda *_a, **_kw: AimResult("hit_cast", frame, drop_xy=(875, 405)),
                )
                self.assertEqual((tracker.escaped, tracker.timeouts), expected)
                self.assertEqual(diagnostic.call_count, expected[1])
                if expected[1]:
                    self.assertEqual(diagnostic.call_args.args[0], "pond_bite_timeout")
                    self.assertIsNotNone(diagnostic.call_args.kwargs["image"])
                self.assertEqual(world.swings, 0)  # The live idle rod must suppress both timeout and escape clicks.

    def test_near_opposite_bank_is_not_a_replacement_after_a_short_shore_step(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
        original, opposite = _shadow(770, 445), _shadow(565, 445)
        scans = iter([[original], [original], [opposite], [opposite]])

        def segment(*_a, **_kw):
            seg = _right_bank(695 if world.stand_lateral else 755)
            seg.water_mask[:, :580] = 255
            return seg

        with patch.object(ilf, "_measure_ground_shift_px", return_value=(-60, 0)):
            result = self._run_world(
                world, params={"max_grid_steps": 1, "max_catches": 1},
                fish_detector_fn=lambda _: next(scans, []),
                aim_side_effect=lambda *_a, **_kw: self.fail("switched to the other bank"),
                inland_segmenter=SimpleNamespace(backend="test", segment=segment),
            )
        self.assertEqual(result.casts, 0)

    def test_patrol_brakes_for_fish_one_pixel_before_cast_band(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, route_style="line")
        scans = iter([[_shadow(1060, 429)], [_shadow(1060, 430)]])
        attempts = []

        def aim(*_args, **kw):
            attempts.append((kw["initial_target"], len(world.forward_yaws)))
            return AimResult("hit_cast", world.capture(), drop_xy=(1060, 430))

        with _patrol_clock(world):
            self._run_world(
                world, params={"max_grid_steps": 2, "max_catches": 1},
                fish_detector_fn=lambda _: next(scans, []), aim_side_effect=aim,
                reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
                inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(700)),
            )
        self.assertEqual(attempts, [(_shadow(1060, 430), 0)])

    def test_boundary_jitter_gets_one_live_recheck_without_extending_cast_range(self) -> None:
        inside, outside = _shadow(1060, 430), _shadow(1060, 429)
        for final in (inside, outside):
            with self.subTest(final_y=final.cy):
                world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
                scans = iter([[inside], [outside], [outside], [final]])
                attempts = []

                def aim(*_args, **kw):
                    attempts.append((kw["initial_target"], len(world.forward_yaws)))
                    return AimResult("hit_cast", world.capture(), drop_xy=(1060, 430))

                with _patrol_clock(world):
                    self._run_world(
                        world, params={"max_grid_steps": 1, "max_catches": 1},
                        fish_detector_fn=lambda _: next(scans, []), aim_side_effect=aim,
                        reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
                        inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(700)),
                    )
                self.assertEqual(attempts, [(inside, 0)] if final == inside else [])

    def test_repeated_failed_aim_holds_stop_without_reentering_forever(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
        attempts = 0

        def interrupted(*_args, **_kwargs):
            nonlocal attempts
            attempts += 1
            self.assertLessEqual(attempts, 3, "unbounded failed inputs")
            return AimResult("cancelled", world.capture(), cancel_reason="input_interrupted")

        vision = FakeFishingVision(tool_tab_ready=True, rod_action_ready=True,
                                   tool_visible_fn=lambda _: True, rod_equipped_fn=lambda _: True)
        result = self._run_world(
            world, params={"no_catch_stop_minutes": 0, "max_grid_steps": 2, "approach_shore": False},
            fish_detector_fn=lambda _: [_shadow(875, 405)], aim_side_effect=interrupted, fishing_vision=vision,
        )
        self.assertEqual(attempts, 3)
        self.assertFalse(world.forward_yaws)
        self.assertFalse(result.succeeded)
        self.assertFalse(world._active_key_codes)
        self.assertEqual(result.casts, 0)

    def test_two_reachable_fish_prefer_no_step_without_overriding_gold_priority(self) -> None:
        direct = _shadow(875, 405)
        for gold in (False, True):
            with self.subTest(gold=gold):
                world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
                edge = _shadow(770, 445, gold=gold)
                attempts = []

                def aim(*_args, **kwargs):
                    attempts.append(kwargs["initial_target"])
                    return AimResult("hit_cast", world.capture(), drop_xy=(875, 405))

                with patch.object(ilf, "_measure_ground_shift_px", return_value=(0, 0)):
                    self._run_world(
                        world, params={"max_grid_steps": 1, "max_catches": 1, "target_quality": "gold_priority"},
                        fish_detector_fn=lambda _: [edge, direct], aim_side_effect=aim,
                        reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
                        inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(755)),
                    )
                self.assertEqual(attempts, [edge if gold else direct])
                if not gold:
                    self.assertFalse(world.stand_lateral)

    def test_direct_cast_skips_movement_and_only_range_failure_retries_at_bank_once(self) -> None:
        target = _shadow(875, 405)
        for reason, approaches, catches in [
            (None, 0, 1), ("out_of_range", 1, 1), ("out_of_range", 1, 0), ("target_lost", 0, 0),
        ]:
            with self.subTest(reason=reason, catches=catches):
                world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, start_xy=(0.0, 0.0),
                                          axe_equipped=True, route_style="line")
                attempted = []
                def aim(*_a, **kw):
                    attempted.append(kw["initial_target"])
                    if reason and (len(attempted) == 1 or not catches):
                        return AimResult("cancelled", world.capture(), cancel_reason=reason)
                    return AimResult("hit_cast", world.capture(), drop_xy=(875, 405))
                bank = ilf._ShoreApproachResult(target, world.capture(), ("right",), 1, -55, 0, True)
                with (
                    patch.object(ilf, "_approach_shore_airwall", return_value=bank) as approach,
                    patch.object(ilf, "_return_to_white_line") as back,
                    patch.object(ilf, "RouteRecast", wraps=ilf.RouteRecast) as route_retry,
                ):
                    result = self._run_world(
                        world, params={"max_grid_steps": 1, "max_catches": 1, "no_catch_stop_minutes": 0},
                        fish_detector_fn=lambda _: [target], aim_side_effect=aim,
                        reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
                        inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(755)),
                    )
                self.assertEqual(result.catches, catches)
                route_retry.assert_not_called()
                self.assertEqual(len(attempted), 1 + approaches)
                self.assertEqual(approach.call_count, approaches)
                self.assertEqual(back.call_count, approaches)

    def test_school_confirms_two_of_three_frames_even_if_first_scan_misses_or_changes(self) -> None:
        first, other_bank = _shadow(875, 405), _shadow(410, 410)
        new, transient = _shadow(910, 480), _shadow(930, 325, gold=True)
        seg = _right_bank(700)
        seg.water_mask[:, :580] = 255
        for initial in ([], [transient], [new]):
            with self.subTest(initial=initial):
                world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, start_xy=(0.0, 0.0),
                                          axe_equipped=True, route_style="line")
                second = [other_bank] if initial == [new] else [other_bank, new]
                scans = iter([initial, second, [other_bank, new]])
                attempted = []

                def detect(_):
                    return next(scans, [other_bank]) if attempted else [first]

                def aim(*_a, **kw):
                    fish = kw["initial_target"]
                    attempted.append(fish)
                    return AimResult("hit_cast", world.capture(), drop_xy=(int(fish.cx), int(fish.cy)))

                self._run_world(
                    world, params={"max_grid_steps": 1, "max_catches": 2, "no_catch_stop_minutes": 0},
                    fish_detector_fn=detect, aim_side_effect=aim,
                    reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
                    inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: seg),
                )
                self.assertEqual(attempted, [first, new])

    def test_school_does_not_combine_two_unrelated_single_frame_shadows(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, start_xy=(0.0, 0.0),
                                  axe_equipped=True, route_style="line")
        first = _shadow(875, 405)
        large = FishShadow(cx=900, cy=470, area_px=2800, box=(855, 445, 90, 50), peak_contrast=80.0,
                           dist_to_player=265.0, is_gold=False, source="ai_fish")
        scans = iter([[_shadow(900, 400)], [large], []])
        attempted = []

        def aim(*_a, **kw):
            attempted.append(kw["initial_target"])
            return AimResult("hit_cast", world.capture(), drop_xy=(875, 405))

        self._run_world(
            world, params={"max_grid_steps": 1, "max_catches": 2, "no_catch_stop_minutes": 0},
            fish_detector_fn=lambda _: next(scans, []) if attempted else [first], aim_side_effect=aim,
            reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
            inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(755)),
        )
        self.assertEqual(attempted, [first])

    def test_school_stays_at_bank_after_cancel_and_beyond_five_successes(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, start_xy=(0.0, 0.0),
                                  axe_equipped=True, route_style="line")
        first, failed, other = _shadow(945, 430), _shadow(915, 500), _shadow(855, 320)
        attempted = []
        def detect(_frame):
            return [first] if not attempted else [failed, other]
        def aim(*_a, **kw):
            fish = kw["initial_target"]
            attempted.append(fish)
            if fish == failed:
                return AimResult("cancelled", world.capture(), cancel_reason="on_target_miss")
            return AimResult("hit_cast", world.capture(), drop_xy=(int(fish.cx), int(fish.cy)))
        bank = ilf._ShoreApproachResult(first, world.capture(), ("right",), 1, -55, 0, True)
        with (
            patch.object(ilf, "_approach_shore_airwall", return_value=bank) as approach,
            patch.object(ilf, "_return_to_white_line") as back,
            patch.object(ilf, "_guard_patrol_frame", wraps=ilf._guard_patrol_frame) as guard,
        ):
            result = self._run_world(
                world, params={"max_grid_steps": 1, "max_catches": 6, "no_catch_stop_minutes": 0},
                fish_detector_fn=detect, aim_side_effect=aim, reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
                inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(755)),
            )
        self.assertEqual(result.catches, 6)
        self.assertEqual(attempted, [first, failed] + [other] * 5)
        approach.assert_called_once()
        back.assert_called_once()
        self.assertEqual(guard.call_count, 2)  # Initial patrol and five catches, without walking back.

    def test_failed_target_does_not_block_a_close_neighbour_in_the_same_school(self) -> None:
        for failed_visible, gap in [(True, 65), (False, 65), (False, 35), (True, 35)]:
            with self.subTest(failed_visible=failed_visible, gap=gap):
                world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, start_xy=(0.0, 0.0),
                                          axe_equipped=True, route_style="line")
                first, nearby = _shadow(875, 405 + gap), _shadow(875, 405)
                attempted = []

                def detect(_):
                    if world.wy != 0:
                        return []
                    return [first, nearby] if not attempted or failed_visible else [nearby]

                def aim(*_a, **kw):
                    fish = kw["initial_target"]
                    attempted.append(fish)
                    if fish == first:
                        return AimResult("cancelled", world.capture(), cancel_reason="on_target_miss")
                    return AimResult("hit_cast", world.capture(), drop_xy=(875, 405))

                with patch.object(ilf.task_time, "monotonic", return_value=10.0):
                    self._run_world(
                        world, params={"max_grid_steps": 1, "max_catches": 1, "no_catch_stop_minutes": 0},
                        fish_detector_fn=detect, aim_side_effect=aim,
                        reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
                        inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(755)),
                    )
                self.assertEqual(attempted, [first, nearby])

    def test_failed_range_recheck_keeps_the_neighbour_on_the_line(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, start_xy=(0.0, 0.0),
                                  axe_equipped=True, route_style="line")
        first, nearby = _shadow(875, 440), _shadow(875, 405)
        attempted = []
        scans = iter([[], [], [nearby], [nearby]])

        def aim(*_a, **kw):
            attempted.append(kw["initial_target"])
            if len(attempted) == 1:
                return AimResult("cancelled", world.capture(), cancel_reason="out_of_range")
            return AimResult("hit_cast", world.capture(), drop_xy=(875, 405))

        self._run_world(
            world, params={"max_grid_steps": 1, "max_catches": 1, "no_catch_stop_minutes": 0},
            fish_detector_fn=lambda _: next(scans, []) if attempted else [first, nearby], aim_side_effect=aim,
            reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
            inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(755)),
        )
        self.assertEqual(attempted, [first, nearby])

    def test_cancel_tracks_the_final_aim_box_after_camera_motion(self) -> None:
        first = _shadow(875, 405)
        # The same screen box can be a cached target, or a live fish swimming against the pan.
        for moved, live in [(_shadow(875, 470), True), (_shadow(825, 405), True), (_shadow(825, 405), False)]:
            with self.subTest(moved=moved, live=live):
                world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, start_xy=(0.0, 0.0),
                                          axe_equipped=True, route_style="line")
                attempted = []

                def detect(_):
                    if not attempted:
                        return [first]
                    return [moved, first] if len(attempted) == 1 else []

                def aim(*_a, **kw):
                    fish = kw["initial_target"]
                    attempted.append(fish)
                    if len(attempted) == 1:
                        frame = world.capture()
                        shifted = np.roll(frame, 50, axis=1)
                        return AimResult("cancelled", frame, cancel_reason="on_target_miss", aim_frame=shifted,
                                         target_box=_shadow(moved.cx + 50, moved.cy).box, target_live_synced=live)
                    return AimResult("hit_cast", world.capture(), drop_xy=(int(fish.cx), int(fish.cy)))

                self._run_world(
                    world, params={"max_grid_steps": 1, "max_catches": 1, "no_catch_stop_minutes": 0},
                    fish_detector_fn=detect, aim_side_effect=aim, reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
                    inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(755)),
                )
                self.assertEqual(attempted, [first, first if live else moved])

    def test_two_consecutive_failures_end_the_bank_session_before_a_third_target(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, start_xy=(0.0, 0.0),
                                  axe_equipped=True, route_style="line")
        school = [_shadow(960, 545), _shadow(830, 410), _shadow(850, 330)]
        attempted = []
        def aim(*_a, **kw):
            attempted.append(kw["initial_target"])
            return AimResult("cancelled", world.capture(), cancel_reason="on_target_miss")
        bank = ilf._ShoreApproachResult(school[0], world.capture(), ("right",), 1, -55, 0, True)
        with (
            patch.object(ilf, "_approach_shore_airwall", return_value=bank),
            patch.object(ilf, "_return_to_white_line", side_effect=lambda *_a, **_kw: school.clear()) as back,
        ):
            expected = school[:2]
            self._run_world(
                world, params={"max_grid_steps": 1, "no_catch_stop_minutes": 0},
                fish_detector_fn=lambda _: school, aim_side_effect=aim,
                inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(755)),
            )
        self.assertEqual(attempted, expected)
        back.assert_called_once()

    def test_confirmed_frame_uses_its_own_water_and_never_blind_walks_past_other_bank(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, start_xy=(0.0, 0.0),
                                  axe_equipped=True, route_style="line")
        right, left = _shadow(870, 410), _shadow(410, 410)
        scans = 0
        attempts = []
        def detect(_frame):
            nonlocal scans
            scans += 1
            return [right] if not attempts else [right, left]
        def segment(_frame, **_kw):
            seg = _right_bank(775 if scans == 0 else 700)
            seg.water_mask[:, :580] = 255
            return seg
        def aim(*_a, **kw):
            attempts.append(kw["initial_target"])
            if len(attempts) == 1:
                return AimResult("cancelled", world.capture(), cancel_reason="on_target_miss")
            return AimResult("hit_cast", world.capture(), drop_xy=(410, 410))
        with patch.object(ilf, "_hold_keys_pulse") as pulse, patch.object(ilf.task_time, "monotonic", return_value=10.0):
            result = self._run_world(
                world, params={"max_grid_steps": 2, "max_catches": 1, "no_catch_stop_minutes": 0},
                fish_detector_fn=detect, aim_side_effect=aim, reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
                inland_segmenter=SimpleNamespace(backend="test", segment=segment),
            )
        self.assertEqual(attempts, [right, left])
        self.assertEqual(result.catches, 1)
        pulse.assert_not_called()

    def test_follows_l_shaped_white_line_fishes_both_legs_and_stops_at_end(self) -> None:
        cells = {
            **{(0, y): "path" for y in range(0, -6, -1)},
            **{(x, -5): "path" for x in range(1, 5)},
        }
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        caught_spots: set[str] = set()
        aim_calls: list[dict[str, object]] = []

        def _detect_fish(_frame) -> list[FishShadow]:
            # Spawn one fish on leg 1 (left side) around y=-2..-3, and one on leg 2 (right side) around x=2..3.
            if "leg1" not in caught_spots and -2.5 <= world.wx <= 0.8 and -3.6 <= world.wy <= -1.4:
                return [
                    FishShadow(
                        cx=360.0, cy=360.0, area_px=950, peak_contrast=72.0,
                        box=(330, 340, 60, 40), dist_to_player=286.0, is_gold=False, source="ai_fish",
                    )
                ]
            if "leg2" not in caught_spots and world.wx >= 1.5 and -5.8 <= world.wy <= -2.5:
                return [
                    FishShadow(
                        cx=910.0, cy=350.0, area_px=1100, peak_contrast=81.0,
                        box=(880, 330, 60, 40), dist_to_player=279.0, is_gold=True, source="ai_gold",
                    )
                ]
            return []

        def _fake_aim(_rt, _ad, _cv, _fv, **kwargs) -> AimResult:
            aim_calls.append(kwargs)
            return AimResult("hit_cast", world.capture(), drop_xy=(int(kwargs["initial_target"].cx), int(kwargs["initial_target"].cy)))

        def _fake_reel(*_args, **_kwargs):
            if "leg1" not in caught_spots and world.wx < 1.0:
                caught_spots.add("leg1")
                return CastCaught(name="鲤鱼", rarity="blue")
            caught_spots.add("leg2")
            return CastCaught(name="锦鲤", rarity="gold", is_new=True)

        # The simulator moves only during wait(), unlike a held key in the game. Pin the scan
        # cost that produced the 134 -> 94 px short return leg instead of timing the CI host.
        wait, plan = world.wait, ilf._plan_pond_line

        def move(seconds, **kwargs):
            clock.sleep(seconds)
            wait(seconds, **kwargs)

        def timed_plan(*args, **kwargs):
            clock.sleep(0.015)
            return plan(*args, **kwargs)

        with (_patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
              patch.object(ilf, "_plan_pond_line", side_effect=timed_plan)):
            world.wait.side_effect = move
            result = self._run_world(
                world,
                params={"route_end_mode": "stop", "max_grid_steps": 80, "no_catch_stop_minutes": 0},
                fish_detector_fn=_detect_fish,
                aim_side_effect=_fake_aim,
                reel_side_effect=_fake_reel,
            )

        self.assertTrue(result.succeeded)
        self.assertEqual(result.stop_reason, "到达路线终点")
        self.assertEqual(result.catches, 2)
        self.assertEqual(result.casts, 2)
        self.assertEqual(caught_spots, {"leg1", "leg2"})
        # First fish was on the left -> cancel hint ocean_side="left"; second on the right -> "right".
        self.assertEqual(aim_calls[0]["ocean_side"], "left")
        self.assertEqual(aim_calls[1]["ocean_side"], "right")

    def test_pond_flick_does_not_learn_from_an_escaped_cast_before_retry(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, route_style="line")
        observed = []

        def aim(*_a, **kw):
            tracker = kw["tracker"]
            observed.append((tracker.reticle_gain, tracker.direct_confidence(150, 0)))
            if len(observed) == 1:
                tracker.record_reticle_gain(8.1, 7.1)
                self.assertIsNone(tracker.confirm_correction_gain(0, 8.1))
            else:
                self.assertIsNone(tracker.confirm_correction_gain(0, 8.1))
                tracker.record_reticle_gain(4.0, 3.5)
            return AimResult("hit_cast", world.capture(), drop_xy=(875, 405))

        result = self._run_world(
            world, params={"max_grid_steps": 1, "max_catches": 1, "cast_strategy": "flick_cast", "approach_shore": False},
            fish_detector_fn=lambda _: [_shadow(875, 405)], aim_side_effect=aim,
            reel_side_effect=[CastEscaped(frame=None), CastCaught(name="test")],
        )
        self.assertEqual((result.casts, result.catches), (2, 1))
        self.assertEqual(observed, [(None, 0), (None, 0)])

    def test_pond_flick_reuses_only_confirmed_axes_for_the_same_account(self) -> None:
        from maapetit.agent.coastal_vision import _ReticleServo

        def session(account, *, learn=False, strategy="flick_cast", scale=1.0):
            world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, route_style="line")
            world.capture_vertical_scale = scale
            stats = FishingSessionTracker("inland_lake", root=root, record_harvest=False, account_key=account)
            initial = []

            def aim(*_a, **kw):
                tracker = kw["tracker"]
                servo = _ReticleServo(tracker, scale, flick=True, tuning=ilf._INLAND_AIM_TUNING)
                initial.append((servo.gain_x, servo.gain_y, tracker.direct_confidence(0, 120)))
                if learn:
                    tracker.record_reticle_gain(6.5, 4.0)
                    tracker.record_reticle_gain(6.5, 4.2, observed=(False, True))
                return AimResult("hit_cast", world.capture(), drop_xy=(875, 405))

            result = self._run_world(
                world, params={"max_grid_steps": 1, "approach_shore": False, "max_catches": 1,
                               "cast_strategy": strategy}, stats_tracker=stats,
                fish_detector_fn=lambda _: [_shadow(875, 405)], aim_side_effect=aim,
                reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
            )
            self.assertEqual(result.catches, 1)
            return initial[0]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(session("CN:123456789", learn=True), (3.2, 3.2, 0))
            self.assertEqual(session("CN:123456789", scale=0.9), (3.2, 4.2 / 0.9, 1))
            self.assertEqual(session("CN:123456789", strategy="center_recheck"), (3.2, 3.2, 0))
            self.assertEqual(session("CN:987654321"), (3.2, 3.2, 0))
            self.assertEqual(session("CN:123456789"), (3.2, 4.2, 1))

    def test_cast_strategy_option_forwards_direct_first_move_and_logs(self) -> None:
        cells = {(0, y): "path" for y in range(0, -5, -1)}
        for raw_strategy, expected_direct, expected_label in (
            (None, False, "落点复核微调"),
            ("flick_cast", True, "甩狙"),
            ("center_recheck", False, "落点复核微调"),
        ):
            with self.subTest(cast_strategy=raw_strategy):
                world = _VirtualTileWorld(
                    cells,
                    start_xy=(0.0, 0.0),
                    axe_equipped=True,
                    enable_camera_yaw=True,
                    camera_yaw_deg=0.0,
                    route_style="line",
                )
                aim_calls: list[dict[str, object]] = []
                caught = [False]

                def _detect_fish(_frame) -> list[FishShadow]:
                    if caught[0]:
                        return []
                    if -2.5 <= world.wy <= -0.8:
                        return [
                            FishShadow(
                                cx=360.0, cy=360.0, area_px=950, peak_contrast=72.0,
                                box=(330, 340, 60, 40), dist_to_player=286.0, is_gold=False, source="ai_fish",
                            )
                        ]
                    return []

                def _fake_aim(_rt, _ad, _cv, _fv, **kwargs) -> AimResult:
                    aim_calls.append(kwargs)
                    return AimResult(
                        "hit_cast",
                        world.capture(),
                        drop_xy=(int(kwargs["initial_target"].cx), int(kwargs["initial_target"].cy)),
                    )

                def _fake_reel(*_args, **_kwargs):
                    caught[0] = True
                    return CastCaught(name="鲤鱼", rarity="blue")

                params: dict[str, object] = {
                    "route_end_mode": "stop",
                    "max_grid_steps": 40,
                    "no_catch_stop_minutes": 0,
                    "approach_shore": False,
                }
                if raw_strategy is not None:
                    params["cast_strategy"] = raw_strategy

                result = self._run_world(
                    world,
                    params=params,
                    fish_detector_fn=_detect_fish,
                    aim_side_effect=_fake_aim,
                    reel_side_effect=_fake_reel,
                )
                self.assertTrue(result.succeeded)
                self.assertEqual(len(aim_calls), 1)
                self.assertEqual(aim_calls[0]["direct_first_move"], expected_direct)
                self.assertTrue(aim_calls[0]["verify_fish_before_release"])
                self.assertFalse(aim_calls[0]["predictive_lead"])
                self.assertEqual(aim_calls[0]["approach_tuning"].flick_lead_s, 0.0)
                self.assertTrue(any(f"抛竿策略：{expected_label}" in msg for msg in world.logs))

    def test_auto_radiant_screenshot_option_forwards_directory_uid_mask_and_invalid_dir(self) -> None:
        cells = {(0, y): "path" for y in range(0, -5, -1)}

        def _run_case(
            extra_params: dict[str, object],
            *,
            bad_dir_error: bool = False,
        ) -> tuple[list[dict[str, object]], list[str]]:
            world = _VirtualTileWorld(
                cells,
                start_xy=(0.0, 0.0),
                axe_equipped=True,
                enable_camera_yaw=True,
                camera_yaw_deg=0.0,
                route_style="line",
            )
            reel_calls: list[dict[str, object]] = []
            caught = [False]

            def _detect_fish(_frame) -> list[FishShadow]:
                if caught[0]:
                    return []
                if -2.5 <= world.wy <= -0.8:
                    return [
                        FishShadow(
                            cx=360.0, cy=360.0, area_px=950, peak_contrast=72.0,
                            box=(330, 340, 60, 40), dist_to_player=286.0, is_gold=False, source="ai_fish",
                        )
                    ]
                return []

            def _fake_reel(*_args, **kwargs):
                reel_calls.append(kwargs)
                caught[0] = True
                return CastCaught(name="鲤鱼" if kwargs["record_harvest"] else None, rarity="blue", is_radiant=True)

            params: dict[str, object] = {
                "route_end_mode": "stop",
                "max_grid_steps": 40,
                "no_catch_stop_minutes": 0,
                "approach_shore": False,
                **extra_params,
            }
            ctx = (
                patch.object(ilf, "radiant_screenshot_dir", side_effect=ValueError("bad path"))
                if bad_dir_error
                else contextlib.nullcontext()
            )
            with ctx:
                res = self._run_world(
                    world,
                    params=params,
                    fish_detector_fn=_detect_fish,
                    aim_side_effect=lambda *_a, **_kw: AimResult("hit_cast", world.capture(), drop_xy=(360, 360)),
                    reel_side_effect=_fake_reel,
                )
            self.assertTrue(res.succeeded)
            self.assertEqual(res.catches, 1)
            return reel_calls, world.logs

        # 1. Disabled by default: screenshot_dir is None, UID mask defaults to True.
        calls, _ = _run_case({})
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0]["screenshot_dir"])
        self.assertTrue(calls[0]["mask_screenshot_uid"])

        # 2. Enabled with blank path: resolves to default radiant screenshot dir.
        calls, _ = _run_case({"auto_radiant_screenshot": True, "radiant_screenshot_dir": "  "})
        self.assertEqual(calls[0]["screenshot_dir"], radiant_screenshot_dir(""))
        self.assertTrue(calls[0]["mask_screenshot_uid"])

        # 3. Enabled with custom path, UID mask off, and harvest recording off.
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_dir = Path(tmpdir) / "pond_radiant"
            calls, _ = _run_case({
                "auto_radiant_screenshot": True,
                "radiant_screenshot_dir": str(custom_dir),
                "radiant_screenshot_mask_uid": False,
                "record_harvest": False,
            })
            self.assertEqual(calls[0]["screenshot_dir"], custom_dir)
            self.assertFalse(calls[0]["mask_screenshot_uid"])
            self.assertFalse(calls[0]["record_harvest"])

        # 4. Invalid directory logs warning and keeps fishing without screenshots.
        calls, logs = _run_case({"auto_radiant_screenshot": True, "radiant_screenshot_dir": "bad"}, bad_dir_error=True)
        self.assertIsNone(calls[0]["screenshot_dir"])
        self.assertTrue(any("焕彩截图目录无效，本次不保存截图" in msg for msg in logs))

    def test_brief_occlusion_on_a_long_straight_does_not_end_patrol(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 4)}, route_style="line")
        clear = world.capture()
        hidden = clear.copy()
        hidden[:310] = (32, 146, 120)
        self.assertTrue(plan_white_line_contour_2d(hidden).at_dead_end)
        # Popup check, startup, two reliable scans, two obstructed scans, then the original line.
        frames = [clear] * 4 + [hidden] * 2 + [clear] * 10
        with _patrol_clock(world), patch.object(world, "capture", side_effect=frames):
            result = self._run_world(
                world, params={"max_grid_steps": 2, "route_end_mode": "stop", "enable_sprint": False},
                fish_detector_fn=lambda _: [], aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"),
            )
        self.assertEqual(result.stop_reason, "max_steps_reached")
        self.assertEqual(world.forward_yaws, [0.0, 0.0])

    def test_patrol_does_not_steer_onto_a_parallel_line_during_occlusion(self) -> None:
        for side, hidden_frames in ((-2, 2), (2, 2), (2, 20)):
            with self.subTest(side=side, hidden_frames=hidden_frames):
                cells = {(x, y): "path" for x in (0, side) for y in range(-8, 4)}
                world = _VirtualTileWorld(cells, route_style="line")
                clear = world.capture()
                hidden = clear.copy()
                hidden[:310, 570:710] = (32, 146, 120)
                other = plan_white_line_contour_2d(hidden)
                self.assertTrue(other.found)
                self.assertGreater(abs(other.bearing_deg), 30)
                frames = [clear] * 4 + [hidden] * hidden_frames + [clear] * 10
                with _patrol_clock(world), patch.object(world, "capture", side_effect=frames):
                    result = self._run_world(
                        world, params={"max_grid_steps": 2, "enable_sprint": False},
                        fish_detector_fn=lambda _: [], aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"),
                    )
                self.assertEqual(world.camera_yaw_deg, 0.0)
                self.assertFalse(world._active_key_codes)
                if hidden_frames == 2:
                    self.assertEqual(result.stop_reason, "max_steps_reached")
                    self.assertEqual(world.forward_yaws, [0.0, 0.0])
                else:
                    self.assertEqual(result.stop_reason, "line_lost")
                    self.assertEqual(world.forward_yaws, [0.0])

    def test_focus_change_aborts_turn_before_further_yaw_inputs(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 4)}, route_style="line")
        start = world.capture()
        end = start.copy()
        end[:310] = (32, 146, 120)
        first_yaw = []

        def pause_during_turn(_seconds):
            if world.camera_yaw_deg and not first_yaw:
                first_yaw.append(world.camera_yaw_deg)
                world.release()
                world.generation += 1

        with (
            _patrol_clock(world),
            patch.object(world, "capture", side_effect=[start] * 2 + [end] * ilf.DEAD_END_CONFIRM_TICKS + [start] * 12),
            patch.object(world, "sleep", side_effect=pause_during_turn),
        ):
            result = self._run_world(
                world, params={"max_grid_steps": 1, "enable_sprint": False},
                fish_detector_fn=lambda _: [], aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"),
            )
        self.assertEqual(result.stop_reason, "max_steps_reached")
        self.assertEqual(world.forward_yaws, first_yaw)

    def test_turnaround_without_reverse_line_does_not_report_route_completed(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 4)}, route_style="line")
        start = world.capture()
        end = start.copy()
        end[:310] = (32, 146, 120)  # The forward line stays hidden even as the camera turns.
        self.assertTrue(plan_white_line_contour_2d(end).at_dead_end)
        frames = iter([start] * 2 + [end] * 50)
        with patch.object(world, "capture", side_effect=frames):
            result = self._run_world(
                world, params={"route_end_mode": "turnaround", "max_grid_steps": 2},
                fish_detector_fn=lambda _: [], aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"),
            )
        self.assertFalse(result.succeeded)
        self.assertEqual(result.stop_reason, "line_lost")
        self.assertIn("丢失白线", world.logs[-1])
        self.assertNotIn("已完成", world.logs[-1])
        self.assertLess(abs(world.camera_yaw_deg), 360)
        self.assertFalse(world.forward_yaws)
        self.assertFalse(world._active_key_codes)

    def test_dead_end_turnaround_mode_rotates_180_and_catches_on_return_pass(self) -> None:
        cells = {(0, y): "path" for y in range(0, -5, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, -1.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        turned_180 = False

        def _detect_fish(_frame) -> list[FishShadow]:
            nonlocal turned_180
            if abs((world.camera_yaw_deg % 360.0) - 180.0) < 25.0:
                turned_180 = True
            # Only spawn a fish AFTER the character has turned 180° at the dead end and started walking back!
            if turned_180 and -3.5 <= world.wy <= -1.0:
                return [
                    FishShadow(
                        cx=380.0, cy=360.0, area_px=900, peak_contrast=68.0,
                        box=(350, 340, 60, 40), dist_to_player=266.0, is_gold=False, source="ai_fish",
                    )
                ]
            return []

        def _fake_aim(_rt, _ad, _cv, _fv, **kwargs) -> AimResult:
            return AimResult("hit_cast", world.capture(), drop_xy=(380, 360))

        def _fake_reel(*_args, **_kwargs):
            return CastCaught(name="鲈鱼")

        result = self._run_world(
            world,
            params={"route_end_mode": "turnaround", "max_catches": 1, "max_grid_steps": 80, "no_catch_stop_minutes": 0},
            fish_detector_fn=_detect_fish,
            aim_side_effect=_fake_aim,
            reel_side_effect=_fake_reel,
        )

        self.assertTrue(result.succeeded)
        self.assertTrue(turned_180)
        self.assertEqual(result.catches, 1)

    def test_out_of_range_walks_line_then_recasts_once(self) -> None:
        for strategy in ("center_recheck", "flick_cast"):
            for second_result in ("hit_cast", "cancelled"):
                with self.subTest(strategy=strategy, second_result=second_result):
                    world = _VirtualTileWorld(
                        {(0, y): "path" for y in range(0, -8, -1)}, start_xy=(0.0, -1.0),
                        axe_equipped=True, enable_camera_yaw=True, camera_yaw_deg=0.0, route_style="line",
                        key_dead_s=0.01,  # Simulate a held key even for tracking ticks shorter than 75 ms.
                    )
                    aimed = []

                    def detect(_frame):
                        y = 265.0 + (-1.0 - world.wy) * 75.0
                        if y > 550:
                            return []
                        return [FishShadow(840, y, 800, 52, (815, int(y) - 20, 50, 40),
                                           (200 ** 2 + (y - 420) ** 2) ** 0.5)]

                    def aim(*_args, initial_target, **_kw):
                        self.assertEqual(_kw["direct_first_move"], strategy == "flick_cast")
                        aimed.append(initial_target)
                        if len(aimed) == 1 or second_result == "cancelled":
                            return AimResult("cancelled", world.capture(), cancel_reason="out_of_range")
                        return AimResult("hit_cast", world.capture(), drop_xy=(840, 320))

                    # This world moves only in wait(), never during host-side image processing.
                    with (patch.object(_DummyFishingVision, "tool_tab_ready", True),
                          patch.object(ilf, "wall_time", SimpleNamespace(perf_counter=lambda: 0.0))):
                        result = self._run_world(
                            world, params={"route_end_mode": "stop", "max_catches": 1, "max_grid_steps": 50,
                                           "cast_strategy": strategy, "approach_shore": False, "enable_sprint": False},
                            fish_detector_fn=detect, aim_side_effect=aim,
                            reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
                        )
                    self.assertEqual(len(aimed), 2, aimed)
                    self.assertGreater(aimed[1].cy, aimed[0].cy)
                    self.assertLess(aimed[1].dist_to_player, aimed[0].dist_to_player)
                    self.assertEqual(result.catches, int(second_result == "hit_cast"))
                    self.assertEqual(result.casts, result.catches)

    def test_range_retry_reuses_white_line_and_shore_approach(self) -> None:
        world = _VirtualTileWorld(
            {(0, y): "path" for y in range(0, -8, -1)}, start_xy=(0.0, -1.0),
            axe_equipped=True, enable_camera_yaw=True, camera_yaw_deg=0.0, route_style="line", key_dead_s=0.01,
        )
        aimed = []
        fish = FishShadow(810, 260, 800, 52, (785, 240, 50, 40), 233)
        closer = FishShadow(815, 330, 800, 52, (790, 310, 50, 40), 198)

        def aim(*_args, initial_target, **_kw):
            aimed.append(initial_target)
            if len(aimed) == 1:
                return AimResult("cancelled", world.capture(), cancel_reason="out_of_range")
            return AimResult("hit_cast", world.capture(), drop_xy=(815, 330))

        def detect(_frame):
            if not aimed:
                return [fish]
            if world.wy > -1.1:
                return []  # briefly hidden while returning to the line
            return [closer]

        def at_bank(_rt, _ad, target, frame, **_kw):
            return ilf._ShoreApproachResult(target, frame, ("right",), 1, -25, 0, True)

        with (
            patch.object(ilf, "_approach_shore_airwall", side_effect=at_bank) as shore,
            patch.object(ilf, "_return_to_white_line") as back,
        ):
            result = self._run_world(
                world, params={"route_end_mode": "stop", "max_catches": 1, "max_grid_steps": 50},
                fish_detector_fn=detect, aim_side_effect=aim,
                reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
                inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(720)),
            )
        self.assertEqual(aimed, [fish, closer])
        self.assertEqual(result.catches, 1)
        self.assertEqual(shore.call_count, 2)
        self.assertEqual(back.call_count, 2)

    def test_cancelled_false_positive_is_skipped_and_walk_continues_to_end(self) -> None:
        cells = {(0, y): "path" for y in range(0, -5, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        aim_count = 0

        def _detect_static_rock(_frame) -> list[FishShadow]:
            # A rock at world (x=+2.2, y=-2.0) projects onto screen based on player's wy.
            screen_y = float(OY) + (-2.0 - world.wy) * 75.0
            if 120.0 <= screen_y <= 600.0:
                return [
                    FishShadow(
                        cx=860.0, cy=screen_y, area_px=800, peak_contrast=52.0,
                        box=(835, int(screen_y) - 20, 50, 40),
                        dist_to_player=((860.0 - 640.0) ** 2 + (screen_y - 420.0) ** 2) ** 0.5,
                        is_gold=False, source="ai_fish",
                    )
                ]
            return []

        def _cancel_aim(_rt, _ad, _cv, _fv, **_kwargs) -> AimResult:
            nonlocal aim_count
            aim_count += 1
            return AimResult("cancelled", world.capture(), cancel_reason="on_target_miss")

        result = self._run_world(
            world,
            params={"route_end_mode": "stop", "max_grid_steps": 50, "no_catch_stop_minutes": 0},
            fish_detector_fn=_detect_static_rock,
            aim_side_effect=_cancel_aim,
        )

        self.assertTrue(result.succeeded)
        self.assertEqual(result.stop_reason, "到达路线终点")
        self.assertEqual(result.catches, 0)
        # Skip zone shifts with walking so the static rock is attempted only once, not on every step!
        self.assertEqual(aim_count, 1)

    def test_staircase_diagonal_white_line_glides_smoothly_to_end(self) -> None:
        # 3-step diagonal shoreline staircase matching the real lakeside layout.
        cells = {
            (0, 0): "path",
            (0, -1): "path",
            (1, -1): "path",
            (1, -2): "path",
            (2, -2): "path",
            (2, -3): "path",
            (3, -3): "path",
            (3, -4): "path",
        }
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        first_plan = plan_white_line_contour_2d(world.capture())
        self.assertTrue(first_plan.found)
        self.assertGreater(first_plan.bearing_deg, 10.0)
        self.assertLess(first_plan.bearing_deg, 65.0)

        result = self._run_world(
            world,
            params={"route_end_mode": "stop", "max_grid_steps": 60, "no_catch_stop_minutes": 0},
            fish_detector_fn=lambda _f: [],
            aim_side_effect=lambda *_a, **_kw: AimResult("cancelled", None),
        )
        self.assertTrue(result.succeeded)
        self.assertEqual(result.stop_reason, "到达路线终点")
        self.assertGreaterEqual(world.wx, 2.0)
        self.assertLessEqual(world.wy, -2.5)

    def test_nearby_school_chaining_catches_two_fish_without_resuming_walk(self) -> None:
        cells = {(0, y): "path" for y in range(0, -6, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        remaining_school = [
            FishShadow(cx=380.0, cy=330.0, area_px=900, peak_contrast=75.0, box=(350, 310, 60, 40), dist_to_player=275.0, is_gold=False, source="ai_fish"),
            FishShadow(cx=430.0, cy=300.0, area_px=920, peak_contrast=78.0, box=(400, 280, 60, 40), dist_to_player=242.0, is_gold=True, source="ai_gold"),
        ]
        wy_at_casts: list[float] = []

        def _detect_school(_frame) -> list[FishShadow]:
            if world.wy <= -0.8 and remaining_school:
                return list(remaining_school)
            return []

        def _fake_aim(_rt, _ad, _cv, _fv, **kwargs) -> AimResult:
            wy_at_casts.append(world.wy)
            t = kwargs["initial_target"]
            return AimResult("hit_cast", world.capture(), drop_xy=(int(t.cx), int(t.cy)))

        def _fake_reel(*_args, **_kwargs):
            remaining_school.pop(0)
            return CastCaught(name="鲫鱼")

        result = self._run_world(
            world,
            params={"route_end_mode": "stop", "max_catches": 2, "max_grid_steps": 50, "no_catch_stop_minutes": 0},
            fish_detector_fn=_detect_school,
            aim_side_effect=_fake_aim,
            reel_side_effect=_fake_reel,
        )
        self.assertTrue(result.succeeded)
        self.assertEqual(result.catches, 2)
        self.assertEqual(len(wy_at_casts), 2)
        # Both catches happened at the exact same spot via school chaining!
        self.assertAlmostEqual(wy_at_casts[0], wy_at_casts[1], places=3)

    def test_approach_shore_airwall_stops_on_stall_and_returns_to_white_line(self) -> None:
        # 1. Verify air-wall stall stops immediately after 1 pulse when frame stops shifting.
        cells = {(0, y): "path" for y in range(0, -6, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, -2.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        # A visible left bank authorizes the step; ground motion determines whether it moved.
        bank = _right_bank(735)
        bank.water_mask[:] = np.fliplr(bank.water_mask).copy()
        static_frame = world.capture()
        fish = FishShadow(
            cx=340.0, cy=360.0, area_px=900, peak_contrast=74.0,
            box=(310, 340, 60, 40), dist_to_player=316.0, is_gold=False, source="ai_fish",
        )
        with patch.object(world, "capture", return_value=static_frame):
            res = ilf._approach_shore_airwall(
                world,
                world,
                fish,
                static_frame,
                detect_fish=lambda _f: [fish],
                plan_line_fn=plan_white_line_contour_2d,
                target_quality="all",
                skip_zones=[],
                water_mask=bank.water_mask, segment_frame=lambda _: bank,
            )
        # No motion on a single press can also mean a turn, not a confirmed air-wall.
        self.assertFalse(res.hit_airwall)
        self.assertEqual(len(world.key_holds), 1)
        self.assertEqual(res.moved_pulses, 0)
        self.assertEqual(res.keys, ("left",))
        self.assertIsNotNone(res.target)

        # 2. Verify free shore step moves left off the white line and `_return_to_white_line` steps back.
        world2 = _VirtualTileWorld(
            cells,
            start_xy=(0.0, -2.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        res2 = ilf._approach_shore_airwall(
            world2,
            world2,
            fish,
            world2.capture(),
            detect_fish=lambda _f: [fish],
            plan_line_fn=plan_white_line_contour_2d,
            target_quality="all",
            skip_zones=[],
            water_mask=bank.water_mask, segment_frame=lambda _: bank,
        )
        self.assertGreater(res2.moved_pulses, 0)
        self.assertLess(world2.wx, -0.3)
        ilf._return_to_white_line(
            world2,
            world2,
            res2,
            plan_line_fn=plan_white_line_contour_2d,
            skip_zones=[],
        )
        self.assertGreater(world2.wx, -0.5)

        # 3. A turn in place consumes the one step; verify the fish instead of pressing again.
        world3 = _VirtualTileWorld(
            cells,
            start_xy=(0.0, -2.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        with patch.object(ilf, "_measure_ground_shift_px", return_value=(0.0, 0.0)):
            res3 = ilf._approach_shore_airwall(
                world3,
                world3,
                fish,
                world3.capture(),
                detect_fish=lambda _f: [fish],
                plan_line_fn=plan_white_line_contour_2d,
                target_quality="all",
                skip_zones=[],
                water_mask=bank.water_mask, segment_frame=lambda _: bank,
            )
        self.assertEqual(world3.key_holds, [(ord("A"), ilf.SHORE_APPROACH_PULSE_S)])
        self.assertFalse(res3.hit_airwall)
        self.assertEqual(res3.moved_pulses, 0)
        self.assertEqual(res3.target, fish)

    def test_bobber_ripple_requires_visible_water_not_cap_or_glare(self) -> None:
        import cv2

        for scale in (1, 2):
            center = (160 * scale, 180 * scale)
            frame = np.zeros((720 * scale, 320 * scale, 3), dtype=np.uint8)
            water = np.full((720, 320), 255, dtype=np.uint8)
            cv2.circle(frame, center, 12 * scale, (255, 255, 255), -1)
            self.assertFalse(detect_inland_bobber_ripple(frame, water, center))
            cv2.circle(frame, center, 30 * scale, (210, 220, 225), 5 * scale)
            self.assertTrue(detect_inland_bobber_ripple(frame, water, center))
            self.assertFalse(detect_inland_bobber_ripple(frame, water * 0, center))
            self.assertFalse(detect_inland_bobber_ripple(frame, None, center))
            frame.fill(220)
            self.assertFalse(detect_inland_bobber_ripple(frame, water, center))

    def test_bobber_ripple_preempts_escape_only_for_current_cast(self) -> None:
        import cv2

        center = (850, 350)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        water = np.full(frame.shape[:2], 255, dtype=np.uint8)
        seg = InlandSegResult(white_line_mask=water * 0, water_mask=water, white_line_px=0, water_px=water.size)
        cv2.circle(frame, center, 10, (225, 225, 225), 2)
        cv2.circle(frame, center, 7, (50, 75, 195), -1)
        ripple = frame.copy()
        cv2.circle(ripple, center, 30, (220, 220, 220), 5)
        far = FishShadow(cx=1060.0, cy=350.0, area_px=900, peak_contrast=75.0, box=(1020, 325, 80, 50),
                         dist_to_player=420.0, is_gold=False, source="ai_fish")
        for at in (1.5, 3.5, None):
            with self.subTest(ripple_at=at):
                check, reset = ilf._make_inland_escape_checker(lambda _: [far], center, segment_frame=lambda _: seg)
                self.assertFalse(check(ripple, 0.25, 0.0))  # initial splash
                for t in (1.5, 2.7, 3.1, 3.5):
                    self.assertEqual(check(ripple if t == at else frame, t, 0.0), at is None and t == 3.5)
                if at is not None:
                    reset()  # clearing a popup does not start a new cast
                    for t in (7.6, 8.0, 8.4, 12.0, 13.0, 14.0):
                        self.assertFalse(check(frame, t, 0.0))

    def test_grazed_cast_escape_checker_triggers_fast_and_recasts_once(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        drop_xy = (850, 400)

        # 1. Fish visibly grazed and swimming away (144px -> 150px -> 157px) triggers fast escape (~3.3s).
        drifting_seq = iter([
            [FishShadow(cx=992.0, cy=425.0, area_px=900, peak_contrast=75.0, box=(950, 400, 80, 50), dist_to_player=352.0, is_gold=False, source="ai_fish")],
            [FishShadow(cx=980.0, cy=475.0, area_px=900, peak_contrast=75.0, box=(940, 450, 80, 50), dist_to_player=340.0, is_gold=False, source="ai_fish")],
            [FishShadow(cx=955.0, cy=517.0, area_px=900, peak_contrast=75.0, box=(915, 492, 80, 50), dist_to_player=329.0, is_gold=False, source="ai_fish")],
        ])
        chk, _ = ilf._make_inland_escape_checker(lambda _f: next(drifting_seq), drop_xy)
        self.assertFalse(chk(frame, 102.7, 100.0))
        self.assertFalse(chk(frame, 103.1, 100.0))
        self.assertTrue(chk(frame, 103.5, 100.0))

        # 2. Fish actively swimming closer toward bobber (155px -> 130px -> 105px) must NOT falsely escape.
        approaching_seq = iter([
            [FishShadow(cx=1005.0, cy=400.0, area_px=900, peak_contrast=75.0, box=(965, 375, 80, 50), dist_to_player=365.0, is_gold=False, source="ai_fish")],
            [FishShadow(cx=980.0, cy=400.0, area_px=900, peak_contrast=75.0, box=(940, 375, 80, 50), dist_to_player=340.0, is_gold=False, source="ai_fish")],
            [FishShadow(cx=955.0, cy=400.0, area_px=900, peak_contrast=75.0, box=(915, 375, 80, 50), dist_to_player=315.0, is_gold=False, source="ai_fish")],
        ])
        chk2, _ = ilf._make_inland_escape_checker(lambda _f: next(approaching_seq), drop_xy)
        self.assertFalse(chk2(frame, 102.7, 100.0))
        self.assertFalse(chk2(frame, 103.1, 100.0))
        self.assertFalse(chk2(frame, 103.5, 100.0))

        # 3. Empty detection frame respects extended grace period (11.5s + 5 streaks) so biting fish aren't yanked early,
        #    and skips empty retraction completely if water segmentation collapsed.
        chk3, _ = ilf._make_inland_escape_checker(lambda _f: [], drop_xy)
        self.assertFalse(chk3(frame, 105.5, 100.0))
        self.assertFalse(chk3(frame, 110.0, 100.0))
        self.assertFalse(chk3(frame, 111.6, 100.0))
        self.assertFalse(chk3(frame, 112.0, 100.0))
        self.assertFalse(chk3(frame, 112.4, 100.0))
        self.assertFalse(chk3(frame, 112.8, 100.0))
        self.assertTrue(chk3(frame, 113.2, 100.0))

        collapsed_seg = InlandSegResult(
            white_line_mask=np.zeros((720, 1280), dtype=np.uint8),
            water_mask=np.zeros((720, 1280), dtype=np.uint8),
            white_line_px=0,
            water_px=3000,
        )
        chk_col, _ = ilf._make_inland_escape_checker(
            lambda _f: [],
            drop_xy,
            segment_frame=lambda _f: collapsed_seg,
            detect_fish_with_water=lambda _f, _w: [],
        )
        for t in (112.0, 112.5, 113.0, 113.5, 114.0, 114.5):
            self.assertFalse(chk_col(frame, t, 100.0))

        # 4. Bogus drifted drop_xy on top of a far fish is overridden by the real floating bobber in water_mask,
        #    while a pinkish sleeve cuff sitting on the shore edge (water only on one side) is rejected.
        bobber_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        bobber_frame[180:600, 620:1150] = (90, 120, 50)  # green pond water
        wm = np.zeros((720, 1280), dtype=np.uint8)
        wm[180:600, 620:1150] = 255
        import cv2
        # Sleeve cuff on left bank edge (x=622, water only on right side) -> rejected!
        sleeve_only = bobber_frame.copy()
        cv2.circle(sleeve_only, (622, 360), 14, (225, 225, 225), 2)
        cv2.circle(sleeve_only, (622, 360), 7, (50, 75, 195), -1)
        self.assertIsNone(detect_inland_bobber(sleeve_only, wm))
        # Draw white water ripple + red bobber cap surrounded by water at (748, 332) -> detected!
        cv2.circle(bobber_frame, (748, 332), 14, (225, 225, 225), 2)
        cv2.circle(bobber_frame, (748, 332), 7, (50, 75, 195), -1)
        self.assertIsNotNone(detect_inland_bobber(bobber_frame, wm))
        self.assertIsNone(detect_inland_bobber(frame, wm))

        fake_seg = InlandSegResult(
            white_line_mask=np.zeros((720, 1280), dtype=np.uint8),
            water_mask=wm,
            white_line_px=0,
            water_px=int(np.count_nonzero(wm)),
        )
        far_fish = [FishShadow(cx=1118.0, cy=427.0, area_px=2000, peak_contrast=87.0, box=(1075, 406, 86, 43), dist_to_player=480.0, is_gold=False, source="ai_fish")]
        chk_bob, _ = ilf._make_inland_escape_checker(
            lambda _f: far_fish,
            (1115, 425),  # bogus false-positive drop_xy right on top of the far fish!
            segment_frame=lambda _f: fake_seg,
            detect_fish_with_water=lambda _f, _w: far_fish,
        )
        # Check 1 records pending bobber (still on drop_xy); Check 2 confirms static bobber -> switches to (748, 332);
        # Checks 2, 3, 4 see far_fish 382px away from real bobber -> triggers escape!
        self.assertFalse(chk_bob(bobber_frame, 102.7, 100.0))
        self.assertFalse(chk_bob(bobber_frame, 103.1, 100.0))
        self.assertFalse(chk_bob(bobber_frame, 103.5, 100.0))
        self.assertTrue(chk_bob(bobber_frame, 103.9, 100.0))

        # 5. Stale fish lingering at 90px away retracts after ESCAPE_STALE_CHECK_AFTER_S (7.5s).
        lingering = [FishShadow(cx=940.0, cy=400.0, area_px=900, peak_contrast=75.0, box=(910, 380, 60, 40), dist_to_player=300.0, is_gold=False, source="ai_fish")]
        chk_stale, _ = ilf._make_inland_escape_checker(lambda _f: lingering, drop_xy)
        self.assertFalse(chk_stale(frame, 103.0, 100.0))
        self.assertFalse(chk_stale(frame, 107.6, 100.0))
        self.assertFalse(chk_stale(frame, 108.0, 100.0))
        self.assertTrue(chk_stale(frame, 108.4, 100.0))

        # 6. End-to-end: CastEscaped triggers an immediate recast and catches on the 2nd cast.
        cells = {(0, y): "path" for y in range(0, -5, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        cast_count = [0]
        caught_once = [False]

        def _detect(_f) -> list[FishShadow]:
            if caught_once[0]:
                return []
            if -2.5 <= world.wy <= -0.8:
                # Fish swam ~120px away after grazed cast but remains inside recast search radius.
                cx = 920.0 if cast_count[0] == 0 else 960.0
                cy = 360.0 if cast_count[0] == 0 else 440.0
                return [
                    FishShadow(
                        cx=cx, cy=cy, area_px=950, peak_contrast=74.0,
                        box=(int(cx - 30), int(cy - 20), 60, 40), dist_to_player=300.0, is_gold=False, source="ai_fish",
                    )
                ]
            return []

        def _fake_reel(*_a, **_kw):
            cast_count[0] += 1
            if cast_count[0] == 1:
                return CastEscaped(frame=None)
            snapshot = save.call_args.kwargs
            self.assertEqual(snapshot["status"], "running")
            self.assertEqual((snapshot["casts"], snapshot["catches"]), (1, 0))
            self.assertEqual((snapshot["escaped"], snapshot["timeouts"]), (1, 0))
            caught_once[0] = True
            return CastCaught(name="青鱼", rarity="green")

        with patch("maapetit.agent.fishing_stats.try_upsert_fishing_session", return_value=True) as save:
            res = self._run_world(
                world,
                params={"route_end_mode": "stop", "max_grid_steps": 50, "approach_shore": False},
                fish_detector_fn=_detect,
                aim_side_effect=lambda *_a, **_kw: AimResult("hit_cast", world.capture(), drop_xy=(850, 400)),
                reel_side_effect=_fake_reel,
            )
        self.assertEqual(save.call_args.kwargs["escaped"], 1)
        self.assertEqual(save.call_args.kwargs["timeouts"], 0)
        self.assertTrue(res.succeeded)
        self.assertEqual(res.casts, 2)
        self.assertEqual(res.catches, 1)

    def _start_on_pond_frame(self, frame, line, water):
        world = _VirtualTileWorld({}, route_style="line", axe_equipped=True)
        seg = InlandSegResult(line, water, int(np.count_nonzero(line)), int(np.count_nonzero(water)),
                              soil_mask=np.zeros_like(line))
        with (
            _patrol_clock(world),
            patch.object(world, "capture", return_value=frame),
            patch.object(ilf, "game_hour_now", return_value=12.0),
        ):
            result = self._run_world(
                world,
                params={"align_camera": False, "enable_sprint": False, "max_grid_steps": 1},
                fish_detector_fn=lambda _: [],
                aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"),
                inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: seg),
            )
        return result.stop_reason, world.forward_yaws

    def test_pond_line_recovery_when_segmentation_misses_the_forward_track(self) -> None:
        empty = np.zeros((720, 1280), np.uint8)
        rear = empty.copy()
        rear[470:, 632:648] = 255
        distant = empty.copy()
        distant[100:250, 155:175] = 255
        for scene, mask, grass, road, ribbon in (
            ("shadow", empty, (24, 71, 30), (19, 44, 79), (123, 127, 130)),
            ("dark blue", empty, (18, 52, 22), (31, 26, 28), (90, 70, 54)),
            ("night", empty, (40, 37, 7), (24, 22, 20), (117, 87, 57)),
            ("rear only", rear, (73, 68, 13), (44, 40, 38), (214, 159, 105)),
            ("distant only", distant, (45, 130, 55), (35, 80, 145), (225, 232, 238)),
        ):
            with self.subTest(scene=scene):
                frame = np.full((720, 1280, 3), grass, np.uint8)
                frame[:, 602:679] = road
                frame[:, 632:649] = ribbon
                if scene == "shadow":
                    frame[270:465, 575:705] = (35, 105, 92)  # A little taller than the default sprite mask.
                self.assertEqual(self._start_on_pond_frame(frame, mask, empty), ("max_steps_reached", [0.0]))

    def test_dim_pond_recovers_low_contrast_shoulders_and_short_ai_stub(self) -> None:
        empty = np.zeros((720, 1280), np.uint8)
        stub = empty.copy()
        stub[249:306, 632:649] = 255
        for name, mask in (("missing", empty), ("stub", stub)):
            with self.subTest(scene=name), patch.object(ilf, "game_hour_now", return_value=12.0):
                frame = np.full((720, 1280, 3), (48, 47, 34), np.uint8)
                frame[:, 602:679] = (43, 41, 37)
                frame[:, 632:649] = (120, 100, 80)
                seg = InlandSegResult(mask, empty, int(np.count_nonzero(mask)), 0)
                plan = ilf._plan_pond_line(frame, seg, 0)
                self.assertTrue(plan.found and not plan.at_dead_end)
                self.assertGreater(plan.reach_px, 300)
                self.assertAlmostEqual(plan.bearing_deg, 0.0, delta=2)
        # The ribbon alone is not a road. Neither are reflections in adjacent water.
        frame[:, 602:632] = frame[:, 649:679] = (48, 47, 34)
        self.assertFalse(np.any(extract_soil_sandwich_white_line(frame)))
        frame[:, 602:632] = frame[:, 649:679] = (43, 41, 37)
        water = empty.copy()
        water[:, 620:665] = 255
        self.assertFalse(np.any(extract_soil_sandwich_white_line(frame, water_mask=water)))

    def test_pond_recovers_warm_road_and_occluded_inline_route(self) -> None:
        empty = np.zeros((720, 1280), np.uint8)
        parallel = empty.copy()
        parallel[:, 832:849] = 255
        for scene, mask, grass, road, ribbon, top in (
            ("warm", empty, (44, 61, 30), (31, 53, 72), (120, 149, 175), 310),
            ("occluded", empty, (24, 71, 30), (19, 44, 79), (104, 107, 110), 250),
            ("wrong lane", parallel, (24, 71, 30), (19, 44, 79), (104, 107, 110), 310),
        ):
            with self.subTest(scene=scene):
                frame = np.full((720, 1280, 3), grass, np.uint8)
                frame[:, 602:679] = road
                frame[:, 632:649] = ribbon
                frame[top:465, 575:705] = (35, 105, 92)
                self.assertEqual(self._start_on_pond_frame(frame, mask, empty), ("max_steps_reached", [0.0]))
                if scene == "occluded":
                    frame[465:] = grass  # No matching rear track to justify a longer hidden span.
                    self.assertEqual(self._start_on_pond_frame(frame, mask, empty), ("no_start_line", []))

    def test_pond_short_gap_needs_aligned_ribbons_and_continuous_soil(self) -> None:
        rear = np.zeros((720, 1280), np.uint8)
        rear[470:, 632:649] = 255
        for scene in ("shadow", "grass", "water", "missing tile", "offset"):
            with self.subTest(scene=scene):
                frame = np.full((720, 1280, 3), (24, 71, 30), np.uint8)
                frame[:, 602:679] = (19, 44, 79)
                frame[:, 632:649] = (104, 107, 110)
                top = 170 if scene == "missing tile" else 221
                frame[top:245, 630:650] = (19, 44, 79)
                water = np.zeros_like(rear)
                if scene == "water":
                    water[top:245, 600:680] = 255
                elif scene == "grass":
                    frame[top:245, 600:680] = (24, 71, 30)
                elif scene == "offset":
                    frame[:top] = np.roll(frame[:top], 45, axis=1)
                result, _ = self._start_on_pond_frame(frame, rear, water)
                self.assertEqual(result, "max_steps_reached" if scene == "shadow" else "no_start_line")

    def test_pond_line_recovery_rejects_water_parallel_track_and_real_end(self) -> None:
        rear = np.zeros((720, 1280), np.uint8)
        rear[470:, 632:648] = 255
        for scene, x, start_y in (
            ("water", 640, 0), ("parallel", 840, 0), ("end", 640, 470), ("glint", 640, 470),
        ):
            with self.subTest(scene=scene):
                frame = np.full((720, 1280, 3), (45, 130, 55), np.uint8)
                frame[start_y:, x - 38:x + 39] = (35, 80, 145)
                frame[start_y:, x - 8:x + 9] = (225, 232, 238)
                water = np.zeros_like(rear)
                if scene == "water":
                    water[:450, 590:690] = 255
                if scene == "glint":
                    frame[248:306, 602:679] = (35, 80, 145)
                    frame[248:306, 632:649] = (225, 232, 238)
                self.assertEqual(self._start_on_pond_frame(frame, rear, water), ("no_start_line", []))

    def test_no_start_line_stops_cleanly(self) -> None:
        world = _VirtualTileWorld({}, start_xy=(0.0, 0.0), axe_equipped=True, route_style="line")
        result = self._run_world(
            world,
            params={"route_end_mode": "stop"},
            fish_detector_fn=lambda _f: [],
            aim_side_effect=lambda *_a, **_kw: AimResult("cancelled", None),
        )
        self.assertFalse(result.succeeded)
        self.assertEqual(result.stop_reason, "no_start_line")

    def test_task_pipeline_and_action_wiring(self) -> None:
        fishing_cfg = json.loads((ROOT / "tasks" / "Fishing.json").read_text(encoding="utf-8"))
        zh_i18n = json.loads((ROOT / "resource" / "i18n" / "zh_cn.json").read_text(encoding="utf-8"))
        en_i18n = json.loads((ROOT / "resource" / "i18n" / "en_us.json").read_text(encoding="utf-8"))
        tasks_by_name = {t["name"]: t for t in fishing_cfg["task"]}
        self.assertIn("fishing_inland_lake", tasks_by_name)
        self.assertEqual(tasks_by_name["fishing_inland_lake"]["entry"], "MaaPetit_InlandLakeFishing")
        self.assertIn("InlandLakeFishing_CastStrategy", tasks_by_name["fishing_inland_lake"]["option"])
        self.assertIn("InlandLakeFishing_IntervalNotify", tasks_by_name["fishing_inland_lake"]["option"])
        self.assertIn("InlandLakeFishing_EnableSprint", tasks_by_name["fishing_inland_lake"]["option"])
        self.assertIn("InlandLakeFishing_SunHours", tasks_by_name["fishing_inland_lake"]["option"])
        self.assertIn("InlandLakeFishing_AutoRadiantScreenshot", tasks_by_name["fishing_inland_lake"]["option"])

        notify_opt = fishing_cfg["option"]["InlandLakeFishing_IntervalNotify"]
        self.assertEqual(notify_opt["type"], "switch")
        self.assertEqual(notify_opt["default_case"], "No")
        notify_cases = {c["name"]: c for c in notify_opt["cases"]}
        self.assertEqual(notify_cases["Yes"]["option"], ["InlandLakeFishing_IntervalMinutes"])
        minutes_opt = fishing_cfg["option"]["InlandLakeFishing_IntervalMinutes"]
        self.assertEqual(minutes_opt["type"], "input")
        self.assertEqual(minutes_opt["inputs"][0]["name"], "minutes")
        self.assertEqual(minutes_opt["inputs"][0]["default"], "30")
        self.assertEqual(minutes_opt["inputs"][0]["verify"], "^[1-9][0-9]{0,3}$")
        for ref in (
            notify_opt["label"],
            notify_opt["description"],
            minutes_opt["label"],
            minutes_opt["inputs"][0]["label"],
            minutes_opt["inputs"][0]["pattern_msg"],
        ):
            self.assertTrue(ref.startswith("$"))
            key = ref[1:]
            self.assertIn(key, zh_i18n)
            self.assertIn(key, en_i18n)

        sprint_opt = fishing_cfg["option"]["InlandLakeFishing_EnableSprint"]
        self.assertEqual(sprint_opt["type"], "switch")
        self.assertEqual(sprint_opt["default_case"], "Yes")
        sprint_cases = {c["name"]: c for c in sprint_opt["cases"]}
        self.assertIs(
            sprint_cases["Yes"]["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"]["enable_sprint"],
            True,
        )
        self.assertIs(
            sprint_cases["No"]["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"]["enable_sprint"],
            False,
        )
        for ref in (sprint_opt["label"], sprint_opt["description"]):
            self.assertTrue(ref.startswith("$"))
            key = ref[1:]
            self.assertIn(key, zh_i18n)
            self.assertIn(key, en_i18n)

        shot_opt = fishing_cfg["option"]["InlandLakeFishing_AutoRadiantScreenshot"]
        self.assertEqual(shot_opt["type"], "switch")
        self.assertEqual(shot_opt["default_case"], "No")
        shot_cases = {c["name"]: c for c in shot_opt["cases"]}
        self.assertEqual(
            shot_cases["Yes"]["option"],
            ["InlandLakeFishing_RadiantScreenshotDir", "InlandLakeFishing_RadiantScreenshotMaskUid"],
        )
        self.assertIs(
            shot_cases["Yes"]["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"]["auto_radiant_screenshot"],
            True,
        )
        self.assertIs(
            shot_cases["No"]["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"]["auto_radiant_screenshot"],
            False,
        )

        dir_opt = fishing_cfg["option"]["InlandLakeFishing_RadiantScreenshotDir"]
        self.assertEqual(dir_opt["type"], "input")
        self.assertEqual(dir_opt["inputs"][0]["input_type"], "directory")
        self.assertEqual(dir_opt["inputs"][0]["placeholder"], "config/fishing_screenshots")
        self.assertEqual(
            dir_opt["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"]["radiant_screenshot_dir"],
            "{directory}",
        )

        mask_opt = fishing_cfg["option"]["InlandLakeFishing_RadiantScreenshotMaskUid"]
        self.assertEqual(mask_opt["type"], "switch")
        self.assertEqual(mask_opt["default_case"], "Yes")
        mask_cases = {c["name"]: c for c in mask_opt["cases"]}
        self.assertIs(
            mask_cases["Yes"]["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"]["radiant_screenshot_mask_uid"],
            True,
        )
        self.assertIs(
            mask_cases["No"]["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"]["radiant_screenshot_mask_uid"],
            False,
        )

        for opt in (shot_opt, dir_opt, mask_opt):
            for ref in (opt["label"], opt["description"]):
                self.assertTrue(ref.startswith("$"))
                key = ref[1:]
                self.assertIn(key, zh_i18n)
                self.assertIn(key, en_i18n)

        cast_opt = fishing_cfg["option"]["InlandLakeFishing_CastStrategy"]
        self.assertEqual(cast_opt["type"], "select")
        self.assertEqual(cast_opt["default_case"], DEFAULT_COASTAL_CAST_STRATEGY)
        case_names: list[str] = []
        i18n_refs = [cast_opt["label"], cast_opt["description"]]
        for case in cast_opt["cases"]:
            name = case["name"]
            case_names.append(name)
            self.assertIn(name, COASTAL_CAST_STRATEGY_SPECS)
            override = case["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"]
            self.assertEqual(override["cast_strategy"], name)
            i18n_refs.append(case["label"])
        self.assertEqual(case_names, list(COASTAL_CAST_STRATEGY_SPECS))
        for ref in i18n_refs:
            self.assertTrue(ref.startswith("$"))
            key = ref[1:]
            self.assertIn(key, zh_i18n)
            self.assertIn(key, en_i18n)

        from maapetit.agent.inland_ai import DEFAULT_INLAND_LINE_MODEL, INLAND_LINE_MODEL_KEYS

        line_model_opt = fishing_cfg["option"]["InlandLakeFishing_LineModel"]
        self.assertEqual(line_model_opt["type"], "select")
        self.assertEqual(line_model_opt["default_case"], DEFAULT_INLAND_LINE_MODEL)
        lm_names = [c["name"] for c in line_model_opt["cases"]]
        self.assertEqual(lm_names, list(INLAND_LINE_MODEL_KEYS))
        lm_i18n_refs = [line_model_opt["label"], line_model_opt["description"]]
        for case in line_model_opt["cases"]:
            override = case["pipeline_override"]["MaaPetit_InlandLakeFishing"]["custom_action_param"]
            self.assertEqual(override["line_model"], case["name"])
            lm_i18n_refs.append(case["label"])
        for ref in lm_i18n_refs:
            self.assertTrue(ref.startswith("$"))
            key = ref[1:]
            self.assertIn(key, zh_i18n)
            self.assertIn(key, en_i18n)

        common_pipe = json.loads((ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8"))
        self.assertIn("MaaPetit_InlandLakeFishing", common_pipe)
        param = common_pipe["MaaPetit_InlandLakeFishing"]["custom_action_param"]
        self.assertEqual(common_pipe["MaaPetit_InlandLakeFishing"]["custom_action"], "maapetit.inland_lake_fishing")
        self.assertEqual(param["cast_strategy"], DEFAULT_COASTAL_CAST_STRATEGY)
        self.assertEqual(param["line_model"], DEFAULT_INLAND_LINE_MODEL)
        self.assertIs(param["enable_sprint"], True)
        self.assertEqual((param["sunrise"], param["sunset"]), ("07:00", "16:00"))

        main_src = (ROOT / "src" / "maapetit" / "agent" / "main.py").read_text(encoding="utf-8")
        self.assertIn("import maapetit.agent.action.inland_lake_fishing", main_src)
        self.assertTrue(issubclass(InlandLakeFishingAction, object))
        self.assertEqual(ilf._normalize_route_end_mode("stop"), "stop")
        self.assertEqual(ilf._normalize_route_end_mode("anything_else"), "turnaround")
        self.assertIn("inland_lake", VALID_MODES)
        stop_pol = parse_fishing_stop_policy({"max_catches": 12}, mode="inland_lake")
        self.assertEqual(stop_pol.mode, "inland_lake")
        self.assertEqual(stop_pol.effective_target_catches, 12)

    def test_patrol_step_respects_enable_sprint_flag(self) -> None:
        straight_plan = LineContour2DPlan(
            found=True,
            at_dead_end=False,
            bearing_deg=2.0,
            preview_bearing_deg=4.0,
            dist_to_line_px=10.0,
            reach_px=320.0,
            rear_px=1200,
            mask_px=12000,
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        runtime = SimpleNamespace(stopped=False, controller=None, log=lambda *a, **kw: None, sleep=lambda *a, **kw: None)
        adapter = SimpleNamespace(
            generation=0,
            bindings=SimpleNamespace(get=lambda _name: SimpleNamespace(kind="key")),
            check=lambda: None,
            _down=lambda _b: None,
            wait=lambda _s, restore=False: None,
        )

        def _collect_sprint_wants(enable_sprint: bool) -> list[bool]:
            patrol = ilf._ContinuousLinePatrol(plan_fn=lambda _img: straight_plan)
            wants: list[bool] = []

            def _fake_sync(_rt, _ad, _fr, _now, *, want: bool) -> bool:
                wants.append(want)
                patrol.currently_sprinting = want
                return False

            patrol.sync_sprint = _fake_sync  # type: ignore[method-assign]
            for tick in range(5):
                status, _ = patrol.step(
                    runtime,
                    adapter,
                    frame,
                    straight_plan,
                    now=float(tick),
                    align_camera=False,
                    loop_at_end=True,
                    brake=False,
                    tracking_fish=False,
                    scan_started=float(tick),
                    enable_sprint=enable_sprint,
                )
                self.assertEqual(status, "moved")
            return wants

        self.assertEqual(_collect_sprint_wants(False), [False, False, False, False, False])
        self.assertTrue(any(_collect_sprint_wants(True)))


class _PopupVisionStub:
    """Configurable HUD vision stub supporting opaque and blurred-rod-occluded modal frames."""

    bite_ready = True
    tool_tab_ready = True
    rod_action_ready = True

    def __init__(
        self,
        *,
        idle_frames: set[int] | None = None,
        blurred_frames: set[int] | None = None,
    ) -> None:
        self._idle_ids: set[int] = set() if idle_frames is None else set(idle_frames)
        self._blurred_ids: set[int] = set() if blurred_frames is None else set(blurred_frames)

    def is_tool_visible(self, frame, _runtime=None, **_kw) -> bool:
        fid = id(frame)
        return fid in self._idle_ids or fid in self._blurred_ids

    def is_fishing_rod_equipped(self, frame, _runtime=None) -> bool:
        return id(frame) in self._idle_ids

    def is_fishing_rod_active(self, _frame, _runtime=None) -> bool:
        return False


class _PopupReplayRuntime:
    """Minimal replay runtime driving real `dismiss_fishing_blocking_popup` & `recover_unknown_fishing_overlay`."""

    stopped = False
    capture_vertical_scale = 1.0
    controller = None

    def __init__(self, frame_fn, ocr_fn, on_click=None) -> None:
        self._frame_fn = frame_fn
        self._ocr_fn = ocr_fn
        self._on_click = on_click
        self.clicks: list[tuple[int, int, bool]] = []
        self.keys: list[object] = []
        self.logs: list[str] = []
        self.diagnostics: list[tuple[str, str]] = []
        self.sleeps: list[float] = []

    def capture(self):
        return self._frame_fn()

    def ocr(self, *, roi, frame):
        return self._ocr_fn(roi=roi, frame=frame)

    def find_text(self, *_a, **_kw):
        return None

    def click(self, x: int, y: int, *, post_delay: float = 0.0, hold_alt: bool = False) -> bool:
        del post_delay
        self.clicks.append((int(x), int(y), bool(hold_alt)))
        if self._on_click is not None:
            self._on_click(int(x), int(y), bool(hold_alt))
        return True

    def press_key(self, key, *, post_delay: float = 0.0) -> None:
        del post_delay
        self.keys.append(key)

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))

    def log(self, message: str, **_kwargs) -> None:
        self.logs.append(message)

    def diagnostic(self, event: str, detail: str = "") -> None:
        self.diagnostics.append((event, detail))


class _PopupAdapterStub:
    def __init__(self) -> None:
        self.bindings = SimpleNamespace(get=lambda _name: SimpleNamespace(kind="key", code=0x57))
        self.released = 0

    def foreground(self) -> bool:
        return True

    def check(self) -> None:
        return None

    def _down(self, _b) -> None:
        return None

    def _up(self, _b) -> None:
        self.released += 1

    def release_key(self, _code: int) -> None:
        self.released += 1

    def release_mouse(self, _code: int) -> None:
        self.released += 1

    def wait(self, _s: float, restore: bool = False) -> None:
        del restore

    def release(self) -> None:
        self.released += 1


class InlandLakeBlockingPopupTests(unittest.TestCase):
    def _make_patrol(self, pitch_calls: list[int]) -> ilf._ContinuousLinePatrol:
        patrol = ilf._ContinuousLinePatrol(
            plan_fn=lambda _img: LineContour2DPlan(
                found=True,
                at_dead_end=False,
                bearing_deg=0.0,
                preview_bearing_deg=0.0,
                dist_to_line_px=0.0,
                reach_px=300.0,
                rear_px=800,
                mask_px=8000,
            ),
            camera_move_fn=lambda *_a, **_kw: True,
        )
        patrol.walking = True
        patrol.missing_ticks = 5

        def _fake_restore(_rt, _ad) -> None:
            pitch_calls.append(1)

        patrol.restore_pitch_quick = _fake_restore  # type: ignore[method-assign]
        patrol.sync_sprint = lambda *_a, **_kw: False  # type: ignore[method-assign]
        return patrol

    def test_patrol_guard_dismisses_monthly_and_season_cards_with_defer_flag(self) -> None:
        card_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        reward_frame = np.full((720, 1280, 3), 48, dtype=np.uint8)
        idle_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        stage = ["card"]

        card_modal = [
            OCRHit("种星月卡每日福利", (360, 220, 210, 30)),
            OCRHit("季卡每日赠礼", (690, 220, 180, 30)),
        ]
        card_prompt = [OCRHit("点击任意处领取奖励", (520, 620, 220, 30))]
        reward_modal = [OCRHit("获得物品", (550, 180, 160, 35))]
        reward_prompt = [OCRHit("点击屏幕继续", (555, 640, 170, 32))]

        def _ocr(*, roi, frame):
            if frame is card_frame:
                return {
                    BLOCKING_MODAL_ROI: card_modal,
                    BLOCKING_PROMPT_ROI: card_prompt,
                    FULL_ROI: card_modal + card_prompt,
                }.get(roi, [])
            if frame is reward_frame:
                return {
                    BLOCKING_MODAL_ROI: reward_modal,
                    BLOCKING_PROMPT_ROI: reward_prompt,
                    FULL_ROI: reward_modal + reward_prompt,
                }.get(roi, [])
            return []

        def _on_click(_x: int, _y: int, _hold_alt: bool) -> None:
            if stage[0] == "card":
                stage[0] = "reward"
            elif stage[0] == "reward":
                stage[0] = "idle"

        def _capture():
            return {"card": card_frame, "reward": reward_frame, "idle": idle_frame}[stage[0]]

        rt = _PopupReplayRuntime(_capture, _ocr, on_click=_on_click)
        adapter = _PopupAdapterStub()
        pitch_calls: list[int] = []
        patrol = self._make_patrol(pitch_calls)
        vision = _PopupVisionStub(idle_frames={id(idle_frame)})
        counters = ilf._SessionCounters()
        popup_state = ilf._PatrolPopupState()

        status, out_frame = ilf._guard_patrol_frame(
            rt,  # type: ignore[arg-type]
            adapter,  # type: ignore[arg-type]
            patrol,
            card_frame,
            f_vision=vision,  # type: ignore[arg-type]
            fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
            detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
            net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
            counters=counters,
            skip_zones=[],
            auto_eat=False,
            popup_state=popup_state,
        )

        self.assertEqual(status, "continue")
        self.assertIs(out_frame, idle_frame)
        self.assertFalse(patrol.walking)
        self.assertEqual(patrol.missing_ticks, 0)
        self.assertEqual(len(pitch_calls), 1)
        # First click targets the verified claim prompt center (630, 635), second clears the reward screen.
        self.assertEqual(rt.clicks[0], (630, 635, False))
        self.assertEqual(len(rt.clicks), 2)

    def test_patrol_guard_recovers_stacked_guide_over_monthly_card_via_unknown_overlay(self) -> None:
        stacked_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        card_frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
        idle_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        stage = ["stacked"]

        title = OCRHit("种星月卡每日福利", (460, 220, 210, 30))
        claim = OCRHit("点击空白处领取奖励", (520, 620, 220, 30))
        skip_btn = OCRHit("跳过", (1110, 642, 48, 25))

        def _ocr(*, roi, frame):
            if frame is stacked_frame:
                return {
                    BLOCKING_MODAL_ROI: [title],
                    BLOCKING_PROMPT_ROI: [claim],
                    FULL_ROI: [title, claim, skip_btn],
                }.get(roi, [])
            if frame is card_frame:
                return {
                    BLOCKING_MODAL_ROI: [title],
                    BLOCKING_PROMPT_ROI: [claim],
                    FULL_ROI: [title, claim],
                }.get(roi, [])
            return []

        def _on_click(x: int, y: int, hold_alt: bool) -> None:
            if stage[0] == "stacked" and (x, y) == (1134, 654) and hold_alt:
                stage[0] = "card"
            elif stage[0] == "card" and hold_alt:
                stage[0] = "idle"

        def _capture():
            return {"stacked": stacked_frame, "card": card_frame, "idle": idle_frame}[stage[0]]

        force_ocr_calls: list[bool] = []

        class _TrackingNetGuard:
            def check_and_recover(self, _rt, frame, **kwargs):
                from maapetit.agent.network_recovery import NetworkOk

                if kwargs.get("force_ocr"):
                    force_ocr_calls.append(True)
                return NetworkOk(frame=frame)

        rt = _PopupReplayRuntime(_capture, _ocr, on_click=_on_click)
        adapter = _PopupAdapterStub()
        pitch_calls: list[int] = []
        patrol = self._make_patrol(pitch_calls)
        vision = _PopupVisionStub(idle_frames={id(idle_frame)})
        counters = ilf._SessionCounters()
        popup_state = ilf._PatrolPopupState()

        # Ticks 1..11 defer stacked guide cleanly without walking/losing line or clicking monthly card early.
        for tick in range(1, 12):
            status, _ = ilf._guard_patrol_frame(
                rt,  # type: ignore[arg-type]
                adapter,  # type: ignore[arg-type]
                patrol,
                stacked_frame,
                f_vision=vision,  # type: ignore[arg-type]
                fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
                net_guard=_TrackingNetGuard(),  # type: ignore[arg-type]
                counters=counters,
                skip_zones=[],
                auto_eat=False,
                popup_state=popup_state,
            )
            self.assertEqual(status, "continue")
            self.assertEqual(popup_state.hidden_hud_miss_streak, tick)
            self.assertEqual(rt.clicks, [])

        # Tick 12 escalates to force-OCR network check + recover_unknown_fishing_overlay: skips guide then claims card.
        status, out_frame = ilf._guard_patrol_frame(
            rt,  # type: ignore[arg-type]
            adapter,  # type: ignore[arg-type]
            patrol,
            stacked_frame,
            f_vision=vision,  # type: ignore[arg-type]
            fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
            detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
            net_guard=_TrackingNetGuard(),  # type: ignore[arg-type]
            counters=counters,
            skip_zones=[],
            auto_eat=False,
            popup_state=popup_state,
        )
        self.assertEqual(status, "continue")
        self.assertIs(out_frame, idle_frame)
        self.assertEqual(force_ocr_calls, [True])
        self.assertEqual(rt.diagnostics, [("inland_hidden_hud_stuck", "主界面工具栏持续被未知界面遮挡")])
        self.assertEqual(rt.clicks, [(1134, 654, True), (640, 675, True)])
        self.assertEqual(popup_state.hidden_hud_miss_streak, 0)
        self.assertEqual(patrol.missing_ticks, 0)
        self.assertEqual(len(pitch_calls), 1)

    def test_patrol_guard_detects_translucent_blurred_monthly_card_and_stacked_guide(self) -> None:
        # Case A: Translucent monthly/season card where Tab remains visible (`is_idle_hud=True`)
        # while the crisp rod icon disappears (`is_fishing_rod_equipped=False`).
        blur_card = np.full((720, 1280, 3), 36, dtype=np.uint8)
        idle_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        stage = ["blur"]
        title = OCRHit("季卡每日赠礼", (490, 220, 180, 30))
        claim = OCRHit("点击空白处领取奖励", (520, 620, 220, 30))

        def _ocr_a(*, roi, frame):
            if frame is blur_card:
                return {
                    BLOCKING_MODAL_ROI: [title],
                    BLOCKING_PROMPT_ROI: [claim],
                    FULL_ROI: [title, claim],
                }.get(roi, [])
            return []

        rt_a = _PopupReplayRuntime(
            lambda: blur_card if stage[0] == "blur" else idle_frame,
            _ocr_a,
            on_click=lambda *_a: stage.__setitem__(0, "idle"),
        )
        pitch_a: list[int] = []
        patrol_a = self._make_patrol(pitch_a)
        vision_a = _PopupVisionStub(idle_frames={id(idle_frame)}, blurred_frames={id(blur_card)})
        state_a = ilf._PatrolPopupState()
        for expected_streak in (1, 2, 3):
            st, _ = ilf._guard_patrol_frame(
                rt_a,  # type: ignore[arg-type]
                _PopupAdapterStub(),  # type: ignore[arg-type]
                patrol_a,
                blur_card,
                f_vision=vision_a,  # type: ignore[arg-type]
                fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
                net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                counters=ilf._SessionCounters(),
                skip_zones=[],
                auto_eat=False,
                popup_state=state_a,
            )
            self.assertEqual(st, "continue")  # Do not walk through a translucent modal.
            self.assertEqual(state_a.blurred_rod_occluded_streak, expected_streak)
            self.assertEqual(rt_a.clicks, [])

        # 4th consecutive blurred-occluded frame triggers dismissal and restores pitch.
        st, out = ilf._guard_patrol_frame(
            rt_a,  # type: ignore[arg-type]
            _PopupAdapterStub(),  # type: ignore[arg-type]
            patrol_a,
            blur_card,
            f_vision=vision_a,  # type: ignore[arg-type]
            fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
            detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
            net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
            counters=ilf._SessionCounters(),
            skip_zones=[],
            auto_eat=False,
            popup_state=state_a,
        )
        self.assertEqual(st, "continue")
        self.assertIs(out, idle_frame)
        self.assertEqual(rt_a.clicks, [(630, 635, False)])
        self.assertEqual(state_a.blurred_rod_occluded_streak, 0)
        self.assertEqual(len(pitch_a), 1)

        # Case B: Translucent monthly card WITH stacked Skip guide escalates to full-screen recovery.
        blur_stacked = np.full((720, 1280, 3), 38, dtype=np.uint8)
        skip_btn = OCRHit("跳过", (1110, 642, 48, 25))
        stage_b = ["stacked"]

        def _ocr_b(*, roi, frame):
            if frame is blur_stacked:
                return {
                    BLOCKING_MODAL_ROI: [title],
                    BLOCKING_PROMPT_ROI: [claim],
                    FULL_ROI: [title, claim, skip_btn],
                }.get(roi, [])
            if frame is blur_card:
                return {
                    BLOCKING_MODAL_ROI: [title],
                    BLOCKING_PROMPT_ROI: [claim],
                    FULL_ROI: [title, claim],
                }.get(roi, [])
            return []

        def _on_click_b(x: int, y: int, hold_alt: bool) -> None:
            if stage_b[0] == "stacked" and (x, y) == (1134, 654) and hold_alt:
                stage_b[0] = "card"
            elif stage_b[0] == "card" and hold_alt:
                stage_b[0] = "idle"

        rt_b = _PopupReplayRuntime(
            lambda: {"stacked": blur_stacked, "card": blur_card, "idle": idle_frame}[stage_b[0]],
            _ocr_b,
            on_click=_on_click_b,
        )
        vision_b = _PopupVisionStub(
            idle_frames={id(idle_frame)},
            blurred_frames={id(blur_stacked), id(blur_card)},
        )
        state_b = ilf._PatrolPopupState(blurred_rod_occluded_streak=3)
        st_b, out_b = ilf._guard_patrol_frame(
            rt_b,  # type: ignore[arg-type]
            _PopupAdapterStub(),  # type: ignore[arg-type]
            self._make_patrol([]),
            blur_stacked,
            f_vision=vision_b,  # type: ignore[arg-type]
            fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
            detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
            net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
            counters=ilf._SessionCounters(),
            skip_zones=[],
            auto_eat=False,
            popup_state=state_b,
        )
        self.assertEqual(st_b, "continue")
        self.assertIs(out_b, idle_frame)
        self.assertEqual(rt_b.clicks, [(1134, 654, True), (640, 675, True)])

        # Case C: No modal text: stay stopped and recheck, with no speculative input.
        rt_c = _PopupReplayRuntime(lambda: blur_card, lambda **_: [])
        state_c = ilf._PatrolPopupState(blurred_rod_occluded_streak=3)
        st_c, _ = ilf._guard_patrol_frame(
            rt_c,  # type: ignore[arg-type]
            _PopupAdapterStub(),  # type: ignore[arg-type]
            self._make_patrol([]),
            blur_card,
            f_vision=vision_a,  # type: ignore[arg-type]
            fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
            detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
            net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
            counters=ilf._SessionCounters(),
            skip_zones=[],
            auto_eat=False,
            popup_state=state_c,
        )
        self.assertEqual(st_c, "continue")
        self.assertEqual(rt_c.clicks, [])
        self.assertGreater(state_c.next_blurred_recovery_at, 0.0)

    def test_patrol_guard_dialogue_false_positive_escalates_to_daily_card_dismissal(self) -> None:
        card_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        idle_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        cleared_flag = [False]
        title = OCRHit("种星月卡每日福利", (460, 220, 210, 30))
        claim = OCRHit("点击任意处领取奖励", (520, 620, 220, 30))

        class _WarmModalDetector:
            def detect(self, frame):
                if frame is card_frame:
                    return SimpleNamespace(kind="dialogue")
                return None

        rt = _PopupReplayRuntime(
            lambda: idle_frame if cleared_flag[0] else card_frame,
            lambda *, roi, frame: (
                {
                    BLOCKING_MODAL_ROI: [title],
                    BLOCKING_PROMPT_ROI: [claim],
                    FULL_ROI: [title, claim],
                }.get(roi, [])
                if frame is card_frame
                else []
            ),
            on_click=lambda *_a: cleared_flag.__setitem__(0, True),
        )
        pitch_calls: list[int] = []
        patrol = self._make_patrol(pitch_calls)
        vision = _PopupVisionStub(idle_frames={id(idle_frame)})
        state = ilf._PatrolPopupState()

        # An ambiguous dialogue is not permission to press skip. OCR claims the known card on tick 3.
        for _ in range(2):
            st, _ = ilf._guard_patrol_frame(
                rt,  # type: ignore[arg-type]
                _PopupAdapterStub(),  # type: ignore[arg-type]
                patrol,
                card_frame,
                f_vision=vision,  # type: ignore[arg-type]
                fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                detector=_WarmModalDetector(),  # type: ignore[arg-type]
                net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                counters=ilf._SessionCounters(),
                skip_zones=[],
                auto_eat=False,
                popup_state=state,
            )
            self.assertEqual(st, "continue")
            self.assertEqual(rt.keys, [])
            self.assertEqual(rt.clicks, [])

        st, out = ilf._guard_patrol_frame(
            rt,  # type: ignore[arg-type]
            _PopupAdapterStub(),  # type: ignore[arg-type]
            patrol,
            card_frame,
            f_vision=vision,  # type: ignore[arg-type]
            fd_vision=_DummyFoodVision(),  # type: ignore[arg-type]
            detector=_WarmModalDetector(),  # type: ignore[arg-type]
            net_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
            counters=ilf._SessionCounters(),
            skip_zones=[],
            auto_eat=False,
            popup_state=state,
        )
        self.assertEqual(st, "continue")
        self.assertIs(out, idle_frame)
        self.assertEqual(rt.keys, [])
        self.assertEqual(rt.clicks, [(630, 635, False)])
        self.assertEqual(state.consecutive_skip_ticks, 0)
        self.assertEqual(len(pitch_calls), 1)

    def test_unrecoverable_unsafe_overlay_stops_cleanly_as_overlay_blocked(self) -> None:
        cells = {(0, y): "path" for y in range(0, -4, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        world.generation = 0
        blocked_frame = np.full((720, 1280, 3), 20, dtype=np.uint8)
        capture_idx = [0]
        world_capture = world.capture
        clicks: list[tuple[int, int, bool]] = []

        def _capture():
            capture_idx[0] += 1
            # Let startup see the clean white line, then show an unsafe payment overlay during patrol.
            if capture_idx[0] <= 3:  # Gear check, startup popup scan, initial line.
                return world_capture()
            return blocked_frame

        def _ocr(*, roi, frame):
            del roi
            if frame is blocked_frame:
                return [
                    OCRHit("种星月卡每日福利", (460, 220, 210, 30)),
                    OCRHit("立即续费", (560, 560, 160, 36)),
                    OCRHit("支付", (560, 620, 120, 36)),
                ]
            return []

        world.capture = _capture  # type: ignore[method-assign]
        world.ocr = _ocr  # type: ignore[attr-defined]
        world.click = lambda x, y, **kw: (clicks.append((int(x), int(y), bool(kw.get("hold_alt", False)))), True)[1]  # type: ignore[attr-defined]
        world.sleep = lambda _s: None  # type: ignore[method-assign]

        class _LiveVision:
            bite_ready = True
            tool_tab_ready = True
            rod_action_ready = True

            def is_tool_visible(self, frame, *_a, **_kw) -> bool:
                return frame is not blocked_frame

            def is_fishing_rod_equipped(self, frame, *_a, **_kw) -> bool:
                return frame is not blocked_frame

            def is_fishing_rod_active(self, _frame, *_a, **_kw) -> bool:
                return False

        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = FishingSessionTracker("inland_lake", record_harvest=True, root=Path(tmpdir), min_flush_interval_s=999.0)
            with (
                patch("maapetit.agent.navigation.controller.relative_camera", return_value=True),
                patch("maapetit.agent.action.inland_lake_fishing.relative_camera", return_value=True),
                patch("maapetit.agent.action.inland_lake_fishing.ensure_fishing_rod_equipped", return_value=True),
            ):
                res = run_inland_lake_fishing(
                    world,  # type: ignore[arg-type]
                    world,  # type: ignore[arg-type]
                    {"route_end_mode": "stop", "max_grid_steps": 30, "no_catch_stop_minutes": 0},
                    fishing_vision=_LiveVision(),  # type: ignore[arg-type]
                    coastal_vision=_DummyCoastalVision(),  # type: ignore[arg-type]
                    food_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                    dialogue_detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
                    network_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                    fish_detector_fn=lambda _f: [],
                    stats_tracker=tracker,
                )

            self.assertFalse(res.succeeded)
            self.assertEqual(res.stop_reason, "overlay_blocked")
            self.assertEqual(clicks, [])
            self.assertTrue(any("页面被阻挡,无法继续运行" in msg for msg in world.logs))

    def test_run_inland_lake_fishing_clears_startup_season_card_before_line_scan(self) -> None:
        cells = {(0, y): "path" for y in range(0, -4, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        world.generation = 0
        card_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        card_active = [True]
        world_capture = world.capture
        clicks: list[tuple[int, int, bool]] = []
        equip_calls = [0]

        def _capture():
            return card_frame if card_active[0] else world_capture()

        def _ocr(*, roi, frame):
            if frame is not card_frame:
                return []
            title = OCRHit("季卡每日赠礼", (490, 220, 180, 30))
            claim = OCRHit("点击任意处领取奖励", (520, 620, 220, 30))
            return {
                BLOCKING_MODAL_ROI: [title],
                BLOCKING_PROMPT_ROI: [claim],
                FULL_ROI: [title, claim],
            }.get(roi, [])

        def _click(x: int, y: int, *, post_delay: float = 0.0, hold_alt: bool = False) -> bool:
            del post_delay
            clicks.append((int(x), int(y), bool(hold_alt)))
            card_active[0] = False
            return True

        def _equip(*_a, **_kw) -> bool:
            equip_calls[0] += 1
            return not card_active[0]

        world.capture = _capture  # type: ignore[method-assign]
        world.ocr = _ocr  # type: ignore[attr-defined]
        world.click = _click  # type: ignore[attr-defined]
        world.sleep = lambda _s: None  # type: ignore[method-assign]

        class _StartupVision:
            bite_ready = True
            tool_tab_ready = True
            rod_action_ready = True

            def is_tool_visible(self, frame, *_a, **_kw) -> bool:
                return frame is not card_frame

            def is_fishing_rod_equipped(self, frame, *_a, **_kw) -> bool:
                return frame is not card_frame

            def is_fishing_rod_active(self, _frame, *_a, **_kw) -> bool:
                return False

        def _rot_cam(_ctrl, dx: int, dy: int = 0, **_kw):
            del dy
            if dx != 0:
                world.camera_yaw_deg += float(dx) / 17.2
            return True

        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = FishingSessionTracker("inland_lake", record_harvest=True, root=Path(tmpdir), min_flush_interval_s=999.0)
            with (
                patch("maapetit.agent.navigation.controller.relative_camera", side_effect=_rot_cam),
                patch("maapetit.agent.action.inland_lake_fishing.relative_camera", side_effect=_rot_cam),
                patch("maapetit.agent.action.inland_lake_fishing.ensure_fishing_rod_equipped", side_effect=_equip),
            ):
                res = run_inland_lake_fishing(
                    world,  # type: ignore[arg-type]
                    world,  # type: ignore[arg-type]
                    {"route_end_mode": "stop", "max_grid_steps": 40, "no_catch_stop_minutes": 0},
                    fishing_vision=_StartupVision(),  # type: ignore[arg-type]
                    coastal_vision=_DummyCoastalVision(),  # type: ignore[arg-type]
                    food_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                    dialogue_detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
                    network_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                    fish_detector_fn=lambda _f: [],
                    stats_tracker=tracker,
                )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "到达路线终点")
        self.assertEqual(equip_calls[0], 1)  # Never open the wheel over the card.
        self.assertEqual(clicks, [(630, 635, False)])

    def test_startup_rod_equip_failure_on_unobstructed_hud_skips_blurred_ocr(self) -> None:
        cells = {(0, y): "path" for y in range(0, -3, -1)}
        world = _VirtualTileWorld(
            cells,
            start_xy=(0.0, 0.0),
            axe_equipped=True,
            enable_camera_yaw=True,
            camera_yaw_deg=0.0,
            route_style="line",
        )
        ocr_calls = [0]
        sleeps: list[float] = []

        def _ocr(*_a, **_kw):
            ocr_calls[0] += 1
            return []

        world.ocr = _ocr  # type: ignore[attr-defined]
        world.sleep = lambda s: sleeps.append(float(s))  # type: ignore[method-assign]

        class _AxeEquippedVision:
            bite_ready = True
            tool_tab_ready = True
            rod_action_ready = True

            def is_tool_visible(self, _frame, *_a, **_kw) -> bool:
                return True

            def is_fishing_rod_equipped(self, _frame, *_a, **_kw) -> bool:
                return False

            def is_fishing_rod_active(self, _frame, *_a, **_kw) -> bool:
                return False

        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = FishingSessionTracker("inland_lake", record_harvest=True, root=Path(tmpdir), min_flush_interval_s=999.0)
            with patch("maapetit.agent.action.inland_lake_fishing.ensure_fishing_rod_equipped", return_value=False):
                res = run_inland_lake_fishing(
                    world,  # type: ignore[arg-type]
                    world,  # type: ignore[arg-type]
                    {"route_end_mode": "stop", "max_grid_steps": 20, "no_catch_stop_minutes": 0},
                    fishing_vision=_AxeEquippedVision(),  # type: ignore[arg-type]
                    coastal_vision=_DummyCoastalVision(),  # type: ignore[arg-type]
                    food_vision=_DummyFoodVision(),  # type: ignore[arg-type]
                    dialogue_detector=_DummyDialogueDetector(),  # type: ignore[arg-type]
                    network_guard=_DummyNetworkGuard(),  # type: ignore[arg-type]
                    fish_detector_fn=lambda _f: [],
                    stats_tracker=tracker,
                )

        self.assertFalse(res.succeeded)
        self.assertEqual(res.stop_reason, "rod_equip_failed")
        self.assertEqual(ocr_calls[0], 0)
        self.assertEqual(sleeps, [])

    def test_patrol_guard_payment_dialogue_false_positive_stops_without_skip(self) -> None:
        risky_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        idle_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        risky_hits = [
            OCRHit("种星月卡每日福利", (460, 220, 210, 30)),
            OCRHit("立即续费", (560, 560, 160, 36)),
            OCRHit("支付", (560, 620, 120, 36)),
        ]
        class _StickyWarmDetector:
            def detect(self, frame):
                return SimpleNamespace(kind="typing") if frame is risky_frame else None

        rt = _PopupReplayRuntime(lambda: risky_frame, lambda *, roi, frame: risky_hits)
        counters = ilf._SessionCounters()
        st, _ = ilf._guard_patrol_frame(
            rt, _PopupAdapterStub(), self._make_patrol([]), risky_frame,
            f_vision=_PopupVisionStub(idle_frames={id(idle_frame)}), fd_vision=_DummyFoodVision(),
            detector=_StickyWarmDetector(), net_guard=_DummyNetworkGuard(), counters=counters,
            skip_zones=[], auto_eat=False, popup_state=ilf._PatrolPopupState(),
        )
        self.assertEqual(st, "overlay_blocked")
        self.assertEqual((rt.clicks, rt.keys), ([], []))
        self.assertIn("人工确认", counters.stop_reason)


class InlandLineModelSwitchTests(unittest.TestCase):
    def test_normalize_inland_line_model(self) -> None:
        from maapetit.agent.inland_ai import normalize_inland_line_model

        self.assertEqual(normalize_inland_line_model(None), "v6")
        self.assertEqual(normalize_inland_line_model(""), "v6")
        self.assertEqual(normalize_inland_line_model("v6"), "v6")
        self.assertEqual(normalize_inland_line_model("V4"), "v4")
        self.assertEqual(normalize_inland_line_model("unknown"), "v6")

    def test_plan_white_line_contour_fuse_cv_flag(self) -> None:
        from maapetit.agent.navigation import line_contour as lc

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        empty_seg = np.zeros((720, 1280), dtype=np.uint8)
        cv_line = np.zeros((720, 1280), dtype=np.uint8)
        cv_line[120:410, 628:652] = 255

        with patch.object(lc, "detect_route_line", return_value=cv_line) as mock_cv:
            plan_ai_only = lc.plan_white_line_contour_2d(
                frame,
                seg_white_line_mask=empty_seg,
                fuse_cv_white_line=False,
            )
            self.assertFalse(plan_ai_only.found)
            mock_cv.assert_not_called()

            plan_fused = lc.plan_white_line_contour_2d(
                frame,
                seg_white_line_mask=empty_seg,
                fuse_cv_white_line=True,
            )
            self.assertTrue(plan_fused.found)
            mock_cv.assert_called_once()

    def test_v4_model_selection_fusion_and_fallback_telemetry(self) -> None:
        from maapetit.agent.inland_ai import InlandSegResult

        class _FakeSeg:
            def __init__(self, backend: str = "onnxruntime") -> None:
                self.backend = backend
                self.device = "cpu"
                self.calls = 0

            def segment(self, bgr: np.ndarray, *, refine_white_line_cv: bool = True) -> InlandSegResult:
                self.calls += 1
                wl = np.zeros(bgr.shape[:2], dtype=np.uint8)
                wl[100:520, 628:652] = 255
                wa = np.zeros(bgr.shape[:2], dtype=np.uint8)
                wa[:, 800:] = 255
                self.water = wa
                return InlandSegResult(
                    white_line_mask=wl,
                    water_mask=wa,
                    white_line_px=int(np.count_nonzero(wl)),
                    water_px=int(np.count_nonzero(wa)),
                )

        fake_v4 = _FakeSeg("onnxruntime")
        recorded_metrics: list[dict[str, object]] = []
        cv_line = np.zeros((720, 1280), np.uint8)
        cv_line[140, 623] = cv_line[140, 820] = 255
        orig_plan = ilf.plan_white_line_contour_2d

        rt = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
        rt.generation = 0
        with (
            _patrol_clock(rt),
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ilf, "get_inland_segmenter", side_effect=lambda model="v6": fake_v4 if model == "v4" else None) as mock_get_seg,
            patch.object(ilf, "get_fish_detector", return_value=SimpleNamespace(device="cpu")),
            patch.object(ilf, "get_reticle_classifier", return_value=None),
            patch.object(ilf, "choose_pond_plan", side_effect=lambda plan, *_a, **_kw: ilf.PondPlan(plan.fish, plan.water, parallel=False)),
            patch.object(ilf, "detect_inland_fish_shadows", return_value=[]) as mock_det,
            patch.object(ilf, "ensure_fishing_rod_equipped", return_value=True),
            patch.object(ilf, "pitch_to_top_down"),
            patch.object(ilf, "detect_route_line", return_value=cv_line),
            patch.object(ilf, "plan_white_line_contour_2d", wraps=orig_plan) as plan,
            patch("maapetit.agent.telemetry.record_task_metrics", side_effect=lambda **kw: recorded_metrics.append(kw)),
        ):
            res = ilf.run_inland_lake_fishing(
                rt, rt, {"line_model": "v4", "max_grid_steps": 1, "auto_eat": False},
                plan_line_fn=ilf.plan_white_line_contour_2d,
                fishing_vision=_DummyFishingVision(), coastal_vision=_DummyCoastalVision(),
                food_vision=_DummyFoodVision(), dialogue_detector=_DummyDialogueDetector(),
                network_guard=_DummyNetworkGuard(),
                stats_tracker=FishingSessionTracker("inland_lake", record_harvest=False, root=Path(tmp)),
            )

        self.assertTrue(res.succeeded)
        self.assertEqual(res.stop_reason, "max_steps_reached")
        mock_get_seg.assert_called_once_with("v4")
        self.assertTrue(plan.called)
        for call in plan.call_args_list:
            mask = call.kwargs["line_mask"]
            self.assertEqual((mask[140, 623], mask[140, 640], mask[140, 820]), (255, 255, 0))
        self.assertGreaterEqual(fake_v4.calls, 1)
        self.assertIs(mock_det.call_args.kwargs["water_mask"], fake_v4.water)
        self.assertEqual(len(recorded_metrics), 1)
        m = recorded_metrics[0]
        self.assertEqual(m["line_model"], "v4")
        self.assertEqual(m["seg_backend"], "onnxruntime")
        self.assertIn("seg_ms_p50", m)
        self.assertIn("seg_ms_p95", m)

        # Fallback to v6 when v4 is unavailable
        fake_v6 = _FakeSeg("onnxruntime")
        rt_fb = _VirtualTileWorld({}, route_style="line")
        with patch.object(
            ilf,
            "get_inland_segmenter",
            side_effect=lambda model="v6": fake_v6 if model == "v6" else None,
        ):
            seg, active_model, backend = ilf._resolve_inland_segmenter(
                "v4",
                inland_segmenter=None,
                fish_detector_fn=None,
                runtime=rt_fb,  # type: ignore[arg-type]
            )
        self.assertIs(seg, fake_v6)
        self.assertEqual(active_model, "v4_fallback_v6")
        self.assertEqual(backend, "onnxruntime")
        self.assertTrue(any("自动回退" in line for line in rt_fb.logs))


if __name__ == "__main__":
    unittest.main()
