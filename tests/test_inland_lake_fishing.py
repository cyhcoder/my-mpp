from __future__ import annotations

from collections import Counter
import contextlib
import json
import math
import os
from types import SimpleNamespace
from pathlib import Path
import tempfile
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
    aim_and_cast_reticle,
)
from maapetit.agent.fishing_shared import CastCaught, CastEscaped
from maapetit.agent.fishing_stats import VALID_MODES, FishingSessionTracker
from maapetit.agent.fishing_stop import parse_fishing_stop_policy
from maapetit.agent.fishing_vision import radiant_screenshot_dir
from maapetit.agent.inland_ai import InlandSegResult, extract_soil_sandwich_white_line
from maapetit.agent.inland_fishing_vision import (
    FishCooldown,
    detect_inland_bobber,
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

    def test_pond_flick_tracks_motion_and_rechecks_after_a_last_frame_slip(self) -> None:
        for moving in (False, True):
            scans = iter([850, 860, 870] if moving else [850, 850, 915])
            final_x = 885 if moving else 915
            moves = []

            def steer(_controller, dx, dy, **_kw):
                moves.append((dx, dy))
                return True

            def ring(*_args, **_kw):
                return CastReticle("hit", final_x if moves else 850, 400, 0.95, 0.97, 0, 195)

            with (
                self.subTest(moving=moving), _patrol_clock(self.world) as clock,
                patch.object(self.world, "sleep", side_effect=clock.sleep),
                patch.object(self.world, "capture", return_value=self.frame) as capture,
                patch("maapetit.agent.fishing_vision.set_left_hold", return_value=True),
                patch("maapetit.agent.navigation.controller.relative_camera", side_effect=steer),
                patch("maapetit.agent.coastal_vision.detect_runtime_reticle", side_effect=ring),
            ):
                result = aim_and_cast_reticle(
                    self.world, self.world, _DummyCoastalVision(), _DummyFishingVision(),
                    initial_target=_shadow(850, 400), fish_detector=lambda _: [_shadow(next(scans, final_x), 400)],
                    direct_first_move=True, verify_fish_before_release=True, predictive_lead=True,
                    approach_tuning=ilf._INLAND_AIM_TUNING, initial_evidence_frame=self.frame,
                )
                self.assertEqual(result.status, "hit_cast")
                self.assertEqual(result.drop_xy, (final_x, 400))
                self.assertGreaterEqual(capture.call_count, 6)
                self.assertGreater(moves[0][0], 0)

    def test_pond_flick_waits_for_live_target_and_keeps_shared_defaults(self) -> None:
        target = _shadow(800, 400)
        for pond, direct, missing, expected in [(False, True, False, 749), (False, True, True, 320),
                                                 (True, True, True, 826), (True, False, False, 420)]:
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
            self.assertEqual(moves, [(expected, 0)])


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
                metrics = profile.snapshot()["counters"]
            self.assertIsNone(stop_budget())
            self.assertFalse(world._active_key_codes)
            return (capture.call_count, scans, attempts, world.key_holds, result), metrics

        # Capture and detector counts from the original virtual route, not estimates of game FPS.
        for scene, captures, scans, event in (
            ("direct", 5, 2, "direct_ready"), ("shore", 8, 3, "shore_pulses"),
            ("lost", 9, 6, "shore_lost"), ("cancel", 8, 6, "aim_cancels"),
            ("unconfirmed", 7, 5, "unconfirmed"), ("filtered", 3, 2, "reject_quality"),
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
        ):
            result = self._run_world(
                world, params={"max_grid_steps": 1, "approach_shore": False}, fishing_vision=vision,
                fish_detector_fn=lambda _: [_shadow(875, 405)] if cast_at is None else [], aim_side_effect=aim,
            )
        self.assertTrue(result.succeeded)
        self.assertEqual((result.casts, result.catches, result.grid_steps), (1, 0, 1))
        self.assertEqual(clicks, [0])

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
                self.assertEqual(world.swings, 2 if state == "stuck" else 0)
                if state != "tab_only":
                    self.assertFalse(patrol.walking)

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
        with _patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep):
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
            patch.object(world, "capture", side_effect=[clear, clear] + [blank] * 4 + [clear] * 30),
        ):
            self._run_world(
                world, params={"max_grid_steps": 5, "enable_sprint": False},
                fish_detector_fn=scan, aim_side_effect=lambda *_a, **_kw: self.fail("unexpected aim"),
            )
        self.assertEqual(held, [True, True, False, False])

    def test_persistent_side_arm_cannot_rotate_the_camera_forever(self) -> None:
        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 4)}, route_style="line")
        side = _VirtualTileWorld({(x, 0): "path" for x in range(6)}, route_style="line").capture()
        self.assertGreater(plan_white_line_contour_2d(side).bearing_deg, 58)
        frames = iter([world.capture()] + [side] * 45)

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

    def test_one_pixel_bank_jitter_inside_direct_margin_does_not_cause_a_step(self) -> None:
        for edge in (781, 782, 790):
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
            def live():
                events.append("capture")
                return capture()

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
            world, params={"max_catches": 1, "max_grid_steps": 1},
            fish_detector_fn=lambda _: [target], aim_side_effect=aim,
            reel_side_effect=lambda *_a, **_kw: CastCaught(name="test"),
            inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(755)),
        )
        self.assertEqual(result.catches, 1)
        self.assertEqual(events, ["hold", "capture", "capture", "capture", "release"])

    def test_pond_statistics_separate_escape_cancellation_and_bite_timeout(self) -> None:
        from maapetit.agent.fishing_shared import BiteCancelled, BiteEscaped, BiteTimeout

        world = _VirtualTileWorld({(0, y): "path" for y in range(-8, 1)}, route_style="line")
        frame = world.capture()
        for outcome, expected in ((BiteEscaped(frame), (1, 0)), (BiteCancelled(frame), (0, 0)),
                                  (BiteTimeout(frame), (0, 1))):
            with (
                self.subTest(outcome=type(outcome).__name__), tempfile.TemporaryDirectory() as tmp,
                patch("maapetit.agent.fishing_shared.wait_for_bite", return_value=outcome),
            ):
                tracker = FishingSessionTracker("inland_lake", record_harvest=False, root=Path(tmp))
                scans = iter([[_shadow(875, 405)]] * 2)
                self._run_world(
                    world, params={"max_grid_steps": 1, "approach_shore": False},
                    fish_detector_fn=lambda _: next(scans, []), stats_tracker=tracker,
                    aim_side_effect=lambda *_a, **_kw: AimResult("hit_cast", frame, drop_xy=(875, 405)),
                )
                self.assertEqual((tracker.escaped, tracker.timeouts), expected)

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

        result = self._run_world(
            world, params={"no_catch_stop_minutes": 0, "max_grid_steps": 2, "approach_shore": False},
            fish_detector_fn=lambda _: [_shadow(875, 405)], aim_side_effect=interrupted,
        )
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
        for reason, approaches, catches in [(None, 0, 1), ("out_of_range", 1, 1), ("target_lost", 0, 0)]:
            with self.subTest(reason=reason):
                world = _VirtualTileWorld({(0, y): "path" for y in range(-6, 1)}, start_xy=(0.0, 0.0),
                                          axe_equipped=True, route_style="line")
                attempted = []
                def aim(*_a, **kw):
                    attempted.append(kw["initial_target"])
                    if reason and len(attempted) == 1:
                        return AimResult("cancelled", world.capture(), cancel_reason=reason)
                    return AimResult("hit_cast", world.capture(), drop_xy=(875, 405))
                bank = ilf._ShoreApproachResult(target, world.capture(), ("right",), 1, -55, 0, True)
                with (
                    patch.object(ilf, "_approach_shore_airwall", return_value=bank) as approach,
                    patch.object(ilf, "_return_to_white_line") as back,
                ):
                    result = self._run_world(
                        world, params={"max_grid_steps": 1, "max_catches": 1, "no_catch_stop_minutes": 0},
                        fish_detector_fn=lambda _: [target], aim_side_effect=aim,
                        reel_side_effect=lambda *_a, **_kw: CastCaught(name="鲤鱼"),
                        inland_segmenter=SimpleNamespace(backend="test", segment=lambda *_a, **_kw: _right_bank(755)),
                    )
                self.assertEqual(result.catches, catches)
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
        first, failed, other = _shadow(945, 430), _shadow(855, 320), _shadow(915, 500)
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
                first, nearby = _shadow(875, 405), _shadow(875, 405 + gap)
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
                    return AimResult("hit_cast", world.capture(), drop_xy=(875, 405 + gap))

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
        first, nearby = _shadow(875, 405), _shadow(875, 440)
        attempted = []
        scans = iter([[], [], [nearby], [nearby]])

        def aim(*_a, **kw):
            attempted.append(kw["initial_target"])
            if len(attempted) == 1:
                return AimResult("cancelled", world.capture(), cancel_reason="out_of_range")
            return AimResult("hit_cast", world.capture(), drop_xy=(875, 440))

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
        school = [_shadow(960, 410), _shadow(830, 330), _shadow(850, 545)]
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

    def test_cast_strategy_option_forwards_direct_first_move_and_logs(self) -> None:
        cells = {(0, y): "path" for y in range(0, -5, -1)}
        for raw_strategy, expected_direct, expected_label in (
            (None, True, "甩狙"),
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
                self.assertEqual(aim_calls[0]["predictive_lead"], expected_direct)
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
        # Startup, two reliable scans, two obstructed scans, then the original line.
        frames = [clear] * 3 + [hidden] * 2 + [clear] * 10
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
                frames = [clear] * 3 + [hidden] * hidden_frames + [clear] * 10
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
            patch.object(world, "capture", side_effect=[start, end, end] + [start] * 12),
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
        frames = iter([start] + [end] * 50)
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
            )
        self.assertEqual(world3.key_holds, [(ord("A"), ilf.SHORE_APPROACH_PULSE_S)])
        self.assertFalse(res3.hit_airwall)
        self.assertEqual(res3.moved_pulses, 0)
        self.assertEqual(res3.target, fish)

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
            caught_once[0] = True
            return CastCaught(name="青鱼", rarity="green")

        res = self._run_world(
            world,
            params={"route_end_mode": "stop", "max_grid_steps": 50, "approach_shore": False},
            fish_detector_fn=_detect,
            aim_side_effect=lambda *_a, **_kw: AimResult("hit_cast", world.capture(), drop_xy=(850, 400)),
            reel_side_effect=_fake_reel,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.casts, 2)
        self.assertEqual(res.catches, 1)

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
        self.assertIn("InlandLakeFishing_SunHours", tasks_by_name["fishing_inland_lake"]["option"])
        self.assertIn("InlandLakeFishing_AutoRadiantScreenshot", tasks_by_name["fishing_inland_lake"]["option"])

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

        common_pipe = json.loads((ROOT / "resource" / "pipeline" / "common.json").read_text(encoding="utf-8"))
        self.assertIn("MaaPetit_InlandLakeFishing", common_pipe)
        param = common_pipe["MaaPetit_InlandLakeFishing"]["custom_action_param"]
        self.assertEqual(common_pipe["MaaPetit_InlandLakeFishing"]["custom_action"], "maapetit.inland_lake_fishing")
        self.assertEqual(param["cast_strategy"], DEFAULT_COASTAL_CAST_STRATEGY)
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


if __name__ == "__main__":
    unittest.main()
