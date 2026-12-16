"""Relative pond geometry. A side is the visually travelled straight between two bends."""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
import time
from typing import Any, cast
from uuid import uuid4

from maapetit.agent.img_types import Frame
from maapetit.agent.inland_motion import Bank, GroundMotion
from maapetit.agent.inland_store import PondStore
from maapetit.agent.navigation.line_contour import LineContour2DPlan
from maapetit.agent.navigation.line_route import YAW_PX_PER_DEG


@dataclass(frozen=True)
class Edge:
    distance: float
    walk_s: float
    run_s: float
    angle: float
    gap: float


_GEOMETRY = "straight-flow-v1:1280x720"
_MAX_MAPS = 4


def _between(x: Any, low: float, high: float) -> bool:
    return type(x) in (int, float) and bool(low <= x <= high)


def _valid_routes(data: dict[str, Any]) -> bool:
    if data.get("schema_version") != 1 or not isinstance(maps := data.get("maps"), list) or len(maps) > _MAX_MAPS:
        return False
    stats = data.get("recovery_statistics", {})
    if not isinstance(stats, dict) or len(stats) > 32:
        return False
    for key, history in stats.items():
        if not isinstance(key, str) or len(key) > 120 or not isinstance(history, list) or not 1 <= len(history) <= 12:
            return False
        for entry in history:
            if (not isinstance(entry, list) or len(entry) != 4 or not _between(entry[0], 0, 30)
                    or type(entry[1]) is not bool or type(entry[2]) is not bool or not _between(entry[3], 1, 1e11)):
                return False
    for m in maps:
        if (not isinstance(m, dict) or m.get("map_shape") != "square"
                or not all(isinstance(m.get(k), str) and 0 < len(m[k]) <= 80 for k in (
                    "map_id", "compatible_model_version", "relevant_config_fingerprint"))
                or not all(_between(m.get(k), 1, 1e11) for k in ("created_at", "updated_at"))
                or not _between(m.get("map_confidence"), 0, 1)
                or not _between(m.get("completed_laps"), 1, 1e8)
                or not isinstance(rows := m.get("edge_statistics"), list)
                or not 4 <= len(rows) <= 32 or len(rows) % 4 or m.get("reliable_samples") != len(rows)):
            return False
        for row in rows:
            if (not isinstance(row, dict) or not _between(row.get("distance"), 80, 100000)
                    or not _between(row.get("angle"), 67, 113) or not _between(row.get("gap"), 12, 600)
                    or not _between(row.get("walk_s"), 0, 1800) or not _between(row.get("run_s"), 0, 1800)):
                return False
        for group, name, key in (("geometry_profile", "straight_px", "distance"),
                                 ("shoreline_statistics", "gap_px", "gap"), ("corner_statistics", "turn_deg", "angle")):
            expected = median(e[key] for e in rows)
            if not isinstance(m.get(group), dict) or m[group].get(name) != expected:
                return False
    return True


def _valid_device(data: dict[str, Any]) -> bool:
    return bool(data.get("schema_version") == 1 and isinstance(data.get("fingerprint"), str)
            and _between(data.get("period_s"), 0.01, 0.6) and _between(data.get("samples"), 20, 128))


class RouteMemory:
    """A run starts on an unknown partial side. Never assign an absolute corner."""

    def __init__(
        self, root: Path | None = None, *, model: str = "cv", log: Callable[[str], None] = lambda _: None,
        relearn: bool = False, device: str = "",
    ) -> None:
        self.log = log
        self.motion = GroundMotion()
        self.model = model
        self.store = PondStore(root, log) if root else None
        data = self.store.load("routes", _valid_routes) if self.store else None
        self.maps: list[dict[str, Any]] = cast(list[dict[str, Any]], data["maps"]) if data else []
        # Each record holds [duration_s, success, relapsed_within_10s, timestamp].
        self.stats = cast(dict[str, list[list[Any]]], data.get("recovery_statistics", {}) if data and not relearn else {})
        self._last_success: list[Any] | None = None
        self.device = device
        self._periods: deque[float] = deque(maxlen=128)
        old = self.store.load("device_profile", _valid_device) if device and self.store else None
        self.prior_period = cast(float, old["period_s"]) if old and old["fingerprint"] == device else None
        self._ignored = {m["map_id"] for m in self.maps} if relearn else set()
        if self.maps:
            log(f"[鱼塘记忆] 已加载 {len(self.maps)} 份历史地图，等待现场验证。")
        self._profile: dict[str, Any] | None = None
        self._dirty = False
        self._last_flush = float("-inf")
        self.matches = self.comparisons = 0
        self.laps = self.corners = self.bends = 0
        self.valid_seconds = 0.0
        self.direction = self.edge_index = 0
        self.length = 0.0
        self._edges: list[Edge] = []
        self._banks: deque[float] = deque(maxlen=48)
        self._reset_side()

    def _reset_side(self) -> None:
        self.distance = self.walk_s = self.run_s = 0.0
        self._banks.clear()
        self._yaw = self._total_yaw = self._bending = self._exiting = 0
        self._peak = 0.0
        self._turn_votes: Counter[int] = Counter()

    def interrupt(self) -> None:
        """Lost heading: keep confirmed laps, but do not stitch across a gap."""
        self.motion.reset()
        self._edges.clear()
        self.direction = self.edge_index = 0
        self._profile = None
        self.length = 0.0
        self._reset_side()

    def steer(self, dx: int) -> None:
        if self._bending:
            self._yaw += dx
            self._total_yaw += abs(dx)

    def track(
        self, frame: Frame, water: Frame | None, plan: LineContour2DPlan, bank: Bank | None, now: float,
        *, walking: bool, running: bool,
    ) -> None:
        if not walking:
            self.motion.reset()
            self.flush()  # Opportunistically persist recovery statistics while stopped.
        travel = None
        if (plan.found and not plan.at_dead_end and plan.dist_to_line_px <= 85
                and max(abs(plan.bearing_deg), abs(plan.preview_bearing_deg)) < 17 and not self._bending):
            travel = self.motion.sample(frame, now, water)
        else:
            self.motion.reset()
        self.observe(plan, bank, travel, running=running)

    def observe(
        self, plan: LineContour2DPlan, bank: Bank | None, travel: tuple[float, float] | None, *, running: bool,
    ) -> None:
        if not plan.found or plan.at_dead_end:
            self.interrupt()
            return
        # Preview starts the bend, two fresh aligned frames end it. Angle is
        # accumulated camera input in the project's yaw calibration, not screen slope.
        angle = max(abs(plan.preview_bearing_deg), abs(plan.bearing_deg))
        if angle >= 17 or self._bending:
            if not self._bending:
                self.bends += 1
            self._bending += 1
            self._peak = max(self._peak, angle)
            # A flash or S-bend can have the same net camera input as a corner.
            if angle >= 30 and plan.bearing_deg * plan.preview_bearing_deg > 0:
                self._turn_votes[1 if plan.bearing_deg > 0 else -1] += 1
            self._exiting = self._exiting + 1 if angle <= 12 and plan.dist_to_line_px <= 85 else 0
            if self._bending > 80:
                self.interrupt()
            elif self._exiting >= 2:
                if self._peak < 30 and self._total_yaw < 400:
                    self._yaw = self._total_yaw = self._bending = self._exiting = 0
                    self._peak = 0.0
                    self._turn_votes.clear()
                    self.bends -= 1
                else:
                    self._finish_turn()
            return
        if bank and plan.dist_to_line_px <= 45 and abs(bank.slope) < 0.28:
            self._banks.append(bank.side * bank.gap)
        if travel and 0 < travel[0] < 190 and 0 < travel[1] <= 0.6:
            distance, seconds = travel
            if seconds >= 0.01:
                self._periods.append(seconds)
            self.valid_seconds += seconds
            self.distance += distance
            if running:
                self.run_s += seconds
            else:
                self.walk_s += seconds

    def _finish_turn(self) -> None:
        angle = abs(self._yaw) / YAW_PX_PER_DEG
        sign = 1 if self._yaw > 0 else -1
        if (not 67 <= angle <= 113 or abs(self._yaw) < 0.8 * self._total_yaw
                or self._turn_votes[sign] < 2 or self._turn_votes[-sign] >= 2 or self._bending < 5):
            self.interrupt()
            return
        self.corners += 1
        same_bank = [abs(g) for g in self._banks if g * sign > 0]
        if (self.direction != sign or self.distance < 80 or len(same_bank) < 3
                or len(same_bank) < 0.8 * len(self._banks)):
            # First corner sets the relative origin but contributes no length.
            self._profile = None
            self.length = 0.0
            self._edges.clear()
        else:
            edge = Edge(self.distance, self.walk_s, self.run_s, angle, median(same_bank))
            self._edges.append(edge)
            if self.maps:
                self.comparisons += 1
                self._match(edge.distance, edge.gap)
                self.matches += int(self.matched)
            if len(self._edges) == 4:
                self._close_lap()
                self._edges.clear()
        self.direction = sign
        self.edge_index = len(self._edges)
        self._reset_side()

    def _close_lap(self) -> None:
        edges = self._edges
        length = median(e.distance for e in edges)
        gap = median(e.gap for e in edges)
        if (abs(sum(e.angle for e in edges) - 360) > 38
                or any(abs(e.distance - length) >= length * 0.22 or abs(e.gap - gap) >= 26 for e in edges)):
            self._profile = None
            self.length = 0.0
            return
        self._match(length, gap)
        if self.matched and any(abs(e.distance / self.length - 1) >= 0.22 or abs(e.gap - self.gap) >= 26 for e in edges):
            self._profile = None
            self.length = 0.0
            return
        self.laps += 1
        now = int(time.time())
        profile: dict[str, Any]
        if self._profile is None:
            profile = {
                "map_id": uuid4().hex, "created_at": now, "map_shape": "square", "completed_laps": 0,
                "compatible_model_version": self.model, "relevant_config_fingerprint": _GEOMETRY,
                "edge_statistics": [], "landmark_descriptors": [],
            }
        else:
            profile = self._profile
            self.maps.remove(profile)
        rows = (profile["edge_statistics"] + [asdict(e) for e in edges])[-32:]
        self.length = median(e["distance"] for e in rows)
        profile.update(
            updated_at=now, completed_laps=profile["completed_laps"] + 1,
            reliable_samples=len(rows), map_confidence=min(0.98, 0.62 + len(rows) * 0.025),
            geometry_profile={"straight_px": self.length}, edge_statistics=rows,
            corner_statistics={"turn_deg": median(e["angle"] for e in rows)},
            shoreline_statistics={"gap_px": median(e["gap"] for e in rows)},
        )
        self._profile = profile
        self.maps.insert(0, profile)
        del self.maps[_MAX_MAPS:]
        self._dirty = True
        self.log(f"[鱼塘记忆] 已完成闭环采样，直段中位数 {self.length:.0f}px，累计 {profile['completed_laps']} 圈。")
        # A continuous loop might never stop for fish. Publish at the slow corner exit.
        self.flush()

    @property
    def matched(self) -> bool:
        return self._profile is not None

    def _match(self, length: float, gap: float) -> None:
        best, score = None, 1.0
        for m in self.maps:
            if (m["compatible_model_version"] != self.model or m["relevant_config_fingerprint"] != _GEOMETRY
                    or m["map_id"] in self._ignored or m["map_confidence"] < 0.7):
                continue
            length_error = abs(length / m["geometry_profile"]["straight_px"] - 1)
            gap_error = abs(gap - m["shoreline_statistics"]["gap_px"])
            error = max(length_error / 0.22, gap_error / 26)
            if error < score:
                best, score = m, error
        if best is not self._profile:
            self.log("[鱼塘记忆] 历史地图匹配成功，启用相对边长辅助。" if best else
                     "[鱼塘记忆] 边长或岸线发生冲突，暂停辅助并重新学习。")
        self._profile = best
        self.length = best["geometry_profile"]["straight_px"] if best else 0.0

    @property
    def gap(self) -> float:
        return float(self._profile["shoreline_statistics"]["gap_px"]) if self._profile else 0.0

    def overloaded(self, scan_seconds: float) -> bool:
        # A saved cadence is a brake only, never a request to raise capture or GPU load.
        prior = self.prior_period
        if prior is None or len(self._periods) < 20 or scan_seconds < max(0.16, 2 * prior):
            return False
        return 0.65 <= median(self._periods) / prior <= 1.35

    def scenario(self, reason: str) -> str:
        # Do not identify a corner across restarts. Only distinguish relative zones.
        if self._profile:
            zone = "bend" if self._bending or self.distance > 0.7 * self.length else "straight"
            return f"{self._profile['map_id']}:{zone}:{reason}"
        return f"{self.model}:unknown:{reason}"

    def record(self, scene: str, strategy: str, seconds: float, success: bool) -> None:
        if not 0 <= seconds <= 30:
            return
        key = f"{scene}:{strategy}"
        history = self.stats.pop(key, [])
        event = [round(seconds, 3), success, False, int(time.time())]
        self.stats[key] = history[-11:] + [event]
        if len(self.stats) > 32:
            self.stats.pop(next(iter(self.stats)))
        self._last_success = event if success else None
        self._dirty = True

    def relapse(self) -> None:
        if self._last_success:
            self._last_success[2] = True
            self._last_success = None
            self._dirty = True

    def preference(self, scene: str) -> str:
        # Recent results weigh more. Two consecutive failures cancel any preference.
        best, score = "", 0.0
        for strategy in ("stationary", "shore", "scan"):
            events = [e for e in self.stats.get(f"{scene}:{strategy}", []) if 0 <= time.time() - e[3] < 30 * 86400]
            if len(events) < 4 or not any(e[1] and not e[2] for e in events[-2:]):
                continue
            weights = [0.85 ** i for i in reversed(range(len(events)))]
            rate = sum(w for w, e in zip(weights, events) if e[1] and not e[2]) / sum(weights)
            value = rate / (1 + median(e[0] for e in events) / 10)
            if rate >= 0.7 and value > score:
                best, score = strategy, value
        return best

    def corner_hint(self, plan: LineContour2DPlan) -> bool:
        return bool(self.matched and self.direction != 0 and 0.72 * self.length <= self.distance <= 1.3 * self.length
                and plan.found and not plan.at_dead_end and plan.preview_bearing_deg * self.direction >= 7)

    def flush(self, *, force: bool = False) -> None:
        if not self.store:
            return
        if force and self.device and len(self._periods) >= 20:
            self.store.save("device_profile", {
                "schema_version": 1, "fingerprint": self.device,
                "period_s": median(self._periods), "samples": len(self._periods),
            }, _valid_device)
        if not self._dirty:
            return
        now = time.monotonic()
        if not force and now - self._last_flush < 60:
            return
        self._last_flush = now
        snapshot: dict[str, object] = {"schema_version": 1, "maps": self.maps, "recovery_statistics": self.stats}
        if self.store.save("routes", snapshot, _valid_routes):
            self._dirty = False
            self.log("[鱼塘记忆] 已更新本地快照。")
