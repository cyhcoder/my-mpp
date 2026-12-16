"""Pond-only visual continuity and bounded re-localisation. No input or capture here."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from enum import StrEnum
from statistics import median

from maapetit.agent.inland_memory import RouteMemory
from maapetit.agent.inland_motion import Bank
from maapetit.agent.navigation.line_contour import LineContour2DPlan
from maapetit.agent.tree_chopping_vision import PLAYER_TILE_CENTER_XY


_SEARCH_YAW_LIMIT = 1800
_CORNER_YAW_STEP = 230


class Phase(StrEnum):
    LOCALIZING = "定位"
    PATROL = "巡逻"
    TURN = "转角"
    FISH = "鱼群作业"
    RETURN = "回线"
    UNCERTAIN = "原地复核"
    SEARCH = "恢复搜索"
    VERIFY = "低速验证"
    FAILED = "定位失败"


@dataclass(frozen=True)
class Observation:
    time: float
    bearing: float
    preview: float
    offset: float
    reach: float
    bank: Bank | None
    rear: int = 0
    visible: bool = False


@dataclass(frozen=True)
class Decision:
    hold: bool = False
    yaw: int = 0
    pitch: bool = False
    pulse: str = ""


def is_parallel_lane(plan: LineContour2DPlan) -> bool:
    # Steering to the nearest point on a parallel lane turns a lateral gap into a false bend.
    return (plan.found and plan.dist_to_line_px > 110
            and plan.seed_xy[1] - plan.preview_xy[1] > 3 * abs(plan.preview_xy[0] - plan.seed_xy[0]))


class PatrolGuide:
    """One decision per guarded frame. Never start another task or nested retry."""

    def __init__(self, *, align_camera: bool = True) -> None:
        self.align_camera = align_camera
        self.outcomes: Counter[str] = Counter()
        self.attempts: Counter[str] = Counter()
        self.scene = self.preferred = ""
        self.last_verified: Observation | None = None
        self.last_strategy = ""
        self.last_yaw_cost = self.quick_relapses = self.return_escalations = 0
        self._strategy_since = 0.0
        self.phase = Phase.LOCALIZING
        self.route: RouteMemory | None = None
        self._recovering_loop = False
        self.anticipating = False
        self.history: deque[Observation] = deque(maxlen=48)
        self.events: deque[float] = deque(maxlen=8)
        self.started: float | None = None
        self.reason = ""
        self.strategy = "stationary"
        self.ticks = self.consistent = self.trial = 0
        self.candidate: Observation | None = None
        self.stable_since: float | None = None
        self.stable_s = 0.0
        self.end_votes = 0
        self._last_end_vote = float("-inf")
        self.near_end = False
        self.return_trial: Observation | None = None
        self._return_arm: Observation | None = None
        self._return_side = 0
        self.streak = self.losses = self.successes = 0
        self.recovery_s = 0.0
        self.turn_sign = 0
        self.yaw_cost = 0
        self._arm: Observation | None = None
        self._turn_origin: Observation | None = None
        self._return_turn_until = 0.0
        self._road_sample: tuple[float, float, float] | None = None
        self.reference: Bank | None = None
        self.checkpoint: Observation | None = None
        self.approach: tuple[str, ...] = ()
        self.returns = self.return_successes = self.facing_checks = 0
        self.shore_step = False
        self.last_bank: Bank | None = None
        self.reversed = False

    @property
    def searching(self) -> bool:
        return self.started is not None

    def _interrupt_route(self) -> None:
        if self.route:
            # Keep the loop veto through re-localisation, never the old heading or bank.
            self._recovering_loop |= self.route.matched
            self.route.interrupt()

    def interrupt(self) -> None:
        # Focus changes and successful U-turns invalidate screen geometry, not the budget.
        self._interrupt_route()
        self.anticipating = False
        self.scene = self.preferred = ""
        self.history.clear()
        self.reference = self.checkpoint = self.last_bank = None
        self.approach = ()
        self._return_side = 0
        self.return_trial = self._return_arm = None
        self.near_end = False
        self.end_votes = 0
        self._arm = self._turn_origin = None
        self._road_sample = None
        self._return_turn_until = 0.0
        self.candidate = None
        self.consistent = self.trial = self.turn_sign = 0
        self.stable_since = None
        self.phase = Phase.UNCERTAIN if self.searching else Phase.LOCALIZING

    def recent(self, now: float) -> Observation | None:
        while self.history and now - self.history[0].time > 2.0:
            self.history.popleft()
        return self.history[-1] if self.history else None

    def preferred_side(self, now: float) -> int:
        if self.searching:
            if self.reason == "return" and now >= self._return_turn_until:
                return 0
            return self.turn_sign
        last = self.recent(now)
        if not last or now - last.time > 0.4 or len(self.history) < 2:
            return 0
        previous = self.history[-2]
        if (now - previous.time < 0.6 and last.reach > 200 and previous.reach > 200
                and last.bearing * previous.bearing > 0 and abs(last.bearing) >= 25
                and abs(previous.bearing) >= 18 and last.bearing * last.preview > 0):
            return 1 if last.bearing > 0 else -1
        return 0

    def note_catch(self) -> None:
        self.streak = 0

    def leave_line(self) -> None:
        self.checkpoint = self.history[-1] if self.history else None
        self.stable_since = None
        if self.route:
            self.route.motion.reset()
        self.phase = Phase.FISH

    def return_to_line(self, keys: tuple[str, ...]) -> None:
        self.phase = Phase.RETURN
        self.approach = keys
        self._return_side = self.checkpoint.bank.side if self.checkpoint and self.checkpoint.bank else 0
        self.return_trial = self._return_arm = None
        self.returns += 1

    def recheck_facing(self) -> None:
        # A departure is registered before input in case focus or capture fails.
        # Reclassify only a completed, measured tap; keep the bank and line check.
        if self.searching:
            return
        if self.approach:
            self.returns -= 1
            self.approach = ()
        self.facing_checks += 1
        self.phase = Phase.RETURN
        self._return_side = self.checkpoint.bank.side if self.checkpoint and self.checkpoint.bank else 0
        self.return_trial = self._return_arm = None

    def just_recovered(self, now: float) -> bool:
        return self.last_verified is not None and 0 <= now - self.last_verified.time <= 2.0

    def begin(self, now: float, reason: str) -> None:
        if self.searching:
            return
        last = self.recent(now)
        self._return_arm = None
        self._return_turn_until = 0.0
        self._road_sample = None
        self.turn_sign = 0
        # A cast can rotate the camera. The old tangent must not choose a turn after it.
        if self.just_recovered(now):
            self.quick_relapses += 1  # Do not seed a new turn from an immediately lost heading.
        elif reason != "return" and last and abs(last.preview) >= 20 and now - last.time < 0.6:
            self.turn_sign = 1 if last.preview > 0 else -1
        banks = [o.bank for o in self.history if o.bank and abs(o.bearing) < 12 and o.offset < 40]
        self.reference = None
        if len(banks) >= 2 and abs(sum(b.side for b in banks)) == len(banks):
            self.reference = Bank(banks[-1].side, median(b.gap for b in banks), 0.0)
        if self.checkpoint and (self.approach or reason == "return"):
            self.reference = self.checkpoint.bank
        self.end_votes = 0
        self.near_end = bool(reason == "missing" and last and last.reach < 220 and last.offset <= 65
                             and abs(last.preview) < 15 and now - last.time < 0.5)
        self.stable_s = 0.0
        if reason == "return" and self.checkpoint:
            self.near_end = (self.checkpoint.reach < 230 and self.checkpoint.offset <= 65
                             and abs(self.checkpoint.preview) < 30)
        self.shore_step = self.reversed = False
        self.last_bank = None
        self._arm = self._turn_origin = None
        if self.route:
            if self.last_verified and now - self.last_verified.time < 10:
                self.route.relapse()
            self.scene = self.route.scenario(reason)
            self.preferred = self.route.preference(self.scene)
            if not self.reference and self.route.matched and self.route.direction:
                self.reference = Bank(self.route.direction, self.route.gap, 0.0)
        if self.phase == Phase.RETURN and not self.approach:
            # A facing change preserves the side veto, not a distance to walk back.
            self.reference = None
        self._interrupt_route()
        if self._recovering_loop:
            self.near_end = False
        self.anticipating = False
        self.started = self._strategy_since = now
        self.reason = reason
        self.strategy = "stationary"
        self.ticks = self.consistent = self.trial = self.yaw_cost = 0
        self.candidate = None
        self.losses += 1
        self.return_escalations += int(reason == "return" and bool(self.approach))
        self.streak += 1
        self.events.append(now)
        self.stable_since = None
        self.phase = Phase.UNCERTAIN

    def _record(self, now: float, success: bool) -> None:
        duration = now - self._strategy_since
        if not 0 < duration <= 30:
            return
        self.attempts[self.strategy] += 1
        self.outcomes[self.strategy] += int(success)
        if self.route and self.scene:
            self.route.record(self.scene, self.strategy, duration, success)

    def _use(self, strategy: str, now: float) -> None:
        if self.strategy != strategy:
            self._record(now, False)
            self.strategy = strategy
            self._strategy_since = now

    def expired(self, now: float, *, finishing_trial: bool = False) -> bool:
        limit = 18 if self.reason in ("parallel", "spin") else 30
        if finishing_trial and self.reason == "return":
            limit += 2  # Only finish an existing two-step trial, never restart a scan.
        return self.started is not None and (
            now - self.started >= 30 or self.streak > 3
            or (len(self.events) == 8 and now - self.events[0] < 60)
            or self.ticks >= limit
            or self.yaw_cost > _SEARCH_YAW_LIMIT + _CORNER_YAW_STEP
        )

    @staticmethod
    def _forward_ribbon(obs: Observation) -> bool:
        return (obs.offset <= 65 and obs.reach >= 170 and obs.rear >= 900
                and abs(obs.bearing) <= 24 and abs(obs.preview) <= 20
                and obs.bearing * obs.preview >= 0 and abs(obs.bearing - obs.preview) <= 12)

    def _straightened_return(self, origin: Observation, obs: Observation, walking: bool) -> bool:
        # Steering can put a now-centred ribbon farther from the pre-cast
        # bearing. Only a fresh, converging walking trial overrides that angle.
        step = self.return_trial
        if not walking or step is None or not 0 < obs.time - step.time <= 0.6:
            return False
        return bool(
            origin.bank and step.bank and obs.bank and origin.bank.side == step.bank.side == obs.bank.side
            and abs(step.bank.gap - obs.bank.gap) <= 25
            and max(abs(origin.bearing), abs(origin.preview)) <= 55
            and self._forward_ribbon(step) and self._forward_ribbon(obs)
            and step.bearing * obs.bearing >= 0 and abs(obs.bearing) <= abs(step.bearing) - 4
            and obs.offset < step.offset - 2
        )

    def _observe_return(self, plan: LineContour2DPlan, obs: Observation, walking: bool) -> Decision | None:
        origin, arm = self.checkpoint, self._return_arm
        visible = obs.visible
        heading_jump = origin is not None and abs(obs.bearing - origin.bearing) > 42
        # Keep the side across a missing shoreline, never reuse a stale bank distance.
        same_bank = not (self._return_side and obs.bank and self._return_side != obs.bank.side)
        if (not self.approach and arm is None and self.return_trial is None and not walking and same_bank
                and not plan.at_dead_end and (not visible or (heading_jump and abs(obs.bearing) <= 55))):
            # One settling frame after a measured turn, without steering on the old tangent.
            if obs.bank:
                self._return_side = obs.bank.side
            self._return_arm = obs
            return Decision(hold=True)
        if arm is not None:
            # Exactly one stationary check. Only a fresh view of the original
            # forward ribbon may proceed to the normal, braked walking trial.
            self._return_arm = None
            fresh = not walking and same_bank and 0 < obs.time - arm.time <= 0.6
            resumed = (fresh and visible and origin is not None and self._forward_ribbon(obs)
                       and abs(obs.bearing - origin.bearing) <= 22 and abs(obs.preview - origin.preview) <= 22)
            if (not self.approach and fresh and visible and arm.visible and origin and origin.bank and arm.bank and obs.bank
                    and origin.bank.side == arm.bank.side == obs.bank.side
                    and max(abs(origin.bearing), abs(origin.preview)) <= 55
                    and max(abs(origin.bank.gap - obs.bank.gap), abs(arm.bank.gap - obs.bank.gap)) <= 25
                    and self._forward_ribbon(arm) and self._forward_ribbon(obs)
                    and abs(arm.bearing - obs.bearing) <= 12 and abs(arm.offset - obs.offset) <= 12):
                # Two centred views on the same bank can replace a pre-cast heading,
                # never the subsequent walking check.
                self.checkpoint = obs
                resumed = True
            if not resumed:
                self.begin(arm.time, "return")
                self.ticks = 1  # Charge the held frame to the original recovery budget.
                if fresh and self.approach and obs.bearing * obs.preview >= 0:
                    self._arm = arm
                return None
        elif (visible and same_bank and origin is not None and not walking and self.return_trial is None
              and 55 < abs(obs.bearing) <= 98 and obs.bearing * obs.preview >= 0
              and obs.offset <= 95 and obs.reach >= 170 and obs.rear >= 900 and plan.mask_px >= 1500):
            self._return_arm = obs
            if obs.bank:
                self._return_side = obs.bank.side
            return Decision(hold=True)
        elif (not visible or not same_bank or obs.offset > 75 or abs(obs.bearing) > 55
              or (origin and heading_jump and not self._straightened_return(origin, obs, walking))):
            self.begin(obs.time, "return")
            return None

        if self.return_trial is None or not walking:
            self.return_trial = obs
            if obs.bank:
                self._return_side = obs.bank.side
            self.phase = Phase.RETURN
            return Decision()  # Centered live line: one walking check before new fish.
        trial = self.return_trial
        if (not 0 < obs.time - trial.time <= 0.6
                or (trial.bearing * obs.bearing < 0 and abs(trial.bearing - obs.bearing) > 22)):
            self.begin(obs.time, "return")
            return None
        self._finish_return()
        return None

    def _finish_return(self) -> None:
        self.return_successes += int(bool(self.approach))
        self.return_trial = self._return_arm = None
        self.approach = ()
        self._return_side = 0
        self.checkpoint = None

    def observe(
        self, plan: LineContour2DPlan, now: float, *, walking: bool, bank: Bank | None = None,
        road_connected: bool = False,
    ) -> Decision:
        last = self.recent(now)
        obs = Observation(
            now, plan.bearing_deg, plan.preview_bearing_deg, plan.dist_to_line_px, plan.reach_px, bank, plan.rear_px,
            visible=plan.found and not plan.at_dead_end and plan.mask_px >= 600 and plan.reach_px >= 130,
        )
        parallel = is_parallel_lane(plan)
        if not self.searching:
            if self.phase == Phase.RETURN:
                decision = self._observe_return(plan, obs, walking)
                if decision is not None:
                    return decision
            elif not plan.found and not plan.at_dead_end:
                self.begin(now, "missing")
            elif parallel:
                self.begin(now, "parallel")
            elif plan.found and not plan.at_dead_end and 0 < plan.mask_px < 600 and plan.reach_px < 130:
                self.begin(now, "fragment")
            elif plan.at_dead_end and (
                self._recovering_loop or (self.route and self.route.matched)
                or (last and walking and now - last.time < 0.45 and last.reach > 300)
            ):
                self.begin(now, "abrupt_end")
        if self.searching:
            result = self._recover(plan, obs, parallel, walking=walking, road_connected=road_connected)
            if self.searching:
                return result
        if walking and plan.found and not plan.at_dead_end:
            # Count only consecutive walking samples. A bank stop pauses rather
            # than erases earlier verified progress; no fishing time is credited.
            if self.stable_since is not None and 0 < now - self.stable_since <= 0.6:
                self.stable_s += now - self.stable_since
            self.stable_since = now
            if self.stable_s >= 10:
                self.streak = 0
                self._recovering_loop = False
        else:
            self.stable_since = None
        if obs.visible and obs.offset <= 100:
            self.history.append(obs)
        self.phase = Phase.TURN if abs(obs.preview) > 18 or abs(obs.bearing) > 15 else Phase.PATROL
        return Decision()

    def _verified(self, obs: Observation) -> Decision:
        assert self.started is not None
        now = obs.time
        if self.approach or self.reason == "return":
            self._finish_return()
        self._record(now, True)
        self.last_verified = obs
        self.last_strategy = self.strategy
        self.last_yaw_cost = self.yaw_cost
        self.successes += 1
        self.recovery_s += now - self.started
        self.started = None
        self.turn_sign = 0
        self.history.clear()
        return Decision()

    def _same_road_probe(
        self, plan: LineContour2DPlan, obs: Observation, bank: Bank, prior: tuple[float, float, float] | None,
    ) -> bool:
        # Before learning a bank, require two stationary views of the same
        # nearby stripe, with a continuous road and space before the water.
        dx = plan.seed_xy[0] - PLAYER_TILE_CENTER_XY[0]
        if (self.turn_sign not in (0, bank.side) or obs.reach < 250 or plan.mask_px < 1500 or obs.rear < 900
                or bank.gap < 160 or abs(bank.slope) >= 0.25 or not 80 <= dx * bank.side <= 125
                or not 65 <= bank.gap - abs(dx) <= 150):
            return False
        self._road_sample = obs.time, dx, bank.gap
        if prior is None:
            return False
        then, old_dx, old_gap = prior
        return 0 < obs.time - then <= 0.6 and abs(old_dx - dx) <= 12 and abs(old_gap - bank.gap) < 12

    def _probe_progress(self, plan: LineContour2DPlan, obs: Observation) -> bool:
        # The contour offset includes a vertical penalty. A small sideways
        # correction can succeed without bringing that score below 95 px.
        if not self.shore_step or not self._road_sample or not obs.bank or obs.offset > 110:
            return False
        then, old_dx, old_gap = self._road_sample
        dx = plan.seed_xy[0] - PLAYER_TILE_CENTER_XY[0]
        progress = abs(old_dx) - abs(dx)
        bank_progress = old_gap - obs.bank.gap
        return (0 < obs.time - then <= 2.0 and old_dx * obs.bank.side > 0 and 0 < dx * obs.bank.side <= 90
                and progress >= 12 and bank_progress >= 12 and abs(progress - bank_progress) <= 12)

    def _continues_bend(self, prev: Observation, obs: Observation, walking: bool) -> bool:
        # On the last walking check a short approach can open onto the long arm of a bend.
        return (
            self.reason == "return" and self.trial == 2 and walking and 0 < obs.time - prev.time <= 0.6
            and 130 <= prev.reach < 200 and obs.reach >= 2 * prev.reach
            and max(prev.offset, obs.offset) <= 65 and abs(obs.offset - prev.offset) <= 20
            and 0 < abs(prev.bearing) < 25 and abs(obs.bearing) > abs(prev.bearing)
            and abs(obs.bearing - prev.bearing) <= 30 and prev.bearing * obs.bearing > 0
            and obs.preview * obs.bearing > 0 and prev.preview * prev.bearing > 0
            and not (obs.bank and prev.bank and obs.bank.side != prev.bank.side)
        )

    def _recover(
        self, plan: LineContour2DPlan, obs: Observation, parallel: bool, *, walking: bool, road_connected: bool,
    ) -> Decision:
        assert self.started is not None
        bank, reference = obs.bank, self.reference
        same_side = not (bank and ((reference and bank.side != reference.side)
                                  or (self._return_side and bank.side != self._return_side)))
        # Only a repeated lateral arm authorizes a real pivot.  A single stub
        # behind the feet can be either an overshot bend or another road.
        sign = 1 if obs.bearing > 0 else -1
        if self.reason == "return" and self.turn_sign and obs.time >= self._return_turn_until:
            self.turn_sign = 0
            self._arm = None
        usable = (
            obs.visible and not parallel and (obs.offset <= 95 or self._probe_progress(plan, obs))
            and abs(obs.bearing) <= 55
            and same_side and (not self.turn_sign or obs.bearing * self.turn_sign > -22)
        )
        prev = self.candidate
        fresh = (prev is not None and 0 <= obs.time - prev.time <= 0.6
                 and (not self.trial or (walking and obs.time > prev.time))
                 and not (prev.bank and bank and prev.bank.side != bank.side))
        continuous = prev is not None and fresh and abs(obs.offset - prev.offset) <= 45 and (
            abs(obs.bearing - prev.bearing) <= 22 or self._continues_bend(prev, obs, walking)
        )
        # The first verified walking step can shorten the last open leg below 130px.
        # Only grant the existing second trial, never accept a short fragment from rest.
        shortening = (
            self.reason == "return" and self.near_end and self.trial == 1 and walking
            and prev is not None and 0 < obs.time - prev.time <= 0.6 and 130 <= prev.reach < 200
            and plan.found and not plan.at_dead_end and not parallel and same_side and not self.turn_sign
            and plan.mask_px >= 600 and plan.rear_px >= 900 and 90 <= obs.reach < 130
            and 12 <= prev.reach - obs.reach <= 65 and max(prev.offset, obs.offset) <= 65
            and abs(obs.bearing) < 25 and abs(obs.bearing - prev.bearing) <= 12
            and not (self.route and self.route.matched)
        )
        # On a short open leg the second trial step can reach the actual end.
        # Hand a shrinking, centered ribbon back to the normal multi-frame end guard.
        reached_end = (not self._recovering_loop and self.trial >= 2
                       and prev is not None and prev.reach < 200
                       and prev.offset <= 65 and plan.at_dead_end and plan.rear_px >= 900
                       and same_side and not self.turn_sign)
        # Extra frames can finish the same open-leg checks as regular frames.
        # A held movement key alone is not progress on a frozen capture.
        finishing = (
            self.trial > 0 and walking and prev is not None and 0 < obs.time - prev.time <= 0.6
            and ((reached_end and self.near_end) or (
                (usable or shortening) and continuous
                and (obs.offset < prev.offset - 2 or abs(obs.reach - prev.reach) >= 8)
            ))
        )
        if self.expired(obs.time, finishing_trial=finishing):
            self._record(obs.time, False)
            self.phase = Phase.FAILED
            return Decision(hold=True)
        self.ticks += 1
        # After a cast the corner may narrow below the pivot angle while the
        # stripe is still outside walking tolerance. Finish on live evidence.
        trim = (
            self.reason == "return" and self.turn_sign == sign and 25 < abs(obs.bearing) <= 55
            and 95 < obs.offset <= 135 and obs.preview * sign > 0 and obs.reach >= 130
            and 0 < (plan.seed_xy[0] - PLAYER_TILE_CENTER_XY[0]) * sign <= 90
            and abs(plan.seed_xy[1] - PLAYER_TILE_CENTER_XY[1]) <= 40
        )
        arm = (plan.found and not plan.at_dead_end and not parallel and plan.mask_px >= 600
               and (55 < abs(obs.bearing) <= 98 or trim) and obs.reach >= 110 and obs.offset <= 225
               and same_side and self.reason not in ("spin", "parallel")
               and (not self.turn_sign or sign == self.turn_sign))
        prior_arm = self._arm
        confirmed_arm = (
            arm and prior_arm is not None and 0 < obs.time - prior_arm.time <= 0.6
            and prior_arm.bearing * obs.bearing > 0 and prior_arm.bearing * prior_arm.preview >= 0
            and obs.bearing * obs.preview >= 0 and not (prior_arm.bank and bank and prior_arm.bank.side != bank.side)
        )
        # Blind sweeps can spend most of the yaw budget before a real corner appears.
        # Allow one final stationary correction only if the last turn visibly helped.
        finishing_turn = (
            confirmed_arm and self.strategy == "corner" and self.yaw_cost <= _SEARCH_YAW_LIMIT
            and self.ticks <= 26  # Leave four frames for stationary and walking verification.
            and abs(obs.bearing) <= 68 and prior_arm is not None and abs(prior_arm.bearing) - abs(obs.bearing) >= 4
            and obs.offset <= 75 and obs.reach >= 200 and obs.preview * obs.bearing > 0
        )
        self._arm = obs if arm else None
        if not arm:
            self._turn_origin = None
        # A quick return may walk off a short straight in one step. Only that
        # walking frame can start a rear-only vote; recheck from rest without steering.
        step = self.return_trial
        rear_only = (
            step is not None and self.near_end and self.checkpoint is not None
            and max(abs(self.checkpoint.bearing), abs(step.bearing)) < 25
            and max(abs(self.checkpoint.preview), abs(step.preview)) < 18
            and step.reach < 200 and step.offset <= 65 and step.rear >= 900
            and (self._last_end_vote < obs.time <= self._last_end_vote + 0.6 if self.end_votes
                 else walking and step.time < obs.time <= step.time + 0.6)
            and not plan.found and plan.at_dead_end and plan.mask_px >= 600
            and plan.rear_px >= 0.75 * max(plan.mask_px, step.rear)
            and (not bank or all(not b or bank.side == b.side for b in (step.bank, self.last_bank)))
        )
        if not rear_only:
            self.return_trial = None
        if (self.near_end and plan.at_dead_end and plan.rear_px >= 900 and same_side and not self.yaw_cost
                and (self.reason != "return" or rear_only or (plan.found and obs.offset <= 65 and abs(obs.bearing) < 30))):
            self.end_votes += 1
            self._last_end_vote = obs.time
            if self.end_votes >= 3:
                return self._verified(obs)
        else:
            self.end_votes = 0
        if usable or shortening or reached_end:
            if not (continuous or (reached_end and fresh)):
                self.consistent = self.trial = 0
            self.candidate = obs
            self.consistent += 1
            self.phase = Phase.VERIFY
            if self.consistent < 2:
                return Decision(hold=True)
            if self.trial < 2:
                self.trial += 1
                return Decision()
            return self._verified(obs)
        self.consistent = self.trial = 0
        self.candidate = None
        self.phase = Phase.UNCERTAIN if self.ticks <= 5 else Phase.SEARCH
        turn_step = _CORNER_YAW_STEP // 2 if trim else _CORNER_YAW_STEP
        # Allow one frame of camera lag. A stalled arm vetoes further pivots,
        # not the scheduled pitch reset or a later search if the line disappears.
        start = self._turn_origin
        stalled = (start is not None and start.bearing * obs.bearing > 0
                   and abs(obs.bearing) > abs(start.bearing) - 4 and obs.offset > start.offset - 12)
        if (self.align_camera and confirmed_arm and not stalled
                and (self.yaw_cost + turn_step <= _SEARCH_YAW_LIMIT or finishing_turn)):
            if self.reason == "return" or self.just_recovered(self.started):
                self._turn_origin = prior_arm if self.strategy == "corner" else None
            if self.reason == "return":
                self.turn_sign = sign
                self._return_turn_until = obs.time + 1.2
            self._use("corner", obs.time)
            self.yaw_cost += turn_step
            return Decision(hold=True, yaw=sign * turn_step)
        previous, self.last_bank = self.last_bank, bank
        first_probe = {"shore": 4, "scan": 10, "stationary": 8}.get(self.preferred, 5)
        # A distant parallel line is not a target unless an independent bank
        # displacement predicts the same signed correction to within half a tile.
        visible_offset = (parallel and bank and reference and obs.reach >= 180 and plan.mask_px >= 600
                          and abs(plan.seed_xy[0] - PLAYER_TILE_CENTER_XY[0]
                                  - bank.side * (bank.gap - reference.gap)) <= 45)
        if not self.shore_step:
            prior, self._road_sample = self._road_sample, None
            if (self.reason == "parallel" and parallel and road_connected and not walking
                    and not plan.at_dead_end and bank and same_side and (reference is None or visible_offset)
                    and self._same_road_probe(plan, obs, bank, prior) and first_probe <= self.ticks <= 14):
                self.shore_step = True
                self._use("shore", obs.time)
                return Decision(hold=True, pulse="right" if bank.side > 0 else "left")
        if ((not plan.found or visible_offset) and not plan.at_dead_end and reference and bank and same_side
                and previous and previous.side == bank.side and abs(previous.gap - bank.gap) < 12
                and abs(bank.slope) < 0.25 and not self.shore_step and not self.turn_sign
                and self.reason in ("missing", "return", "parallel") and first_probe <= self.ticks <= 15):
            # Positive error means we are farther inland. Never step into
            # water or chase a distant pond. Only one lateral probe per loss.
            delta = bank.gap - reference.gap
            if 28 <= abs(delta) <= (160 if visible_offset else 115) and (delta < 0 or bank.gap >= 145):
                self.shore_step = True
                self._use("shore", obs.time)
                return Decision(hold=True, pulse="right" if delta * bank.side > 0 else "left")
        if (self.ticks >= 11 and not self.reversed and self.turn_sign and plan.at_dead_end
                and plan.rear_px >= 1600 and self.reason == "abrupt_end" and not self.approach):
            self.reversed = True
            self._use("backtrack", obs.time)
            return Decision(hold=True, pulse="backward")
        # Do not rotate onto a parallel road, or add rotation after a failed U-turn.
        if (self.align_camera and self.reason not in ("parallel", "spin") and not parallel
                and not arm and not self.shore_step
                and not (self.reason == "return" and self.turn_sign)):
            sign = self.turn_sign or 1
            first_scan = {"scan": 5, "stationary": 8, "shore": 8}.get(self.preferred, 6)
            yaw = {first_scan: 100, first_scan + 2: -200, first_scan + 4: 100,
                   18: 190, 22: -380, 26: 190}.get(self.ticks, 0) * sign
            if yaw and self.yaw_cost + abs(yaw) <= _SEARCH_YAW_LIMIT:
                self._use("scan", obs.time)
                self.yaw_cost += abs(yaw)
                return Decision(hold=True, yaw=yaw)
        if self.ticks == 13 and self.align_camera:
            self._use("reinit", obs.time)
            self._arm = None
            self.history.clear()
            return Decision(hold=True, pitch=True)
        return Decision(hold=True)
