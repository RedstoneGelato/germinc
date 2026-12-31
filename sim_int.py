#!/usr/bin/env python3
"""simulator.py on the international field with the 2027 international rules:  python sim_int.py  (same options)."""
import math
import os
import sys

if "--rcja-strategy" in sys.argv:
    os.environ["GERMINC_RCJA_STRATEGY"] = "1"
RCJA_STRATEGY = os.environ.get("GERMINC_RCJA_STRATEGY") == "1"
if "--opp-as-is" in sys.argv:
    os.environ["GERMINC_OPP_AS_IS"] = "1"
OPP_LEGAL = os.environ.get("GERMINC_OPP_AS_IS") != "1"

import field_int  # noqa: E402

field_int.install()
if not RCJA_STRATEGY:
    import strategy_int  # noqa: E402
    sys.modules["strategy"] = strategy_int

import simulator as S  # noqa: E402

field = field_int
NO_PROGRESS_TIME = 5.0
PUSHING_TIME = 0.0       # s of contact before the referee calls pushing (rule 2.6.3: at once)
PUSHING_APART = 0.3      # s the robots must be apart before the same contact can be called again
PUSHER_GAP = 2.0
PUSHER_OUT_SPEED = 10.0
PUSH_GOAL_WINDOW = 0.5
S.DAMAGED_TIME = 60.0
S.BALL_SPIN = True   # ball live up to the walls here, so spin off the walls matters
KICKOFF_CIRCLE_R = 30.0
KICKOFF_BLOCK = os.environ.get("GERMINC_KICKOFF_BLOCK", "1") == "1"


def load_code(folder):
    import importlib.util
    folder = S.code_folder(folder)
    names = [k for k in S.CODE_MODULES if k != "field"]
    saved = {k: sys.modules.pop(k) for k in names if k in sys.modules}
    sys.path.insert(0, os.path.abspath(folder))
    try:
        mods = {}
        for k in names:
            if not os.path.isfile(os.path.join(folder, k + ".py")):
                continue
            own_int = os.path.join(folder, "strategy_int.py")
            if k == "strategy" and os.path.isfile(own_int):      # a past version with its own international strategy
                spec = importlib.util.spec_from_file_location(k, own_int)
                mods[k] = sys.modules[k] = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mods[k])
                mods[k].INT_LEGAL = True
                continue
            mods[k] = importlib.import_module(k)
            if k == "robot_config":
                mods[k].MAX_OUT = field.max_out(mods[k].ROBOT_RADIUS)
            elif k in ("lines", "world"):
                mods[k].IGNORE_INNER_LINES = True
    finally:
        sys.path.pop(0)
        for k in names:
            sys.modules.pop(k, None)
        sys.modules.update(saved)
    if OPP_LEGAL and "strategy" in mods and not getattr(mods["strategy"], "INT_LEGAL", False):
        legal_opponent(mods["strategy"])
    return S.Code(os.path.basename(os.path.normpath(folder)), mods)


def legal_opponent(mod):
    import strategy_int as SI
    for name, goalie in (("GoalieStrategy", True), ("StrikerStrategy", False)):
        cls = getattr(mod, name, None)
        if cls is None or getattr(cls.update, "int_legal", False):
            continue
        orig = cls.update

        def update(self, world, compass, mate, line_touches, _orig=orig, _goalie=goalie):
            out = _orig(self, world, compass, mate, line_touches)
            if not hasattr(self, "_int_guard"):
                self._int_guard = SI.BoxGuard()
            role = getattr(self, "role", None)
            defending = role == "defender" if role is not None else _goalie
            mate_on = bool(mate) and mate.get("bot active") == 1
            own = SI.R - SI.BOX_POKE if defending or not mate_on else -(SI.R + 4.0)
            way, heading, dribbler = out
            limits = {-1: own, 1: SI.R - SI.BOX_POKE}
            return list(self._int_guard.allowed_way(way, world.pose, limits, brake=not _goalie)), heading, dribbler
        update.int_legal = True
        cls.update = update


S.load_code = load_code


def _sgn_of(team):
    return -1.0 if team == "us" else 1.0


def _free_spots(sim, ignore=None):
    bodies = [b for b in sim.on_field if b is not ignore]
    free = [p for p in field.NEUTRAL_SPOTS if all(math.hypot(p[0] - b.x, p[1] - b.y) > b.r + 10 for b in bodies)]
    return free or list(field.NEUTRAL_SPOTS)


def _furthest_spot(sim, ignore=None):
    bx, by = sim.ball if sim.ball_away_until is None else sim.ball_out_at
    return max(_free_spots(sim, ignore), key=lambda p: math.hypot(p[0] - bx, p[1] - by))


def _out_reason(b):
    if field.touches_wall(b.x, b.y, b.r, 0.3):
        return "wall"
    for sgn in (1.0, -1.0):
        if field.fully_in_penalty(b.x, b.y, b.r, sgn):
            return "penalty area"
    return None


def _out_dir(b, why):
    if why == "wall":
        gx = field.WALL_W / 2 - abs(b.x)
        gy = field.WALL_L / 2 - abs(b.y)
        return (math.copysign(1.0, b.x), 0.0) if gx < gy else (0.0, math.copysign(1.0, b.y))
    sgn = max((1.0, -1.0), key=lambda s: field.penalty_depth(b.x, b.y, s))
    e = 0.5
    gx = field.penalty_depth(b.x + e, b.y, sgn) - field.penalty_depth(b.x - e, b.y, sgn)
    gy = field.penalty_depth(b.x, b.y + e, sgn) - field.penalty_depth(b.x, b.y - e, sgn)
    n = math.hypot(gx, gy) or 1.0
    return (gx / n, gy / n)


def pushed_out(self, b, why):
    if self.t - b.opp_contact_t > S.PUSHED_TIME:
        return False
    n = _out_dir(b, why)
    if b.vx * n[0] + b.vy * n[1] < S.PUSHED_OUT_SPEED:
        return True
    return any(o.team != b.team and math.hypot(o.x - b.x, o.y - b.y) < o.r + b.r + PUSHER_GAP
               and o.vx * n[0] + o.vy * n[1] > PUSHER_OUT_SPEED for o in self.on_field)


def push_back_in(self, b, why):
    if why == "wall":
        b.x = max(-(field.WALL_W / 2 - b.r - 3), min(field.WALL_W / 2 - b.r - 3, b.x))
        b.y = max(-(field.WALL_L / 2 - b.r - 3), min(field.WALL_L / 2 - b.r - 3, b.y))
    else:
        n = _out_dir(b, why)
        sgn = max((1.0, -1.0), key=lambda s: field.penalty_depth(b.x, b.y, s))
        while field.penalty_depth(b.x, b.y, sgn) > b.r - 3:
            b.x -= n[0]
            b.y -= n[1]
    self.count(f"{b.name} pushed out, back at once")
    self.log(f"{b.name} pushed out - put straight back")


def _own_corner(sim, b):
    """Rule 2.8.4: in one of its own corners, off the white lines, facing its own goal. The corner further from the ball."""
    x, y = field.PLAY_W / 2 - field.LINE_W - b.r - 3, _sgn_of(b.team) * (field.PLAY_L / 2 - field.LINE_W - b.r - 3)
    others = [o for o in sim.on_field if o is not b]
    spots = [(sx * (x - back), y) for back in (0.0, 15.0) for sx in (1.0, -1.0)]
    free = [p for p in spots if all(math.hypot(p[0] - o.x, p[1] - o.y) > b.r + o.r + 2 for o in others)] or spots
    x, y = max(free[:2], key=lambda p: math.hypot(p[0] - sim.ball[0], p[1] - sim.ball[1]))
    return x, y, math.atan2(x, _sgn_of(b.team) * field.ATTACK_GOAL_Y - y)


def put_back(self, b):
    x, y, h = _own_corner(self, b)
    b.removed_until = None
    b.place(x, y, h)
    if isinstance(b, S.SimRobot):
        b.paused = True
        b.return_at = self.t + 0.5
    self.count(f"{b.name} back in its corner")
    self.log(f"{b.name} back on the field, in its own corner")


def return_waiting(self):
    """Rule 2.8.1: robots whose minute is up come back at the next interruption. True if any did."""
    waiting = [b for b in self.robots + self.opponents if b.removed_until is not None and self.t >= b.removed_until]
    for b in waiting:
        self.put_back(b)
    return bool(waiting)


def place_ball(self, spot, why):
    if self.held_by is not None:
        self.release("ball replaced")
    self.ball, self.ball_v = list(spot), [0.0, 0.0]
    self.last_restart = self.t
    self.ball_out_since, self.progress = None, (list(spot), self.t)
    self.log(f"ball {why} -> neutral spot ({spot[0]:.0f},{spot[1]:.0f})")
    return_waiting(self)


def multiple_defence(self):
    """Rule 2.6.2: only in the team's own penalty area."""
    bx, by = self.ball
    for team in ("us", "them"):
        mine = [b for b in self.on_field if b.team == team and field.partly_in_penalty(b.x, b.y, b.r, _sgn_of(team))]
        if len(mine) < 2:
            continue
        far = max(mine, key=lambda b: math.hypot(b.x - bx, b.y - by))
        if self.held_by is far:
            self.release("multiple defence")
        x, y = _furthest_spot(self, ignore=far)
        far.place(x, y)
        self.count(f"{far.name} moved (multiple defence)")
        self.log(f"{far.name}: multiple defence - moved to a neutral spot")
        return_waiting(self)


def _pushed_defender(self):
    """Rule 2.6.3: robot-robot or robot-ball-robot contact while the defender reaches the pushing line in front of its
    own goal. Robot-robot contact only counts when one of the two has the ball: the rule text does not say so, but a
    bump away from the ball should not move it. Returns the defender's team, or None."""
    bx, by = self.ball

    def on_ball(c):
        return self.held_by is c or math.hypot(c.x - bx, c.y - by) < c.r + S.BALL_RADIUS + 1.0

    for d in self.on_field:
        if not field.reaches_pushing_line(d.x, d.y, d.r, _sgn_of(d.team)):
            continue
        for a in self.on_field:
            if a.team == d.team:
                continue
            touching = math.hypot(a.x - d.x, a.y - d.y) <= a.r + d.r + 0.5
            if (on_ball(a) or on_ball(d)) if touching else (on_ball(a) and on_ball(d)):
                return d.team
    return None


def pushing(self):
    if self.ball_away_until is not None or self.goal_timer is not None:
        return
    who = _pushed_defender(self)
    if who is None:
        if self.t - self._push_t > PUSHING_APART:
            self._push_since, self._push_called = None, False
        return
    self._push_t = self.t
    if self._push_since is None:
        self._push_since = self.t
    if not self._push_called and self.t - self._push_since >= PUSHING_TIME:
        self._push_called = True
        self.count(f"pushing in {who} area")
        place_ball(self, _furthest_spot(self), "pushing")


def bookkeeping(self):
    bx, by = self.ball
    in_goal = (abs(bx) < field.GOAL_W / 2 and
               field.ATTACK_GOAL_Y + S.BALL_RADIUS < abs(by) < field.GOAL_BACK_Y)
    if self.goal_timer is None and in_goal and (self.t - self._push_t < PUSH_GOAL_WINDOW
                                                or _pushed_defender(self) is not None):
        self.count("goal disallowed (pushing)")
        place_ball(self, _furthest_spot(self), "goal disallowed (pushing)")
        bx, by = self.ball
        in_goal = False
    if self.goal_timer is None and in_goal:
        who = "us" if by > 0 else "them"
        self.score[who] += 1
        for sh in reversed(self.shots):
            if sh["team"] == who and self.t - sh["t"] < 1.5:
                sh["goal"] = True
                break
        self.count(f"goal {who} " + ("kicked" if self.t - self.last_kick < 1.5 else "pushed"))
        self.log(f"GOAL for {who}  ({self.score['us']}-{self.score['them']})")
        self.last_scorer = who
        self.goal_timer = self.t + 1.0
    if self.goal_timer is not None and self.t >= self.goal_timer:
        self.kickoff()
        return
    if self.goal_timer is None:
        if math.hypot(bx - self.progress[0][0], by - self.progress[0][1]) > 5:
            self.progress = ([bx, by], self.t)
        if self.t - self.progress[1] > NO_PROGRESS_TIME:
            if return_waiting(self):      # rule 2.7.3: first the waiting robots, then the ball if it is still stuck
                self.progress = ([bx, by], self.t)
            else:
                self.count("ball no progress")
                self.place_ball_neutral("no progress")
    for b in self.robots + self.opponents:
        if b.removed_until is not None:
            continue
        why = _out_reason(b)
        if why and not b.was_out:
            b.outs += 1
            if pushed_out(self, b, why):
                push_back_in(self, b, why)
                why = None
            else:
                self.count(f"{b.name} out ({why})")
                self.take_off(b)
        b.was_out = bool(why)
    self.multiple_defence()
    pushing(self)
    for r in self.players:
        if r.return_at is not None and self.t >= r.return_at:
            r.return_at = None
            if self.start_at is None:
                r.paused = False
        pose = r.bot.loc.get()
        if not r.paused and pose.confident and r.name in self.loc_err:
            self.loc_err[r.name].append(math.hypot(pose.x - r.x, pose.y - r.y))


_kickoff = S.Sim.kickoff


def kickoff(self):
    self._push_since, self._push_called, self._push_t = None, False, -1e9
    _kickoff(self)
    for b in self.robots + self.opponents:
        if "goalie" in b.name or not isinstance(b, S.SimRobot):
            continue
        sgn = _sgn_of(b.team)
        if KICKOFF_BLOCK and self.last_scorer == b.team:
            jitter = b.x - math.copysign(S.KICKOFF_SIDE, b.x)
            b.place(jitter, sgn * (KICKOFF_CIRCLE_R + b.r + 2))
        elif field.partly_in_penalty(b.x, b.y, b.r, sgn):
            b.place(b.x, sgn * (field.ATTACK_GOAL_Y - field.PENALTY_D - b.r - 3))


S.Sim.bookkeeping = bookkeeping
S.Sim.multiple_defence = multiple_defence
S.Sim.put_back = put_back
S.Sim.kickoff = kickoff


def main():
    args = [a for a in sys.argv[1:] if a not in ("--rcja-strategy", "--opp-as-is")]
    if args and args[0] == "--arena":
        import arena
        sys.argv = ["arena.py"] + args[1:]
        return arena.main()
    sys.argv = ["simulator.py"] + args
    return S.main()


if __name__ == "__main__":
    sys.exit(main())
