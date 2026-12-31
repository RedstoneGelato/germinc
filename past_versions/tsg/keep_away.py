"""Keep-away mode for the striker: once it holds the ball, keep it instead of attacking the goal.
Switched on mid-game by robot_config.KEEP_AWAY_SWITCH_PIN (common.run_robot sets KEEP_AWAY every tick), or by
setting KEEP_AWAY = True here. Used by strategy.py and strategy_int.py when the striker has the ball in its dribbler.
Each tick it tries KA_DIRS drive directions and drives (facing forward, so the dribbler keeps the ball) toward the
point KA_LOOK cm away with the most room from where the opponents will be, keeping off the lines, out of both penalty
areas, and leaning toward their half. Once it faces our own goal (its body between the ball and the opponents up the
field) it keeps facing that way and backs up the field instead, while there is a way up. The robot never stops with the
ball, so the ball keeps moving (no lack of progress) and never sits squeezed against an opponent."""
import math

KEEP_AWAY = False
KA_DIRS = 24                # drive directions tried
KA_LOOK = 40.0              # cm: each direction is judged at the point this far ahead
KA_PREDICT = 0.5            # s: opponents moved along their velocity this far
KA_ROOM_MAX = 60.0          # cm: more room than this from the nearest opponent counts the same
KA_EDGE = 30.0              # cm: points closer than this to a line lose 2 per cm
KA_TURN = 12.0              # room (cm) a turn of 1 rad costs (turning with the ball is slow)
KA_UPFIELD = 0.05           # room (cm) gained per cm further up the field (lose it far from our goal)
KA_STICK = 6.0              # room (cm) bonus for keeping the last direction (no dithering)
KA_SPD = 0.7                # drive speed multiplier while keeping the ball
KA_SHOT_RANGE = 60.0        # cm: still kick a sure goal: facing an open goal this close
KA_BACK_FY = -0.5           # forward y below this (facing our own goal): carry the ball backwards up the field
KA_BACK_STAY = -0.2         # ... and keep carrying backwards until forward y rises above this
KA_BACK_DY = 0.5            # backwards carry only drives this far up the field or more (direction y)
KA_BACK_SPD = 0.45          # drive speed multiplier backing up (the dribbler drops the ball reversing fast)


def _best(me, fwd_angle, enemies, prev, fld, r, back):
    """(score, direction, room) of the best drive direction, or None. back: only up-field directions, judged facing
    away from where the robot drives."""
    half_w, half_l = fld.PLAY_W / 2, fld.PLAY_L / 2
    box_x, box_y = fld.PENALTY_W / 2 + r, half_l - fld.PENALTY_D - r
    best = None
    for k in range(KA_DIRS):
        a = 2 * math.pi * k / KA_DIRS
        d = (math.cos(a), math.sin(a))
        if back and d[1] < KA_BACK_DY:
            continue
        p = (me[0] + d[0] * KA_LOOK, me[1] + d[1] * KA_LOOK)
        edge = min(half_w - abs(p[0]), half_l - abs(p[1]))
        if edge < r + 4.0 or (abs(p[0]) < box_x and abs(p[1]) > box_y):
            continue
        room = min([math.hypot(p[0] - q[0], p[1] - q[1]) - 2 * r for q in enemies], default=KA_ROOM_MAX)
        face = a + math.pi if back else a
        turn = abs((face - fwd_angle + math.pi) % (2 * math.pi) - math.pi)
        score = (min(room, KA_ROOM_MAX) - 2.0 * max(0.0, KA_EDGE - edge) - KA_TURN * turn + KA_UPFIELD * p[1])
        if prev is not None and d[0] * prev[0] + d[1] * prev[1] > math.cos(math.radians(20)):
            score += KA_STICK
        if best is None or score > best[0]:
            best = (score, d, room)
    return best


def choose(me, compass, opponents, velocities, prev, fld, r, prev_back=False):
    """(drive direction, facing direction, room from the nearest predicted opponent, backwards) - directions are unit
    vectors in the field frame. prev = the last drive direction or None; prev_back = the last call's backwards;
    fld = the field module; r = robot radius."""
    enemies = [(o[0] + v[0] * KA_PREDICT, o[1] + v[1] * KA_PREDICT) for o, v in zip(opponents, velocities)]
    fwd_angle = compass + math.pi / 2        # compass 0 = facing +y
    if math.sin(fwd_angle) < (KA_BACK_STAY if prev_back else KA_BACK_FY):
        best = _best(me, fwd_angle, enemies, prev, fld, r, True)
        if best is not None:
            d = best[1]
            return d, (-d[0], -d[1]), best[2], True
    best = _best(me, fwd_angle, enemies, prev, fld, r, False)
    if best is None:                         # boxed in by lines: head for the middle
        n = math.hypot(me[0], me[1]) or 1.0
        d = (-me[0] / n, -me[1] / n)
        return d, d, 0.0, False
    return best[1], best[1], best[2], False


def _self_check():
    import field
    # alone in the middle facing up: keeps going up (no turn, up-field)
    d, face, room, back = choose((0.0, 0.0), 0.0, [], [], None, field, 11.0)
    assert d[1] > 0.95 and face == d and room == KA_ROOM_MAX and not back
    # an opponent straight ahead: turns away from it
    d, _, _, _ = choose((0.0, 0.0), 0.0, [(0.0, 30.0)], [(0.0, 0.0)], None, field, 11.0)
    assert d[1] < 0.5
    # near the right line facing it: turns back in
    d, _, _, _ = choose((field.PLAY_W / 2 - 20.0, 0.0), -math.pi / 2, [], [], None, field, 11.0)
    assert d[0] < 0.5
    # facing our own goal in our half: backs up the field, still facing our goal
    d, face, _, back = choose((0.0, -40.0), math.pi, [(10.0, 20.0)], [(0.0, 0.0)], None, field, 11.0)
    assert back and d[1] >= KA_BACK_DY and face[1] < -0.4
    # facing our own goal up against their penalty area: no way up, so turns as usual
    _, _, _, back = choose((0.0, field.PLAY_L / 2 - field.PENALTY_D - 30.0), math.pi, [], [], None, field, 11.0)
    assert not back


_self_check()
