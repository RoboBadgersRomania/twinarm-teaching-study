"""Waypoint programs: the Python twin of the Teensy's "w m" (motorcontroller.ino, makeProgram).

A point is the commanded pose the follower was told when it was saved, in the Teensy's units:
    (joint 1, joint 2, joint 3, joint 4 in deg from the arm zero, turret deg, gripper % as sent with "p")
The take goes from point to point with minimum-jerk segments:
    T = max(T_MIN, largest move of joints 1-4 and turret / V_NOM)
and a gripper change gets a segment of its own, T_MIN long, with the arm still, after the arm has arrived. A point that
repeats the pose of the one before gets no arm segment. The take is sampled every dt (the Teensy's TAKE_MS, 10 ms)
and starts with the first point.
"""

T_MIN = 0.8        # s, shortest segment (approved for the study, 2026-12-04)
V_NOM = 30.0       # deg/s, the speed a segment's largest move runs at on average (approved, 2026-12-04)
ARM_AXES = 5       # joints 1-4 and turret; the gripper is the 6th value
STILL_DEG = 0.05   # an arm move this small is no move
GRIP_STILL = 0.5   # % of gripper: a change this small is no change
MAX_POINTS = 64    # the Teensy's WP_MAX


def min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def segment_time(a, b):
    """Seconds the arm segment from pose a to pose b takes, 0 when it does not move."""
    far = max(abs(b[k] - a[k]) for k in range(ARM_AXES))
    return 0.0 if far < STILL_DEG else max(T_MIN, far / V_NOM)


def steps(seconds, dt):
    return max(1, round(seconds / dt))


def make_take(points, dt=0.01):
    """The samples of the take the Teensy makes from these points, each a list of 6 values."""
    if not points:
        return []
    take = [list(points[0])]
    for a, b in zip(points, points[1:]):
        t = segment_time(a, b)
        if t:
            n = steps(t, dt)
            for i in range(1, n + 1):
                f = min_jerk(i / n)
                take.append([a[k] + (b[k] - a[k]) * f for k in range(ARM_AXES)] + [a[5]])
        if abs(b[5] - a[5]) > GRIP_STILL:
            n = steps(T_MIN, dt)
            for i in range(1, n + 1):
                take.append(list(b[:ARM_AXES]) + [a[5] + (b[5] - a[5]) * min_jerk(i / n)])
    return take


def duration(points, dt=0.01):
    """Seconds the take lasts at 100 %."""
    return (len(make_take(points, dt)) - 1) * dt


if __name__ == "__main__":  # a quick look: three points, one gripper change
    pts = [(0, 0, 0, 0, 0, 100), (30, -20, 10, 0, 15, 100), (30, -20, 10, 0, 15, 0), (0, 0, 0, 0, 0, 0)]
    for a, b in zip(pts, pts[1:]):
        print("segment %s -> %s: arm %.2f s" % (a, b, segment_time(a, b)))
    print("take: %d samples, %.2f s" % (len(make_take(pts)), duration(pts)))
