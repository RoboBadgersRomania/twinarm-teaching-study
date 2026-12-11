"""S1: synthetic data in the formats the study produces, to test the other scripts before there is any real data.

Every file is named SYNTHETIC_..., lives under data/synthetic/ (kept out of git) and must never reach the paper. All
effect sizes and physical constants below are made up for testing; they are not estimates of anything. Next to the
data, SYNTHETIC_truth_* files hold what the data was made from, so selftest.py can check that the scripts get it back.

    raw/study/   events_<code>.csv, programs_<code>.csv (as the app's Study tab writes them), logs/*.log (session
                 logs: RTT pairs and study marks), demographics.csv, tlx.csv, sus.csv, final.csv (transcribed paper
                 forms)
    raw/runs/    RUNnnnn.CSV (as the Teensy writes them), placed_runs.csv (the experimenter's notes), supply_check.csv
    raw/video/   latency.avi (240 fps), rois.json
"""
import argparse
import json
import math
import os

import cv2
import numpy as np

import common

P = common.program_module()
LIMIT = 480.0
SEQUENCES = {"S1": (("J", "L1"), ("M", "L2")), "S2": (("J", "L2"), ("M", "L1")),
             "S3": (("M", "L1"), ("J", "L2")), "S4": (("M", "L2"), ("J", "L1"))}
EVENT_FIELDS = ["t_log_s", "active_s", "event", "code", "cond", "layout", "trial", "points", "detail"]
PROGRAM_FIELDS = ["code", "cond", "layout", "trial", "test", "point", "j1", "j2", "j3", "j4", "turret", "grip"]


def write_rows(path, fields, rows):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)


def name(folder, base):
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, common.SYN + base)


# ---------------------------------------------------------------- the study


def random_pose(rng):
    return tuple(float(v) for v in np.round(rng.uniform([-60, -40, -40, -45, -60, 0], [60, 40, 40, 45, 60, 100]), 2))


def make_trial(rng, T, n_wp, n_del, n_fail):
    """The participant's actions in active time: (t, kind) with kind P point, D delete, F failed test; final test last."""
    test_d = lambda k: 3.0 + 1.5 * k  # move-in plus the take, roughly, for k points
    final_start = (T - test_d(n_wp)) if T < LIMIT else LIMIT
    seq, have, p_left, d_left = [], 0, n_wp + n_del, n_del
    while p_left or d_left:  # a delete only when there is a point to delete
        if d_left and have and (not p_left or rng.random() < d_left / (p_left + d_left)):
            seq.append("D")
            d_left, have = d_left - 1, have - 1
        else:
            seq.append("P")
            p_left, have = p_left - 1, have + 1
    for _ in range(n_fail):  # a test only when the program has a point
        ok = [i for i in range(1, len(seq) + 1) if seq[:i].count("P") > seq[:i].count("D")]
        seq.insert(int(rng.choice(ok)), "F")
    busy = sum(test_d(3) for k in seq if k == "F")
    free = max(final_start - 5 - busy, 5.0 * len(seq))
    gaps = rng.dirichlet(np.ones(len(seq) + 1)) * free
    t, out = 3.0, []
    for k, g in zip(seq, gaps):
        t += g
        out.append((t, k))
        if k == "F":
            t += test_d(3)
    return out, final_start, test_d


def study(rng, out, n):
    raw = os.path.join(out, "raw", "study")
    os.makedirs(os.path.join(raw, "logs"), exist_ok=True)
    blocks = [list(rng.permutation(list(SEQUENCES))) for _ in range((n + 3) // 4)]
    seqs = [s for b in blocks for s in b][:n]
    truth, demo, tlx, sus, final = [], [], [], [], []
    stop_code = "P05"  # one participant gets a stopped (and repeated) trial, to test the parser
    for i in range(n):
        code = "P%02d" % (i + 1)
        subj = rng.normal(0, 0.25)
        skill = rng.normal(0, 1)
        events, programs, clock = [], [], 30.0
        marks = []
        for period, (cond, layout) in enumerate(SEQUENCES[seqs[i]], 1):
            for trial in (1, 2, 3):
                mu = (math.log(330) if cond == "J" else math.log(200)) - (0.25 if cond == "J" else 0.15) * (trial - 1)
                T = float(np.exp(mu + subj + rng.normal(0, 0.2)))
                n_wp = int(rng.integers(4, 8))
                n_del = int(rng.poisson(1.6 if cond == "J" else 0.8))
                n_fail = int(rng.poisson(1.0 if cond == "J" else 0.5))
                attempts = [False, True] if (code == stop_code and period == 1 and trial == 2) else [True]
                for full in attempts:
                    start_log = clock
                    marks.append((start_log, "# study what=start code=%s cond=%s layout=%s trial=%d" % (
                        code, cond, layout, trial)))
                    active, paused = 0.0, 0.0
                    pts, deleted, tests, fails = [], 0, 0, 0
                    start_pose = random_pose(rng)

                    def ev(a, name_, detail=""):
                        events.append(["%.3f" % (start_log + a + paused), "%.3f" % a, name_, code, cond, layout, trial,
                                       len(pts), detail])

                    ev(0.0, "start", "start_pose=%s" % " ".join("%.2f" % v for v in start_pose))
                    if not full:  # stopped by the experimenter after some teaching
                        pts.append(random_pose(rng))
                        ev(12.0, "point")
                        ev(40.0, "stop", "experimenter")
                        events.append(["%.3f" % (start_log + 45), "0.000", "ready", code, cond, layout, trial, 0,
                                       "repeat"])
                        clock = start_log + 60
                        continue
                    actions, final_start, test_d = make_trial(rng, T, n_wp, n_del, n_fail)
                    for t, k in actions:
                        if t >= LIMIT:
                            break
                        if k == "P":
                            pts.append(random_pose(rng))
                            ev(t, "point", " ".join("%.2f" % v for v in pts[-1]))
                        elif k == "D":
                            pts.pop()
                            deleted += 1
                            ev(t, "delete")
                        else:
                            if t + test_d(3) + 1 >= LIMIT:  # the limit would come in the middle of this test
                                break
                            tests += 1
                            fails += 1
                            ev(t, "test_start", "test=%d" % tests)
                            programs += [[code, cond, layout, trial, tests, j] + ["%.2f" % v for v in p]
                                         for j, p in enumerate([start_pose] + pts)]
                            ev(t + test_d(3), "test_end", "test=%d program_s=%.2f" % (
                                tests, P.duration([start_pose] + pts)))
                            ev(t + test_d(3), "test_fail", "test=%d" % tests)
                            ev(t + test_d(3) + 1, "pause")
                            paused += float(rng.uniform(15, 45))
                            ev(t + test_d(3) + 1, "resume")
                    if T < LIMIT:
                        tests += 1
                        ev(final_start, "test_start", "test=%d" % tests)
                        programs += [[code, cond, layout, trial, tests, j] + ["%.2f" % v for v in p]
                                     for j, p in enumerate([start_pose] + pts)]
                        ev(T, "test_end", "test=%d program_s=%.2f" % (tests, P.duration([start_pose] + pts)))
                        ev(T + 2, "success", "t_teach=%.2f" % T)
                        t_teach, ok, n_wp_final = T, 1, len(pts)
                    else:
                        ev(LIMIT, "timeout", "limit=%g" % LIMIT)
                        t_teach, ok, n_wp_final = LIMIT, 0, len(pts)
                    events.append(["%.3f" % (start_log + max(T, LIMIT if not ok else T) + paused + 10), "0.000",
                                   "ready", code, cond, layout, min(trial + 1, 3), 0, ""])
                    clock = start_log + t_teach + paused + 60
                    truth.append({"code": code, "cond": cond, "layout": layout, "trial": trial, "period": period,
                                  "t_teach": round(t_teach, 2), "success": ok, "n_corr": fails + deleted,
                                  "n_wp": n_wp_final})
            # questionnaires after each condition
            sub = [int(np.clip(5 * round(rng.normal(55 if cond == "J" else 40, 15) / 5), 0, 100)) for _ in range(6)]
            tlx.append([code, cond] + sub)
            target = float(np.clip(rng.normal(62 if cond == "J" else 78, 10) + 4 * skill, 0, 100))
            items = []
            for q in range(10):  # answers that score near the target
                a = int(np.clip(round(1 + 4 * target / 100 + rng.normal(0, 0.6)), 1, 5))
                items.append(a if q % 2 == 0 else 6 - a)
            sus.append([code, cond] + items)
        demo.append([code, int(rng.integers(19, 27)), rng.choice(["F", "M"]), "R", "occasional", "some", "none", "no"])
        final.append([code, rng.choice(["M", "M", "M", "J", "none"]), "no"])
        write_rows(name(raw, "events_%s.csv" % code), EVENT_FIELDS, events)
        write_rows(name(raw, "programs_%s.csv" % code), PROGRAM_FIELDS, programs)
        # the session log: a hello a second with its answer, and the study marks
        lines, t, ms = [], 0.0, 1000
        end = clock
        marks = iter(sorted(marks))
        nxt = next(marks, None)
        while t < end:
            while nxt and nxt[0] <= t:
                lines.append("%.3f %s" % (nxt[0], nxt[1]))
                nxt = next(marks, None)
            rtt = float(rng.lognormal(math.log(25), 0.35))
            lines.append("%.3f > #hello %d" % (t, ms))
            lines.append("%.3f < G,%d,%d,-42" % (t + rtt / 1000, ms, ms // 2))
            t += 1.0
            ms += 1000
        with open(os.path.join(raw, "logs", common.SYN + "20270111_%02d0000_192-168-4-1.log" % (i % 24)), "w",
                  encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    write_rows(name(raw, "demographics.csv"), ["code", "age", "sex", "hand", "games", "cad", "robot_prog", "used_arm"],
               demo)
    write_rows(name(raw, "tlx.csv"), ["code", "cond", "mental", "physical", "temporal", "performance", "effort",
                                      "frustration"], tlx)
    write_rows(name(raw, "sus.csv"), ["code", "cond"] + ["q%d" % k for k in range(1, 11)], sus)
    write_rows(name(raw, "final.csv"), ["code", "preference", "discomfort"], final)
    keys = ["code", "cond", "layout", "trial", "period", "t_teach", "success", "n_corr", "n_wp"]
    write_rows(os.path.join(out, common.SYN + "truth_study.csv"), keys, [[r[k] for k in keys] for r in truth])
    return len(truth)


# ---------------------------------------------------------------- replay runs (the SD run log)

P_HOLD = np.array([2.0, 2.5, 1.5, 0.6])  # W per joint, made up
C_DYN = 0.02                              # W per deg/s, made up
TAU = {"on": 0.04, "off": 0.10}           # s, the joints' lag in this toy model
P_REF = [(0, 0, 0, 0, 0, 100), (35, -20, 15, 0, 25, 100), (35, -32, 22, 0, 25, 0), (10, -10, 5, 30, -20, 0),
         (10, -25, 15, 30, -20, 100), (0, 0, 0, 0, 0, 100)]


def run_file(path, rng, no, tag, speed, mpc, take, hold_scale=1.0, still=None):
    rows, dt = [], 0.02
    pos, t, k = 0.0, 0.0, 0
    deg = np.array(take[0][:4], float)
    prev = np.array(take[0][:4], float)
    tau = TAU[mpc]
    energy, p_last, misses, n = 0.0, -1.0, 0, 0
    phases = [("m", 50)] + [("p", None)] + [("h", 50)]
    lines = []
    for state, count in phases:
        i = 0
        while True:
            if state == "p":
                if still is not None:
                    if i >= still:
                        break
                    s = np.array(take[0], float)
                else:
                    if pos >= len(take) - 1:
                        break
                    j = min(int(pos), len(take) - 1)
                    s = np.array(take[j], float)
                    pos += dt * speed / 100 / 0.01
            else:
                if i >= count:
                    break
                s = np.array(take[0] if state == "m" else take[-1], float)
            ref = s[:4]
            deg = deg + (ref - deg) * (1 - math.exp(-dt / tau)) + rng.normal(0, 0.03, 4)
            vel = np.abs(deg - prev) / dt
            prev = deg.copy()
            pw = P_HOLD * hold_scale + C_DYN * vel + rng.normal(0, 0.05, 4)
            volts = np.round(24.2 + rng.normal(0, 0.02, 4), 2)
            amps = np.round(np.maximum(pw / volts, 0), 2)
            miss = rng.random(4) < 0.001
            cells = []
            for v, a, m in zip(volts, amps, miss):
                cells += ["", ""] if m else ["%.2f" % v, "%.2f" % a]
            power = float(np.sum(volts * amps)) if not miss.any() else -1.0
            misses += int(miss.sum())
            t_us = int(round(t * 1e6))
            if n and p_last >= 0:
                energy += p_last * dt
            p_last = power
            n += 1
            joint = []
            for q in range(4):
                joint += ["%.2f" % ref[q], "%.2f" % ref[q], "%.2f" % deg[q]]
            lines.append(",".join([str(t_us), state] + joint + ["%.2f" % s[4], "%.2f" % s[5]] + cells))
            t += dt
            i += 1
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("# run,%d,tag,%s,take,0,take_s,%.2f,speed,%.0f,mpc,%s,lead,25.0,start_ms,%d\n" % (
            no, tag, (len(take) - 1) * 0.01, speed, mpc, 1000 * no))
        f.write("# models,1:14.90:0.52,2:12.40:0.55,3:16.00:0.60,4:20.00:0.70\n")
        f.write("t_us,state,ref1,u1,deg1,ref2,u2,deg2,ref3,u3,deg3,ref4,u4,deg4,turret,grip,"
                "V1,A1,V2,A2,V3,A3,V4,A4\n")
        f.write("\n".join(lines) + "\n")
        f.write("# end,%d,rows,%d,dropped,0,slowest_tick_us,1800,max_gap_us,21500,slowest_write_us,900,"
                "energy_J,%.3f,status_misses,%d\n" % (1000 * no + int(t * 1000), n, energy, misses))
    return energy


def runs(rng, out):
    raw = os.path.join(out, "raw", "runs")
    os.makedirs(raw, exist_ok=True)
    take = P.make_take(P_REF, 0.01)
    plan = [("warm%d" % k, 100, "on") for k in range(1, 6)]
    cells = [(s, m) for s in (50, 100, 150, 200) for m in ("on", "off")]
    for rep in range(10):
        for c in rng.permutation(len(cells)):
            s, m = cells[c]
            plan.append(("sys_s%d_%s_r%02d" % (s, m, rep + 1), s, m))
    place, truth = [], []
    no = 0
    for tag, s, m in plan:
        no += 1
        e = run_file(os.path.join(raw, common.SYN + "RUN%04d.CSV" % no), rng, no, tag, s, m, take)
        ok = 1
        if not tag.startswith("warm"):  # a cube misses its pocket when it lands beyond the 3.5 mm catch (made up)
            for obj in (1, 2):
                err = 1.0 + 0.008 * s * (1.6 if m == "off" else 1.0) + abs(rng.normal(0, 0.6))
                place.append([tag, obj, int(err <= 3.5)])
                ok = ok and err <= 3.5
        truth.append({"tag": tag, "speed": s, "mpc": m, "energy_J": e, "placed": int(ok)})
    supply = []
    for tag, scale in (("hold_start", 1.0), ("hold_park", 0.6), ("hold_mid", 1.2)):
        no += 1
        run_file(os.path.join(raw, common.SYN + "RUN%04d.CSV" % no), rng, no, tag, 100, "on", take, scale,
                 still=3000)
        amps = float(np.sum(P_HOLD * scale) / 24.2)
        supply.append([tag, "%.2f" % (amps * 1.03 + 0.02)])  # the supply reads 3 % + 20 mA high (made up)
    write_rows(name(raw, "placed_runs.csv"), ["tag", "object", "in_pocket"], place)
    write_rows(name(raw, "supply_check.csv"), ["tag", "supply_A"], supply)
    with open(os.path.join(out, common.SYN + "truth_system.json"), "w", encoding="utf-8") as f:
        json.dump({"p_hold_W": float(P_HOLD.sum()), "c_dyn": C_DYN, "tau": TAU, "supply_gain": 1.03,
                   "supply_offset_A": 0.02, "runs": truth}, f, indent=1)
    return no


# ---------------------------------------------------------------- latency video


def video(rng, out):
    raw = os.path.join(out, "raw", "video")
    os.makedirs(raw, exist_ok=True)
    fps, W, H = 240, 640, 240
    rois = {"master": [20, 60, 280, 120], "follower": [340, 60, 280, 120]}
    with open(name(raw, "rois.json"), "w", encoding="utf-8") as f:
        json.dump({"fps": fps, **rois}, f)
    moves, f0 = [], 120
    for k in range(10):
        d = int(rng.integers(24, 37))
        moves.append((f0, f0 + d))
        f0 += 260
    total = f0 + 60
    mj = lambda s: 0 if s <= 0 else 1 if s >= 1 else s ** 3 * (10 - 15 * s + 6 * s * s)
    writer = cv2.VideoWriter(name(raw, "latency.avi"), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H), False)
    for fr in range(total):
        img = np.full((H, W), 90, np.uint8)
        for side, (rx, start_key) in enumerate(((rois["master"][0], 0), (rois["follower"][0], 1))):
            x = 40.0
            for k, m in enumerate(moves):
                start = m[start_key]
                x += (60 if k % 2 == 0 else -60) * mj((fr - start) / 48.0)
            cv2.rectangle(img, (rx + int(round(x)), 90), (rx + int(round(x)) + 50, 150), 230, -1)
        writer.write(np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8))
    writer.release()
    write_rows(os.path.join(out, common.SYN + "truth_video.csv"), ["move", "master_frame", "follower_frame",
                                                                    "latency_ms"],
               [[k + 1, a, b, "%.3f" % ((b - a) / fps * 1000)] for k, (a, b) in enumerate(moves)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(common.ROOT, "data", "synthetic"))
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--n", type=int, default=24, help="participants")
    ap.add_argument("--only", nargs="*", default=["study", "runs", "video"])
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    if "study" in a.only:
        print("study: %d trials" % study(rng, a.out, a.n))
    if "runs" in a.only:
        print("runs: %d run logs" % runs(rng, a.out))
    if "video" in a.only:
        video(rng, a.out)
        print("video: latency.avi")
    print("SYNTHETIC data in", a.out, "(never for the paper)")


if __name__ == "__main__":
    main()
