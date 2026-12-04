"""S2: the study's raw files -> trials.csv, conditions.csv and participants.csv (codes only, never names).

Input folder (default data/raw/study), as the study leaves it:
    events_<code>.csv, programs_<code>.csv   the app's Study tab (system/app/study.py)
    logs/*.log                               the app's session logs (RTT: "#hello N" and its "G,N,..." answer)
    demographics.csv  code, age, sex, hand, games, cad, robot_prog (none|courses|much), used_arm (no|yes)
    tlx.csv           code, cond, mental, physical, temporal, performance, effort, frustration (0-100, steps of 5)
    sus.csv           code, cond, q1..q10 (1-5)
    final.csv         code, preference (J|M|none), discomfort (no|yes)
    placement.csv     code, cond, layout, trial, test, object, err_mm (camera_measure.py)
The paper forms are transcribed into these by code; free-text answers are not transcribed.

Rules (notes: intrebare-ipoteze, "Planul de analiza"; protocol section 8):
    a trial is the last attempt that ended in success or timeout; attempts stopped by the experimenter (a fault that
    is not the participant's) are counted, and a second stop in the same trial excludes the condition;
    T_teach = the t_teach of the success event, or the limit for a timeout (censored at the limit);
    N_corr = deleted points + failed tests; N_wp = points in the program of the last test;
    e_place = the mean of the objects' errors after the final test; T_cycle = that program's duration at 100 %, from
    its SD run log when one is tagged <code>_<cond>_<layout>_t<trial>_test<k>, else from the waypoint rule's twin;
    per participant and condition: geometric mean of T_teach over the trials, means of the rest;
    learning: T1/T3 and the slope of log T_teach over the trials;
    RTLX = the mean of the six subscales; SUS = 2.5 x (sum of (odd - 1) and (5 - even));
    pilot codes (X..) are flagged, as are non-novices (robot_prog much, or used the arm before).
"""
import argparse
import math
import os
import re

import numpy as np

import common
import energy

P = common.program_module()


def kv(detail):
    return dict(re.findall(r"(\w+)=(\S+)", detail or ""))


def attempts(path):
    """The attempts in one events file, in file order: each from a start to its success, timeout or stop."""
    out, cur = [], None
    for r in common.read_csv(path):
        e = r["event"]
        if e == "start":
            cur = {"code": r["code"], "cond": r["cond"], "layout": r["layout"], "trial": int(r["trial"]),
                   "events": [r], "outcome": "incomplete"}
            out.append(cur)
        elif cur is not None and e != "ready":
            cur["events"].append(r)
            if e in ("success", "timeout", "stop"):
                cur["outcome"] = e
                cur = None
    return out


def trial_row(a, programs, placement, run_cycle):
    ev = a["events"]
    names = [e["event"] for e in ev]
    last = ev[-1]
    row = {k: a[k] for k in ("code", "cond", "layout", "trial")}
    row["outcome"] = a["outcome"]
    row["success"] = int(a["outcome"] == "success")
    info = kv(last["detail"])
    row["t_teach_s"] = common.num(info.get("t_teach")) if a["outcome"] == "success" else common.num(info.get("limit"))
    row["n_deleted"] = names.count("delete")
    row["n_failed_tests"] = names.count("test_fail")
    row["n_corr"] = row["n_deleted"] + row["n_failed_tests"]
    row["n_tests"] = names.count("test_start")
    row["n_test_errors"] = names.count("test_error")
    row["n_jog_switches"] = names.count("jog_mode")
    starts = [e for e in ev if e["event"] == "test_start"]
    final_test = int(kv(starts[-1]["detail"]).get("test", len(starts))) if starts else 0
    row["final_test"] = final_test
    row["n_wp"] = int(starts[-1]["points"]) if a["outcome"] == "success" and starts else int(last["points"])
    pause = [common.num(e["t_log_s"]) for e in ev if e["event"] in ("pause", "resume")]
    row["pause_s"] = sum(b - p for p, b in zip(pause[0::2], pause[1::2]))
    key = (a["code"], a["cond"], a["layout"], str(a["trial"]))
    errs = [common.num(p["err_mm"]) for p in placement.get(key, [])
            if not p.get("test") or int(p["test"]) == final_test]
    row["e_place_mm"] = float(np.mean(errs)) if errs and row["success"] else float("nan")
    tag = "%s_%s_%s_t%d_test%d" % (a["code"], a["cond"], a["layout"], a["trial"], final_test)
    if row["success"] and tag in run_cycle:
        row["t_cycle_s"], row["t_cycle_from"] = run_cycle[tag], "sd_run"
    elif row["success"]:
        prog = [r for r in programs if (r["cond"], r["layout"], r["trial"], r["test"]) ==
                (a["cond"], a["layout"], str(a["trial"]), str(final_test))]
        poses = [tuple(common.num(r[c]) for c in ("j1", "j2", "j3", "j4", "turret", "grip"))
                 for r in sorted(prog, key=lambda r: int(r["point"]))]
        row["t_cycle_s"], row["t_cycle_from"] = (P.duration(poses), "program_rule") if poses else (float("nan"), "")
    return row


def rtt_by_code(log_paths):
    """p50 and p95 of the round trip (ms) per participant code, from the logs that mention it."""
    out = {}
    for path in log_paths:
        sent, rtts, codes = {}, [], set()
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                p = line.rstrip("\n").split(" ", 2)
                if len(p) < 3:
                    continue
                t, way, text = common.num(p[0]), p[1], p[2]
                if way == ">" and text.startswith("#hello "):
                    sent[text.split()[1]] = t
                elif way == "<" and text.startswith("G,"):
                    tok = text.split(",")[1]
                    if tok in sent:
                        rtts.append((t - sent.pop(tok)) * 1000)
                elif way == "#" and text.startswith("study "):
                    c = kv(text).get("code")
                    if c:
                        codes.add(c)
        for c in codes:
            out.setdefault(c, []).extend(rtts)
    return {c: (float(np.percentile(v, 50)), float(np.percentile(v, 95)), len(v)) for c, v in out.items() if v}


def rtlx(row):
    subs = [common.num(row[k]) for k in ("mental", "physical", "temporal", "performance", "effort", "frustration")]
    bad = [v for v in subs if not (0 <= v <= 100 and v % 5 == 0)]
    if bad:
        raise SystemExit("tlx.csv: %s %s has values off the 0-100 scale in steps of 5: %s" % (row["code"], row["cond"],
                                                                                             bad))
    return float(np.mean(subs)), subs


def sus_score(row):
    q = [int(row["q%d" % k]) for k in range(1, 11)]
    if any(not 1 <= v <= 5 for v in q):
        raise SystemExit("sus.csv: %s %s has answers outside 1-5" % (row["code"], row["cond"]))
    return 2.5 * sum((v - 1) if k % 2 == 0 else (5 - v) for k, v in enumerate(q))


def age_band(age):
    a = int(age)
    return "18-20" if a <= 20 else "21-23" if a <= 23 else "24-26" if a <= 26 else "27+"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=os.path.join(common.ROOT, "data", "raw", "study"))
    ap.add_argument("--runs", help="folder of the SD run logs (RUN*.CSV), for the measured T_cycle")
    ap.add_argument("--out")
    ap.add_argument("--age-bands", action="store_true", help="age in bands instead of years (for a public table)")
    a = ap.parse_args()
    ev_files = common.find(a.raw, "events_*.csv")
    if not ev_files:
        raise SystemExit("no events_*.csv in " + a.raw)
    one = lambda n: (common.find(a.raw, n) or [None])[0]
    side = [one(n) for n in ("demographics.csv", "tlx.csv", "sus.csv", "final.csv", "placement.csv")]
    logs = common.find(os.path.join(a.raw, "logs"), "*.log")
    run_files = common.find(a.runs, "RUN*.CSV") if a.runs else []
    syn = common.synthetic_of(ev_files + common.find(a.raw, "programs_*.csv") + side + logs + run_files)
    out = a.out or common.default_dirs(syn)["study"]
    demo_p, tlx_p, sus_p, final_p, place_p = side

    placement = {}
    for r in common.read_csv(place_p) if place_p else []:
        placement.setdefault((r["code"], r["cond"], r["layout"], r["trial"]), []).append(r)
    run_cycle = {}
    for f in run_files:
        m = energy.measure(f)
        if m.get("tag") and "t_cycle_s" in m and m.get("speed") == 100:
            run_cycle[m["tag"]] = m["t_cycle_s"]

    trials, conds, order_of, notes = [], {}, {}, []
    for path in ev_files:
        att = attempts(path)
        if not att:
            continue
        code = att[0]["code"]
        progs = common.find(a.raw, "programs_%s.csv" % code)
        programs = common.read_csv(progs[0]) if progs else []
        first = att[0]["cond"]
        order_of[code] = first + ("M" if first == "J" else "J")
        groups = {}
        for x in att:
            groups.setdefault((x["cond"], x["trial"]), []).append(x)
        for (cond, trial), xs in sorted(groups.items()):
            stops = sum(x["outcome"] == "stop" for x in xs)
            done = [x for x in xs if x["outcome"] in ("success", "timeout")]
            c = conds.setdefault((code, cond), {"stops_max": 0, "layout": xs[0]["layout"], "missing": 0})
            c["stops_max"] = max(c["stops_max"], stops)
            if not done:
                c["missing"] += 1
                notes.append("%s %s trial %d: no finished attempt" % (code, cond, trial))
                continue
            row = trial_row(done[-1], programs, placement, run_cycle)
            row["n_stops"] = stops
            row["period"] = 1 if cond == first else 2
            row["order"] = order_of[code]
            trials.append(row)
    tkeys = ["code", "cond", "layout", "order", "period", "trial", "outcome", "success", "t_teach_s", "n_corr",
             "n_deleted", "n_failed_tests", "n_tests", "n_test_errors", "n_stops", "n_wp", "final_test", "pause_s",
             "e_place_mm", "t_cycle_s", "t_cycle_from", "n_jog_switches"]
    common.write_csv(common.out_path(out, "trials.csv", syn), trials, tkeys, syn)

    tlx = {(r["code"], r["cond"]): r for r in common.read_csv(tlx_p)} if tlx_p else {}
    sus = {(r["code"], r["cond"]): r for r in common.read_csv(sus_p)} if sus_p else {}
    crow = []
    for (code, cond), c in sorted(conds.items()):
        ts = sorted([t for t in trials if t["code"] == code and t["cond"] == cond], key=lambda t: t["trial"])
        T = {t["trial"]: t["t_teach_s"] for t in ts}
        logs_t = [math.log(T[k]) for k in sorted(T)]
        r = {"code": code, "cond": cond, "layout": c["layout"], "order": order_of[code],
             "period": ts[0]["period"] if ts else "", "n_trials": len(ts),
             "t_teach_geo_s": math.exp(np.mean(logs_t)) if logs_t else float("nan"),
             "t1_s": T.get(1, float("nan")), "t2_s": T.get(2, float("nan")), "t3_s": T.get(3, float("nan")),
             "success_rate": float(np.mean([t["success"] for t in ts])) if ts else float("nan"),
             "success_t1": next((t["success"] for t in ts if t["trial"] == 1), ""),
             "n_corr_mean": float(np.mean([t["n_corr"] for t in ts])) if ts else float("nan"),
             "n_wp_mean": float(np.mean([t["n_wp"] for t in ts])) if ts else float("nan"),
             "e_place_mm": float(np.nanmean([t["e_place_mm"] for t in ts]))
             if any(t["e_place_mm"] == t["e_place_mm"] for t in ts) else float("nan"),
             "t_cycle_s": float(np.nanmean([t.get("t_cycle_s", float("nan")) for t in ts]))
             if any(t.get("t_cycle_s", float("nan")) == t.get("t_cycle_s", float("nan")) for t in ts)
             else float("nan")}
        r["learn_ratio"] = r["t1_s"] / r["t3_s"] if r["t3_s"] == r["t3_s"] else float("nan")
        r["learn_slope"] = float(np.polyfit(sorted(T), logs_t, 1)[0]) if len(T) >= 2 else float("nan")
        excl = []
        if c["stops_max"] >= 2:
            excl.append("two interruptions in a trial")
        if c["missing"] or len(ts) < 3:
            excl.append("trials missing")
        r["excluded"], r["exclude_reason"] = int(bool(excl)), "; ".join(excl)
        if (code, cond) in tlx:
            r["rtlx"], subs = rtlx(tlx[(code, cond)])
            for k, v in zip(("mental", "physical", "temporal", "performance", "effort", "frustration"), subs):
                r["tlx_" + k] = v
        if (code, cond) in sus:
            r["sus"] = sus_score(sus[(code, cond)])
        crow.append(r)
    ckeys = ["code", "cond", "layout", "order", "period", "n_trials", "excluded", "exclude_reason", "t_teach_geo_s",
             "t1_s", "t2_s", "t3_s", "learn_ratio", "learn_slope", "success_rate", "success_t1", "n_corr_mean",
             "n_wp_mean", "e_place_mm", "t_cycle_s", "rtlx", "tlx_mental", "tlx_physical", "tlx_temporal",
             "tlx_performance", "tlx_effort", "tlx_frustration", "sus"]
    common.write_csv(common.out_path(out, "conditions.csv", syn), crow, ckeys, syn)

    demo = {r["code"]: r for r in common.read_csv(demo_p)} if demo_p else {}
    final = {r["code"]: r for r in common.read_csv(final_p)} if final_p else {}
    rtt = rtt_by_code(logs)
    prow = []
    wide = ["t_teach_geo_s", "learn_ratio", "learn_slope", "success_rate", "n_corr_mean", "e_place_mm", "rtlx", "sus"]
    for code in sorted(order_of):
        d = demo.get(code, {})
        r = {"code": code, "sex": d.get("sex", ""),
             "age": (age_band(d["age"]) if a.age_bands else int(d["age"])) if d.get("age") else "",
             "pilot": int(code.startswith("X")),
             "novice": int(d.get("robot_prog", "") != "much" and d.get("used_arm", "") != "yes") if d else "",
             "order": order_of[code], "preference": final.get(code, {}).get("preference", ""),
             "discomfort": final.get(code, {}).get("discomfort", "")}
        if code in rtt:
            r["rtt_p50_ms"], r["rtt_p95_ms"], r["rtt_n"] = rtt[code]
        for c in crow:
            if c["code"] == code:
                for k in wide:
                    r["%s_%s" % (k, c["cond"])] = c.get(k, "")
                r["excluded_" + c["cond"]] = c["excluded"]
        prow.append(r)
    pkeys = ["code", "sex", "age", "pilot", "novice", "order", "preference", "discomfort", "rtt_p50_ms", "rtt_p95_ms",
             "rtt_n"] + ["%s_%s" % (k, c) for c in ("J", "M") for k in wide] + ["excluded_J", "excluded_M"]
    common.write_csv(common.out_path(out, "participants.csv", syn), prow, pkeys, syn)
    for n_ in notes:
        print("note:", n_)
    print("%d trials, %d participant-conditions, %d participants -> %s" % (len(trials), len(crow), len(prow), out))


if __name__ == "__main__":
    main()
