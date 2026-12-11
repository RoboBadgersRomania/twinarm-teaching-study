"""S5: the replay runs from the Teensy's SD card (RUNnnnn.CSV) -> per-run measures, per-cell summaries, E = a + b*T.

Per run (state p = the take itself):
    t_cycle_s     time from the first to the last take row
    e_cycle_J     sum over take rows of P(row before) x the time between them, P = sum of the four drivers' V x A
                  (the firmware's rule, restricted to the take); e_total_J over all rows, checked against the end line
    p_mean_W      e_cycle_J / t_cycle_s
    i_peak_A      the largest sum of the four drivers' currents in a take row
    track_rms_deg RMS over the take rows and the four joints of (measured - reference); track_max_deg its largest |.|
    v_max_dps     each joint's largest measured speed (to see that no joint ran at its speed limit)
    placed        1 if every cube sat in its pocket after the run, from the experimenter's notes (--placed: tag,
                  object, in_pocket 0/1); empty without notes
Runs tagged warm* are warm-up and left out; hold_* runs give the holding power of a pose (holding.csv). With --supply
the supply's ammeter readings (tag, supply_A) are compared with the drivers' summed current of the same run.

Analysis (notes: protocol-sistem section 2, hypotheses E1-E3): median and IQR per (speed, MPC) cell; least squares
E = a + b T over all cell runs with 95 % CIs; Mann-Whitney MPC on vs off on tracking error at each speed, Holm;
Spearman speed vs peak current; the Pareto front of the cells on (cycle time, energy, tracking error); with the
placement notes, the cells where every run placed both cubes and the one among them with the least energy.
"""
import argparse
import os

import numpy as np
from scipy import stats

import common

J = (1, 2, 3, 4)


def read_run(path):
    """A run log: header (dict), rows (dict of numpy columns, state as a str array), end line (dict or None)."""
    head, end, cols, data = {}, None, None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("# run,"):
                p = line[2:].split(",")
                head = {"run": int(p[1])}
                head.update({p[k]: p[k + 1] for k in range(2, len(p) - 1, 2)})
            elif line.startswith("# models"):
                head["models"] = line[len("# models,"):]
            elif line.startswith("# end,"):
                p = line[2:].split(",")
                end = {"ms": int(p[1])}
                end.update({p[k]: common.num(p[k + 1]) for k in range(2, len(p) - 1, 2)})
            elif cols is None:
                cols = line.split(",")
            else:
                data.append(line.split(","))
    rows = {}
    if cols:
        for k, c in enumerate(cols):
            vals = [r[k] if k < len(r) else "" for r in data]
            rows[c] = np.array(vals) if c == "state" else np.array([common.num(v) for v in vals])
    return head, rows, end


def power(rows):
    """W per row, the four drivers summed; NaN where one did not answer."""
    return sum(rows["V%d" % j] * rows["A%d" % j] for j in J)


def energy(t_us, p, mask=None):
    """The firmware's rule: each row adds the power of the row before times the time since it."""
    dt = np.diff(t_us) / 1e6
    add = np.where(np.isnan(p[:-1]), 0.0, p[:-1] * dt)
    if mask is not None:
        add = add[mask[1:]]
    return float(np.sum(add))


def measure(path):
    head, rows, end = read_run(path)
    st = rows.get("state", np.array([]))
    take = st == "p"
    r = {"file": os.path.basename(path), "run": head.get("run"), "tag": head.get("tag", ""),
         "speed": common.num(head.get("speed")), "mpc": head.get("mpc", ""), "take_s": common.num(head.get("take_s")),
         "rows": len(st), "complete": int(end is not None)}
    if not take.any():
        return r
    t = rows["t_us"]
    p = power(rows)
    r["t_cycle_s"] = (t[take][-1] - t[take][0]) / 1e6
    r["e_cycle_J"] = energy(t, p, take)
    r["e_total_J"] = energy(t, p)
    r["e_end_J"] = end.get("energy_J") if end else float("nan")
    r["p_mean_W"] = r["e_cycle_J"] / r["t_cycle_s"] if r["t_cycle_s"] > 0 else float("nan")
    amps = sum(rows["A%d" % j] for j in J)
    r["i_peak_A"] = float(np.nanmax(amps[take]))
    r["i_mean_A"] = float(np.nanmean(amps[take]))
    err = np.concatenate([(rows["deg%d" % j] - rows["ref%d" % j])[take] for j in J])
    r["track_rms_deg"] = float(np.sqrt(np.nanmean(err ** 2)))
    r["track_max_deg"] = float(np.nanmax(np.abs(err)))
    for j in J:
        e = (rows["deg%d" % j] - rows["ref%d" % j])[take]
        r["track_rms_j%d" % j] = float(np.sqrt(np.nanmean(e ** 2)))
        d = rows["deg%d" % j][take]
        tt = t[take] / 1e6
        r["v_max_j%d_dps" % j] = float(np.nanmax(np.abs(np.diff(d) / np.diff(tt)))) if len(d) > 1 else float("nan")
    for k in ("dropped", "status_misses", "max_gap_us", "slowest_tick_us"):
        r[k] = end.get(k) if end else float("nan")
    return r


def iqr(x):
    x = np.asarray([v for v in x if v == v], float)
    if not len(x):
        return float("nan"), float("nan"), float("nan"), 0
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return float(med), float(q1), float(q3), len(x)


def holm(ps):
    """Holm-adjusted p values, in the input order."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj.tolist()


def pareto(points):
    """Indices of the points no other point beats or equals on every coordinate (all minimised)."""
    keep = []
    for i, a in enumerate(points):
        if any(np.all(b <= a) and np.any(b < a) for k, b in enumerate(points) if k != i):
            continue
        keep.append(i)
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(common.ROOT, "data", "raw", "runs"))
    ap.add_argument("--placed", help="the experimenter's notes per run: tag, object, in_pocket (0/1)")
    ap.add_argument("--supply", help="supply ammeter readings: tag, supply_A")
    ap.add_argument("--out")
    ap.add_argument("--results")
    a = ap.parse_args()
    files = common.find(a.runs, "RUN*.CSV")
    if not files:
        raise SystemExit("no RUN*.CSV in " + a.runs)
    if a.placed is None:
        a.placed = (common.find(a.runs, "placed_runs.csv") or [None])[0]
    if a.supply is None:
        a.supply = (common.find(a.runs, "supply_check.csv") or [None])[0]
    syn = common.synthetic_of(files + [a.placed, a.supply])
    dirs = common.default_dirs(syn)
    out, res = a.out or dirs["system"], a.results or dirs["results"]

    runs = [measure(f) for f in files]
    if a.placed:
        by = {}
        for row in common.read_csv(a.placed):
            if row["in_pocket"] not in ("0", "1"):
                raise SystemExit("%s: in_pocket must be 0 or 1 (tag %s)" % (a.placed, row["tag"]))
            by.setdefault(row["tag"], []).append(row["in_pocket"] == "1")
        for r in runs:
            r["placed"] = int(all(by[r["tag"]])) if r["tag"] in by else float("nan")
    keys = ["file", "run", "tag", "speed", "mpc", "take_s", "rows", "complete", "t_cycle_s", "e_cycle_J", "e_total_J",
            "e_end_J", "p_mean_W", "i_peak_A", "i_mean_A", "track_rms_deg", "track_max_deg", "placed",
            "dropped", "status_misses", "max_gap_us", "slowest_tick_us"] + \
           ["track_rms_j%d" % j for j in J] + ["v_max_j%d_dps" % j for j in J]
    common.write_csv(common.out_path(out, "runs.csv", syn), runs, keys, syn)

    cell_runs = [r for r in runs if not r["tag"].startswith(("warm", "hold_")) and "t_cycle_s" in r]
    cells = {}
    for r in cell_runs:
        cells.setdefault((r["speed"], r["mpc"]), []).append(r)
    measures = ["t_cycle_s", "e_cycle_J", "p_mean_W", "i_peak_A", "track_rms_deg"]
    cell_rows = []
    for (s, m), rs in sorted(cells.items()):
        row = {"speed": s, "mpc": m, "n": len(rs)}
        for k in measures:
            med, q1, q3, n = iqr([x.get(k, float("nan")) for x in rs])
            row.update({k + "_med": med, k + "_q1": q1, k + "_q3": q3})
        noted = [x["placed"] for x in rs if x.get("placed", float("nan")) == x.get("placed")]
        row["placed_rate"] = float(np.mean(noted)) if noted else float("nan")
        row["placed_n"] = len(noted)
        cell_rows.append(row)
    ckeys = ["speed", "mpc", "n"] + [k + s for k in measures for s in ("_med", "_q1", "_q3")] + \
        ["placed_rate", "placed_n"]
    common.write_csv(common.out_path(out, "cells.csv", syn), cell_rows, ckeys, syn)

    result = {"runs": len(runs), "cell_runs": len(cell_runs), "warmup": sum(r["tag"].startswith("warm") for r in runs),
              "incomplete": [r["file"] for r in runs if not r["complete"]]}
    # firmware's energy against the rows
    chk = [abs(r["e_total_J"] - r["e_end_J"]) / r["e_end_J"] for r in runs if r.get("e_end_J", 0) == r.get("e_end_J")
           and r.get("e_end_J")]
    result["energy_check_max_rel_diff"] = max(chk) if chk else None
    # E1: E = a + b T
    T = np.array([r["t_cycle_s"] for r in cell_runs])
    E = np.array([r["e_cycle_J"] for r in cell_runs])
    if len(T) > 2:
        lr = stats.linregress(T, E)
        tq = stats.t.ppf(0.975, len(T) - 2)
        result["E1_regression"] = {"a_J": lr.intercept, "a_ci": [lr.intercept - tq * lr.intercept_stderr,
                                                                  lr.intercept + tq * lr.intercept_stderr],
                                   "b_W": lr.slope, "b_ci": [lr.slope - tq * lr.stderr, lr.slope + tq * lr.stderr],
                                   "r2": lr.rvalue ** 2, "n": len(T),
                                   "reading": "b ~ the holding power, a ~ the energy of the motion"}
    # E2: MPC on vs off on tracking error, per speed
    tests = []
    for s in sorted({k[0] for k in cells}):
        on = [r["track_rms_deg"] for r in cells.get((s, "on"), [])]
        off = [r["track_rms_deg"] for r in cells.get((s, "off"), [])]
        if len(on) >= 2 and len(off) >= 2:
            u = stats.mannwhitneyu(on, off, alternative="two-sided")
            tests.append({"speed": s, "n_on": len(on), "n_off": len(off), "median_on": float(np.median(on)),
                          "median_off": float(np.median(off)), "U": float(u.statistic), "p": float(u.pvalue)})
    for t_, p in zip(tests, holm([t_["p"] for t_ in tests])):
        t_["p_holm"] = p
    result["E2_mpc_tracking"] = tests
    # E3: peak current against speed
    if len(cell_runs) > 2:
        rho = stats.spearmanr([r["speed"] for r in cell_runs], [r["i_peak_A"] for r in cell_runs])
        result["E3_speed_vs_peak_current"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
    # Pareto front of the cells, and the cells where every run placed both cubes
    pts = np.array([[c["t_cycle_s_med"], c["e_cycle_J_med"], c["track_rms_deg_med"]] for c in cell_rows])
    front = pareto(pts) if len(pts) else []
    result["pareto"] = {"error_measure": "track_rms_deg_med", "cells": [{"speed": cell_rows[i]["speed"],
                                                                         "mpc": cell_rows[i]["mpc"]} for i in front]}
    if a.placed:
        ok = [c for c in cell_rows if c["placed_n"] == c["n"] and c["placed_rate"] == 1.0]
        best = min(ok, key=lambda c: c["e_cycle_J_med"]) if ok else None
        result["placed_all"] = {"cells": [{"speed": c["speed"], "mpc": c["mpc"]} for c in ok],
                                "rate_by_cell": [{"speed": c["speed"], "mpc": c["mpc"], "rate": c["placed_rate"],
                                                  "n": c["placed_n"]} for c in cell_rows],
                                "least_energy": {"speed": best["speed"], "mpc": best["mpc"],
                                                 "e_cycle_J_med": best["e_cycle_J_med"]} if best else None}
    # holding power
    hold = [r for r in runs if r["tag"].startswith("hold_") and "p_mean_W" in r]
    hold_rows = [{"tag": r["tag"], "p_mean_W": r["p_mean_W"], "i_mean_A": r["i_mean_A"],
                  "e_per_min_J": r["p_mean_W"] * 60} for r in hold]
    common.write_csv(common.out_path(out, "holding.csv", syn), hold_rows, ["tag", "p_mean_W", "i_mean_A",
                                                                           "e_per_min_J"], syn)
    result["holding"] = hold_rows
    # the drivers' current against the supply's ammeter
    if a.supply:
        by = {r["tag"]: r for r in runs}
        cmp_ = []
        for row in common.read_csv(a.supply):
            r = by.get(row["tag"])
            if r and "i_mean_A" in r:
                s_ = common.num(row["supply_A"])
                cmp_.append({"tag": row["tag"], "supply_A": s_, "drivers_A": r["i_mean_A"],
                             "diff_A": s_ - r["i_mean_A"], "ratio": s_ / r["i_mean_A"]})
        if cmp_:
            d = np.array([c["diff_A"] for c in cmp_])
            result["supply_check"] = {"pairs": cmp_, "mean_diff_A": float(d.mean()),
                                      "sd_diff_A": float(d.std(ddof=1)) if len(d) > 1 else None,
                                      "mean_ratio": float(np.mean([c["ratio"] for c in cmp_]))}
    path = common.write_json(common.out_path(res, "system_stats.json", syn), result, syn)
    print("%d runs (%d in cells) -> %s, %s" % (len(runs), len(cell_runs), out, path))


if __name__ == "__main__":
    main()
