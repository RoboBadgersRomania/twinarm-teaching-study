"""S7: the system figure, from data/system and results/system_stats.json (energy.py).

    fig_system.pdf  (text width)
      (a) energy of a cycle against its duration, one point per run, and the fitted line E = a + b T (E1)
      (b) the trade-off per (speed, MPC) cell: median energy against median placement error (or tracking error when
          there are no placement photos); cells on the Pareto front (time, energy, error) filled, the others open;
          the tolerance T as a line when it was given to energy.py
      (c) tracking error against replay speed, MPC on and off: median and IQR (E2)

    python fig_system.py [--synthetic]
"""
import argparse
import json

import numpy as np

import common
import style
from style import INK, INK2, MPC


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="draw from data/synthetic (test figures, never the paper)")
    ap.add_argument("--system", help="folder of runs.csv and cells.csv")
    ap.add_argument("--results", help="folder of system_stats.json")
    ap.add_argument("--figs", help="output folder (default: paper/figs, or data/synthetic/figs)")
    a = ap.parse_args(argv)
    _, sys_dir, res_dir, figs = style.folders(a.synthetic)
    sys_dir, res_dir, figs = a.system or sys_dir, a.results or res_dir, a.figs or figs
    files = common.find(sys_dir, "runs.csv") + common.find(sys_dir, "cells.csv") + \
        common.find(res_dir, "system_stats.json")
    if len(files) != 3:
        raise SystemExit("need runs.csv, cells.csv (in %s) and system_stats.json (in %s)" % (sys_dir, res_dir))
    syn = common.synthetic_of(files)
    if syn != a.synthetic and not (a.system or a.results):
        raise SystemExit("the inputs are %s but --synthetic is %s" % ("synthetic" if syn else "real", a.synthetic))
    runs = [r for r in common.read_csv(files[0]) if not r["tag"].startswith(("warm", "hold_")) and r["t_cycle_s"]]
    cells = common.read_csv(files[1])
    with open(files[2], encoding="utf-8") as f:
        res = json.load(f)

    style.apply()
    import matplotlib.pyplot as plt
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(style.TEXT_IN, 2.15))

    # (a) E against T
    for m, (label, color, marker) in MPC.items():
        rs = [r for r in runs if r["mpc"] == m]
        ax1.scatter([common.num(r["t_cycle_s"]) for r in rs], [common.num(r["e_cycle_J"]) for r in rs], s=10,
                    marker=marker, facecolor=color, edgecolor="white", lw=0.4, alpha=0.85, label=label, zorder=2)
    e1 = res.get("E1_regression")
    if e1:
        t = np.array([common.num(r["t_cycle_s"]) for r in runs])
        x = np.linspace(0, t.max() * 1.05, 50)
        ax1.plot(x, e1["a_J"] + e1["b_W"] * x, color=INK2, lw=0.8, ls="--", zorder=1)
        ax1.text(0.04, 0.96, "$E = %.1f + %.2f\\,T$\n$R^2 = %.3f$" % (e1["a_J"], e1["b_W"], e1["r2"]),
                 transform=ax1.transAxes, va="top", fontsize=7, color=INK)
    ax1.set_xlim(left=0)
    ax1.set_ylim(bottom=0)
    ax1.set_xlabel("Cycle time $T$ (s)")
    ax1.set_ylabel("Energy per cycle $E$ (J)")
    ax1.legend(loc="lower right", handletextpad=0.3)
    style.panel(ax1, "a", "Energy and cycle time")

    # (b) energy against error, per cell
    err = res.get("pareto", {}).get("error_measure", "track_rms_deg_med")
    err_label = "Median placement error (mm)" if err == "e_place_mm_med" else "Median tracking error RMS (deg)"
    front = {(float(c["speed"]), c["mpc"]) for c in res.get("pareto", {}).get("cells", [])}
    for m, (label, color, marker) in MPC.items():
        cs = sorted([c for c in cells if c["mpc"] == m], key=lambda c: common.num(c["speed"]))
        e = [common.num(c["e_cycle_J_med"]) for c in cs]
        y = [common.num(c[err]) for c in cs]
        ax2.plot(e, y, color=color, lw=0.7, alpha=0.6, zorder=1)
        for c, xe, ye in zip(cs, e, y):
            on = (common.num(c["speed"]), m) in front
            ax2.scatter(xe, ye, s=26, marker=marker, facecolor=color if on else "white", edgecolor=color, lw=1.0,
                        zorder=3, label=label if c is cs[0] else None)
            ax2.annotate("%g%%" % common.num(c["speed"]), (xe, ye), xytext=(-4, -9) if m == "on" else (5, 2),
                         ha="right" if m == "on" else "left",
                         textcoords="offset points", fontsize=6, color=INK2)
    tol = res.get("tolerance")
    if tol and err == "e_place_mm_med":
        ax2.axhline(tol["T_mm"], color=INK2, lw=0.7, ls=":")
        ax2.annotate("tolerance %g mm" % tol["T_mm"], (1, tol["T_mm"]), xycoords=("axes fraction", "data"),
                     xytext=(-2, 2), textcoords="offset points", ha="right", va="bottom", fontsize=6, color=INK2)
    ax2.set_xlabel("Median energy per cycle (J)")
    ax2.set_ylabel(err_label)
    ax2.legend(loc="center right", handletextpad=0.3, markerscale=0.7, title="filled: on the Pareto front", title_fontsize=6)
    ax2.margins(x=0.12, y=0.12)
    style.panel(ax2, "b", "Trade-off by replay speed")

    # (c) tracking error against speed
    speeds = sorted({common.num(r["speed"]) for r in runs})
    for k, (m, (label, color, marker)) in enumerate(MPC.items()):
        med, lo, hi = [], [], []
        for s in speeds:
            v = [common.num(r["track_rms_deg"]) for r in runs if r["mpc"] == m and common.num(r["speed"]) == s]
            q1, q2, q3 = np.percentile(v, [25, 50, 75])
            med.append(q2)
            lo.append(q2 - q1)
            hi.append(q3 - q2)
        dx = (k - 0.5) * 0.03 * (speeds[-1] - speeds[0])
        ax3.errorbar(np.array(speeds) + dx, med, yerr=[lo, hi], color=color, marker=marker, ms=4, mec="white",
                     mew=0.6, capsize=0, elinewidth=1.0, label=label)
        ax3.annotate(label, (speeds[-1] + dx, med[-1]), xytext=(5, 0), textcoords="offset points", va="center",
                     fontsize=6.5, color=INK)
    ax3.set_xticks(speeds, ["%g" % s for s in speeds])
    ax3.set_xlim(speeds[0] - 0.12 * (speeds[-1] - speeds[0]), speeds[-1] + 0.4 * (speeds[-1] - speeds[0]))
    ax3.set_ylim(bottom=0)
    ax3.set_xlabel("Replay speed (% of the taught speed)")
    ax3.set_ylabel("Tracking error RMS (deg)")
    ax3.legend(loc="upper left", handletextpad=0.3)
    style.panel(ax3, "c", "Tracking and MPC")

    for ax in (ax1, ax2, ax3):
        ax.grid(True)
        ax.set_axisbelow(True)
    fig.text(0.995, -0.02, "%d runs in %d cells; (c): median and IQR" % (len(runs), len(cells)), ha="right",
             va="top", fontsize=6.5, color=INK)
    fig.tight_layout(w_pad=1.0)
    return [style.save(fig, "fig_system.pdf", syn, "fig_system.py", figs)]


if __name__ == "__main__":
    main()
