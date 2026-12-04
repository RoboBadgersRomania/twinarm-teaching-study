"""S7: the study's figures, from data/study (parse_study.py), with the participants stats.py keeps.

    fig_study_pairs.pdf  (text width) each participant's two conditions joined by a line, for teaching time,
                         corrections, workload (RTLX) and usability (SUS); per condition the median and the IQR
    fig_learning.pdf     (column width) teaching time over the three trials: median and IQR per condition

    python fig_study.py [--synthetic]
"""
import argparse

import numpy as np

import common
import stats
import style
from style import COND, INK, MUTED

PANELS = [("t_teach_geo_s", "Teaching time", "Time to first successful\nprogram (s, log scale)", True),
          ("n_corr_mean", "Corrections", "Deleted points + failed\ntests per trial", False),
          ("rtlx", "Workload", "Raw NASA-TLX (0–100)", False),
          ("sus", "Usability", "SUS score (0–100)", False)]
ORDER = ("M", "J")


def values(pairs, key):
    v = np.array([[common.num(p[c][key]) for c in ORDER] for p in pairs])
    return v[~np.isnan(v).any(axis=1)]


def pairs_figure(pairs, syn, figs):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(style.TEXT_IN, 1.95))
    for k, (ax, (key, title, ylabel, log)) in enumerate(zip(axes, PANELS)):
        v = values(pairs, key)
        jit = np.linspace(-0.06, 0.06, len(v)) if len(v) > 1 else np.zeros(len(v))
        for row, j in zip(v, jit):
            ax.plot([0 + j, 1 + j], row, color=MUTED, lw=0.5, alpha=0.55, zorder=1)
        for x, c in enumerate(ORDER):
            label, color, marker = COND[c]
            ax.scatter(x + jit, v[:, x], s=7, color=color, marker=marker, lw=0, alpha=0.75, zorder=2)
            q1, med, q3 = np.percentile(v[:, x], [25, 50, 75])
            side = -0.24 if x == 0 else 0.24
            ax.errorbar(x + side, med, yerr=[[med - q1], [q3 - med]], fmt=marker, ms=5, color=color, mec="white",
                        mew=0.8, elinewidth=1.2, capsize=0, zorder=3)
        if log:
            from matplotlib.ticker import FuncFormatter, LogLocator
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5)))
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
        ax.set_xticks([0, 1], [COND[c][0].replace(" ", "\n") for c in ORDER])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        style.panel(ax, "abcd"[k], title)
    fig.text(0.995, -0.02, "n = %d; large marks: median and IQR" % len(pairs), ha="right", va="top", fontsize=6.5,
             color=INK)
    fig.tight_layout(w_pad=1.2)
    return style.save(fig, "fig_study_pairs.pdf", syn, "fig_study.py", figs)


def learning_figure(pairs, syn, figs):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(style.COLUMN_IN, 2.0))
    trials = np.array([1, 2, 3])
    for c, dx in (("M", -0.05), ("J", 0.05)):
        label, color, marker = COND[c]
        T = np.array([[common.num(p[c]["t%d_s" % t]) for t in trials] for p in pairs])
        T = T[~np.isnan(T).any(axis=1)]
        q1, med, q3 = np.percentile(T, [25, 50, 75], axis=0)
        ax.fill_between(trials + dx, q1, q3, color=color, alpha=0.15, lw=0)
        ax.plot(trials + dx, med, color=color, marker=marker, ms=4.5, mec="white", mew=0.7, label=label)
        ax.annotate(label, (trials[-1] + dx, med[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=7, color=INK)
    ax.set_xticks(trials, ["Trial %d" % t for t in trials])
    ax.set_xlim(0.8, 3.75)
    ax.set_ylabel("Time to first successful\nprogram (s)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncol=2, handlelength=1.6, bbox_to_anchor=(1.0, 1.12))
    fig.text(0.99, -0.03, "n = %d; line: median, band: IQR" % len(pairs), ha="right", va="top", fontsize=6.5,
             color=INK)
    fig.tight_layout()
    return style.save(fig, "fig_learning.pdf", syn, "fig_study.py", figs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="draw from data/synthetic (test figures, never the paper)")
    ap.add_argument("--study", help="folder of conditions.csv and participants.csv")
    ap.add_argument("--figs", help="output folder (default: paper/figs, or data/synthetic/figs)")
    a = ap.parse_args(argv)
    study_dir = a.study or style.folders(a.synthetic)[0]
    pairs, excluded, syn = stats.load_pairs(study_dir)
    if syn != a.synthetic and not a.study:
        raise SystemExit("the inputs are %s but --synthetic is %s" % ("synthetic" if syn else "real", a.synthetic))
    if not pairs:
        raise SystemExit("no complete pairs in " + study_dir)
    style.apply()
    figs = a.figs or style.folders(syn)[3]
    return [pairs_figure(pairs, syn, figs), learning_figure(pairs, syn, figs)]


if __name__ == "__main__":
    main()
