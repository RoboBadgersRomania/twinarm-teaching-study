"""The scripts checked against synthetic data whose truth is known: S1 makes it in a temporary folder, S2-S6 run on it,
and their results are compared with the truth files. Nothing is written outside that folder (--keep keeps it).

    python selftest.py [--keep]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FAILS = []


def run(*args):
    r = subprocess.run([sys.executable, os.path.join(HERE, args[0])] + list(args[1:]), capture_output=True, text=True,
                       cwd=HERE)
    if r.returncode:
        print(r.stdout + r.stderr)
        raise SystemExit("%s failed" % args[0])
    return r.stdout


def check(name, ok, info=""):
    print("%-4s %s %s" % ("ok" if ok else "FAIL", name, info))
    if not ok:
        FAILS.append(name)


FIXTURE = r"""\documentclass[conference,a4paper]{IEEEtran}
\usepackage{graphicx}
\begin{document}
\title{Test document for check\_paper}
\author{\IEEEauthorblockN{A. Tester}\IEEEauthorblockA{tester@example.org}}
\maketitle
\begin{abstract}
ABSTRACT
\end{abstract}
\section{Introduction}
\subsection{Context}
A sentence that cites the test entry \cite{fixtureA}.
\subsection{Motivation}
BODY
\subsection{Objectives and Research Question}
A sentence.
\section{Existing Theories and Previous Work}
\subsection{Identified Research Gaps}
A sentence.
\section{The System}
A sentence.
\section{Methodology}
No generative AI tool wrote or edited this test text.
\section{Findings}
\begin{figure}[t]\centering\includegraphics[width=\columnwidth]{figs/FIG}\caption{A test figure.}\end{figure}
\section{Discussion}
\subsection{Answering the Research Question}
A sentence.
\subsection{Match and Contribution}
A sentence.
\section{Conclusion}
\subsection{Limitations}
A sentence.
\subsection{Contribution}
A sentence.
\subsection{Future Work}
A sentence.
\bibliographystyle{IEEEtran}
\bibliography{refs}
\end{document}
"""
FIXTURE_BIB = "@misc{fixtureA, author = {A. Tester}, title = {A test entry}, year = {2023}}\n"


def paper_fixtures(d, figs):
    """A clean test document must pass check_paper; one with a fault of every kind must fail on each of them."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import style
    style.apply()
    cases = {
        "clean": dict(abstract="A short abstract in plain words.", body="A sentence.", fig="plain.pdf", bib=""),
        "faulty": dict(abstract="The error fell by $40\\%$ to 2 mm.",
                       body="This was not yet tested; the colour of the board changed the zebra response. "
                            "See C:/Users/someone/paper/x.pdf.",
                       fig="SYNTHETIC_fig_system.pdf",
                       bib="@misc{oldB, author = {B. Old}, title = {An old entry}, year = {2019}}\n"),
    }
    expect = {"clean": [], "faulty": ["is from 2019", "never cited", "formulas or symbols", "promise phrasing",
                                      "British spelling", "out-of-scope term", "synthetic file in the paper folder",
                                      "PDF text says 'synthetic'", "local path"]}
    terms = Path(d) / "out_of_scope.txt"          # the test's own list, so the check runs without private/
    terms.write_text("# test term\nzebra\n", encoding="utf-8")
    for name, c in cases.items():
        paper = Path(d) / ("paper_" + name)
        (paper / "figs").mkdir(parents=True)
        if c["fig"] == "plain.pdf":
            fig, ax = plt.subplots(figsize=(style.COLUMN_IN, 1.2))
            ax.plot([0, 1, 2], [0, 1, 0.5], color=style.BLUE)
            ax.set_xlabel("x")
            style.save(fig, "plain.pdf", False, "selftest.py", str(paper / "figs"))
        else:
            shutil.copy2(os.path.join(figs, c["fig"]), paper / "figs" / c["fig"])
        tex = FIXTURE.replace("ABSTRACT", c["abstract"]).replace("BODY", c["body"]).replace("FIG", c["fig"])
        (paper / "main.tex").write_text(tex, encoding="utf-8")
        (paper / "refs.bib").write_text(FIXTURE_BIB + c["bib"], encoding="utf-8")
        subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "main.tex"], cwd=paper, capture_output=True)
        r = subprocess.run([sys.executable, os.path.join(HERE, "check_paper.py"), "--paper", str(paper),
                            "--terms", str(terms)],
                           capture_output=True, text=True, cwd=HERE)
        fails = [ln for ln in r.stdout.splitlines() if ln.startswith("FAIL")]
        if name == "clean":
            check("S8 a clean document passes check_paper", r.returncode == 0 and not fails,
                  "; ".join(fails) if fails else "")
        else:
            missed = [e for e in expect[name] if not any(e in f for f in fails)]
            check("S8 check_paper finds every planted fault", r.returncode == 1 and not missed,
                  "missed: %s" % missed if missed else "(%d failures)" % len(fails))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    d = tempfile.mkdtemp(prefix="twinarm_selftest_")
    try:
        raw, res = os.path.join(d, "raw"), os.path.join(d, "results")
        p = lambda *x: os.path.join(d, *x)
        run("make_synthetic.py", "--out", d)
        syn = lambda n: os.path.join(d, "SYNTHETIC_" + n)

        # S3 first: the study's placement can come from it
        cam = os.path.join(raw, "camera")
        run("camera_measure.py", "calibrate", "--images", os.path.join(cam, "calib"), "--out", p("SYNTHETIC_cam.json"))
        run("camera_measure.py", "measure", "--board", os.path.join(cam, "SYNTHETIC_board.json"), "--camera",
            p("SYNTHETIC_cam.json"), "--images", os.path.join(cam, "study"), "--out", p("SYNTHETIC_place.csv"))
        run("camera_measure.py", "validate", "--board", os.path.join(cam, "SYNTHETIC_board.json"), "--camera",
            p("SYNTHETIC_cam.json"), "--images", os.path.join(cam, "grid"), "--truth", os.path.join(cam, "SYNTHETIC_grid_truth.csv"),
            "--out", p("SYNTHETIC_val.json"))
        m = pd.read_csv(p("SYNTHETIC_place.csv")).merge(pd.read_csv(syn("truth_camera.csv")), on=["tag", "object"],
                                                        suffixes=("", "_true"))
        e = (m.err_mm - m.err_mm_true).abs().max()
        check("S3 placement error vs truth < 1 mm", len(m) == 12 and e < 1.0, "(%d objects, max %.3f mm)" % (len(m), e))
        v = json.load(open(p("SYNTHETIC_val.json")))
        check("S3 validation grid max error < 1 mm", v["n"] == 30 and v["err_max_mm"] < 1.0,
              "(n %d, max %.3f mm)" % (v["n"], v["err_max_mm"]))

        # S4
        vid = os.path.join(raw, "video")
        run("latency_video.py", "--video", os.path.join(vid, "SYNTHETIC_latency.avi"), "--rois",
            os.path.join(vid, "SYNTHETIC_rois.json"), "--out", p("SYNTHETIC_lat.csv"))
        m = pd.read_csv(p("SYNTHETIC_lat.csv")).merge(pd.read_csv(syn("truth_video.csv")), on="move",
                                                      suffixes=("", "_true"))
        e = (m.latency_ms - m.latency_ms_true).abs().max()
        check("S4 latency within one frame", len(m) == 10 and e <= 1000 / 240 + 1e-9, "(%d moves, max %.2f ms)" % (
            len(m), e))

        # S2
        run("parse_study.py", "--raw", os.path.join(raw, "study"), "--out", p("study"))
        t = pd.read_csv(p("study", "SYNTHETIC_trials.csv"))
        tr = pd.read_csv(syn("truth_study.csv"))
        m = tr.merge(t, on=["code", "cond", "layout", "trial"], suffixes=("_true", ""))
        check("S2 every trial found", len(t) == len(tr) == len(m) == 144, "(%d of %d)" % (len(m), len(tr)))
        check("S2 T_teach exact", (m.t_teach - m.t_teach_s).abs().max() < 0.006)
        for k in ("success", "n_corr", "n_wp", "period"):
            check("S2 %s exact" % k, bool((m[k + "_true"] == m[k]).all()))
        check("S2 e_place", np.nanmax((m.e_place - m.e_place_mm).abs()) < 0.001)
        stopped = t[t.n_stops > 0]
        check("S2 a stopped attempt is repeated, not counted", len(stopped) == 1 and stopped.outcome.iloc[0] == "success")
        part = pd.read_csv(p("study", "SYNTHETIC_participants.csv"))
        check("S2 RTT from the logs", part.rtt_p50_ms.between(20, 30).all(), "(p50 %.1f-%.1f ms)" % (
            part.rtt_p50_ms.min(), part.rtt_p50_ms.max()))

        # S6
        run("stats.py", "--study", p("study"), "--results", res, "--delta", "1.0")
        s = json.load(open(os.path.join(res, "SYNTHETIC_study_stats.json")))
        check("S6 24 pairs", s["n_pairs"] == 24)
        check("S6 H1 finds the made-up effect", s["H1_t_teach"]["p"] < 0.05 and s["H1_t_teach"]["hl_diff_J_minus_M"] > 0)
        ci = s["H1_t_teach"]["hl_ci95"]
        check("S6 H1 CI holds the estimate", ci[0] <= s["H1_t_teach"]["hl_diff_J_minus_M"] <= ci[1])
        check("S6 Holm p >= raw p", all(s[k]["p_holm"] >= s[k]["p"] for k in ("H2_n_corr", "H3_rtlx", "H3_sus",
                                                                                "H4_e_place")))
        check("S6 no order effect was made, none found", s["order_effect"]["p"] > 0.05)

        # S5
        run("energy.py", "--runs", os.path.join(raw, "runs"), "--out", p("system"), "--results", res,
            "--tolerance", "2.5")
        r = json.load(open(os.path.join(res, "SYNTHETIC_system_stats.json")))
        truth = json.load(open(syn("truth_system.json")))
        check("S5 85 runs + 3 hold, 80 in cells", r["runs"] == 88 and r["cell_runs"] == 80 and r["warmup"] == 5)
        check("S5 energy matches the firmware's end line", r["energy_check_max_rel_diff"] < 1e-3,
              "(max rel. diff %.2g)" % r["energy_check_max_rel_diff"])
        b, (lo, hi) = r["E1_regression"]["b_W"], r["E1_regression"]["b_ci"]
        check("S5 slope b ~ the holding power", abs(b - truth["p_hold_W"]) < 0.1, "(b %.3f W, truth %.2f W)" % (
            b, truth["p_hold_W"]))
        check("S5 MPC on tracks better at every speed", all(x["median_on"] < x["median_off"] and x["p_holm"] < 0.05
                                                            for x in r["E2_mpc_tracking"]))
        sc = r["supply_check"]
        check("S5 supply check sees the supply reading high", sc["mean_diff_A"] > 0)

        # S7: the figures from the synthetic tables, into the temporary folder
        figs = p("figs")
        run("fig_study.py", "--study", p("study"), "--figs", figs)
        run("fig_system.py", "--system", p("system"), "--results", res, "--figs", figs)
        made = sorted(os.listdir(figs))
        check("S7 three figures, all named SYNTHETIC_", made == ["SYNTHETIC_fig_learning.pdf",
                                                                  "SYNTHETIC_fig_study_pairs.pdf",
                                                                  "SYNTHETIC_fig_system.pdf"], str(made))
        if shutil.which("pdffonts"):
            import check_paper
            bad = [f for m_ in made for f in check_paper.fonts(Path(figs) / m_) if f[1] == "Type 3" or f[2] != "yes"]
            check("S7 fonts embedded, no Type 3", not bad, str(bad) if bad else "")

        # S8: check_paper on a small test document, clean and with every kind of fault
        if shutil.which("latexmk") and shutil.which("pdftotext"):
            paper_fixtures(d, figs)
        else:
            print("skip S8 (no latexmk or pdftotext)")
    finally:
        if a.keep:
            print("kept:", d)
        else:
            shutil.rmtree(d, ignore_errors=True)
    print("\n%s (%d failed)" % ("ALL OK" if not FAILS else "FAILED: " + ", ".join(FAILS), len(FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
