"""S8: rebuilds the paper from its sources (paper/ stays on the machine; see .gitignore).

    python build.py               figures, PDF, checks and dist/ (same as "all")
    python build.py figures       fig_study.py and fig_system.py from the real data -> paper/figs/
    python build.py paper         paper/main.pdf with latexmk
    python build.py check         check_paper.py
    python build.py dist          dist/twinarm-teaching-study.pdf, the Overleaf folder dist/overleaf/ and its zip
    python build.py submission N  dist/Contribution_N.pdf for ConfTool (N = the contribution number), after a check

The paper is submitted with the authors named (the general chair agreed to a draft submission, 4 Dec 2026), so there
is no anonymous build; the check still refuses an author in the PDF metadata and any local path.
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
PAPER = ROOT / "paper"
DIST = ROOT / "dist"
FIGURE_SCRIPTS = ["fig_study.py", "fig_system.py"]
OVERLEAF = ["main.tex", "refs.bib", "IEEEtran.cls", "IEEEtran.bst"]
OVERLEAF_DIRS = ["figs", "generated"]


def run(cmd, cwd):
    print("+", " ".join(str(c) for c in cmd))
    if not Path(cwd).is_dir():
        sys.exit("no folder %s" % cwd)
    if subprocess.run([str(c) for c in cmd], cwd=cwd).returncode:
        sys.exit("stopped: %s failed (its message is above)" % Path(str(cmd[1] if len(cmd) > 1 else cmd[0])).name)


def figures():
    for s in FIGURE_SCRIPTS:
        run([sys.executable, SCRIPTS / s], cwd=SCRIPTS)


def paper():
    run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=PAPER)


def check():
    run([sys.executable, SCRIPTS / "check_paper.py", "--paper", PAPER], cwd=ROOT)


def dist():
    DIST.mkdir(exist_ok=True)
    shutil.copy2(PAPER / "main.pdf", DIST / "twinarm-teaching-study.pdf")
    folder = DIST / "overleaf"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for name in OVERLEAF:
        if (PAPER / name).exists():
            shutil.copy2(PAPER / name, folder / name)
    for d in OVERLEAF_DIRS:
        if (PAPER / d).is_dir():
            shutil.copytree(PAPER / d, folder / d)
    archive = DIST / "overleaf.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(folder).as_posix())
    print("wrote %s, %s and %s" % (DIST / "twinarm-teaching-study.pdf", folder, archive))


def submission(number=None):
    if not (number and number.isdigit()):
        sys.exit("usage: python build.py submission <contribution number from ConfTool>")
    check()
    DIST.mkdir(exist_ok=True)
    out = DIST / ("Contribution_%s.pdf" % number)
    shutil.copy2(PAPER / "main.pdf", out)
    print("wrote", out)


STEPS = {"figures": [figures], "paper": [paper], "check": [check], "dist": [dist], "submission": [submission],
         "all": [figures, paper, check, dist]}

if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    if target not in STEPS:
        sys.exit("unknown target '%s'; use one of: %s" % (target, ", ".join(STEPS)))
    args = sys.argv[2:3] if target == "submission" else []
    for step in STEPS[target]:
        step(*args)
