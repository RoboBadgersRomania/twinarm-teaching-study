"""Shared helpers for the analysis scripts: where things are, CSV and JSON in and out, and the synthetic-data rule.

Synthetic data (make_synthetic.py) is only for testing the scripts. Every synthetic file name starts with SYNTHETIC_,
every table made from it carries synthetic = 1 and gets the same prefix, and no script mixes synthetic and real inputs.
Nothing synthetic may reach the paper (check_paper refuses it).
"""
import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, "system", "app")       # program.py: the twin of the Teensy's waypoint rule
SYN = "SYNTHETIC_"


def program_module():
    """system/app/program.py, the Python twin of the firmware's waypoint rule (imported, not copied)."""
    if APP not in sys.path:
        sys.path.insert(0, APP)
    import program
    return program


def is_syn(path):
    return os.path.basename(path).startswith(SYN)


def find(folder, pattern):
    """Files in folder matching pattern, real or synthetic (SYNTHETIC_ + pattern), sorted."""
    out = glob.glob(os.path.join(folder, pattern)) + glob.glob(os.path.join(folder, SYN + pattern))
    return sorted(set(out))


def synthetic_of(paths):
    """True if the inputs are synthetic, False if real; stops when they are mixed."""
    paths = [p for p in paths if p]
    kinds = {is_syn(p) for p in paths}
    if len(kinds) > 1:
        sys.exit("refused: synthetic and real inputs mixed: %s" % ", ".join(os.path.basename(p) for p in paths))
    return kinds == {True}


def out_path(folder, name, synthetic):
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, (SYN if synthetic else "") + name)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields, synthetic):
    """rows: dicts; a synthetic column is added (1 or 0). Floats are written with up to 6 significant digits."""
    fields = list(fields) + ["synthetic"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, "")) for k in fields[:-1]} | {"synthetic": int(synthetic)})
    return path


def fmt(v):
    if isinstance(v, float):
        return "" if v != v else "%.6g" % v  # NaN -> empty
    return v


def write_json(path, obj, synthetic):
    obj = {"synthetic": int(synthetic), **obj}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda v: None if isinstance(v, float) and v != v else str(v))
    return path


def num(v, default=float("nan")):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def default_dirs(synthetic):
    """Where outputs go when no folder is given: data/... for real data, data/synthetic/... for synthetic."""
    base = os.path.join(ROOT, "data", "synthetic") if synthetic else os.path.join(ROOT, "data")
    return {"study": os.path.join(base, "study"), "system": os.path.join(base, "system"),
            "results": os.path.join(base, "results") if synthetic else os.path.join(ROOT, "results")}
