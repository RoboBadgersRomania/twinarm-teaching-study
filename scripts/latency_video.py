"""S4: master-to-follower latency from a high-speed video that shows both arms (notes: protocol-sistem section 4).

In each of two regions (rois.json: {"fps": 240, "master": [x, y, w, h], "follower": [x, y, w, h]}) the motion signal
is the mean absolute difference between a frame and the one before. The noise floor is the median + k x MAD of that
signal (k = --k, 6 by default) over the whole video, so it needs stretches where nothing moves; a move starts at the
first frame above it after at least --quiet frames below it. Each master onset is paired with the first follower onset
that follows it within --window ms, and the latency is the frame difference / fps. The resolution is one frame
(4.2 ms at 240 fps). A smooth start is seen a few frames after it begins; the delay cancels when both arms
start alike (the follower copies the master), which the onset plot (--plot) lets one check. Output: one row per pair (latency CSV) and the median and IQR (JSON).

    python latency_video.py --video run.mp4 --rois rois.json [--plot onsets.png]
"""
import argparse
import json
import os

import cv2
import numpy as np

import common


def motion(video, rois):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("cannot open " + video)
    prev, sig = None, {k: [] for k in rois}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        g = g.astype(np.float32)
        if prev is not None:
            for k, (x, y, w, h) in rois.items():
                sig[k].append(float(np.mean(np.abs(g[y:y + h, x:x + w] - prev[y:y + h, x:x + w]))))
        prev = g
    cap.release()
    # signal[i] is the change from frame i to i + 1: an onset at i means frame i + 1 is the first that moved
    return {k: np.array(v) for k, v in sig.items()}


def onsets(s, k, quiet):
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826
    thr = med + k * max(mad, 1e-6)
    above = s > thr
    out, run = [], quiet  # quiet frames below the threshold so far (the start counts as quiet)
    for i, a in enumerate(above):
        if a and run >= quiet:
            out.append(i + 1)
        run = 0 if a else run + 1
    return out, thr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--rois", required=True)
    ap.add_argument("--fps", type=float, help="the camera's real frame rate, if the file's says otherwise")
    ap.add_argument("--k", type=float, default=6.0)
    ap.add_argument("--quiet", type=int, default=24, help="frames without motion before a new onset")
    ap.add_argument("--window", type=float, default=500.0, help="ms within which the follower must start")
    ap.add_argument("--out")
    ap.add_argument("--plot")
    a = ap.parse_args()
    syn = common.synthetic_of([a.video, a.rois])
    with open(a.rois, encoding="utf-8") as f:
        cfg = json.load(f)
    fps = a.fps or cfg.get("fps") or cv2.VideoCapture(a.video).get(cv2.CAP_PROP_FPS)
    rois = {k: cfg[k] for k in ("master", "follower")}
    sig = motion(a.video, rois)
    om, tm = onsets(sig["master"], a.k, a.quiet)
    of, tf = onsets(sig["follower"], a.k, a.quiet)
    rows, used = [], set()
    for m in om:
        f = next((x for x in of if x > m and x not in used and (x - m) / fps * 1000 <= a.window), None)
        if f is None:
            continue
        used.add(f)
        rows.append({"move": len(rows) + 1, "master_frame": m, "follower_frame": f,
                     "latency_ms": (f - m) / fps * 1000})
    lat = np.array([r["latency_ms"] for r in rows])
    res = {"video": os.path.basename(a.video), "fps": fps, "frame_ms": 1000 / fps, "master_onsets": len(om),
           "follower_onsets": len(of), "pairs": len(rows), "unpaired_master": len(om) - len(rows),
           "threshold_master": tm, "threshold_follower": tf}
    if len(lat):
        q1, med, q3 = np.percentile(lat, [25, 50, 75])
        res.update({"median_ms": float(med), "q1_ms": float(q1), "q3_ms": float(q3), "min_ms": float(lat.min()),
                    "max_ms": float(lat.max())})
    base = os.path.splitext(os.path.basename(a.video))[0]
    base = base[len(common.SYN):] if base.startswith(common.SYN) else base
    folder = os.path.dirname(os.path.abspath(a.out)) if a.out else os.path.dirname(os.path.abspath(a.video))
    out = a.out or common.out_path(folder, base + "_pairs.csv", syn)
    common.write_csv(out, rows, ["move", "master_frame", "follower_frame", "latency_ms"], syn)
    common.write_json(os.path.splitext(out)[0] + ".json", res, syn)
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 3.2))
        t = np.arange(len(sig["master"])) / fps
        for k, c, thr in (("master", "C0", tm), ("follower", "C1", tf)):
            ax.plot(t, sig[k], c, lw=0.8, label=k)
            ax.axhline(thr, color=c, ls=":", lw=0.8)
        for r in rows:
            ax.axvline(r["master_frame"] / fps, color="C0", lw=0.5, alpha=0.5)
            ax.axvline(r["follower_frame"] / fps, color="C1", lw=0.5, alpha=0.5)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("frame difference")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=150)
    print("%d pairs, median %s ms -> %s" % (len(rows), "%.1f" % res["median_ms"] if len(lat) else "-", out))


if __name__ == "__main__":
    main()
