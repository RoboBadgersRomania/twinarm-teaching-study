"""S3: the overhead camera -> where each object ended up on the board, and how far from its target (mm).

    calibrate  ChArUco photos -> camera.json (intrinsics, distortion, RMS reprojection error)
    measure    board photos -> placement CSV: tag, object, x_mm, y_mm, target_x_mm, target_y_mm, err_mm, within
               (tag = the photo's file name without extension, e.g. P01_J_L1_t2_test3 or the run's tag; for study
               tags the code, cond, layout, trial and test columns are filled too, as parse_study.py reads them)
    validate   photos of an object at known places (truth CSV: image, object, x_mm, y_mm) -> bias and SD
    live       the webcam with the errors drawn on it, to decide success on the spot (protocol section 8)

The board (board.json): four ArUco markers at its corners give its pose (solvePnP with the camera's intrinsics; frame:
x right, y down, z into the table, mm); each object carries a marker on its top, at a known height, so its centre is
where the camera ray through the marker's centre meets the plane of that height. Without camera.json the board is
taken as seen straight through a homography, and the object's height is not corrected (a warning says so).
"""
import argparse
import json
import os
import re

import cv2
import numpy as np

import common

TAG_RE = re.compile(r"^(?:SYNTHETIC_)?([PX]\d{2})_([JM])_(L\d)_t(\d)_test(\d+)$")


def load_board(path):
    with open(path, encoding="utf-8") as f:
        b = json.load(f)
    b["dict"] = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, b["dictionary"]))
    return b


def detect(img, dictionary):
    det = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(img)
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)} if ids is not None else {}


def square(cx, cy, side, z=0.0):
    h = side / 2
    return np.array([(cx - h, cy - h, z), (cx + h, cy - h, z), (cx + h, cy + h, z), (cx - h, cy + h, z)], float)


def centre(q):
    """Where the diagonals of the marker's image cross (the projection of its true centre)."""
    p1, p3, p2, p4 = q[0], q[2], q[1], q[3]
    d1, d2 = p3 - p1, p4 - p2
    cross = lambda a, b: a[0] * b[1] - a[1] * b[0]
    s = cross(p2 - p1, d2) / cross(d1, d2)
    return p1 + s * d1


class Board:
    def __init__(self, board, cam=None):
        self.b, self.cam = board, cam

    def pose(self, found):
        obj, img = [], []
        for mid, (x, y) in self.b["board_markers"].items():
            if int(mid) in found:
                obj.append(square(x, y, self.b["board_marker_mm"]))
                img.append(found[int(mid)])
        if len(obj) < 2:
            return None
        obj, img = np.concatenate(obj), np.concatenate(img).astype(np.float64)
        if self.cam:
            K, dist = np.array(self.cam["K"]), np.array(self.cam["dist"])
            ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            return ("pnp", cv2.Rodrigues(rvec)[0], tvec.ravel(), K, dist) if ok else None
        H, _ = cv2.findHomography(img, obj[:, :2])
        return ("homography", H)

    def locate(self, pose, quad, height):
        c = centre(quad)
        if pose[0] == "homography":
            p = cv2.perspectiveTransform(c.reshape(1, 1, 2), pose[1]).ravel()
            return float(p[0]), float(p[1])
        _, R, t, K, dist = pose
        n = cv2.undistortPoints(c.reshape(1, 1, 2), K, dist).ravel()
        ray = R.T @ np.array([n[0], n[1], 1.0])
        C = -R.T @ t
        s = (-height - C[2]) / ray[2]   # the marker's plane: z = -height (above the board)
        X = C + s * ray
        return float(X[0]), float(X[1])

    def measure(self, img, layout=None):
        found = detect(img, self.b["dict"])
        pose = self.pose(found)
        if pose is None:
            return None, found
        out = []
        for mid, o in self.b["objects"].items():
            if int(mid) not in found:
                continue
            x, y = self.locate(pose, found[int(mid)], o["height_mm"] if pose[0] == "pnp" else 0.0)
            r = {"object": int(mid), "x_mm": x, "y_mm": y}
            if layout and mid in self.b["layouts"].get(layout, {}):
                tx, ty = self.b["layouts"][layout][mid]
                r.update({"target_x_mm": tx, "target_y_mm": ty, "err_mm": float(np.hypot(x - tx, y - ty))})
            out.append(r)
        return out, found


def load_cam(path):
    if not path:
        print("warning: no camera.json: homography on the board plane, object height not corrected")
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cmd_calibrate(a):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a.dict))
    sx, sy = (int(v) for v in a.squares.split("x"))
    board = cv2.aruco.CharucoBoard((sx, sy), a.square_mm, a.marker_mm, d)
    det = cv2.aruco.CharucoDetector(board)
    objs, imgs, size, used, seen = [], [], None, 0, None
    files = sorted(common.find(a.images, "*.png") + common.find(a.images, "*.jpg"))
    syn = common.synthetic_of(files)
    for f in files:
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        size = g.shape[::-1]
        cc, ci, _, _ = det.detectBoard(g)
        if ci is None or len(ci) < 8:
            continue
        o, i = board.matchImagePoints(cc, ci)
        if seen is None:
            seen = np.zeros((g.shape[0] // 40 + 1, g.shape[1] // 40 + 1), bool)
        hull = cv2.convexHull(i.reshape(-1, 2).astype(np.float32)).astype(np.int32) // 40
        cv2.fillConvexPoly(seen.view(np.uint8), hull, 1)
        objs.append(o)
        imgs.append(i)
        used += 1
    if used < 5:
        raise SystemExit("only %d usable calibration photos (need 5 or more)" % used)
    flags = 0 if a.k3 else cv2.CALIB_FIX_K3  # k3 overfits unless the photos reach the corners of the frame
    rms, K, dist, _, _ = cv2.calibrateCamera(objs, imgs, size, None, None, flags=flags)
    cover = float(seen.mean())
    if cover < 0.6:
        print("warning: the board covered only %.0f %% of the frame over all photos; take more near the edges and "
              "corners" % (100 * cover))
    out = {"K": K.tolist(), "dist": dist.ravel().tolist(), "rms_px": float(rms), "photos": used, "size": size,
           "coverage": cover, "k3_free": bool(a.k3), "synthetic": int(syn)}
    path = a.out or common.out_path(os.path.dirname(os.path.abspath(a.images)), "camera.json", syn)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("calibrated from %d photos: rms %.3f px, f = %.1f, %.1f px, coverage %.0f %% -> %s" % (
        used, rms, K[0, 0], K[1, 1], 100 * cover, path))


def cmd_measure(a):
    board = Board(load_board(a.board), load_cam(a.camera))
    files = sorted(sum((common.find(a.images, p) for p in ("*.png", "*.jpg")), []))
    syn = common.synthetic_of(files + [a.board] + ([a.camera] if a.camera else []))
    rows = []
    for f in files:
        tag = os.path.splitext(os.path.basename(f))[0]
        m = TAG_RE.match(tag)
        layout = a.layout or (m.group(3) if m else None)
        res, found = board.measure(cv2.imread(f, cv2.IMREAD_GRAYSCALE), layout)
        if res is None:
            print("%s: board not found (markers seen: %s)" % (tag, sorted(found)))
            continue
        for r in res:
            r["tag"] = tag[len(common.SYN):] if tag.startswith(common.SYN) else tag
            if m:
                r.update(dict(zip(("code", "cond", "layout", "trial", "test"), m.groups())))
            if a.tolerance is not None and "err_mm" in r:
                r["within"] = int(r["err_mm"] <= a.tolerance)
            rows.append(r)
    out = a.out or common.out_path(os.path.dirname(os.path.abspath(a.images)), "placement.csv", syn)
    common.write_csv(out, rows, ["tag", "code", "cond", "layout", "trial", "test", "object", "x_mm", "y_mm",
                                 "target_x_mm", "target_y_mm", "err_mm", "within"], syn)
    print("%d objects in %d photos -> %s" % (len(rows), len(files), out))


def cmd_validate(a):
    board = Board(load_board(a.board), load_cam(a.camera))
    truth = common.read_csv(a.truth)
    syn = common.synthetic_of([a.truth, a.board] + ([a.camera] if a.camera else []))
    dx, dy = [], []
    for t in truth:
        res, _ = board.measure(cv2.imread(os.path.join(a.images, t["image"]), cv2.IMREAD_GRAYSCALE))
        r = next((x for x in res or [] if x["object"] == int(t["object"])), None)
        if r is None:
            print("%s: object %s not found" % (t["image"], t["object"]))
            continue
        dx.append(r["x_mm"] - common.num(t["x_mm"]))
        dy.append(r["y_mm"] - common.num(t["y_mm"]))
    dx, dy = np.array(dx), np.array(dy)
    e = np.hypot(dx, dy)
    out = {"n": len(e), "bias_x_mm": float(dx.mean()), "bias_y_mm": float(dy.mean()), "sd_x_mm": float(dx.std(ddof=1)),
           "sd_y_mm": float(dy.std(ddof=1)), "err_mean_mm": float(e.mean()), "err_max_mm": float(e.max())}
    path = common.write_json(a.out or common.out_path(os.path.dirname(os.path.abspath(a.truth)), "camera_validation.json",
                                                       syn), out, syn)
    print("validation: bias (%.3f, %.3f) mm, SD (%.3f, %.3f) mm, max %.3f mm -> %s" % (
        out["bias_x_mm"], out["bias_y_mm"], out["sd_x_mm"], out["sd_y_mm"], out["err_max_mm"], path))


def cmd_live(a):
    board = Board(load_board(a.board), load_cam(a.camera))
    cap = cv2.VideoCapture(a.device)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res, found = board.measure(g, a.layout)
        y = 30
        if res is None:
            cv2.putText(frame, "board not found", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        else:
            allin = bool(res) and all(r.get("err_mm", 1e9) <= a.tolerance for r in res) and \
                len(res) == len(board.b["layouts"][a.layout])
            for r in res:
                ok_ = r.get("err_mm", 1e9) <= a.tolerance
                cv2.putText(frame, "object %d: %.1f mm" % (r["object"], r.get("err_mm", float("nan"))), (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0) if ok_ else (0, 0, 255), 2)
                y += 34
            cv2.putText(frame, "WITHIN %.1f mm" % a.tolerance if allin else "NOT within %.1f mm" % a.tolerance,
                        (20, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 200, 0) if allin else (0, 0, 255), 3)
        cv2.imshow("placement (q quits)", frame)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--images", required=True)
    c.add_argument("--squares", default="7x5")
    c.add_argument("--square-mm", type=float, default=30.0)
    c.add_argument("--marker-mm", type=float, default=22.0)
    c.add_argument("--dict", default="DICT_4X4_50")
    c.add_argument("--k3", action="store_true", help="also fit k3 (wide-angle lenses)")
    c.add_argument("--out")
    for name in ("measure", "validate", "live"):
        s = sub.add_parser(name)
        s.add_argument("--board", required=True, help="board.json")
        s.add_argument("--camera", help="camera.json from calibrate")
        if name != "live":
            s.add_argument("--images", required=True)
            s.add_argument("--out")
        if name == "validate":
            s.add_argument("--truth", required=True)
        else:
            s.add_argument("--layout", help="L1 or L2 (else from the photo's tag)", required=name == "live")
            s.add_argument("--tolerance", type=float, required=name == "live")
        if name == "live":
            s.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    {"calibrate": cmd_calibrate, "measure": cmd_measure, "validate": cmd_validate, "live": cmd_live}[a.cmd](a)


if __name__ == "__main__":
    main()
