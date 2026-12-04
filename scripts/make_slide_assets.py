"""Assets of the 3D view in the slides (slides/): oblique stills and the data of the interactive point cloud.

  python scripts/make_slide_assets.py --src ../scale_study/runs/upstream --seq 08
Reads <src>/{plain,C4}_w30_o15/<seq>/{camera_poses.txt,pointcloud_sample.npz} (VGGT-Long's own runs; the point-cloud
samples are not tracked in git). Both maps are Sim(3)-aligned to the ground-truth trajectory, so they share one frame.
Writes slides/img/cloud<seq>_{plain,c4}.png and slides/cloud<seq>.js (quantised points for three.js).
"""
import argparse
import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import lib  # noqa: E402
from mr_cpu import evaluation, kitti  # noqa: E402
from mr_cpu.geometry import transform_points  # noqa: E402
from mr_cpu.trajectory import read_poses  # noqa: E402

OUT = lib.ROOT / "slides"
INK, RED, BLUE = "#1f2328", "#d1242f", "#2f6fdb"


def load(src, tag, seq, gt):
    d = Path(src) / f"{tag}_w30_o15" / seq
    est = read_poses(d / "camera_poses.txt")[:, :3, 3]
    x = np.load(d / "pointcloud_sample.npz")
    t = evaluation.sim3_align(est, gt)
    pts, rgb = transform_points(t, x["xyz"].astype(np.float64)), x["rgb"]
    traj = transform_points(t, est)
    both = np.r_[gt[:, [0, 2]], traj[:, [0, 2]]]
    lo, hi = both.min(0) - 40, both.max(0) + 40
    m = np.all((pts[:, [0, 2]] > lo) & (pts[:, [0, 2]] < hi), 1)
    m &= np.abs(pts[:, 1] - np.median(pts[m, 1])) < 25
    return pts[m], rgb[m], traj, evaluation.ate(est, gt)


def view(p, az=-55.0, el=38.0):
    """Orthographic oblique view. Input camera-0 world (x right, y down, z forward); returns screen x, y and depth."""
    q = np.c_[p[:, 0], p[:, 2], -p[:, 1]]  # east, north, up
    a, e = np.radians(az), np.radians(el)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    q = q @ rz.T
    return q[:, 0], q[:, 1] * np.sin(e) + q[:, 2] * np.cos(e), q[:, 1] * np.cos(e) - q[:, 2] * np.sin(e)


def still(name, pts, rgb, traj, gt, lim):
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
    x, y, depth = view(pts)
    o = np.argsort(-depth)
    ax.scatter(x[o], y[o], c=rgb[o] / 255.0, s=0.06, lw=0, rasterized=True)
    gx, gy, _ = view(gt)
    tx, ty, _ = view(traj)
    ax.plot(gx, gy, color=INK, lw=1.3, label="ground truth")
    ax.plot(tx, ty, color=RED, lw=1.3, label="estimated trajectory")
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3])
    ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(OUT / "img" / name, dpi=200, facecolor="white")
    plt.close(fig)


def pack(pts, rgb, traj, centre, radius, n, rng):
    sel = rng.choice(len(pts), min(n, len(pts)), replace=False)
    q = lambda a: base64.b64encode(np.clip((a - centre) / radius * 32767, -32767, 32767).astype("<i2").tobytes()).decode()
    return {"pos": q(pts[sel]), "col": base64.b64encode(rgb[sel].astype(np.uint8).tobytes()).decode(),
            "traj": q(traj[::5]), "n": int(len(sel))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--seq", default="08")
    ap.add_argument("--points", type=int, default=180_000)
    a = ap.parse_args()
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    gt = kitti.gt_cam2_poses(lib.KITTI, a.seq)[:, :3, 3]
    runs = {tag: load(a.src, tag, a.seq, gt) for tag in ("plain", "C4")}
    allx = np.concatenate([np.column_stack(view(np.r_[r[2], gt])[:2]) for r in runs.values()])
    pad = 0.04 * np.ptp(allx[:, 0])
    lim = (allx[:, 0].min() - pad, allx[:, 0].max() + pad, allx[:, 1].min() - pad, allx[:, 1].max() + pad)
    for tag, (pts, rgb, traj, ate) in runs.items():
        still(f"cloud{a.seq}_{tag.lower()}.png", pts, rgb, traj, gt, lim)
        print(tag, len(pts), "points, ATE %.2f m" % ate)
    centre = gt.mean(0)
    radius = float(max(np.abs(np.r_[r[2], gt] - centre).max() for r in runs.values()) * 1.05)
    rng = np.random.default_rng(0)
    data = {tag.lower(): {**pack(pts, rgb, traj, centre, radius, a.points, rng), "ate": round(ate, 1)}
            for tag, (pts, rgb, traj, ate) in runs.items()}
    data["gt"] = base64.b64encode(np.clip((gt[::5] - centre) / radius * 32767, -32767, 32767).astype("<i2").tobytes()).decode()
    data["radius"] = radius
    (OUT / f"cloud{a.seq}.js").write_text("window.CLOUD = " + json.dumps(data) + ";\n", encoding="utf-8")
    print("wrote", OUT / f"cloud{a.seq}.js", "%.1f MB" % ((OUT / f"cloud{a.seq}.js").stat().st_size / 1e6))


if __name__ == "__main__":
    main()
