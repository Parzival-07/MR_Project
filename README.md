# Calibrated Confidence for Kilometre-Scale Feed-Forward SLAM

Kavish Vora, Pranav Srivastava, Mehrish Khan. Mobile Robotics, Monsoon 2026, IIIT Hyderabad.

VGGT-Long runs the feed-forward model VGGT on overlapping windows of a long monocular drive and joins the windows in a
Sim(3) pose graph with equal edge weights. We calibrate VGGT's per-pixel confidence against LiDAR and test it as edge
weights, show that the trajectory error is dominated by a one-signed bias in the seam scale that no edge weight can
remove, and correct the mean of the seam scale with a calibration learned on other drives. In VGGT-Long's own code at
window 30/15 this lowers the mean ATE over the eleven KITTI odometry drives from 44.70 m to 28.09 m (Wilcoxon
p = 0.019), with no extra network inference and a 30-line patch (`scripts/vggt_long_calib.diff`).

We train no model, so there are no WandB logs or uploaded models. VGGT, SALAD and DINOv2 are used with their released
weights.

## Repository layout

| Path | Contents |
|---|---|
| `mr_gpu/run_vggt.py` | GPU: VGGT on overlapping windows and VGGT-Long's loop windows, SALAD descriptors |
| `mr_cpu/` | CPU library: Sim(3) Lie algebra, seam alignment (identical to VGGT-Long's IRLS), true edge errors, pixel and edge calibration, pose-graph back end with weights and robust kernels (Huber, DCS), evaluation (ATE, KITTI t_rel/r_rel), false-loop stress test |
| `scripts/` | The experiments of the report (one script per table or figure, listed below) and the GPU drivers |
| `scripts/vggt_long_calib.diff` | The patch that adds the calibrated seam scale to VGGT-Long |
| `configs/` | Pipeline configurations (`kitti_final30.json`: pixel calibration, edge calibration and false loops) |
| `results/final/runs/` | Per-seam data of every run (edges, true errors, features; about 66 MB) and VGGT-Long's own trajectories, plain and corrected |
| `results/final/tables/` | Every number of the report; `SUMMARY.md` collects them |
| `results/final/figures/` | Every figure of the report |
| `results/final30/` | Pixel calibration, edge calibration and false-loop results at window 30/15 on drives 00, 02, 05, 07 |
| `tests/` | Unit and end-to-end tests |

## Setup

CPU part (all tables and figures from the included run files), Python 3.10 or newer:
```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.txt      # Windows: .venv\Scripts\python
```

KITTI odometry ground truth (needed by every step; 3.6 MB of poses plus calibration):
```bash
mkdir -p data && cd data
B=https://s3.eu-central-1.amazonaws.com/avg-kitti
wget $B/data_odometry_calib.zip $B/data_odometry_poses.zip
unzip -q data_odometry_calib.zip && unzip -q data_odometry_poses.zip && mv dataset kitti && cd ..
```
This gives `data/kitti/poses/SS.txt` and `data/kitti/sequences/SS/{calib.txt,times.txt}`. Only the GPU steps need the
images (`data_odometry_color.zip`, 65 GB) and only the pixel calibration needs the LiDAR scans
(`data_odometry_velodyne.zip`, 80 GB); unzip them into the same `data/kitti/sequences/SS/` folders.

Check the installation: `python -m unittest discover -s tests` (tests that need KITTI images are skipped without them).

## Reproducing the results

### A. All tables and figures from the included run files (CPU only, minutes)

Run from the repository root. Each command rewrites its table in `results/final/tables/`; `git diff` shows any
difference from the published numbers.

```bash
python scripts/exp_main.py --variant first_w30_o15         # Table II "Ours" rows: VGGT-Long back end, C1, C4, nested choice, true scale
python scripts/exp_main.py --variant first_w60_o30         # Tables IV and V, window 60/30
python scripts/exp_main.py --variant first_w75_o30         # Tables IV and V, window 75/30
python scripts/score_upstream.py --w 30 --o 15             # Table II "Upstream" rows: VGGT-Long's own code, plain and patched
python scripts/stats.py results/final/tables/upstream_w30_o15.csv results/final/tables/first_w30_o15.csv   # Wilcoxon p, bootstrap interval
python scripts/rel_errors.py                               # KITTI t_rel and r_rel
python scripts/exp_oracle.py --variant first_w30_o15       # Table III: one seam component replaced by its true value (also w60_o30, w75_o30)
python scripts/exp_weights.py --variant first_w30_o15      # Table I: six edge weightings, with measured, corrected and true seam scale
python scripts/exp_profile.py --variant first_w30_o15      # Fig. 2a and seam bias, drift without loops (also w60_o30, w75_o30)
python scripts/exp_profile.py --variant middle_w30_o15     # reference frame in the middle of the window (bias and ATE)
python scripts/sim_real_drives.py --variant first_w30_o15  # Section V simulation: variance weights against a bias
python scripts/fig_report.py                               # Figs. 1 and 2
python scripts/fig_ate.py results/final/tables/first_w30_o15.csv results/final/tables/first_w60_o30.csv results/final/tables/first_w75_o30.csv   # Fig. 3
python scripts/fig_traj.py --variant first_w30_o15         # Fig. 4
python scripts/fig_drift.py --variant first_w30_o15        # Fig. 5
python scripts/make_summary.py                             # results/final/tables/SUMMARY.md
```
Every correction is fitted leave one drive out: the coefficients applied to a drive never see that drive.

The pixel calibration, edge calibration and false-loop numbers (Section IV, Fig. 6) are in `results/final30/`
(`summary.md`, `stress/*.md`). From the edges in `results/final30/<seq>/` they are recomputed with
```bash
python -m mr_cpu.pipeline --config configs/kitti_final30.json --steps fit tune solve report
python -m mr_cpu.stress --config configs/kitti_final30.json --out results/final30/stress
python -m mr_cpu.stress --config configs/kitti_final30.json --dcs-sweep wide --out results/final30/stress
python -m mr_cpu.stress --config configs/kitti_final30.json --dcs-sweep fine --phis 0.0562,0.1,0.178 --out results/final30/stress
```
The pixel calibration itself needs the LiDAR scans and the raw VGGT depth maps (step B).

### B. Regenerating the run files (GPU)

We used one RTX A4000 (16 GB) under Linux with a CUDA 12 driver. The GPU environment is pinned in `pixi.toml` and
`pixi.lock`.
```bash
pixi install
git clone https://github.com/DengKaiCQ/VGGT-Long.git external/VGGT-Long
git -C external/VGGT-Long checkout c160869d1d99c96bb227f414afb3bc68c29c9a76
mkdir -p external/VGGT-Long/weights && cd external/VGGT-Long/weights
wget https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt                          # 5 GB
wget https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt
wget https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
cd ../../..
```
Per drive SS and window setting (writes `results/final/runs/first_w<W>_o<O>/SS/`, about 2 s per 30-frame window):
```bash
pixi run python scripts/gpu_run.py --seq SS --ref first --window 30 --overlap 15 --out results/final/runs/first_w30_o15/SS
```
Use `--window 60 --overlap 30` and `--window 75 --overlap 30` for the larger settings and `--ref middle` for the
reference-frame test. `scripts/run_queue.sh` runs a list of drives one after another on a free GPU.

The pixel and edge calibration at 30/15 on 00, 02, 05, 07 (`results/final30/`) is produced by
`scripts/run_final30.sh` (VGGT inference, seam extraction, LiDAR audit of every LiDAR pixel, then the CPU steps of
part A).

### C. VGGT-Long's own code with the calibrated seam scale

```bash
python scripts/fit_upstream_coeffs.py --variant first_w30_o15   # C4 coefficients per drive, leave one drive out
python scripts/make_upstream_calib.py                           # writes external/VGGT-Long/vggt_long_calib.py (the patch)
W=30 O=15 V=first_w30_o15 bash scripts/run_upstream_queue.sh 0 "plain:00 C4:00 plain:01 C4:01 ..."   # GPU 0, all eleven drives
python scripts/check_patch.py --variant first_w30_o15 --seq 07 --log results/final/runs/upstream/C4_w30_o15/07/run.log.gz
```
The coefficients we used are included (`results/final/runs/upstream/coeffs_first_w30_o15.json`); `check_patch.py`
confirms from a run log that the patched VGGT-Long applies exactly the corrections of our pipeline.
The patch reads the coefficients from the file named in the environment variable `SEAM_CALIB`; without it VGGT-Long
runs unchanged. The trajectories land in `results/final/runs/upstream/{plain,C4}_w30_o15/SS/` and are scored by
`scripts/score_upstream.py` (part A). The plain runs reproduce the VGGT-Long paper's chunk-30 KITTI result
(44.70 m against 44.713 m).

## Main results (ATE in metres, window 30/15, loops on)

| Drive | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VGGT-Long | 9.07 | 96.33 | 99.65 | 19.53 | 11.22 | 10.24 | 10.15 | 3.98 | 140.03 | 50.64 | 40.86 | 44.70 |
| + calibrated seam scale | 10.43 | 77.16 | 47.62 | 18.04 | 5.65 | 7.19 | 5.81 | 4.40 | 59.82 | 50.49 | 22.37 | **28.09** |

At windows 60/30 and 75/30 the mean changes by −6.2% and −2.5% (not significant); see the report.

## Slides

`slides/slides.pdf` is the presentation. `slides/index.html` is the same deck as an interactive page (open it in
Chrome or Edge; slide 12 is a 3D view of drive 08 that can be rotated). `python slides/make_standalone.py` packs it
into one HTML file and `python slides/export_pdf.py` regenerates the PDF.
