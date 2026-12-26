# Reproducing the Results of the Paper

All commands are run from the repository root. Set one thread per process, since the plane RANSAC of Open3D is reproducible only on a single thread:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## 1. Paper and Code

The LiDAR detector is in [`p2calib/feature_detector.py`](../p2calib/feature_detector.py) and the registration in [`p2calib/solver.py`](../p2calib/solver.py).

| Paper | Function | Parameters |
| ----- | -------- | ---------- |
| Board plane and raster centers, Sec. III-A | `detect_lidar_features`, `_detect_circles_from_plane` | plane threshold 12 mm |
| Radius prior, Sec. IV-B, (5)–(7) | `_refine_fs_holes` | annulus 30 mm inside and 40 mm outside the effective radius; intensity threshold 30; 24 sectors, at least 10 occupied, longest empty run at most 6; Huber threshold 12 mm; bias in [0, 30] mm; 5 × 3 iterations |
| Layout prior, Sec. IV-C, (8)–(10) | `_fit_rectangle_template` | 24 assignments; acceptance threshold 35 mm; 50 mm screening of the raster candidates |
| Camera hole centers, (1) | `detect_image_features` | ArUco `DICT_6X6_250`, PnP |
| Closed-form registration, (3) | `solve_rigid_transform`, `optimize_samples` | SVD |
| Simulated boards, Sec. VII-A | [`p2calib/simulator.py`](../p2calib/simulator.py) | SF 0.35° and σ = 13.9 mm; AC 5 mm and σ = 12 mm; 60 frames each |

Implementation details:

- The intensity threshold is applied up to 5 mm outside the CAD radius.
- The bias is initialized from the median raster radius, and one Gauss-Newton step is limited to 50 mm.
- For a cloud without an intensity field, each sector uses the median of its three innermost points and the detector reports a warning.
- A hole that fails the coverage test retains its raster center, and the layout projection is then skipped.

- The detector sets the seed of the plane RANSAC internally (`o3d.utility.random.seed(7)` in `detect_lidar_features`), so its output is deterministic. The repetitions of `--seeds`, which give the detection counts of the paper, therefore return identical detections; remove this line to study the variation of the RANSAC.

## 2. Simulation: Tables II–IV and Fig. 6

```bash
python scripts/run_synth_protocol.py --all-variants --out results/synth_protocol.json
python scripts/run_synth_protocol.py --noise-sweep --seeds 7 --out results/noise_sweep.json
```

Expected hole-center error [mm] and joint extrinsic error (three repetitions):

| Grid | Variant | Near | Mid | Far | Detected | Rot. [°] | Trans. [mm] | Joint [mm] | LOO [px] |
| ---- | ------- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SF | `baseline` (FAST-Calib) | 7.0 | 14.7 | – | 120/180 | 0.061 | 2.8 | 12.8 | 2.61 |
| SF | `rect_only` (w/o RP) | 5.1 | 5.4 | 10.4 | 177/180 | 0.031 | 4.7 | 8.6 | 1.09 |
| SF | `radius_only` (w/o LP) | 2.3 | 2.8 | 5.1 | 177/180 | 0.017 | 0.6 | 5.1 | 0.57 |
| SF | `full` | 2.0 | 2.1 | 3.9 | 177/180 | 0.017 | 0.6 | 4.6 | 0.40 |
| AC | `baseline` (FAST-Calib) | 7.0 | 6.8 | 7.4 | 180/180 | 0.018 | 3.0 | 6.9 | 1.51 |
| AC | `rect_only` (w/o RP) | 4.4 | 4.0 | 4.3 | 180/180 | 0.011 | 3.3 | 2.8 | 0.51 |
| AC | `radius_only` (w/o LP) | 2.1 | 1.8 | 1.9 | 180/180 | 0.005 | 0.3 | 2.2 | 0.29 |
| AC | `full` | 1.9 | 1.6 | 1.6 | 180/180 | 0.005 | 0.3 | 2.0 | 0.23 |

`radius_tol`, `radius_tol30` and `radius_tol60` are the rows τ = 10, 30 and 60 mm of Table IV. `--grids single` or `--grids accum` runs one grid.

## 3. Real Data: Tables IV and VI

```bash
python scripts/run_real_protocol.py <dataset> --out results/real.json
```

The script runs every variant with five repetitions and evaluates the scenes that all variants detect. The centers are matched in the geometric order of the detector. `scripts/run_detection.py --solve` and the interactive tool additionally resolve the 180° symmetry of the hole rectangle across scenes (`consistent_hole_orders`), which can lower the residual of a variant with wrong centers. It applies to any dataset in the layout of the [tutorial](./TUTORIAL.md). Expected values on FS-B and FS-C:

| Variant | FS-B detected | Joint [mm] | LOO [px] | FS-C detected | Joint [mm] | LOO [px] |
| ------- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` (FAST-Calib) | 85/90 | 217.68 | 67.50 | 65/100 | 191.50 | 43.34 |
| `rect_only` (w/o RP) | 80/90 | 22.23 | 2.87 | 60/100 | 35.92 | 9.67 |
| `radius_only` (w/o LP) | 90/90 | 24.02 | 3.35 | 85/100 | 36.82 | 10.61 |
| `full` | 80/90 | 22.28 | 2.82 | 60/100 | 35.13 | 9.91 |

The FS-B and FS-C datasets are not part of this repository yet. velo2cam and Dom2019 were run from their original repositories, [velo2cam_calibration](https://github.com/beltransen/velo2cam_calibration) and [multi_sensor_calibration](https://github.com/tudelft-iv/multi_sensor_calibration).

## 4. Test

```bash
python tests/test_smoke.py
```
