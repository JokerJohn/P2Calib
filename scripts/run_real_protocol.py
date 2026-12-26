#!/usr/bin/env python3
"""Evaluate the P2Calib variants on a real multi-scene dataset (Tables IV and VI of the paper).

Every variant is run on every scene for several repetitions (identical, since the
detector fixes the seed of its plane RANSAC). The scenes that all variants detect form the common set, on which two paired errors
are reported per variant:

  joint   RMSE [mm] of one rigid transform fitted to the centers of all common scenes
  LOO     leave-one-scene-out reprojection error [px]: the extrinsic is fitted on the
          remaining scenes and projects the LiDAR centers of the held-out scene,
          compared with the hole centers observed in the image

No ground-truth extrinsic is needed. The dataset layout and the ROI priority are
those of scripts/run_detection.py. Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1:
the plane RANSAC of Open3D is reproducible only on one thread.

Usage:
  python scripts/run_real_protocol.py <dataset> --out results/real.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

from p2calib.feature_detector import detect_image_features, detect_lidar_features  # noqa: E402
from p2calib.solver import solve_rigid_transform  # noqa: E402
from run_detection import load_dataset  # noqa: E402
from run_synth_protocol import TOLERANCE_VARIANTS, VARIANTS, make_settings, seed_all  # noqa: E402


def loo_errors(lidar, image_dets, camera):
    """Mean reprojection error [px] of every held-out scene."""
    dist = np.array([camera.k1, camera.k2, camera.p1, camera.p2, camera.k3], dtype=float)
    out = {}
    for held in lidar:
        train = [s for s in lidar if s != held]
        t, _, _ = solve_rigid_transform(np.vstack([lidar[s] for s in train]),
                                        np.vstack([image_dets[s].centers_cam for s in train]))
        uv, _ = cv2.projectPoints(lidar[held].reshape(-1, 1, 3), cv2.Rodrigues(t[:3, :3])[0], t[:3, 3],
                                  camera.camera_matrix(), dist)
        out[held] = float(np.linalg.norm(uv.reshape(-1, 2) - np.asarray(image_dets[held].centers_uv),
                                         axis=1).mean())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', type=Path)
    ap.add_argument('--project', type=Path, default=None, help='GUI project file with the operator ROIs')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--out', type=Path, default=Path('results/real_protocol.json'))
    args = ap.parse_args()

    project, _ = load_dataset(args.dataset, args.project)
    variants = dict(VARIANTS, **TOLERANCE_VARIANTS)
    image_dets = {}
    for s in project.samples:
        det = detect_image_features(s.image_path, project.camera, project.board,
                                    s.annotation.image_roi_quad,
                                    make_settings(min_aruco_markers=int(project.board.min_detected_markers)))
        if det.ok:
            image_dets[s.sample_id] = det
        else:
            print(f'{s.sample_id}: no board in the image, scene dropped ({det.message})')
    samples = [s for s in project.samples if s.sample_id in image_dets]

    runs = {v: [] for v in variants}
    for v, cfg in variants.items():
        for seed in args.seeds:
            found = {}
            for s in samples:
                seed_all(seed)
                det = detect_lidar_features(s.cloud_path, project.board, s.annotation.lidar_roi, make_settings(**cfg))
                if det.ok:
                    found[s.sample_id] = np.asarray(det.centers_lidar, dtype=float)
            runs[v].append(found)
    common = [s.sample_id for s in samples if all(s.sample_id in f for v in variants for f in runs[v])]
    if len(common) < 3:
        raise SystemExit(f'only {len(common)} common scenes; at least 3 are needed')

    total = len(samples) * len(args.seeds)
    report = {'dataset': args.dataset.name, 'scenes': len(samples), 'seeds': args.seeds,
              'common_scenes': common, 'variants': {}}
    print(f'{len(samples)} scenes, {len(common)} common\nvariant        detected  joint [mm]  LOO [px]')
    for v in variants:
        joint, loo = [], []
        for found in runs[v]:
            lidar = {k: found[k] for k in common}
            _, rmse, _ = solve_rigid_transform(np.vstack([lidar[k] for k in common]),
                                               np.vstack([image_dets[k].centers_cam for k in common]))
            joint.append(rmse * 1000)
            loo += loo_errors(lidar, image_dets, project.camera).values()
        n = sum(len(f) for f in runs[v])
        report['variants'][v] = {'detected': [n, total], 'joint_rmse_mm': float(np.mean(joint)),
                                 'loo_px': float(np.mean(loo))}
        print(f'{v:13s} {n:4d}/{total:<4d} {np.mean(joint):10.2f} {np.mean(loo):9.2f}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print('saved', args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
