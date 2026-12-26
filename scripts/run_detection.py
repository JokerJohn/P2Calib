#!/usr/bin/env python3
"""Headless four-hole detection on a dataset folder, optionally followed by the
multi-view extrinsic solve.

Dataset layout:
  <dataset>/camera_intrinsics.yaml
  <dataset>/board_config.yaml
  <dataset>/samples/<id>/{image.png, cloud.pcd, meta.json}

LiDAR ROI per sample, in priority order: the operator ROI saved by the GUI in
the dataset's project file (.p2calib_project.json, or the legacy
.fastcalib_gui_project.json), the meta.json "lidar_roi", the board_config ROI.
The image ROI quadrilateral is taken from the project file when present.

Variants (LiDAR side): baseline (raster pipeline, no prior), radius_only,
rect_only, full (radius + layout prior, the default).

Usage:
  python scripts/run_detection.py data/synthetic_demo --solve
  python scripts/run_detection.py <dataset> --variant baseline --out results/baseline.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from p2calib.dataset_loader import load_project, scan_dataset  # noqa: E402
from p2calib.feature_detector import (  # noqa: E402
    FeatureDetectionSettings,
    detect_image_features,
    detect_lidar_features,
)
from p2calib.solver import consistent_hole_orders, solve_rigid_transform  # noqa: E402

VARIANTS = {
    'baseline':    dict(lidar_type='mid360', use_circle_prior=False, use_rect_template=False),
    'radius_only': dict(lidar_type='fs', use_circle_prior=True,  use_rect_template=False),
    'rect_only':   dict(lidar_type='fs', use_circle_prior=False, use_rect_template=True),
    'full':        dict(lidar_type='fs', use_circle_prior=True,  use_rect_template=True),
}
PROJECT_FILES = ('.p2calib_project.json', '.fastcalib_gui_project.json')


def load_dataset(root: Path, project_file: Path | None):
    if project_file is None:
        for name in PROJECT_FILES:
            if (root / name).exists():
                project_file = root / name
                break
    if project_file is not None:
        return load_project(project_file, dataset_root=root), project_file
    return scan_dataset(root), None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', type=Path)
    ap.add_argument('--project', type=Path, default=None, help='GUI project file with operator ROIs')
    ap.add_argument('--variant', choices=list(VARIANTS), default='full')
    ap.add_argument('--samples', nargs='+', default=None, help='subset of sample ids')
    ap.add_argument('--solve', action='store_true', help='joint extrinsic over the samples detected on both sides')
    ap.add_argument('--out', type=Path, default=None, help='write centers (and extrinsic) to this JSON file')
    args = ap.parse_args()

    project, project_file = load_dataset(args.dataset.expanduser().resolve(), args.project)
    for w in project.warnings:
        print('warning:', w)
    print(f'dataset {project.dataset_root} | ROIs from {project_file.name if project_file else "meta.json"} '
          f'| variant {args.variant}')
    settings = FeatureDetectionSettings(min_aruco_markers=int(project.board.min_detected_markers),
                                        **VARIANTS[args.variant])

    rows, lidar_sets, cam_sets, used = [], [], [], []
    for sample in project.samples:
        if args.samples and sample.sample_id not in args.samples:
            continue
        if not sample.valid:
            print(f'{sample.sample_id}: skipped ({sample.validation_message})')
            continue
        ann = sample.annotation
        img = detect_image_features(sample.image_path, project.camera, project.board,
                                    ann.image_roi_quad, settings)
        lid = detect_lidar_features(sample.cloud_path, project.board, ann.lidar_roi, settings)
        row = {'sample_id': sample.sample_id, 'image_ok': img.ok, 'lidar_ok': lid.ok,
               'image_message': img.message, 'lidar_message': lid.message,
               'camera_centers': img.centers_cam, 'lidar_centers': lid.centers_lidar,
               'lidar_roi': lid.active_roi}
        if lid.fs_diag is not None:
            row['rim_bias_mm'] = float(lid.fs_diag.get('delta_r_m', 0.0)) * 1000.0
            row['layout_applied'] = bool(lid.fs_diag.get('rect_applied', False))
        rows.append(row)
        print(f"{sample.sample_id}: image {'ok' if img.ok else 'FAILED'} | lidar {'ok' if lid.ok else 'FAILED'}"
              f" | {lid.message}")
        if img.ok and lid.ok:
            lidar_sets.append(np.asarray(lid.centers_lidar, dtype=float))
            cam_sets.append(np.asarray(img.centers_cam, dtype=float))
            used.append(sample.sample_id)

    out = {'dataset': str(project.dataset_root), 'variant': args.variant, 'samples': rows}
    if args.solve:
        if len(used) < 2:
            print(f'solve skipped: {len(used)} sample(s) detected on both sides, at least 2 needed')
        else:
            # Same as the GUI's Optimize: resolve the 180-degree symmetry of the
            # hole rectangle consistently across samples, then one SVD solve.
            orders = consistent_hole_orders(lidar_sets, cam_sets)
            lidar_all = np.vstack([L[o] for L, o in zip(lidar_sets, orders)])
            transform, rmse, residuals = solve_rigid_transform(lidar_all, np.vstack(cam_sets))
            np.set_printoptions(precision=6, suppress=True)
            print(f'\nT_cam_lidar over {len(used)} samples (joint RMSE {rmse * 1000:.2f} mm):\n{transform}')
            out['solve'] = {'sample_ids': used, 'T_cam_lidar': transform.tolist(), 'rmse_m': float(rmse),
                            'residuals_m': [float(r) for r in residuals]}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))
        print('saved', args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
