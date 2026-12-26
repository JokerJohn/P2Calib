"""Closed-form multi-view extrinsic solve (SVD / Kabsch) and extrinsic writers."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import yaml

from .models import CalibrationResult, CalibrationSample, CameraIntrinsics
from .models import STATUS_READY


def validate_samples_for_optimization(samples: Sequence[CalibrationSample]) -> List[str]:
    errors: List[str] = []
    if len(samples) < 2:
        return [f"Select at least 2 ready samples. Current ready sample count: {len(samples)}."]
    for sample in samples:
        ann = sample.annotation
        if not sample.valid:
            errors.append(f"{sample.sample_id}: invalid sample ({sample.validation_message}).")
        if not ann.included:
            errors.append(f"{sample.sample_id}: sample is excluded.")
        if ann.status != STATUS_READY:
            errors.append(f"{sample.sample_id}: sample status is {ann.status}; mark it Ready before optimization.")
        if len(ann.image_centers_cam) != 4:
            errors.append(f"{sample.sample_id}: expected 4 image hole centers, got {len(ann.image_centers_cam)}.")
        if len(ann.lidar_centers) != 4:
            errors.append(f"{sample.sample_id}: expected 4 LiDAR hole centers, got {len(ann.lidar_centers)}.")
    return errors


HOLE_CENTER_COLUMNS = ("sample_id", "hole", "lidar_x", "lidar_y", "lidar_z", "cam_x", "cam_y", "cam_z")


def hole_center_table(samples: Sequence[CalibrationSample]) -> str:
    """CSV table of the matched hole centers (metres), one row per hole.

    LiDAR centers are in the LiDAR frame and camera centers in the camera
    frame; row ``hole`` of a sample pairs the two centers used by the solver."""
    rows = [",".join(HOLE_CENTER_COLUMNS)]
    for sample in samples:
        ann = sample.annotation
        for hole, (lid, cam) in enumerate(zip(ann.lidar_centers, ann.image_centers_cam)):
            values = [repr(float(v)) for v in (*lid, *cam)]
            rows.append(",".join([str(sample.sample_id), str(hole), *values]))
    return "\n".join(rows) + "\n"


def solve_rigid_transform(lidar_points: np.ndarray, camera_points: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    if lidar_points.shape != camera_points.shape or lidar_points.ndim != 2 or lidar_points.shape[1] != 3:
        raise ValueError("LiDAR and camera point arrays must both have shape Nx3.")
    if len(lidar_points) < 3:
        raise ValueError("At least 3 point correspondences are required.")

    mu_l = lidar_points.mean(axis=0)
    mu_c = camera_points.mean(axis=0)
    l_centered = lidar_points - mu_l
    c_centered = camera_points - mu_c
    sigma = l_centered.T @ c_centered
    u, _, vt = np.linalg.svd(sigma)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1.0
        rotation = vt.T @ u.T
    translation = mu_c - rotation @ mu_l
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    residual_vectors = (rotation @ lidar_points.T).T + translation - camera_points
    residuals = np.linalg.norm(residual_vectors, axis=1)
    rmse = float(np.sqrt(np.mean(residuals**2)))
    return transform, rmse, residuals


def consistent_hole_orders(lidar_sets: Sequence[np.ndarray], camera_sets: Sequence[np.ndarray]) -> List[List[int]]:
    """Resolve the four-hole correspondence ambiguity across samples.

    The hole rectangle is symmetric under a 180-degree rotation, so a single
    frame cannot tell which LiDAR hole matches which camera hole. This picks,
    per sample, the cyclic / reversed order of its four LiDAR centers that best
    agrees with one shared extrinsic (fixed-point iteration seeded from all
    eight global orders, best basin kept). Returns one index list per sample;
    ``lidar_sets[k][order]`` is the re-ordered set."""
    lids = [np.asarray(L, dtype=float).reshape(4, 3) for L in lidar_sets]
    cams = [np.asarray(C, dtype=float).reshape(4, 3) for C in camera_sets]
    if len(lids) < 2:
        return [list(range(4)) for _ in lids]
    orders = []
    idx = list(range(4))
    for rev in (False, True):
        base = idx[::-1] if rev else idx
        for shift in range(4):
            orders.append(base[shift:] + base[:shift])
    cam_all = np.vstack(cams)

    def _converge(init):
        state = [list(init) for _ in lids]
        for _ in range(4):
            lid_all = np.vstack([L[o] for L, o in zip(lids, state)])
            transform, _, _ = solve_rigid_transform(lid_all, cam_all)
            rot, tr = transform[:3, :3], transform[:3, 3]
            new = []
            for L, C in zip(lids, cams):
                costs = [float(np.mean(np.linalg.norm((rot @ L[o].T).T + tr - C, axis=1)))
                         for o in orders]
                new.append(orders[int(np.argmin(costs))])
            if new == state:
                break
            state = new
        lid_all = np.vstack([L[o] for L, o in zip(lids, state)])
        _, rmse, _ = solve_rigid_transform(lid_all, cam_all)
        return float(rmse), state

    # The fixed-point iteration has one basin per global symmetry mode (a
    # consistently flipped assignment is also self-consistent, just worse).
    best_rmse, current = None, [list(range(4)) for _ in lids]
    for seed in orders:
        rmse, state = _converge(seed)
        if best_rmse is None or rmse < best_rmse:
            best_rmse, current = rmse, state
    return current


def optimize_samples(samples: Sequence[CalibrationSample]) -> CalibrationResult:
    errors = validate_samples_for_optimization(samples)
    if errors:
        raise ValueError("\n".join(errors))
    lidar = []
    camera = []
    sample_ids = []
    for sample in samples:
        lidar.extend(sample.annotation.lidar_centers)
        camera.extend(sample.annotation.image_centers_cam)
        sample_ids.append(sample.sample_id)
    transform, rmse, residuals = solve_rigid_transform(
        np.asarray(lidar, dtype=float), np.asarray(camera, dtype=float)
    )
    return CalibrationResult(
        transform=transform.tolist(),
        rmse_m=rmse,
        residuals_m=[float(x) for x in residuals],
        sample_ids=sample_ids,
    )


def write_fastlivo2_extrinsic(path: Path, result: CalibrationResult, camera: CameraIntrinsics) -> None:
    """Camera block for a FAST-LIVO2 configuration file (YAML).

    The key names follow the camera configuration read by FAST-LIVO2;
    ``Rcl`` (row-major) and ``Pcl`` map LiDAR coordinates into the camera frame."""
    transform = np.asarray(result.transform, dtype=float)
    block = {
        "cam_model": "Pinhole",
        "scale": 1.0,
        "cam_fx": float(camera.fx),
        "cam_fy": float(camera.fy),
        "cam_cx": float(camera.cx),
        "cam_cy": float(camera.cy),
        "cam_d0": float(camera.k1),
        "cam_d1": float(camera.k2),
        "cam_d2": float(camera.p1),
        "cam_d3": float(camera.p2),
        "Rcl": [round(float(v), 9) + 0.0 for v in transform[:3, :3].reshape(-1)],
        "Pcl": [round(float(v), 9) + 0.0 for v in transform[:3, 3]],
    }
    header = f"# P2Calib extrinsic for FAST-LIVO2 (center RMSE {result.rmse_m * 1000.0:.2f} mm)\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(block, sort_keys=False, default_flow_style=None)
    path.write_text(header + body, encoding="utf-8")


def write_yaml_extrinsic(path: Path, result: CalibrationResult, camera: CameraIntrinsics) -> None:
    transform = np.asarray(result.transform, dtype=float)
    data = {
        "T_cam_lidar": transform.tolist(),
        "Rcl": transform[:3, :3].reshape(-1).tolist(),
        "Pcl": transform[:3, 3].tolist(),
        "rmse_m": result.rmse_m,
        "sample_ids": result.sample_ids,
        "camera_intrinsics": camera.to_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
