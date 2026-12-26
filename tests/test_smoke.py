"""Smoke test: one simulated board through the full four-hole pipeline.

Runs with pytest (``python -m pytest tests``) or directly
(``python tests/test_smoke.py``).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from p2calib import simulator as sim  # noqa: E402
from p2calib.dataset_loader import scan_dataset  # noqa: E402
from p2calib.feature_detector import FeatureDetectionSettings, detect_sample_features  # noqa: E402
from p2calib.solver import solve_rigid_transform  # noqa: E402

TOL_M = 0.005


def _matched_errors(detected, truth):
    detected = np.asarray(detected, dtype=float)
    truth = np.asarray(truth, dtype=float)
    assert detected.shape == (4, 3), detected.shape
    errors, used = [], set()
    for t in truth:
        dist = np.linalg.norm(detected - t, axis=1)
        idx = next(int(i) for i in np.argsort(dist) if int(i) not in used)
        used.add(idx)
        errors.append(float(dist[idx]))
    return np.asarray(errors)


def test_full_pipeline_on_synthetic_board():
    frame = sim.make_frame("accum", 2.5, "center", 0, wall=True)
    with tempfile.TemporaryDirectory(prefix="p2calib_smoke_") as tmp:
        root = Path(tmp)
        sim.write_dataset_config(root)
        sim.write_sample(root, "board", frame)
        project = scan_dataset(root)
        assert not project.warnings, project.warnings
        sample = project.samples[0]
        assert sample.valid, sample.validation_message
        settings = FeatureDetectionSettings(lidar_type="fs", use_circle_prior=True, use_rect_template=True)
        image_det, lidar_det = detect_sample_features(
            sample.image_path, sample.cloud_path, project.camera, project.board,
            sample.annotation.lidar_roi, None, settings,
        )
    assert image_det.ok, image_det.message
    assert lidar_det.ok, lidar_det.message
    lidar_err = _matched_errors(lidar_det.centers_lidar, frame["gt"])
    camera_err = _matched_errors(image_det.centers_cam, sim.cam_centers(frame["gt"]))
    print("LiDAR center errors [mm]:", np.round(lidar_err * 1000, 2))
    print("camera center errors [mm]:", np.round(camera_err * 1000, 2))
    assert np.all(lidar_err < TOL_M), lidar_err
    assert np.all(camera_err < TOL_M), camera_err
    # the four correspondences of this sample give a consistent rigid transform
    _, rmse, _ = solve_rigid_transform(np.asarray(lidar_det.centers_lidar), np.asarray(image_det.centers_cam))
    assert rmse < TOL_M, rmse


def test_gui_module_imports():
    try:
        import PySide6  # noqa: F401
    except ImportError:
        return
    import p2calib.app  # noqa: F401


if __name__ == "__main__":
    test_full_pipeline_on_synthetic_board()
    test_gui_module_imports()
    print("smoke test passed")
