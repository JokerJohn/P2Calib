"""Projection of LiDAR points and hole centers into the image for review."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import open3d as o3d

from .models import CalibrationSample, CameraIntrinsics


def _cv_point(point) -> Tuple[int, int]:
    values = np.asarray(point, dtype=float).reshape(-1)
    return int(round(float(values[0]))), int(round(float(values[1])))


def project_points(points_lidar: np.ndarray, transform: np.ndarray, camera: CameraIntrinsics) -> Tuple[np.ndarray, np.ndarray]:
    points_h = np.column_stack((points_lidar, np.ones(len(points_lidar), dtype=float)))
    points_cam = (transform @ points_h.T).T[:, :3]
    mask = points_cam[:, 2] > 1e-6
    valid_cam = points_cam[mask]
    full_uv = np.full((len(points_lidar), 2), np.nan, dtype=float)
    if len(valid_cam) == 0:
        return full_uv, points_cam
    uv, _ = cv2.projectPoints(
        valid_cam.reshape(-1, 1, 3),
        np.zeros((3, 1), dtype=float),
        np.zeros((3, 1), dtype=float),
        camera.camera_matrix(),
        camera.dist_coeffs(),
    )
    full_uv[mask] = uv.reshape(-1, 2)
    return full_uv, points_cam


def fit_board_plane(points: Sequence[Sequence[float]]) -> Optional[Tuple[np.ndarray, float]]:
    """Least-squares plane n.p = rho through 3D points (SVD); None if degenerate."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
        return None
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 3:
        return None
    centroid = np.mean(pts, axis=0)
    _, _, vh = np.linalg.svd(pts - centroid, full_matrices=False)
    normal = vh[-1] / max(float(np.linalg.norm(vh[-1])), 1e-12)
    return normal, float(np.dot(normal, centroid))


def render_projection_diagnostics(
    image_path: Path,
    cloud_path: Path,
    transform: np.ndarray,
    camera: CameraIntrinsics,
    max_points: int = 120000,
    roi: Optional[Dict[str, float]] = None,
    plane_filter: Optional[Tuple[np.ndarray, float, float]] = None,
) -> Tuple[np.ndarray, o3d.geometry.PointCloud, int]:
    """plane_filter=(normal, rho, tol_m): keep only points within tol_m of the
    plane n.p=rho. Removes background seen THROUGH the holes, whose parallax
    (LiDAR and camera view the hole from different origins) displaces them by
    tens of pixels in the overlay and fakes misalignment even under a perfect
    extrinsic. None = unchanged behaviour."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    pcd = o3d.io.read_point_cloud(str(cloud_path))
    points = np.asarray(pcd.points, dtype=float)
    if len(points) == 0:
        raise ValueError(f"PCD is empty: {cloud_path}")
    if roi:
        mask = np.ones(len(points), dtype=bool)
        for axis, idx in (("x", 0), ("y", 1), ("z", 2)):
            if f"{axis}_min" in roi:
                mask &= points[:, idx] >= float(roi[f"{axis}_min"])
            if f"{axis}_max" in roi:
                mask &= points[:, idx] <= float(roi[f"{axis}_max"])
        points = points[mask]
        if len(points) == 0:
            raise ValueError("No points inside the selected LiDAR ROI.")
    if plane_filter is not None:
        normal, rho, tol = plane_filter
        distances = np.abs(points @ np.asarray(normal, dtype=float).reshape(3) - float(rho))
        keep = distances <= float(tol)
        if np.any(keep):
            points = points[keep]
    if len(points) > max_points:
        step = int(np.ceil(len(points) / max_points))
        points = points[::step]

    uv, points_cam = project_points(points, transform, camera)
    h, w = image.shape[:2]
    valid = (
        np.isfinite(uv[:, 0])
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < w)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < h)
        & (points_cam[:, 2] > 0)
    )
    overlay = image.copy()
    if np.any(valid):
        depths = points_cam[valid, 2]
        norm = (depths - depths.min()) / max(float(depths.max() - depths.min()), 1e-9)
        colors = cv2.applyColorMap(np.uint8((1.0 - norm) * 255.0), cv2.COLORMAP_TURBO).reshape(-1, 3)
        for (u, v), color in zip(uv[valid], colors):
            cv2.circle(overlay, (int(round(u)), int(round(v))), 1, tuple(int(c) for c in color), -1)

    colored = o3d.geometry.PointCloud()
    if np.any(valid):
        image_colors = []
        transformed_points = points_cam[valid]
        for u, v in uv[valid]:
            bgr = image[int(np.clip(round(v), 0, h - 1)), int(np.clip(round(u), 0, w - 1))]
            image_colors.append([float(bgr[2]) / 255.0, float(bgr[1]) / 255.0, float(bgr[0]) / 255.0])
        colored.points = o3d.utility.Vector3dVector(transformed_points)
        colored.colors = o3d.utility.Vector3dVector(np.asarray(image_colors, dtype=float))
    return overlay, colored, int(np.count_nonzero(valid))


def render_projection(
    image_path: Path,
    cloud_path: Path,
    transform: np.ndarray,
    camera: CameraIntrinsics,
    max_points: int = 120000,
) -> Tuple[np.ndarray, o3d.geometry.PointCloud]:
    overlay, colored, _ = render_projection_diagnostics(image_path, cloud_path, transform, camera, max_points)
    return overlay, colored


def image_center_uv(points_cam: List[List[float]], camera: CameraIntrinsics) -> np.ndarray:
    if not points_cam:
        return np.empty((0, 2), dtype=float)
    uv, _ = cv2.projectPoints(
        np.asarray(points_cam, dtype=float).reshape(-1, 1, 3),
        np.zeros((3, 1), dtype=float),
        np.zeros((3, 1), dtype=float),
        camera.camera_matrix(),
        camera.dist_coeffs(),
    )
    return uv.reshape(-1, 2)


def center_reprojection_errors_px(sample: CalibrationSample, transform: np.ndarray, camera: CameraIntrinsics) -> List[float]:
    ann = sample.annotation
    if len(ann.lidar_centers) != 4 or len(ann.image_centers_cam) != 4:
        return []
    projected_lidar, _ = project_points(np.asarray(ann.lidar_centers, dtype=float), transform, camera)
    target_uv = np.asarray(ann.image_centers_uv, dtype=float)
    if target_uv.shape != (4, 2):
        target_uv = image_center_uv(ann.image_centers_cam, camera)
    return np.linalg.norm(projected_lidar - target_uv, axis=1).tolist()


def _draw_roi(image: np.ndarray, quad: Optional[Sequence[Sequence[float]]]) -> None:
    if not quad:
        return
    pts = np.asarray(quad, dtype=np.int32).reshape(-1, 2)
    if pts.shape != (4, 2):
        return
    h, w = image.shape[:2]
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, pts, 255)
    shaded = cv2.addWeighted(image, 0.35, np.zeros_like(image), 0.65, 0)
    image[mask == 0] = shaded[mask == 0]
    cv2.polylines(image, [pts], True, (0, 220, 255), 3, cv2.LINE_AA)
    for idx, point in enumerate(pts, start=1):
        cv2.circle(image, _cv_point(point), 5, (0, 220, 255), -1, cv2.LINE_AA)
        cv2.putText(
            image,
            str(idx),
            (int(point[0]) + 6, int(point[1]) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )


def _draw_markers(image: np.ndarray, markers: Sequence[dict]) -> None:
    for marker in markers:
        pts = np.asarray(marker.get("corners", []), dtype=np.int32).reshape(-1, 2)
        if pts.shape != (4, 2):
            continue
        cv2.polylines(image, [pts], True, (0, 255, 0), 3, cv2.LINE_AA)
        center = np.mean(pts, axis=0).astype(int)
        cv2.putText(
            image,
            f"ID {marker.get('id', '?')}",
            (int(center[0]) - 24, int(center[1]) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        for corner_idx, point in enumerate(pts, start=1):
            cv2.circle(image, _cv_point(point), 4, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(
                image,
                str(corner_idx),
                (int(point[0]) + 4, int(point[1]) + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )


def _draw_hole_circles(image: np.ndarray, circles: Sequence[dict]) -> None:
    # The physical hole is circular on the board plane, but its image outline is
    # a perspective conic and usually appears elliptical when the board is
    # tilted. Use the stored projected contour when available, with a circle as
    # a backward-compatible fallback for older project files.
    for idx, circle in enumerate(circles, start=1):
        try:
            center = (int(round(float(circle["u"]))), int(round(float(circle["v"]))))
            radius = int(round(float(circle["radius_px"])))
        except Exception:
            continue
        contour = np.asarray(circle.get("contour_uv", []), dtype=float)
        if contour.ndim == 2 and contour.shape[1] == 2 and len(contour) >= 5:
            pts = np.round(contour).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(image, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)
            label_y = int(np.max(contour[:, 1])) + 16
        else:
            cv2.circle(image, center, max(radius, 3), (0, 255, 0), 2, cv2.LINE_AA)
            label_y = center[1] + max(radius, 3) + 16
        measured = np.asarray(circle.get("measured_contour_uv", []), dtype=float)
        if _measured_hole_contour_is_consistent(circle, contour, measured):
            measured_pts = np.round(measured).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(image, [measured_pts], True, (0, 170, 255), 1, cv2.LINE_AA)
            fit_error = circle.get("fit_error_px")
            if isinstance(fit_error, (int, float)) and np.isfinite(float(fit_error)):
                cv2.putText(
                    image,
                    f"{float(fit_error):.1f}px",
                    (center[0] + 10, label_y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    (0, 170, 255),
                    1,
                    cv2.LINE_AA,
                )
        cv2.putText(
            image,
            f"C{idx}",
            (center[0] - 12, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )


def _measured_hole_contour_is_consistent(circle: dict, expected: np.ndarray, measured: np.ndarray) -> bool:
    if circle.get("status") not in (None, "OK"):
        return False
    if measured.ndim != 2 or measured.shape[1] != 2 or len(measured) < 5:
        return False
    if expected.ndim != 2 or expected.shape[1] != 2 or len(expected) < 5:
        return True
    center = np.asarray([float(circle.get("u", 0.0)), float(circle.get("v", 0.0))], dtype=float)
    measured_center = np.asarray(
        [float(circle.get("measured_u", np.mean(measured[:, 0]))), float(circle.get("measured_v", np.mean(measured[:, 1])))],
        dtype=float,
    )
    radius = max(float(circle.get("radius_px", 1.0)), 1.0)
    if float(np.linalg.norm(measured_center - center)) > max(4.0, radius * 0.25):
        return False
    expected_span = np.maximum(expected.max(axis=0) - expected.min(axis=0), 1.0)
    measured_span = np.maximum(measured.max(axis=0) - measured.min(axis=0), 1.0)
    span_error = float(np.max(np.abs(measured_span - expected_span) / expected_span))
    return span_error <= 0.30


def draw_image_features(image_path: Path, sample: CalibrationSample, camera: CameraIntrinsics) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    ann = sample.annotation
    _draw_roi(image, ann.image_roi_quad)
    _draw_markers(image, ann.aruco_markers)
    _draw_hole_circles(image, ann.image_hole_circles)
    uv = np.asarray(ann.image_centers_uv, dtype=float)
    if uv.shape != (4, 2) and len(ann.image_centers_cam) == 4:
        uv = image_center_uv(ann.image_centers_cam, camera)
    # Center dots only - the 1..4 index labels added clutter without carrying
    # information (ordering is fixed by the sorted pattern).
    for pt in uv:
        if not np.all(np.isfinite(pt)):
            continue
        cv2.circle(image, (int(round(pt[0])), int(round(pt[1]))), 6, (255, 0, 255), -1)
    return image
