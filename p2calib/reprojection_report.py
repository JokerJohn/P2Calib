"""Per-sample reprojection metrics, review images and exported diagnostic tables."""

from __future__ import annotations

import csv
import html
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .models import CalibrationResult, CalibrationSample, CameraIntrinsics, DatasetProject
from .projection_renderer import draw_image_features, image_center_uv, project_points
from .solver import solve_rigid_transform


def _cv_point(point) -> Tuple[int, int]:
    values = np.asarray(point, dtype=float).reshape(-1)
    return int(round(float(values[0]))), int(round(float(values[1])))


def _finite(values: Sequence[float]) -> np.ndarray:
    return np.asarray([float(v) for v in values if np.isfinite(v)], dtype=float)


def error_stats(errors_px: Sequence[float]) -> Dict[str, float]:
    finite = _finite(errors_px)
    if len(finite) == 0:
        return {"mean_px": float("nan"), "rmse_px": float("nan"), "max_px": float("nan")}
    return {
        "mean_px": float(np.mean(finite)),
        "rmse_px": float(np.sqrt(np.mean(finite**2))),
        "max_px": float(np.max(finite)),
    }


def sample_reprojection_rows(
    sample: CalibrationSample,
    transform: np.ndarray,
    camera: CameraIntrinsics,
) -> List[Dict[str, object]]:
    # GUI overlays, correspondence tables, CSV export, and the report all call
    # this helper so each surface uses the same pixel-error definition.
    ann = sample.annotation
    lidar = np.asarray(ann.lidar_centers, dtype=float)
    if lidar.shape != (4, 3):
        return []
    image_uv = np.asarray(ann.image_centers_uv, dtype=float)
    if image_uv.shape != (4, 2):
        image_uv = image_center_uv(ann.image_centers_cam, camera)
    projected, _ = project_points(lidar, transform, camera)
    rows: List[Dict[str, object]] = []
    for idx in range(4):
        target = image_uv[idx] if idx < len(image_uv) else np.full(2, np.nan)
        reproj = projected[idx] if idx < len(projected) else np.full(2, np.nan)
        error = float(np.linalg.norm(reproj - target)) if np.all(np.isfinite([*target, *reproj])) else float("nan")
        rows.append(
            {
                "sample_id": sample.sample_id,
                "point_id": idx + 1,
                "image_u": float(target[0]),
                "image_v": float(target[1]),
                "projected_u": float(reproj[0]),
                "projected_v": float(reproj[1]),
                "pixel_error": error,
                "lidar_x": float(lidar[idx, 0]),
                "lidar_y": float(lidar[idx, 1]),
                "lidar_z": float(lidar[idx, 2]),
                "fit_error_m": _lidar_fit_error(ann.lidar_holes, idx, ann.residuals_m),
            }
        )
    return rows


def _lidar_fit_error(holes: Sequence[Dict[str, object]], idx: int, residuals_m: Sequence[float]) -> float:
    if idx < len(holes):
        try:
            return float(holes[idx].get("fit_error_m", float("nan")))
        except Exception:
            pass
    return float(residuals_m[idx]) if idx < len(residuals_m) else float("nan")


def sample_error_stats(sample: CalibrationSample, transform: np.ndarray, camera: CameraIntrinsics) -> Dict[str, float]:
    return error_stats([float(row["pixel_error"]) for row in sample_reprojection_rows(sample, transform, camera)])


def batch_error_stats(
    samples: Sequence[CalibrationSample],
    transform: np.ndarray,
    camera: CameraIntrinsics,
) -> Dict[str, float]:
    errors = [
        float(row["pixel_error"])
        for sample in samples
        for row in sample_reprojection_rows(sample, transform, camera)
    ]
    stats = error_stats(errors)
    stats["point_count"] = float(len(_finite(errors)))
    return stats


def evaluate_batch_impact(
    all_samples: Sequence[CalibrationSample],
    camera: CameraIntrinsics,
    progress_cb=None,
) -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    """progress_cb(done, total) is called once per evaluated sample; returning
    False cancels the evaluation and the rows collected so far are returned.
    The loop is O(N^2) in ready samples (two batch solves per row), which on
    100+ frame datasets takes minutes - callers must show progress."""
    # This is intentionally optimizer-only and export-free. It lets the GUI
    # answer "what happens if I include or exclude this sample?" without
    # producing a final calibration result directory.
    ready = [
        sample
        for sample in all_samples
        if sample.valid and sample.annotation.status in {"Ready", "Optimized"} and sample.annotation.has_required_centers()
    ]
    included = [sample for sample in ready if sample.annotation.included]
    base_stats: Dict[str, float] = {"mean_px": float("nan"), "rmse_px": float("nan"), "max_px": float("nan")}
    if len(included) >= 2:
        base_transform, base_rmse_m = _solve_batch_transform(included)
        base_stats = batch_error_stats(included, base_transform, camera)
        base_stats["rmse_m"] = float(base_rmse_m)

    rows: List[Dict[str, object]] = []
    for row_index, sample in enumerate(ready):
        if progress_cb is not None and progress_cb(row_index, len(ready)) is False:
            break
        single_transform = np.asarray(sample.annotation.provisional_transform, dtype=float) if sample.annotation.provisional_transform else None
        single_stats = sample_error_stats(sample, single_transform, camera) if single_transform is not None else {}

        with_samples = included if sample in included else included + [sample]
        with_stats = _try_batch_stats(with_samples, camera)
        without_samples = [item for item in included if item.sample_id != sample.sample_id]
        without_stats = _try_batch_stats(without_samples, camera)
        delta = float("nan")
        if np.isfinite(with_stats.get("mean_px", float("nan"))) and np.isfinite(base_stats.get("mean_px", float("nan"))):
            delta = float(with_stats["mean_px"] - base_stats["mean_px"])
        if sample in included and np.isfinite(without_stats.get("mean_px", float("nan"))) and np.isfinite(base_stats.get("mean_px", float("nan"))):
            delta = float(base_stats["mean_px"] - without_stats["mean_px"])
        rows.append(
            {
                "sample_id": sample.sample_id,
                "included": sample.annotation.included,
                "single_mean_px": single_stats.get("mean_px", float("nan")),
                "with_mean_px": with_stats.get("mean_px", float("nan")),
                "without_mean_px": without_stats.get("mean_px", float("nan")),
                "delta_px": delta,
                "recommendation": _impact_recommendation(sample.annotation.included, delta),
            }
        )
    return rows, base_stats


def _try_batch_stats(samples: Sequence[CalibrationSample], camera: CameraIntrinsics) -> Dict[str, float]:
    if len(samples) < 2:
        return {"mean_px": float("nan"), "rmse_px": float("nan"), "max_px": float("nan"), "rmse_m": float("nan")}
    transform, rmse_m = _solve_batch_transform(samples)
    stats = batch_error_stats(samples, transform, camera)
    stats["rmse_m"] = float(rmse_m)
    return stats


def _solve_batch_transform(samples: Sequence[CalibrationSample]) -> Tuple[np.ndarray, float]:
    # Batch-impact evaluation must be able to try "include this candidate" and
    # "remove this current sample" without mutating annotations or respecting
    # the final optimizer's Include/status gates. Reusing the rigid solver
    # directly keeps this path read-only and deterministic.
    lidar = np.asarray(
        [point for sample in samples for point in sample.annotation.lidar_centers],
        dtype=float,
    )
    camera = np.asarray(
        [point for sample in samples for point in sample.annotation.image_centers_cam],
        dtype=float,
    )
    transform, rmse_m, _ = solve_rigid_transform(lidar, camera)
    return transform, float(rmse_m)


def _impact_recommendation(included: bool, delta_px: float) -> str:
    if not np.isfinite(delta_px):
        return "Need more samples"
    if included:
        return "Keep" if delta_px <= 2.0 else "Review"
    return "Try Include" if delta_px < -2.0 else "Exclude"


def render_reprojection_error_image(
    sample: CalibrationSample,
    transform: Optional[np.ndarray],
    camera: CameraIntrinsics,
    source: str,
    batch_stats: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    if not sample.image_path:
        raise FileNotFoundError("Missing sample image path.")
    image = draw_image_features(sample.image_path, sample, camera)
    if transform is None:
        _draw_banner(image, "Reprojection unavailable: no valid transform.", failed=True)
        return image

    rows = sample_reprojection_rows(sample, transform, camera)
    stats = error_stats([float(row["pixel_error"]) for row in rows])
    _draw_projected_lidar_holes(image, sample, transform, camera)
    for row in rows:
        if not np.all(
            np.isfinite(
                [
                    float(row["image_u"]),
                    float(row["image_v"]),
                    float(row["projected_u"]),
                    float(row["projected_v"]),
                    float(row["pixel_error"]),
                ]
            )
        ):
            continue
        target = (int(round(float(row["image_u"]))), int(round(float(row["image_v"]))))
        projected = (int(round(float(row["projected_u"]))), int(round(float(row["projected_v"]))))
        err = float(row["pixel_error"])
        color = _residual_color(err)
        cv2.circle(image, target, 7, (255, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(image, projected, 8, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.drawMarker(image, projected, (255, 255, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
        cv2.line(image, target, projected, color, 2, cv2.LINE_AA)
        cv2.putText(
            image,
            f"{int(row['point_id'])}: {err:.1f}px",
            (projected[0] + 8, projected[1] + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

    text = (
        f"Pose: {source} | Mean {stats['mean_px']:.2f}px | "
        f"RMSE {stats['rmse_px']:.2f}px | Max {stats['max_px']:.2f}px"
    )
    if batch_stats:
        text += f" | Batch Mean {batch_stats['mean_px']:.2f}px"
    _draw_banner(image, text, failed=bool(np.isfinite(stats["mean_px"]) and stats["mean_px"] >= 15.0))
    _draw_legend(image)
    return image


def _draw_projected_lidar_holes(
    image: np.ndarray,
    sample: CalibrationSample,
    transform: np.ndarray,
    camera: CameraIntrinsics,
) -> None:
    for hole in sample.annotation.lidar_holes:
        support = np.asarray(hole.get("support_points", []), dtype=float)
        if support.ndim == 2 and support.shape[1] == 3 and len(support):
            if len(support) > 800:
                support = support[:: int(np.ceil(len(support) / 800))]
            uv, cam = project_points(support, transform, camera)
            valid = _valid_projected_points(uv, cam, image.shape[:2])
            for point in np.round(uv[valid]).astype(int):
                cv2.circle(image, _cv_point(point), 1, (0, 140, 255), -1, cv2.LINE_AA)
        ring = np.asarray(hole.get("ring_points", []), dtype=float)
        if ring.ndim == 2 and ring.shape[1] == 3 and len(ring) >= 3:
            uv, cam = project_points(ring, transform, camera)
            valid = _valid_projected_points(uv, cam, image.shape[:2])
            for i in range(len(uv)):
                j = (i + 1) % len(uv)
                if valid[i] and valid[j]:
                    cv2.line(image, _cv_point(uv[i]), _cv_point(uv[j]), (0, 220, 255), 1, cv2.LINE_AA)


def _valid_projected_points(uv: np.ndarray, cam: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
    h, w = image_shape
    return (
        np.isfinite(uv[:, 0])
        & np.isfinite(uv[:, 1])
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < w)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < h)
        & (cam[:, 2] > 0)
    )


def _residual_color(error_px: float) -> Tuple[int, int, int]:
    if not np.isfinite(error_px):
        return (160, 160, 160)
    if error_px < 5.0:
        return (255, 255, 0)
    if error_px < 15.0:
        return (0, 180, 255)
    return (0, 0, 255)


def _draw_legend(image: np.ndarray) -> None:
    legend = [
        ("Image center", (255, 0, 255)),
        ("LiDAR center", (255, 255, 0)),
        ("Hole ring", (0, 220, 255)),
        ("Hole support", (0, 140, 255)),
        ("Bad residual", (0, 0, 255)),
    ]
    x0, y0 = 16, max(76, image.shape[0] - 128)
    cv2.rectangle(image, (x0 - 8, y0 - 20), (x0 + 220, y0 + 18 * len(legend) + 8), (20, 23, 28), -1)
    for idx, (label, color) in enumerate(legend):
        y = y0 + idx * 18
        cv2.circle(image, (x0, y), 5, color, -1, cv2.LINE_AA)
        cv2.putText(image, label, (x0 + 14, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 246, 252), 1, cv2.LINE_AA)


def _draw_banner(image: np.ndarray, text: str, failed: bool = False) -> None:
    cv2.rectangle(image, (0, 0), (image.shape[1], 42), (20, 23, 28), -1)
    cv2.putText(
        image,
        text,
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 0, 255) if failed else (0, 255, 255),
        2,
        cv2.LINE_AA,
    )


def write_diagnostic_tables(
    project: DatasetProject,
    result: CalibrationResult,
    output_dir: Path,
    samples: Sequence[CalibrationSample],
) -> Tuple[Path, Path, Path]:
    transform = np.asarray(result.transform, dtype=float)
    summary_path = output_dir / "residual_summary.csv"
    points_path = output_dir / "per_point_residuals.csv"
    holes_path = output_dir / "lidar_hole_diagnostics.csv"

    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "mean_px",
                "rmse_px",
                "max_px",
                "rmse_m",
                "status",
                "image_feature_source",
                "lidar_feature_source",
                "manual_edit_count",
            ],
        )
        writer.writeheader()
        for sample in samples:
            stats = sample_error_stats(sample, transform, project.camera)
            rmse_m = float(np.sqrt(np.mean(np.asarray(sample.annotation.residuals_m, dtype=float) ** 2))) if sample.annotation.residuals_m else float("nan")
            writer.writerow(
                {
                    "sample_id": sample.sample_id,
                    **stats,
                    "rmse_m": rmse_m,
                    "status": sample.annotation.status,
                    "image_feature_source": sample.annotation.image_feature_source,
                    "lidar_feature_source": sample.annotation.lidar_feature_source,
                    "manual_edit_count": sample.annotation.manual_edit_count,
                }
            )

    with points_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "sample_id",
            "point_id",
            "image_u",
            "image_v",
            "projected_u",
            "projected_v",
            "pixel_error",
            "lidar_x",
            "lidar_y",
            "lidar_z",
            "fit_error_m",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            for row in sample_reprojection_rows(sample, transform, project.camera):
                writer.writerow(row)

    with holes_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "sample_id",
            "hole_id",
            "center_x",
            "center_y",
            "center_z",
            "radius_m",
            "fit_error_m",
            "support_count",
            "normal_x",
            "normal_y",
            "normal_z",
            "status",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            for hole in sample.annotation.lidar_holes:
                center = list(hole.get("center", [float("nan")] * 3))
                normal = list(hole.get("normal", [float("nan")] * 3))
                writer.writerow(
                    {
                        "sample_id": sample.sample_id,
                        "hole_id": hole.get("id", ""),
                        "center_x": center[0] if len(center) > 0 else float("nan"),
                        "center_y": center[1] if len(center) > 1 else float("nan"),
                        "center_z": center[2] if len(center) > 2 else float("nan"),
                        "radius_m": hole.get("radius_m", float("nan")),
                        "fit_error_m": hole.get("fit_error_m", float("nan")),
                        "support_count": hole.get("support_count", 0),
                        "normal_x": normal[0] if len(normal) > 0 else float("nan"),
                        "normal_y": normal[1] if len(normal) > 1 else float("nan"),
                        "normal_z": normal[2] if len(normal) > 2 else float("nan"),
                        "status": hole.get("status", ""),
                    }
                )
    return summary_path, points_path, holes_path


def write_markdown_report(
    project: DatasetProject,
    result: CalibrationResult,
    output_dir: Path,
    samples: Sequence[CalibrationSample],
) -> Tuple[Path, Path]:
    transform = np.asarray(result.transform, dtype=float)
    batch = batch_error_stats(samples, transform, project.camera)
    lines = [
        "# P2Calib Calibration Report",
        "",
        "## Calibration Summary",
        "",
        f"- Dataset: `{project.dataset_root}`",
        f"- Result root: `{output_dir}`",
        f"- Samples used: {', '.join(result.sample_ids)}",
        f"- 3D RMSE: {result.rmse_m:.9f} m",
        f"- Mean reprojection error: {batch['mean_px']:.3f} px",
        f"- RMSE reprojection error: {batch['rmse_px']:.3f} px",
        f"- Max reprojection error: {batch['max_px']:.3f} px",
        "",
        "## T_cam_lidar",
        "",
        "```text",
        np.array2string(transform, precision=9, suppress_small=False),
        "```",
        "",
        "## Per Sample Diagnostics",
        "",
        "| Sample | Mean px | RMSE px | Max px | 3D RMSE m | Image source | LiDAR source | Manual edits | Status | Notes |",
        "|---|---:|---:|---:|---:|---|---|---:|---|---|",
    ]
    for sample in samples:
        stats = sample_error_stats(sample, transform, project.camera)
        rmse_m = float(np.sqrt(np.mean(np.asarray(sample.annotation.residuals_m, dtype=float) ** 2))) if sample.annotation.residuals_m else float("nan")
        lines.append(
            f"| {sample.sample_id} | {stats['mean_px']:.3f} | {stats['rmse_px']:.3f} | "
            f"{stats['max_px']:.3f} | {rmse_m:.6f} | {sample.annotation.image_feature_source} | "
            f"{sample.annotation.lidar_feature_source} | {sample.annotation.manual_edit_count} | "
            f"{sample.annotation.status} | {sample.annotation.message} |"
        )

    lines += [
        "",
        "## LiDAR Hole Diagnostics",
        "",
        "| Sample | Hole | Radius m | Fit error mm | Support pts | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for sample in samples:
        for hole in sample.annotation.lidar_holes:
            fit_error = float(hole.get("fit_error_m", float("nan")))
            lines.append(
                f"| {sample.sample_id} | {hole.get('id', '')} | {float(hole.get('radius_m', float('nan'))):.4f} | "
                f"{fit_error * 1000.0:.2f} | {int(hole.get('support_count', 0))} | {hole.get('status', '')} |"
            )

    lines += [
        "",
        "## Review Notes",
        "",
        "- Review samples with red residual lines first; they usually indicate wrong point IDs, a bad LiDAR crop, or a poor single-sample pose.",
        "- If all projected points are consistently displaced, check transform direction (`T_cam_lidar` vs `T_lidar_cam`) and image distortion assumptions.",
        "- If one hole is repeatedly worse than the others, inspect the image circle fit and the LiDAR hole support points around that ID.",
        "- Manual overrides are last-resort review aids. They can reduce one sample's residual without improving physical feature measurement; prefer ROI + refit and validate through batch impact or holdout error.",
        "",
        "## Exported Artifacts",
        "",
        "- `residual_summary.csv`: per-sample reprojection and 3D residual metrics.",
        "- `per_point_residuals.csv`: point-level image, LiDAR, reprojection, and error values.",
        "- `lidar_hole_diagnostics.csv`: per-hole LiDAR radius, support count, ring-fit error, normal, and status.",
        "- `samples/*_reprojection_error.png`: visual residual review image for each optimized sample.",
        "- `samples/*_image_features.png`: ArUco, board ROI, fitted image circles, and image centers.",
    ]

    md_path = output_dir / "report.md"
    html_path = output_dir / "report.html"
    markdown = "\n".join(lines) + "\n"
    md_path.write_text(markdown, encoding="utf-8")
    html_path.write_text(
        "<!doctype html><meta charset='utf-8'><title>P2Calib Report</title>"
        "<style>body{font-family:sans-serif;max-width:1100px;margin:32px auto;line-height:1.45}"
        "table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:6px}"
        "code,pre{background:#f6f8fa;padding:2px 4px}</style>"
        f"<pre>{html.escape(markdown)}</pre>",
        encoding="utf-8",
    )
    return md_path, html_path
