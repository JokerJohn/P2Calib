"""Export of a calibration result: extrinsic files, overlays, colored clouds, tables."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import open3d as o3d

from .solver import hole_center_table, write_fastlivo2_extrinsic, write_yaml_extrinsic
from .annotation_store import export_annotations
from .models import CalibrationResult, DatasetProject
from .projection_renderer import center_reprojection_errors_px, draw_image_features, render_projection
from .reprojection_report import (
    render_reprojection_error_image,
    sample_error_stats,
    write_diagnostic_tables,
    write_markdown_report,
)


def default_result_root(dataset_root: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return dataset_root / "p2calib_results" / timestamp


def export_result(project: DatasetProject, result: CalibrationResult, output_dir: Path, detection_settings=None) -> Path:
    output_dir = output_dir.expanduser().resolve()
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    result.output_dir = output_dir
    project.result_root = output_dir

    selected = [sample for sample in project.samples if sample.sample_id in set(result.sample_ids)]
    (output_dir / "hole_centers.csv").write_text(hole_center_table(selected), encoding="utf-8")
    write_fastlivo2_extrinsic(output_dir / "extrinsic_fastlivo2.yaml", result, project.camera)
    write_yaml_extrinsic(output_dir / "extrinsic.yaml", result, project.camera)
    export_annotations(project.samples, output_dir / "manual_annotations.json")

    transform = np.asarray(result.transform, dtype=float)
    source_label = "Single Sample" if len(result.sample_ids) == 1 else "Batch Optimized"
    sample_summaries: List[Dict[str, object]] = []
    for sample in selected:
        if not sample.image_path or not sample.cloud_path:
            continue
        # Save the raw feature overlay, dense projection, and center-error
        # overlay side by side for each optimized sample.
        image_features = draw_image_features(sample.image_path, sample, project.camera)
        cv2.imwrite(str(samples_dir / f"{sample.sample_id}_image_features.png"), image_features)
        error_image = render_reprojection_error_image(sample, transform, project.camera, source_label)
        cv2.imwrite(str(samples_dir / f"{sample.sample_id}_reprojection_error.png"), error_image)
        overlay, colored_cloud = render_projection(sample.image_path, sample.cloud_path, transform, project.camera)
        cv2.imwrite(str(samples_dir / f"{sample.sample_id}_reprojection.png"), overlay)
        if len(colored_cloud.points) > 0:
            o3d.io.write_point_cloud(str(samples_dir / f"{sample.sample_id}_colored_cloud.pcd"), colored_cloud)
        stats = sample_error_stats(sample, transform, project.camera)
        sample_summaries.append(
            {
                "sample_id": sample.sample_id,
                "image": str(sample.image_path),
                "cloud": str(sample.cloud_path),
                "reprojection": str(samples_dir / f"{sample.sample_id}_reprojection.png"),
                "reprojection_error": str(samples_dir / f"{sample.sample_id}_reprojection_error.png"),
                "image_features": str(samples_dir / f"{sample.sample_id}_image_features.png"),
                "center_reprojection_error_px": center_reprojection_errors_px(sample, transform, project.camera),
                "mean_reprojection_error_px": stats["mean_px"],
                "rmse_reprojection_error_px": stats["rmse_px"],
                "max_reprojection_error_px": stats["max_px"],
            }
        )

    residual_summary_csv, per_point_csv, lidar_holes_csv = write_diagnostic_tables(project, result, output_dir, selected)
    report_md, report_html = write_markdown_report(project, result, output_dir, selected)

    manifest = {
        "dataset_root": str(project.dataset_root),
        "result_root": str(output_dir),
        "sample_ids": result.sample_ids,
        "rmse_m": result.rmse_m,
        "residuals_m": result.residuals_m,
        "T_cam_lidar": result.transform,
        "camera_intrinsics": project.camera.to_dict(),
        "board_config": project.board.to_dict(),
        "residual_summary_csv": str(residual_summary_csv),
        "per_point_residuals_csv": str(per_point_csv),
        "lidar_hole_diagnostics_csv": str(lidar_holes_csv),
        "report_md": str(report_md),
        "report_html": str(report_html),
        "samples": sample_summaries,
    }
    if detection_settings is not None:
        # provenance: which LiDAR front-end and priors produced the hole centers
        manifest["detection"] = {
            "lidar_type": getattr(detection_settings, "lidar_type", "fs"),
            "fs_intensity_min": getattr(detection_settings, "fs_intensity_min", None),
            "use_circle_prior": getattr(detection_settings, "use_circle_prior", None),
            "use_rect_template": getattr(detection_settings, "use_rect_template", None),
        }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "run.log").write_text(
        "\n".join(
            [
                "P2Calib run",
                f"Dataset: {project.dataset_root}",
                f"Samples: {', '.join(result.sample_ids)}",
                f"RMSE (m): {result.rmse_m:.9f}",
                "The GUI uses offline image/PCD samples and does not read rosbag files.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return output_dir


def copy_result_tree(source: Path, destination: Path) -> None:
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
