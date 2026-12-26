"""Offline dataset layout: samples/<id>/{image.png, cloud.pcd, meta.json} plus
camera_intrinsics.yaml and board_config.yaml at the dataset root."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .models import BoardConfig, CalibrationSample, CameraIntrinsics, DatasetProject, SampleAnnotation


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

def _natural_key(text: str) -> List[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def _read_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML file must contain a mapping: {path}")
    return data


def _flatten_config(data: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(data)
    for key in ("camera", "intrinsics", "camera_intrinsics", "board", "target"):
        value = data.get(key)
        if isinstance(value, dict):
            merged.update(value)
    return merged


def load_camera_intrinsics(dataset_root: Path, warnings: List[str],
                           yaml_path: Optional[Path] = None) -> CameraIntrinsics:
    candidate = yaml_path if yaml_path is not None else dataset_root / "camera_intrinsics.yaml"
    if not candidate.exists():
        raise FileNotFoundError(f"camera_intrinsics.yaml is missing: {candidate}")
    data = _flatten_config(_read_yaml(candidate))
    try:
        return CameraIntrinsics(
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            k1=float(data.get("k1", data.get("d0", 0.0))),
            k2=float(data.get("k2", data.get("d1", 0.0))),
            p1=float(data.get("p1", data.get("d2", 0.0))),
            p2=float(data.get("p2", data.get("d3", 0.0))),
            k3=float(data.get("k3", 0.0)),
        )
    except KeyError as exc:
        raise ValueError(f"Missing camera intrinsic field: {exc}") from exc


def load_board_config(dataset_root: Path, warnings: List[str]) -> BoardConfig:
    candidate = dataset_root / "board_config.yaml"
    if candidate.exists():
        data = _flatten_config(_read_yaml(candidate))
    else:
        data = {}
        warnings.append("board_config.yaml is missing; using built-in board defaults.")

    roi: Dict[str, float] = {}
    if isinstance(data.get("lidar_roi"), dict):
        roi.update({key: float(value) for key, value in data["lidar_roi"].items()})
    for key in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max"):
        if key in data:
            roi[key] = float(data[key])

    board_type = data.get("board_type")
    if board_type not in (None, "four_hole"):
        warnings.append(f"board_config.yaml has board_type '{board_type}'; only the four-hole board is supported.")

    board = BoardConfig(
        marker_size=float(data.get("marker_size", 0.20)),
        delta_width_qr_center=float(data.get("delta_width_qr_center", 0.55)),
        delta_height_qr_center=float(data.get("delta_height_qr_center", 0.35)),
        delta_width_circles=float(data.get("delta_width_circles", 0.50)),
        delta_height_circles=float(data.get("delta_height_circles", 0.40)),
        circle_radius=float(data.get("circle_radius", 0.12)),
        min_detected_markers=int(data.get("min_detected_markers", 3)),
    )
    if roi:
        board.lidar_roi.update(roi)
    return board


def _find_image(sample_dir: Path) -> Optional[Path]:
    for ext in IMAGE_EXTENSIONS:
        path = sample_dir / f"image{ext}"
        if path.exists():
            return path
    images = sorted(
        [path for path in sample_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS],
        key=lambda p: _natural_key(p.name),
    )
    return images[0] if images else None


def _read_meta(path: Optional[Path]) -> Dict[str, Any]:
    if not path or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"meta.json must contain an object: {path}")
    return data


def scan_dataset(dataset_root: Path) -> DatasetProject:
    dataset_root = dataset_root.expanduser().resolve()
    warnings: List[str] = []
    if not dataset_root.exists():
        raise FileNotFoundError(dataset_root)
    samples_root = dataset_root / "samples"
    if not samples_root.exists():
        raise FileNotFoundError(f"Offline dataset must contain a samples/ directory: {dataset_root}")

    camera = load_camera_intrinsics(dataset_root, warnings)
    board = load_board_config(dataset_root, warnings)

    samples: List[CalibrationSample] = []
    for sample_dir in sorted([p for p in samples_root.iterdir() if p.is_dir()], key=lambda p: _natural_key(p.name)):
        image_path = _find_image(sample_dir)
        cloud_path = sample_dir / "cloud.pcd"
        meta_path = sample_dir / "meta.json"
        missing = []
        if image_path is None:
            missing.append("image.*")
        if not cloud_path.exists():
            missing.append("cloud.pcd")
        meta = _read_meta(meta_path if meta_path.exists() else None)
        valid = not missing
        message = "OK" if valid else "Missing " + ", ".join(missing)
        sample_id = str(meta.get("sample_id", sample_dir.name))
        sample = CalibrationSample(
            sample_id=sample_id,
            sample_dir=sample_dir,
            image_path=image_path,
            cloud_path=cloud_path if cloud_path.exists() else None,
            meta_path=meta_path if meta_path.exists() else None,
            meta=meta,
            valid=valid,
            validation_message=message,
        )
        # The meta.json lidar_roi seeds the initial LiDAR crop of the sample.
        if isinstance(meta.get("lidar_roi"), dict):
            sample.annotation.lidar_roi = {key: float(value) for key, value in meta["lidar_roi"].items()}
        sample.annotation.set_status_from_centers()
        samples.append(sample)

    if not samples:
        warnings.append("No sample directories were found under samples/.")
    return DatasetProject(dataset_root=dataset_root, samples=samples, camera=camera,
                          board=board, warnings=warnings)


def save_project(project: DatasetProject, path: Path) -> None:
    data = {
        "dataset_root": str(project.dataset_root),
        "result_root": str(project.result_root) if project.result_root else None,
        "camera_intrinsics": project.camera.to_dict(),
        "board_config": project.board.to_dict(),
        "samples": [sample.to_project_dict(project.dataset_root) for sample in project.samples],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    project.project_path = path


def load_project(path: Path, dataset_root: Optional[Path] = None) -> DatasetProject:
    data = json.loads(path.read_text(encoding="utf-8"))
    # Prefer an explicit dataset_root (e.g. the folder the user just selected in
    # Open Dataset) over the absolute path embedded in the saved file, so a
    # dataset that was moved or copied still restores against its current
    # location instead of scanning a stale path.
    root = Path(dataset_root) if dataset_root is not None else Path(data["dataset_root"])
    project = scan_dataset(root)
    project.project_path = path
    if data.get("result_root"):
        project.result_root = Path(data["result_root"])
    annotations = {
        item["sample_id"]: item.get("annotation", {})
        for item in data.get("samples", [])
        if isinstance(item, dict) and item.get("sample_id")
    }
    for sample in project.samples:
        if sample.sample_id in annotations:
            sample.annotation = SampleAnnotation.from_dict(annotations[sample.sample_id])
    return project
