"""PySide6 calibration workbench for the four-hole board workflow."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import open3d as o3d
import yaml

try:
    from PySide6.QtCore import QPoint, QPointF, QRectF, QSettings, Qt, Signal
    from PySide6.QtGui import QAction, QColor, QImage, QKeySequence, QPainter, QPalette, QPen, QPixmap, QShortcut
    from PySide6.QtWidgets import (
        QApplication,
        QAbstractItemView,
        QCheckBox,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QDockWidget,
        QFileDialog,
        QFormLayout,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QMessageBox,
        QMenu,
        QProgressDialog,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSpinBox,
        QSplitter,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QTextEdit,
        QToolButton,
        QToolBar,
        QVBoxLayout,
        QWidget,
        QDoubleSpinBox,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - depends on local GUI env
    raise SystemExit(
        "PySide6 is required for the offline GUI. Install it with: python3 -m pip install PySide6"
    ) from exc

from .dataset_loader import load_project, save_project, scan_dataset
from .solver import consistent_hole_orders, solve_rigid_transform, validate_samples_for_optimization
from .feature_detector import FeatureDetectionSettings, detect_image_features, detect_lidar_features, detect_sample_features
from .annotation_store import AnnotationStore
from .models import (
    CalibrationResult,
    CalibrationSample,
    DatasetProject,
    FEATURE_SOURCE_DETECTED,
    FEATURE_SOURCE_MANUAL_OVERRIDE,
    FEATURE_SOURCE_NONE,
    FEATURE_SOURCE_NUMERIC_OVERRIDE,
    FEATURE_SOURCE_REFIT,
    STATUS_CENTERS_READY,
    STATUS_EXCLUDED,
    STATUS_FAILED,
    STATUS_IMAGE_DETECTED,
    STATUS_IMAGE_READY,
    STATUS_IMAGE_ROI_READY,
    STATUS_LIDAR_DETECTED,
    STATUS_LIDAR_ROI_READY,
    STATUS_NEEDS_REVIEW,
    STATUS_NEW,
    STATUS_OPTIMIZED,
    STATUS_PLANE_READY,
    STATUS_POSE_ESTIMATED,
    STATUS_READY,
)
from .projection_renderer import (
    center_reprojection_errors_px,
    draw_image_features,
    fit_board_plane,
    image_center_uv,
    project_points,
    render_projection_diagnostics,
)
from .reprojection_report import (
    batch_error_stats,
    evaluate_batch_impact,
    render_reprojection_error_image,
    sample_error_stats,
    sample_reprojection_rows,
)
from .result_exporter import copy_result_tree, default_result_root, export_result


# BGR; the cloud viewer uses a dark canvas so sparse/low-contrast point clouds
# stand out, while the surrounding widget theme stays light.
VIEWER_BACKGROUND = (33, 29, 25)
VIEWER_BACKGROUND_HEX = "#191d21"
VIEWER_TEXT = (235, 232, 228)
VIEWER_MUTED_TEXT = (166, 158, 150)
VIEWER_ACCENT = (60, 170, 255)
def _configure_light_palette(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#ffffff"))
    palette.setColor(QPalette.WindowText, QColor("#24292f"))
    palette.setColor(QPalette.Base, QColor("#ffffff"))
    palette.setColor(QPalette.AlternateBase, QColor("#f6f8fa"))
    palette.setColor(QPalette.ToolTipBase, QColor("#ffffff"))
    palette.setColor(QPalette.ToolTipText, QColor("#24292f"))
    palette.setColor(QPalette.Text, QColor("#24292f"))
    palette.setColor(QPalette.Button, QColor("#f6f8fa"))
    palette.setColor(QPalette.ButtonText, QColor("#24292f"))
    palette.setColor(QPalette.BrightText, QColor("#d1242f"))
    palette.setColor(QPalette.Highlight, QColor("#0969da"))
    palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)


def _cv_point(point) -> Tuple[int, int]:
    values = np.asarray(point, dtype=float).reshape(-1)
    return int(round(float(values[0]))), int(round(float(values[1])))


# Default per-dataset project file. Opening a dataset auto-restores this file
# (ROIs + detection results) when it exists, and the window auto-saves to it on
# close, so a previously processed dataset reopens with its work intact instead
# of an empty default state that needs the ROIs redrawn.
DEFAULT_PROJECT_FILENAME = ".p2calib_project.json"
# Project file name used by earlier versions of the tool; still restored on open.
LEGACY_PROJECT_FILENAME = ".fastcalib_gui_project.json"

# Single column: the include checkbox lives on the same item as the sample
# label, so it can never scroll out of view.
SAMPLE_COLUMNS = ["Sample"]
CORRESPONDENCE_COLUMNS = [
    "ID",
    "Image X",
    "Image Y",
    "Image Z",
    "Image U",
    "Image V",
    "LiDAR X",
    "LiDAR Y",
    "LiDAR Z",
    "Reproj U",
    "Reproj V",
    "Pixel Error",
    "3D Error",
    "Locked",
    "Status",
]


def cv_to_pixmap(image_bgr: np.ndarray) -> QPixmap:
    if image_bgr.ndim == 2:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    else:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    qimage = QImage(image_rgb.data, w, h, image_rgb.strides[0], QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimage)


def euler_xyz_to_matrix(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    r, p, y = [math.radians(v) for v in (roll_deg, pitch_deg, yaw_deg)]
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]], dtype=float)
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]], dtype=float)
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]], dtype=float)
    return rz @ ry @ rx


def matrix_to_euler_xyz(rotation: np.ndarray) -> Tuple[float, float, float]:
    sy = -float(rotation[2, 0])
    pitch = math.asin(float(np.clip(sy, -1.0, 1.0)))
    if abs(math.cos(pitch)) > 1e-8:
        roll = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
        yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    else:
        roll = 0.0
        yaw = math.atan2(-float(rotation[0, 1]), float(rotation[1, 1]))
    return tuple(math.degrees(v) for v in (roll, pitch, yaw))


def is_identity_transform(transform: Sequence[Sequence[float]]) -> bool:
    try:
        return bool(np.allclose(np.asarray(transform, dtype=float), np.eye(4), atol=1e-9))
    except Exception:
        return True


def status_color(status: str) -> QColor:
    colors = {
        STATUS_NEW: QColor("#6e7781"),
        STATUS_IMAGE_READY: QColor("#0969da"),
        STATUS_IMAGE_ROI_READY: QColor("#bf8700"),
        STATUS_IMAGE_DETECTED: QColor("#0969da"),
        STATUS_LIDAR_ROI_READY: QColor("#bf8700"),
        STATUS_PLANE_READY: QColor("#bf8700"),
        STATUS_LIDAR_DETECTED: QColor("#0969da"),
        STATUS_CENTERS_READY: QColor("#0969da"),
        STATUS_POSE_ESTIMATED: QColor("#8250df"),
        STATUS_NEEDS_REVIEW: QColor("#d1242f"),
        STATUS_READY: QColor("#1a7f37"),
        STATUS_OPTIMIZED: QColor("#8250df"),
        STATUS_FAILED: QColor("#d1242f"),
        STATUS_EXCLUDED: QColor("#6e7781"),
    }
    return colors.get(status, QColor("#6e7781"))


class ImageLabel(QLabel):
    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self.setAlignment(Qt.AlignCenter)
        # Viewers paint their own scaled pixmap, so large hard minimum sizes
        # only make the main splitter overflow on laptop displays.
        self.setMinimumSize(220, 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("QLabel { background: #ffffff; color: #24292f; padding: 8px; }")
        self._surround_color = QColor("#ffffff")
        self._pixmap: Optional[QPixmap] = None
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._display_rect = QRectF()
        self._panning = False
        self._last_mouse = QPointF()

    def set_cv_image(self, image: np.ndarray) -> None:
        self._pixmap = cv_to_pixmap(image)
        self.setText("")
        self.update()

    def show_message(self, message: str) -> None:
        self._pixmap = None
        self.clear()
        self.setText(message)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        if not self._pixmap:
            super().paintEvent(event)
            return
        painter = QPainter(self)
        painter.fillRect(self.rect(), self._surround_color)
        target = self._target_rect()
        self._display_rect = target
        painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))

    def _target_rect(self) -> QRectF:
        if not self._pixmap:
            return QRectF()
        img_w = max(1, self._pixmap.width())
        img_h = max(1, self._pixmap.height())
        base = min(self.width() / img_w, self.height() / img_h)
        scale = max(0.05, base * self._zoom)
        w = img_w * scale
        h = img_h * scale
        x = (self.width() - w) / 2.0 + self._pan.x()
        y = (self.height() - h) / 2.0 + self._pan.y()
        return QRectF(x, y, w, h)

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.update()

    def one_to_one(self) -> None:
        if not self._pixmap:
            return
        base = min(self.width() / max(1, self._pixmap.width()), self.height() / max(1, self._pixmap.height()))
        self._zoom = 1.0 / max(base, 1e-9)
        self._pan = QPointF(0.0, 0.0)
        self.update()

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        if not self._pixmap:
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self._zoom = float(np.clip(self._zoom * factor, 0.1, 20.0))
        self.update()

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._panning = True
            self._last_mouse = event.position()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._panning:
            delta = event.position() - self._last_mouse
            self._pan += delta
            self._last_mouse = event.position()
            self.update()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._panning = False
            return
        super().mouseReleaseEvent(event)


class ImageCanvas(ImageLabel):
    roiChanged = Signal(list)
    centerMoved = Signal(int, list)
    editingFinished = Signal()

    def __init__(self) -> None:
        super().__init__("Open an offline dataset to view image features.")
        self.setMinimumSize(260, 190)
        self.setFocusPolicy(Qt.StrongFocus)
        self._image_shape: Optional[Tuple[int, int]] = None
        self._roi: List[List[float]] = []
        self._draft_roi: List[List[float]] = []
        self._mouse_image: Optional[List[float]] = None
        self._centers: List[List[float]] = []
        self._mode = "idle"
        self._drag_roi_index: Optional[int] = None
        self._drag_center_index: Optional[int] = None
        self._selected_center_index: Optional[int] = None

    def set_cv_image(
        self,
        image: np.ndarray,
        centers_uv: Optional[Sequence[Sequence[float]]] = None,
        roi: Optional[Sequence[Sequence[float]]] = None,
    ) -> None:
        self._image_shape = tuple(image.shape[:2])
        self._centers = [list(map(float, pt)) for pt in centers_uv or []]
        self._roi = [list(map(float, pt)) for pt in roi or []]
        if self._mode != "roi":
            self._draft_roi = []
        super().set_cv_image(image)

    def set_roi_editing(self) -> None:
        self._mode = "roi"
        self._draft_roi = []
        self._mouse_image = None
        self.setFocus()
        self.update()

    def set_center_editing(self) -> None:
        self._mode = "center"
        self._draft_roi = []
        self._mouse_image = None
        if self._selected_center_index is None and self._centers:
            self._selected_center_index = 0
        self.setFocus()
        self.update()

    def _widget_to_image(self, point: QPoint) -> Optional[List[float]]:
        rect = self._target_rect()
        if not self._image_shape or rect.width() <= 0 or not rect.contains(QPointF(point)):
            return None
        h, w = self._image_shape
        u = (point.x() - rect.x()) * w / rect.width()
        v = (point.y() - rect.y()) * h / rect.height()
        return [float(np.clip(u, 0, w - 1)), float(np.clip(v, 0, h - 1))]

    def _image_to_widget(self, point: Sequence[float]) -> Optional[QPointF]:
        rect = self._target_rect()
        if not self._image_shape or rect.width() <= 0 or rect.height() <= 0:
            return None
        h, w = self._image_shape
        return QPointF(rect.x() + float(point[0]) * rect.width() / w, rect.y() + float(point[1]) * rect.height() / h)

    def _near_first_vertex(self, point: Sequence[float], vertices: Sequence[Sequence[float]], max_dist_px: float = 16.0) -> bool:
        if len(vertices) < 3:
            return False
        first = self._image_to_widget(vertices[0])
        current = self._image_to_widget(point)
        if first is None or current is None:
            return False
        return float(np.hypot(first.x() - current.x(), first.y() - current.y())) <= max_dist_px

    def _nearest(self, point: Sequence[float], candidates: Sequence[Sequence[float]], max_dist_px: float = 18.0) -> Optional[int]:
        if not candidates:
            return None
        pts = np.asarray(candidates, dtype=float)
        dists = np.linalg.norm(pts - np.asarray(point, dtype=float), axis=1)
        idx = int(np.argmin(dists))
        return idx if float(dists[idx]) <= max_dist_px else None

    def _finish_roi(self, vertices: Sequence[Sequence[float]]) -> None:
        if len(vertices) != 4:
            return
        self._roi = [[float(x), float(y)] for x, y in vertices]
        self._draft_roi = []
        self._mouse_image = None
        self._mode = "idle"
        self.roiChanged.emit(self._roi)
        self.editingFinished.emit()
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        super().paintEvent(event)
        if not self._pixmap:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        if self._mode == "roi" and self._draft_roi:
            pen = QPen(QColor("#f0b429"), 2)
            painter.setPen(pen)
            widget_pts = [self._image_to_widget(pt) for pt in self._draft_roi]
            widget_pts = [pt for pt in widget_pts if pt is not None]
            for idx in range(len(widget_pts) - 1):
                painter.drawLine(widget_pts[idx], widget_pts[idx + 1])
            if self._mouse_image and widget_pts:
                mouse_pt = self._image_to_widget(self._mouse_image)
                if mouse_pt is not None:
                    snap = self._near_first_vertex(self._mouse_image, self._draft_roi)
                    painter.setPen(QPen(QColor("#2da44e" if snap else "#f0b429"), 2))
                    painter.drawLine(widget_pts[-1], widget_pts[0] if snap else mouse_pt)
            for idx, pt in enumerate(widget_pts, start=1):
                painter.setPen(QPen(QColor("#f0b429"), 2))
                painter.drawEllipse(pt, 4, 4)
                painter.drawText(pt + QPointF(7, -7), str(idx))
            painter.setPen(QPen(QColor("#d0d7de"), 1))
            painter.drawText(14, max(20, self.height() - 14), "Left click: add corner  Click start: close  Right click/Esc: cancel")
        # The selected-center halo is drawn as a lightweight widget overlay, so
        # arrow-key nudging remains responsive and does not require rebuilding
        # the full feature image on every key press.
        if self._mode == "center":
            painter.setPen(QPen(QColor("#d0d7de"), 1))
            painter.drawText(14, max(20, self.height() - 14), "Click/1-4 select  Arrows: 1px  Shift: 5px  Ctrl: 0.2px  Esc: exit")
            if self._selected_center_index is not None and 0 <= self._selected_center_index < len(self._centers):
                pt = self._image_to_widget(self._centers[self._selected_center_index])
                if pt is not None:
                    painter.setPen(QPen(QColor("#00ffff"), 3))
                    painter.drawEllipse(pt, 13, 13)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if self._mode == "roi" and event.button() == Qt.RightButton:
            self._draft_roi = []
            self._mouse_image = None
            self._mode = "idle"
            self.editingFinished.emit()
            self.update()
            return
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            super().mousePressEvent(event)
            return
        point = self._widget_to_image(event.position().toPoint())
        if point is None or event.button() != Qt.LeftButton:
            return
        if self._mode == "roi":
            if self._draft_roi:
                if self._near_first_vertex(point, self._draft_roi) and len(self._draft_roi) == 4:
                    self._finish_roi(self._draft_roi)
                    return
                if self._near_first_vertex(point, self._draft_roi) and len(self._draft_roi) >= 3:
                    return
            if len(self._draft_roi) < 4:
                self._draft_roi.append(point)
                if len(self._draft_roi) == 4:
                    self._finish_roi(self._draft_roi)
                else:
                    self.update()
                return
            if len(self._roi) == 4:
                self._drag_roi_index = self._nearest(point, self._roi)
                if self._drag_roi_index is None:
                    self._draft_roi = [point]
        elif self._mode == "center":
            self._drag_center_index = self._nearest(point, self._centers)
            self._selected_center_index = self._drag_center_index
            self.update()

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._panning:
            super().mouseMoveEvent(event)
            return
        point = self._widget_to_image(event.position().toPoint())
        if self._mode == "roi":
            self._mouse_image = point
            self.update()
        if point is None:
            return
        if self._mode == "roi" and self._drag_roi_index is not None:
            self._roi[self._drag_roi_index] = point
            self.roiChanged.emit(self._roi)
        elif self._mode == "center" and self._drag_center_index is not None:
            self._centers[self._drag_center_index] = point
            self._selected_center_index = self._drag_center_index
            self.centerMoved.emit(self._drag_center_index, point)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            super().mouseReleaseEvent(event)
            return
        del event
        self._drag_roi_index = None
        self._drag_center_index = None

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if self._mode == "center":
            if event.key() == Qt.Key_Escape:
                self._mode = "idle"
                self.editingFinished.emit()
                self.update()
                return
            if event.key() == Qt.Key_Tab and self._centers:
                current = -1 if self._selected_center_index is None else self._selected_center_index
                self._selected_center_index = (current + 1) % len(self._centers)
                self.update()
                return
            number_keys = (Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4)
            if event.key() in number_keys:
                idx = number_keys.index(event.key())
                if idx < len(self._centers):
                    self._selected_center_index = idx
                    self.update()
                return
            if event.key() in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
                self._nudge_selected_center(event.key(), event.modifiers())
                return
        if self._mode == "roi" and event.key() == Qt.Key_Escape:
            self._draft_roi = []
            self._mouse_image = None
            self._mode = "idle"
            self.editingFinished.emit()
            self.update()
            return
        if self._mode == "roi" and event.key() == Qt.Key_Backspace:
            if self._draft_roi:
                self._draft_roi.pop()
                self.update()
            return
        super().keyPressEvent(event)

    def _nudge_selected_center(self, key: int, modifiers: Qt.KeyboardModifiers) -> None:
        if self._selected_center_index is None or not (0 <= self._selected_center_index < len(self._centers)):
            return
        step = 1.0
        if modifiers & Qt.ShiftModifier:
            step = 5.0
        elif modifiers & Qt.ControlModifier:
            step = 0.2
        delta = {
            Qt.Key_Left: (-step, 0.0),
            Qt.Key_Right: (step, 0.0),
            Qt.Key_Up: (0.0, -step),
            Qt.Key_Down: (0.0, step),
        }[key]
        point = self._centers[self._selected_center_index]
        if self._image_shape:
            h, w = self._image_shape
            point = [float(np.clip(point[0] + delta[0], 0, w - 1)), float(np.clip(point[1] + delta[1], 0, h - 1))]
        else:
            point = [point[0] + delta[0], point[1] + delta[1]]
        self._centers[self._selected_center_index] = point
        self.centerMoved.emit(self._selected_center_index, point)
        self.update()


class PointCloudCanvas(ImageLabel):
    roiChanged = Signal(dict)
    lidarCenterMoved = Signal(int, list)
    editingFinished = Signal()

    def __init__(self) -> None:
        super().__init__("Open an offline dataset to view point cloud features.")
        self.setMinimumSize(260, 190)
        self.setFocusPolicy(Qt.StrongFocus)
        self._surround_color = QColor(VIEWER_BACKGROUND_HEX)
        self.setStyleSheet(
            f"QLabel {{ background: {VIEWER_BACKGROUND_HEX}; color: #d0d7de; padding: 8px; }}"
        )
        self.project: Optional[DatasetProject] = None
        self.sample: Optional[CalibrationSample] = None
        self.view_mode = "3D"
        self._points_cache_path: Optional[Path] = None
        self._points_cache: np.ndarray = np.empty((0, 3), dtype=float)
        self._intensity_cache: np.ndarray = np.empty(0, dtype=float)
        self._draw_points: np.ndarray = np.empty((0, 3), dtype=float)
        self._draw_intensity: np.ndarray = np.empty(0, dtype=float)
        self._projected_points: np.ndarray = np.empty((0, 2), dtype=float)
        self._projected_cam: np.ndarray = np.empty((0, 3), dtype=float)
        self.color_mode = "Intensity"
        self._cloud_center = np.zeros(3, dtype=float)
        self._cloud_radius = 1.0
        # Per-axis 98th-percentile half extents of the fit target; lets the
        # projection fill BOTH canvas axes instead of fitting a bounding
        # sphere into min(w, h) (which left blank side bands on wide docks).
        self._cloud_ext: Optional[np.ndarray] = None
        self._yaw = math.radians(-35.0)
        self._pitch = math.radians(20.0)
        self._view_zoom = 1.0
        self._screen_pan = np.zeros(2, dtype=float)
        self._drag_start: Optional[QPointF] = None
        self._editing_roi = False
        self._editing_centers = False
        self._selected_center_index: Optional[int] = None
        self._refine_roi = False
        self._roi_polygon: List[Tuple[float, float]] = []
        self._roi_mouse: Optional[Tuple[float, float]] = None
        self._last_roi_selected_count = 0
        self._drag_mode = "none"
        self._diagnostic_point_size = 1
        self._layer_visible = {
            "Raw": True,
            "ROI": True,
            "Plane": True,
            "Hole Points": True,
            "Hole Rings": True,
            "Centers": True,
        }

    def set_project_sample(self, project: DatasetProject, sample: CalibrationSample) -> None:
        self.project = project
        self.sample = sample
        self._render()

    def set_view_mode(self, mode: str) -> None:
        self.view_mode = mode
        self._render()

    def set_color_mode(self, mode: str) -> None:
        self.color_mode = mode
        self._render()

    def set_layer_visible(self, layer: str, visible: bool) -> None:
        self._layer_visible[layer] = visible
        self._render()

    def set_diagnostic_point_size(self, size: int) -> None:
        # Raw clouds can contain hundreds of thousands of points, so only the
        # sparse review layers are enlarged. This keeps ROI/hole inspection
        # readable without making every mouse interaction sluggish.
        self._diagnostic_point_size = int(np.clip(size, 1, 5))
        self._render()

    def _layer_enabled(self, layer: str) -> bool:
        return self._layer_visible.get(layer, True)

    def set_roi_editing(self, active: bool = True, refine: bool = False) -> None:
        self._editing_roi = active
        self._editing_centers = False
        self._selected_center_index = None
        self._refine_roi = bool(active and refine)
        self._roi_polygon = []
        self._roi_mouse = None
        self.setFocus()
        self._render()

    def finish_roi_editing(self) -> None:
        was_editing = self._editing_roi
        self._editing_roi = False
        self._refine_roi = False
        self._roi_polygon = []
        self._roi_mouse = None
        self._render()
        if was_editing:
            self.editingFinished.emit()

    def set_center_editing(self, active: bool = True) -> None:
        self._editing_centers = active
        self._editing_roi = False
        self._refine_roi = False
        self._roi_polygon = []
        self._roi_mouse = None
        if not active:
            self._selected_center_index = None
        self.setFocus()
        self._render()

    def finish_center_editing(self) -> None:
        was_editing = self._editing_centers
        self._editing_centers = False
        self._selected_center_index = None
        self._drag_start = None
        self._drag_mode = "none"
        self._render()
        if was_editing:
            self.editingFinished.emit()

    def _load_points(self) -> np.ndarray:
        sample = self.sample
        if not sample or not sample.cloud_path:
            return np.empty((0, 3), dtype=float)
        if self._points_cache_path == sample.cloud_path:
            return self._points_cache
        pcd = o3d.io.read_point_cloud(str(sample.cloud_path))
        points = np.asarray(pcd.points, dtype=float)
        self._intensity_cache = self._read_ascii_pcd_intensity(sample.cloud_path, len(points))
        self._points_cache_path = sample.cloud_path
        self._points_cache = points
        self.fit_view()
        return points

    def _read_ascii_pcd_intensity(self, path: Path, expected_points: int) -> np.ndarray:
        # Open3D's legacy point cloud reader keeps xyz/colors but drops custom
        # scalar fields such as Livox intensity. Reading the ASCII PCD column
        # directly is simple, deterministic, and preserves the visual cue users
        # expect from CloudCompare-style inspection.
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                fields: List[str] = []
                data = ""
                for line in f:
                    if line.startswith("FIELDS"):
                        fields = line.split()[1:]
                    if line.startswith("DATA"):
                        data = line.split()[1].lower()
                        break
                if data != "ascii" or "intensity" not in fields:
                    return np.empty(0, dtype=float)
                values = np.loadtxt(f, usecols=[fields.index("intensity")], dtype=float, ndmin=1)
            return values[:expected_points] if len(values) >= expected_points else values
        except Exception:
            return np.empty(0, dtype=float)

    def fit_view(self) -> None:
        points = self._points_cache
        if len(points) == 0:
            return
        self._cloud_center = np.mean(points, axis=0)
        radius = np.linalg.norm(points - self._cloud_center, axis=1)
        self._cloud_radius = max(float(np.percentile(radius, 98)), 1e-3)
        self._cloud_ext = np.maximum(
            np.percentile(np.abs(points - self._cloud_center), 98, axis=0), 1e-3)
        self._view_zoom = 1.0
        self._screen_pan = np.zeros(2, dtype=float)

    def fit_all(self) -> None:
        self.fit_view()
        self._render()

    def fit_roi(self) -> None:
        points = self._load_points()
        roi = self._active_roi()
        mask = self._roi_mask(points, roi)
        if not np.any(mask):
            return
        roi_points = points[mask]
        self._cloud_center = np.mean(roi_points, axis=0)
        radius = np.linalg.norm(roi_points - self._cloud_center, axis=1)
        self._cloud_radius = max(float(np.percentile(radius, 98)), 1e-3)
        self._cloud_ext = np.maximum(
            np.percentile(np.abs(roi_points - self._cloud_center), 98, axis=0), 1e-3)
        self._view_zoom = 1.0
        self._screen_pan = np.zeros(2, dtype=float)
        self._render()

    def set_named_view(self, mode: str) -> None:
        self.view_mode = mode
        if mode == "3D":
            self._yaw = math.radians(-35.0)
            self._pitch = math.radians(20.0)
        self._render()

    def _active_roi(self) -> Dict[str, float]:
        if not self.project:
            return {}
        roi = dict(self.project.board.lidar_roi)
        if self.sample and self.sample.annotation.lidar_roi:
            roi.update({key: float(value) for key, value in self.sample.annotation.lidar_roi.items()})
        return roi

    def _axes(self) -> Tuple[int, int, str, str]:
        if self.view_mode in ("XZ", "Front XZ"):
            return 0, 2, "X", "Z"
        if self.view_mode in ("YZ", "Side YZ"):
            return 1, 2, "Y", "Z"
        return 0, 1, "X", "Y"

    def _roi_mask(self, points: np.ndarray, roi: Dict[str, float]) -> np.ndarray:
        if len(points) == 0:
            return np.zeros(0, dtype=bool)
        mask = np.ones(len(points), dtype=bool)
        for axis, idx in (("x", 0), ("y", 1), ("z", 2)):
            if f"{axis}_min" in roi:
                mask &= points[:, idx] >= float(roi[f"{axis}_min"])
            if f"{axis}_max" in roi:
                mask &= points[:, idx] <= float(roi[f"{axis}_max"])
        return mask

    def _rotation(self) -> np.ndarray:
        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)
        rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=float)
        return rx @ rz

    def _current_scale(self, w: float, h: float) -> float:
        """Pixels per meter for the current view. Extent-based: fills both
        canvas axes (with an 8% margin) instead of inscribing a sphere in
        min(w, h)."""
        ext = self._cloud_ext
        if ext is None:
            return min(w, h) * 0.42 * self._view_zoom / max(self._cloud_radius, 1e-6)
        if self.view_mode == "3D":
            e = np.abs(self._rotation()) @ ext
            ex, ey = max(float(e[0]), 1e-3), max(float(e[1]), 1e-3)
        else:
            a, b, _, _ = self._axes()
            ex, ey = max(float(ext[a]), 1e-3), max(float(ext[b]), 1e-3)
        return min(w * 0.46 / ex, h * 0.46 / ey) * self._view_zoom

    def _project_3d(self, points: np.ndarray, canvas_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        w, h = canvas_size
        if len(points) == 0:
            return np.empty((0, 2), dtype=float), np.empty((0, 3), dtype=float)
        if self.view_mode == "3D":
            cam = (self._rotation() @ (points - self._cloud_center).T).T
            xy = cam[:, :2]
        else:
            a, b, _, _ = self._axes()
            xy = points[:, [a, b]] - self._cloud_center[[a, b]]
            depth_axis = 3 - a - b
            cam = np.column_stack((xy, points[:, depth_axis] - self._cloud_center[depth_axis]))
        scale = self._current_scale(w, h)
        uv = np.column_stack((xy[:, 0] * scale + w / 2.0, -xy[:, 1] * scale + h / 2.0))
        uv += self._screen_pan.reshape(1, 2)
        return uv, cam

    def _screen_to_plane(self, point: QPointF, canvas_size: Tuple[int, int]) -> Optional[np.ndarray]:
        if len(self._draw_points) == 0:
            return None
        w, h = canvas_size
        scale = self._current_scale(w, h)
        xy = np.array(
            [
                (point.x() - w / 2.0 - self._screen_pan[0]) / scale,
                -(point.y() - h / 2.0 - self._screen_pan[1]) / scale,
            ],
            dtype=float,
        )
        a, b, _, _ = self._axes()
        world = self._cloud_center.copy()
        world[a] += xy[0]
        world[b] += xy[1]
        return world

    def _widget_to_canvas(self, point: QPointF) -> Optional[Tuple[float, float]]:
        rect = self._target_rect()
        if not self._pixmap or rect.width() <= 0 or rect.height() <= 0 or not rect.contains(point):
            return None
        return (
            float((point.x() - rect.x()) * self._pixmap.width() / rect.width()),
            float((point.y() - rect.y()) * self._pixmap.height() / rect.height()),
        )

    def _is_near_polygon_start(self, point: Tuple[float, float]) -> bool:
        if len(self._roi_polygon) < 3:
            return False
        first = self._roi_polygon[0]
        return math.hypot(point[0] - first[0], point[1] - first[1]) <= 14.0

    def _finish_roi_polygon(self) -> None:
        if len(self._roi_polygon) < 3:
            self.finish_roi_editing()
            self._render()
            return
        selected = self._points_inside_roi_polygon()
        roi = self._active_roi()
        if len(selected) > 0:
            mins = selected.min(axis=0)
            maxs = selected.max(axis=0)
            pad = np.maximum((maxs - mins) * 0.03, 0.015)
            axes = (0, 1, 2) if self.view_mode == "3D" or not self._refine_roi else self._axes()[:2]
            # First-pass selection creates a full 3D crop box. Later refine
            # polygons in XY/XZ/YZ update only the two visible axes, so the
            # operator can tighten one projection without losing the previous
            # hidden-axis range.
            for axis in axes:
                key = ("x", "y", "z")[axis]
                roi[f"{key}_min"] = float(mins[axis] - pad[axis])
                roi[f"{key}_max"] = float(maxs[axis] + pad[axis])
            self._last_roi_selected_count = int(len(selected))
            self.roiChanged.emit(roi)
        # A closed polygon is an explicit apply action. To refine the same crop
        # in another fixed view, switch View and click ROI again; the existing
        # crop is then refined only along the visible axes.
        self._editing_roi = False
        self._refine_roi = False
        self._roi_polygon = []
        self._roi_mouse = None
        self._render()
        self.editingFinished.emit()

    def _points_inside_roi_polygon(self) -> np.ndarray:
        if len(self._draw_points) == 0 or len(self._projected_points) != len(self._draw_points):
            return np.empty((0, 3), dtype=float)
        polygon = np.asarray(self._roi_polygon, dtype=np.int32)
        if polygon.ndim != 2 or polygon.shape[0] < 3:
            return np.empty((0, 3), dtype=float)
        mask = np.zeros((620, 820), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon.reshape(-1, 1, 2)], 255)
        uv = np.round(self._projected_points).astype(int)
        valid = (uv[:, 0] >= 0) & (uv[:, 0] < 820) & (uv[:, 1] >= 0) & (uv[:, 1] < 620)
        inside = np.zeros(len(self._draw_points), dtype=bool)
        inside[valid] = mask[uv[valid, 1], uv[valid, 0]] > 0
        return self._draw_points[inside]

    def _lidar_centers(self) -> np.ndarray:
        if not self.sample:
            return np.empty((0, 3), dtype=float)
        return np.asarray(self.sample.annotation.lidar_centers, dtype=float)

    def _nearest_center_index(self, point: Tuple[float, float]) -> Optional[int]:
        centers = self._lidar_centers()
        if centers.shape != (4, 3):
            return None
        uv, _ = self._project_3d(centers, (820, 620))
        distances = np.linalg.norm(uv - np.asarray(point, dtype=float).reshape(1, 2), axis=1)
        index = int(np.argmin(distances))
        return index if float(distances[index]) <= 26.0 else None

    def _center_plane_normal(self, index: int) -> Optional[np.ndarray]:
        if not self.sample:
            return None

        def hole_id(candidate: Dict[str, object]) -> int:
            try:
                return int(candidate.get("id", -1))
            except (TypeError, ValueError):
                return -1

        hole = next(
            (
                candidate
                for candidate in self.sample.annotation.lidar_holes
                if hole_id(candidate) == index + 1
            ),
            None,
        )
        if hole is None and 0 <= index < len(self.sample.annotation.lidar_holes):
            hole = self.sample.annotation.lidar_holes[index]
        if hole is None:
            return None
        normal = np.asarray(hole.get("normal", []), dtype=float)
        if normal.shape != (3,):
            return None
        norm = float(np.linalg.norm(normal))
        return normal / norm if norm > 1e-9 else None

    def _project_delta_to_hole_plane(self, index: int, delta: np.ndarray) -> np.ndarray:
        normal = self._center_plane_normal(index)
        if normal is None:
            return delta
        return delta - normal * float(np.dot(delta, normal))

    def _screen_delta_to_world_delta(self, delta: QPointF) -> np.ndarray:
        scale = self._current_scale(820, 620)
        local = np.array([float(delta.x()) / scale, -float(delta.y()) / scale, 0.0], dtype=float)
        if self.view_mode == "3D":
            return self._rotation().T @ local
        axis_u, axis_v, _, _ = self._axes()
        world = np.zeros(3, dtype=float)
        world[axis_u] = local[0]
        world[axis_v] = local[1]
        return world

    def _move_selected_center(self, delta: np.ndarray) -> None:
        centers = self._lidar_centers()
        index = self._selected_center_index
        if index is None or centers.shape != (4, 3) or not (0 <= index < 4):
            return
        tangent_delta = self._project_delta_to_hole_plane(index, delta)
        moved = centers[index] + tangent_delta
        self.lidarCenterMoved.emit(index, [float(v) for v in moved])
        self._render()

    def _keyboard_center_delta(self, key: int, modifiers: Qt.KeyboardModifiers) -> Optional[np.ndarray]:
        base_step = 0.001
        if modifiers & Qt.ShiftModifier:
            base_step = 0.005
        elif modifiers & Qt.ControlModifier:
            base_step = 0.0002
        if key not in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
            return None
        sign = 1.0 if key in (Qt.Key_Right, Qt.Key_Up) else -1.0
        if self.view_mode == "3D":
            if key in (Qt.Key_Left, Qt.Key_Right):
                local_axis = np.array([1.0, 0.0, 0.0], dtype=float)
            else:
                local_axis = np.array([0.0, 1.0, 0.0], dtype=float)
            return self._rotation().T @ (local_axis * sign * base_step)
        axis_u, axis_v, _, _ = self._axes()
        world = np.zeros(3, dtype=float)
        world[axis_u if key in (Qt.Key_Left, Qt.Key_Right) else axis_v] = sign * base_step
        return world

    def _render(self) -> None:
        canvas = np.full((620, 820, 3), VIEWER_BACKGROUND, dtype=np.uint8)
        sample = self.sample
        project = self.project
        if not sample or not project or not sample.cloud_path:
            cv2.putText(canvas, "No point cloud loaded", (36, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.9, VIEWER_TEXT, 2)
            self.set_cv_image(canvas)
            return
        points = self._load_points()
        if len(points) == 0:
            cv2.putText(canvas, "Empty PCD", (36, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.9, VIEWER_TEXT, 2)
            self.set_cv_image(canvas)
            return
        self._draw_points = points
        self._draw_intensity = self._intensity_cache
        if len(self._draw_points) > 160000:
            step = int(np.ceil(len(self._draw_points) / 160000))
            self._draw_points = self._draw_points[::step]
            if len(self._draw_intensity) == len(points):
                self._draw_intensity = self._draw_intensity[::step]
        uv, cam = self._project_3d(self._draw_points, (820, 620))
        self._projected_points = uv
        self._projected_cam = cam
        order = np.argsort(cam[:, 2]) if len(cam) else np.empty(0, dtype=int)
        valid = (uv[:, 0] >= 0) & (uv[:, 0] < 820) & (uv[:, 1] >= 0) & (uv[:, 1] < 620)
        valid_order = order[valid[order]] if len(order) else np.empty(0, dtype=int)
        if self._layer_enabled("Raw"):
            pixels = np.round(uv[valid_order]).astype(int)
            pixels[:, 0] = np.clip(pixels[:, 0], 0, 819)
            pixels[:, 1] = np.clip(pixels[:, 1], 0, 619)
            colors = self._point_colors(self._draw_points, self._draw_intensity, cam)
            canvas[pixels[:, 1], pixels[:, 0]] = colors[valid_order]

        roi = self._active_roi()
        roi_mask = self._roi_mask(self._draw_points, roi)
        if self._layer_enabled("ROI") and np.any(roi_mask):
            roi_uv = uv[roi_mask]
            roi_valid = (roi_uv[:, 0] >= 0) & (roi_uv[:, 0] < 820) & (roi_uv[:, 1] >= 0) & (roi_uv[:, 1] < 620)
            roi_pixels = np.round(roi_uv[roi_valid]).astype(int)
            roi_pixels[:, 0] = np.clip(roi_pixels[:, 0], 0, 819)
            roi_pixels[:, 1] = np.clip(roi_pixels[:, 1], 0, 619)
            canvas[roi_pixels[:, 1], roi_pixels[:, 0]] = (80, 190, 230)
        self._draw_roi_box(canvas, roi)
        if self._layer_enabled("Plane"):
            self._draw_point_layer(canvas, np.asarray(sample.annotation.lidar_plane_points, dtype=float), (255, 130, 40))
        self._draw_lidar_holes(canvas, sample)

        centers = np.asarray(sample.annotation.lidar_centers, dtype=float)
        if self._layer_enabled("Centers") and centers.shape == (4, 3) and not sample.annotation.lidar_holes:
            center_uv, _ = self._project_3d(centers, (820, 620))
            for idx, point in enumerate(center_uv, start=1):
                p = _cv_point(point)
                selected = self._editing_centers and self._selected_center_index == idx - 1
                outline = (0, 255, 255) if selected else (0, 220, 255)
                cv2.circle(canvas, p, 22 if selected else 18, outline, 3 if selected else 2, cv2.LINE_AA)
                cv2.circle(canvas, p, 8, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(canvas, f"L{idx}", (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, outline, 2)

        # Single status line: the view mode / color mode already live in the
        # toolbar combos, and the layer legend is stable enough to not repaint
        # on every frame.
        cv2.putText(
            canvas,
            f"{self.view_mode} | Plane: {sample.annotation.lidar_plane_inliers} | Holes: {len(sample.annotation.lidar_centers)}/4",
            (24, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            VIEWER_MUTED_TEXT,
            1,
        )
        if self._editing_roi:
            self._draw_roi_polygon(canvas)
            phase = "refine" if self._refine_roi else "draw"
            help_text = f"ROI {phase}: click polygon, click first point to apply and exit, right click/Esc cancels"
            color = VIEWER_ACCENT
        elif self._editing_centers:
            help_text = "Center edit: click H1-H4, drag or use arrows; Shift fast, Ctrl fine, Esc exits"
            color = VIEWER_ACCENT
        else:
            # Idle: no persistent tutoring text; edit modes above carry the
            # interaction hints that actually matter in the moment.
            help_text = ""
            color = VIEWER_MUTED_TEXT
        cv2.putText(canvas, help_text, (24, 594), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
        self.set_cv_image(canvas)

    def _point_colors(self, points: np.ndarray, intensity: np.ndarray, cam: np.ndarray) -> np.ndarray:
        # Color calculation is centralized so raw, ROI, plane, and hole layers
        # can be visually distinct without duplicating projection code.
        if self.color_mode == "Plain":
            return np.tile(np.array([[210, 204, 198]], dtype=np.uint8), (len(points), 1))
        if self.color_mode == "Intensity" and len(intensity) == len(points):
            values = intensity
        elif self.color_mode == "Depth" and len(cam) == len(points):
            values = cam[:, 2]
        else:
            values = points[:, 2]
        finite = values[np.isfinite(values)]
        if len(finite) == 0:
            return np.tile(np.array([[210, 204, 198]], dtype=np.uint8), (len(points), 1))
        lo, hi = np.percentile(finite, [2, 98])
        norm = np.clip((values - lo) / max(float(hi - lo), 1e-9), 0.0, 1.0)
        return cv2.applyColorMap(np.uint8(norm * 255.0), cv2.COLORMAP_TURBO).reshape(-1, 3)

    def _draw_point_layer(self, canvas: np.ndarray, points: np.ndarray, color: Tuple[int, int, int]) -> None:
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            return
        uv, _ = self._project_3d(points, (820, 620))
        valid = (uv[:, 0] >= 0) & (uv[:, 0] < 820) & (uv[:, 1] >= 0) & (uv[:, 1] < 620)
        pixels = np.round(uv[valid]).astype(int)
        pixels[:, 0] = np.clip(pixels[:, 0], 0, 819)
        pixels[:, 1] = np.clip(pixels[:, 1], 0, 619)
        if self._diagnostic_point_size <= 1 or len(pixels) > 50000:
            canvas[pixels[:, 1], pixels[:, 0]] = color
            return
        for point in pixels:
            cv2.circle(canvas, _cv_point(point), self._diagnostic_point_size - 1, color, -1, cv2.LINE_AA)

    def _draw_lidar_holes(self, canvas: np.ndarray, sample: CalibrationSample) -> None:
        # Hole diagnostics are stored in LiDAR coordinates, so zooming, panning,
        # and switching XY/XZ/YZ views naturally keeps rings and support points
        # aligned with the raw cloud.
        for hole in sample.annotation.lidar_holes:
            support = np.asarray(hole.get("support_points", []), dtype=float)
            if self._layer_enabled("Hole Points"):
                self._draw_point_layer(canvas, support, (0, 140, 255))
            ring = np.asarray(hole.get("ring_points", []), dtype=float)
            if self._layer_enabled("Hole Rings") and ring.ndim == 2 and ring.shape[1] == 3 and len(ring) >= 3:
                uv, _ = self._project_3d(ring, (820, 620))
                pts = np.round(uv).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [pts], True, (0, 220, 255), 2, cv2.LINE_AA)
            center = np.asarray(hole.get("center", []), dtype=float)
            if self._layer_enabled("Centers") and center.shape == (3,):
                uv, _ = self._project_3d(center.reshape(1, 3), (820, 620))
                p = _cv_point(uv[0])
                center_index = int(hole.get("id", 0)) - 1
                selected = self._editing_centers and self._selected_center_index == center_index
                outline = (0, 255, 255) if selected else (0, 220, 255)
                # Solid dot only; a bigger ring is drawn only while the center
                # is being manually edited (it is the drag handle).
                if selected:
                    cv2.circle(canvas, p, 20, outline, 3, cv2.LINE_AA)
                cv2.circle(canvas, p, 5, (0, 0, 255), -1, cv2.LINE_AA)
                fit_error = hole.get("fit_error_m")
                suffix = f" {float(fit_error) * 1000.0:.0f}mm" if isinstance(fit_error, (int, float)) and np.isfinite(fit_error) else ""
                cv2.putText(canvas, f"H{hole.get('id', '?')}{suffix}", (p[0] + 8, p[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, outline, 1)

    def _draw_roi_box(self, canvas: np.ndarray, roi: Dict[str, float]) -> None:
        keys = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
        if not all(key in roi for key in keys):
            return
        xs = [float(roi["x_min"]), float(roi["x_max"])]
        ys = [float(roi["y_min"]), float(roi["y_max"])]
        zs = [float(roi["z_min"]), float(roi["z_max"])]
        corners = np.asarray([[x, y, z] for x in xs for y in ys for z in zs], dtype=float)
        uv, _ = self._project_3d(corners, (820, 620))
        edges = [(0, 1), (0, 2), (0, 4), (3, 1), (3, 2), (3, 7), (5, 1), (5, 4), (5, 7), (6, 2), (6, 4), (6, 7)]
        for i, j in edges:
            p0 = _cv_point(uv[i])
            p1 = _cv_point(uv[j])
            cv2.line(canvas, p0, p1, (0, 220, 255), 2, cv2.LINE_AA)

    def _draw_roi_polygon(self, canvas: np.ndarray) -> None:
        points = list(self._roi_polygon)
        if self._roi_mouse is not None and points:
            if self._is_near_polygon_start(self._roi_mouse):
                points.append(points[0])
            else:
                points.append(self._roi_mouse)
        if len(points) >= 2:
            pts = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], False, (0, 220, 255), 2, cv2.LINE_AA)
        for idx, point in enumerate(self._roi_polygon, start=1):
            p = (int(round(point[0])), int(round(point[1])))
            cv2.circle(canvas, p, 5, (0, 220, 255), -1, cv2.LINE_AA)
            cv2.putText(canvas, str(idx), (p[0] + 7, p[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
        if self._roi_mouse is not None and self._is_near_polygon_start(self._roi_mouse):
            p = (int(round(self._roi_polygon[0][0])), int(round(self._roi_polygon[0][1])))
            cv2.circle(canvas, p, 10, (45, 164, 78), 2, cv2.LINE_AA)

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        factor = 1.12 if event.angleDelta().y() > 0 else 1.0 / 1.12
        self._view_zoom = float(np.clip(self._view_zoom * factor, 0.15, 25.0))
        self._render()

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if self._editing_centers and event.button() == Qt.RightButton:
            self.finish_center_editing()
            return
        if self._editing_centers and event.button() == Qt.LeftButton:
            point = self._widget_to_canvas(event.position())
            index = self._nearest_center_index(point) if point is not None else None
            if index is not None:
                self._selected_center_index = index
                self._drag_start = event.position()
                self._drag_mode = "center"
                self._render()
            return
        if self._editing_roi and event.button() == Qt.RightButton:
            self.finish_roi_editing()
            return
        if event.button() == Qt.LeftButton and self._editing_roi:
            point = self._widget_to_canvas(event.position())
            if point is None:
                return
            if self._is_near_polygon_start(point):
                self._finish_roi_polygon()
            else:
                self._roi_polygon.append(point)
                self._roi_mouse = point
                self._render()
            return
        if event.button() == Qt.LeftButton:
            self._drag_start = event.position()
            self._drag_mode = "rotate" if self.view_mode == "3D" else "pan"
            return
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._drag_start = event.position()
            self._drag_mode = "pan"
            return

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._editing_centers and self._drag_mode == "center" and self._drag_start is not None:
            delta = event.position() - self._drag_start
            self._drag_start = event.position()
            self._move_selected_center(self._screen_delta_to_world_delta(delta))
            return
        if self._editing_roi:
            self._roi_mouse = self._widget_to_canvas(event.position())
            self._render()
            return
        if self._drag_start is None:
            return
        delta = event.position() - self._drag_start
        if self._drag_mode == "rotate" and self.view_mode == "3D":
            self._yaw += float(delta.x()) * 0.008
            self._pitch = float(np.clip(self._pitch + float(delta.y()) * 0.008, math.radians(-85.0), math.radians(85.0)))
        elif self._drag_mode == "pan":
            self._screen_pan += np.array([float(delta.x()), float(delta.y())], dtype=float)
        self._drag_start = event.position()
        self._render()

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        del event
        self._drag_start = None
        self._drag_mode = "none"

    def _axis_index(self, name: str) -> int:
        return {"X": 0, "Y": 1, "Z": 2}[name]

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if self._editing_centers and event.key() == Qt.Key_Escape:
            self.finish_center_editing()
            return
        if self._editing_centers:
            if event.key() in (Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4):
                self._selected_center_index = int(event.text()) - 1
                self._render()
                return
            if self._selected_center_index is None:
                self._selected_center_index = 0
            delta = self._keyboard_center_delta(event.key(), event.modifiers())
            if delta is not None:
                self._move_selected_center(delta)
                return
        if self._editing_roi and event.key() == Qt.Key_Escape:
            self.finish_roi_editing()
            return
        if self._editing_roi and event.key() == Qt.Key_Backspace:
            if self._roi_polygon:
                self._roi_polygon.pop()
                self._render()
            return
        super().keyPressEvent(event)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("P2Calib Workbench")
        self._settings = QSettings("P2Calib", "P2CalibWorkbench")
        self.project: Optional[DatasetProject] = None
        self.current_sample: Optional[CalibrationSample] = None
        self.current_result: Optional[CalibrationResult] = None
        self.current_result_source = "Batch Optimized"
        self.preview_sample_id: Optional[str] = None
        self.preview_transform: Optional[np.ndarray] = None
        self.annotation_store = AnnotationStore()
        self.detection_settings = FeatureDetectionSettings()
        # lidar_type and fs_intensity_min are persisted across sessions:
        # switching mid360/fs changes the algorithm, so losing it on restart
        # would silently fall back to the original pipeline.
        stored_lidar_type = str(self._settings.value("detection/lidar_type", "fs"))
        if stored_lidar_type in ("mid360", "fs"):
            self.detection_settings.lidar_type = stored_lidar_type
        try:
            self.detection_settings.fs_intensity_min = float(
                self._settings.value("detection/fs_intensity_min", self.detection_settings.fs_intensity_min)
            )
        except (TypeError, ValueError):
            pass
        for key, attr in (
            ("detection/use_circle_prior", "use_circle_prior"),
            ("detection/use_rect_template", "use_rect_template"),
        ):
            stored = self._settings.value(key, None)
            if stored is not None:
                setattr(self.detection_settings, attr, str(stored).lower() in ("1", "true", "yes"))
        self.pose_spin: Dict[str, QDoubleSpinBox] = {}
        self.roi_spin: Dict[str, QDoubleSpinBox] = {}
        self.pose_step_combo: Optional[QComboBox] = None
        self.optimize_action: Optional[QAction] = None
        self.optimize_button: Optional[QPushButton] = None
        self.evaluate_button: Optional[QPushButton] = None
        self._viewer_buttons: Dict[str, QPushButton] = {}
        self._panel_buttons: Dict[str, QPushButton] = {}
        self._toolbar_actions: Dict[str, QAction] = {}
        self.lidar_type_combo: Optional[QComboBox] = None
        self.circle_prior_checkbox: Optional[QCheckBox] = None
        self.rect_template_checkbox: Optional[QCheckBox] = None
        self._inspector_panel: Optional[QWidget] = None
        self._samples_panel: Optional[QWidget] = None
        self._workflow_dock: Optional[QDockWidget] = None
        self._log_dock: Optional[QDockWidget] = None
        self._panels_button: Optional[QToolButton] = None
        self._refreshing_table = False
        self._active_mode = "idle"
        self._primary_normal_style = (
            "QPushButton { font-weight: 700; background: #0969da; color: white; "
            "border: 1px solid #0969da; border-radius: 4px; padding: 3px 8px; }"
            "QPushButton:disabled { background: #d0d7de; border-color: #d0d7de; color: #6e7781; }"
        )
        self._primary_active_style = (
            "QPushButton { font-weight: 700; background: #bf8700; color: white; "
            "border: 1px solid #bf8700; border-radius: 4px; padding: 3px 8px; }"
        )
        self._secondary_button_style = (
            "QPushButton { background: #f6f8fa; color: #24292f; border: 1px solid #d0d7de; "
            "border-radius: 4px; padding: 2px 7px; }"
            "QPushButton:hover { background: #eef2f6; }"
            "QPushButton:disabled { color: #8c959f; background: #f6f8fa; }"
        )
        self.setStyleSheet(
            "QMainWindow, QWidget { background: #ffffff; color: #24292f; } "
            "QGroupBox { background: #ffffff; border: 1px solid #d0d7de; border-radius: 4px; margin-top: 8px; } "
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 3px; background: #ffffff; } "
            "QTabWidget::pane { border: 1px solid #d0d7de; background: #ffffff; } "
            "QTabBar::tab { background: #f6f8fa; color: #24292f; border: 1px solid #d0d7de; padding: 4px 8px; } "
            "QTabBar::tab:selected { background: #ffffff; border-bottom-color: #ffffff; } "
            "QTableWidget, QTextEdit, QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { "
            "background: #ffffff; color: #24292f; border: 1px solid #d0d7de; selection-background-color: #0969da; selection-color: #ffffff; } "
            "QHeaderView::section { background: #f6f8fa; color: #24292f; border: 1px solid #d0d7de; padding: 3px; } "
            "QScrollArea { background: #ffffff; border: 1px solid #d0d7de; } "
            "QMenu { background: #ffffff; color: #24292f; border: 1px solid #d0d7de; } "
            "QMenu::item:selected { background: #eef6ff; } "
            "QToolBar { background: #ffffff; border: 0; } "
            "QSplitter::handle { background: #d8dee4; } "
            "QSplitter::handle:hover { background: #0969da; }"
        )

        self.sample_table = QTableWidget(0, len(SAMPLE_COLUMNS))
        self.sample_table.setHorizontalHeaderLabels(SAMPLE_COLUMNS)
        self.sample_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.sample_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.sample_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.sample_table.setShowGrid(False)
        self.sample_table.verticalHeader().setVisible(False)
        self.sample_table.currentCellChanged.connect(self.on_current_sample_changed)
        self.sample_table.itemSelectionChanged.connect(self.update_batch_summary)
        self.sample_table.itemChanged.connect(self.on_sample_table_item_changed)
        self.sample_selection_label = QLabel("Highlighted 0 | Included 0 | Ready 0")

        self.image_canvas = ImageCanvas()
        self.image_canvas.roiChanged.connect(self.on_image_roi_changed)
        self.image_canvas.centerMoved.connect(self.on_image_center_moved)
        self.image_canvas.editingFinished.connect(self._clear_active_mode)
        self.cloud_canvas = PointCloudCanvas()
        self.cloud_canvas.roiChanged.connect(self.on_lidar_roi_changed)
        self.cloud_canvas.lidarCenterMoved.connect(self.on_lidar_center_moved)
        self.cloud_canvas.editingFinished.connect(self._clear_active_mode)
        self.projection_label = ImageLabel(
            "Projection unavailable: no valid camera-lidar transform. Finish image and LiDAR detection first or provide an initial pose."
        )
        self.reprojection_error_label = ImageLabel("Estimate a sample pose or run batch optimization to review center reprojection error.")
        self.correspondence_table = QTableWidget(4, len(CORRESPONDENCE_COLUMNS))
        self.correspondence_table.setHorizontalHeaderLabels(CORRESPONDENCE_COLUMNS)
        self.correspondence_table.horizontalHeader().setStretchLastSection(True)
        self.residual_label = QTextEdit()
        self.residual_label.setReadOnly(True)

        self.status_label = QLabel("No dataset loaded.")
        self.status_label.setWordWrap(True)
        self.sample_info_label = QLabel("No sample selected.")
        # This label sits between the top viewers and the diagnostic images.
        # If it wraps or expands vertically, it steals the space needed by the
        # reprojection and projection review panes.
        self.sample_info_label.setWordWrap(False)
        self.sample_info_label.setMinimumHeight(22)
        self.sample_info_label.setMaximumHeight(24)
        self.sample_info_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.sample_info_label.setStyleSheet(
            "QLabel { background: #f6f8fa; border: 1px solid #d0d7de; "
            "border-radius: 4px; padding: 2px 6px; color: #24292f; }"
        )
        self.pose_source_label = QLabel("Pose Source: None")
        self.pose_source_label.setWordWrap(True)
        self.projection_health_label = QLabel("Projection Health: Missing")
        self.projection_health_label.setWordWrap(True)
        self.projection_scope_combo = QComboBox()
        # "Board Only" additionally filters to +-3 cm of the fitted board plane,
        # removing background seen THROUGH the holes whose parallax fakes
        # misalignment in the overlay (judge hole-ring fit with this scope).
        self.projection_scope_combo.addItems(["Target ROI", "Board Only", "Full Cloud", "Centers Only"])
        self.projection_scope_combo.currentTextChanged.connect(self.render_projection_panel)
        self.projection_direction_combo = QComboBox()
        self.projection_direction_combo.addItems(["T_cam_lidar", "Inverse"])
        self.projection_direction_combo.currentTextChanged.connect(self.render_projection_panel)
        self.workflow_label = QLabel("Open an offline dataset to start.")
        self.workflow_label.setWordWrap(True)
        self.batch_summary_label = QLabel("Included Samples: 0\nReady Included: 0\nBlocked Included: 0")
        self.batch_summary_label.setWordWrap(True)
        self.task_state_label = QLabel("Idle")
        self.task_state_label.setWordWrap(True)
        self.task_state_label.setStyleSheet("color: #57606a;")
        self.batch_impact_text = QTextEdit()
        self.batch_impact_text.setReadOnly(True)
        self.primary_action_button = QPushButton("Open Dataset")
        self.primary_action_button.clicked.connect(self.run_primary_action)
        self.include_checkbox = QCheckBox("Include")
        self.include_checkbox.setToolTip("Include this sample in batch optimization.")
        self.include_checkbox.stateChanged.connect(self.on_include_changed)
        self.lock_checkbox = QCheckBox("Lock")
        self.lock_checkbox.setToolTip("Lock this sample against further edits.")
        self.lock_checkbox.stateChanged.connect(self.on_lock_changed)

        self.run_log = QTextEdit()
        self.run_log.setReadOnly(True)

        self._build_toolbar()
        self._build_main_layout()
        self._build_control_panel()
        self._build_run_log()
        self._build_view_menu()
        # Standard edit shortcuts replace the panel Undo/Redo buttons.
        QShortcut(QKeySequence.Undo, self, activated=self.undo)
        QShortcut(QKeySequence.Redo, self, activated=self.redo)
        QShortcut(QKeySequence("Ctrl+Y"), self, activated=self.redo)
        self._fit_window_to_screen()

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Project Toolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        # Only file-level / global actions live up here. Detect/solve/optimize
        # have their homes in the viewers and the workflow panel; duplicating
        # them in the toolbar cost space without adding capability.
        actions = [
            ("Open Dataset", self.open_dataset),
            ("Open Project", self.open_project),
            ("Save Project", self.save_project),
            ("Export Result", self.export_result),
            ("Settings", self.show_settings),
        ]
        for label, handler in actions:
            action = QAction(label, self)
            action.triggered.connect(handler)
            self._toolbar_actions[label] = action
            toolbar.addAction(action)

        # The LiDAR type is shown in the toolbar (not buried in Settings): it
        # changes the hole-extraction algorithm, so it must be visible.
        toolbar.addSeparator()
        toolbar.addWidget(QLabel(" LiDAR: "))
        self.lidar_type_combo = QComboBox()
        self.lidar_type_combo.addItem("MID360 (raster)", "mid360")
        self.lidar_type_combo.addItem("FS (area-array)", "fs")
        self.lidar_type_combo.setToolTip(
            "MID360: original raster-circle pipeline (baseline).\n"
            "FS: adds the radius-prior annulus rim refinement for area-array lidars."
        )
        self.lidar_type_combo.setCurrentIndex(
            max(0, self.lidar_type_combo.findData(self.detection_settings.lidar_type))
        )
        self.lidar_type_combo.currentIndexChanged.connect(self.on_lidar_type_changed)
        toolbar.addWidget(self.lidar_type_combo)
        # Panels toggle menu pinned to the right edge; filled in later once the
        # docks exist (see _build_view_menu).
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        toolbar.addWidget(spacer)
        self._panels_button = QToolButton()
        self._panels_button.setText("Panels")
        self._panels_button.setPopupMode(QToolButton.InstantPopup)
        self._panels_button.setToolTip("Show or hide side panels.")
        toolbar.addWidget(self._panels_button)

    def _fit_window_to_screen(self) -> None:
        # Keep the initial window inside the available desktop and let Qt
        # splitters scale the workbench. Users can still maximize the window
        # manually, but the default no longer exceeds smaller screens.
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1280, 820)
            return
        geometry = screen.availableGeometry()
        margin = 24
        max_width = max(640, geometry.width() - margin)
        max_height = max(520, geometry.height() - margin)
        preferred_width = min(1600, int(geometry.width() * 0.94))
        preferred_height = min(940, int(geometry.height() * 0.90))
        width = min(max(preferred_width, min(980, max_width)), max_width)
        height = min(max(preferred_height, min(680, max_height)), max_height)
        self.resize(width, height)
        self.move(
            geometry.x() + max(0, (geometry.width() - width) // 2),
            geometry.y() + max(0, (geometry.height() - height) // 2),
        )

    def _build_main_layout(self) -> None:
        left = QWidget()
        self._samples_panel = left
        left.setMaximumWidth(165)
        left.setMinimumWidth(100)
        left.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(4, 4, 4, 4)
        left_layout.setSpacing(4)
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        left_title = QLabel("Samples")
        left_title.setStyleSheet("font-weight: 600;")
        title_row.addWidget(left_title)
        title_row.addStretch(1)
        self.select_all_checkbox = QCheckBox("All")
        self.select_all_checkbox.setToolTip("Include / exclude every sample for batch optimization.")
        self.select_all_checkbox.toggled.connect(self.on_select_all_samples)
        title_row.addWidget(self.select_all_checkbox)
        left_layout.addLayout(title_row)
        # Single-column list needs no header row.
        self.sample_table.horizontalHeader().setVisible(False)
        left_layout.addWidget(self.sample_table)
        left_layout.addWidget(self.sample_selection_label)

        top_viewer = QSplitter(Qt.Horizontal)
        image_box = self._viewer_group(
            "Image View",
            self.image_canvas,
            [
                ("ROI", self.start_image_roi_edit),
                ("Centers", self.start_image_center_edit),
                ("Detect", self.detect_image_current),
                ("Refit", self.refit_image_current),
                ("Fit", self.image_canvas.reset_view),
                ("1:1", self.image_canvas.one_to_one),
            ],
        )
        cloud_box = self._viewer_group(
            "Point Cloud View",
            self.cloud_canvas,
            [
                ("ROI", self.start_lidar_roi_edit),
                ("Proj ROI", self.project_roi_from_pose),
                ("Reset", self.reset_lidar_roi_current),
                ("Plane", self.detect_lidar_plane_current),
                ("Holes", self.detect_lidar_current),
                ("Refit", self.refit_lidar_current),
                ("Edit Ctr", self.start_lidar_center_edit),
                ("Fit", self.cloud_canvas.fit_roi),
            ],
            display_controls=[
                ("Fit All", self.cloud_canvas.fit_all),
                ("Color: Intensity", lambda: self.cloud_canvas.set_color_mode("Intensity")),
                ("Color: Height", lambda: self.cloud_canvas.set_color_mode("Height")),
                ("Color: Depth", lambda: self.cloud_canvas.set_color_mode("Depth")),
                ("Color: Plain", lambda: self.cloud_canvas.set_color_mode("Plain")),
            ],
            include_cloud_view=True,
            include_cloud_color=True,
            include_point_size=True,
            include_prior_toggles=True,
        )
        top_viewer.addWidget(image_box)
        top_viewer.addWidget(cloud_box)
        top_viewer.setChildrenCollapsible(False)
        top_viewer.setStretchFactor(0, 1)
        top_viewer.setStretchFactor(1, 1)
        top_viewer.setSizes([640, 640])

        diagnostics = QTabWidget()
        diagnostics.addTab(self.projection_label, "Projection Review")
        diagnostics.addTab(self.correspondence_table, "Error Table")
        diagnostics.addTab(self.batch_impact_text, "Batch Impact")
        diagnostics.addTab(self.residual_label, "Quality Notes")

        inspector = QWidget()
        self._inspector_panel = inspector
        inspector_layout = QVBoxLayout(inspector)
        inspector_layout.setContentsMargins(0, 0, 0, 0)
        inspector_layout.setSpacing(4)
        inspector_layout.addWidget(self.sample_info_label)
        diagnostic_splitter = QSplitter(Qt.Horizontal)
        diagnostic_splitter.setHandleWidth(8)
        diagnostic_splitter.setOpaqueResize(True)
        diagnostic_splitter.addWidget(self._group("Reprojection Error View", self.reprojection_error_label))
        diagnostic_splitter.addWidget(diagnostics)
        diagnostic_splitter.setChildrenCollapsible(False)
        diagnostic_splitter.setStretchFactor(0, 1)
        diagnostic_splitter.setStretchFactor(1, 1)
        diagnostic_splitter.setSizes([700, 700])
        inspector_layout.addWidget(diagnostic_splitter, 1)

        center = QSplitter(Qt.Vertical)
        center.setHandleWidth(8)
        center.setOpaqueResize(True)
        center.addWidget(top_viewer)
        center.addWidget(inspector)
        center.setChildrenCollapsible(False)
        center.setStretchFactor(0, 2)
        center.setStretchFactor(1, 2)
        center.setSizes([440, 360])

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(center)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 5)
        splitter.setSizes([150, 1300])
        self.setCentralWidget(splitter)
        # Refit / Edit Ctr are hidden for now (their workflow role is still
        # being decided); the handlers stay wired so they can be re-enabled by
        # removing entries from this list.
        for key in ("Point Cloud View:Refit", "Point Cloud View:Edit Ctr", "Image View:Refit"):
            button = self._viewer_buttons.get(key)
            if button is not None:
                button.setVisible(False)

    def _group(self, title: str, widget: QWidget) -> QGroupBox:
        group = QGroupBox(title)
        layout = QVBoxLayout(group)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(widget)
        return group

    def _viewer_group(
        self,
        title: str,
        widget: QWidget,
        controls: Sequence[Tuple[str, object]],
        display_controls: Sequence[Tuple[str, object]] = (),
        include_cloud_view: bool = False,
        include_cloud_color: bool = False,
        include_point_size: bool = False,
        include_prior_toggles: bool = False,
    ) -> QGroupBox:
        # Fit/zoom/color controls affect only the viewer surface. Keeping them
        # inside the viewer frame prevents the workflow panel from becoming a
        # catch-all control drawer. The title is intentionally NOT displayed
        # (the content identifies itself); it still namespaces button keys.
        group = QGroupBox()
        layout = QVBoxLayout(group)
        layout.setContentsMargins(5, 2, 5, 5)
        toolbar = QGridLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setHorizontalSpacing(4)
        toolbar.setVerticalSpacing(3)
        for label, handler in controls:
            button = self._button(label, handler, primary=label in {"Detect", "Holes", "Refit"}, compact=True)
            self._viewer_buttons[f"{title}:{label}"] = button
            toolbar.addWidget(button, 0, toolbar.columnCount())
        if display_controls:
            toolbar.addWidget(self._menu_button("More", display_controls), 0, toolbar.columnCount())
        if include_point_size:
            size_combo = self._point_size_combo()
            size_combo.setToolTip("Diagnostic layer point size (px).")
            toolbar.addWidget(size_combo, 0, toolbar.columnCount())
        if include_cloud_view:
            self.cloud_view_combo = QComboBox()
            self.cloud_view_combo.addItems(["3D", "XY", "XZ", "YZ"])
            self.cloud_view_combo.setToolTip("Viewpoint")
            self.cloud_view_combo.currentTextChanged.connect(self.cloud_canvas.set_named_view)
            self.cloud_view_combo.setMaximumWidth(62)
            toolbar.addWidget(self.cloud_view_combo, 0, toolbar.columnCount())
        if include_cloud_color:
            # Color-mode switching moved into the More menu: Fit-to-ROI is used
            # far more often than recoloring, so it gets the toolbar slot.
            toolbar.addWidget(self._layer_menu_button(), 0, toolbar.columnCount())
        if include_prior_toggles:
            # Geometric-prior toggles for LiDAR hole extraction, inline on the
            # same row. Kept in the viewer (not Settings) so the operator can
            # flip them while inspecting the cloud.
            self.circle_prior_checkbox = QCheckBox("Radius")
            self.circle_prior_checkbox.setToolTip(
                "Circle-radius prior: use the board circle_radius when ranking\n"
                "hole candidates and, in FS mode, fit the rim at that radius."
            )
            self.circle_prior_checkbox.setChecked(self.detection_settings.use_circle_prior)
            self.circle_prior_checkbox.toggled.connect(self.on_prior_toggled)
            toolbar.addWidget(self.circle_prior_checkbox, 0, toolbar.columnCount())
            self.rect_template_checkbox = QCheckBox("Rect")
            self.rect_template_checkbox.setToolTip(
                "Rectangle-template prior: require the 4 holes to fit the known\n"
                "hole-center rectangle and project the centers onto it."
            )
            self.rect_template_checkbox.setChecked(self.detection_settings.use_rect_template)
            self.rect_template_checkbox.toggled.connect(self.on_prior_toggled)
            toolbar.addWidget(self.rect_template_checkbox, 0, toolbar.columnCount())
        toolbar.setColumnStretch(toolbar.columnCount(), 1)
        layout.addLayout(toolbar)
        layout.addWidget(widget)
        return group

    def _point_size_combo(self) -> QComboBox:
        combo = QComboBox()
        combo.addItems([str(size) for size in range(1, 6)])
        combo.setCurrentText("1")
        combo.setMaximumWidth(54)
        combo.setToolTip("Diagnostic layer point size.")
        combo.currentTextChanged.connect(lambda text: self.cloud_canvas.set_diagnostic_point_size(int(text)))
        return combo

    def _menu_button(self, label: str, actions: Sequence[Tuple[str, object]]) -> QToolButton:
        button = QToolButton()
        button.setText(label)
        button.setPopupMode(QToolButton.InstantPopup)
        button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        button.setFixedHeight(24)
        button.setStyleSheet("QToolButton { padding: 2px 8px; border: 1px solid #d0d7de; border-radius: 4px; }")
        menu = QMenu(button)
        for action_label, handler in actions:
            action = QAction(action_label, self)
            action.triggered.connect(lambda checked=False, handler=handler: handler())
            menu.addAction(action)
        button.setMenu(menu)
        return button

    def _layer_menu_button(self) -> QToolButton:
        button = QToolButton()
        button.setText("Layers")
        button.setPopupMode(QToolButton.InstantPopup)
        button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        button.setFixedHeight(24)
        button.setStyleSheet("QToolButton { padding: 2px 8px; border: 1px solid #d0d7de; border-radius: 4px; }")
        menu = QMenu(button)
        for layer, label in [
            ("Raw", "Raw cloud"),
            ("ROI", "Target ROI"),
            ("Plane", "Plane inliers"),
            ("Hole Points", "Hole support points"),
            ("Hole Rings", "Fitted hole rings"),
            ("Centers", "Hole centers"),
        ]:
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(True)
            action.toggled.connect(lambda checked, layer=layer: self.cloud_canvas.set_layer_visible(layer, checked))
            menu.addAction(action)
        button.setMenu(menu)
        return button

    def _build_control_panel(self) -> None:
        panel = QWidget()
        panel.setStyleSheet(
            "QGroupBox { margin-top: 8px; font-weight: 600; border: 1px solid #d8dee4; border-radius: 5px; } "
            "QGroupBox::title { subcontrol-origin: margin; left: 6px; padding: 0 3px; } "
            "QDoubleSpinBox, QComboBox { min-height: 20px; }"
        )
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        # status_label / task_state_label / batch_summary_label keep receiving
        # updates but are no longer shown here: free-running text stretches a
        # fixed side panel, and the same information lives in the sample info
        # bar and the Run Log.
        self.primary_action_button.setStyleSheet(self._primary_normal_style)
        self.primary_action_button.setFixedHeight(32)
        layout.addWidget(self.primary_action_button)
        # Compact header: the two per-sample flags share one row, and the two
        # one-line status labels share the next.
        flags_row = QHBoxLayout()
        flags_row.setSpacing(12)
        flags_row.addWidget(self.include_checkbox)
        flags_row.addWidget(self.lock_checkbox)
        flags_row.addStretch(1)
        layout.addLayout(flags_row)
        status_row = QHBoxLayout()
        status_row.setSpacing(12)
        status_row.addWidget(self.pose_source_label)
        status_row.addWidget(self.projection_health_label)
        status_row.addStretch(1)
        layout.addLayout(status_row)
        layout.addWidget(self._projection_group())
        layout.addWidget(self._pose_group())
        layout.addWidget(self._batch_group())
        layout.addWidget(self._workflow_group())
        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        # Panel content is sized to fit; no horizontal scrollbar so narrow
        # docks compress instead of hiding half of every button.
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        dock = QDockWidget("Workflow Panel", self)
        self._workflow_dock = dock
        dock.setWidget(scroll)
        # Wide enough for the two-column button grid: below this the dock
        # cannot be dragged, so buttons are never clipped out of view.
        dock.setMinimumWidth(232)
        dock.setMaximumWidth(280)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

    def _button(self, label: str, handler, primary: bool = False, compact: bool = False) -> QPushButton:
        button = QPushButton(label)
        button.setFixedHeight(24 if compact else 26)
        button.clicked.connect(handler)
        button.setStyleSheet(self._primary_normal_style if primary else self._secondary_button_style)
        # Register control-panel buttons by label so board-type mode can toggle
        # the four-hole-specific ones. Viewer buttons are tracked separately in
        # _viewer_buttons; the labels used here do not collide with those.
        self._panel_buttons.setdefault(label, button)
        if compact:
            button.setMinimumWidth(44)
            button.setMaximumWidth(92)
            button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        else:
            # Allow panel buttons to compress below their text hint: in a
            # narrow dock the grid then shrinks instead of clipping the right
            # column out of view entirely.
            button.setMinimumWidth(56)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        return button

    def _projection_group(self) -> QGroupBox:
        group = QGroupBox("Projection")
        layout = QGridLayout(group)
        layout.setContentsMargins(6, 10, 6, 6)
        layout.setSpacing(4)
        layout.addWidget(QLabel("Scope"), 0, 0)
        layout.addWidget(self.projection_scope_combo, 0, 1)
        layout.addWidget(QLabel("Direction"), 1, 0)
        layout.addWidget(self.projection_direction_combo, 1, 1)
        return group

    def _pose_group(self) -> QGroupBox:
        group = QGroupBox("Pose")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(6, 10, 6, 6)
        layout.setSpacing(4)
        pose_buttons = QGridLayout()
        for idx, (label, handler) in enumerate(
            [
                ("Load Pose", self.load_initial_pose),
                ("Estimate", self.estimate_pose_from_centers),
                ("Dir Check", self.direction_check_current),
            ]
        ):
            pose_buttons.addWidget(self._button(label, handler, label == "Estimate"), idx // 2, idx % 2)
        layout.addLayout(pose_buttons)
        # Manual nudging is rare and its +/- rows are easy to hit by accident,
        # so the whole block lives behind a collapsed disclosure toggle.
        manual_toggle = QToolButton()
        manual_toggle.setText("Manual Adjust")
        manual_toggle.setCheckable(True)
        manual_toggle.setChecked(False)
        manual_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        manual_toggle.setArrowType(Qt.RightArrow)
        manual_toggle.setStyleSheet("QToolButton { border: none; color: #57606a; }")
        layout.addWidget(manual_toggle)
        manual_box = QWidget()
        manual_layout = QVBoxLayout(manual_box)
        manual_layout.setContentsMargins(0, 0, 0, 0)
        manual_layout.setSpacing(4)
        step_row = QHBoxLayout()
        step_row.addWidget(QLabel("Step"))
        self.pose_step_combo = QComboBox()
        self.pose_step_combo.addItems(["0.005", "0.010", "0.050", "0.100"])
        self.pose_step_combo.setCurrentText("0.005")
        self.pose_step_combo.setToolTip("Translation step in meters and rotation step in degrees.")
        step_row.addWidget(self.pose_step_combo)
        manual_layout.addLayout(step_row)
        for key, label, suffix, value_range in [
            ("tx", "X", "m", (-10.0, 10.0)),
            ("ty", "Y", "m", (-10.0, 10.0)),
            ("tz", "Z", "m", (-10.0, 10.0)),
            ("roll", "Roll", "deg", (-180.0, 180.0)),
            ("pitch", "Pitch", "deg", (-180.0, 180.0)),
            ("yaw", "Yaw", "deg", (-180.0, 180.0)),
        ]:
            manual_layout.addLayout(self._pose_nudge_row(key, label, suffix, value_range))
        apply_row = QGridLayout()
        apply_row.addWidget(self._button("Apply Initial", self.apply_pose_to_preview, True), 0, 0)
        apply_row.addWidget(self._button("Reset", self.reset_manual_pose_panel), 0, 1)
        apply_row.addWidget(self._button("Invert", self.invert_manual_pose_panel), 1, 0, 1, 2)
        manual_layout.addLayout(apply_row)
        manual_box.setVisible(False)

        def _toggle_manual(checked: bool) -> None:
            manual_box.setVisible(checked)
            manual_toggle.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)

        manual_toggle.toggled.connect(_toggle_manual)
        layout.addWidget(manual_box)
        return group

    def _pose_nudge_row(self, key: str, label: str, suffix: str, value_range: Tuple[float, float]) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(3)
        row.addWidget(QLabel(label))
        row.addWidget(self._button("-", lambda key=key: self.nudge_manual_pose(key, -1), compact=True))
        spin = QDoubleSpinBox()
        spin.setRange(value_range[0], value_range[1])
        spin.setDecimals(4)
        spin.setSuffix(f" {suffix}")
        spin.setSingleStep(0.005)
        spin.valueChanged.connect(self.update_manual_pose_preview)
        spin.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.pose_spin[key] = spin
        row.addWidget(spin)
        row.addWidget(self._button("+", lambda key=key: self.nudge_manual_pose(key, 1), compact=True))
        return row

    def _batch_group(self) -> QGroupBox:
        # One Batch group: detection fan-outs on top, then the include-set
        # helpers, then solve/optimize. No prose captions or running summaries
        # here - long text belongs in the Run Log, not a fixed side panel.
        group = QGroupBox("Batch")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(6, 10, 6, 6)
        layout.setSpacing(4)
        grid = QGridLayout()
        grid.setSpacing(4)
        grid.addWidget(self._button("Mark Ready", self.mark_included_ready, True), 0, 0, 1, 2)
        grid.addWidget(self._button("Detect Sel", self.detect_selected), 1, 0)
        grid.addWidget(self._button("Detect All", self.detect_all), 1, 1)
        grid.addWidget(self._button("Image (All)", self.detect_image_all), 2, 0)
        grid.addWidget(self._button("LiDAR (All)", self.detect_lidar_all), 2, 1)
        proj_all_btn = self._button("Proj ROI (All)", self.project_roi_all)
        proj_all_btn.setToolTip(
            "Project the current extrinsic's board region into every checked sample\n"
            "that has NO successful LiDAR detection (good frames are never touched).\n"
            "Iterative loop: annotate 1 frame - Solve - Proj ROI (All) - LiDAR (All)\n"
            "- Mark Ready - Optimize - Proj ROI (All) again for the remaining failures."
        )
        grid.addWidget(proj_all_btn, 3, 0)
        grid.addWidget(self._button("Reset ROI (All)", self.reset_lidar_roi_all), 3, 1)
        grid.addWidget(self._button("Solve", self.solve_current_sample), 4, 0)
        self.evaluate_button = QPushButton("Evaluate")
        self.evaluate_button.clicked.connect(self.evaluate_batch)
        self.evaluate_button.setFixedHeight(26)
        self.evaluate_button.setStyleSheet(self._secondary_button_style)
        grid.addWidget(self.evaluate_button, 4, 1)
        layout.addLayout(grid)
        self.optimize_button = QPushButton("Optimize")
        self.optimize_button.setToolTip("Batch-optimize over the included (checked) samples.")
        self.optimize_button.setEnabled(False)
        self.optimize_button.clicked.connect(self.optimize_included)
        self.optimize_button.setFixedHeight(28)
        self.optimize_button.setStyleSheet(self._primary_normal_style)
        layout.addWidget(self.optimize_button)
        return group

    def _workflow_group(self) -> QGroupBox:
        group = QGroupBox("Workflow")
        layout = QVBoxLayout(group)
        layout.addWidget(self.workflow_label)
        return group

    def _build_run_log(self) -> None:
        log_dock = QDockWidget("Run Log", self)
        self._log_dock = log_dock
        log_dock.setWidget(self.run_log)
        self.addDockWidget(Qt.BottomDockWidgetArea, log_dock)

    def _build_view_menu(self) -> None:
        # Every secondary panel toggles from the toolbar's Panels button (one
        # row, no separate menu bar). Docks contribute their native toggle
        # actions; splitter children get explicit checkable actions. The docks
        # keep only the move grip - no per-panel close/float buttons, so a
        # panel can never be "lost", only collapsed from here.
        menu = QMenu(self._panels_button)
        for label, panel in (("Samples", self._samples_panel), ("Diagnostics", self._inspector_panel)):
            if panel is None:
                continue
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(True)
            action.toggled.connect(lambda checked, p=panel: p.setVisible(checked))
            menu.addAction(action)
        for dock, label in ((self._workflow_dock, "Workflow"), (self._log_dock, "Run Log")):
            if dock is None:
                continue
            dock.setFeatures(QDockWidget.DockWidgetMovable)
            action = dock.toggleViewAction()
            action.setText(label)
            menu.addAction(action)
        self._panels_button.setMenu(menu)

    def log(self, message: str) -> None:
        self.run_log.append(message)

    def show_error(self, title: str, message: str) -> None:
        QMessageBox.critical(self, title, message)
        self.log(f"ERROR: {message}")

    def _set_busy(self, message: str) -> None:
        # Some calibration steps are quick but still block Qt repainting long
        # enough to feel unresponsive. Updating the task label, cursor, and
        # primary button before the work starts gives immediate feedback.
        self.task_state_label.setText(message)
        self.task_state_label.setStyleSheet("color: #bf8700; font-weight: 700;")
        self.primary_action_button.setEnabled(False)
        self.primary_action_button.setText(message)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()

    def _clear_busy(self) -> None:
        QApplication.restoreOverrideCursor()
        self.task_state_label.setText("Idle")
        self.task_state_label.setStyleSheet("color: #57606a;")
        self.primary_action_button.setEnabled(True)
        self.primary_action_button.setStyleSheet(self._primary_normal_style)
        if self.current_sample:
            self.primary_action_button.setText(self._next_action_label(self.current_sample))

    def _settings_existing_path(self, key: str) -> Optional[Path]:
        value = self._settings.value(key, "", type=str)
        if not value:
            return None
        path = Path(value).expanduser()
        return path if path.exists() else None

    def _dialog_directory(self, *candidates: object) -> str:
        for candidate in candidates:
            if candidate is None:
                continue
            if isinstance(candidate, Path):
                path = candidate.expanduser()
            elif isinstance(candidate, str) and candidate.strip():
                path = Path(candidate).expanduser()
            else:
                continue
            if path.exists():
                return str(path if path.is_dir() else path.parent)
        return str(Path.home())

    def _remember_path(self, key: str, path: Path) -> None:
        self._settings.setValue(key, str(path.expanduser()))
        self._settings.sync()

    def _dataset_dialog_directory(self) -> str:
        return self._dialog_directory(
            self.project.dataset_root if self.project else None,
            self._settings_existing_path("browser/last_dataset_root"),
            self._settings_existing_path("browser/last_project_path"),
        )

    def _project_dialog_directory(self) -> str:
        return self._dialog_directory(
            self.project.project_path if self.project and self.project.project_path else None,
            self._settings_existing_path("browser/last_project_path"),
            self._settings_existing_path("browser/last_dataset_root"),
        )

    def _pose_dialog_directory(self) -> str:
        return self._dialog_directory(
            self._settings_existing_path("browser/last_pose_path"),
            self.project.dataset_root if self.project else None,
            self._settings_existing_path("browser/last_dataset_root"),
        )

    def _export_dialog_directory(self) -> str:
        return self._dialog_directory(
            self._settings_existing_path("browser/last_export_root"),
            self.current_result.output_dir if self.current_result and self.current_result.output_dir else None,
            self.project.dataset_root if self.project else None,
            self._settings_existing_path("browser/last_dataset_root"),
        )

    def _set_active_mode(self, mode: str, message: str) -> None:
        self._active_mode = mode
        self.task_state_label.setText(message)
        self.task_state_label.setStyleSheet("color: #9a6700; font-weight: 700;")
        self.primary_action_button.setText(message)
        self.primary_action_button.setStyleSheet(self._primary_active_style)
        self._refresh_viewer_button_styles()

    def _clear_active_mode(self) -> None:
        self._active_mode = "idle"
        self.task_state_label.setText("Idle")
        self.task_state_label.setStyleSheet("color: #57606a;")
        self.primary_action_button.setStyleSheet(self._primary_normal_style)
        if self.current_sample:
            self.primary_action_button.setText(self._next_action_label(self.current_sample))
        self._refresh_viewer_button_styles()

    def _refresh_viewer_button_styles(self) -> None:
        active = {
            "image_roi": "Image View:ROI",
            "image_centers": "Image View:Centers",
            "lidar_roi": "Point Cloud View:ROI",
            "lidar_center": "Point Cloud View:Edit Ctr",
        }.get(self._active_mode)
        for key, button in self._viewer_buttons.items():
            is_primary = key.endswith(":Detect") or key.endswith(":Holes") or key.endswith(":Refit")
            if key == active:
                button.setStyleSheet(self._primary_active_style)
            else:
                button.setStyleSheet(self._primary_normal_style if is_primary else self._secondary_button_style)

    def show_settings(self) -> None:
        settings = self.detection_settings
        dialog = QDialog(self)
        dialog.setWindowTitle("Detection Settings")
        layout = QVBoxLayout(dialog)
        form = QFormLayout()

        # LiDAR type is chosen from the main toolbar; the dialog only carries
        # the numeric tuning parameters.
        fs_intensity = self._settings_spin(settings.fs_intensity_min, 0.0, 255.0, 5.0, "")
        fs_intensity.setDecimals(1)
        fs_intensity.setToolTip(
            "FS only: annulus points inside the rim with intensity below this are "
            "rejected as mixed-pixel bleed. 0 disables the gate."
        )
        form.addRow("FS intensity min", fs_intensity)

        min_markers = QSpinBox()
        min_markers.setRange(1, 4)
        min_markers.setValue(settings.min_aruco_markers)
        form.addRow("Min ArUco markers", min_markers)

        image_search = self._settings_spin(settings.image_hole_search_scale, 0.80, 2.50, 0.05, " x")
        image_fit_error = self._settings_spin(settings.image_hole_max_fit_error_px, 1.00, 30.00, 0.50, " px")
        image_center_drift = self._settings_spin(settings.image_hole_max_center_drift_scale, 0.05, 0.80, 0.05, " x")
        image_axis_error = self._settings_spin(settings.image_hole_max_axis_error, 0.05, 0.80, 0.05, "")
        image_support = QSpinBox()
        image_support.setRange(5, 1000)
        image_support.setValue(settings.image_hole_min_support_pixels)
        voxel = self._settings_spin(settings.lidar_voxel_size, 0.002, 0.050, 0.001, " m")
        plane = self._settings_spin(settings.lidar_plane_distance_threshold, 0.002, 0.050, 0.001, " m")
        iterations = QSpinBox()
        iterations.setRange(50, 3000)
        iterations.setSingleStep(50)
        iterations.setValue(settings.lidar_ransac_iterations)
        max_points = QSpinBox()
        max_points.setRange(10000, 500000)
        max_points.setSingleStep(10000)
        max_points.setValue(settings.lidar_max_points)
        radius_min = self._settings_spin(settings.lidar_circle_radius_min_scale, 0.20, 1.00, 0.05, " x")
        radius_max = self._settings_spin(settings.lidar_circle_radius_max_scale, 1.00, 2.50, 0.05, " x")
        pattern = self._settings_spin(settings.lidar_circle_pattern_max_score, 0.50, 8.00, 0.10, "")
        support_abs = self._settings_spin(settings.lidar_ring_support_abs_threshold, 0.003, 0.080, 0.001, " m")
        support_scale = self._settings_spin(settings.lidar_ring_support_radius_scale, 0.05, 0.80, 0.02, " x")
        min_support = QSpinBox()
        min_support.setRange(3, 200)
        min_support.setValue(settings.lidar_min_hole_support_points)

        for label, widget in [
            ("Image hole search scale", image_search),
            ("Image hole max fit error", image_fit_error),
            ("Image hole max center drift", image_center_drift),
            ("Image hole max axis error", image_axis_error),
            ("Image hole min support", image_support),
            ("LiDAR voxel size", voxel),
            ("Plane distance threshold", plane),
            ("Plane RANSAC iterations", iterations),
            ("Max ROI points", max_points),
            ("Circle min radius scale", radius_min),
            ("Circle max radius scale", radius_max),
            ("Pattern max score", pattern),
            ("Ring support abs tol", support_abs),
            ("Ring support radius scale", support_scale),
            ("Min hole support points", min_support),
        ]:
            form.addRow(label, widget)
        layout.addLayout(form)
        hint = QLabel("Settings apply the next time you click Detect or Refit. They do not change the extrinsic solver.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(
            lambda: self._load_detection_settings_widgets(
                self._default_detection_settings(),
                fs_intensity,
                min_markers,
                image_search,
                image_fit_error,
                image_center_drift,
                image_axis_error,
                image_support,
                voxel,
                plane,
                iterations,
                max_points,
                radius_min,
                radius_max,
                pattern,
                support_abs,
                support_scale,
                min_support,
            )
        )
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.Accepted:
            return
        self.detection_settings = FeatureDetectionSettings(
            # lidar_type and the prior toggles live in the toolbar / Point
            # Cloud View, not this dialog; carry them over unchanged.
            lidar_type=self.detection_settings.lidar_type,
            fs_intensity_min=float(fs_intensity.value()),
            use_circle_prior=self.detection_settings.use_circle_prior,
            use_rect_template=self.detection_settings.use_rect_template,
            min_aruco_markers=int(min_markers.value()),
            image_hole_search_scale=float(image_search.value()),
            image_hole_max_fit_error_px=float(image_fit_error.value()),
            image_hole_max_center_drift_scale=float(image_center_drift.value()),
            image_hole_max_axis_error=float(image_axis_error.value()),
            image_hole_min_support_pixels=int(image_support.value()),
            lidar_voxel_size=float(voxel.value()),
            lidar_plane_distance_threshold=float(plane.value()),
            lidar_ransac_iterations=int(iterations.value()),
            lidar_max_points=int(max_points.value()),
            lidar_circle_radius_min_scale=float(radius_min.value()),
            lidar_circle_radius_max_scale=float(radius_max.value()),
            lidar_circle_pattern_max_score=float(pattern.value()),
            lidar_ring_support_abs_threshold=float(support_abs.value()),
            lidar_ring_support_radius_scale=float(support_scale.value()),
            lidar_min_hole_support_points=int(min_support.value()),
        )
        self._settings.setValue("detection/fs_intensity_min", self.detection_settings.fs_intensity_min)
        self.log("Detection settings updated. Click Detect or Refit to apply them.")

    def _settings_spin(self, value: float, minimum: float, maximum: float, step: float, suffix: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(4)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.setSuffix(suffix)
        return spin

    def _load_detection_settings_widgets(
        self,
        settings: FeatureDetectionSettings,
        fs_intensity: QDoubleSpinBox,
        min_markers: QSpinBox,
        image_search: QDoubleSpinBox,
        image_fit_error: QDoubleSpinBox,
        image_center_drift: QDoubleSpinBox,
        image_axis_error: QDoubleSpinBox,
        image_support: QSpinBox,
        voxel: QDoubleSpinBox,
        plane: QDoubleSpinBox,
        iterations: QSpinBox,
        max_points: QSpinBox,
        radius_min: QDoubleSpinBox,
        radius_max: QDoubleSpinBox,
        pattern: QDoubleSpinBox,
        support_abs: QDoubleSpinBox,
        support_scale: QDoubleSpinBox,
        min_support: QSpinBox,
    ) -> None:
        fs_intensity.setValue(settings.fs_intensity_min)
        min_markers.setValue(settings.min_aruco_markers)
        image_search.setValue(settings.image_hole_search_scale)
        image_fit_error.setValue(settings.image_hole_max_fit_error_px)
        image_center_drift.setValue(settings.image_hole_max_center_drift_scale)
        image_axis_error.setValue(settings.image_hole_max_axis_error)
        image_support.setValue(settings.image_hole_min_support_pixels)
        voxel.setValue(settings.lidar_voxel_size)
        plane.setValue(settings.lidar_plane_distance_threshold)
        iterations.setValue(settings.lidar_ransac_iterations)
        max_points.setValue(settings.lidar_max_points)
        radius_min.setValue(settings.lidar_circle_radius_min_scale)
        radius_max.setValue(settings.lidar_circle_radius_max_scale)
        pattern.setValue(settings.lidar_circle_pattern_max_score)
        support_abs.setValue(settings.lidar_ring_support_abs_threshold)
        support_scale.setValue(settings.lidar_ring_support_radius_scale)
        min_support.setValue(settings.lidar_min_hole_support_points)

    def _default_detection_settings(self) -> FeatureDetectionSettings:
        settings = FeatureDetectionSettings()
        if self.project:
            settings.min_aruco_markers = int(self.project.board.min_detected_markers)
        return settings

    def run_primary_action(self) -> None:
        sample = self.current_sample
        if not self.project:
            self.open_dataset()
        elif sample is None:
            return
        elif not sample.annotation.has_image_detection():
            self.detect_image_current()
        elif not sample.annotation.has_lidar_detection():
            self.detect_lidar_current()
        elif sample.annotation.provisional_transform is None:
            self.estimate_pose_from_centers()
        elif sample.annotation.status != STATUS_READY:
            self.mark_sample_ready()
        else:
            self.optimize_included()

    def _parse_transform_file(self, path: Path) -> np.ndarray:
        text = path.read_text(encoding="utf-8")
        data = None
        if path.suffix.lower() in (".yaml", ".yml", ".json", ".txt"):
            try:
                data = yaml.safe_load(text)
            except Exception:
                data = None
        if isinstance(data, dict):
            if "T_cam_lidar" in data:
                transform = np.asarray(data["T_cam_lidar"], dtype=float)
                if transform.shape == (4, 4):
                    return transform
            if "Rcl" in data and "Pcl" in data:
                transform = np.eye(4, dtype=float)
                transform[:3, :3] = np.asarray(data["Rcl"], dtype=float).reshape(3, 3)
                transform[:3, 3] = np.asarray(data["Pcl"], dtype=float).reshape(3)
                return transform
            if "transform" in data:
                transform = np.asarray(data["transform"], dtype=float)
                if transform.shape == (4, 4):
                    return transform
        rcl_match = re.search(r"Rcl\s*:\s*\[([^\]]+)\]", text, flags=re.DOTALL)
        pcl_match = re.search(r"Pcl\s*:\s*\[([^\]]+)\]", text, flags=re.DOTALL)
        if rcl_match and pcl_match:
            r_values = [
                float(x)
                for x in re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", rcl_match.group(1))
            ]
            p_values = [
                float(x)
                for x in re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", pcl_match.group(1))
            ]
            if len(r_values) == 9 and len(p_values) == 3:
                transform = np.eye(4, dtype=float)
                transform[:3, :3] = np.asarray(r_values, dtype=float).reshape(3, 3)
                transform[:3, 3] = np.asarray(p_values, dtype=float)
                return transform
        numbers = [float(x) for x in re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", text)]
        if len(numbers) >= 16:
            transform = np.asarray(numbers[:16], dtype=float).reshape(4, 4)
            return transform
        raise ValueError(f"Could not parse a 4x4 transform from {path}")

    def load_initial_pose(self) -> None:
        project = self.project
        if not project:
            self.show_error("Load Pose Failed", "No dataset is loaded.")
            return
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Load Initial Pose",
            self._pose_dialog_directory(),
            "Pose Files (*.yaml *.yml *.json *.txt);;All Files (*)",
        )
        if not filename:
            return
        try:
            transform = self._parse_transform_file(Path(filename))
        except Exception as exc:
            self.show_error("Load Pose Failed", str(exc))
            return
        self._remember_path("browser/last_pose_path", Path(filename))
        targets = self.selected_samples() or ([self.current_sample] if self.current_sample else [])
        targets = [sample for sample in targets if sample is not None and not sample.annotation.locked]
        if not targets:
            self.show_error("Load Pose Failed", "No editable sample is selected.")
            return
        self.annotation_store.push(project.samples)
        for sample in targets:
            sample.annotation.initial_transform = transform.tolist()
            sample.annotation.message = f"Loaded initial pose from {filename}."
        self._load_pose_spins(transform)
        self.refresh_sample_table()
        self.render_current_sample()

    def _load_pose_spins(self, transform: np.ndarray) -> None:
        roll, pitch, yaw = matrix_to_euler_xyz(transform[:3, :3])
        values = {
            "tx": float(transform[0, 3]),
            "ty": float(transform[1, 3]),
            "tz": float(transform[2, 3]),
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
        }
        for key, value in values.items():
            if key in self.pose_spin:
                self.pose_spin[key].blockSignals(True)
                self.pose_spin[key].setValue(value)
                self.pose_spin[key].blockSignals(False)

    def _pose_values_from_transform(self, transform: np.ndarray) -> Dict[str, float]:
        roll, pitch, yaw = matrix_to_euler_xyz(transform[:3, :3])
        return {
            "tx": float(transform[0, 3]),
            "ty": float(transform[1, 3]),
            "tz": float(transform[2, 3]),
            "roll": float(roll),
            "pitch": float(pitch),
            "yaw": float(yaw),
        }

    def _pose_transform_from_spins(self) -> Optional[np.ndarray]:
        if not all(key in self.pose_spin for key in ("tx", "ty", "tz", "roll", "pitch", "yaw")):
            return None
        transform = np.eye(4, dtype=float)
        transform[:3, :3] = euler_xyz_to_matrix(
            self.pose_spin["roll"].value(),
            self.pose_spin["pitch"].value(),
            self.pose_spin["yaw"].value(),
        )
        transform[:3, 3] = [
            self.pose_spin["tx"].value(),
            self.pose_spin["ty"].value(),
            self.pose_spin["tz"].value(),
        ]
        return transform

    def nudge_manual_pose(self, key: str, direction: int) -> None:
        if key not in self.pose_spin:
            return
        step = float(self.pose_step_combo.currentText()) if self.pose_step_combo else 0.005
        self.pose_spin[key].setValue(self.pose_spin[key].value() + direction * step)

    def update_manual_pose_preview(self) -> None:
        sample = self.current_sample
        project = self.project
        transform = self._pose_transform_from_spins()
        if not sample or not project or transform is None:
            return
        self.preview_sample_id = sample.sample_id
        self.preview_transform = transform
        rows = sample_reprojection_rows(sample, transform, project.camera)
        errors = [float(row["pixel_error"]) for row in rows if np.isfinite(float(row["pixel_error"]))]
        if errors:
            self.task_state_label.setText(
                f"Manual Preview: mean {float(np.mean(errors)):.2f}px, max {float(np.max(errors)):.2f}px"
            )
            self.task_state_label.setStyleSheet("color: #9a6700; font-weight: 700;")
        sample_info = self._sample_info_text(sample)
        self.sample_info_label.setText(sample_info)
        self.sample_info_label.setToolTip(sample_info)
        self.render_projection_panel()
        self.render_reprojection_error_panel()
        self.populate_correspondence_table()

    def reset_manual_pose_panel(self) -> None:
        sample = self.current_sample
        if not sample:
            return
        old_preview_id, old_preview_transform = self.preview_sample_id, self.preview_transform
        self.preview_sample_id, self.preview_transform = None, None
        transform, _ = self.best_transform_for_sample(sample)
        self.preview_sample_id, self.preview_transform = old_preview_id, old_preview_transform
        if transform is None:
            transform = np.asarray(sample.annotation.initial_transform, dtype=float)
        self._load_pose_spins(np.asarray(transform, dtype=float))
        self.update_manual_pose_preview()

    def invert_manual_pose_panel(self) -> None:
        transform = self._pose_transform_from_spins()
        if transform is None:
            return
        try:
            inverse = np.linalg.inv(transform)
        except np.linalg.LinAlgError:
            self.show_error("Invert Pose Failed", "The current manual pose is singular.")
            return
        self._load_pose_spins(inverse)
        self.update_manual_pose_preview()

    def estimate_pose_from_centers(self) -> None:
        sample = self.current_sample
        if not sample:
            self.show_error("Estimate Pose Failed", "No sample is selected.")
            return
        if not sample.annotation.has_required_centers():
            self.show_error("Estimate Pose Failed", "Four image centers and four LiDAR centers are required.")
            return
        self.log(f"{sample.sample_id}: estimating sample pose")
        self._set_busy("Estimating Pose...")
        try:
            self.update_provisional_transform(sample)
            sample.annotation.status = STATUS_POSE_ESTIMATED
            sample.annotation.message = "Sample pose estimated from the current four center correspondences."
            rows = sample_reprojection_rows(sample, np.asarray(sample.annotation.provisional_transform, dtype=float), self.project.camera) if self.project else []
            errors = [float(row["pixel_error"]) for row in rows if np.isfinite(float(row["pixel_error"]))]
            if errors:
                self.log(
                    f"{sample.sample_id}: sample pose done, mean={float(np.mean(errors)):.3f} px, "
                    f"rmse={float(np.sqrt(np.mean(np.asarray(errors) ** 2))):.3f} px, max={float(np.max(errors)):.3f} px"
                )
            self.refresh_sample_table()
            self.render_current_sample()
        finally:
            self._clear_busy()

    def solve_current_sample(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            self.show_error("Solve Current Sample Failed", "No sample is selected.")
            return
        errors = self._single_sample_solve_blockers(sample)
        if errors:
            self.show_error("Solve Current Sample Failed", "\n".join(errors))
            return
        self._set_busy("Solving Current Sample...")
        try:
            self.current_result = self._solve_samples_result([sample])
            self.current_result_source = f"Single Sample {sample.sample_id}"
            output_dir = self._single_result_root(project.dataset_root, sample.sample_id)
            export_result(project, self.current_result, output_dir, detection_settings=self.detection_settings)
            self.update_provisional_transform(sample)
            sample.annotation.message = "Single-sample calibration solved and exported."
            stats = batch_error_stats([sample], np.asarray(self.current_result.transform, dtype=float), project.camera)
            self.log(
                f"{sample.sample_id}: single-sample solve exported to {output_dir} | "
                f"3D RMSE {self.current_result.rmse_m:.6f} m | mean reprojection {stats['mean_px']:.3f} px"
            )
            self._remember_path("browser/last_export_root", output_dir.parent)
            self.refresh_sample_table()
            self.render_current_sample()
        except Exception as exc:
            self.show_error("Solve Current Sample Failed", str(exc))
        finally:
            self._clear_busy()

    def _single_sample_solve_blockers(self, sample: CalibrationSample) -> List[str]:
        blockers: List[str] = []
        if not sample.valid:
            blockers.append(f"Sample {sample.sample_id} is invalid: {sample.validation_message}.")
        if len(sample.annotation.image_centers_cam) != 4:
            blockers.append(f"Sample {sample.sample_id}: expected 4 image centers.")
        if len(sample.annotation.lidar_centers) != 4:
            blockers.append(f"Sample {sample.sample_id}: expected 4 LiDAR centers.")
        return blockers

    def _single_result_root(self, dataset_root: Path, sample_id: str) -> Path:
        root = default_result_root(dataset_root)
        return root.with_name(f"{root.name}_{sample_id}_single")

    def _solve_center_points(self, lidar: np.ndarray, camera: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        """Closed-form (SVD / Kabsch) rigid alignment of LiDAR to camera centers."""
        return solve_rigid_transform(lidar, camera)

    def _solve_samples_transform(self, samples: Sequence[CalibrationSample]) -> Tuple[np.ndarray, float, np.ndarray]:
        lidar = np.asarray([point for sample in samples for point in sample.annotation.lidar_centers], dtype=float)
        camera = np.asarray([point for sample in samples for point in sample.annotation.image_centers_cam], dtype=float)
        return self._solve_center_points(lidar, camera)

    def _solve_samples_result(self, samples: Sequence[CalibrationSample]) -> CalibrationResult:
        # Build one rigid transform from all current center correspondences.
        # This intentionally accepts a single sample: four non-coplanar-ish
        # center pairs are enough for a deterministic SVD pose, while the UI
        # labels it separately from a multi-sample batch result.
        transform, rmse, residuals = self._solve_samples_transform(samples)
        return CalibrationResult(
            transform=transform.tolist(),
            rmse_m=rmse,
            residuals_m=[float(x) for x in residuals],
            sample_ids=[sample.sample_id for sample in samples],
        )

    def direction_check_current(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            self.show_error("Direction Check Failed", "No sample is selected.")
            return
        transform, source = self.best_transform_for_sample(sample)
        if transform is None:
            self.show_error("Direction Check Failed", "No transform is available for the selected sample.")
            return
        try:
            current = self._projection_metrics(sample, transform)
            inverse = self._projection_metrics(sample, np.linalg.inv(transform))
        except Exception as exc:
            self.show_error("Direction Check Failed", str(exc))
            return
        message = (
            f"Pose source: {source}\n"
            f"Current transform: visible={current[0]}, center_error={self._fmt_metric(current[1])} px\n"
            f"Inverse transform: visible={inverse[0]}, center_error={self._fmt_metric(inverse[1])} px\n"
        )
        if inverse[0] > current[0] * 2 and (not np.isfinite(current[1]) or inverse[1] < current[1]):
            message += "\nThe inverse direction looks more plausible. Check whether the loaded pose is T_lidar_cam instead of T_cam_lidar."
        QMessageBox.information(self, "Direction Check", message)
        self.log(message.replace("\n", " | "))

    def _fmt_metric(self, value: float) -> str:
        return "nan" if not np.isfinite(value) else f"{value:.3f}"

    def open_dataset(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Open Offline Dataset", self._dataset_dialog_directory())
        if not directory:
            return
        try:
            root = Path(directory)
            target = root / DEFAULT_PROJECT_FILENAME
            # If this dataset was processed before, a sibling project file holds
            # the ROIs and detections. Restore it instead of starting from an
            # empty default state that would force the operator to redraw ROIs.
            # A corrupt or stale project file falls back to a fresh scan. A
            # legacy project file is read but never overwritten.
            saved = target if target.exists() else root / LEGACY_PROJECT_FILENAME
            restored = False
            if saved.exists():
                try:
                    self.project = load_project(saved, dataset_root=root)
                    restored = True
                except Exception as exc:
                    self.log(f"Warning: could not restore {saved.name} ({exc}); loading the dataset fresh.")
                    self.project = scan_dataset(root)
            else:
                self.project = scan_dataset(root)
            # Keep Save Project (and auto-save on close) pointed at the in-folder
            # project file so the next Open Dataset finds it automatically.
            self.project.project_path = target
            self._sync_detection_settings_with_project()
            self.current_result = None
            self.current_result_source = "Batch Optimized"
            self.preview_sample_id = None
            self.preview_transform = None
            self.annotation_store = AnnotationStore()
            self.refresh_sample_table()
            for warning in self.project.warnings:
                self.log(f"Warning: {warning}")
            if restored:
                saved_roi = sum(
                    1 for s in self.project.samples
                    if s.annotation.lidar_roi or s.annotation.image_roi_quad
                )
                self.log(
                    f"Loaded offline dataset and restored saved results from {saved.name} "
                    f"({saved_roi}/{len(self.project.samples)} samples have a saved ROI): {self.project.dataset_root}"
                )
            else:
                self.log(f"Loaded offline dataset: {self.project.dataset_root}")
            self._remember_path("browser/last_dataset_root", self.project.dataset_root)
        except Exception as exc:
            self.show_error("Open Dataset Failed", str(exc))

    def open_project(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open Project", self._project_dialog_directory(), "P2Calib Project (*.json)"
        )
        if not filename:
            return
        try:
            self.project = load_project(Path(filename))
            self._sync_detection_settings_with_project()
            self.current_result = None
            self.current_result_source = "Batch Optimized"
            self.preview_sample_id = None
            self.preview_transform = None
            self.annotation_store = AnnotationStore()
            self.refresh_sample_table()
            self.log(f"Opened project: {filename}")
            self._remember_path("browser/last_project_path", Path(filename))
            self._remember_path("browser/last_dataset_root", self.project.dataset_root)
        except Exception as exc:
            self.show_error("Open Project Failed", str(exc))

    def _sync_detection_settings_with_project(self) -> None:
        self.detection_settings.min_aruco_markers = self._default_detection_settings().min_aruco_markers

    def save_project(self) -> None:
        if not self.project:
            self.show_error("Save Project Failed", "No dataset is loaded.")
            return
        default = self.project.project_path or (self.project.dataset_root / DEFAULT_PROJECT_FILENAME)
        filename, _ = QFileDialog.getSaveFileName(self, "Save Project", str(default), "P2Calib Project (*.json)")
        if not filename:
            return
        try:
            save_project(self.project, Path(filename))
            self.log(f"Saved project: {filename}")
            self._remember_path("browser/last_project_path", Path(filename))
            self._remember_path("browser/last_dataset_root", self.project.dataset_root)
        except Exception as exc:
            self.show_error("Save Project Failed", str(exc))

    def _autosave_project(self) -> None:
        # Persist the current ROIs and detections to the in-folder project file
        # so Open Dataset restores them next time. Best-effort: never block or
        # raise, and skip empty/never-loaded projects.
        project = self.project
        if not project or not project.samples:
            return
        target = project.project_path or (project.dataset_root / DEFAULT_PROJECT_FILENAME)
        try:
            save_project(project, Path(target))
            self.log(f"Auto-saved results to {target}")
        except Exception as exc:
            self.log(f"Warning: auto-save to {target} failed: {exc}")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._autosave_project()
        super().closeEvent(event)

    def refresh_sample_table(self) -> None:
        self._refreshing_table = True
        current_id = self.current_sample.sample_id if self.current_sample else None
        self.sample_table.setRowCount(0)
        if not self.project:
            self._refreshing_table = False
            return
        for row, sample in enumerate(self.project.samples):
            self.sample_table.insertRow(row)
            item = QTableWidgetItem(f"{sample.sample_id}\n● {sample.annotation.status}")
            item.setData(Qt.UserRole, sample.sample_id)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if sample.annotation.included else Qt.Unchecked)
            item.setForeground(status_color(sample.annotation.status))
            item.setToolTip("Checkbox = include in batch optimization")
            self.sample_table.setItem(row, 0, item)
            self.sample_table.setRowHeight(row, 42)
        self.sample_table.setColumnWidth(0, 148)
        self._refreshing_table = False
        if self.project.samples:
            target_row = 0
            if current_id:
                for idx, sample in enumerate(self.project.samples):
                    if sample.sample_id == current_id:
                        target_row = idx
                        break
            self.sample_table.setCurrentCell(target_row, 0)
        self.update_batch_summary()

    def _projection_status(self, sample: CalibrationSample) -> str:
        transform, source = self.best_transform_for_sample(sample)
        return source if transform is not None else "Unavailable"

    def on_current_sample_changed(self, current_row: int, current_col: int, previous_row: int, previous_col: int) -> None:
        del current_col, previous_row, previous_col
        if not self.project or current_row < 0 or current_row >= len(self.project.samples):
            return
        self.current_sample = self.project.samples[current_row]
        self.render_current_sample()

    def on_select_all_samples(self, checked: bool) -> None:
        if not self.project:
            return
        for sample in self.project.samples:
            if sample.annotation.locked:
                continue
            sample.annotation.included = bool(checked)
            sample.annotation.set_status_from_centers()
        self.log(f"{'Included' if checked else 'Excluded'} all unlocked samples.")
        self.refresh_sample_table()
        self.render_current_sample()

    def on_sample_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._refreshing_table or item.column() != 0 or not self.project:
            return
        sample = self.project.sample_by_id(item.data(Qt.UserRole))
        if not sample:
            return
        sample.annotation.included = item.checkState() == Qt.Checked
        if sample.annotation.included and sample.annotation.status == STATUS_EXCLUDED:
            sample.annotation.set_status_from_centers()
        self.refresh_sample_table()
        self.render_current_sample()

    def selected_samples(self) -> List[CalibrationSample]:
        if not self.project:
            return []
        rows = sorted({idx.row() for idx in self.sample_table.selectionModel().selectedRows()})
        if not rows and self.sample_table.currentRow() >= 0:
            rows = [self.sample_table.currentRow()]
        return [self.project.samples[row] for row in rows if 0 <= row < len(self.project.samples)]

    def included_samples(self) -> List[CalibrationSample]:
        if not self.project:
            return []
        return [sample for sample in self.project.samples if sample.annotation.included]

    def render_current_sample(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        self.include_checkbox.blockSignals(True)
        self.lock_checkbox.blockSignals(True)
        self.include_checkbox.setChecked(sample.annotation.included)
        self.lock_checkbox.setChecked(sample.annotation.locked)
        self.include_checkbox.blockSignals(False)
        self.lock_checkbox.blockSignals(False)
        self._load_roi_spins(sample)
        pose_transform, _ = self.best_transform_for_sample(sample)
        self._load_pose_spins(np.asarray(pose_transform if pose_transform is not None else sample.annotation.initial_transform, dtype=float))
        self.status_label.setText(f"{sample.sample_id}: {sample.annotation.status} | {sample.annotation.message or sample.validation_message}")
        sample_info = self._sample_info_text(sample)
        self.sample_info_label.setText(sample_info)
        self.sample_info_label.setToolTip(sample_info)
        self.primary_action_button.setText(self._next_action_label(sample))
        try:
            if sample.image_path:
                image = draw_image_features(sample.image_path, sample, project.camera)
                self.image_canvas.set_cv_image(image, sample.annotation.image_centers_uv, sample.annotation.image_roi_quad)
            else:
                self.image_canvas.show_message("Missing image file.")
            self.cloud_canvas.set_project_sample(project, sample)
            self.render_projection_panel()
            self.render_reprojection_error_panel()
            self.populate_correspondence_table()
            self.update_workflow_label()
            self.update_batch_summary()
        except Exception as exc:
            self.log(f"Render failed for {sample.sample_id}: {exc}")

    def on_lidar_type_changed(self, _index: int = 0) -> None:
        if self.lidar_type_combo is None:
            return
        value = self.lidar_type_combo.currentData()
        if value not in ("mid360", "fs") or value == self.detection_settings.lidar_type:
            return
        self.detection_settings.lidar_type = str(value)
        self._settings.setValue("detection/lidar_type", self.detection_settings.lidar_type)
        self.log(f"LiDAR type set to {self.detection_settings.lidar_type}.")

    def on_prior_toggled(self, _checked: bool = False) -> None:
        if self.circle_prior_checkbox is None or self.rect_template_checkbox is None:
            return
        self.detection_settings.use_circle_prior = self.circle_prior_checkbox.isChecked()
        self.detection_settings.use_rect_template = self.rect_template_checkbox.isChecked()
        self._settings.setValue("detection/use_circle_prior", self.detection_settings.use_circle_prior)
        self._settings.setValue("detection/use_rect_template", self.detection_settings.use_rect_template)
        self.log(
            f"LiDAR priors: circle radius {'on' if self.detection_settings.use_circle_prior else 'off'}, "
            f"rect template {'on' if self.detection_settings.use_rect_template else 'off'}."
        )

    def _sample_info_text(self, sample: CalibrationSample) -> str:
        ann = sample.annotation
        transform, source = self.best_transform_for_sample(sample)
        health = self.projection_health(sample, transform, None) if transform is not None else "Missing"
        fit_errors = self._lidar_fit_errors(sample)
        fit_text = f"{np.mean(fit_errors) * 1000.0:.1f} mm" if fit_errors else "n/a"
        return (
            f"{sample.sample_id} | {ann.status} | "
            f"Img {ann.image_feature_source} | LiDAR {ann.lidar_feature_source} | "
            f"ArUco {len(ann.aruco_markers)}/4 | "
            f"Image {len(ann.image_centers_cam)}/4 | "
            f"LiDAR {len(ann.lidar_centers)}/4 | "
            f"Plane {ann.lidar_plane_inliers} inliers | "
            f"Hole fit {fit_text} | "
            f"Pose {source} | Projection {health}"
        )

    def _feature_source_for_detection(self, previous_source: str, has_roi: bool, force_refit: bool = False) -> str:
        if force_refit or previous_source != FEATURE_SOURCE_NONE or has_roi:
            return FEATURE_SOURCE_REFIT
        return FEATURE_SOURCE_DETECTED

    def _lidar_fit_errors(self, sample: CalibrationSample) -> List[float]:
        errors: List[float] = []
        for hole in sample.annotation.lidar_holes:
            value = hole.get("fit_error_m")
            if isinstance(value, (int, float)) and np.isfinite(float(value)):
                errors.append(float(value))
        return errors

    def _has_manual_override(self, sample: CalibrationSample) -> bool:
        manual_sources = (
            FEATURE_SOURCE_MANUAL_OVERRIDE,
            FEATURE_SOURCE_NUMERIC_OVERRIDE,
        )
        return (
            sample.annotation.image_feature_source in manual_sources
            or sample.annotation.lidar_feature_source in manual_sources
        )

    def _measurement_quality_lines(self, sample: CalibrationSample) -> List[str]:
        ann = sample.annotation
        fit_errors = self._lidar_fit_errors(sample)
        support_counts = [
            len(hole.get("support_points", []))
            for hole in ann.lidar_holes
            if isinstance(hole.get("support_points", []), list)
        ]
        lines = [
            "Measurement Quality",
            f"Image source: {ann.image_feature_source}",
            f"LiDAR source: {ann.lidar_feature_source}",
            f"Manual edits: {ann.manual_edit_count}",
            f"ArUco markers: {len(ann.aruco_markers)}/4",
            f"Image hole outlines: {len(ann.image_hole_circles)}/4",
            f"LiDAR plane inliers: {ann.lidar_plane_inliers}",
            f"LiDAR filtered points: {ann.lidar_filtered_points}",
        ]
        image_fit_status = [str(circle.get("status", "n/a")) for circle in ann.image_hole_circles]
        if image_fit_status:
            ok_count = sum(1 for status in image_fit_status if status == "OK")
            lines.append(f"Image local ellipse fit: {ok_count}/{len(image_fit_status)} OK")
            weak_reasons = [
                f"C{idx}: {circle.get('reject_reason')}"
                for idx, circle in enumerate(ann.image_hole_circles, start=1)
                if circle.get("status") == "Weak" and circle.get("reject_reason")
            ]
            if weak_reasons:
                lines.append("Image local fit warnings: " + "; ".join(weak_reasons))
        if fit_errors:
            lines.append(
                f"LiDAR hole fit: mean {float(np.mean(fit_errors)) * 1000.0:.1f} mm | "
                f"max {float(np.max(fit_errors)) * 1000.0:.1f} mm"
            )
        else:
            lines.append("LiDAR hole fit: unavailable")
        if support_counts:
            lines.append(f"LiDAR hole support points: {', '.join(str(v) for v in support_counts)}")
        if self._has_manual_override(sample):
            lines += [
                "Warning: manual overrides are for last-resort review.",
                "Do not tune centers only to reduce this sample's reprojection error; prefer ROI + refit and batch/holdout validation.",
            ]
        return lines

    def _next_action_label(self, sample: CalibrationSample) -> str:
        if not sample.annotation.has_image_detection():
            return "Detect Camera Features"
        if not sample.annotation.has_lidar_detection():
            return "Detect LiDAR Holes"
        if sample.annotation.provisional_transform is None:
            return "Estimate Sample Pose"
        if sample.annotation.status != STATUS_READY:
            return "Mark Sample Ready"
        return "Optimize"

    def _load_roi_spins(self, sample: CalibrationSample) -> None:
        if not self.project:
            return
        roi = dict(self.project.board.lidar_roi)
        if sample.annotation.lidar_roi:
            roi.update(sample.annotation.lidar_roi)
        for key, spin in self.roi_spin.items():
            spin.blockSignals(True)
            spin.setValue(float(roi.get(key, 0.0)))
            spin.blockSignals(False)

    def _current_lidar_roi(self, sample: CalibrationSample) -> Dict[str, float]:
        roi = dict(self.project.board.lidar_roi) if self.project else {}
        if sample.annotation.lidar_roi:
            roi.update({key: float(value) for key, value in sample.annotation.lidar_roi.items()})
        return {key: float(roi.get(key, 0.0)) for key in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")}

    def show_lidar_roi_dialog(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        if sample.annotation.locked:
            self.show_error("Edit LiDAR ROI Failed", "The selected sample is locked.")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("LiDAR ROI Values")
        layout = QVBoxLayout(dialog)
        form = QFormLayout()
        spins: Dict[str, QDoubleSpinBox] = {}
        for key, value in self._current_lidar_roi(sample).items():
            spin = QDoubleSpinBox()
            spin.setRange(-100.0, 100.0)
            spin.setDecimals(4)
            spin.setSingleStep(0.05)
            spin.setSuffix(" m")
            spin.setValue(value)
            spins[key] = spin
            form.addRow(key, spin)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.Accepted:
            return
        self.annotation_store.push(project.samples)
        sample.annotation.lidar_roi = {key: float(spin.value()) for key, spin in spins.items()}
        sample.annotation.message = "LiDAR target crop ROI updated from numeric controls."
        if not sample.annotation.has_lidar_detection():
            sample.annotation.status = STATUS_LIDAR_ROI_READY
        self.refresh_sample_table()
        self.render_current_sample()

    def start_image_roi_edit(self) -> None:
        if not self.current_sample:
            return
        self.image_canvas.set_roi_editing()
        self._set_active_mode("image_roi", "Drawing Image ROI")
        self.log("Image ROI edit mode enabled. Left-click board corners, close at the first point, or right-click/Esc to cancel.")

    def start_image_center_edit(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        if sample.annotation.locked:
            self.show_error("Edit Image Centers Failed", "The selected sample is locked.")
            return
        self.annotation_store.push(project.samples, only=[sample])
        self.image_canvas.set_center_editing()
        self._set_active_mode("image_centers", "Editing Image Centers")
        self.log("Image center edit mode enabled. Click or press 1-4 to select a center; use arrow keys for fine nudging.")

    def on_image_roi_changed(self, roi: list) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project or sample.annotation.locked:
            return
        self.annotation_store.push(project.samples, only=[sample])
        sample.annotation.image_roi_quad = [[float(x), float(y)] for x, y in roi]
        self._clear_image_feature_layers(sample)
        sample.annotation.message = "Image board quadrilateral ROI updated."
        sample.annotation.status = STATUS_IMAGE_ROI_READY
        self.refresh_sample_table()
        self.render_current_sample()
        self._clear_active_mode()

    def on_image_center_moved(self, index: int, point: list) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project or sample.annotation.locked:
            return
        if not (0 <= index < len(sample.annotation.image_centers_uv)):
            return
        old_point = np.asarray(sample.annotation.image_centers_uv[index], dtype=float)
        new_point = np.asarray([float(point[0]), float(point[1])], dtype=float)
        sample.annotation.image_centers_uv[index] = [float(point[0]), float(point[1])]
        if index < len(sample.annotation.image_hole_circles):
            self._move_image_hole_overlay(sample.annotation.image_hole_circles[index], new_point - old_point)
        sample.annotation.manual_edit_count += 1
        sample.annotation.image_feature_source = FEATURE_SOURCE_MANUAL_OVERRIDE
        sample.annotation.status = STATUS_NEEDS_REVIEW
        sample.annotation.message = (
            "Image pixel center manually overridden for review overlay only. "
            "Run Detect/Refit to update solver-side camera centers."
        )
        transform, _ = self.best_transform_for_sample(sample)
        if transform is not None:
            sample.annotation.residuals_px = center_reprojection_errors_px(sample, transform, project.camera)
        # Avoid a full point-cloud redraw while the user is nudging centers.
        # The image canvas already owns the live marker overlay; only the
        # dependent diagnostic widgets need to refresh.
        self.status_label.setText(f"{sample.sample_id}: {sample.annotation.status} | {sample.annotation.message}")
        sample_info = self._sample_info_text(sample)
        self.sample_info_label.setText(sample_info)
        self.sample_info_label.setToolTip(sample_info)
        self.render_projection_panel()
        self.render_reprojection_error_panel()
        self.populate_correspondence_table()
        self.update_workflow_label()
        self.update_batch_summary()

    def _move_image_hole_overlay(self, circle: Dict[str, object], delta: np.ndarray) -> None:
        circle["u"] = float(circle.get("u", 0.0)) + float(delta[0])
        circle["v"] = float(circle.get("v", 0.0)) + float(delta[1])
        contour = np.asarray(circle.get("contour_uv", []), dtype=float)
        if contour.ndim == 2 and contour.shape[1] == 2 and len(contour):
            circle["contour_uv"] = (contour + delta.reshape(1, 2)).tolist()

    def start_lidar_roi_edit(self) -> None:
        sample = self.current_sample
        if not sample:
            return
        refine = bool(sample.annotation.lidar_roi)
        self.cloud_canvas.set_roi_editing(True, refine=refine)
        self._set_active_mode("lidar_roi", "Editing LiDAR ROI")
        self.log(
            "LiDAR ROI edit mode enabled. Close a polygon to apply and exit. "
            "Switch views and click ROI again to refine the existing crop."
        )

    def _extrinsic_for_roi_projection(self) -> Tuple[Optional[np.ndarray], str]:
        """Best available T_cam_lidar for seeding a new sample's LiDAR ROI."""
        if self.current_result is not None:
            return np.asarray(self.current_result.transform, dtype=float), self.current_result_source
        if self.project:
            ready_pose = None
            any_pose = None
            for s in self.project.samples:
                if s.annotation.provisional_transform is None:
                    continue
                if s.annotation.status in (STATUS_READY, STATUS_OPTIMIZED) and ready_pose is None:
                    ready_pose = (np.asarray(s.annotation.provisional_transform, dtype=float), f"sample {s.sample_id} pose")
                if any_pose is None:
                    any_pose = (np.asarray(s.annotation.provisional_transform, dtype=float), f"sample {s.sample_id} pose")
            if ready_pose is not None:
                return ready_pose
            if any_pose is not None:
                return any_pose
        sample = self.current_sample
        if sample is not None and not is_identity_transform(sample.annotation.initial_transform):
            return np.asarray(sample.annotation.initial_transform, dtype=float), "initial pose"
        return None, ""

    def project_roi_from_pose(self) -> None:
        """Seed this sample's LiDAR ROI by projecting the board location through
        an already-solved extrinsic, so the operator only fine-tunes the crop
        instead of drawing it from scratch."""
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        if sample.annotation.locked:
            self.show_error("Project ROI Failed", "The selected sample is locked.")
            return
        transform, source = self._extrinsic_for_roi_projection()
        if transform is None:
            self.show_error(
                "Project ROI Failed",
                "No extrinsic available yet. Solve one sample (Estimate/Solve Current) or run Optimize Included first.",
            )
            return
        error = self._project_roi_core(sample, transform, source)
        if error:
            self.show_error("Project ROI Failed", error)
            return
        self.log(f"{sample.sample_id}: LiDAR ROI projected from {source}; fine-tune with ROI if needed.")
        self.refresh_sample_table()
        self.render_current_sample()

    def _project_roi_core(self, sample: CalibrationSample, transform, source: str,
                          push_undo: bool = True) -> Optional[str]:
        """Project the board location through `transform` into this sample's
        LiDAR frame and seed its ROI. Returns an error string, or None on
        success. Shared by the single-frame and batch Proj ROI actions."""
        project = self.project
        # Board location in this frame comes from the camera-side detection.
        centers_cam = np.asarray(sample.annotation.image_centers_cam, dtype=float)
        if centers_cam.shape != (4, 3):
            if not sample.image_path:
                return "Sample has no image."
            result = detect_image_features(
                sample.image_path, project.camera, project.board,
                sample.annotation.image_roi_quad, self.detection_settings,
            )
            if not result.ok or len(result.centers_cam) != 4:
                return (
                    f"Camera-side hole detection failed on this frame ({result.message}). "
                    "Run image Detect (draw an image ROI if needed) first."
                )
            centers_cam = np.asarray(result.centers_cam, dtype=float)
        t_lc = np.linalg.inv(np.asarray(transform, dtype=float))
        centers_lidar = (t_lc[:3, :3] @ centers_cam.T).T + t_lc[:3, 3]
        margin = 0.40  # covers board border beyond the hole rectangle + extrinsic error
        lo = centers_lidar.min(axis=0) - margin
        hi = centers_lidar.max(axis=0) + margin
        if push_undo:
            self.annotation_store.push(project.samples, only=[sample])
        sample.annotation.lidar_roi = {
            "x_min": float(lo[0]), "x_max": float(hi[0]),
            "y_min": float(lo[1]), "y_max": float(hi[1]),
            "z_min": float(lo[2]), "z_max": float(hi[2]),
        }
        self._clear_lidar_feature_layers(sample)
        sample.annotation.message = f"LiDAR ROI projected from {source}."
        sample.annotation.status = STATUS_LIDAR_ROI_READY
        return None

    def project_roi_all(self) -> None:
        """One-click batch Proj ROI: apply the current
        extrinsic to every checked, unlocked sample that is not already Ready,
        seeding its LiDAR ROI. Failures are logged per frame and skipped."""
        project = self.project
        if not project:
            return
        transform, source = self._extrinsic_for_roi_projection()
        if transform is None:
            self.show_error(
                "Proj ROI (All) Failed",
                "No extrinsic available yet. Solve one annotated sample first "
                "(Estimate/Solve Current or Optimize Included).",
            )
            return
        # Iterative-refinement targeting: frames whose
        # LiDAR detection already succeeded are left untouched, so after the
        # first rough pass the operator can Optimize on the good frames and
        # re-project ONLY the failed ones through the refined extrinsic.
        eligible = [
            sample for sample in project.samples
            if sample.valid
            # auto_excluded frames were unchecked BY the failed detection -
            # they are exactly what the next projection round must fix, so
            # they stay in the loop. Manual unchecks stay excluded.
            and (sample.annotation.included or sample.annotation.auto_excluded)
            and not sample.annotation.locked
            and sample.annotation.status not in (STATUS_READY, STATUS_OPTIMIZED)
        ]
        targets = [s for s in eligible if not s.annotation.has_lidar_detection()]
        skipped_good = len(eligible) - len(targets)
        if not targets and eligible:
            # Everything already detects - re-projecting would wipe those
            # detections, so ask before forcing a full redo.
            answer = QMessageBox.question(
                self, "Proj ROI (All)",
                f"All {len(eligible)} eligible samples already have LiDAR detections.\n"
                "Re-project anyway? This clears their detections and re-seeds the ROI\n"
                "from the current extrinsic (use after the extrinsic improved a lot).",
            )
            if answer != QMessageBox.Yes:
                return
            targets = eligible
            skipped_good = 0
        if not targets:
            self.log("Proj ROI (All): no eligible samples (checked, unlocked, not Ready).")
            return
        if skipped_good:
            self.log(
                f"Proj ROI (All): {skipped_good} samples already detect 4/4 and are kept; "
                f"re-projecting the {len(targets)} without a LiDAR detection."
            )
        # One undo entry for the whole batch (not one per frame), and a modal
        # progress dialog: frames without a cached camera detection run image
        # detection, so 200+ samples take minutes - the operator needs
        # progress and a working Cancel instead of a frozen window.
        self.annotation_store.push(project.samples)
        progress = QProgressDialog("Projecting LiDAR ROI...", "Cancel", 0, len(targets), self)
        progress.setWindowTitle("Proj ROI (All)")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        done, failed, cancelled = 0, [], False
        for i, sample in enumerate(targets):
            progress.setValue(i)
            progress.setLabelText(
                f"Projecting LiDAR ROI  {i + 1}/{len(targets)}  ({sample.sample_id})"
            )
            QApplication.processEvents()
            if progress.wasCanceled():
                cancelled = True
                break
            error = self._project_roi_core(sample, transform, source, push_undo=False)
            if error:
                failed.append(sample.sample_id)
                self.log(f"{sample.sample_id}: Proj ROI skipped - {error}")
            else:
                done += 1
        progress.setValue(len(targets))
        progress.deleteLater()
        self.refresh_sample_table()
        self.render_current_sample()
        summary = f"Proj ROI (All): projected {done}/{len(targets)} from {source}"
        if cancelled:
            summary += f" (cancelled after {done + len(failed)})"
        if failed:
            summary += f"; failed: {', '.join(failed[:6])}" + (" ..." if len(failed) > 6 else "")
        self.log(summary)
        self.statusBar().showMessage(summary, 8000)

    def _reset_lidar_roi(self, sample: CalibrationSample) -> None:
        sample.annotation.lidar_roi = None
        self._clear_lidar_feature_layers(sample)
        sample.annotation.message = "LiDAR ROI reset."
        sample.annotation.set_status_from_centers()

    def reset_lidar_roi_current(self) -> None:
        sample = self.current_sample
        if not sample or not self.project:
            return
        if sample.annotation.locked:
            self.show_error("Reset ROI Failed", "The selected sample is locked.")
            return
        self.annotation_store.push(self.project.samples)
        self._reset_lidar_roi(sample)
        self.log(f"{sample.sample_id}: LiDAR ROI reset.")
        self.refresh_sample_table()
        self.render_current_sample()

    def reset_lidar_roi_all(self) -> None:
        if not self.project:
            return
        editable = [s for s in self.project.samples if not s.annotation.locked]
        if not editable:
            return
        reply = QMessageBox.question(
            self,
            "Reset All LiDAR ROIs",
            f"Clear the LiDAR ROI (and LiDAR detections) of {len(editable)} sample(s)? Locked samples are skipped.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        self.annotation_store.push(self.project.samples)
        for sample in editable:
            self._reset_lidar_roi(sample)
        self.log(f"LiDAR ROI reset on {len(editable)} sample(s).")
        self.refresh_sample_table()
        self.render_current_sample()

    def start_lidar_center_edit(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        if sample.annotation.locked:
            self.show_error("Edit LiDAR Centers Failed", "The selected sample is locked.")
            return
        if len(sample.annotation.lidar_centers) != 4:
            self.show_error("Edit LiDAR Centers Failed", "Detect four LiDAR hole centers before manual center editing.")
            return
        self.annotation_store.push(project.samples, only=[sample])
        self.cloud_canvas.set_center_editing(True)
        self._set_active_mode("lidar_center", "Editing LiDAR Centers")
        self.log(
            f"{sample.sample_id}: LiDAR center edit mode enabled. "
            "Click a center, drag it, or use arrow keys; motion is constrained to the fitted hole plane."
        )

    def on_lidar_center_moved(self, index: int, point: list) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project or sample.annotation.locked:
            return
        if not (0 <= index < len(sample.annotation.lidar_centers)):
            return
        old_point = np.asarray(sample.annotation.lidar_centers[index], dtype=float)
        new_point = np.asarray(point, dtype=float)
        if new_point.shape != (3,):
            return
        sample.annotation.lidar_centers[index] = [float(v) for v in new_point]
        hole = self._lidar_hole_for_center_index(sample, index)
        if hole is not None:
            self._move_lidar_hole_overlay(hole, new_point - old_point)
        sample.annotation.manual_edit_count += 1
        sample.annotation.lidar_feature_source = FEATURE_SOURCE_MANUAL_OVERRIDE
        sample.annotation.message = f"LiDAR center H{index + 1} manually adjusted on the fitted plane."
        sample.annotation.status = STATUS_NEEDS_REVIEW
        if sample.annotation.has_required_centers():
            self.update_provisional_transform(sample)
        transform, _ = self.best_transform_for_sample(sample)
        if transform is not None:
            sample.annotation.residuals_px = center_reprojection_errors_px(sample, transform, project.camera)
        self.status_label.setText(f"{sample.sample_id}: {sample.annotation.status} | {sample.annotation.message}")
        sample_info = self._sample_info_text(sample)
        self.sample_info_label.setText(sample_info)
        self.sample_info_label.setToolTip(sample_info)
        self.render_projection_panel()
        self.render_reprojection_error_panel()
        self.populate_correspondence_table()
        self.update_workflow_label()
        self.update_batch_summary()

    def _lidar_hole_for_center_index(self, sample: CalibrationSample, index: int) -> Optional[Dict[str, object]]:
        for hole in sample.annotation.lidar_holes:
            try:
                hole_id = int(hole.get("id", -1))
            except (TypeError, ValueError):
                hole_id = -1
            if hole_id == index + 1:
                return hole
        return sample.annotation.lidar_holes[index] if 0 <= index < len(sample.annotation.lidar_holes) else None

    def _move_lidar_hole_overlay(self, hole: Dict[str, object], delta: np.ndarray) -> None:
        center = np.asarray(hole.get("center", []), dtype=float)
        if center.shape == (3,):
            hole["center"] = (center + delta).tolist()
        ring = np.asarray(hole.get("ring_points", []), dtype=float)
        if ring.ndim == 2 and ring.shape[1] == 3 and len(ring):
            hole["ring_points"] = (ring + delta.reshape(1, 3)).tolist()

    def on_lidar_roi_changed(self, roi: dict) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project or sample.annotation.locked:
            return
        self.annotation_store.push(project.samples, only=[sample])
        sample.annotation.lidar_roi = {key: float(value) for key, value in roi.items()}
        self._clear_lidar_feature_layers(sample)
        sample.annotation.message = "LiDAR target crop ROI updated."
        sample.annotation.status = STATUS_LIDAR_ROI_READY
        selected_count = getattr(self.cloud_canvas, "_last_roi_selected_count", 0)
        if selected_count:
            self.log(f"{sample.sample_id}: LiDAR ROI updated from current view polygon ({selected_count} selected points).")
        self.refresh_sample_table()
        self.render_current_sample()

    def apply_lidar_roi_from_spins(self) -> None:
        if not self.roi_spin:
            self.show_lidar_roi_dialog()
            return
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        if sample.annotation.locked:
            self.show_error("Apply LiDAR ROI Failed", "The selected sample is locked.")
            return
        self.annotation_store.push(project.samples, only=[sample])
        sample.annotation.lidar_roi = {key: float(spin.value()) for key, spin in self.roi_spin.items()}
        self._clear_lidar_feature_layers(sample)
        sample.annotation.message = "LiDAR target crop ROI updated from numeric controls."
        sample.annotation.status = STATUS_LIDAR_ROI_READY
        self.refresh_sample_table()
        self.render_current_sample()

    def detect_current(self) -> None:
        sample = self.current_sample
        if not sample:
            self.show_error("Detect Current Failed", "No sample is selected.")
            return
        self._detect_samples([sample], image=True, lidar=True)

    def detect_selected(self) -> None:
        samples = self.selected_samples()
        if not samples:
            self.show_error("Detect Selected Failed", "No samples are selected.")
            return
        self._detect_samples(samples, image=True, lidar=True)

    def detect_image_all(self) -> None:
        project = self.project
        if not project or not project.samples:
            self.show_error("Batch Image Detection Failed", "No dataset is loaded.")
            return
        self._detect_samples(project.samples, image=True, lidar=False, show_progress=True)

    def detect_lidar_all(self) -> None:
        project = self.project
        if not project or not project.samples:
            self.show_error("Batch LiDAR Fitting Failed", "No dataset is loaded.")
            return
        self._detect_samples(project.samples, image=False, lidar=True, show_progress=True)

    def detect_all(self) -> None:
        project = self.project
        if not project or not project.samples:
            self.show_error("Batch Detection Failed", "No dataset is loaded.")
            return
        self._detect_samples(project.samples, image=True, lidar=True, show_progress=True)

    def detect_image_current(self) -> None:
        sample = self.current_sample
        if not sample:
            self.show_error("Detect Camera Features Failed", "No sample is selected.")
            return
        self._detect_samples([sample], image=True, lidar=False)

    def refit_image_current(self) -> None:
        sample = self.current_sample
        if not sample:
            self.show_error("Refit Camera Features Failed", "No sample is selected.")
            return
        if not sample.annotation.image_roi_quad and not sample.annotation.has_image_detection():
            self.show_error(
                "Refit Camera Features Failed",
                "Draw an image ROI or run Detect once before using Refit.",
            )
            return
        self._detect_samples([sample], image=True, lidar=False, force_refit=True)

    def detect_lidar_current(self) -> None:
        sample = self.current_sample
        if not sample:
            self.show_error("Detect LiDAR Holes Failed", "No sample is selected.")
            return
        self._detect_samples([sample], image=False, lidar=True)

    def refit_lidar_current(self) -> None:
        sample = self.current_sample
        if not sample:
            self.show_error("Refit LiDAR Holes Failed", "No sample is selected.")
            return
        if not sample.annotation.lidar_roi and not sample.annotation.has_lidar_detection():
            self.show_error(
                "Refit LiDAR Holes Failed",
                "Draw a LiDAR ROI or run Holes once before using Refit.",
            )
            return
        self._detect_samples([sample], image=False, lidar=True, force_refit=True)

    def detect_lidar_plane_current(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project or not sample.cloud_path:
            self.show_error("Detect Plane Failed", "No valid sample is selected.")
            return
        if sample.annotation.locked:
            self.show_error("Detect Plane Failed", "The selected sample is locked.")
            return
        self.annotation_store.push(project.samples, only=[sample])
        self._set_busy("Detecting Plane...")
        try:
            result = detect_lidar_features(
                sample.cloud_path,
                project.board,
                sample.annotation.lidar_roi,
                self.detection_settings,
            )
            self._apply_lidar_result(sample, result, include_centers=False)
            if sample.annotation.lidar_plane_inliers > 0:
                sample.annotation.status = STATUS_PLANE_READY if not sample.annotation.has_lidar_detection() else STATUS_LIDAR_DETECTED
            else:
                sample.annotation.status = STATUS_NEEDS_REVIEW
            sample.annotation.message = f"Plane check: {result.message}"
            self.log(f"{sample.sample_id}: {sample.annotation.message}")
            self.refresh_sample_table()
            self.render_current_sample()
        except Exception as exc:
            self.show_error("Detect Plane Failed", str(exc))
        finally:
            self._clear_busy()

    def _detect_samples(
        self,
        samples: Sequence[CalibrationSample],
        image: bool,
        lidar: bool,
        force_refit: bool = False,
        show_progress: bool = False,
    ) -> None:
        project = self.project
        if not project:
            self.show_error("Detection Failed", "No dataset is loaded.")
            return
        editable = [sample for sample in samples if sample.valid and not sample.annotation.locked]
        if not editable:
            self.show_error("Detection Failed", "No editable valid sample is selected.")
            return
        if image and lidar:
            busy_label = "Refitting Image + LiDAR..." if force_refit else "Detecting Image + LiDAR..."
        elif image:
            busy_label = "Refitting Image..." if force_refit else "Detecting Image..."
        else:
            busy_label = "Refitting LiDAR..." if force_refit else "Detecting LiDAR..."
        self._set_busy(busy_label)
        self.annotation_store.push(project.samples)
        # A batch over every loaded sample can load dozens of clouds and run
        # RANSAC plane/circle fits, which blocks Qt long enough to feel frozen.
        # A modal QProgressDialog with a Cancel button reports per-sample
        # progress and lets the operator stop early. Single-sample calls keep
        # the previous lightweight busy behavior (show_progress stays False).
        total = len(editable)
        progress: Optional[QProgressDialog] = None
        if show_progress and total > 1:
            progress = QProgressDialog(busy_label, "Cancel", 0, total, self)
            progress.setWindowTitle("Batch Detection")
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(0)
            progress.setAutoClose(False)
            progress.setAutoReset(False)
            progress.setValue(0)
            QApplication.processEvents()
        image_ok = 0
        lidar_ok = 0
        failed = 0
        processed = 0
        cancelled = False
        try:
            for index, sample in enumerate(editable):
                if progress is not None:
                    if progress.wasCanceled():
                        cancelled = True
                        break
                    progress.setLabelText(f"{busy_label}\n({index + 1}/{total})  {sample.sample_id}")
                    progress.setValue(index)
                    QApplication.processEvents()
                if not sample.image_path or not sample.cloud_path:
                    sample.annotation.status = STATUS_FAILED
                    sample.annotation.message = sample.validation_message
                    failed += 1
                    continue
                try:
                    if image and lidar:
                        image_result, lidar_result = detect_sample_features(
                            sample.image_path,
                            sample.cloud_path,
                            project.camera,
                            project.board,
                            sample.annotation.lidar_roi,
                            sample.annotation.image_roi_quad,
                            self.detection_settings,
                        )
                        self._apply_image_result(sample, image_result, force_refit=force_refit)
                        self._apply_lidar_result(sample, lidar_result, force_refit=force_refit)
                        sample.annotation.message = f"{image_result.message} {lidar_result.message}".strip()
                        # image_result.ok already requires >= settings.min_aruco_markers
                        # markers plus a solved board pose and four image centers; do
                        # not add a stricter all-four-markers requirement here, so a
                        # good fit with a partially detected board still reaches Pose
                        # Estimated instead of being forced into Needs Review.
                        image_complete = image_result.ok
                        self._finish_detection_status(sample, image_complete, lidar_result.ok)
                        image_ok += int(image_complete)
                        lidar_ok += int(lidar_result.ok)
                    elif image:
                        image_result = detect_image_features(
                            sample.image_path,
                            project.camera,
                            project.board,
                            sample.annotation.image_roi_quad,
                            self.detection_settings,
                        )
                        self._apply_image_result(sample, image_result, force_refit=force_refit)
                        sample.annotation.message = image_result.message
                        self._finish_detection_status(sample, image_result.ok, sample.annotation.has_lidar_detection())
                        image_ok += int(image_result.ok)
                    elif lidar:
                        lidar_result = detect_lidar_features(
                            sample.cloud_path,
                            project.board,
                            sample.annotation.lidar_roi,
                            self.detection_settings,
                        )
                        self._apply_lidar_result(sample, lidar_result, force_refit=force_refit)
                        sample.annotation.message = lidar_result.message
                        self._finish_detection_status(sample, sample.annotation.has_image_detection(), lidar_result.ok)
                        lidar_ok += int(lidar_result.ok)
                    processed += 1
                    self.log(f"{sample.sample_id}: {sample.annotation.message}")
                except Exception as exc:
                    sample.annotation.status = STATUS_FAILED
                    sample.annotation.message = str(exc)
                    failed += 1
                    self.log(f"{sample.sample_id}: detection failed: {exc}")
            self.refresh_sample_table()
            self.render_current_sample()
        finally:
            if progress is not None:
                progress.setValue(total)
                progress.close()
            self._clear_busy()
        # After a batch pass the checked set should equal the usable set:
        # frames whose detection failed are unchecked automatically (flagged
        # auto_excluded), and frames we previously
        # auto-unchecked are re-checked once their detection succeeds. A
        # deliberate manual uncheck (auto_excluded False) is never overridden.
        auto_off = auto_on = 0
        if show_progress and total > 1:
            for sample in editable[: processed + failed]:
                ann = sample.annotation
                if ann.status in (STATUS_READY, STATUS_OPTIMIZED):
                    continue
                ok = ((not image or ann.has_image_detection())
                      and (not lidar or ann.has_lidar_detection()))
                if not ok and ann.included:
                    ann.included = False
                    ann.auto_excluded = True
                    auto_off += 1
                elif ok and ann.auto_excluded and not ann.included:
                    ann.included = True
                    ann.auto_excluded = False
                    auto_on += 1
            if auto_off or auto_on:
                self.refresh_sample_table()
        if show_progress and total > 1:
            parts = [
                f"Batch {'refit' if force_refit else 'detection'} "
                f"{'cancelled' if cancelled else 'finished'}: "
                f"{processed}/{total} processed"
            ]
            if image:
                parts.append(f"image OK {image_ok}")
            if lidar:
                parts.append(f"LiDAR OK {lidar_ok}")
            if failed:
                parts.append(f"failed {failed}")
            if auto_off:
                parts.append(f"{auto_off} failed frames auto-unchecked")
            if auto_on:
                parts.append(f"{auto_on} recovered frames re-checked")
            summary = ", ".join(parts) + "."
            self.log(summary)
            QMessageBox.information(self, "Batch Detection", summary)

    def _apply_image_result(self, sample: CalibrationSample, image_result, force_refit: bool = False) -> None:
        sample.annotation.aruco_markers = image_result.markers
        sample.annotation.image_hole_circles = image_result.circles_uv
        if image_result.centers_cam:
            previous_source = sample.annotation.image_feature_source
            sample.annotation.image_centers_cam = image_result.centers_cam
            sample.annotation.image_centers_uv = image_result.centers_uv
            sample.annotation.image_feature_source = self._feature_source_for_detection(
                previous_source,
                bool(sample.annotation.image_roi_quad),
                force_refit,
            )

    def _apply_lidar_result(
        self,
        sample: CalibrationSample,
        lidar_result,
        include_centers: bool = True,
        force_refit: bool = False,
    ) -> None:
        had_lidar_roi = bool(sample.annotation.lidar_roi)
        if lidar_result.active_roi:
            sample.annotation.lidar_roi = lidar_result.active_roi
        sample.annotation.lidar_filtered_points = int(len(lidar_result.filtered_points))
        sample.annotation.lidar_plane_inliers = int(len(lidar_result.plane_points))
        sample.annotation.lidar_plane_points = self._sample_points(lidar_result.plane_points, max_points=10000)
        if include_centers:
            sample.annotation.lidar_holes = getattr(lidar_result, "holes", [])
            if lidar_result.centers_lidar:
                previous_source = sample.annotation.lidar_feature_source
                sample.annotation.lidar_centers = lidar_result.centers_lidar
                sample.annotation.lidar_feature_source = self._feature_source_for_detection(
                    previous_source,
                    had_lidar_roi,
                    force_refit,
                )

    def _clear_image_feature_layers(self, sample: CalibrationSample) -> None:
        sample.annotation.aruco_markers = []
        sample.annotation.image_centers_cam = []
        sample.annotation.image_centers_uv = []
        sample.annotation.image_hole_circles = []
        sample.annotation.image_feature_source = FEATURE_SOURCE_NONE
        sample.annotation.provisional_transform = None
        sample.annotation.residuals_px = []
        sample.annotation.residuals_m = []

    def _clear_lidar_feature_layers(self, sample: CalibrationSample) -> None:
        sample.annotation.lidar_centers = []
        sample.annotation.lidar_holes = []
        sample.annotation.lidar_plane_points = []
        sample.annotation.lidar_plane_inliers = 0
        sample.annotation.lidar_filtered_points = 0
        sample.annotation.lidar_feature_source = FEATURE_SOURCE_NONE
        sample.annotation.provisional_transform = None
        sample.annotation.residuals_px = []
        sample.annotation.residuals_m = []

    def _sample_points(self, points: np.ndarray, max_points: int = 10000) -> List[List[float]]:
        if points is None or len(points) == 0:
            return []
        if len(points) > max_points:
            step = int(np.ceil(len(points) / max_points))
            points = points[::step]
        return np.asarray(points, dtype=float).reshape(-1, 3).tolist()

    def _finish_detection_status(self, sample: CalibrationSample, image_ok: bool, lidar_ok: bool) -> None:
        if sample.annotation.has_required_centers():
            self.update_provisional_transform(sample)
            sample.annotation.status = STATUS_POSE_ESTIMATED if image_ok and lidar_ok else STATUS_NEEDS_REVIEW
            return
        if image_ok:
            sample.annotation.status = STATUS_IMAGE_READY
            return
        if lidar_ok:
            sample.annotation.status = STATUS_LIDAR_DETECTED
            return
        sample.annotation.set_status_from_centers()
        if sample.annotation.status == STATUS_NEW:
            sample.annotation.status = STATUS_NEEDS_REVIEW

    def update_provisional_transform(self, sample: CalibrationSample) -> None:
        ann = sample.annotation
        if not ann.has_required_centers() or not self.project:
            ann.provisional_transform = None
            ann.residuals_m = []
            ann.residuals_px = []
            return
        transform, _, residuals = self._solve_samples_transform([sample])
        ann.provisional_transform = transform.tolist()
        ann.residuals_m = [float(v) for v in residuals]
        ann.residuals_px = center_reprojection_errors_px(sample, transform, self.project.camera)

    def reset_image_detection(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        if sample.annotation.locked:
            self.show_error("Reset Image Detection Failed", "The selected sample is locked.")
            return
        self.annotation_store.push(project.samples, only=[sample])
        self._clear_image_feature_layers(sample)
        sample.annotation.message = "Image detection reset. ROI is kept."
        sample.annotation.set_status_from_centers()
        self.refresh_sample_table()
        self.render_current_sample()

    def reset_detection(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        if sample.annotation.locked:
            self.show_error("Reset Detection Failed", "The selected sample is locked.")
            return
        self.annotation_store.push(project.samples, only=[sample])
        self._clear_image_feature_layers(sample)
        self._clear_lidar_feature_layers(sample)
        sample.annotation.message = "Detection reset. Image and LiDAR ROIs are kept."
        sample.annotation.manual_edit_count += 1
        sample.annotation.set_status_from_centers()
        self.refresh_sample_table()
        self.render_current_sample()

    def best_transform_for_sample(self, sample: CalibrationSample) -> Tuple[Optional[np.ndarray], str]:
        if self.preview_sample_id == sample.sample_id and self.preview_transform is not None:
            return np.asarray(self.preview_transform, dtype=float), "Preview"
        if self.current_result:
            source = self.current_result_source
            if sample.sample_id not in self.current_result.sample_ids:
                source = f"{source} Holdout"
            return np.asarray(self.current_result.transform, dtype=float), source
        if sample.annotation.provisional_transform is not None:
            return np.asarray(sample.annotation.provisional_transform, dtype=float), "Sample Pose"
        if not is_identity_transform(sample.annotation.initial_transform):
            return np.asarray(sample.annotation.initial_transform, dtype=float), "Initial"
        return None, "Unavailable"

    def _projection_metrics(self, sample: CalibrationSample, transform: np.ndarray) -> Tuple[int, float]:
        if not self.project or not sample.image_path or not sample.cloud_path:
            return 0, float("nan")
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image is None:
            return 0, float("nan")
        pcd = o3d.io.read_point_cloud(str(sample.cloud_path))
        points = np.asarray(pcd.points, dtype=float)
        if len(points) == 0:
            return 0, float("nan")
        if len(points) > 120000:
            points = points[:: int(np.ceil(len(points) / 120000))]
        uv, points_cam = project_points(points, transform, self.project.camera)
        h, w = image.shape[:2]
        visible = (
            np.isfinite(uv[:, 0])
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < w)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < h)
            & (points_cam[:, 2] > 0)
        )
        errors = center_reprojection_errors_px(sample, transform, self.project.camera)
        finite_errors = np.asarray([err for err in errors if np.isfinite(err)], dtype=float)
        center_error = float(np.mean(finite_errors)) if len(finite_errors) else float("nan")
        return int(np.count_nonzero(visible)), center_error

    def projection_health(self, sample: CalibrationSample, transform: Optional[np.ndarray], valid_count: Optional[int] = None) -> str:
        if transform is None:
            return "Missing"
        errors = center_reprojection_errors_px(sample, transform, self.project.camera) if self.project else []
        finite = np.asarray([err for err in errors if np.isfinite(err)], dtype=float)
        rmse_m = float(np.sqrt(np.mean(np.asarray(sample.annotation.residuals_m, dtype=float) ** 2))) if sample.annotation.residuals_m else float("nan")
        if valid_count == 0:
            return "Failed: no visible cloud points"
        if len(finite):
            mean_px = float(np.mean(finite))
            if mean_px < 5.0 and (not np.isfinite(rmse_m) or rmse_m < 0.05):
                return f"Good: {mean_px:.2f} px"
            if mean_px < 15.0:
                return f"Warning: {mean_px:.2f} px"
            return f"Failed: {mean_px:.2f} px"
        if np.isfinite(rmse_m):
            return "Good" if rmse_m < 0.05 else f"Warning: {rmse_m:.3f} m"
        return "Visible" if valid_count and valid_count > 0 else "Missing"

    def render_projection_panel(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project or not sample.image_path or not sample.cloud_path:
            return
        transform, source = self.best_transform_for_sample(sample)
        self.pose_source_label.setText(f"Pose Source: {source}")
        if transform is None:
            self.projection_health_label.setText("Projection Health: Missing")
            self.projection_label.show_message(
                "Projection unavailable: no valid camera-lidar transform. Finish image and LiDAR detection first or provide an initial pose."
            )
            return
        direction = self.projection_direction_combo.currentText() if hasattr(self, "projection_direction_combo") else "T_cam_lidar"
        display_transform = np.asarray(transform, dtype=float)
        display_source = source
        if direction == "Inverse":
            try:
                display_transform = np.linalg.inv(display_transform)
                display_source = f"{source} inverse"
            except np.linalg.LinAlgError:
                self.projection_health_label.setText("Projection Health: Failed")
                self.projection_label.show_message("Projection unavailable: selected transform is singular.")
                return
        scope = self.projection_scope_combo.currentText() if hasattr(self, "projection_scope_combo") else "Target ROI"
        try:
            if scope == "Centers Only":
                overlay = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
                if overlay is None:
                    raise FileNotFoundError(sample.image_path)
                valid_count = -1
                health = self.projection_health(sample, display_transform, None)
            else:
                roi = self._current_lidar_roi(sample) if scope in ("Target ROI", "Board Only") else None
                plane_filter = None
                if scope == "Board Only":
                    board_plane = fit_board_plane(sample.annotation.lidar_plane_points)
                    if board_plane is not None:
                        plane_filter = (board_plane[0], board_plane[1], 0.03)
                overlay, _, valid_count = render_projection_diagnostics(
                    sample.image_path,
                    sample.cloud_path,
                    display_transform,
                    project.camera,
                    roi=roi,
                    plane_filter=plane_filter,
                )
                health = self.projection_health(sample, display_transform, valid_count)
            self.projection_health_label.setText(f"Projection Health: {health}")
            self._draw_projection_centers(overlay, sample, display_transform, display_source, valid_count)
            self.projection_label.set_cv_image(overlay)
        except Exception as exc:
            self.projection_health_label.setText("Projection Health: Failed")
            self.projection_label.show_message(f"Projection unavailable: {exc}")

    def render_reprojection_error_panel(self) -> None:
        # The dense cloud projection can be visually noisy. This panel shows the
        # four actual center correspondences and their pixel errors,
        # which is the fastest way to judge whether a sample or batch result is
        # trustworthy.
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        transform, source = self.best_transform_for_sample(sample)
        batch_stats = None
        if self.current_result and self.current_result.sample_ids and project:
            used = [item for item in project.samples if item.sample_id in set(self.current_result.sample_ids)]
            batch_stats = batch_error_stats(used, np.asarray(self.current_result.transform, dtype=float), project.camera)
        try:
            image = render_reprojection_error_image(sample, transform, project.camera, source, batch_stats)
            self.reprojection_error_label.set_cv_image(image)
        except Exception as exc:
            self.reprojection_error_label.show_message(f"Reprojection error view unavailable: {exc}")

    def _draw_projection_centers(
        self,
        overlay: np.ndarray,
        sample: CalibrationSample,
        transform: np.ndarray,
        source: str,
        valid_count: int,
    ) -> None:
        ann = sample.annotation
        target_uv = np.asarray(ann.image_centers_uv, dtype=float)
        if target_uv.shape != (4, 2) and self.project:
            target_uv = image_center_uv(ann.image_centers_cam, self.project.camera)
        lidar = np.asarray(ann.lidar_centers, dtype=float)
        projected = np.empty((0, 2), dtype=float)
        if lidar.shape == (4, 3) and self.project:
            projected, _ = project_points(lidar, transform, self.project.camera)
        self._draw_projected_lidar_holes(overlay, ann.lidar_holes, transform)
        for idx in range(4):
            if idx < len(target_uv) and np.all(np.isfinite(target_uv[idx])):
                t = _cv_point(target_uv[idx])
                cv2.circle(overlay, t, 6, (255, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(overlay, f"I{idx + 1}", (t[0] + 7, t[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)
            if idx < len(projected) and np.all(np.isfinite(projected[idx])):
                p = _cv_point(projected[idx])
                cv2.circle(overlay, p, 8, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.drawMarker(overlay, p, (255, 255, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
                cv2.putText(overlay, f"L{idx + 1}", (p[0] + 7, p[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                if idx < len(target_uv) and np.all(np.isfinite(target_uv[idx])):
                    err = float(np.linalg.norm(projected[idx] - target_uv[idx]))
                    cv2.line(overlay, _cv_point(target_uv[idx]), p, self._residual_color(err), 2, cv2.LINE_AA)
        cv2.putText(
            overlay,
            f"Transform: {source} | Projected cloud points: {valid_count if valid_count >= 0 else 'centers only'}",
            (24, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (0, 255, 255) if valid_count != 0 else (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        if valid_count == 0:
            cv2.putText(
                overlay,
                "No projected points inside image. Check the initial/sample pose.",
                (24, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        self._draw_projection_legend(overlay)

    def _draw_projected_lidar_holes(self, overlay: np.ndarray, holes: Sequence[Dict[str, object]], transform: np.ndarray) -> None:
        if not self.project:
            return
        for hole in holes:
            support = np.asarray(hole.get("support_points", []), dtype=float)
            if support.ndim == 2 and support.shape[1] == 3 and len(support):
                if len(support) > 800:
                    support = support[:: int(np.ceil(len(support) / 800))]
                uv, cam = project_points(support, transform, self.project.camera)
                valid = self._image_points_valid(uv, cam, overlay.shape[:2])
                pixels = np.round(uv[valid]).astype(int)
                for point in pixels:
                    cv2.circle(overlay, _cv_point(point), 1, (0, 140, 255), -1, cv2.LINE_AA)
            ring = np.asarray(hole.get("ring_points", []), dtype=float)
            if ring.ndim == 2 and ring.shape[1] == 3 and len(ring) >= 3:
                uv, cam = project_points(ring, transform, self.project.camera)
                valid = self._image_points_valid(uv, cam, overlay.shape[:2])
                for i in range(len(uv)):
                    j = (i + 1) % len(uv)
                    if valid[i] and valid[j]:
                        cv2.line(
                            overlay,
                            _cv_point(uv[i]),
                            _cv_point(uv[j]),
                            (0, 220, 255),
                            1,
                            cv2.LINE_AA,
                        )

    def _image_points_valid(self, uv: np.ndarray, cam: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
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

    def _residual_color(self, error_px: float) -> Tuple[int, int, int]:
        if not np.isfinite(error_px):
            return (160, 160, 160)
        if error_px < 5.0:
            return (255, 255, 0)
        if error_px < 15.0:
            return (0, 180, 255)
        return (0, 0, 255)

    def _draw_projection_legend(self, overlay: np.ndarray) -> None:
        legend = [
            ("Image center", (255, 0, 255)),
            ("LiDAR center", (255, 255, 0)),
            ("Hole ring", (0, 220, 255)),
            ("Hole support", (0, 140, 255)),
            ("Bad residual", (0, 0, 255)),
        ]
        x0, y0 = 18, max(94, overlay.shape[0] - 132)
        cv2.rectangle(overlay, (x0 - 8, y0 - 22), (x0 + 230, y0 + 18 * len(legend) + 8), (255, 255, 255), -1)
        cv2.rectangle(overlay, (x0 - 8, y0 - 22), (x0 + 230, y0 + 18 * len(legend) + 8), (208, 215, 222), 1)
        for idx, (label, color) in enumerate(legend):
            y = y0 + idx * 18
            cv2.circle(overlay, (x0, y), 5, color, -1, cv2.LINE_AA)
            cv2.putText(overlay, label, (x0 + 14, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, VIEWER_TEXT, 1, cv2.LINE_AA)

    def populate_correspondence_table(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        ann = sample.annotation
        transform, _ = self.best_transform_for_sample(sample)
        errors = center_reprojection_errors_px(sample, transform, project.camera) if transform is not None else []
        projected = np.empty((0, 2), dtype=float)
        if transform is not None and len(ann.lidar_centers) == 4:
            projected, _ = project_points(np.asarray(ann.lidar_centers, dtype=float), transform, project.camera)
        self.correspondence_table.blockSignals(True)
        for row in range(4):
            image = ann.image_centers_cam[row] if row < len(ann.image_centers_cam) else ["", "", ""]
            image_uv = ann.image_centers_uv[row] if row < len(ann.image_centers_uv) else ["", ""]
            lidar = ann.lidar_centers[row] if row < len(ann.lidar_centers) else ["", "", ""]
            reproj = projected[row] if row < len(projected) else ["", ""]
            px_error = errors[row] if row < len(errors) else ""
            fit_error = ann.residuals_m[row] if row < len(ann.residuals_m) else ""
            values = (
                [row + 1]
                + list(image)
                + list(image_uv)
                + list(lidar)
                + list(reproj)
                + [px_error, fit_error, "Yes" if ann.locked else "No", self._row_status(px_error)]
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(self._fmt(value))
                if col in (0, 9, 10, 11, 12, 13, 14):
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if col == 14:
                    item.setForeground(status_color(STATUS_READY if value == "OK" else STATUS_NEEDS_REVIEW))
                self.correspondence_table.setItem(row, col, item)
        self.correspondence_table.resizeColumnsToContents()
        self.correspondence_table.blockSignals(False)
        self.render_residuals()

    def _row_status(self, px_error) -> str:
        try:
            err = float(px_error)
        except Exception:
            return "Missing"
        if err < 5.0:
            return "OK"
        if err < 15.0:
            return "Warning"
        return "Failed"

    def render_residuals(self) -> None:
        sample = self.current_sample
        if not sample:
            return
        ann = sample.annotation
        transform, source = self.best_transform_for_sample(sample)
        lines = [
            f"Sample: {sample.sample_id}",
            f"Status: {ann.status}",
            f"Message: {ann.message}",
            "",
            *self._measurement_quality_lines(sample),
            "",
            "Pose Residual",
            "Residuals are validation signals, not a target for manual point dragging.",
            "3D residuals (m): "
            + (", ".join(f"{v:.6f}" for v in ann.residuals_m) if ann.residuals_m else "Unavailable"),
            "Pixel errors (px): "
            + (", ".join(f"{v:.3f}" for v in ann.residuals_px) if ann.residuals_px else "Unavailable"),
        ]
        if ann.residuals_m:
            lines.append(f"3D RMSE (m): {float(np.sqrt(np.mean(np.asarray(ann.residuals_m) ** 2))):.6f}")
        if transform is not None and self.project:
            rows = sample_reprojection_rows(sample, transform, self.project.camera)
            errors = [float(row["pixel_error"]) for row in rows if np.isfinite(float(row["pixel_error"]))]
            if errors:
                lines += [
                    "",
                    f"Reprojection source: {source}",
                    f"Mean pixel error: {float(np.mean(errors)):.3f}",
                    f"RMSE pixel error: {float(np.sqrt(np.mean(np.asarray(errors) ** 2))):.3f}",
                    f"Max pixel error: {float(np.max(errors)):.3f}",
                ]
        self.residual_label.setPlainText("\n".join(lines))

    def _fmt(self, value) -> str:
        if value == "":
            return ""
        try:
            return f"{float(value):.6f}"
        except Exception:
            return str(value)

    def apply_table_edits(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        if sample.annotation.locked:
            self.show_error("Numeric Edits Failed", "The selected sample is locked.")
            return
        reply = QMessageBox.warning(
            self,
            "Apply Numeric Edits",
            "This advanced action overwrites detected image/LiDAR centers from the table. Continue?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        self.annotation_store.push(project.samples)
        image, uv, lidar = [], [], []
        for row in range(4):
            try:
                image.append([float(self.correspondence_table.item(row, c).text()) for c in (1, 2, 3)])
                uv.append([float(self.correspondence_table.item(row, c).text()) for c in (4, 5)])
                lidar.append([float(self.correspondence_table.item(row, c).text()) for c in (6, 7, 8)])
            except Exception:
                self.show_error("Numeric Edits Failed", "Image and LiDAR center cells must contain numbers.")
                return
        sample.annotation.image_centers_cam = image
        sample.annotation.image_centers_uv = uv
        sample.annotation.lidar_centers = lidar
        sample.annotation.image_feature_source = FEATURE_SOURCE_NUMERIC_OVERRIDE
        sample.annotation.lidar_feature_source = FEATURE_SOURCE_NUMERIC_OVERRIDE
        for idx, point in enumerate(uv):
            if idx < len(sample.annotation.image_hole_circles):
                circle = sample.annotation.image_hole_circles[idx]
                delta = np.asarray(point, dtype=float) - np.asarray([float(circle.get("u", point[0])), float(circle.get("v", point[1]))], dtype=float)
                self._move_image_hole_overlay(circle, delta)
        sample.annotation.manual_edit_count += 1
        sample.annotation.message = "Manual table edits applied."
        self.update_provisional_transform(sample)
        sample.annotation.status = STATUS_NEEDS_REVIEW
        self.refresh_sample_table()
        self.render_current_sample()

    def auto_sort_by_geometry(self) -> None:
        from .feature_detector import order_hole_centers

        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        if sample.annotation.locked:
            self.show_error("Auto Sort Failed", "The selected sample is locked.")
            return
        self.annotation_store.push(project.samples)
        if len(sample.annotation.image_centers_cam) == 4:
            sample.annotation.image_centers_cam = order_hole_centers(sample.annotation.image_centers_cam, "camera")
        if len(sample.annotation.lidar_centers) == 4:
            sample.annotation.lidar_centers = order_hole_centers(sample.annotation.lidar_centers, "lidar")
        sample.annotation.manual_edit_count += 1
        sample.annotation.message = "Centers re-sorted by geometry."
        if sample.annotation.has_required_centers():
            self.update_provisional_transform(sample)
        sample.annotation.status = STATUS_NEEDS_REVIEW
        self.refresh_sample_table()
        self.render_current_sample()

    def mark_sample_ready(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        errors = self._sample_blockers(sample)
        if errors:
            self.show_error("Mark Sample Ready Failed", "\n".join(errors))
            return
        if self._has_manual_override(sample) and not self._confirm_manual_override_ready(sample):
            return
        self.annotation_store.push(project.samples, only=[sample])
        self.update_provisional_transform(sample)
        sample.annotation.status = STATUS_READY
        sample.annotation.included = True
        sample.annotation.message = "Sample manually marked Ready."
        self.refresh_sample_table()
        self.render_current_sample()

    def mark_included_ready(self) -> None:
        """Confirm every CHECKED (included) sample at once - the checkbox is
        the single source of truth for which samples participate.

        Samples must pass the usual readiness blockers. Samples that fail (or
        are locked) are skipped and reported instead of aborting the batch.
        """
        if not self.project:
            return
        samples = [s for s in self.project.samples if s.annotation.included]
        if not samples:
            self.show_error("Mark Ready", "No sample is checked. Tick samples (or All) first.")
            return
        self.annotation_store.push(self.project.samples)
        confirmed = 0
        skipped: List[str] = []
        for sample in samples:
            ann = sample.annotation
            if ann.locked:
                skipped.append(f"{sample.sample_id}: locked")
                continue
            if self._sample_blockers(sample):
                skipped.append(f"{sample.sample_id}: not ready")
                continue
            self.update_provisional_transform(sample)
            ann.status = STATUS_READY
            ann.included = True
            ann.message = "Sample marked Ready (batch)."
            confirmed += 1
        self.refresh_sample_table()
        self.render_current_sample()
        summary = f"Marked {confirmed}/{len(samples)} checked sample(s) ready."
        if skipped:
            shown = "; ".join(skipped[:6]) + (" …" if len(skipped) > 6 else "")
            summary += f" Skipped {len(skipped)}: {shown}"
        self.log(summary)
        if confirmed == 0 and skipped:
            self.show_error(
                "Mark Ready",
                "No checked sample could be confirmed:\n" + "\n".join(skipped[:12]),
            )

    def _confirm_manual_override_ready(self, sample: CalibrationSample) -> bool:
        reply = QMessageBox.warning(
            self,
            "Manual Override Review",
            (
                f"Sample {sample.sample_id} contains manual center overrides.\n\n"
                "Manual overrides can make this sample's reprojection error look better without improving the "
                "physical feature measurement or batch calibration.\n\n"
                "Prefer ROI + Detect/Refit, then use Batch Impact or holdout validation before trusting this sample.\n"
                "Mark it Ready anyway?"
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return reply == QMessageBox.Yes

    def exclude_sample(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        self.annotation_store.push(project.samples, only=[sample])
        sample.annotation.included = False
        sample.annotation.status = STATUS_EXCLUDED
        sample.annotation.message = "Sample excluded from optimization."
        self.refresh_sample_table()
        self.render_current_sample()

    def _sample_blockers(self, sample: CalibrationSample) -> List[str]:
        blockers: List[str] = []
        ann = sample.annotation
        if not sample.valid:
            blockers.append(f"Sample {sample.sample_id} is invalid: {sample.validation_message}.")
        if len(ann.image_centers_cam) != 4:
            blockers.append(f"Sample {sample.sample_id} is not ready: image centers are missing.")
        if len(ann.image_centers_uv) != 4:
            blockers.append(f"Sample {sample.sample_id} is not ready: image pixel centers are missing.")
        # NOTE: the ArUco marker count is intentionally NOT a hard blocker. The
        # four image hole centers checked above are what the solver actually
        # consumes; they are produced only after the board pose is solved from
        # however many markers the detector accepts (>= settings.min_aruco_markers,
        # default 3). So a sample with a good fit but a partially detected board
        # (for example 3 of 4 markers) is still valid. This matches
        # validate_samples_for_optimization (solver.py), which also
        # requires the four centers but no ArUco count. Marker count remains a
        # diagnostic shown as "ArUco N/4" in the sample status strip.
        if len(ann.lidar_centers) != 4:
            blockers.append(f"Sample {sample.sample_id} is not ready: LiDAR centers are missing.")
        if not ann.included:
            blockers.append(f"Sample {sample.sample_id} is excluded.")
        return blockers

    def apply_pose_to_preview(self) -> None:
        sample = self.current_sample
        project = self.project
        if not sample or not project:
            return
        if sample.annotation.locked:
            self.show_error("Apply Initial Failed", "The selected sample is locked.")
            return
        transform = self._pose_transform_from_spins()
        if transform is None:
            return
        self.annotation_store.push(project.samples)
        sample.annotation.initial_transform = transform.tolist()
        sample.annotation.message = "Initial pose updated from manual pose panel."
        self.preview_sample_id = sample.sample_id
        self.preview_transform = transform
        self.log(f"{sample.sample_id}: manual initial pose applied from pose panel.")
        self.refresh_sample_table()
        self.render_current_sample()

    def on_include_changed(self) -> None:
        if not self.current_sample:
            return
        self.current_sample.annotation.included = self.include_checkbox.isChecked()
        if self.current_sample.annotation.included and self.current_sample.annotation.status == STATUS_EXCLUDED:
            self.current_sample.annotation.set_status_from_centers()
        self.refresh_sample_table()
        self.render_current_sample()

    def on_lock_changed(self) -> None:
        if self.current_sample:
            self.current_sample.annotation.locked = self.lock_checkbox.isChecked()

    def undo(self) -> None:
        if self.project and self.annotation_store.undo(self.project.samples):
            self.refresh_sample_table()
            self.render_current_sample()
            self.log("Undo applied.")

    def redo(self) -> None:
        if self.project and self.annotation_store.redo(self.project.samples):
            self.refresh_sample_table()
            self.render_current_sample()
            self.log("Redo applied.")

    def update_batch_summary(self) -> None:
        # Highlighted rows are only an editing/bulk-detection selection. Batch
        # optimization now uses the explicit Use checkboxes, matching the left
        # rail semantics expected by operators.
        highlighted = self.selected_samples()
        included = self.included_samples()
        blockers = []
        ready = [
            sample
            for sample in included
            if sample.valid
            and sample.annotation.included
            and sample.annotation.status == STATUS_READY
            and sample.annotation.has_required_centers()
        ]
        for sample in included:
            if sample not in ready:
                sample_blockers = self._sample_blockers(sample)
                if sample.annotation.status != STATUS_READY:
                    sample_blockers.append(f"status is {sample.annotation.status}")
                blockers.append(f"{sample.sample_id}: {', '.join(sample_blockers) if sample_blockers else 'not ready'}")
        batch_stats_text = ""
        if self.current_result and self.project:
            used = [sample for sample in self.project.samples if sample.sample_id in set(self.current_result.sample_ids)]
            stats = batch_error_stats(used, np.asarray(self.current_result.transform, dtype=float), self.project.camera)
            if np.isfinite(stats["mean_px"]):
                batch_stats_text = (
                    f"\n{self.current_result_source} Mean: {stats['mean_px']:.2f} px | "
                    f"RMSE: {stats['rmse_px']:.2f} px"
                )
        self.batch_summary_label.setText(
            f"Highlighted Samples: {len(highlighted)}\n"
            f"Included Samples: {len(included)}\n"
            f"Ready Included: {len(ready)}\n"
            f"Blocked Included: {len(blockers)}"
            f"{batch_stats_text}\n"
            + ("\n".join(blockers[:6]) if blockers else "All included samples are ready.")
        )
        self.sample_selection_label.setText(f"Highlighted {len(highlighted)} | Included {len(included)} | Ready {len(ready)}")
        enabled = len(ready) >= 2 and not validate_samples_for_optimization(ready)
        if self.optimize_action:
            self.optimize_action.setEnabled(enabled)
        if self.optimize_button:
            self.optimize_button.setEnabled(enabled)
        if self.evaluate_button:
            has_evaluable = (any(
                sample.valid
                and sample.annotation.status in (STATUS_READY, STATUS_OPTIMIZED)
                and sample.annotation.has_required_centers()
                for sample in self.project.samples
            ) if self.project else False)
            self.evaluate_button.setEnabled(has_evaluable)

    def use_all_ready(self) -> None:
        if not self.project:
            return
        self.annotation_store.push(self.project.samples)
        for sample in self.project.samples:
            sample.annotation.included = sample.valid and sample.annotation.status in (STATUS_READY, STATUS_OPTIMIZED)
        self.refresh_sample_table()
        self.render_current_sample()

    def clear_included(self) -> None:
        if not self.project:
            return
        self.annotation_store.push(self.project.samples)
        for sample in self.project.samples:
            sample.annotation.included = False
        self.refresh_sample_table()
        self.render_current_sample()

    def evaluate_batch(self) -> None:
        project = self.project
        if not project:
            self.show_error("Evaluate Batch Failed", "No dataset is loaded.")
            return
        self._set_busy("Evaluating Batch...")
        try:
            ready = [s for s in project.samples
                     if s.annotation.status in (STATUS_READY, STATUS_OPTIMIZED)]
            fixed = self._canonicalize_hole_orders(ready)
            if fixed:
                self.log(
                    f"Hole-order consistency: corrected {fixed}/{len(ready)} samples before evaluation."
                )
            # O(N^2) loop (two batch solves per sample): needs progress + cancel.
            progress = QProgressDialog("Evaluating batch impact...", "Cancel", 0,
                                       max(len(ready), 1), self)
            progress.setWindowTitle("Evaluate")
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(0)

            def _tick(done: int, total: int):
                progress.setMaximum(total)
                progress.setValue(done)
                progress.setLabelText(f"Evaluating batch impact  {done + 1}/{total}")
                QApplication.processEvents()
                return not progress.wasCanceled()

            try:
                rows, base = evaluate_batch_impact(project.samples, project.camera,
                                                   progress_cb=_tick)
            finally:
                progress.setValue(progress.maximum())
                progress.deleteLater()
            if not rows:
                self.batch_impact_text.setPlainText("No Ready or Optimized samples are available for batch impact evaluation.")
                self.log("Batch evaluation skipped: no Ready or Optimized samples.")
                return
            lines = [
                "Batch Impact Evaluation",
                "",
                f"Included mean: {self._metric(base.get('mean_px'))} px | "
                f"RMSE: {self._metric(base.get('rmse_px'))} px | "
                f"Max: {self._metric(base.get('max_px'))} px | "
                f"3D RMSE: {self._metric(base.get('rmse_m'))} m",
                "",
                "Sample        Use  SingleMean  WithMean  WithoutMean  Delta     Recommendation",
            ]
            for row in rows:
                lines.append(
                    f"{str(row['sample_id']):<12} "
                    f"{'Yes' if row['included'] else 'No ':<4} "
                    f"{self._metric(row['single_mean_px']):>10} "
                    f"{self._metric(row['with_mean_px']):>9} "
                    f"{self._metric(row['without_mean_px']):>12} "
                    f"{self._metric(row['delta_px']):>8} "
                    f"{row['recommendation']}"
                )
            lines.extend(self._cross_validation_lines())
            self.batch_impact_text.setPlainText("\n".join(lines))
            self.log(
                "Batch evaluation: "
                f"included_mean={self._metric(base.get('mean_px'))} px, "
                f"included_rmse={self._metric(base.get('rmse_px'))} px, "
                f"included_max={self._metric(base.get('max_px'))} px"
            )
            for row in rows:
                self.log(
                    f"Batch impact {row['sample_id']}: single={self._metric(row['single_mean_px'])} px, "
                    f"with={self._metric(row['with_mean_px'])} px, without={self._metric(row['without_mean_px'])} px, "
                    f"delta={self._metric(row['delta_px'])} px, {row['recommendation']}"
                )
            self.render_current_sample()
        except Exception as exc:
            self.show_error("Evaluate Batch Failed", str(exc))
        finally:
            self._clear_busy()

    def _metric(self, value: object) -> str:
        try:
            number = float(value)
        except Exception:
            return "--"
        return f"{number:.3f}" if np.isfinite(number) else "--"

    def _ready_solved_samples(self) -> List[CalibrationSample]:
        if not self.project:
            return []
        return [
            sample
            for sample in self.project.samples
            if sample.valid
            and sample.annotation.status in (STATUS_READY, STATUS_OPTIMIZED)
            and sample.annotation.has_required_centers()
        ]

    def _cross_validation_lines(self) -> List[str]:
        ready = self._ready_solved_samples()
        train = [sample for sample in ready if sample.annotation.included]
        validate = [sample for sample in ready if not sample.annotation.included]
        lines = ["", "Train / Validation"]
        if not train:
            lines.append("No included Ready samples. Check samples in the left rail to define the train set.")
            return lines

        # Evaluation uses the checked samples as train data and unchecked Ready
        # samples as holdout data. The resulting transform is kept in memory so
        # selecting a holdout sample immediately shows its projected error.
        train_result = self._solve_samples_result(train)
        self.current_result = train_result
        self.current_result_source = f"Evaluation Train ({len(train)})"
        transform = np.asarray(train_result.transform, dtype=float)
        train_stats = batch_error_stats(train, transform, self.project.camera)
        lines.append(
            f"Train set: {', '.join(sample.sample_id for sample in train)} | "
            f"mean {self._metric(train_stats['mean_px'])} px | "
            f"RMSE {self._metric(train_stats['rmse_px'])} px | "
            f"3D RMSE {self._metric(train_result.rmse_m)} m"
        )
        if validate:
            val_stats = batch_error_stats(validate, transform, self.project.camera)
            lines.append(
                f"Validation set: {', '.join(sample.sample_id for sample in validate)} | "
                f"mean {self._metric(val_stats['mean_px'])} px | RMSE {self._metric(val_stats['rmse_px'])} px"
            )
            for sample in validate:
                stats = sample_error_stats(sample, transform, self.project.camera)
                lines.append(
                    f"  holdout {sample.sample_id}: mean {self._metric(stats['mean_px'])} px | "
                    f"max {self._metric(stats['max_px'])} px"
                )
        else:
            lines.append("Validation set: none. Uncheck Ready samples to use them as holdout validation.")

        if len(ready) >= 2:
            lines.extend(["", "Leave-One-Out"])
            for holdout in ready:
                loo_train = [sample for sample in ready if sample.sample_id != holdout.sample_id]
                result = self._solve_samples_result(loo_train)
                stats = sample_error_stats(holdout, np.asarray(result.transform, dtype=float), self.project.camera)
                lines.append(
                    f"  {holdout.sample_id}: train {len(loo_train)} samples -> "
                    f"mean {self._metric(stats['mean_px'])} px | max {self._metric(stats['max_px'])} px"
                )
        return lines

    def _canonicalize_hole_orders(self, samples: Sequence[CalibrationSample]) -> int:
        """Resolve the four-hole correspondence ambiguity across samples.

        The 0.5 x 0.4 hole rectangle is symmetric under 180-degree rotation, so
        a single frame cannot tell which LiDAR hole matches which camera hole:
        the per-frame geometric sort can flip between viewpoints, and mixed
        orders corrupt the joint solve.
        This globally re-picks each sample's LiDAR hole order to best agree
        with one shared extrinsic (2 fixed-point iterations), permuting
        lidar_centers together with the per-hole lidar_holes records.
        Returns the number of samples whose order changed."""
        four = [s for s in samples
                if len(s.annotation.lidar_centers) == 4
                and len(s.annotation.image_centers_cam) == 4]
        if len(four) < 2:
            return 0
        cams = [np.asarray(s.annotation.image_centers_cam, dtype=float) for s in four]
        lids = [np.asarray(s.annotation.lidar_centers, dtype=float) for s in four]
        current = consistent_hole_orders(lids, cams)
        changed = 0
        for sample, order in zip(four, current):
            if order == [0, 1, 2, 3]:
                continue
            ann = sample.annotation
            ann.lidar_centers = [ann.lidar_centers[j] for j in order]
            if isinstance(ann.lidar_holes, list) and len(ann.lidar_holes) == 4:
                ann.lidar_holes = [ann.lidar_holes[j] for j in order]
            changed += 1
        return changed

    def optimize_included(self) -> None:
        project = self.project
        if not project:
            self.show_error("Optimize Included Failed", "No dataset is loaded.")
            return
        selected = [
            sample
            for sample in self.included_samples()
            if sample.valid
            and sample.annotation.included
            and sample.annotation.status == STATUS_READY
            and sample.annotation.has_required_centers()
        ]
        errors = validate_samples_for_optimization(selected)
        if errors:
            self.show_error("Optimize Included Failed", "\n".join(errors))
            return
        self._set_busy("Optimizing Included...")
        try:
            fixed = self._canonicalize_hole_orders(selected)
            if fixed:
                self.log(
                    f"Hole-order consistency: corrected the LiDAR hole correspondence "
                    f"on {fixed}/{len(selected)} samples (180-degree pattern ambiguity)."
                )
            self.current_result = self._solve_samples_result(selected)
            self.current_result_source = "Batch Optimized"
            output_dir = self._result_root(project.dataset_root)
            export_result(project, self.current_result, output_dir, detection_settings=self.detection_settings)
            for sample in selected:
                sample.annotation.status = STATUS_OPTIMIZED
            stats = batch_error_stats(selected, np.asarray(self.current_result.transform, dtype=float), project.camera)
            self.log(
                f"Optimization finished. 3D RMSE: {self.current_result.rmse_m:.6f} m | "
                f"Batch mean reprojection: {stats['mean_px']:.3f} px"
            )
            self.log(f"Result exported to: {output_dir}")
            self._remember_path("browser/last_export_root", output_dir.parent)
            self.refresh_sample_table()
            self.render_current_sample()
        except Exception as exc:
            self.show_error("Optimize Included Failed", str(exc))
        finally:
            self._clear_busy()

    def _result_root(self, dataset_root: Path) -> Path:
        return default_result_root(dataset_root)

    def export_result(self) -> None:
        if not self.current_result:
            self.show_error("Export Result Failed", "Run Solve or Optimize before exporting a result.")
            return
        project = self.project
        source = self.current_result.output_dir
        if project is not None and (source is None or not Path(source).exists()):
            # The stored directory can be stale (deleted, or the result came
            # from an evaluation solve that never exported). Regenerate it
            # instead of failing.
            try:
                source = self._result_root(project.dataset_root)
                export_result(project, self.current_result, source, detection_settings=self.detection_settings)
                self.log(f"Result directory was missing; re-exported to: {source}")
            except Exception as exc:
                self.show_error("Export Result Failed", str(exc))
                return
        if source is None:
            self.show_error("Export Result Failed", "No dataset is loaded.")
            return
        directory = QFileDialog.getExistingDirectory(self, "Export Result", self._export_dialog_directory())
        if not directory:
            return
        destination = Path(directory) / Path(source).name
        try:
            copy_result_tree(Path(source), destination)
            self.log(f"Result copied to: {destination}")
            self._remember_path("browser/last_export_root", Path(directory))
        except Exception as exc:
            self.show_error("Export Result Failed", str(exc))

    def update_workflow_label(self) -> None:
        sample = self.current_sample
        if not sample:
            self.workflow_label.setText("Open an offline dataset to start.")
            return
        ann = sample.annotation
        steps = [
            ("Dataset Check", sample.valid),
            ("Image Target ROI", bool(ann.image_roi_quad)),
            ("Camera Feature Detection", ann.has_image_detection()),
            ("LiDAR Target ROI", bool(ann.lidar_roi)),
            ("Detect Plane", ann.lidar_plane_inliers > 0),
            ("Detect LiDAR Holes", ann.has_lidar_detection()),
            ("Estimate Sample Pose", bool(ann.provisional_transform)),
            ("Projection Review", ann.has_required_centers() and bool(ann.provisional_transform)),
            ("Sample Ready", ann.status in (STATUS_READY, STATUS_OPTIMIZED)),
            ("Batch Optimization", bool(self.current_result)),
            ("Export", bool(self.current_result and self.current_result.output_dir)),
        ]
        # Checklist rendering: green check for done, grey circle for pending -
        # the mark carries the state, no Done/Missing words needed.
        lines = []
        for name, ok in steps:
            if ok:
                lines.append(f"<span style='color:#1a7f37;'>&#10003;</span> {name}")
            else:
                lines.append(f"<span style='color:#9aa0a6;'>&#9675; {name}</span>")
        if self._has_manual_override(sample):
            lines.append(
                "<br><span style='color:#9a6700;'>Manual Override active - validate via Batch Impact.</span>"
            )
        self.workflow_label.setTextFormat(Qt.RichText)
        self.workflow_label.setText("<br>".join(lines))


def run() -> int:
    app = QApplication([])
    _configure_light_palette(app)
    window = MainWindow()
    window.show()
    return app.exec()
