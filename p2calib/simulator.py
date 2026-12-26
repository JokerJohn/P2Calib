"""Four-hole board simulator and the synthetic acquisition protocol.

The protocol mirrors a real calibration session: the board is placed at six
standoff distances grouped as near (1.5, 2.0 m), mid (2.5, 3.2 m) and far
(4.0, 5.0 m); at every distance it is moved to five placements inside the
camera image, left / center / right at mid-height and up / down on the center
column (board center on the image quarter points, clamped to the sensor FOV),
and two frames are captured per placement. Every scene can carry a wall 1 m
behind the board, which the operator ROI box excludes. The board stays frontal
with a small random tilt, so the lateral placements induce oblique incidence.
Every placement keeps the whole plate inside both the camera image and the
LiDAR field of view; the offsets are 80% of the largest feasible ones.

LiDAR sampling model: regular grid on the plate, Gaussian range noise along
the ray, 2 mm quantization and an angularly asymmetric mixed-pixel bleed of
low-intensity returns inside each hole rim. Two grid densities are provided:
``single`` (0.35 deg pitch, 19.6 mm at 3.2 m, scaled with range) and ``accum``
(5 mm, an accumulated cloud).

The LiDAR-to-camera ground truth and the camera intrinsics are fixed; the
camera image of a frame can be rendered with :func:`render_camera_image`
(ArUco markers of the board, holes, background), so the whole pipeline can be
exercised on synthetic data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, Optional

import cv2
import numpy as np
import yaml

# ---- sensors --------------------------------------------------------------
T_GT = np.eye(4)                                   # LiDAR -> camera
T_GT[:3, :3] = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
T_GT[:3, 3] = [0.05, -0.03, 0.10]
K = np.array([[661.7, 0.0, 986.9], [0.0, 662.4, 537.6], [0.0, 0.0, 1.0]])
IMAGE_WH = (1920, 1080)
LIDAR_HALF_AZ_DEG, LIDAR_HALF_EL_DEG = 60.0, 24.5                            # 120 x 49 deg
PX_MARGIN = 20.0

# ---- board (CAD) ----------------------------------------------------------
HALF_W, HALF_H, HOLE_R = 0.70, 0.50, 0.12
HOLES = np.array([[-0.25, -0.20], [0.25, -0.20], [0.25, 0.20], [-0.25, 0.20]])
MARKERS = np.array([[-0.55, 0.35], [0.55, 0.35], [-0.55, -0.35], [0.55, -0.35]])
MARKER_SIZE = 0.20
# ArUco ids (DICT_6X6_250) at the marker centers in the board frame
# (x right, y up as seen by the camera); matches feature_detector.board_layout.
MARKER_IDS = {(-0.55, 0.35): 1, (0.55, 0.35): 2, (0.55, -0.35): 4, (-0.55, -0.35): 3}

BOARD_CONFIG = {
    "marker_size": MARKER_SIZE,
    "delta_width_qr_center": 0.55,
    "delta_height_qr_center": 0.35,
    "delta_width_circles": 0.50,
    "delta_height_circles": 0.40,
    "circle_radius": HOLE_R,
    "min_detected_markers": 3,
}

# ---- protocol -------------------------------------------------------------
GROUPS = {'near': [1.5, 2.0], 'mid': [2.5, 3.2], 'far': [4.0, 5.0]}
DISTS = [d for g in GROUPS.values() for d in g]
PLACEMENTS = ['left', 'center', 'right', 'up', 'down']
FRAMES_PER_PLACEMENT = 2
OFFSET_FRACTION = 0.80
TILT_DEG = 5.0
GRIDS = {'single': {'spacing_at_3p2': 0.0196, 'sigma': 0.0139, 'scale_with_range': True},
         'accum':  {'spacing_at_3p2': 0.005,  'sigma': 0.0120, 'scale_with_range': False}}
WALL_GAP = 1.0
QUARTER = 0.25          # board center at the image quarter points


def grid_spacing(grid, distance):
    g = GRIDS[grid]
    return g['spacing_at_3p2'] * (distance / 3.2 if g['scale_with_range'] else 1.0)


def board_axes(yaw_deg, pitch_deg):
    """Frontal board (normal along +x, u along +y, v along +z) tilted by yaw about z
    and pitch about y."""
    cy, sy = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    cp, sp = np.cos(np.radians(pitch_deg)), np.sin(np.radians(pitch_deg))
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    r = rz @ ry
    return r @ np.array([0.0, 1.0, 0.0]), r @ np.array([0.0, 0.0, 1.0])


def plate_corners(origin, axis_u, axis_v):
    return np.array([origin + su * HALF_W * axis_u + sv * HALF_H * axis_v
                     for su in (-1, 1) for sv in (-1, 1)])


def inside_camera(points_lidar):
    p = (T_GT[:3, :3] @ points_lidar.T).T + T_GT[:3, 3]
    if np.any(p[:, 2] <= 0.1):
        return False
    uv = (K @ (p / p[:, 2:3]).T).T[:, :2]
    return bool(np.all(uv[:, 0] > PX_MARGIN) and np.all(uv[:, 0] < IMAGE_WH[0] - PX_MARGIN)
                and np.all(uv[:, 1] > PX_MARGIN) and np.all(uv[:, 1] < IMAGE_WH[1] - PX_MARGIN))


def inside_lidar(points_lidar):
    az = np.degrees(np.arctan2(points_lidar[:, 1], points_lidar[:, 0]))
    el = np.degrees(np.arctan2(points_lidar[:, 2], np.hypot(points_lidar[:, 0], points_lidar[:, 1])))
    return bool(np.all(np.abs(az) < LIDAR_HALF_AZ_DEG) and np.all(np.abs(el) < LIDAR_HALF_EL_DEG))


def max_offset(distance, direction):
    """Largest lateral (direction = +/-y) or vertical (+/-z) offset that keeps the
    frontal plate inside both sensors, by bisection."""
    axis_u, axis_v = board_axes(0.0, 0.0)
    lo, hi = 0.0, 6.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        origin = np.array([distance, 0.0, 0.0]) + mid * direction
        c = plate_corners(origin, axis_u, axis_v)
        if inside_camera(c) and inside_lidar(c):
            lo = mid
        else:
            hi = mid
    return lo


def placement_offset(distance, placement):
    """(y, z) offset of the board origin in the LiDAR frame; +y is image-left, +z image-up.
    The board center is put on the image quarter point of the placement, clamped to
    OFFSET_FRACTION of the largest offset that keeps the plate inside both sensors."""
    if placement == 'center':
        return 0.0, 0.0
    direction = {'left': np.array([0, 1.0, 0]), 'right': np.array([0, -1.0, 0]),
                 'up': np.array([0, 0, 1.0]), 'down': np.array([0, 0, -1.0])}[placement]
    if placement in ('left', 'right'):
        target = distance * (K[0, 2] - QUARTER * IMAGE_WH[0]) / K[0, 0]
    else:
        target = distance * (K[1, 2] - QUARTER * IMAGE_WH[1]) / K[1, 1]
    off = min(target, OFFSET_FRACTION * max_offset(distance, direction)) * direction
    return float(off[1]), float(off[2])


def frame_seed(di, pi, fi):
    return 1000 + 100 * di + 10 * pi + fi


def make_board_cloud(rng, spacing, sigma, origin, axis_u, axis_v,
                     bleed_depth=0.020, bleed_base=0.10, bleed_amp=0.30, bleed_int=(5.0, 25.0)):
    """Board point cloud with range noise and mixed-pixel rim bleed.
    Returns (pts, intens, gt_centers) in the LiDAR frame."""
    us = np.arange(-HALF_W, HALF_W, spacing)
    vs = np.arange(-HALF_H, HALF_H, spacing)
    uu, vv = np.meshgrid(us, vs)
    uv = np.column_stack((uu.ravel(), vv.ravel()))
    uv = uv + rng.uniform(-spacing / 4, spacing / 4, uv.shape)
    keep = np.ones(len(uv), dtype=bool)
    for h in HOLES:
        keep &= np.linalg.norm(uv - h, axis=1) > HOLE_R
    plate_uv = uv[keep]
    intensity = rng.normal(75.0, 8.0, len(plate_uv))
    for m in MARKERS:
        in_marker = np.all(np.abs(plate_uv - m) < 0.10, axis=1)
        intensity[in_marker] = rng.normal(14.0, 4.0, int(in_marker.sum()))
    bleed_uv = []
    plate_density = 1.0 / spacing ** 2
    for h in HOLES:
        phase = rng.uniform(0, 2 * np.pi)
        n_target = int(plate_density * 2 * np.pi * HOLE_R * bleed_depth * (bleed_base + bleed_amp / 2))
        if n_target <= 0:
            continue
        theta = rng.uniform(0, 2 * np.pi, max(n_target * 3, 30))
        fill = bleed_base + bleed_amp * (1 + np.cos(theta - phase)) / 2
        sel = rng.uniform(0, 1, len(theta)) < fill / max(bleed_base + bleed_amp, 1e-9)
        theta = theta[sel][:n_target]
        rad = HOLE_R - rng.uniform(0, bleed_depth, len(theta))
        bleed_uv.append(np.column_stack((h[0] + rad * np.cos(theta), h[1] + rad * np.sin(theta))))
    if bleed_uv:
        bleed_uv = np.vstack(bleed_uv)
        board_uv = np.vstack((plate_uv, bleed_uv))
        intens = np.concatenate((intensity, rng.uniform(bleed_int[0], bleed_int[1], len(bleed_uv))))
    else:
        board_uv, intens = plate_uv, intensity
    pts = origin + board_uv[:, :1] * axis_u + board_uv[:, 1:2] * axis_v
    gt = origin + HOLES[:, :1] * axis_u + HOLES[:, 1:2] * axis_v
    rays = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    pts = pts + rays * rng.normal(0, sigma, (len(pts), 1))
    pts = np.round(pts / 0.002) * 0.002
    return pts, intens, gt


def add_wall(rng, pts, intens, spacing, sigma, origin, axis_u, axis_v, gap=WALL_GAP):
    """Background wall `gap` behind the board plane, occluded by the plate (holes open)."""
    normal = np.cross(axis_u, axis_v)
    if normal[0] < 0:
        normal = -normal
    xw = origin[0] + gap
    sp = spacing * xw / origin[0]
    ys = np.arange(origin[1] - 2.5, origin[1] + 2.5, sp)
    zs = np.arange(origin[2] - 1.5, origin[2] + 1.5, sp)
    yy, zz = np.meshgrid(ys, zs)
    wall = np.column_stack([np.full(yy.size, xw), yy.ravel(), zz.ravel()])
    wall[:, 1:] += rng.uniform(-sp / 4, sp / 4, (len(wall), 2))
    d = wall / np.linalg.norm(wall, axis=1, keepdims=True)
    t = (normal @ origin) / (d @ normal)
    hit = d * t[:, None]
    u = (hit - origin) @ axis_u
    v = (hit - origin) @ axis_v
    on_plate = (np.abs(u) < HALF_W) & (np.abs(v) < HALF_H)
    for h in HOLES:
        on_plate &= np.hypot(u - h[0], v - h[1]) > HOLE_R
    occluded = on_plate & (t > 0) & (t < np.linalg.norm(wall, axis=1))
    wall = wall[~occluded]
    wall = wall + (wall / np.linalg.norm(wall, axis=1, keepdims=True)) * rng.normal(0, sigma, (len(wall), 1))
    wall = np.round(wall / 0.002) * 0.002
    return np.vstack([pts, wall]), np.concatenate([intens, rng.normal(60.0, 8.0, len(wall))])


def roi_for(origin):
    """Operator box around the board; the wall 1 m behind stays outside."""
    return {'x_min': float(origin[0] - 0.8), 'x_max': float(origin[0] + 0.8),
            'y_min': float(origin[1] - 1.2), 'y_max': float(origin[1] + 1.2),
            'z_min': float(origin[2] - 0.9), 'z_max': float(origin[2] + 0.9)}


def make_frame(grid: str, distance: float, placement: str, frame: int = 0,
               sigma: Optional[float] = None, wall: bool = True) -> Dict[str, object]:
    """One protocol frame. The random stream depends only on (distance, placement,
    frame), so a frame is identical whether generated alone or inside :func:`frames`."""
    di, pi = DISTS.index(distance), PLACEMENTS.index(placement)
    group = next(g for g, ds in GROUPS.items() if distance in ds)
    y_off, z_off = placement_offset(distance, placement)
    rng = np.random.default_rng(frame_seed(di, pi, frame))
    yaw, pitch = rng.uniform(-TILT_DEG, TILT_DEG, 2)
    axis_u, axis_v = board_axes(yaw, pitch)
    origin = np.array([distance, y_off, z_off])
    corners = plate_corners(origin, axis_u, axis_v)
    assert inside_camera(corners) and inside_lidar(corners), (distance, placement, yaw, pitch)
    spacing = grid_spacing(grid, distance)
    sg = GRIDS[grid]['sigma'] if sigma is None else sigma
    pts, intens, gt = make_board_cloud(rng, spacing, sg, origin, axis_u, axis_v)
    if wall:
        pts, intens = add_wall(np.random.default_rng(5000 + frame_seed(di, pi, frame)),
                               pts, intens, spacing, sg, origin, axis_u, axis_v)
    incidence = float(np.degrees(np.arccos(abs(np.cross(axis_u, axis_v) @ (origin / np.linalg.norm(origin))))))
    return dict(key=f'{grid}/{distance:.1f}/{placement}/{frame}', group=group, distance=distance,
                placement=placement, frame=frame, pts=pts, intens=intens, gt=gt,
                roi=roi_for(origin), origin=origin, axis_u=axis_u, axis_v=axis_v,
                meta=dict(origin=origin.tolist(), yaw_deg=float(yaw), pitch_deg=float(pitch),
                          incidence_deg=incidence, spacing_m=spacing, sigma_m=sg,
                          n_points=int(len(pts))))


def frames(grid: str, sigma: Optional[float] = None, wall: bool = True) -> Iterator[Dict[str, object]]:
    """Yield every frame of the protocol for one grid density."""
    for dist in DISTS:
        for placement in PLACEMENTS:
            for fi in range(FRAMES_PER_PLACEMENT):
                yield make_frame(grid, dist, placement, fi, sigma=sigma, wall=wall)


def cam_centers(gt_lidar):
    return (T_GT[:3, :3] @ np.asarray(gt_lidar).T).T + T_GT[:3, 3]


def project(points_cam):
    uv = (K @ (points_cam / points_cam[:, 2:3]).T).T
    return uv[:, :2]


# ---- camera image ---------------------------------------------------------
def _marker_image(marker_id: int, side_px: int) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dictionary, marker_id, side_px)
    return cv2.aruco.drawMarker(dictionary, marker_id, side_px)  # OpenCV < 4.7


def _board_texture(mm_per_px: float = 1.0):
    """White plate with the four ArUco markers; alpha = 0 inside the holes.
    Texture pixel (c, r) is the board point x = (c + 0.5) * s - HALF_W,
    y = HALF_H - (r + 0.5) * s (s in metres per pixel)."""
    s = mm_per_px / 1000.0
    w, h = int(round(2 * HALF_W / s)), int(round(2 * HALF_H / s))
    tex = np.full((h, w), 235, dtype=np.uint8)
    side = int(round(MARKER_SIZE / s))
    for (mx, my), mid in MARKER_IDS.items():
        c0 = int(round((mx - MARKER_SIZE / 2 + HALF_W) / s))
        r0 = int(round((HALF_H - my - MARKER_SIZE / 2) / s))
        tex[r0:r0 + side, c0:c0 + side] = _marker_image(mid, side)
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    x = (cols + 0.5) * s - HALF_W
    y = HALF_H - (rows + 0.5) * s
    alpha = np.ones((h, w), dtype=np.float32)
    for hx, hy in HOLES:
        alpha[np.hypot(x - hx, y - hy) < HOLE_R] = 0.0
    return tex, alpha, s


def render_camera_image(fr: Dict[str, object], background: int = 70, supersample: int = 2,
                        noise_sigma: float = 2.0, seed: int = 0) -> np.ndarray:
    """Pinhole (distortion-free) rendering of the board of frame `fr` (BGR uint8).

    The board frame seen by the camera has x pointing image-right and y image-up,
    i.e. x = -u and y = v in the simulator's (u, v) plate coordinates; the hole
    and marker layouts are symmetric under u -> -u, so the LiDAR cloud and the
    image describe the same physical board."""
    tex, alpha, s = _board_texture()
    origin = np.asarray(fr['origin'], dtype=float)
    e_x = -np.asarray(fr['axis_u'], dtype=float)
    e_y = np.asarray(fr['axis_v'], dtype=float)
    r_cl, t_cl = T_GT[:3, :3], T_GT[:3, 3]
    r1, r2 = r_cl @ e_x, r_cl @ e_y
    t = r_cl @ origin + t_cl
    a = np.array([[s, 0.0, 0.5 * s - HALF_W], [0.0, -s, HALF_H - 0.5 * s], [0.0, 0.0, 1.0]])
    k_ss = K.copy()
    k_ss[:2] *= supersample
    # pixel centers: original pixel j spans supersampled pixels [s*j, s*j + s - 1]
    k_ss[:2, 2] += 0.5 * (supersample - 1)
    hom = k_ss @ np.column_stack((r1, r2, t)) @ a
    size = (IMAGE_WH[0] * supersample, IMAGE_WH[1] * supersample)
    warped = cv2.warpPerspective(tex.astype(np.float32), hom, size, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(alpha, hom, size, flags=cv2.INTER_LINEAR)
    img = mask * warped + (1.0 - mask) * float(background)
    img = cv2.resize(img, IMAGE_WH, interpolation=cv2.INTER_AREA)
    if noise_sigma > 0:
        img = img + np.random.default_rng(seed).normal(0.0, noise_sigma, img.shape)
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


# ---- files ----------------------------------------------------------------
def write_pcd(path: Path, pts: np.ndarray, intens: np.ndarray) -> None:
    """ASCII PCD with an intensity field (the detector reads intensity from ASCII PCDs)."""
    header = (
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\n"
        f"TYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {len(pts)}\nHEIGHT 1\n"
        f"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(pts)}\nDATA ascii\n"
    )
    with Path(path).open("w") as f:
        f.write(header)
        np.savetxt(f, np.column_stack((pts, intens)), fmt="%.4f %.4f %.4f %.1f")


def write_dataset_config(root: Path) -> None:
    """camera_intrinsics.yaml and board_config.yaml of the simulated sensors."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    camera = {"fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
              "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0}
    (root / "camera_intrinsics.yaml").write_text(yaml.safe_dump(camera, sort_keys=False), encoding="utf-8")
    (root / "board_config.yaml").write_text(yaml.safe_dump(BOARD_CONFIG, sort_keys=False), encoding="utf-8")


def write_sample(root: Path, sample_id: str, fr: Dict[str, object], noise_sigma: float = 2.0) -> Path:
    """samples/<sample_id>/{image.png, cloud.pcd, meta.json}; meta.json carries the
    operator ROI and the ground-truth hole centers. `noise_sigma` is the image
    noise in grey levels (0 keeps the PNG small)."""
    sample_dir = Path(root) / "samples" / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(sample_dir / "image.png"), render_camera_image(fr, noise_sigma=noise_sigma))
    write_pcd(sample_dir / "cloud.pcd", fr['pts'], fr['intens'])
    meta = {
        "sample_id": sample_id,
        "source": "p2calib.simulator",
        "frame_key": fr['key'],
        "lidar_roi": fr['roi'],
        "gt_lidar_centers": np.asarray(fr['gt']).tolist(),
        "gt_camera_centers": cam_centers(fr['gt']).tolist(),
        "gt_T_cam_lidar": T_GT.tolist(),
        "frame": fr['meta'],
    }
    (sample_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return sample_dir
