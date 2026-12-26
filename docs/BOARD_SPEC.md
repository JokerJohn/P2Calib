# Four-Hole Board: Behavioural Specification

SPDX-License-Identifier: MIT. Copyright (c) 2026 Xiangcheng Hu.

This document specifies the board model, the camera-side board localisation and the hole-ordering convention of P²Calib. It is derived from two sources only: the CAD description of the board, as given by the fields of `board_config.yaml`, and black-box input/output records of the package (Section 6). The implementation in `p2calib/feature_detector.py` (`board_layout`, `locate_board_in_camera`, `order_hole_centers` and their helpers) is written against this specification.

## 1. Board Frame

The board frame has its origin at the board centre, the x axis pointing right and the y axis pointing up as seen from the printed (camera-facing) side, and the z axis pointing out of the board towards the viewer. All board points lie on z = 0. Lengths are in metres.

## 2. Board Layout

The layout is computed from six `board_config.yaml` fields:

| Field | Meaning |
|---|---|
| `marker_size` | side length s of each square ArUco marker |
| `delta_width_qr_center` | horizontal offset a of every marker centre from the board centre |
| `delta_height_qr_center` | vertical offset b of every marker centre from the board centre |
| `delta_width_circles` | horizontal distance W between the hole centres |
| `delta_height_circles` | vertical distance H between the hole centres |
| `circle_radius` | hole radius r (used by the hole-outline projection and the LiDAR side) |

**Cells.** The board has four cells, named by the quadrant signs (σx, σy) of the board frame and listed in the fixed traversal order top-left, top-right, bottom-right, bottom-left (clockwise as seen from the front):

| Cell | (σx, σy) | Marker id | Marker centre | Hole centre |
|---|---|---|---|---|
| top-left | (−1, +1) | 1 | (−a, +b, 0) | (−W/2, +H/2, 0) |
| top-right | (+1, +1) | 2 | (+a, +b, 0) | (+W/2, +H/2, 0) |
| bottom-right | (+1, −1) | 4 | (+a, −b, 0) | (+W/2, −H/2, 0) |
| bottom-left | (−1, −1) | 3 | (−a, −b, 0) | (−W/2, −H/2, 0) |

The marker ids follow the published board design: ids 1 and 2 on the top row (left, right), ids 3 and 4 on the bottom row (left, right), all from the ArUco dictionary `DICT_6X6_250`.

**Marker corners.** The four corners of the marker with centre (cx, cy) are listed in the ArUco corner convention of the printed marker, top-left, top-right, bottom-right, bottom-left:

    (cx − s/2, cy + s/2, 0), (cx + s/2, cy + s/2, 0), (cx + s/2, cy − s/2, 0), (cx − s/2, cy − s/2, 0).

Each coordinate is evaluated in double precision as (σ · a) ± s/2 and stored as float32; this is the precision OpenCV's pose solver receives. Hole centres are stored as float64 and are listed in the cell order above.

## 3. Camera-Side Board Localisation

Input: the colour image, the optional image ROI quadrilateral, the camera intrinsics (pinhole matrix K and the five distortion coefficients k1, k2, p1, p2, k3), the board layout and the minimum marker count m of `FeatureDetectionSettings.min_aruco_markers`.

1. **Marker detection.** Markers are detected on the ROI-masked colour image with the `DICT_6X6_250` dictionary, OpenCV's default detector parameters and sub-pixel corner refinement (`CORNER_REFINE_SUBPIX`). The detections keep OpenCV's output order; each record is `{"id": int, "corners": [[u, v] x 4]}` with the corners in the marker's own corner order.
2. **Count check.** The required count is max(1, m). All detected markers count, including ids that are not on the board. Fewer detections than required end the localisation with the message `Only N ArUco markers detected; at least M required.`
3. **Correspondences.** For every detection, in detection order, whose id is one of the four board ids, the four board-frame corners of that id are paired with the four detected pixel corners, corner by corner. Detections with other ids are ignored. No correspondence at all ends the localisation with `No known board markers were detected.`
4. **Pose.** The board-to-camera pose (rotation vector, translation) is the result of OpenCV's default iterative PnP solver on the stacked float32 correspondences with K and the distortion coefficients. An OpenCV exception is reported with its text; a failed solve with `Board pose estimation failed.`
5. **Hole centres.** The hole centres are mapped into the camera frame, p_cam = R(rvec) p_board + t, ordered with the camera-mode rule of Section 4, and projected to pixels with the camera model at the identity pose. The board-frame hole centre that belongs to each ordered camera-frame centre is kept for the hole-outline projection and the ellipse check that follow.

## 4. Hole-Ordering Convention

The four hole centres are always reported in one geometric order, so that a camera-side set and a LiDAR-side set of the same board can be matched index by index (up to the 180-degree ambiguity of the rectangle, which `solver.consistent_hole_orders` resolves across samples).

**View plane.** Each 3-D centre is mapped to a 2-D view-plane coordinate (u, v):

- camera mode (camera frame: x right, y down, z forward): (u, v) = (x, y);
- LiDAR mode (LiDAR frame: x forward, y left, z up): (u, v) = (−y, −z), i.e. the same image-like axes for a forward-looking LiDAR.

**Rule.** For exactly four points:

1. compute the centroid of the four (u, v) points and the polar angle θ_i = atan2(v_i − v̄, u_i − ū) ∈ (−π, π] of each point about it;
2. sort the points by increasing θ (ties keep the input order); the first point is the start corner;
3. orientation: let o = (u1 − u0)(v2 − v0) − (v1 − v0)(u2 − u0) be the signed turn of the first three sorted points. If o > 0, the traversal direction is reversed while the start corner is kept, i.e. the order (0, 1, 2, 3) becomes (0, 3, 2, 1); if o ≤ 0 the sorted order is kept.

For a convex quadrilateral, the result therefore starts at the corner with the smallest polar angle and runs with non-positive signed turn in the (u, v) plane. For an unrotated board this is the corner order (−u, −v), (−u, +v), (+u, +v), (+u, −v) about the centroid. Any other number of points is returned unchanged. The mode string `"lidar"` selects LiDAR mode; every other value selects camera mode.

**Reordering attached data.** When data belong to the centres (board-frame centres on the camera side, hole records on the LiDAR side), the same index permutation is applied to them. Hole records are shallow-copied and renumbered `id = 1..4` in the new order; a hole list whose length is not four is returned unchanged.

## 5. Interfaces

| Function | Contract |
|---|---|
| `board_layout(board) -> BoardLayout` | Section 2; `marker_corners: Dict[int, float32 (4,3)]` in cell order, `hole_centers: float64 (4,3)` |
| `locate_board_in_camera(image, camera, layout, min_markers) -> BoardLocalisation` | Section 3; carries detections, pose, ordered camera/pixel/board hole centres, or the failure message |
| `hole_center_order(points, axis_mode) -> List[int]` | Section 4 permutation |
| `order_hole_centers(points, axis_mode) -> List[List[float]]` | Section 4, applied to the points |

## 6. Black-Box Records

The records below were taken from the package before the rewrite, by calling its public and module-level functions with chosen inputs and storing their outputs; they define the acceptance tests of the rewrite.

**Board layout.** Default board (s = 0.20, a = 0.55, b = 0.35, W = 0.50, H = 0.40), cell order top-left, top-right, bottom-right, bottom-left:

| Marker id | Corners (x, y), z = 0 |
|---|---|
| 1 | (−0.65, 0.45), (−0.45, 0.45), (−0.45, 0.25), (−0.65, 0.25) |
| 2 | (0.45, 0.45), (0.65, 0.45), (0.65, 0.25), (0.45, 0.25) |
| 4 | (0.45, −0.25), (0.65, −0.25), (0.65, −0.45), (0.45, −0.45) |
| 3 | (−0.65, −0.25), (−0.45, −0.25), (−0.45, −0.45), (−0.65, −0.45) |

Hole centres: (−0.25, 0.20), (0.25, 0.20), (0.25, −0.20), (−0.25, −0.20). Two further boards (s = 0.10, a = 0.70, b = 0.30, W = 0.46, H = 0.22; s = 0.17, a = 0.513, b = 0.333, W = 0.61, H = 0.37) were recorded bit-exactly in float32/float64.

**Ordering.** A 0.50 x 0.40 rectangle rotated in steps of 15 degrees, all 24 input permutations per step. The output never depends on the input permutation. With labels 0..3 = (−,+), (+,+), (+,−), (−,−) in a y-up plane, the camera-mode output at 0 degrees is (3, 0, 1, 2); the start corner advances by one label at the rotations where a new corner attains the smallest polar angle (between 30 and 45, 135 and 150, 210 and 225, 315 and 330 degrees). The LiDAR mode on the (y, z) plane gives (1, 2, 3, 0) at 0 degrees with the same transitions. Further records: 6000 random point sets in both modes, 500 point/payload pairs, degenerate sets (duplicate, collinear and coincident points, all permutations), sets of three and five points (returned unchanged).

**Camera localisation.** All eight synthetic demo samples, the smoke-test board and three real scenes of an FS dataset (r20_5_1, r20_5_7, r20_5_14), each with and without the image ROI, plus edge cases: an unreadable path, a blank image, an image with only foreign markers, a board image with one additional foreign marker, a board image masked to two markers and to one marker, each for m ∈ {−3, 0, 1, 2, 3, 4, 5}. Recorded: hole centres (camera and pixel), marker ids and corners, the projected and measured hole outlines, messages and a hash of the debug image. Example, demo sample `single_2.5m_center_0`, camera-frame hole centres in metres:

    (−0.199901, −0.229867, 2.602209)
    (−0.199484,  0.169950, 2.614292)
    ( 0.300289,  0.169884, 2.599215)
    ( 0.299872, −0.229933, 2.587132)

**LiDAR side.** For the same samples, the full (radius + layout prior) and the baseline variant: ordered hole centres, pre-projection centres, hole records and diagnostics.
