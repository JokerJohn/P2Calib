#!/usr/bin/env python3
"""Run the P2Calib variants on the synthetic acquisition protocol.

Protocol (p2calib.simulator): 6 distances x 5 placements x 2 frames per grid
density ('single', 'accum'); geometry and sensor noise are fixed per frame,
the detector fixes the seed of its
plane RANSAC, so the repetitions of --seeds return identical detections. Variants:

  baseline     raster pipeline, no prior
  radius_only  radius prior (fixed-radius rim fit, shared rim bias)
  rect_only    layout prior (rigid-rectangle screening and projection)
  full         radius prior + layout prior (P2Calib)

and, with --all-variants, the radius prior used as a tolerance band around a
free circle (radius_tol / radius_tol30 / radius_tol60, +/-10/30/60 mm).

Metrics: a frame counts as detected when four centers are returned and their
mean distance to the ground truth is below 50 mm. Per variant: mean hole-center
error [mm] (all frames and per distance group), detection counts, and per seed
the joint extrinsic over the detected frames (rotation / translation error,
joint residual) and the leave-one-frame-out reprojection error [px]; the
camera branch is exact in simulation.

Usage:
  python scripts/run_synth_protocol.py --out results/synth_protocol.json
  python scripts/run_synth_protocol.py --grids accum --seeds 7 --quick
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from p2calib import simulator as P  # noqa: E402
from p2calib.feature_detector import FeatureDetectionSettings, detect_lidar_features  # noqa: E402
from p2calib.models import BoardConfig  # noqa: E402
from p2calib.solver import solve_rigid_transform  # noqa: E402

VARIANTS = {
    'baseline':    dict(lidar_type='mid360', use_circle_prior=False, use_rect_template=False),
    'radius_only': dict(lidar_type='fs', use_circle_prior=True,  use_rect_template=False),
    'rect_only':   dict(lidar_type='fs', use_circle_prior=False, use_rect_template=True),
    'full':        dict(lidar_type='fs', use_circle_prior=True,  use_rect_template=True),
}
TOLERANCE_VARIANTS = {
    'radius_tol':   dict(lidar_type='fs', use_circle_prior=True, use_rect_template=False, radius_tolerance_m=0.010),
    'radius_tol30': dict(lidar_type='fs', use_circle_prior=True, use_rect_template=False, radius_tolerance_m=0.030),
    'radius_tol60': dict(lidar_type='fs', use_circle_prior=True, use_rect_template=False, radius_tolerance_m=0.060),
}
GATE_M = 0.05
NOISE_SIGMAS_MM = [5, 10, 15, 25, 35, 50]
NOISE_GROUP = 'mid'


def seed_all(value: int) -> None:
    o3d.utility.random.seed(value)
    np.random.seed(value)


def make_settings(**kw) -> FeatureDetectionSettings:
    s = FeatureDetectionSettings()
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def rot_err_deg(r_est: np.ndarray, r_gt: np.ndarray) -> float:
    cosang = (np.trace(r_est.T @ r_gt) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))


def match_centers(detected: np.ndarray, gt: np.ndarray):
    """Greedy nearest matching; returns (per-GT-hole error (m), detected reordered to GT order)."""
    errs, order, used = [], [], set()
    for g in gt:
        d = np.linalg.norm(detected - g, axis=1)
        for idx in np.argsort(d):
            if int(idx) not in used:
                used.add(int(idx))
                errs.append(float(d[idx]))
                order.append(int(idx))
                break
    return np.asarray(errs), detected[order]


def stats(values):
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if len(arr) == 0:
        return {'mean': None, 'std': None, 'n': 0}
    return {'mean': float(arr.mean()), 'std': float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            'n': int(len(arr))}


def frame_result(centers, gt):
    if centers is None or len(centers) != 4:
        return None
    errs, matched = match_centers(np.asarray(centers, float), np.asarray(gt, float))
    if errs.mean() > GATE_M:
        return None
    return {'err_mm': float(errs.mean() * 1000), 'matched': matched}


def joint_metrics(frames):
    """Joint SVD extrinsic over the detected frames and its LOO reprojection error."""
    if len(frames) < 2:
        return None
    lidar = np.vstack([f['matched'] for f in frames])
    cam = np.vstack([P.cam_centers(f['gt']) for f in frames])
    t, rmse, _ = solve_rigid_transform(lidar, cam)
    out = {'n_frames': len(frames),
           'rot_err_deg': rot_err_deg(t[:3, :3], P.T_GT[:3, :3]),
           'trans_err_mm': float(np.linalg.norm(t[:3, 3] - P.T_GT[:3, 3]) * 1000),
           'joint_rmse_mm': float(rmse * 1000), 'loo_px': None}
    if len(frames) >= 3:
        errs = []
        for h in range(len(frames)):
            keep = [i for i in range(len(frames)) if i != h]
            th, _, _ = solve_rigid_transform(np.vstack([frames[i]['matched'] for i in keep]),
                                             np.vstack([P.cam_centers(frames[i]['gt']) for i in keep]))
            pc = (th[:3, :3] @ frames[h]['matched'].T).T + th[:3, 3]
            errs.append(float(np.linalg.norm(P.project(pc) - P.project(P.cam_centers(frames[h]['gt'])),
                                             axis=1).mean()))
        out['loo_px'] = float(np.mean(errs))
    return out


def aggregate_joint(per_seed):
    valid = [j for j in per_seed if j is not None]
    if not valid:
        return None
    out = {'n_seeds': len(valid), 'n_frames': stats([j['n_frames'] for j in valid])}
    for m in ('rot_err_deg', 'trans_err_mm', 'joint_rmse_mm', 'loo_px'):
        out[m] = stats([j[m] for j in valid])
    return out


def summarize(seed_runs, frame_info, keys=None):
    keys = list(frame_info) if keys is None else keys
    block = {'center_mm': {}, 'det': {}}
    subsets = ([('all', lambda f: True)]
               + [(g, (lambda f, g=g: f['group'] == g)) for g in P.GROUPS]
               + [(p, (lambda f, p=p: f['placement'] == p)) for p in P.PLACEMENTS])
    for name, pred in subsets:
        vals, ok, total = [], 0, 0
        for runs in seed_runs.values():
            for k in keys:
                if not pred(frame_info[k]):
                    continue
                total += 1
                if runs.get(k) is not None:
                    ok += 1
                    vals.append(runs[k]['err_mm'])
        block['center_mm'][name], block['det'][name] = stats(vals), [ok, total]
    per_seed = []
    for runs in seed_runs.values():
        fr = [{'matched': runs[k]['matched'], 'gt': frame_info[k]['gt']} for k in keys if runs.get(k) is not None]
        per_seed.append(joint_metrics(fr))
    block['joint'] = aggregate_joint(per_seed)
    return block


def detect_all(board, frame_iter, variants, seeds, workdir: Path, verbose=True):
    info, runs = {}, {v: {s: {} for s in seeds} for v in variants}
    pcd = workdir / 'frame.pcd'
    for fr in frame_iter:
        info[fr['key']] = dict(group=fr['group'], distance=fr['distance'], placement=fr['placement'],
                               gt=np.asarray(fr['gt']).tolist())
        P.write_pcd(pcd, fr['pts'], fr['intens'])
        for v, cfg in variants.items():
            for s in seeds:
                seed_all(s)
                det = detect_lidar_features(pcd, board, fr['roi'], make_settings(**cfg))
                runs[v][s][fr['key']] = frame_result(np.asarray(det.centers_lidar) if det.ok else None, fr['gt'])
        if verbose:
            okc = {v: sum(runs[v][s][fr['key']] is not None for s in seeds) for v in variants}
            print(f"{fr['key']:24s} " + ' '.join(f'{v}={okc[v]}/{len(seeds)}' for v in variants), flush=True)
    return info, runs


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items() if k != 'matched'}
    if isinstance(obj, list):
        return [to_jsonable(v) for v in obj]
    return obj


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=Path('results/synth_protocol.json'))
    ap.add_argument('--grids', nargs='+', default=list(P.GRIDS), choices=list(P.GRIDS))
    ap.add_argument('--seeds', nargs='+', type=int, default=[7, 17, 27])
    ap.add_argument('--all-variants', action='store_true', help='also run the radius tolerance-band variants')
    ap.add_argument('--noise-sweep', action='store_true', help='range-noise sweep on the mid group')
    ap.add_argument('--quick', action='store_true', help='one frame per placement (half the protocol)')
    ap.add_argument('--no-wall', action='store_true', help='omit the background wall (faster)')
    args = ap.parse_args()

    variants = dict(VARIANTS, **(TOLERANCE_VARIANTS if args.all_variants else {}))
    board = BoardConfig(**P.BOARD_CONFIG)
    report = {'protocol': {'groups': P.GROUPS, 'placements': P.PLACEMENTS, 'grids': P.GRIDS,
                           'frames_per_placement': 1 if args.quick else P.FRAMES_PER_PLACEMENT,
                           'seeds': args.seeds, 'gate_mm': GATE_M * 1000, 'wall': not args.no_wall},
              'grids': {}, 'noise_sweep': {}}

    def frame_iter(grid, sigma=None, group=None):
        for fr in P.frames(grid, sigma=sigma, wall=not args.no_wall):
            if args.quick and fr['frame'] > 0:
                continue
            if group is not None and fr['group'] != group:
                continue
            yield fr

    with tempfile.TemporaryDirectory(prefix='p2calib_synth_') as tmp:
        workdir = Path(tmp)
        for grid in args.grids:
            info, runs = detect_all(board, frame_iter(grid), variants, args.seeds, workdir)
            report['grids'][grid] = {v: summarize(runs[v], info) for v in variants}
            print(f'\n[{grid}] variant       center err [mm]  detected   rot [deg]  trans [mm]  LOO [px]')
            for v in variants:
                b = report['grids'][grid][v]
                j = b['joint']
                c = b['center_mm']['all']['mean']
                line = f"[{grid}] {v:13s} {c if c is None else round(c, 2)!s:>15}  {b['det']['all']!s:>9}"
                if j:
                    line += (f"  {j['rot_err_deg']['mean']:9.4f}  {j['trans_err_mm']['mean']:10.2f}"
                             f"  {(j['loo_px']['mean'] or float('nan')):8.3f}")
                print(line, flush=True)
            print()
        if args.noise_sweep:
            for grid in args.grids:
                report['noise_sweep'][grid] = {}
                for sig in NOISE_SIGMAS_MM:
                    info, runs = detect_all(board, frame_iter(grid, sigma=sig / 1000.0, group=NOISE_GROUP),
                                            variants, args.seeds, workdir, verbose=False)
                    report['noise_sweep'][grid][str(sig)] = {
                        v: {k: summarize(runs[v], info)[k] for k in ('center_mm', 'det')} for v in variants}
                    print(f'[{grid}] noise {sig} mm: ' + ', '.join(
                        f"{v} {report['noise_sweep'][grid][str(sig)][v]['center_mm']['all']['mean']}"
                        for v in variants), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(to_jsonable(report), indent=1))
    print('saved', args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
