#!/usr/bin/env python3
"""Write a synthetic four-hole dataset in the GUI layout with p2calib.simulator.

Each sample is one protocol frame: a rendered camera image with the board's
ArUco markers and holes, the LiDAR cloud of the board (range noise, mixed-pixel
rim bleed) and a meta.json that carries the operator ROI and the ground-truth
hole centers. The LiDAR-to-camera ground truth is p2calib.simulator.T_GT.

Usage:
  python scripts/make_synthetic_dataset.py --out data/synthetic_demo
  python scripts/make_synthetic_dataset.py --out /tmp/synth --grid accum --wall
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from p2calib import simulator as P  # noqa: E402

DEFAULT_FRAMES = [
    (1.5, 'left'), (1.5, 'right'), (2.0, 'up'), (2.0, 'down'),
    (2.5, 'center'), (3.2, 'left'), (3.2, 'right'), (4.0, 'center'),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=Path('data/synthetic_demo'))
    ap.add_argument('--grid', choices=list(P.GRIDS), default='single')
    ap.add_argument('--wall', action='store_true', help='add the background wall (larger clouds)')
    ap.add_argument('--full-protocol', action='store_true', help='all 60 protocol frames instead of 8')
    ap.add_argument('--image-noise', type=float, default=0.0, help='image noise in grey levels (default 0)')
    args = ap.parse_args()

    P.write_dataset_config(args.out)
    if args.full_protocol:
        frames = [(d, p, f) for d in P.DISTS for p in P.PLACEMENTS for f in range(P.FRAMES_PER_PLACEMENT)]
    else:
        frames = [(d, p, 0) for d, p in DEFAULT_FRAMES]
    for d, p, f in frames:
        fr = P.make_frame(args.grid, d, p, f, wall=args.wall)
        sample_id = f"{args.grid}_{d:.1f}m_{p}_{f}"
        P.write_sample(args.out, sample_id, fr, noise_sigma=args.image_noise)
        print(f"{sample_id}: {fr['meta']['n_points']} points, incidence {fr['meta']['incidence_deg']:.1f} deg")
    print('dataset written to', args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
