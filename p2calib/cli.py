"""Command-line entry point: ``python -m p2calib [gui]`` launches the workbench."""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="p2calib",
        description="P2Calib: LiDAR-camera extrinsic calibration with pattern priors on a four-hole board.",
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("gui", help="Launch the PySide6 calibration workbench (default).")
    args = parser.parse_args(argv)

    if args.command in (None, "gui"):
        from .app import run

        return int(run())

    parser.print_help()
    return 2
