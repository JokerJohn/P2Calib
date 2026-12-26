"""P2Calib: LiDAR-camera extrinsic calibration with pattern priors on a four-hole board.

The LiDAR hole-center detector with the radius and layout priors lives in
:mod:`p2calib.feature_detector`; the closed-form multi-view solver in
:mod:`p2calib.solver`; dataset I/O in :mod:`p2calib.dataset_loader`; the
interactive workbench in :mod:`p2calib.app`.
"""

__all__ = ["__version__"]

__version__ = "1.0.0"
