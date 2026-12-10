"""Check recorded camera-pose consistency for a pair of Skull 2 images.

Run from any directory with::

    python scripts/local/check_skull_pose_consistency.py

The script loads two cropped Skull 2 views, finds RANSAC-verified SIFT tracks,
and reports their reprojection error using the recorded poses.  It then runs
the same fit with pose refinement enabled as a comparison.  No files are
created or modified.
"""

from pathlib import Path
from typing import cast

import cv2 as cv
import numpy as np

import bundle_adjustment as ba
import reconstruction_utils as utils


ROOT = Path(__file__).resolve().parents[2]
IMAGE_NAMES = ("image_cropped_0004.png", "image_cropped_0005.png")
IMAGE_DIR = ROOT / "data/skull_undistorted_2"
POSE_FILE = ROOT / "data/skull_distorted_2/poses.csv"
CALIBRATION_FILE = ROOT / "data/camera_calibration.npz"


def summarize(label, result):
    """Print reprojection-error statistics for one bundle-adjustment result."""
    errors = result.optimization.reprojection_errors_px
    print(f"{label}:")
    print(f"  tracks:       {result.track_count}")
    print(f"  observations: {len(result.observations)}")
    print(f"  mean error:   {errors.mean():.3f} px")
    print(f"  median error: {np.median(errors):.3f} px")
    print(f"  RMS error:    {np.sqrt(np.mean(errors**2)):.3f} px")
    print(f"  95th percent: {np.percentile(errors, 95):.3f} px")
    print(f"  max error:    {errors.max():.3f} px")


def main():
    """Compare recorded-pose and pose-refined reprojection errors."""
    images, cutouts, camera_matrix, poses = utils.load_images(
        IMAGE_NAMES, IMAGE_DIR, POSE_FILE, CALIBRATION_FILE
    )
    masks = utils.create_masks(images, cutouts)

    images = cast(list[np.ndarray], images)
    cutouts = cast(list[np.ndarray], cutouts)

    recorded = ba.refine_from_images(
        images,
        masks,
        poses,
        camera_matrix,
        [(0, 1)],
        optimize_poses=False,
        max_points=500,
        max_nfev=100,
    )
    summarize("Recorded poses", recorded)

    refined = ba.refine_from_images(
        images,
        masks,
        poses,
        camera_matrix,
        [(0, 1)],
        optimize_poses=True,
        max_points=500,
        max_nfev=100,
    )
    summarize("Pose refinement enabled", refined)

    rotation_changes = []
    translation_changes = []
    for original, updated in zip(
        poses[1:], refined.optimization.camera_poses[1:]
    ):
        correction = updated @ np.linalg.inv(original)
        rotation_vector, _ = cv.Rodrigues(correction[:3, :3])
        rotation_changes.append(np.linalg.norm(rotation_vector))
        translation_changes.append(np.linalg.norm(correction[:3, 3]))
    print("Pose changes for camera 2 relative to the recorded pose:")
    print(f"  rotation:    {np.degrees(rotation_changes[0]):.3f} deg")
    print(f"  translation: {translation_changes[0] * 1000:.3f} mm")
    print(
        "Interpretation: the recorded-pose reprojection error measures "
        "image/pose consistency; the refined result is not ground truth."
    )


if __name__ == "__main__":
    main()
