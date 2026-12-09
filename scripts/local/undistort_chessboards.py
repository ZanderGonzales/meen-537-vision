"""Undistort images using previously saved camera calibration parameters.

Example usage from the project root::

    python scripts/local/undistort_chessboards.py \
        --calibration data/camera_calibration.npz \
        --input-dir data/20261113_033337_203318 \
        --output-dir data/undistorted_chessboards

By default, the original calibrated camera projection is preserved. To use
OpenCV's optimized output projection instead, pass ``--optimal-projection``.
Use ``--alpha`` to control that optimized projection's balance between
cropping invalid borders and preserving the original field of view. For
example::

    python scripts/local/undistort_chessboards.py \
        --calibration data/camera_calibration.npz \
        --input-dir data/new_images \
        --output-dir data/new_images_undistorted \
        --optimal-projection \
        --alpha 0.5 \
        --crop

Cropping is disabled by default, so the complete undistorted frame is kept
unless ``--crop`` is provided. With the default projection, the original
camera matrix is used as the output projection and the full image dimensions
are retained.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2 as cv
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "20261113_033337_203318"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "undistorted_chessboards"
DEFAULT_CALIBRATION_FILE = PROJECT_ROOT / "data" / "camera_calibration.npz"


def parse_args() -> argparse.Namespace:
    """Parse paths and projection options for image undistortion.

    Returns
    -------
    argparse.Namespace
        Parsed input/output paths, calibration path, projection balance, and
        flags controlling optimized projection and ROI cropping.
    """
    parser = argparse.ArgumentParser(
        description="Undistort images using saved camera calibration parameters."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing images to undistort.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for undistorted images.",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION_FILE,
        help="Calibration .npz file created by calibrate_camera.py.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help=(
            "Optimized-projection balance: 0 crops invalid borders; "
            "1 keeps all pixels. Used only with --optimal-projection."
        ),
    )
    parser.add_argument(
        "--optimal-projection",
        action="store_true",
        help=(
            "Use OpenCV's optimized output projection instead of the original "
            "calibrated camera matrix."
        ),
    )
    parser.add_argument(
        "--crop",
        action="store_true",
        help="Crop the output to the valid region and remove black borders.",
    )
    return parser.parse_args()


def main() -> None:
    """Undistort each supported image using a saved camera calibration.

    The calibration archive supplies the intrinsic matrix, distortion
    coefficients, and expected image size. Every image is checked against that
    size, undistorted with either the original or optimized projection, and
    written under the same filename in the output directory.

    Raises
    ------
    FileNotFoundError
        If no input images exist or the calibration archive is missing.
    ValueError
        If ``alpha`` is outside ``[0, 1]`` or an image size differs from the
        calibration size.
    OSError
        If an undistorted image cannot be written.
    """
    args = parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha must be between 0 and 1.")

    image_paths = sorted(
        path
        for pattern in ("*.png", "*.jpg", "*.jpeg")
        for path in args.input_dir.glob(pattern)
    )
    if not image_paths:
        raise FileNotFoundError(f"No image files found in {args.input_dir}")

    with npz_file(args.calibration) as calibration:
        camera_matrix = calibration["camera_matrix"]
        distortion_coefficients = calibration["distortion_coefficients"]
        calibration_size = tuple(int(value) for value in calibration["image_size"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    processed = 0
    skipped = 0
    new_camera_matrix = None
    roi = None

    for image_path in image_paths:
        image = cv.imread(str(image_path))
        if image is None:
            print(f"Could not read {image_path}")
            skipped += 1
            continue

        height, width = image.shape[:2]
        image_size = (width, height)
        if image_size != calibration_size:
            raise ValueError(
                f"{image_path} has size {image_size}, but calibration was created "
                f"for {calibration_size}."
            )

        if new_camera_matrix is None:
            if args.optimal_projection:
                new_camera_matrix, roi = cv.getOptimalNewCameraMatrix(
                    camera_matrix,
                    distortion_coefficients,
                    image_size,
                    args.alpha,
                    image_size,
                )
                print(f"Using optimized projection with ROI {roi}")
            else:
                new_camera_matrix = camera_matrix.copy()
                roi = (0, 0, width, height)
                print("Using the original calibrated camera projection")

        valid_new_camera_matrix = new_camera_matrix
        valid_roi = roi
        if valid_new_camera_matrix is None or valid_roi is None:
            raise RuntimeError("Failed to compute the undistortion transform.")

        undistorted = cv.undistort(
            image,
            camera_matrix,
            distortion_coefficients,
            None,
            valid_new_camera_matrix,
        )

        if args.crop:
            x, y, roi_width, roi_height = valid_roi
            undistorted = undistorted[
                y : y + roi_height,
                x : x + roi_width,
            ]

        output_path = args.output_dir / image_path.name
        if not cv.imwrite(str(output_path), undistorted):
            raise OSError(f"Could not write {output_path}")
        processed += 1
        print(f"{image_path.name} -> {output_path}")

    print(f"Processed {processed} images; skipped {skipped}.")


def npz_file(path: Path) -> np.lib.npyio.NpzFile:
    """Open a calibration archive after checking that it exists.

    Parameters
    ----------
    path : pathlib.Path
        Path to the ``.npz`` calibration archive.

    Returns
    -------
    numpy.lib.npyio.NpzFile
        Lazily loaded NumPy archive; callers should use it as a context
        manager.

    Raises
    ------
    FileNotFoundError
        If ``path`` is not an existing file.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Calibration file not found: {path}. " "Run calibrate_camera.py first."
        )
    return np.load(path)


if __name__ == "__main__":
    start_time = time.perf_counter()
    try:
        main()
    finally:
        print(f"Elapsed time: {time.perf_counter() - start_time:.2f} seconds")
