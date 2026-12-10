"""Shared image, pose, mask, and point-cloud utilities.

These helpers are used by both the sparse and dense reconstruction pipelines.
They intentionally contain no reconstruction algorithm or pipeline-specific
configuration.
"""

import csv
from pathlib import Path

import cv2 as cv
import numpy as np

# Camera-to-endpoint transform from the recorded TF output.
T_ENDPOINT_CAMERA = np.array(
    [
        [0, 1, 0, 0.038],
        [-1, 0, 0, 0.012],
        [0, 0, 1, 0.015],
        [0, 0, 0, 1.000],
    ]
)


def image_number(name):
    """Extract the first numeric component from an image filename.

    Parameters
    ----------
    name : str or pathlib.Path
        Image filename containing at least one underscore-separated numeric
        component.

    Returns
    -------
    int
        First numeric component from the filename stem.

    Raises
    ------
    StopIteration
        If the filename stem contains no numeric component.
    """
    return next(int(part) for part in Path(name).stem.split("_") if part.isdigit())


def camera_pose(row):
    """Convert one recorded endpoint pose to a camera-to-base transform.

    Parameters
    ----------
    row : mapping
        Recorded pose containing ``qx``, ``qy``, ``qz``, ``qw``, ``x_m``,
        ``y_m``, and ``z_m`` fields.

    Returns
    -------
    numpy.ndarray, shape (4, 4)
        Homogeneous camera-to-base transformation matrix.
    """
    quaternion = np.array([float(row[key]) for key in ("qx", "qy", "qz", "qw")])
    x, y, z, w = quaternion / np.linalg.norm(quaternion)
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    endpoint = np.eye(4)
    endpoint[:3, :3] = rotation
    endpoint[:3, 3] = [float(row[key]) for key in ("x_m", "y_m", "z_m")]
    return endpoint @ T_ENDPOINT_CAMERA


def skull_mask(image, cutout):
    """Generate an eroded GrabCut foreground mask from a white cutout.

    Parameters
    ----------
    image : numpy.ndarray
        Original BGR image.
    cutout : numpy.ndarray
        Same-sized BGR image with a white background around the foreground.

    Returns
    -------
    numpy.ndarray
        Eroded binary foreground mask with values 0 or 255.
    """
    labels = np.where(np.any(cutout < 250, axis=2), cv.GC_PR_FGD, cv.GC_BGD).astype(
        np.uint8
    )
    cv.setRNGSeed(0)
    # Keep Black from moving the line-specific Pyright ignore.
    # fmt: off
    cv.grabCut(
        image,
        labels,
        None,  # pyright: ignore[reportArgumentType, reportCallIssue]
        np.zeros((1, 65)),
        np.zeros((1, 65)),
        5,
        cv.GC_INIT_WITH_MASK,
    )
    # fmt: on
    mask = np.uint8((labels == cv.GC_FGD) | (labels == cv.GC_PR_FGD)) * 255
    # fmt: off
    return cv.erode(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11)))  # pyright: ignore[reportArgumentType, reportCallIssue]
    # fmt: on


def create_masks(images, cutouts):
    """Create conservative foreground masks for matching image/cutout pairs.

    Parameters
    ----------
    images : sequence of numpy.ndarray
        Original BGR images.
    cutouts : sequence of numpy.ndarray
        Same-sized white-background cutouts corresponding to ``images``.

    Returns
    -------
    list of numpy.ndarray
        Eroded binary foreground masks, one per image/cutout pair.

    Raises
    ------
    ValueError
        If any generated mask is empty.
    """
    masks = [skull_mask(image, cutout) for image, cutout in zip(images, cutouts)]
    if any(not mask.any() for mask in masks):
        raise ValueError("Both cutouts must contain a visible skull.")
    return masks


def load_images(image_names, image_dir, pose_file, calibration_file):
    """Load original images, cutouts, calibration, and camera poses.

    Parameters
    ----------
    image_names : sequence of str
        Cutout filenames to load.
    image_dir, pose_file, calibration_file : str or pathlib.Path
        Sources for the images, recorded poses, and calibration data.

    Returns
    -------
    images : list of numpy.ndarray
        Original BGR images corresponding to ``image_names``.
    cutouts : list of numpy.ndarray
        BGR cutout images.
    camera_matrix : numpy.ndarray, shape (3, 3)
        Calibrated camera intrinsic matrix.
    poses : numpy.ndarray, shape (N, 4, 4)
        Camera-to-base transformation matrix for each image.

    Raises
    ------
    FileNotFoundError
        If an original or cutout image cannot be read.
    ValueError
        If image names are duplicated, image sizes do not match calibration,
        or a recorded pose is missing or invalid.

    Notes
    -----
    Dense-stereo settings are deliberately not validated here so this helper
    can be shared by sparse and dense reconstruction.
    """
    image_dir = Path(image_dir)
    pose_file = Path(pose_file)
    calibration_file = Path(calibration_file)
    with np.load(calibration_file) as calibration:
        camera_matrix = calibration["camera_matrix"]
        image_size = tuple(int(value) for value in calibration["image_size"])
    with pose_file.open(newline="") as file:
        rows = {row["image_file"]: row for row in csv.DictReader(file)}

    originals = [f"image_{image_number(name):04d}.png" for name in image_names]
    if len(set(originals)) != len(originals):
        raise ValueError("Choose different images.")
    images = [cv.imread(str(image_dir / name)) for name in originals]
    cutouts = [cv.imread(str(image_dir / name)) for name in image_names]
    for name, image in zip(originals + list(image_names), images + cutouts):
        if image is None:
            raise FileNotFoundError(f"Could not read {image_dir / name}.")
        if image.shape[1::-1] != image_size:
            raise ValueError(
                f"{name} must match the calibrated size; do not crop or resize."
            )
    missing = [name for name in originals if name not in rows]
    if missing:
        raise ValueError("Missing recorded poses for: " + ", ".join(missing))
    poses = np.array([camera_pose(rows[name]) for name in originals])
    if not np.isfinite(poses).all():
        raise ValueError("Camera poses contain invalid values.")
    return images, cutouts, camera_matrix, poses


def save_point_cloud(path, cloud):
    """Write an ASCII XYZRGB PLY in Baxter's base frame.

    Parameters
    ----------
    path : str or pathlib.Path
        Destination PLY file.
    cloud : numpy.ndarray, shape (N, 6)
        Point cloud with XYZ coordinates in meters followed by RGB values.

    Raises
    ------
    OSError
        If the destination cannot be opened or written.
    """
    header = (
        f"ply\nformat ascii 1.0\ncomment Baxter base frame; meters\nelement vertex {len(cloud)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header"
    )
    np.savetxt(path, cloud, fmt=["%.6f"] * 3 + ["%d"] * 3, header=header, comments="")


def new_output_folder(image_names, parent_dir):
    """Create a versioned folder named for the selected image numbers.

    Parameters
    ----------
    image_names : sequence of str
        Cutout filenames whose image numbers form the folder name.
    parent_dir : str or pathlib.Path
        Parent directory for the new output folder.

    Returns
    -------
    pathlib.Path
        Newly created ``images_<numbers>`` folder, or its next available
        ``_vN`` variant.

    Raises
    ------
    OSError
        If the output folder cannot be created for a reason other than an
        existing folder with the same name.
    """
    numbers = "_".join(str(image_number(name)) for name in image_names)
    parent_dir = Path(parent_dir)
    version = 1
    while True:
        suffix = "" if version == 1 else f"_v{version}"
        folder = parent_dir / f"images_{numbers}{suffix}"
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            version += 1
