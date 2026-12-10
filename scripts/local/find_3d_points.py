"""Match two skull images and save 3D points in Baxter's base frame (meters).

Run from any directory: python scripts/local/find_3d_points.py
Images must be undistorted with the original matrix: no --optimal-projection.
The supplied tip-to-camera transform is assumed to use the optical camera frame.
Select same-size white-background cutouts; SIFT uses their original photos.
"""

import csv
import time
from pathlib import Path

import cv2 as cv
import numpy as np


# ------------------------------Settings------------------------------#

ROOT = Path(__file__).resolve().parents[2]
IMAGE_NAMES = ("image_cropped_0004.png", "image_cropped_0005.png")
IMAGE_DIR = ROOT / "data/skull_undistorted_2"
POSE_FILE = ROOT / "data/skull_distorted_2/poses.csv"
CALIBRATION_FILE = ROOT / "data/camera_calibration.npz"
OUTPUT_DIR = ROOT / "output/skull_3d"
MAX_ERROR_PX = 3.0
MIN_ANGLE_DEG = 1.0
CREATE_SIFT_DOCUMENTATION = False
CREATE_MATCH_DOCUMENTATION = False
CREATE_RANSAC_FULL_DOCUMENTATION = False
CREATE_RANSAC_PASSED_DOCUMENTATION = True

# Previous transform, retained for comparison.
T_ENDPOINT_CAMERA_OLD = np.array(
    [
        [0, 1, 0, 0.038250],
        [-1, 0, 0, 0.012000],
        [0, 0, 1, -0.142345],
        [0, 0, 0, 1.000000],
    ]
)

# Camera-to-endpoint transform from the recorded TF output; distances are meters.
T_ENDPOINT_CAMERA = np.array(
    [
        [0, 1, 0, 0.038],
        [-1, 0, 0, 0.012],
        [0, 0, 1, 0.015],
        [0, 0, 0, 1.000],
    ]
)

"""Transform taken from rosrun tf tf_echo right_gripper right_hand_camera
At time 1359569366.068
- Translation: [0.038, 0.012, 0.015]
- Rotation: in Quaternion [0.000, 0.000, -0.707, 0.707]
            in RPY (radian) [0.000, 0.000, -1.571]
            in RPY (degree) [0.000, 0.000, -90.000]"""


# -------------------------------Helpers------------------------------#


def image_number(name):
    """Extract the first numeric component from an image filename.

    Parameters
    ----------
    name : str or pathlib.Path
        Filename such as ``image_cropped_0004.png``.

    Returns
    -------
    int
        Numeric image identifier.

    Raises
    ------
    StopIteration
        If the stem contains no numeric component.
    """
    return next(int(part) for part in Path(name).stem.split("_") if part.isdigit())


def generate_foreground_mask(image, cutout):
    """Generate an eroded GrabCut foreground mask from a white cutout.

    Parameters
    ----------
    image : numpy.ndarray
        Original BGR image.
    cutout : numpy.ndarray
        Same-size edited image whose near-white pixels identify background.

    Returns
    -------
    numpy.ndarray
        Single-channel ``uint8`` mask with foreground pixels set to 255.
    """
    # White cutout pixels are background; GrabCut refines the remaining region.
    labels = np.where(np.any(cutout < 250, axis=2), cv.GC_PR_FGD, cv.GC_BGD).astype(
        np.uint8
    )
    cv.setRNGSeed(0)
    cv.grabCut(
        image,
        labels,
        None,
        np.zeros((1, 65)),
        np.zeros((1, 65)),
        5,
        cv.GC_INIT_WITH_MASK,
    )
    mask = np.uint8((labels == cv.GC_FGD) | (labels == cv.GC_PR_FGD)) * 255
    # Keep feature centers away from the object's boundary.
    return cv.erode(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11)))


def new_output_folder(image_names=None, parent_dir=None):
    """Create a versioned folder named for the selected image numbers.

    Parameters
    ----------
    image_names : sequence of str or None
        Names used in the folder suffix; defaults to ``IMAGE_NAMES``.
    parent_dir : path-like or None
        Parent output directory; defaults to ``OUTPUT_DIR``.

    Returns
    -------
    pathlib.Path
        Newly created folder, using ``_v2`` and later when necessary.
    """
    image_names = IMAGE_NAMES if image_names is None else image_names
    parent_dir = OUTPUT_DIR if parent_dir is None else Path(parent_dir)
    numbers = "_".join(str(image_number(name)) for name in image_names)
    version = 1
    while True:
        suffix = "" if version == 1 else f"_v{version}"
        folder = parent_dir / f"images_{numbers}{suffix}"
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            version += 1


def camera_pose(row):
    """Convert one recorded endpoint pose to a camera-to-base transform.

    Parameters
    ----------
    row : mapping
        CSV row containing ``x_m``, ``y_m``, ``z_m`` and quaternion fields
        ``qx``, ``qy``, ``qz``, and ``qw``.

    Returns
    -------
    numpy.ndarray, shape (4, 4)
        Homogeneous camera pose in Baxter's base frame.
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


# --------------------------Documentation images----------------------#


def document_sift(images, features, output_dir, image_names=None):
    """Write an annotated image showing every detected SIFT keypoint.

    Parameters
    ----------
    images : sequence of numpy.ndarray
        BGR source images.
    features : sequence of tuple
        OpenCV ``(keypoints, descriptors)`` pairs corresponding to ``images``.
    output_dir : pathlib.Path
        Destination for keypoint PNG files.
    image_names : sequence of str or None
        Names used to label outputs; defaults to ``IMAGE_NAMES``.
    """
    image_names = IMAGE_NAMES if image_names is None else image_names
    for name, image, (keypoints, _) in zip(image_names, images, features):
        preview = cv.drawKeypoints(
            image,
            keypoints,
            None,
            color=(0, 255, 0),
            flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        if not cv.imwrite(
            str(output_dir / f"keypoints_{image_number(name)}.png"), preview
        ):
            raise OSError("Could not save the keypoint visualization.")


def document_match(
    images,
    features,
    matches,
    output_dir,
    filename="matches_mutual.png",
    color=(0, 255, 0),
):
    """Save a visualization of feature matches between two images.

    Parameters
    ----------
    images : sequence of numpy.ndarray
        Two BGR images.
    features : sequence of tuple
        Two OpenCV ``(keypoints, descriptors)`` pairs.
    matches : sequence
        OpenCV match objects to draw.
    output_dir : pathlib.Path
        Destination directory.
    filename : str, default="matches_mutual.png"
        Output filename.
    color : tuple
        OpenCV BGR color, or ``(-1, -1, -1, -1)`` for random colors.
    """
    preview = cv.drawMatches(
        images[0],
        features[0][0],
        images[1],
        features[1][0],
        matches,
        None,
        matchColor=color,
        flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    if not cv.imwrite(str(output_dir / filename), preview):
        raise OSError(f"Could not save {filename}.")


def document_ransac_full(images, features, matches, inliers, output_dir):
    """Save separate visualizations for RANSAC inliers and rejected matches.

    ``inliers`` is interpreted elementwise alongside ``matches``; truthy
    entries are written in green and false entries in red.
    """
    accepted = [match for match, keep in zip(matches, inliers) if keep]
    rejected = [match for match, keep in zip(matches, inliers) if not keep]
    document_match(
        images, features, accepted, output_dir, "matches_ransac.png", (0, 255, 0)
    )
    document_match(
        images, features, rejected, output_dir, "matches_rejected.png", (0, 0, 255)
    )


def document_ransac_passed(images, features, matches, inliers, output_dir):
    """Save only RANSAC inliers with one random color per match.

    Parameters are the same as :func:`document_ransac_full`.
    """
    accepted = [match for match, keep in zip(matches, inliers) if keep]
    # OpenCV's -1 color requests a separate random color for each match.
    document_match(
        images,
        features,
        accepted,
        output_dir,
        "matches_ransac_passed.png",
        (-1, -1, -1, -1),
    )


def create_documentation(
    images, features, matches, inliers, output_dir, image_names=None
):
    """Create the enabled SIFT, match, and RANSAC diagnostic images.

    Parameters
    ----------
    images, features, matches, inliers : sequence
        Source images, feature data, candidate matches, and RANSAC flags.
    output_dir : pathlib.Path
        Destination directory for visualizations.
    image_names : sequence of str or None
        Optional source names for keypoint filenames.
    """
    if CREATE_SIFT_DOCUMENTATION:
        document_sift(images, features, output_dir, image_names)
    if CREATE_MATCH_DOCUMENTATION:
        document_match(images, features, matches, output_dir)
    if CREATE_RANSAC_FULL_DOCUMENTATION:
        document_ransac_full(images, features, matches, inliers, output_dir)
    if CREATE_RANSAC_PASSED_DOCUMENTATION:
        document_ransac_passed(images, features, matches, inliers, output_dir)


def save_point_cloud(path, cloud):
    """Write an ASCII XYZRGB PLY in Baxter's base frame.

    Parameters
    ----------
    path : path-like
        Output PLY path.
    cloud : numpy.ndarray, shape (N, 6)
        Rows containing ``X, Y, Z`` in meters followed by integer RGB values.
    """
    header = (
        f"ply\nformat ascii 1.0\ncomment Baxter base frame; meters\nelement vertex {len(cloud)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header"
    )
    np.savetxt(path, cloud, fmt=["%.6f"] * 3 + ["%d"] * 3, header=header, comments="")


def find_3d_points(
    image_names,
    image_dir,
    pose_file,
    output_root=OUTPUT_DIR,
    calibration_file=CALIBRATION_FILE,
    camera_poses_by_original=None,
):
    """Reconstruct one image pair with SIFT, RANSAC, and triangulation.

    Parameters
    ----------
    image_names : sequence of str
        Two cutout filenames.
    image_dir, pose_file, output_root, calibration_file : path-like
        Input and output locations.
    camera_poses_by_original : mapping or None
        Optional refined camera-to-base poses keyed by original image name.

    Returns
    -------
    numpy.ndarray, shape (N, 6)
        Colored XYZRGB points in Baxter's base frame.

    Raises
    ------
    FileNotFoundError, ValueError, RuntimeError
        If inputs are missing, inconsistent, or do not yield valid geometry.
    """
    image_dir = Path(image_dir)
    # ------------------------Load images and poses------------------------#
    with np.load(calibration_file) as calibration:
        camera_matrix = calibration["camera_matrix"]
        image_size = tuple(calibration["image_size"])

    with Path(pose_file).open(newline="") as file:
        poses = {row["image_file"]: row for row in csv.DictReader(file)}
    original_names = [f"image_{image_number(name):04d}.png" for name in image_names]
    cutouts = [cv.imread(str(image_dir / name)) for name in image_names]
    images = [cv.imread(str(image_dir / name)) for name in original_names]

    missing = [name for name, image in zip(image_names, cutouts) if image is None]
    missing += [name for name, image in zip(original_names, images) if image is None]
    if missing:
        raise FileNotFoundError(f'Could not read {", ".join(missing)} in {image_dir}.')
    if any(image.shape[1::-1] != image_size for image in images + cutouts):
        raise ValueError(
            "Image dimensions must match the calibration; do not crop or resize."
        )

    # Edited images use the pose recorded for their original numbered image.
    if camera_poses_by_original is None:
        camera_poses = [camera_pose(poses[name]) for name in original_names]
    else:
        missing_poses = [name for name in original_names if name not in camera_poses_by_original]
        if missing_poses:
            raise ValueError(
                "Missing refined camera poses for: " + ", ".join(missing_poses)
            )
        camera_poses = [
            np.asarray(camera_poses_by_original[name], dtype=np.float64)
            for name in original_names
        ]
    # Projection needs base-to-camera coordinates, the inverse of each camera pose.
    projections = [camera_matrix @ np.linalg.inv(pose)[:3] for pose in camera_poses]
    baseline = np.linalg.norm(camera_poses[0][:3, 3] - camera_poses[1][:3, 3])
    if baseline < 1e-6:
        raise ValueError("Choose two different camera positions for triangulation.")

    # -----------------------Mask the skull and find features---------------#
    output_dir = new_output_folder(image_names, output_root)
    print(f"Output folder: {output_dir}")
    masks = [generate_foreground_mask(image, cutout) for image, cutout in zip(images, cutouts)]
    for name, mask in zip(image_names, masks):
        if not cv.imwrite(str(output_dir / f"mask_{image_number(name)}.png"), mask):
            raise OSError("Could not save the skull mask.")
    sift = cv.SIFT_create()
    features = [
        sift.detectAndCompute(cv.cvtColor(image, cv.COLOR_BGR2GRAY), mask)
        for image, mask in zip(images, masks)
    ]
    (keypoints1, descriptors1), (keypoints2, descriptors2) = features

    if any(
        descriptors is None or len(descriptors) < 2
        for descriptors in (descriptors1, descriptors2)
    ):
        raise ValueError("Not enough distinctive features in these images.")

    # Keep a match only when both features choose each other as their best match.
    matches = cv.BFMatcher(cv.NORM_L2, crossCheck=True).match(
        descriptors1, descriptors2
    )

    if len(matches) < 8:
        raise ValueError(
            f"Only {len(matches)} matches; at least 8 are needed for RANSAC."
        )

    points1 = np.float64([keypoints1[match.queryIdx].pt for match in matches])
    points2 = np.float64([keypoints2[match.trainIdx].pt for match in matches])

    # --------------------Reject inconsistent matches----------------------#
    cv.setRNGSeed(0)
    fundamental, inliers = cv.findFundamentalMat(
        points1, points2, cv.FM_RANSAC, 2.0, 0.99
    )

    if fundamental is None or inliers is None:
        raise RuntimeError("RANSAC could not find consistent matches.")

    inliers = inliers.ravel().astype(bool)
    points1, points2 = points1[inliers], points2[inliers]
    mutual_matches = matches  # Keep the full list to document RANSAC's filtering.
    matches = [match for match, keep in zip(matches, inliers) if keep]

    if len(matches) < 2:
        raise RuntimeError("Too few matches survived RANSAC.")

    # ----------------------Triangulate and check points--------------------#
    points_4d = cv.triangulatePoints(
        projections[0], projections[1], points1.T, points2.T
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        points_3d = (points_4d[:3] / points_4d[3]).T
        valid = np.isfinite(points_3d).all(axis=1)
        for projection, observed in zip(projections, (points1, points2)):
            projected = points_3d @ projection[:, :3].T + projection[:, 3]
            error = np.linalg.norm(
                projected[:, :2] / projected[:, 2:] - observed, axis=1
            )
            valid &= (projected[:, 2] > 0) & (error < MAX_ERROR_PX)

        # Nearly parallel viewing rays give unreliable depth estimates.
        rays = [points_3d - pose[:3, 3] for pose in camera_poses]
        cosine = np.sum(rays[0] * rays[1], axis=1) / (
            np.linalg.norm(rays[0], axis=1) * np.linalg.norm(rays[1], axis=1)
        )
        valid &= np.degrees(np.arccos(np.clip(cosine, -1, 1))) > MIN_ANGLE_DEG

    # -----------------------Document results and save point cloud----------#
    create_documentation(
        images, features, mutual_matches, inliers, output_dir, image_names
    )

    print(
        f"Mutual matches: {inliers.size}; RANSAC: {len(matches)}; valid 3D points: {valid.sum()}"
    )

    if not valid.any():
        raise RuntimeError(
            "No valid 3D points. Check camera transforms and image calibration."
        )

    pixels = np.rint(points1[valid]).astype(int)
    colors = images[0][pixels[:, 1], pixels[:, 0], ::-1]  # BGR to RGB.
    cloud = np.column_stack((points_3d[valid], colors))
    save_point_cloud(output_dir / "points.ply", cloud)
    print(f"Saved point cloud, matches, and keypoint images in {output_dir}")
    print(
        "Features were restricted to the skull masks; matches still need visual inspection."
    )
    return cloud


def main():
    """Run the configured two-image sparse reconstruction workflow."""
    find_3d_points(IMAGE_NAMES, IMAGE_DIR, POSE_FILE, OUTPUT_DIR, CALIBRATION_FILE)


if __name__ == "__main__":
    start_time = time.perf_counter()
    try:
        main()
    finally:
        print(f"Elapsed time: {time.perf_counter() - start_time:.2f} seconds")
