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

import reconstruction_utils as utils


# ------------------------------Settings------------------------------#

ROOT = Path(__file__).resolve().parents[2]
IMAGE_NAMES = ("image_0003.png", "image_0004.png") # ignored when RUN_MULTI_PAIR = True
IMAGE_DIR = ROOT / "data/skull_undistorted_2"
POSE_FILE = ROOT / "data/skull_distorted_2/poses.csv"
CALIBRATION_FILE = ROOT / "data/camera_calibration.npz"
OUTPUT_DIR = ROOT / "output/skull_2_3d"
MAX_ERROR_PX = 3.0
MIN_ANGLE_DEG = 1.0
MASK_MARGIN_PX = 4
CREATE_SIFT_DOCUMENTATION = True
CREATE_MATCH_DOCUMENTATION = True
CREATE_RANSAC_FULL_DOCUMENTATION = True
CREATE_RANSAC_PASSED_DOCUMENTATION = True
RUN_MULTI_PAIR = True
NEIGHBOR_COUNT = 2
CONSENSUS_VOXEL_SIZE_M = 0.004
MIN_PAIR_SUPPORT = 2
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
            None,  # pyright: ignore[reportCallIssue, reportArgumentType]
            color=(0, 255, 0),
            flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        if not cv.imwrite(
            str(output_dir / f"keypoints_{utils.image_number(name)}.png"), preview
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
        None, # pyright: ignore[reportCallIssue, reportArgumentType]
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


def projected_points_in_masks(points_3d, projections, masks, margin_px):
    """Return points whose reprojections lie inside both object masks.

    Triangulation can produce a point with a small reprojection error while
    still placing it just outside the segmented object.  Checking the
    reprojection against both views removes these background points before
    they are exported.  A small dilation makes the test tolerant of mask
    boundaries and pixel-rounding errors.

    Parameters
    ----------
    points_3d : numpy.ndarray, shape (N, 3)
        Candidate points in the Baxter base frame.
    projections : sequence of numpy.ndarray
        Camera projection matrices for the two views.
    masks : sequence of numpy.ndarray
        Binary foreground masks for the two views.
    margin_px : int
        Radius, in pixels, by which to dilate each mask before testing.

    Returns
    -------
    numpy.ndarray, shape (N,)
        Boolean mask of points visible inside the foreground in both views.
    """
    if margin_px < 0:
        raise ValueError("MASK_MARGIN_PX must be nonnegative.")
    if len(projections) != 2 or len(masks) != 2:
        raise ValueError("Exactly two projections and masks are required.")

    valid = np.ones(len(points_3d), dtype=bool)
    kernel_size = 2 * margin_px + 1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_size, kernel_size))
    allowed_masks = [cv.dilate(mask, kernel) for mask in masks]

    for projection, allowed in zip(projections, allowed_masks):
        homogeneous = points_3d @ projection[:, :3].T + projection[:, 3]
        finite = np.isfinite(homogeneous).all(axis=1) & (homogeneous[:, 2] > 0)
        pixels = np.zeros((len(points_3d), 2), dtype=np.int32)
        with np.errstate(divide="ignore", invalid="ignore"):
            projected = homogeneous[:, :2] / homogeneous[:, 2:]
        finite &= np.isfinite(projected).all(axis=1)
        pixels[finite] = np.rint(projected[finite]).astype(np.int32)

        height, width = allowed.shape
        inside = (
            finite
            & (pixels[:, 0] >= 0)
            & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < height)
        )
        in_foreground = np.zeros(len(points_3d), dtype=bool)
        in_foreground[inside] = allowed[pixels[inside, 1], pixels[inside, 0]] > 0
        valid &= in_foreground

    return valid


def find_multi_pair_points(
    image_names,
    image_dir,
    pose_file,
    output_root,
    calibration_file=CALIBRATION_FILE,
    neighbor_count=NEIGHBOR_COUNT,
    consensus_voxel_size_m=CONSENSUS_VOXEL_SIZE_M,
    min_pair_support=MIN_PAIR_SUPPORT,
):
    """Reconstruct neighboring pairs and keep multi-pair consensus points.

    Each neighboring pair is reconstructed by :func:`find_3d_points`. The
    resulting pair clouds are then placed into a common voxel grid. A voxel
    is retained only when points from at least ``min_pair_support`` distinct
    image pairs occupy it. This rejects isolated pair-specific artifacts while
    preserving the original two-view triangulation implementation.

    Parameters
    ----------
    image_names : sequence of str
        Cutout filenames ordered by capture position.
    image_dir, pose_file, output_root, calibration_file : path-like
        Reconstruction inputs and output location.
    neighbor_count : int
        Number of later views paired with each image.
    consensus_voxel_size_m : float
        Voxel edge length used to compare points from different pairs.
    min_pair_support : int
        Minimum number of distinct pairs that must support a voxel.

    Returns
    -------
    numpy.ndarray, shape (N, 6)
        Consensus XYZRGB points in the Baxter base frame.
    """
    if neighbor_count < 1:
        raise ValueError("neighbor_count must be at least 1.")
    if not np.isfinite(consensus_voxel_size_m) or consensus_voxel_size_m <= 0:
        raise ValueError("consensus_voxel_size_m must be positive and finite.")
    if min_pair_support < 2:
        raise ValueError("min_pair_support must be at least 2.")
    pairs = [
        (first, second)
        for index, first in enumerate(image_names)
        for second in image_names[index + 1 : index + 1 + neighbor_count]
    ]
    if not pairs:
        raise ValueError("No image pairs were generated.")
    if len(pairs) < min_pair_support:
        raise ValueError(
            "Not enough generated pairs for the requested pair support; "
            "add more images or increase neighbor_count."
        )

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    clouds = []
    pair_results = []
    for index, pair in enumerate(pairs, start=1):
        print(f"\nMulti-pair {index}/{len(pairs)}: {pair[0]} + {pair[1]}")
        try:
            cloud = find_3d_points(
                pair,
                image_dir,
                pose_file,
                output_root / "pairs",
                calibration_file,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            print(f"Skipping pair: {error}")
            pair_results.append((*pair, 0, str(error)))
            continue
        clouds.append((index, cloud))
        pair_results.append((*pair, len(cloud), "ok"))

    with (output_root / "pair_results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_1", "image_2", "points", "status"])
        writer.writerows(pair_results)

    if len(clouds) < min_pair_support:
        raise RuntimeError(
            "Fewer than min_pair_support pairs produced valid points; "
            "see pair_results.csv."
        )

    # Record which distinct pair IDs support each spatial voxel. Keep the
    # first point in each supported voxel as its representative color/position.
    voxel_pairs = {}
    voxel_first_point = {}
    for pair_id, cloud in clouds:
        cells = np.floor(cloud[:, :3] / consensus_voxel_size_m).astype(np.int64)
        for point, cell in zip(cloud, map(tuple, cells)):
            voxel_pairs.setdefault(cell, set()).add(pair_id)
            voxel_first_point.setdefault(cell, point)

    supported = [
        point
        for cell, point in voxel_first_point.items()
        if len(voxel_pairs[cell]) >= min_pair_support
    ]
    consensus = np.asarray(supported, dtype=float).reshape((-1, 6))
    if not len(consensus):
        raise RuntimeError(
            "No points passed multi-pair consensus; try a larger voxel or "
            "more overlapping views."
        )

    utils.save_point_cloud(output_root / "points.ply", consensus)
    np.savez_compressed(
        output_root / "consensus_results.npz",
        input_pairs=len(pairs),
        successful_pairs=len(clouds),
        input_points=sum(len(cloud) for _, cloud in clouds),
        consensus_points=len(consensus),
        voxel_size_m=consensus_voxel_size_m,
        min_pair_support=min_pair_support,
    )
    print(f"Saved {len(consensus):,} multi-pair consensus points: {output_root / 'points.ply'}")
    return consensus


def find_cutouts(image_dir):
    """Find numbered originals and their matching cutouts in capture order."""
    image_dir = Path(image_dir)
    originals = sorted(
        (
            path
            for path in image_dir.glob("image_*.png")
            if path.stem[6:].isdigit()
        ),
        key=lambda path: utils.image_number(path.name),
    )
    cutouts = {}
    for path in image_dir.glob("*cropped*.png"):
        number = utils.image_number(path.name)
        if number in cutouts:
            raise ValueError(f"More than one cutout found for image {number}.")
        cutouts[number] = path.name
    missing = [
        path.name for path in originals if utils.image_number(path.name) not in cutouts
    ]
    if len(originals) < 2 or missing:
        raise ValueError("Every numbered original needs a matching cutout.")
    return [cutouts[utils.image_number(path.name)] for path in originals]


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
    original_names = [
        f"image_{utils.image_number(name):04d}.png" for name in image_names
    ]
    cutouts = [cv.imread(str(image_dir / name)) for name in image_names]
    images = [cv.imread(str(image_dir / name)) for name in original_names]

    missing = [name for name, image in zip(image_names, cutouts) if image is None]
    missing += [name for name, image in zip(original_names, images) if image is None]
    if missing:
        raise FileNotFoundError(f'Could not read {", ".join(missing)} in {image_dir}.')
    if any(image.shape[1::-1] != image_size for image in images + cutouts): # pyright: ignore[reportOptionalMemberAccess]
        raise ValueError(
            "Image dimensions must match the calibration; do not crop or resize."
        )

    # Edited images use the pose recorded for their original numbered image.
    if camera_poses_by_original is None:
        camera_poses = [utils.camera_pose(poses[name]) for name in original_names]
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
    output_dir = utils.new_output_folder(image_names, output_root)
    print(f"Output folder: {output_dir}")
    masks = utils.create_masks(images, cutouts)
    for name, mask in zip(image_names, masks):
        if not cv.imwrite(
            str(output_dir / f"mask_{utils.image_number(name)}.png"), mask
        ):
            raise OSError("Could not save the skull mask.")
    sift = cv.SIFT.create()
    features = [
        sift.detectAndCompute(cv.cvtColor(image, cv.COLOR_BGR2GRAY), mask) # pyright: ignore[reportCallIssue, reportArgumentType]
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

    points1 = np.float64([keypoints1[match.queryIdx].pt for match in matches]) # pyright: ignore[reportArgumentType]
    points2 = np.float64([keypoints2[match.trainIdx].pt for match in matches]) # pyright: ignore[reportArgumentType]

    # --------------------Reject inconsistent matches----------------------#
    cv.setRNGSeed(0)
    fundamental, inliers = cv.findFundamentalMat(
        points1, points2, cv.FM_RANSAC, 2.0, 0.99 # pyright: ignore[reportArgumentType, reportCallIssue]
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
        cosine = np.sum(rays[0] * rays[1], axis=1) / ( # pyright: ignore[reportCallIssue]
            np.linalg.norm(rays[0], axis=1) * np.linalg.norm(rays[1], axis=1)
        )
        valid &= np.degrees(np.arccos(np.clip(cosine, -1, 1))) > MIN_ANGLE_DEG

        # A point must also project back into the segmented object in both
        # views. This is the two-view consistency gate that prevents points
        # near the background from being exported despite passing RANSAC.
        valid &= projected_points_in_masks(
            points_3d, projections, masks, MASK_MARGIN_PX
        )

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
    colors = images[0][pixels[:, 1], pixels[:, 0], ::-1]  # pyright: ignore[reportOptionalSubscript] # BGR to RGB.
    cloud = np.column_stack((points_3d[valid], colors))
    utils.save_point_cloud(output_dir / "points.ply", cloud)
    print(f"Saved point cloud, matches, and keypoint images in {output_dir}")
    print(
        "Features were restricted to the skull masks; matches still need visual inspection."
    )
    return cloud


def main():
    """Run the configured two-image sparse reconstruction workflow."""
    if RUN_MULTI_PAIR:
        find_multi_pair_points(
            find_cutouts(IMAGE_DIR),
            IMAGE_DIR,
            POSE_FILE,
            OUTPUT_DIR,
            CALIBRATION_FILE,
        )
    else:
        find_3d_points(IMAGE_NAMES, IMAGE_DIR, POSE_FILE, OUTPUT_DIR, CALIBRATION_FILE)


if __name__ == "__main__":
    start_time = time.perf_counter()
    try:
        main()
    finally:
        print(f"Elapsed time: {time.perf_counter() - start_time:.2f} seconds")
