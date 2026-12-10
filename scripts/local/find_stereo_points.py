"""Create a dense, colored cloud from two skull photos using stereo matching.

Run: python scripts/local/find_stereo_points.py
Use full-size images undistorted with the original K, without --optimal-projection.
The same-size white-background cutouts supply masks; matching uses original photos.
Camera transforms and reusable helpers come from find_3d_points.py.
"""

import csv
import time
from pathlib import Path

import cv2 as cv
import numpy as np

import bundle_adjustment as ba
import find_3d_points as reconstruction


# ------------------------------Settings------------------------------#

ROOT = Path(__file__).resolve().parents[2]
IMAGE_NAMES = ("image_cropped_0006.png", "image_cropped_0007.png")
IMAGE_DIR = ROOT / "data/skull_undistorted_2"
POSE_FILE = ROOT / "data/skull_distorted_2/poses.csv"
CALIBRATION_FILE = ROOT / "data/camera_calibration.npz"
OUTPUT_DIR = ROOT / "output/stereo_points"
# The endpoint-to-camera transform is maintained in find_3d_points.py.

NUM_DISPARITIES = 288  # Search width in pixels; must be a positive multiple of 16.
MIN_DISPARITY = (
    None  # None chooses the sign from camera motion; an integer overrides it.
)
BLOCK_SIZE = 7  # Odd patch width in pixels; larger patches smooth away small details.
UNIQUENESS_RATIO = 5  # Reject matches when another candidate is almost as good.
SPECKLE_SIZE = 50  # Remove small, isolated disparity regions; 0 disables this filter.
SPECKLE_RANGE = 2  # Allowed disparity variation within a speckle region, in pixels.
MAX_LR_ERROR_PX = 1.5  # Maximum disagreement between left and right matching.
MIN_DEPTH_M = 0.05  # Accepted Z range in the ORIGINAL first-camera frame.
MAX_DEPTH_M = 0.30
RECTIFIED_MARGIN = 0.08  # Fraction of the frame left around the rectified skulls.
SAVE_DOCUMENTATION = True
GUIDE_SPACING_PX = 80
ENABLE_BUNDLE_ADJUSTMENT = True
BA_OPTIMIZE_POSES = True
BA_MAX_POINTS = 500
BA_MAX_NFEV = 100


def load_images(image_names, image_dir, pose_file, calibration_file):
    """Load a same-size image pair, cutouts, calibration, and camera poses.

    Parameters
    ----------
    image_names : sequence of str
        Cutout filenames; their numeric IDs select original images and poses.
    image_dir, pose_file, calibration_file : path-like
        Input locations.

    Returns
    -------
    images : list of numpy.ndarray
        Original BGR images.
    cutouts : list of numpy.ndarray
        Same-size cutout BGR images.
    camera_matrix : numpy.ndarray
        Calibrated intrinsic matrix.
    poses : numpy.ndarray, shape (2, 4, 4)
        Camera-to-base homogeneous transforms.
    """
    # -------------------------Load images and poses-----------------------#
    if NUM_DISPARITIES <= 0 or NUM_DISPARITIES % 16:
        raise ValueError("NUM_DISPARITIES must be a positive multiple of 16.")
    if BLOCK_SIZE < 1 or BLOCK_SIZE % 2 == 0:
        raise ValueError("BLOCK_SIZE must be a positive odd number.")
    if not 0 <= RECTIFIED_MARGIN < 0.5 or not 0 < MIN_DEPTH_M < MAX_DEPTH_M:
        raise ValueError(
            "Check RECTIFIED_MARGIN and the minimum/maximum depth settings."
        )
    if MAX_LR_ERROR_PX < 0 or GUIDE_SPACING_PX < 1:
        raise ValueError(
            "Use a nonnegative matching tolerance and positive guide spacing."
        )

    with np.load(calibration_file) as calibration:
        camera_matrix = calibration["camera_matrix"]
        image_size = tuple(int(value) for value in calibration["image_size"])
    with pose_file.open(newline="") as file:
        rows = {row["image_file"]: row for row in csv.DictReader(file)}

    originals = [
        f"image_{reconstruction.image_number(name):04d}.png" for name in image_names
    ]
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
    poses = np.array([reconstruction.camera_pose(rows[name]) for name in originals])
    if not np.isfinite(poses).all():
        raise ValueError("Camera poses contain invalid values.")
    return images, cutouts, camera_matrix, poses


def load_pair():
    """Load the configured standalone stereo pair.

    Returns
    -------
    tuple
        The four values returned by :func:`load_images` for ``IMAGE_NAMES``.

    Raises
    ------
    ValueError
        If ``IMAGE_NAMES`` does not contain exactly two distinct cutouts.
    """
    # ----------------------------Select the pair--------------------------#
    if len(IMAGE_NAMES) != 2:
        raise ValueError("Choose exactly two cutout filenames in IMAGE_NAMES.")
    return load_images(IMAGE_NAMES, IMAGE_DIR, POSE_FILE, CALIBRATION_FILE)


def create_masks(images, cutouts):
    """Create conservative foreground masks for the stereo images.

    Parameters
    ----------
    images, cutouts : sequence of numpy.ndarray
        Matching original and edited images.

    Returns
    -------
    list of numpy.ndarray
        Eroded single-channel masks, one per image.
    """
    # ----------------------------Mask the skull---------------------------#
    masks = [
        reconstruction.generate_foreground_mask(image, cutout)
        for image, cutout in zip(images, cutouts)
    ]
    if any(not mask.any() for mask in masks):
        raise ValueError("Both cutouts must contain a visible skull.")
    return masks


def create_output_folder():
    """Create and report a versioned folder for stereo diagnostics.

    Returns
    -------
    pathlib.Path
        Newly created output directory.
    """
    # -------------------------Prepare output folder----------------------#
    folder = reconstruction.new_output_folder(IMAGE_NAMES, OUTPUT_DIR)
    print(f"Output folder: {folder}", flush=True)
    return folder


def rectify_images(images, masks, camera_matrix, poses):
    """Rectify a stereo pair and fit both skull masks in one virtual camera.

    Parameters
    ----------
    images, masks : sequence of numpy.ndarray
        Two original BGR images and their foreground masks.
    camera_matrix : numpy.ndarray, shape (3, 3)
        Calibrated intrinsic matrix.
    poses : numpy.ndarray, shape (2, 4, 4)
        Camera-to-base poses.

    Returns
    -------
    rectified, rectified_masks, geometry : tuple
        Warped images, warped masks, and matrices needed for disparity and
        reprojection.
    """
    # ------------------------Calculate relative motion-------------------#
    relative_pose = np.linalg.inv(poses[1]) @ poses[0]  # Camera 1 -> camera 2.
    baseline = np.linalg.norm(relative_pose[:3, 3])
    if baseline < 1e-6:
        raise ValueError(
            "Stereo needs different camera positions, not just a rotation."
        )
    size = images[0].shape[1::-1]
    # These images are already undistorted, so distortion is zero here.
    rotation1, rotation2, _, projection2, q, _, _ = cv.stereoRectify(
        camera_matrix,
        None,
        camera_matrix,
        None,
        size,
        relative_pose[:3, :3],
        relative_pose[:3, 3],
        flags=cv.CALIB_ZERO_DISPARITY,
    )
    if abs(projection2[1, 3]) > abs(projection2[0, 3]):
        raise ValueError(
            "This pair rectifies vertically. Choose views with more sideways motion."
        )

    # -------------------------Keep the skulls in frame--------------------#
    # Automatic framing can lose the skull when the camera moves partly forward.
    # Fit a common focal length and image center around both rotated skull masks.
    outlines = []
    for mask, rotation in zip(masks, (rotation1, rotation2)):
        pixels = cv.findNonZero(mask).astype(np.float64)
        normalized = cv.undistortPoints(pixels, camera_matrix, None).reshape(-1, 2)
        rays = np.column_stack((normalized, np.ones(len(normalized)))) @ rotation.T
        if np.any(rays[:, 2] <= 1e-6):
            raise ValueError(
                "Rectification turns part of the skull behind the camera. Choose closer views."
            )
        outlines.append(rays[:, :2] / rays[:, 2:])
    outline = np.vstack(outlines)
    low, high = outline.min(axis=0), outline.max(axis=0)
    available = (np.array(size) - 1) * (1 - 2 * RECTIFIED_MARGIN)
    focal = np.min(available / np.maximum(high - low, 1e-6))
    center = (np.array(size) - 1) / 2 - focal * (low + high) / 2
    rectified_matrix = np.array(
        [[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1.0]]
    )
    # Q must describe this SAME virtual camera. Its baseline term stays unchanged.
    q[0, 3], q[1, 3], q[2, 3] = -center[0], -center[1], focal

    # ---------------------------Warp images and masks--------------------#
    rectified, rectified_masks = [], []
    kernel = np.ones((BLOCK_SIZE, BLOCK_SIZE), np.uint8)
    for image, mask, rotation in zip(images, masks, (rotation1, rotation2)):
        maps = cv.initUndistortRectifyMap(
            camera_matrix, None, rotation, rectified_matrix, size, cv.CV_32FC1
        )
        rectified.append(cv.remap(image, *maps, cv.INTER_LINEAR))
        mask = cv.remap(mask, *maps, cv.INTER_NEAREST)
        # Exclude undefined borders and patches that straddle the skull boundary.
        coverage = cv.remap(np.full(mask.shape, 255, np.uint8), *maps, cv.INTER_LINEAR)
        mask[coverage != 255] = 0
        rectified_masks.append(
            cv.erode(mask, kernel, borderType=cv.BORDER_CONSTANT, borderValue=0)
        )
    geometry = {
        "rotation1": rotation1,
        "rotation2": rotation2,
        "Q": q,
        "rectified_matrix": rectified_matrix,
        "poses": poses,
    }
    print(f"Camera baseline: {baseline:.4f} m", flush=True)
    return rectified, rectified_masks, geometry


def find_disparity(images, geometry):
    """Compute left-to-right and right-to-left SGBM disparities.

    Parameters
    ----------
    images : sequence of numpy.ndarray
        Two rectified BGR images.
    geometry : dict
        Rectification data containing the virtual-camera ``Q`` matrix.

    Returns
    -------
    left, right : numpy.ndarray
        Fixed-point-corrected disparity maps in pixels for both directions.
    minimum, right_minimum : int
        Search-range origins used by the two matchers.
    """
    # -------------------------Compute dense stereo matches----------------#
    gray = [cv.cvtColor(image, cv.COLOR_BGR2GRAY) for image in images]
    minimum = MIN_DISPARITY
    if minimum is None:
        minimum = 0 if geometry["Q"][3, 2] > 0 else -NUM_DISPARITIES
    right_minimum = -minimum - NUM_DISPARITIES + 1
    if NUM_DISPARITIES + max(minimum, 0) + BLOCK_SIZE >= gray[0].shape[1]:
        raise ValueError("Disparity search is too wide for these images.")
    settings = dict(
        numDisparities=NUM_DISPARITIES,
        blockSize=BLOCK_SIZE,
        P1=8 * BLOCK_SIZE**2,
        P2=32 * BLOCK_SIZE**2,
        uniquenessRatio=UNIQUENESS_RATIO,
        speckleWindowSize=SPECKLE_SIZE,
        speckleRange=SPECKLE_RANGE,
        mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    left_matcher = cv.StereoSGBM_create(minDisparity=minimum, **settings)
    right_matcher = cv.StereoSGBM_create(minDisparity=right_minimum, **settings)
    # OpenCV returns fixed-point values with 16 units per disparity pixel.
    left = left_matcher.compute(gray[0], gray[1]).astype(np.float32) / 16.0
    right = right_matcher.compute(gray[1], gray[0]).astype(np.float32) / 16.0
    print(
        f"Disparity search: {minimum} to {minimum + NUM_DISPARITIES - 1} pixels",
        flush=True,
    )
    return left, right, minimum, right_minimum


def filter_disparity(left, right, masks, minimum, right_minimum):
    """Keep foreground pixels with valid, left-right-consistent matches.

    Returns
    -------
    numpy.ndarray
        Boolean validity mask after disparity-range, foreground, and
        left-right consistency checks.
    """
    # --------------------------Check matching consistency-----------------#
    rows, columns = np.indices(left.shape)
    # A left pixel at x matches a right pixel at x - disparity.
    right_columns = np.rint(columns - left).astype(int)
    inside = (right_columns >= 0) & (right_columns < left.shape[1])
    right_columns = np.clip(right_columns, 0, left.shape[1] - 1)
    reverse = right[rows, right_columns]
    valid = (left > minimum - 1) & (reverse > right_minimum - 1) & inside
    valid &= (masks[0] > 0) & (masks[1][rows, right_columns] > 0)
    # Reversing direction changes disparity's sign, so the sum should be near zero.
    valid &= np.abs(left + reverse) <= MAX_LR_ERROR_PX
    print(f"Consistent skull matches: {valid.sum():,}", flush=True)
    return valid


def create_cloud(disparity, valid, images, geometry):
    """Reproject valid disparities and transform points to the base frame.

    Returns
    -------
    cloud : numpy.ndarray, shape (N, 6)
        XYZRGB points in Baxter's base frame, with XYZ in meters.
    valid : numpy.ndarray
        Updated validity mask after depth and second-camera visibility checks.
    depth : numpy.ndarray
        First-camera optical-axis depth in meters, with ``NaN`` for rejected
        pixels.
    """
    # -------------------------Reconstruct and check depth-----------------#
    points = cv.reprojectImageTo3D(disparity, geometry["Q"])
    valid = valid & np.isfinite(points).all(axis=2)
    valid &= points[:, :, 2] > 0
    # Row-vector notation: undo rectification, then apply the camera-to-base pose.
    pixels = np.flatnonzero(valid)
    camera_points = points.reshape(-1, 3)[pixels] @ geometry["rotation1"]
    pose = geometry["poses"][0]
    base_points = camera_points @ pose[:3, :3].T + pose[:3, 3]
    second_pose = geometry["poses"][1]
    second_points = (base_points - second_pose[:3, 3]) @ second_pose[:3, :3]
    # Limit physical camera depth, which must not depend on virtual-camera rotation.
    keep = (camera_points[:, 2] >= MIN_DEPTH_M) & (camera_points[:, 2] <= MAX_DEPTH_M)
    keep &= second_points[:, 2] > 0
    valid.ravel()[pixels[~keep]] = False
    colors = images[0][:, :, ::-1].reshape(-1, 3)[pixels[keep]]  # BGR -> RGB.
    cloud = np.column_stack((base_points[keep], colors))
    depth = np.full(disparity.shape, np.nan, np.float32)
    depth.ravel()[pixels[keep]] = camera_points[keep, 2]
    return cloud, valid, depth


def reconstruct_pair(images, masks, camera_matrix, poses):
    """Run rectification, bidirectional matching, filtering, and reprojection.

    Returns
    -------
    cloud : numpy.ndarray
        Colored XYZRGB cloud in Baxter's base frame.
    diagnostics : dict
        Rectified images, masks, disparity, validity, depth, geometry, and
        matcher range values used by documentation and result writers.
    """
    # ----------------------------Run stereo matching----------------------#
    images, masks, geometry = rectify_images(images, masks, camera_matrix, poses)
    left, right, minimum, right_minimum = find_disparity(images, geometry)
    valid = filter_disparity(left, right, masks, minimum, right_minimum)
    cloud, valid, depth = create_cloud(left, valid, images, geometry)
    return cloud, dict(
        images=images,
        masks=masks,
        disparity=left,
        valid=valid,
        depth=depth,
        geometry=geometry,
        minimum=minimum,
        right_minimum=right_minimum,
    )


def create_documentation(images, masks, disparity, valid, depth, minimum, folder):
    """Write optional visual diagnostics for the stereo reconstruction.

    The function returns without writing when ``SAVE_DOCUMENTATION`` is false.
    Otherwise it saves rectified images, masks, a row-guide composite, and
    color-mapped disparity and depth previews.
    """
    # ---------------------------Save diagnostic images--------------------#
    if not SAVE_DOCUMENTATION:
        return
    previews = {}
    for name, image, mask in zip(IMAGE_NAMES, images, masks):
        number = reconstruction.image_number(name)
        previews[f"rectified_{number}.png"] = image
        previews[f"mask_{number}.png"] = mask
    pair = np.hstack(images)
    for row in range(GUIDE_SPACING_PX, pair.shape[0], GUIDE_SPACING_PX):
        cv.line(pair, (0, row), (pair.shape[1] - 1, row), (0, 255, 0), 1)
    previews["rectified_pair.png"] = pair
    previews["valid_mask.png"] = np.uint8(valid) * 255
    # Black means rejected. Each color image records its numeric display range.
    raw_valid = (disparity > minimum - 1) & (masks[0] > 0)
    for filename, values, show, units in [
        ("disparity_raw.png", disparity, raw_valid, "px"),
        ("disparity.png", disparity, valid, "px"),
        ("depth.png", depth, valid, "m"),
    ]:
        preview = np.zeros((*valid.shape, 3), np.uint8)
        if show.any():
            low, high = np.percentile(values[show], [2, 98])
            scaled = np.zeros(valid.shape, np.uint8)
            scaled[show] = np.uint8(
                255 * np.clip((values[show] - low) / max(high - low, 1e-6), 0, 1)
            )
            preview = cv.applyColorMap(scaled, cv.COLORMAP_TURBO)
            preview[~show] = 0
            label = f"Blue: {low:.3f} {units}; red: {high:.3f} {units}"
        else:
            label = "No accepted points; inspect rectification and matching settings."
        cv.putText(
            preview, label, (15, 25), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )
        previews[filename] = preview
    for filename, preview in previews.items():
        if not cv.imwrite(str(folder / filename), preview):
            raise OSError(f"Could not save {filename}.")


def save_results(
    cloud, disparity, valid, depth, geometry, minimum, right_minimum, folder
):
    """Save numeric stereo arrays, metadata, and the final XYZRGB PLY.

    Raises
    ------
    RuntimeError
        If no valid 3-D points remain after filtering.
    """
    # --------------------------Save depth and point cloud-----------------#
    np.savez_compressed(
        folder / "stereo_data.npz",
        disparity=disparity,
        valid=valid,
        depth_m=depth,
        **geometry,
        image_names=np.array(IMAGE_NAMES),
        depth_frame="original first camera; optical Z in meters",
        min_disparity=minimum,
        right_min_disparity=right_minimum,
        num_disparities=NUM_DISPARITIES,
        block_size=BLOCK_SIZE,
        uniqueness_ratio=UNIQUENESS_RATIO,
        speckle_size=SPECKLE_SIZE,
        speckle_range=SPECKLE_RANGE,
        max_lr_error_px=MAX_LR_ERROR_PX,
        depth_limits_m=[MIN_DEPTH_M, MAX_DEPTH_M],
    )
    if not len(cloud):
        raise RuntimeError(f"No valid 3D points. Inspect the diagnostics in {folder}.")
    reconstruction.save_point_cloud(folder / "points.ply", cloud)
    print(f'Valid 3D points: {len(cloud):,}. Saved: {folder / "points.ply"}')
    print("Inspect rectified_pair.png: matching details should lie on the same row.")
    print(
        "A dense result still needs geometry checks; point count alone does not prove accuracy."
    )


def main():
    """Run the configured standalone dense stereo reconstruction."""
    images, cutouts, camera_matrix, poses = load_pair()
    masks = create_masks(images, cutouts)
    bundle_result = None
    if ENABLE_BUNDLE_ADJUSTMENT:
        bundle_result = ba.refine_from_images(
            images,
            masks,
            poses,
            camera_matrix,
            [(0, 1)],
            optimize_poses=BA_OPTIMIZE_POSES,
            max_points=BA_MAX_POINTS,
            max_nfev=BA_MAX_NFEV,
        )
        poses = bundle_result.optimization.camera_poses
        print(
            f"Bundle adjustment: {bundle_result.track_count} tracks, "
            f"mean reprojection error "
            f"{bundle_result.optimization.reprojection_errors_px.mean():.3f} px",
            flush=True,
        )
    folder = create_output_folder()
    if bundle_result is not None:
        np.savez_compressed(
            folder / "bundle_adjustment.npz",
            camera_poses=bundle_result.optimization.camera_poses,
            points_3d=bundle_result.optimization.points_3d,
            observations=bundle_result.observations,
            reprojection_errors_px=bundle_result.optimization.reprojection_errors_px,
            initial_cost=bundle_result.optimization.initial_cost,
            final_cost=bundle_result.optimization.final_cost,
        )
    cloud, result = reconstruct_pair(images, masks, camera_matrix, poses)
    create_documentation(
        result["images"],
        result["masks"],
        result["disparity"],
        result["valid"],
        result["depth"],
        result["minimum"],
        folder,
    )
    save_results(
        cloud,
        result["disparity"],
        result["valid"],
        result["depth"],
        result["geometry"],
        result["minimum"],
        result["right_minimum"],
        folder,
    )


if __name__ == "__main__":
    start_time = time.perf_counter()
    try:
        main()
    finally:
        print(f"Elapsed time: {time.perf_counter() - start_time:.2f} seconds")
