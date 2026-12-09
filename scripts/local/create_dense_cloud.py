"""Combine the colored points from neighboring stereo pairs into one cloud.

Run: python scripts/local/create_dense_cloud.py
Use full-size undistorted photos with matching white-background cutouts.
Stereo settings and the camera transform come from the two-image pipeline.
"""

import csv
import time

import cv2 as cv
import numpy as np

import bundle_adjustment as ba
import find_stereo_points as stereo
from find_3d_points import image_number, save_point_cloud


# ------------------------------Settings------------------------------#

IMAGE_DIR = stereo.IMAGE_DIR
POSE_FILE = stereo.POSE_FILE  # CSV from the capture that produced these photos.
CALIBRATION_FILE = stereo.CALIBRATION_FILE
OUTPUT_DIR = stereo.ROOT / "output/dense_clouds" / f"dense_{IMAGE_DIR.name}"

NEIGHBOR_COUNT = 2  # Pair each photo with the next two photos in capture order.
VOXEL_SIZE_M = 0.0  # Keep every point; a positive size keeps one point per cube.
ENABLE_BUNDLE_ADJUSTMENT = True
BA_OPTIMIZE_POSES = True
BA_MAX_POINTS = 500
BA_MAX_NFEV = 100


def find_images(image_dir, minimum_views=2):
    """Find numbered originals and their matching cutouts.

    Parameters
    ----------
    image_dir : pathlib.Path
        Directory containing ``image_####.png`` originals and ``*cropped*.png``
        cutouts.
    minimum_views : int, default=2
        Minimum number of numbered originals required.

    Returns
    -------
    list of str
        Cutout filenames ordered by the corresponding original image number.

    Raises
    ------
    FileNotFoundError
        If the directory or any required cutout is missing.
    ValueError
        If too few originals exist or an image has multiple cutouts.
    """
    # --------------------------Find images and cutouts--------------------#
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image folder not found: {image_dir}")

    originals = sorted(
        image_number(path.name)
        for path in image_dir.glob("image_*.png")
        if path.stem[6:].isdigit()
    )
    if len(originals) < minimum_views:
        raise ValueError(f"At least {minimum_views} numbered photos are needed.")
    cutouts = {}
    for path in image_dir.glob("*cropped*.png"):
        number = image_number(path.name)
        if number in cutouts:
            raise ValueError(f"More than one cutout found for image {number}.")
        cutouts[number] = path.name
    missing = [
        f"image_{number:04d}.png" for number in originals if number not in cutouts
    ]
    if missing:
        raise FileNotFoundError(
            "Create same-size white-background cutouts for: " + ", ".join(missing)
        )
    return [cutouts[number] for number in originals]


def create_pairs(image_names, neighbor_count):
    """Create pairs between each view and its following neighbors.

    Parameters
    ----------
    image_names : sequence of str
        Image filenames in capture order.
    neighbor_count : int
        Number of subsequent views to pair with each image.

    Returns
    -------
    list of tuple of str
        Unique ``(first_image, second_image)`` pairs in capture order.
    """
    # -----------------------------Choose pairs----------------------------#
    if neighbor_count < 1:
        raise ValueError("NEIGHBOR_COUNT must be at least 1.")
    return [
        (first, second)
        for i, first in enumerate(image_names)
        for second in image_names[i + 1 : i + 1 + neighbor_count]
    ]


def load_views(image_names, image_dir, pose_file, calibration_file):
    """Load images, masks, camera poses, and intrinsics for all views.

    Parameters
    ----------
    image_names : sequence of str
        Cutout filenames to load.
    image_dir, pose_file, calibration_file : pathlib.Path
        Sources for images, recorded poses, and calibration data.

    Returns
    -------
    views : dict
        Maps each filename to ``(image, mask, camera_pose)``.
    numpy.ndarray
        Shared camera intrinsic matrix.
    """
    # --------------------------Load and mask the views--------------------#
    print(f"Preparing {len(image_names)} photos and masks...", flush=True)
    images, cutouts, camera_matrix, poses = stereo.load_images(
        image_names, image_dir, pose_file, calibration_file
    )
    masks = stereo.create_masks(images, cutouts)
    views = dict(zip(image_names, zip(images, masks, poses)))
    return views, camera_matrix


def create_output_folder(output_dir):
    """Create a non-existing output directory without overwriting results.

    Parameters
    ----------
    output_dir : pathlib.Path
        Preferred output directory.

    Returns
    -------
    pathlib.Path
        The preferred directory, or a suffixed variant such as ``_v2``.
    """
    # ----------------------------Prepare output---------------------------#
    version = 1
    while True:
        suffix = "" if version == 1 else f"_v{version}"
        folder = output_dir.with_name(output_dir.name + suffix)
        try:
            folder.mkdir(parents=True)
            print(f"Output folder: {folder}", flush=True)
            return folder
        except FileExistsError:
            version += 1


def run_pairs(pairs, views, camera_matrix):
    """Reconstruct every stereo pair and retain per-pair status information.

    Parameters
    ----------
    pairs : sequence of tuple of str
        View-name pairs to reconstruct.
    views : dict
        Mapping from view name to ``(image, mask, pose)``.
    camera_matrix : numpy.ndarray
        Shared camera intrinsic matrix.

    Returns
    -------
    clouds_by_pair : dict
        Successful pair names mapped to their colored point clouds.
    list of tuple
        CSV-ready rows containing pair names, point counts, and status text.
    """
    # -------------------------Reconstruct neighboring pairs---------------#
    clouds_by_pair, results = {}, []
    for index, pair in enumerate(pairs, start=1):
        print(f"\nPair {index}/{len(pairs)}: {pair[0]} + {pair[1]}", flush=True)
        images, masks, poses = zip(*(views[name] for name in pair))
        try:
            cloud, _ = stereo.reconstruct_pair(images, masks, camera_matrix, poses)
        except (ValueError, cv.error) as error:
            print(f"Skipping pair: {error}", flush=True)
            results.append((*pair, 0, str(error)))
            continue

        if len(cloud):
            clouds_by_pair[pair] = cloud
        status = "ok" if len(cloud) else "No valid stereo points"
        results.append((*pair, len(cloud), status))
    return clouds_by_pair, results


def refine_views(image_names, pairs, views, camera_matrix):
    """Run sparse bundle adjustment once for all dense-cloud views.

    Parameters
    ----------
    image_names : sequence of str
        View names defining pose and camera-index order.
    pairs : sequence of tuple of str
        Overlapping view pairs used to establish feature tracks.
    views : dict
        Mapping from name to ``(image, mask, pose)``.
    camera_matrix : numpy.ndarray
        Shared intrinsic matrix.

    Returns
    -------
    tuple
        Refined view mapping and the :class:`bundle_adjustment.MultiViewResult`.
    """
    images, masks, poses = zip(*(views[name] for name in image_names))
    positions = {name: index for index, name in enumerate(image_names)}
    pair_indices = [(positions[first], positions[second]) for first, second in pairs]
    result = ba.refine_from_images(
        images,
        masks,
        np.asarray(poses),
        camera_matrix,
        pair_indices,
        optimize_poses=BA_OPTIMIZE_POSES,
        max_points=BA_MAX_POINTS,
        max_nfev=BA_MAX_NFEV,
    )
    refined_views = {}
    for name, pose in zip(image_names, result.optimization.camera_poses):
        image, mask, _ = views[name]
        refined_views[name] = (image, mask, pose)
    print(
        f"Bundle adjustment: {result.track_count} tracks, "
        f"mean reprojection error "
        f"{result.optimization.reprojection_errors_px.mean():.3f} px"
    )
    return refined_views, result


def combine_clouds(clouds, voxel_size_m):
    """Concatenate base-frame clouds and optionally voxel-subsample them.

    Parameters
    ----------
    clouds : sequence of numpy.ndarray
        Colored clouds with columns ``X, Y, Z, R, G, B``.
    voxel_size_m : float
        Cube edge length in meters; zero retains every point.

    Returns
    -------
    numpy.ndarray
        Combined ``(N, 6)`` cloud in Baxter's base frame.

    Raises
    ------
    ValueError
        If ``voxel_size_m`` is negative or non-finite.
    """
    # ---------------------------Combine the point clouds-----------------#
    if not np.isfinite(voxel_size_m) or voxel_size_m < 0:
        raise ValueError("VOXEL_SIZE_M must be nonnegative and finite.")
    if not clouds:
        return np.empty((0, 6))
    cloud = np.vstack(clouds)
    if voxel_size_m > 0:
        # Optional subsampling keeps one existing point in each small cube.
        cells = np.floor(cloud[:, :3] / voxel_size_m).astype(np.int64)
        _, keep = np.unique(cells, axis=0, return_index=True)
        cloud = cloud[np.sort(keep)]
    return cloud


def save_pair_results(pair_results, folder):
    """Write per-pair point counts and status messages to CSV.

    Parameters
    ----------
    pair_results : iterable of tuple
        Rows containing two image names, a point count, and a status string.
    folder : pathlib.Path
        Output directory receiving ``pair_results.csv``.
    """
    # ---------------------------Save the pair report----------------------#
    with (folder / "pair_results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_1", "image_2", "stereo_points", "status"])
        writer.writerows(pair_results)


def save_results(cloud, pair_results, folder):
    """Save the combined colored PLY and the pair reconstruction report.

    Raises
    ------
    RuntimeError
        If no pair produced any 3-D points.
    """
    # ---------------------------Save the dense cloud----------------------#
    save_pair_results(pair_results, folder)
    if not len(cloud):
        raise RuntimeError(
            f"No pairs produced 3D points. See pair_results.csv in {folder}."
        )

    path = folder / "points.ply"
    save_point_cloud(path, cloud)
    print(f"\nSaved {len(cloud):,} dense stereo points: {path}")


def main():
    """Build a dense colored cloud from neighboring stereo pairs."""
    image_names = find_images(IMAGE_DIR)
    pairs = create_pairs(image_names, NEIGHBOR_COUNT)
    views, camera_matrix = load_views(
        image_names, IMAGE_DIR, POSE_FILE, CALIBRATION_FILE
    )
    folder = create_output_folder(OUTPUT_DIR)
    if ENABLE_BUNDLE_ADJUSTMENT:
        views, bundle_result = refine_views(image_names, pairs, views, camera_matrix)
        np.savez_compressed(
            folder / "bundle_adjustment.npz",
            camera_poses=bundle_result.optimization.camera_poses,
            points_3d=bundle_result.optimization.points_3d,
            observations=bundle_result.observations,
            reprojection_errors_px=bundle_result.optimization.reprojection_errors_px,
            initial_cost=bundle_result.optimization.initial_cost,
            final_cost=bundle_result.optimization.final_cost,
        )
    clouds_by_pair, pair_results = run_pairs(pairs, views, camera_matrix)
    cloud = combine_clouds(list(clouds_by_pair.values()), VOXEL_SIZE_M)
    save_results(cloud, pair_results, folder)


if __name__ == "__main__":
    start_time = time.perf_counter()
    try:
        main()
    finally:
        print(f"Elapsed time: {time.perf_counter() - start_time:.2f} seconds")
