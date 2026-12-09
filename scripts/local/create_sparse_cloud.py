"""Combine sparse reconstructions from neighboring images into one colored cloud.

Run: python scripts/local/create_sparse_cloud.py
Each original image needs a same-size white-background cutout in IMAGE_DIR.
Pair diagnostics use the Boolean settings in find_3d_points.py.
"""

import csv
import time
from pathlib import Path
from typing import cast

import bundle_adjustment as ba
import numpy as np
import find_3d_points as reconstruction
import find_stereo_points as stereo


# ------------------------------Settings------------------------------#

ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "data/engine_undistorted"
POSE_FILE = (
    IMAGE_DIR.with_name(IMAGE_DIR.name.replace("undistorted", "distorted"))
    / "poses.csv"
)
CALIBRATION_FILE = ROOT / "data/camera_calibration.npz"
OUTPUT_DIR = ROOT / "output" / "sparse_clouds" / f"{IMAGE_DIR.name}_cloud"
NEIGHBOR_COUNT = 2  # Compare each image with the next two captured views.
VOXEL_SIZE_M = 0.002  # Keep one point per 2 mm cube; set to 0 to keep every point.
ENABLE_BUNDLE_ADJUSTMENT = True
BA_OPTIMIZE_POSES = True
BA_MAX_POINTS = 500
BA_MAX_NFEV = 100


# -------------------------Prepare images and pairs-------------------#


def find_images():
    """Validate the sparse-cloud input set and return cutouts in capture order.

    Returns
    -------
    list of str
        Cutout filenames corresponding to the numbered originals in
        ``IMAGE_DIR``.

    Raises
    ------
    FileNotFoundError
        If the image directory or a required cutout is missing.
    ValueError
        If there are too few originals, duplicate cutouts, or missing poses.
    """
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")
    # Only image_0001.png-style originals; edited copies supply their masks.
    originals = sorted(
        (path for path in IMAGE_DIR.glob("image_*.png") if path.stem[6:].isdigit()),
        key=lambda path: reconstruction.image_number(path.name),
    )
    if len(originals) < 2:
        raise ValueError("At least two original numbered PNG images are needed.")
    cutouts = {}
    for path in IMAGE_DIR.glob("*cropped*.png"):
        number = reconstruction.image_number(path.name)
        if number in cutouts:
            raise ValueError(f"More than one cutout found for image {number}.")
        cutouts[number] = path.name
    missing = [
        path.name
        for path in originals
        if reconstruction.image_number(path.name) not in cutouts
    ]
    if missing:
        raise FileNotFoundError(
            "Create white-background cutouts for: " + ", ".join(missing)
        )
    with POSE_FILE.open(newline="") as file:
        pose_names = {row["image_file"] for row in csv.DictReader(file)}
    missing = [path.name for path in originals if path.name not in pose_names]
    if missing:
        raise ValueError("Missing recorded poses for: " + ", ".join(missing))
    return [cutouts[reconstruction.image_number(path.name)] for path in originals]


def create_pairs(image_names):
    """Create neighboring image pairs for sparse reconstruction.

    Parameters
    ----------
    image_names : sequence of str
        Cutout filenames in capture order.

    Returns
    -------
    list of tuple of str
        Each image paired with up to ``NEIGHBOR_COUNT`` later images.
    """
    pairs = []
    for first_index, first_image in enumerate(image_names):
        last_index = min(first_index + NEIGHBOR_COUNT + 1, len(image_names))
        for second_image in image_names[first_index + 1 : last_index]:
            pairs.append((first_image, second_image))
    return pairs


def new_output_folder():
    """Create a versioned output directory without overwriting prior runs.

    Returns
    -------
    pathlib.Path
        Newly created ``OUTPUT_DIR`` or its next available ``_vN`` variant.
    """
    version = 1
    while True:
        suffix = "" if version == 1 else f"_v{version}"
        folder = OUTPUT_DIR.with_name(OUTPUT_DIR.name + suffix)
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            version += 1


# --------------------------Reconstruct and combine--------------------#


def refine_camera_poses(image_names, pairs):
    """Estimate a shared pose refinement from sparse multi-view tracks.

    Parameters
    ----------
    image_names : sequence of str
        Cutout filenames defining camera order.
    pairs : sequence of tuple of str
        Neighboring pairs whose verified features form tracks.

    Returns
    -------
    refined : dict
        Original numbered image filenames mapped to refined camera-to-base
        transforms.
    result : bundle_adjustment.MultiViewResult
        Optimizer output and the observations used to obtain it.
    """
    images, cutouts, camera_matrix, poses = stereo.load_images(
        image_names, IMAGE_DIR, POSE_FILE, CALIBRATION_FILE
    )
    images = cast(list[np.ndarray], images)
    masks = stereo.create_masks(images, cutouts)
    positions = {name: index for index, name in enumerate(image_names)}
    pair_indices = [(positions[first], positions[second]) for first, second in pairs]
    result = ba.refine_from_images(
        images,
        masks,
        poses,
        camera_matrix,
        pair_indices,
        optimize_poses=BA_OPTIMIZE_POSES,
        max_points=BA_MAX_POINTS,
        max_nfev=BA_MAX_NFEV,
    )
    original_names = [f"image_{reconstruction.image_number(name):04d}.png" for name in image_names]
    refined = dict(zip(original_names, result.optimization.camera_poses))
    print(
        f"Bundle adjustment: {result.track_count} tracks, "
        f"{result.feature_count} features, "
        f"mean reprojection error "
        f"{result.optimization.reprojection_errors_px.mean():.3f} px"
    )
    return refined, result


def run_pairs(pairs, output_dir, camera_poses_by_original=None):
    """Reconstruct each pair and record successful and skipped runs.

    Parameters
    ----------
    pairs : sequence of tuple of str
        Image pairs to process.
    output_dir : pathlib.Path
        Root for per-pair diagnostics.
    camera_poses_by_original : dict or None
        Optional refined poses keyed by numbered original filename.

    Returns
    -------
    clouds : list of numpy.ndarray
        Colored clouds from successful pairs.
    results : list of tuple
        CSV-ready pair, point-count, and status rows.
    """
    clouds, results = [], []
    for index, pair in enumerate(pairs, start=1):
        print(f"\nPair {index}/{len(pairs)}: {pair[0]} + {pair[1]}", flush=True)
        count, status = 0, "ok"
        try:
            cloud = reconstruction.find_3d_points(
                pair,
                IMAGE_DIR,
                POSE_FILE,
                output_dir / "pairs",
                CALIBRATION_FILE,
                camera_poses_by_original,
            )
            clouds.append(cloud)
            count = len(cloud)
        except (ValueError, RuntimeError) as error:
            status = str(error)
            print(f"Skipping pair: {status}", flush=True)
        results.append((*pair, count, status))
    return clouds, results


def combine_clouds(clouds):
    """Merge colored base-frame clouds and optionally remove voxel duplicates.

    Parameters
    ----------
    clouds : sequence of numpy.ndarray
        Arrays with columns ``X, Y, Z, R, G, B``.

    Returns
    -------
    numpy.ndarray
        Merged colored cloud after applying the configured voxel size.
    """
    cloud = np.vstack(clouds)  # Each row contains X, Y, Z, red, green, blue.
    if VOXEL_SIZE_M > 0:
        cells = np.floor(cloud[:, :3] / VOXEL_SIZE_M).astype(np.int64)
        _, indices = np.unique(cells, axis=0, return_index=True)
        cloud = cloud[np.sort(indices)]
    return cloud


def main():
    """Build and save a sparse cloud from neighboring captured views."""
    if NEIGHBOR_COUNT < 1:
        raise ValueError("NEIGHBOR_COUNT must be at least 1.")
    image_names = find_images()
    pairs = create_pairs(image_names)
    output_dir = new_output_folder()
    print(
        f"{len(image_names)} images; {len(pairs)} neighboring pairs. Output: {output_dir}"
    )
    refined_poses = None
    if ENABLE_BUNDLE_ADJUSTMENT:
        refined_poses, bundle_result = refine_camera_poses(image_names, pairs)
        np.savez_compressed(
            output_dir / "bundle_adjustment.npz",
            camera_poses=bundle_result.optimization.camera_poses,
            points_3d=bundle_result.optimization.points_3d,
            observations=bundle_result.observations,
            reprojection_errors_px=bundle_result.optimization.reprojection_errors_px,
            initial_cost=bundle_result.optimization.initial_cost,
            final_cost=bundle_result.optimization.final_cost,
        )
    clouds, results = run_pairs(pairs, output_dir, refined_poses)
    with (output_dir / "pair_results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_1", "image_2", "points", "status"])
        writer.writerows(results)
    if not clouds:
        raise RuntimeError(
            f'No pairs produced valid 3D points. See {output_dir / "pair_results.csv"}'
        )
    cloud = combine_clouds(clouds)
    reconstruction.save_point_cloud(output_dir / "points.ply", cloud)
    print(f"\nSuccessful pairs: {len(clouds)}/{len(pairs)}")
    print(
        f"Points before merging: {sum(len(part) for part in clouds)}; after merging: {len(cloud)}"
    )
    print(f'Saved combined point cloud: {output_dir / "points.ply"}')


if __name__ == "__main__":
    start_time = time.perf_counter()
    try:
        main()
    finally:
        print(f"Elapsed time: {time.perf_counter() - start_time:.2f} seconds")
