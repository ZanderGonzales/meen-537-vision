"""Combine sparse reconstructions from neighboring images into one colored cloud.

Run: python scripts/local/create_sparse_cloud.py
Each original image needs a same-size white-background cutout in IMAGE_DIR.
Pair diagnostics use the Boolean settings in find_3d_points.py.
"""

import csv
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
    """Return cutout filenames in capture order after checking originals and poses."""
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
    """Select neighboring views; the reconstruction filters check their matches."""
    pairs = []
    for first_index, first_image in enumerate(image_names):
        last_index = min(first_index + NEIGHBOR_COUNT + 1, len(image_names))
        for second_image in image_names[first_index + 1 : last_index]:
            pairs.append((first_image, second_image))
    return pairs


def new_output_folder():
    """Preserve previous runs by adding _v2, _v3, and so on when needed."""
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
    """Use sparse multi-view tracks to refine the recorded camera poses."""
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
    """Run the existing two-image pipeline, recording pairs with no usable points."""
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
    """Stack points already in Baxter's base frame, then reduce spatial duplicates."""
    cloud = np.vstack(clouds)  # Each row contains X, Y, Z, red, green, blue.
    if VOXEL_SIZE_M > 0:
        cells = np.floor(cloud[:, :3] / VOXEL_SIZE_M).astype(np.int64)
        _, indices = np.unique(cells, axis=0, return_index=True)
        cloud = cloud[np.sort(indices)]
    return cloud


def main():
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
    main()
