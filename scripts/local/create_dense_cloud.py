"""Combine the colored points from neighboring stereo pairs into one cloud.

Run: python scripts/local/create_dense_cloud.py
Use full-size undistorted photos with matching white-background cutouts.
Stereo settings and the camera transform come from the two-image pipeline.
"""

import csv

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
    """Find the cutout for each numbered original photo in capture order."""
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
    """Select nearby capture views, which are more likely to overlap."""
    # -----------------------------Choose pairs----------------------------#
    if neighbor_count < 1:
        raise ValueError("NEIGHBOR_COUNT must be at least 1.")
    return [
        (first, second)
        for i, first in enumerate(image_names)
        for second in image_names[i + 1 : i + 1 + neighbor_count]
    ]


def load_views(image_names, image_dir, pose_file, calibration_file):
    """Load and mask each photo once, even when several pairs use it."""
    # --------------------------Load and mask the views--------------------#
    print(f"Preparing {len(image_names)} photos and masks...", flush=True)
    images, cutouts, camera_matrix, poses = stereo.load_images(
        image_names, image_dir, pose_file, calibration_file
    )
    masks = stereo.create_masks(images, cutouts)
    views = dict(zip(image_names, zip(images, masks, poses)))
    return views, camera_matrix


def create_output_folder(output_dir):
    """Preserve earlier results by adding _v2, _v3, and so on."""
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
    """Run the two-image stereo pipeline for each pair and record its result."""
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
    """Refine poses once before rectifying any dense stereo pair."""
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
    """Stack points already expressed in Baxter's base frame."""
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
    """Record the number of points from each pair and any reasons for skipping."""
    # ---------------------------Save the pair report----------------------#
    with (folder / "pair_results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_1", "image_2", "stereo_points", "status"])
        writer.writerows(pair_results)


def save_results(cloud, pair_results, folder):
    """Save the full colored PLY and its pair report for inspection."""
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
    main()
