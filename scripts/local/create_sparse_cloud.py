"""Combine sparse reconstructions from neighboring images into one colored cloud.

Run: python scripts/local/create_sparse_cloud.py
Each original image needs a same-size white-background cutout in IMAGE_DIR.
Pair diagnostics use the Boolean settings in find_3d_points.py.
"""

import csv
from pathlib import Path

import numpy as np
import find_3d_points as reconstruction


# ------------------------------Settings------------------------------#

ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "data/skull_undistorted_2"
POSE_FILE = (
    IMAGE_DIR.with_name(IMAGE_DIR.name.replace("undistorted", "distorted"))
    / "poses.csv"
)
CALIBRATION_FILE = ROOT / "data/camera_calibration.npz"
OUTPUT_DIR = ROOT / "output" / "sparse_clouds" / f"{IMAGE_DIR.name}_cloud"
NEIGHBOR_COUNT = 2  # Compare each image with the next two captured views.
VOXEL_SIZE_M = 0.002  # Keep one point per 2 mm cube; set to 0 to keep every point.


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


def run_pairs(pairs, output_dir):
    """Run the existing two-image pipeline, recording pairs with no usable points."""
    clouds, results = [], []
    for index, pair in enumerate(pairs, start=1):
        print(f"\nPair {index}/{len(pairs)}: {pair[0]} + {pair[1]}", flush=True)
        count, status = 0, "ok"
        try:
            cloud = reconstruction.find_3d_points(
                pair, IMAGE_DIR, POSE_FILE, output_dir / "pairs", CALIBRATION_FILE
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
    clouds, results = run_pairs(pairs, output_dir)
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
