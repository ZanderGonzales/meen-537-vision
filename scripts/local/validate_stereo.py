"""Build a point cloud from depths confirmed by multiple stereo pairs.

Run: python scripts/local/validate_stereo.py
Use full-size undistorted photos and a white-background cutout for each photo.
Stereo matching settings come from find_stereo_points.py.
"""

import csv
import time

import numpy as np

import create_dense_cloud as dense
import find_stereo_points as stereo
from find_3d_points import image_number, save_point_cloud


# ------------------------------Settings------------------------------#

IMAGE_DIR = stereo.IMAGE_DIR
POSE_FILE = stereo.POSE_FILE
CALIBRATION_FILE = stereo.CALIBRATION_FILE
OUTPUT_DIR = stereo.ROOT / "output/stereo_points" / f"validated_{IMAGE_DIR.name}"

NEIGHBOR_COUNT = 2  # Pair each photo with the next two photos in capture order.
PIXEL_BIN_SIZE = 3  # Group nearby projected pixels in square cells (3 x 3 by default).
DEPTH_TOLERANCE_M = 0.005  # All agreeing depths must be within 5 mm of each other.
MIN_AGREEING_PAIRS = (
    2  # Separate pairs with a shared photo involve at least three photos.
)
VOXEL_SIZE_M = 0.002  # Keep one point per 2 mm cube across views; 0 disables this step.


def find_images():
    """Validate depth-agreement settings and locate at least three views.

    Returns
    -------
    list of str
        Cutout filenames returned by :func:`create_dense_cloud.find_images`.
    """
    # --------------------------Find images and cutouts--------------------#
    if PIXEL_BIN_SIZE < 1 or MIN_AGREEING_PAIRS < 2:
        raise ValueError(
            "Use a positive pixel bin size and at least two agreeing pairs."
        )
    if not np.isfinite(DEPTH_TOLERANCE_M) or DEPTH_TOLERANCE_M <= 0:
        raise ValueError("DEPTH_TOLERANCE_M must be positive and finite.")
    return dense.find_images(IMAGE_DIR, minimum_views=3)


def project_depth(cloud, view, camera_matrix):
    """Project base-frame cloud points into one original view's depth grid.

    Parameters
    ----------
    cloud : numpy.ndarray, shape (N, 6)
        XYZRGB points in Baxter's base frame.
    view : tuple
        ``(image, mask, camera_pose)`` for the target view.
    camera_matrix : numpy.ndarray
        Original camera intrinsic matrix.

    Returns
    -------
    numpy.ndarray
        Pixel-binned depth map in meters; empty cells contain ``NaN``.
    """
    # -------------------------Find depth at each pixel cell---------------#
    _, mask, pose = view
    height, width = mask.shape
    size = PIXEL_BIN_SIZE
    depth_map = np.full(
        ((height + size - 1) // size, (width + size - 1) // size),
        np.nan,
        dtype=np.float32,
    )

    # Each stereo pair has its own rectified images. Use the original camera
    # so different pairs can compare depth at the same image location.
    points = (cloud[:, :3] - pose[:3, 3]) @ pose[:3, :3]
    points = points[points[:, 2] > 0]
    projected = points @ camera_matrix.T
    pixels = projected[:, :2] / projected[:, 2:]
    # Round to pixel centers so numerical noise cannot move an exact pixel.
    x, y = np.rint(pixels).astype(int).T
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y, depth = x[inside], y[inside], points[inside, 2]
    on_skull = mask[y, x] > 0

    # Each pair contributes at most one depth per cell. Keep the nearest
    # sample because it is the surface visible from this camera position.
    cells = y[on_skull] // size, x[on_skull] // size
    np.fmin.at(depth_map, cells, depth[on_skull])
    return depth_map


def project_pair_clouds(clouds_by_pair, views, camera_matrix):
    """Project every pair cloud into both source-view depth maps.

    Returns
    -------
    dict
        View name mapped to a list of depth maps contributed by its pairs.
    """
    # --------------------------Project each pair cloud--------------------#
    depths_by_view = {name: [] for name in views}
    for pair, cloud in clouds_by_pair.items():
        for name in pair:
            depths_by_view[name].append(
                project_depth(cloud, views[name], camera_matrix)
            )
    return depths_by_view


def find_agreeing_depths(depth_maps):
    """Select the best unambiguous agreeing-depth group per image cell.

    Parameters
    ----------
    depth_maps : sequence of numpy.ndarray
        Same-shaped maps in meters, with ``NaN`` for missing samples.

    Returns
    -------
    best_depth : numpy.ndarray
        Mean depth of the strongest group, or ``NaN`` when support is too low
        or equally supported surfaces conflict.
    compared : int
        Number of cells observed by at least ``MIN_AGREEING_PAIRS`` maps.
    """
    # ---------------------------Check depth agreement---------------------#
    depths = np.sort(np.stack(depth_maps), axis=0)  # Missing depths (NaN) sort last.
    best_count = np.zeros(depths.shape[1:], dtype=int)
    best_depth = np.full(depths.shape[1:], np.nan)
    ambiguous = np.zeros(depths.shape[1:], dtype=bool)

    for nearest in depths:
        # Start a group at each candidate depth. Compare its full span to the
        # tolerance so a chain of small differences cannot join distant points.
        gap = depths - nearest
        agree = (gap >= 0) & (gap <= DEPTH_TOLERANCE_M)
        count = agree.sum(axis=0)
        total = np.where(agree, depths, 0).sum(axis=0)
        average = np.divide(
            total, count, out=np.full_like(best_depth, np.nan), where=count > 0
        )

        stronger = count > best_count
        tied = (count == best_count) & (count >= MIN_AGREEING_PAIRS)
        # If two equally supported surfaces disagree, leave the cell empty.
        ambiguous |= tied & (np.abs(average - best_depth) > DEPTH_TOLERANCE_M)
        ambiguous[stronger] = False
        best_count[stronger] = count[stronger]
        best_depth[stronger] = average[stronger]

    best_depth[(best_count < MIN_AGREEING_PAIRS) | ambiguous] = np.nan
    compared = (np.isfinite(depths).sum(axis=0) >= MIN_AGREEING_PAIRS).sum()
    return best_depth, int(compared)


def depth_to_cloud(depth, view, camera_matrix):
    """Convert agreed depth cells into colored Baxter-base points.

    Returns
    -------
    numpy.ndarray, shape (N, 6)
        XYZRGB points with metric coordinates and RGB colors sampled from the
        original image.
    """
    # --------------------------Reconstruct agreed depths------------------#
    image, mask, pose = view
    rows, columns = np.where(np.isfinite(depth))
    # Use the center of each pixel cell, including partial cells at the edge.
    x = np.minimum(columns * PIXEL_BIN_SIZE + PIXEL_BIN_SIZE // 2, image.shape[1] - 1)
    y = np.minimum(rows * PIXEL_BIN_SIZE + PIXEL_BIN_SIZE // 2, image.shape[0] - 1)
    on_skull = mask[y, x] > 0
    x, y = x[on_skull], y[on_skull]
    pixels = np.column_stack((x, y, np.ones(len(x))))
    rays = pixels @ np.linalg.inv(camera_matrix).T
    camera_points = rays * depth[rows[on_skull], columns[on_skull], None]
    base_points = camera_points @ pose[:3, :3].T + pose[:3, 3]
    colors = image[y, x, ::-1]  # BGR to RGB.
    return np.column_stack((base_points, colors))


def validate_views(depths_by_view, views, camera_matrix):
    """Compare shared-view depth maps and collect agreed point clouds.

    Returns
    -------
    clouds : list of numpy.ndarray
        Per-view XYZRGB clouds containing only agreed depths.
    results : list of tuple
        Rows containing view name, contributing pair count, comparable cell
        count, and accepted point count.
    """
    # ---------------------------Validate each view------------------------#
    clouds, results = [], []
    for name, maps in depths_by_view.items():
        compared, kept = 0, 0
        if len(maps) >= MIN_AGREEING_PAIRS:
            depth, compared = find_agreeing_depths(maps)
            cloud = depth_to_cloud(depth, views[name], camera_matrix)
            clouds.append(cloud)
            kept = len(cloud)
        results.append((name, len(maps), compared, kept))
        print(
            f"Image {image_number(name)}: {kept:,} agreed points from {compared:,} comparable cells"
        )
    return clouds, results


def save_results(cloud, pair_results, view_results, folder):
    """Write pair/view reports and save the validated cloud as a PLY file.

    Raises
    ------
    RuntimeError
        If the shared-view validation rejects every point.
    """
    # ---------------------------Save reports and cloud--------------------#
    dense.save_pair_results(pair_results, folder)
    with (folder / "view_results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["shared_image", "contributing_pairs", "comparable_cells", "agreed_points"]
        )
        writer.writerows(view_results)
    if not len(cloud):
        raise RuntimeError(
            f"No points passed the shared-view depth check. See the reports in {folder}."
        )

    path = folder / "points.ply"
    save_point_cloud(path, cloud)
    print(f"\nSaved {len(cloud):,} validated 3D points: {path}")


def main():
    """Run multi-pair stereo validation and save its agreed cloud."""
    image_names = find_images()
    pairs = dense.create_pairs(image_names, NEIGHBOR_COUNT)
    views, camera_matrix = dense.load_views(
        image_names, IMAGE_DIR, POSE_FILE, CALIBRATION_FILE
    )
    if dense.ENABLE_BUNDLE_ADJUSTMENT:
        views, _ = dense.refine_views(image_names, pairs, views, camera_matrix)
    folder = dense.create_output_folder(OUTPUT_DIR)
    clouds_by_pair, pair_results = dense.run_pairs(pairs, views, camera_matrix)
    depths_by_view = project_pair_clouds(clouds_by_pair, views, camera_matrix)
    clouds, view_results = validate_views(depths_by_view, views, camera_matrix)
    cloud = dense.combine_clouds(clouds, VOXEL_SIZE_M)
    save_results(cloud, pair_results, view_results, folder)


if __name__ == "__main__":
    start_time = time.perf_counter()
    try:
        main()
    finally:
        print(f"Elapsed time: {time.perf_counter() - start_time:.2f} seconds")
