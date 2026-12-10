"""Reconstruct an outer surface from silhouettes and recorded camera poses.

Run: python scripts/local/create_visual_hull.py
Use full-size images undistorted with the original K and matching cutouts.
"""

import csv
import struct
import time
from itertools import product

import cv2 as cv
import numpy as np
from scipy.ndimage import binary_erosion

import create_dense_cloud as dense
import find_stereo_points as stereo
from reconstruction_utils import image_number, save_point_cloud, load_images


# ------------------------------Settings------------------------------#

IMAGE_DIR = stereo.ROOT / "data/skull_undistorted_2"
POSE_FILE = stereo.ROOT / "data/skull_distorted_2/poses.csv"
CALIBRATION_FILE = stereo.CALIBRATION_FILE
OUTPUT_DIR = stereo.ROOT / "output/silhouettes" / f"silhouette_{IMAGE_DIR.name}"

BOX_CENTER_M = (0.592, -0.656, 0.197)  # X, Y, Z in Baxter's base frame.
BOX_SIZE_M = (0.30, 0.30, 0.30)
VOXEL_SIZE_M = 0.004
MASK_MARGIN_PX = 6  # Extra room around each carving mask for alignment error.
MIN_VISIBLE_VIEWS = 8
MIN_FOREGROUND_FRACTION = 0.90  # 9 foreground votes when a voxel is visible 10 times.
HOLDOUT_IMAGES = ()  # Used for validation only. Set () to use all views.
ENABLE_MESH_CREATION = True
ENABLE_STL_CREATION = True  # Also write mesh.stl in millimeters when creating a mesh.


def create_silhouette_masks(cutouts):
    """Convert white-background cutouts into full-size binary masks.

    Returns
    -------
    list of numpy.ndarray
        One ``uint8`` mask per view, with foreground set to 255.
    """
    # ----------------------------Make silhouettes--------------------------#
    masks = [
        cv.bitwise_not(cv.inRange(image, (250, 250, 250), (255, 255, 255)))
        for image in cutouts
    ]
    if any(not mask.any() or mask.all() for mask in masks):
        raise ValueError(
            "Each cutout must contain both foreground and white background."
        )
    return masks


def split_views(image_names, images, masks, poses):
    """Separate carving views from the views reserved for validation.

    Returns
    -------
    carving_views, holdout_views : dict
        Map each image number to ``(image, mask, camera_pose)``.
    """
    # -------------------------Choose carving and test views----------------#
    views = {
        image_number(name): view
        for name, view in zip(image_names, zip(images, masks, poses))
    }
    missing = set(HOLDOUT_IMAGES) - views.keys()
    if missing:
        raise ValueError(f"Holdout image numbers were not found: {sorted(missing)}.")
    carving = {
        number: view for number, view in views.items() if number not in HOLDOUT_IMAGES
    }
    holdout = {number: views[number] for number in HOLDOUT_IMAGES}
    if not 2 <= MIN_VISIBLE_VIEWS <= len(carving):
        raise ValueError(
            "MIN_VISIBLE_VIEWS must be between 2 and the carving view count."
        )
    print(f"Carving views: {len(carving)}. Held-out views: {len(holdout)}.", flush=True)
    return carving, holdout


def create_voxel_grid():
    """Create a grid of voxel centers inside the configured clipping box.

    Returns
    -------
    numpy.ndarray
        A grid with shape ``(nx, ny, nz, 3)`` in Baxter's base frame.
    """
    # ---------------------------Build the voxel grid-----------------------#
    center, size = np.asarray(BOX_CENTER_M), np.asarray(BOX_SIZE_M)
    if center.shape != (3,) or size.shape != (3,):
        raise ValueError("BOX_CENTER_M and BOX_SIZE_M need three coordinates each.")
    if (
        not np.isfinite(center).all()
        or not np.isfinite(size).all()
        or not np.isfinite(VOXEL_SIZE_M)
        or VOXEL_SIZE_M <= 0
        or np.any(size < VOXEL_SIZE_M)
    ):
        raise ValueError("Use finite box settings and a voxel size that fits the box.")

    counts = np.floor(size / VOXEL_SIZE_M + 1e-9).astype(int)
    axes = [
        mid + (np.arange(count) - (count - 1) / 2) * VOXEL_SIZE_M
        for mid, count in zip(center, counts)
    ]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def project_points(points, camera_pose, camera_matrix):
    """Project base-frame points into an original undistorted photo.

    Parameters
    ----------
    points : numpy.ndarray, shape (N, 3)
        XYZ coordinates in meters in Baxter's base frame.
    camera_pose : numpy.ndarray, shape (4, 4)
        Camera-to-base transform from the recorded endpoint pose.
    camera_matrix : numpy.ndarray, shape (3, 3)
        Intrinsic matrix for the undistorted photo.

    Returns
    -------
    pixels, depths : numpy.ndarray
        Pixel coordinates ``(u, v)`` and forward camera depths.
    """
    # ------------------------------Project to pixels-----------------------#
    projection = camera_matrix @ np.linalg.inv(camera_pose)[:3]
    homogeneous = cv.transform(points.reshape(-1, 1, 3), projection)
    pixels = cv.convertPointsFromHomogeneous(homogeneous).reshape(-1, 2)
    return pixels, homogeneous[:, 0, 2]


def count_votes(grid, views, camera_matrix):
    """Count usable projections and foreground votes for each voxel.

    Returns
    -------
    visible, foreground : numpy.ndarray
        Counts with the same spatial shape as the voxel grid.
    """
    # --------------------------Compare with each silhouette----------------#
    if MASK_MARGIN_PX < 0:
        raise ValueError("MASK_MARGIN_PX must be nonnegative.")
    points = grid.reshape(-1, 3)
    visible = np.zeros(len(points), dtype=np.int32)
    foreground = np.zeros_like(visible)
    margin_width = 2 * MASK_MARGIN_PX + 1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (margin_width, margin_width))

    for _, mask, pose in views.values():
        allowed = cv.dilate(mask, kernel)
        pixels, depths = project_points(points, pose, camera_matrix)
        u, v = np.rint(pixels).T
        height, width = mask.shape
        # Out-of-frame and behind-camera voxels get no vote from this view.
        inside = (depths > 1e-6) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        visible[inside] += 1
        foreground[inside] += allowed[v[inside].astype(int), u[inside].astype(int)] > 0
    shape = grid.shape[:3]
    return visible.reshape(shape), foreground.reshape(shape)


def carve_volume(visible, foreground):
    """Keep voxels supported by enough views and enough foreground votes."""
    # ----------------------------Carve the 3D volume-----------------------#
    if not 0 < MIN_FOREGROUND_FRACTION <= 1:
        raise ValueError(
            "MIN_FOREGROUND_FRACTION must be greater than 0 and at most 1."
        )
    occupied = (visible >= MIN_VISIBLE_VIEWS) & (
        foreground >= MIN_FOREGROUND_FRACTION * visible
    )
    if not occupied.any():
        raise RuntimeError(
            "No voxels survived. Check the clipping box, masks, poses, and vote settings."
        )
    print(
        f"Kept {np.count_nonzero(occupied):,} of {occupied.size:,} voxels.", flush=True
    )
    return occupied


def extract_surface(grid, occupied):
    """Return the centers of occupied voxels with an exposed face."""
    # --------------------------Extract the outer surface-------------------#
    # Check all six face neighbors in 3D and keep the mask explicitly boolean.
    interior = np.asarray(binary_erosion(occupied), dtype=np.bool_)
    return grid[occupied & ~interior]


def save_results(surface, grid, occupied, folder):
    """Save the surface PLY and the occupancy grid in a versioned folder."""
    # --------------------------Save the silhouette model-------------------#
    colors = np.broadcast_to((185, 185, 185), surface.shape)
    path = folder / "points.ply"
    save_point_cloud(path, np.column_stack((surface, colors)))
    # The origin is the center of voxel [0, 0, 0]. Save the grid for later meshing.
    np.savez_compressed(
        folder / "volume.npz",
        occupied=occupied,
        origin_m=grid[0, 0, 0],
        voxel_size_m=VOXEL_SIZE_M,
    )
    print(f"Saved {len(surface):,} surface points: {path}", flush=True)


def create_mesh(occupied, origin_m, voxel_size_m, folder):
    """Save the volume as a PLY mesh and optionally export a binary STL.

    Parameters
    ----------
    occupied : numpy.ndarray
        Boolean voxel grid with axes ordered X, Y, Z.
    origin_m : numpy.ndarray
        XYZ coordinates of the first voxel center in Baxter's base frame.
    voxel_size_m : float
        Distance between adjacent voxel centers in meters.
    folder : pathlib.Path
        Output directory for ``mesh.ply`` and optional ``mesh.stl``.
    """
    # --------------------------Extract the mesh surface--------------------#
    from skimage.measure import marching_cubes

    # Empty padding closes the surface where occupied voxels touch the box.
    volume = np.pad(occupied, 1)
    vertices, faces, _, _ = marching_cubes(
        volume,
        level=0.5,
        spacing=(voxel_size_m,) * 3,
        gradient_direction="ascent",  # Outward triangle winding in XYZ order.
        allow_degenerate=False,
    )
    # Restore the original frame and account for the one-voxel padding.
    vertices += origin_m - voxel_size_m

    # ----------------------------Write the mesh PLY------------------------#
    path = folder / "mesh.ply"
    with path.open("w", encoding="ascii", newline="\n") as file:
        file.write(
            "ply\nformat ascii 1.0\ncomment Baxter base frame; meters\n"
            f"element vertex {len(vertices)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            f"element face {len(faces)}\n"
            "property list uchar int vertex_indices\nend_header\n"
        )
        np.savetxt(file, vertices, fmt="%.6f")
        np.savetxt(file, np.column_stack((np.full(len(faces), 3), faces)), fmt="%d")
    print(f"Saved mesh with {len(faces):,} triangles: {path}", flush=True)

    if ENABLE_STL_CREATION:
        # ---------------------------Write the mesh STL-------------------------#
        # Write every triangle's vertices in millimeters for CAD import.
        triangles = vertices[faces] * 1000
        normals = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)

        # A binary STL stores the normal, three vertices, and a zero attribute count.
        record = np.dtype(
            [
                ("normal", "<f4", (3,)),
                ("vertices", "<f4", (3, 3)),
                ("attribute_count", "<u2"),
            ]
        )
        facets = np.zeros(len(faces), dtype=record)
        facets["normal"] = normals
        facets["vertices"] = triangles

        stl_path = path.with_suffix(".stl")
        with stl_path.open("wb") as file:
            file.write(b"Visual hull | Baxter base frame | millimeters".ljust(80, b" "))
            file.write(struct.pack("<I", len(facets)))
            file.write(facets.tobytes())
        print(f"Saved STL with {len(facets):,} triangles: {stl_path}", flush=True)


def render_silhouette(surface, pose, camera_matrix, image_shape):
    """Rasterize the projected footprints of the surface voxels.

    Returns
    -------
    numpy.ndarray
        Binary silhouette of the volume in the requested view.
    """
    # -------------------------Project the reconstructed outline------------#
    offsets = np.array(list(product((-0.5, 0.5), repeat=3))) * VOXEL_SIZE_M
    corners = surface[:, None, :] + offsets
    pixels, depths = project_points(corners.reshape(-1, 3), pose, camera_matrix)
    in_front = (depths.reshape(-1, 8) > 1e-6).all(axis=1)
    valid_corners = np.rint(pixels.reshape(-1, 8, 2)[in_front]).astype(np.int32)
    predicted = np.zeros(image_shape, dtype=np.uint8)
    # Filling each cube's footprint avoids gaps between projected centers.
    for polygon in valid_corners:
        cv.fillConvexPoly(predicted, cv.convexHull(polygon), 255)
    return predicted


def validate_views(surface, views, camera_matrix, folder):
    """Save overlays and silhouette overlap scores for the held-out photos."""
    # -------------------------Compare with held-out photos-----------------#
    if not views:
        return
    with (folder / "view_results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["held_out_image", "intersection_pixels", "union_pixels", "silhouette_iou"]
        )
        for number, (image, mask, pose) in views.items():
            predicted = render_silhouette(surface, pose, camera_matrix, mask.shape)
            overlap = cv.bitwise_and(predicted, mask)
            intersection = cv.countNonZero(overlap)
            union = cv.countNonZero(cv.bitwise_or(predicted, mask))
            iou = intersection / union
            writer.writerow([number, intersection, union, f"{iou:.4f}"])

            # The overlay shows agreement and which outline extends farther.
            tint = image.copy()
            tint[overlap > 0] = (0, 220, 0)
            tint[(mask > 0) & (predicted == 0)] = (255, 110, 0)
            tint[(predicted > 0) & (mask == 0)] = (0, 0, 255)
            preview = cv.addWeighted(image, 0.55, tint, 0.45, 0)
            caption = f"Overlap {iou:.0%} | Green = both | Blue = cutout | Red = hull"
            font = cv.FONT_HERSHEY_SIMPLEX
            (text_width, _), _ = cv.getTextSize(caption, font, 0.65, 1)
            cv.rectangle(
                preview, (8, 6), (text_width + 22, 36), (25, 25, 25), cv.FILLED
            )
            cv.putText(preview, caption, (15, 28), font, 0.65, (255, 255, 255), 1)
            if not cv.imwrite(str(folder / f"held_out_{number:02d}.png"), preview):
                raise OSError(
                    f"Could not save the validation overlay for image {number}."
                )
            print(f"Held-out image {number}: {iou:.1%} silhouette overlap.", flush=True)


def main():
    """Run the silhouette carving pipeline and save its diagnostics."""
    image_names = dense.find_images(IMAGE_DIR)
    images, cutouts, camera_matrix, poses = load_images(
        image_names, IMAGE_DIR, POSE_FILE, CALIBRATION_FILE
    )
    masks = create_silhouette_masks(cutouts)
    carving_views, holdout_views = split_views(image_names, images, masks, poses)
    grid = create_voxel_grid()
    visible, foreground = count_votes(grid, carving_views, camera_matrix)
    occupied = carve_volume(visible, foreground)
    surface = extract_surface(grid, occupied)
    folder = dense.create_output_folder(OUTPUT_DIR)
    save_results(surface, grid, occupied, folder)
    if ENABLE_MESH_CREATION:
        create_mesh(occupied, grid[0, 0, 0], VOXEL_SIZE_M, folder)
    validate_views(surface, holdout_views, camera_matrix, folder)


if __name__ == "__main__":
    start_time = time.perf_counter()
    try:
        main()
    finally:
        print(f"Elapsed time: {time.perf_counter() - start_time:.2f} seconds")
