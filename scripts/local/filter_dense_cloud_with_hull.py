"""Keep dense-cloud points that fall inside a reconstructed visual hull.

Run, after creating both inputs::

    python scripts/local/filter_dense_cloud_with_hull.py

The visual-hull pipeline stores the occupied voxel volume in ``volume.npz``.
Each dense-cloud point is assigned to the voxel containing it and is retained
when that voxel is occupied.  Both files use meters in Baxter's base frame.
"""

import argparse
from pathlib import Path

import numpy as np

import create_dense_cloud as dense
import reconstruction_utils as utils


# ------------------------------Defaults------------------------------#

ROOT = dense.stereo.ROOT
IMAGE_NAME = dense.IMAGE_DIR.name
DENSE_CLOUD_FILE = (
    ROOT / "output/dense_clouds" / f"dense_{IMAGE_NAME}" / "points.ply"
)
HULL_VOLUME_FILE = (
    ROOT / "output/silhouettes" / f"silhouette_{IMAGE_NAME}" / "volume.npz"
)
OUTPUT_DIR = ROOT / "output/filtered_clouds" / f"filtered_{IMAGE_NAME}"


def load_ascii_xyzrgb(path):
    """Load an ASCII XYZRGB PLY written by ``save_point_cloud``.

    Parameters
    ----------
    path : pathlib.Path
        ASCII PLY containing ``x, y, z, red, green, blue`` vertex properties.

    Returns
    -------
    numpy.ndarray
        Cloud with shape ``(N, 6)``.
    """
    vertex_count = None
    header_end = None
    properties = []
    with path.open("r", encoding="ascii") as file:
        for line_number, line in enumerate(file):
            fields = line.split()
            if fields[:2] == ["format", "ascii"]:
                continue
            if fields[:2] == ["element", "vertex"]:
                vertex_count = int(fields[2])
            elif fields[:1] == ["property"] and len(fields) >= 3:
                properties.append(fields[-1])
            elif fields[:1] == ["end_header"]:
                header_end = line_number + 1
                break

    expected = ["x", "y", "z", "red", "green", "blue"]
    if vertex_count is None or header_end is None:
        raise ValueError(f"{path} is missing a valid ASCII PLY vertex header.")
    if properties != expected:
        raise ValueError(
            f"{path} must contain XYZRGB properties in this order; found {properties}."
        )

    data = np.loadtxt(path, skiprows=header_end, max_rows=vertex_count)
    if vertex_count == 0:
        return np.empty((0, 6), dtype=float)
    data = np.atleast_2d(data)
    if data.shape != (vertex_count, 6) or not np.isfinite(data).all():
        raise ValueError(f"{path} contains invalid XYZRGB vertex data.")
    return data


def load_hull_volume(path):
    """Load and validate the occupied visual-hull voxel volume."""
    with np.load(path) as volume:
        required = {"occupied", "origin_m", "voxel_size_m"}
        missing = required - set(volume.files)
        if missing:
            raise ValueError(f"{path} is missing volume fields: {sorted(missing)}")
        occupied = np.asarray(volume["occupied"], dtype=bool)
        origin = np.asarray(volume["origin_m"], dtype=float)
        voxel_size = float(volume["voxel_size_m"])

    if occupied.ndim != 3 or not occupied.size:
        raise ValueError(f"{path} must contain a non-empty 3-D occupied grid.")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError(f"{path} has an invalid voxel origin.")
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError(f"{path} has an invalid voxel size.")
    if not occupied.any():
        raise ValueError(f"{path} contains no occupied voxels.")
    return occupied, origin, voxel_size


def filter_cloud(cloud, occupied, origin_m, voxel_size_m):
    """Return points whose containing visual-hull voxel is occupied."""
    if cloud.ndim != 2 or cloud.shape[1] != 6:
        raise ValueError("cloud must have shape (N, 6).")
    if not len(cloud):
        return cloud.copy()

    # ``origin_m`` is the center of voxel [0, 0, 0]. Adding 0.5 before floor
    # converts a point coordinate to the index of the voxel containing it.
    indices = np.floor((cloud[:, :3] - origin_m) / voxel_size_m + 0.5).astype(
        np.int64
    )
    in_grid = np.all((indices >= 0) & (indices < np.asarray(occupied.shape)), axis=1)
    keep = np.zeros(len(cloud), dtype=bool)
    valid = indices[in_grid]
    keep[in_grid] = occupied[valid[:, 0], valid[:, 1], valid[:, 2]]
    return cloud[keep]


def create_parser():
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-cloud", type=Path, default=DENSE_CLOUD_FILE)
    parser.add_argument("--hull-volume", type=Path, default=HULL_VOLUME_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser


def main(args=None):
    """Filter the configured dense cloud and save the result."""
    options = create_parser().parse_args(args)
    cloud = load_ascii_xyzrgb(options.dense_cloud)
    occupied, origin, voxel_size = load_hull_volume(options.hull_volume)
    filtered = filter_cloud(cloud, occupied, origin, voxel_size)
    if not len(filtered):
        raise RuntimeError(
            "No dense-cloud points fall inside the visual hull. "
            "Check that both reconstructions use the same base frame."
        )

    folder = dense.create_output_folder(options.output_dir)
    utils.save_point_cloud(folder / "points.ply", filtered)
    np.savez_compressed(
        folder / "filter_results.npz",
        input_points=len(cloud),
        retained_points=len(filtered),
        occupied_voxels=np.count_nonzero(occupied),
        hull_volume=str(options.hull_volume),
        dense_cloud=str(options.dense_cloud),
    )
    print(
        f"Kept {len(filtered):,} of {len(cloud):,} dense-cloud points "
        f"({len(filtered) / len(cloud):.1%}).",
        flush=True,
    )
    print(f"Saved filtered cloud: {folder / 'points.ply'}", flush=True)
    return folder


if __name__ == "__main__":
    main()
