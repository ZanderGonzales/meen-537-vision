"""Bundle-adjust sparse multi-view landmarks and optional camera poses.

The reconstruction scripts represent each camera pose as a camera-to-Baxter
homogeneous transform.  This module keeps that convention and minimizes pixel
reprojection error for observations shared by multiple views.

Observation rows have the form ``(point_index, camera_index, u, v)``.  Camera
intrinsics remain fixed.  By default only the 3D points are optimized; pose
optimization is opt-in because changing robot-recorded poses can move the
reconstruction away from Baxter's base frame without useful priors.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from typing import Sequence

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares


Array = np.ndarray


@dataclass(frozen=True)
class BundleAdjustmentResult:
    """Optimized values and solver diagnostics."""

    points_3d: Array
    camera_poses: Array
    initial_cost: float
    final_cost: float
    success: bool
    message: str
    nfev: int
    reprojection_errors_px: Array


@dataclass(frozen=True)
class MultiViewResult:
    """Bundle-adjustment output plus the observations used to obtain it."""

    optimization: BundleAdjustmentResult
    observations: Array
    track_count: int
    feature_count: int


def _validate_inputs(
    points_3d: Array,
    observations: Array,
    camera_poses: Array,
    camera_matrix: Array,
) -> tuple[Array, Array, Array, Array]:
    """Validate and normalize the arrays used by the optimizer."""
    points_3d = np.asarray(points_3d, dtype=np.float64)
    observations = np.asarray(observations, dtype=np.float64)
    camera_poses = np.asarray(camera_poses, dtype=np.float64)
    camera_matrix = np.asarray(camera_matrix, dtype=np.float64)

    if points_3d.ndim != 2 or points_3d.shape[1] != 3:
        raise ValueError("points_3d must have shape (point_count, 3).")
    if observations.ndim != 2 or observations.shape[1] != 4:
        raise ValueError(
            "observations must have columns: point_index, camera_index, u, v."
        )
    if camera_poses.ndim != 3 or camera_poses.shape[1:] != (4, 4):
        raise ValueError("camera_poses must have shape (camera_count, 4, 4).")
    if camera_matrix.shape != (3, 3):
        raise ValueError("camera_matrix must have shape (3, 3).")
    if not np.isfinite(
        np.concatenate((points_3d.ravel(), observations.ravel(), camera_poses.ravel(), camera_matrix.ravel()))
    ).all():
        raise ValueError("Bundle-adjustment inputs must be finite.")
    if len(points_3d) == 0 or len(observations) == 0:
        raise ValueError("At least one point and one observation are required.")

    point_indices = observations[:, 0].astype(np.int64)
    camera_indices = observations[:, 1].astype(np.int64)
    if not np.array_equal(point_indices, observations[:, 0]):
        raise ValueError("Point indices must be integers.")
    if not np.array_equal(camera_indices, observations[:, 1]):
        raise ValueError("Camera indices must be integers.")
    if point_indices.min() < 0 or point_indices.max() >= len(points_3d):
        raise ValueError("Observation point index is out of range.")
    if camera_indices.min() < 0 or camera_indices.max() >= len(camera_poses):
        raise ValueError("Observation camera index is out of range.")
    return points_3d, observations, camera_poses, camera_matrix


def _apply_pose_correction(pose: Array, correction: Array) -> Array:
    """Apply a base-frame SE(3) correction to a camera-to-base pose."""
    rotation, _ = cv.Rodrigues(correction[:3])
    corrected = np.eye(4, dtype=np.float64)
    corrected[:3, :3] = rotation
    corrected[:3, 3] = correction[3:]
    return corrected @ pose


def _triangulate_track(
    observations: Sequence[tuple[int, Array]], projections: Sequence[Array]
) -> Array | None:
    """Triangulate one track with a linear multi-view DLT solve."""
    rows = []
    for camera_index, pixel in observations:
        projection = projections[camera_index]
        u, v = pixel
        rows.append(u * projection[2] - projection[0])
        rows.append(v * projection[2] - projection[1])
    _, _, vh = np.linalg.svd(np.asarray(rows))
    homogeneous = vh[-1]
    if abs(homogeneous[3]) < 1e-12:
        return None
    point = homogeneous[:3] / homogeneous[3]
    return point if np.isfinite(point).all() else None


def _union_find_tracks(
    camera_count: int,
    feature_count: int,
    pair_matches: Sequence[tuple[int, int, Sequence[tuple[int, int]]]],
) -> list[list[tuple[int, int]]]:
    """Turn verified pair matches into feature tracks with no image conflicts."""
    nodes = [(camera_index, feature_index)
             for camera_index in range(camera_count)
             for feature_index in range(feature_count)]
    parent = {node: node for node in nodes}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(first, second):
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            parent[root_second] = root_first

    for first_camera, second_camera, matches in pair_matches:
        for first_feature, second_feature in matches:
            union((first_camera, first_feature), (second_camera, second_feature))

    components = defaultdict(list)
    for node in nodes:
        components[find(node)].append(node)

    tracks = []
    for component in components.values():
        by_camera = defaultdict(list)
        for camera_index, feature_index in component:
            by_camera[camera_index].append(feature_index)
        # A contradictory component has two different features from one image.
        if all(len(features) == 1 for features in by_camera.values()) and len(by_camera) >= 2:
            tracks.append([(camera, features[0]) for camera, features in by_camera.items()])
    return tracks


def refine_from_images(
    images: Sequence[Array],
    masks: Sequence[Array],
    camera_poses: Array,
    camera_matrix: Array,
    pair_indices: Sequence[tuple[int, int]],
    *,
    optimize_poses: bool = True,
    pose_prior_sigma: tuple[float, float] | None = (0.01, 0.002),
    max_points: int | None = 500,
    max_nfev: int = 100,
) -> MultiViewResult:
    """Detect, track, triangulate, and bundle-adjust sparse image features.

    ``camera_poses`` must be camera-to-base transforms.  ``pair_indices``
    selects the overlapping view pairs to match, for example ``[(0, 1), (1, 2)]``.
    The returned poses can be passed to the dense stereo pipeline.
    """
    if len(images) != len(masks) or len(images) != len(camera_poses):
        raise ValueError("images, masks, and camera_poses must have equal lengths.")
    if len(images) < 2:
        raise ValueError("At least two images are required for bundle adjustment.")
    if max_points is not None and max_points < 1:
        raise ValueError("max_points must be positive or None.")

    sift = cv.SIFT_create()  # type: ignore[attr-defined]
    features = []
    for image, mask in zip(images, masks):
        keypoints, descriptors = sift.detectAndCompute(
            cv.cvtColor(image, cv.COLOR_BGR2GRAY), mask
        )
        if descriptors is None or len(descriptors) < 2:
            raise ValueError("Not enough distinctive features in one of the images.")
        features.append((keypoints, descriptors))

    matcher = cv.BFMatcher(cv.NORM_L2, crossCheck=True)
    verified_pairs = []
    for first_camera, second_camera in pair_indices:
        if not 0 <= first_camera < len(images) or not 0 <= second_camera < len(images):
            raise ValueError("A pair index is outside the image list.")
        if first_camera == second_camera:
            continue
        keypoints_first, descriptors_first = features[first_camera]
        keypoints_second, descriptors_second = features[second_camera]
        matches = matcher.match(descriptors_first, descriptors_second)
        if len(matches) < 8:
            continue
        first_pixels = np.asarray(
            [keypoints_first[m.queryIdx].pt for m in matches], dtype=np.float64
        )
        second_pixels = np.asarray(
            [keypoints_second[m.trainIdx].pt for m in matches], dtype=np.float64
        )
        cv.setRNGSeed(0)
        _, inliers = cv.findFundamentalMat(
            first_pixels, second_pixels, cv.FM_RANSAC, 2.0, 0.99
        )
        if inliers is None:
            continue
        verified_pairs.append((
            first_camera,
            second_camera,
            [(m.queryIdx, m.trainIdx) for m, keep in zip(matches, inliers.ravel()) if keep],
        ))

    if not verified_pairs:
        raise RuntimeError("No image pair produced RANSAC-verified matches.")

    tracks = _union_find_tracks(
        len(images), max(len(item[0]) for item in features), verified_pairs
    )
    if max_points is not None:
        tracks = sorted(tracks, key=len, reverse=True)[:max_points]
    if not tracks:
        raise RuntimeError("No consistent multi-view feature tracks were found.")

    camera_poses = np.asarray(camera_poses, dtype=np.float64)
    projections = [camera_matrix @ np.linalg.inv(pose)[:3] for pose in camera_poses]
    initial_points = []
    observation_rows = []
    for track in tracks:
        track_observations = [
            (camera, np.asarray(features[camera][0][feature].pt, dtype=np.float64))
            for camera, feature in track
        ]
        point = _triangulate_track(track_observations, projections)
        if point is None:
            continue
        _, depths = _project(
            point[None],
            np.asarray([[0, camera, *pixel] for camera, pixel in track_observations]),
            camera_poses,
            camera_matrix,
        )
        if np.any(depths <= 0):
            continue
        point_index = len(initial_points)
        initial_points.append(point)
        observation_rows.extend(
            (point_index, camera, pixel[0], pixel[1])
            for camera, pixel in track_observations
        )

    if not initial_points:
        raise RuntimeError("No triangulated tracks lie in front of all cameras.")
    observations = np.asarray(observation_rows, dtype=np.float64)
    optimization = bundle_adjust(
        np.asarray(initial_points),
        observations,
        camera_poses,
        np.asarray(camera_matrix),
        optimize_poses=optimize_poses,
        pose_prior_sigma=pose_prior_sigma,
        max_nfev=max_nfev,
    )
    return MultiViewResult(
        optimization=optimization,
        observations=observations,
        track_count=len(initial_points),
        feature_count=sum(len(keypoints) for keypoints, _ in features),
    )


def _project(
    points_3d: Array,
    observations: Array,
    camera_poses: Array,
    camera_matrix: Array,
) -> tuple[Array, Array]:
    """Project observed points into their corresponding camera images."""
    point_indices = observations[:, 0].astype(np.int64)
    camera_indices = observations[:, 1].astype(np.int64)
    base_points = points_3d[point_indices]
    camera_points = np.empty_like(base_points)

    for camera_index in np.unique(camera_indices):
        selected = camera_indices == camera_index
        pose = camera_poses[camera_index]
        camera_points[selected] = (
            base_points[selected] - pose[:3, 3]
        ) @ pose[:3, :3]

    homogeneous = camera_points @ camera_matrix.T
    depths = homogeneous[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        projected = homogeneous[:, :2] / depths[:, None]
    return projected, depths


def _unpack(
    values: Array,
    initial_points: Array,
    initial_poses: Array,
    optimize_poses: bool,
    pose_camera_indices: Sequence[int],
) -> tuple[Array, Array]:
    """Convert the solver vector back into points and camera poses."""
    point_count = len(initial_points)
    points = values[: point_count * 3].reshape((-1, 3))
    poses = initial_poses.copy()
    if optimize_poses:
        offset = point_count * 3
        for camera_index in pose_camera_indices:
            correction = values[offset : offset + 6]
            poses[camera_index] = _apply_pose_correction(
                initial_poses[camera_index], correction
            )
            offset += 6
    return points, poses


def bundle_adjust(
    points_3d: Array,
    observations: Array,
    camera_poses: Array,
    camera_matrix: Array,
    *,
    optimize_poses: bool = False,
    pose_prior_sigma: tuple[float, float] | None = (0.01, 0.002),
    max_nfev: int = 100,
    loss: str = "soft_l1",
) -> BundleAdjustmentResult:
    """Minimize multi-view reprojection error.

    Args:
        points_3d: Initial Baxter-base points, shape ``(P, 3)``.
        observations: Rows ``(point_index, camera_index, u, v)``.
        camera_poses: Camera-to-Baxter transforms, shape ``(C, 4, 4)``.
        camera_matrix: Fixed intrinsic matrix ``K``.
        optimize_poses: Also refine cameras 1..C-1. Camera 0 is anchored.
        pose_prior_sigma: ``(rotation_radians, translation_meters)`` for pose
            corrections. Set to ``None`` only when no pose prior is desired.
        max_nfev: Maximum nonlinear solver evaluations.
        loss: SciPy robust loss; ``"linear"`` gives ordinary least squares.

    Returns:
        A :class:`BundleAdjustmentResult` containing refined points, poses, and
        per-observation reprojection errors.
    """
    points, observations, poses, camera_matrix = _validate_inputs(
        points_3d, observations, camera_poses, camera_matrix
    )
    if max_nfev < 1:
        raise ValueError("max_nfev must be positive.")
    if optimize_poses and len(poses) < 2:
        raise ValueError("Pose optimization needs at least two cameras.")
    if optimize_poses and pose_prior_sigma is not None:
        rotation_sigma, translation_sigma = pose_prior_sigma
        if rotation_sigma <= 0 or translation_sigma <= 0:
            raise ValueError("Pose-prior sigmas must be positive.")

    # Anchor camera 0 to remove the global pose gauge freedom.
    pose_camera_indices = tuple(range(1, len(poses))) if optimize_poses else ()
    initial_values = points.ravel()
    if optimize_poses:
        initial_values = np.concatenate(
            (initial_values, np.zeros(6 * len(pose_camera_indices)))
        )

    observed_pixels = observations[:, 2:4]

    def residuals(values: Array) -> Array:
        current_points, current_poses = _unpack(
            values, points, poses, optimize_poses, pose_camera_indices
        )
        projected, depths = _project(
            current_points, observations, current_poses, camera_matrix
        )
        residual = (projected - observed_pixels).ravel()
        if optimize_poses and pose_prior_sigma is not None:
            rotation_sigma, translation_sigma = pose_prior_sigma
            pose_corrections = values[len(points) * 3 :].reshape((-1, 6))
            priors = pose_corrections.copy()
            priors[:, :3] /= rotation_sigma
            priors[:, 3:] /= translation_sigma
            residual = np.concatenate((residual, priors.ravel()))
        # Keep invalid points from silently producing a successful fit.
        if not np.isfinite(depths).all() or not np.isfinite(residual).all():
            return np.full_like(residual, 1e6)
        return residual

    initial_residuals = residuals(initial_values)
    result = least_squares(
        residuals,
        initial_values,
        loss=loss,
        max_nfev=max_nfev,
    )
    refined_points, refined_poses = _unpack(
        result.x, points, poses, optimize_poses, pose_camera_indices
    )
    projected, depths = _project(
        refined_points, observations, refined_poses, camera_matrix
    )
    errors = np.linalg.norm(projected - observed_pixels, axis=1)
    if not np.isfinite(depths).all():
        raise RuntimeError("Bundle adjustment produced invalid camera depths.")

    return BundleAdjustmentResult(
        points_3d=refined_points,
        camera_poses=refined_poses,
        initial_cost=0.5 * float(np.dot(initial_residuals, initial_residuals)),
        final_cost=float(result.cost),
        success=bool(result.success),
        message=str(result.message),
        nfev=int(result.nfev),
        reprojection_errors_px=errors,
    )
