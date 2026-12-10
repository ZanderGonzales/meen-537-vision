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
    """Store optimized reconstruction values and solver diagnostics.

    Attributes
    ----------
    points_3d : numpy.ndarray
        Refined landmark coordinates in the Baxter base frame, with shape
        ``(point_count, 3)`` and distances in meters.
    camera_poses : numpy.ndarray
        Refined camera-to-base homogeneous transforms with shape
        ``(camera_count, 4, 4)``.
    initial_cost, final_cost : float
        Half the squared residual cost before and after optimization. Pose
        prior residuals are included when pose optimization is enabled.
    success : bool
        Whether SciPy reported a successful termination.
    message : str
        Human-readable termination message returned by SciPy.
    nfev : int
        Number of objective evaluations performed by the solver.
    reprojection_errors_px : numpy.ndarray
        Euclidean pixel error for each observation, with shape
        ``(observation_count,)``.
    """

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
    """Bundle-adjustment output together with its feature observations.

    Attributes
    ----------
    optimization : BundleAdjustmentResult
        Refined points, poses, costs, and reprojection diagnostics.
    observations : numpy.ndarray
        Observation rows ``(point_index, camera_index, u, v)`` used by the
        optimizer, with pixel coordinates in the original image frames.
    track_count : int
        Number of triangulated feature tracks retained for optimization.
    feature_count : int
        Total number of SIFT keypoints detected across all input images.
    """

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
    """Validate optimizer inputs and convert them to finite float arrays.

    Parameters
    ----------
    points_3d : array_like, shape (P, 3)
        Initial landmark coordinates in the Baxter base frame.
    observations : array_like, shape (O, 4)
        Rows containing a point index, camera index, and observed ``(u, v)``
        pixel coordinates.
    camera_poses : array_like, shape (C, 4, 4)
        Camera-to-base homogeneous transforms.
    camera_matrix : array_like, shape (3, 3)
        Fixed camera intrinsic matrix.

    Returns
    -------
    tuple of numpy.ndarray
        The four inputs converted to ``float64`` arrays.

    Raises
    ------
    ValueError
        If an array has the wrong shape, contains non-finite values, is empty,
        or contains non-integral or out-of-range indices.
    """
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
        np.concatenate(
            (
                points_3d.ravel(),
                observations.ravel(),
                camera_poses.ravel(),
                camera_matrix.ravel(),
            )
        )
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
    """Left-multiply a camera-to-base pose by an SE(3) correction.

    Parameters
    ----------
    pose : numpy.ndarray, shape (4, 4)
        Camera-to-base homogeneous transform.
    correction : numpy.ndarray, shape (6,)
        Rodrigues rotation vector in radians followed by a translation in
        meters, both expressed in the base frame.

    Returns
    -------
    numpy.ndarray
        Corrected homogeneous transform with shape ``(4, 4)``.
    """
    rotation, _ = cv.Rodrigues(correction[:3])
    corrected = np.eye(4, dtype=np.float64)
    corrected[:3, :3] = rotation
    corrected[:3, 3] = correction[3:]
    return corrected @ pose


def _triangulate_track(
    observations: Sequence[tuple[int, Array]], projections: Sequence[Array]
) -> Array | None:
    """Triangulate one feature track with a linear multi-view DLT solve.

    Parameters
    ----------
    observations : sequence of tuple
        ``(camera_index, pixel)`` pairs, where each pixel is a two-element
        array containing ``(u, v)`` coordinates.
    projections : sequence of numpy.ndarray
        Camera projection matrices ``K @ [R | t]`` indexed by camera.

    Returns
    -------
    numpy.ndarray or None
        The Euclidean 3-D point in the base frame, or ``None`` when the
        homogeneous solution is at infinity or non-finite.
    """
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
    """Merge verified pair matches into conflict-free multi-view tracks.

    Parameters
    ----------
    camera_count : int
        Number of images represented by the feature nodes.
    feature_count : int
        Number of feature slots allocated per image.
    pair_matches : sequence of tuple
        Tuples ``(first_camera, second_camera, matches)`` whose match pairs
        contain feature indices in the two corresponding images.

    Returns
    -------
    list of list of tuple
        Tracks represented as ``(camera_index, feature_index)`` pairs. A
        component is omitted when it contains more than one feature from the
        same camera or appears in fewer than two cameras.
    """
    nodes = [
        (camera_index, feature_index)
        for camera_index in range(camera_count)
        for feature_index in range(feature_count)
    ]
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
        if (
            all(len(features) == 1 for features in by_camera.values())
            and len(by_camera) >= 2
        ):
            tracks.append(
                [(camera, features[0]) for camera, features in by_camera.items()]
            )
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

    Parameters
    ----------
    images : sequence of numpy.ndarray
        BGR images with matching dimensions. SIFT features are detected in
        grayscale versions of these images.
    masks : sequence of numpy.ndarray
        Single-channel masks selecting pixels eligible for feature detection.
    camera_poses : array_like, shape (C, 4, 4)
        Camera-to-base homogeneous transforms.
    camera_matrix : array_like, shape (3, 3)
        Shared camera intrinsic matrix.
    pair_indices : sequence of tuple of int
        Image-index pairs to match, such as ``[(0, 1), (1, 2)]``.
    optimize_poses : bool, default=True
        Whether to refine camera poses in addition to 3-D points.
    pose_prior_sigma : tuple of float or None, default=(0.01, 0.002)
        Rotation and translation standard deviations for pose priors.
    max_points : int or None, default=500
        Maximum number of tracks retained after matching. ``None`` keeps all.
    max_nfev : int, default=100
        Maximum nonlinear least-squares evaluations.

    Returns
    -------
    MultiViewResult
        Triangulated observations and the refined points and poses.

    Raises
    ------
    ValueError
        If the image, mask, or pose counts are inconsistent, or a parameter
        is invalid.
    RuntimeError
        If matching, tracking, or front-facing triangulation produces no
        usable observations.

    Notes
    -----
    Input poses use the camera-to-base convention. Returned poses can be
    passed directly to the dense stereo pipeline.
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
        verified_pairs.append(
            (
                first_camera,
                second_camera,
                [
                    (m.queryIdx, m.trainIdx)
                    for m, keep in zip(matches, inliers.ravel())
                    if keep
                ],
            )
        )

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
    """Project each observed base-frame point into its camera image.

    Parameters
    ----------
    points_3d : numpy.ndarray, shape (P, 3)
        Landmark coordinates in the base frame.
    observations : numpy.ndarray, shape (O, 4)
        Rows ``(point_index, camera_index, u, v)`` identifying the point and
        camera for each observation.
    camera_poses : numpy.ndarray, shape (C, 4, 4)
        Camera-to-base homogeneous transforms.
    camera_matrix : numpy.ndarray, shape (3, 3)
        Camera intrinsic matrix.

    Returns
    -------
    projected : numpy.ndarray, shape (O, 2)
        Projected pixel coordinates.
    depths : numpy.ndarray, shape (O,)
        Optical-axis depths before perspective division.
    """
    point_indices = observations[:, 0].astype(np.int64)
    camera_indices = observations[:, 1].astype(np.int64)
    base_points = points_3d[point_indices]
    camera_points = np.empty_like(base_points)

    for camera_index in np.unique(camera_indices):
        selected = camera_indices == camera_index
        pose = camera_poses[camera_index]
        camera_points[selected] = (base_points[selected] - pose[:3, 3]) @ pose[:3, :3]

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
    """Decode a nonlinear solver vector into points and camera poses.

    Parameters
    ----------
    values : numpy.ndarray
        Flattened point coordinates followed, when enabled, by six-parameter
        corrections for each optimized camera.
    initial_points : numpy.ndarray
        Point array defining the leading segment length.
    initial_poses : numpy.ndarray
        Unmodified camera poses used as the correction base.
    optimize_poses : bool
        Whether pose corrections are present in ``values``.
    pose_camera_indices : sequence of int
        Camera indices corresponding to the correction blocks.

    Returns
    -------
    points, poses : tuple of numpy.ndarray
        Decoded points and camera-to-base poses.
    """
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
    """Minimize multi-view reprojection error with optional pose refinement.

    Parameters
    ----------
    points_3d : array_like, shape (P, 3)
        Initial landmark coordinates in the Baxter base frame.
    observations : array_like, shape (O, 4)
        Rows ``(point_index, camera_index, u, v)``.
    camera_poses : array_like, shape (C, 4, 4)
        Camera-to-Baxter homogeneous transforms.
    camera_matrix : array_like, shape (3, 3)
        Fixed intrinsic matrix ``K``.
    optimize_poses : bool, default=False
        Refine cameras 1 through ``C - 1`` while anchoring camera 0.
    pose_prior_sigma : tuple of float or None, default=(0.01, 0.002)
        Rotation standard deviation in radians and translation standard
        deviation in meters for pose corrections. ``None`` disables priors.
    max_nfev : int, default=100
        Maximum nonlinear solver evaluations.
    loss : str, default="soft_l1"
        Loss function passed to :func:`scipy.optimize.least_squares`.
        ``"linear"`` produces ordinary least squares.

    Returns
    -------
    BundleAdjustmentResult
        Refined points and poses, solver status, costs, and pixel errors.

    Raises
    ------
    ValueError
        If an input is malformed or an optimization parameter is invalid.
    RuntimeError
        If the optimized points produce non-finite camera depths.

    Notes
    -----
    The residual vector contains two pixel residuals per observation and,
    when requested, normalized pose-prior residuals.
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
