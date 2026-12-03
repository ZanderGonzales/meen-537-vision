"""Match two skull images and save 3D points in Baxter's base frame (meters).

Run from any directory: python scripts/local/find_3d_points.py
Images must be undistorted with the original matrix: no --optimal-projection.
The supplied tip-to-camera transform is assumed to use the optical camera frame.
"""

import csv
from pathlib import Path

import cv2 as cv
import numpy as np


#%%------------------------------Settings------------------------------#

ROOT = Path(__file__).resolve().parents[2]
IMAGE_NAMES = ('image_0001.png', 'image_0002.png')
IMAGE_DIR = ROOT / 'data/skull_undistorted'
POSE_FILE = ROOT / 'data/skull_distorted/poses.csv'
CALIBRATION_FILE = ROOT / 'data/camera_calibration.npz'
OUTPUT_DIR = ROOT / 'output/skull_3d'
RATIO = 0.75
MAX_ERROR_PX = 3.0
MIN_ANGLE_DEG = 1.0

# Maps optical camera coordinates into endpoint coordinates; distances are meters.
T_ENDPOINT_CAMERA = np.array([
    [0, 1, 0, 0.038250],
    [-1, 0, 0, 0.012000],
    [0, 0, 1, -0.142345],
    [0, 0, 0, 1.000000],
])


#%%---------------------------Camera geometry--------------------------#

def camera_pose(row):
    """Convert a CSV endpoint pose into the camera pose in Baxter's base frame."""
    quaternion = np.array([float(row[key]) for key in ('qx', 'qy', 'qz', 'qw')])
    x, y, z, w = quaternion / np.linalg.norm(quaternion)
    rotation = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])
    endpoint = np.eye(4)
    endpoint[:3, :3] = rotation
    endpoint[:3, 3] = [float(row[key]) for key in ('x_m', 'y_m', 'z_m')]
    return endpoint @ T_ENDPOINT_CAMERA


def main():
    #%%------------------------Load images and poses------------------------#
    with np.load(CALIBRATION_FILE) as calibration:
        camera_matrix = calibration['camera_matrix']
        image_size = tuple(calibration['image_size'])

    with POSE_FILE.open(newline='') as file:
        poses = {row['image_file']: row for row in csv.DictReader(file)}
    images = [cv.imread(str(IMAGE_DIR / name)) for name in IMAGE_NAMES]

    if any(image is None for image in images):
        raise FileNotFoundError(f'Could not read both images in {IMAGE_DIR}.')
    if any(image.shape[1::-1] != image_size for image in images):
        raise ValueError('Image dimensions must match the calibration; do not crop or resize.')
    
    camera_poses = [camera_pose(poses[name]) for name in IMAGE_NAMES]
    # Projection needs base-to-camera coordinates, the inverse of each camera pose.
    projections = [camera_matrix @ np.linalg.inv(pose)[:3] for pose in camera_poses]
    baseline = np.linalg.norm(camera_poses[0][:3, 3] - camera_poses[1][:3, 3])
    if baseline < 1e-6:
        raise ValueError('Choose two different camera positions for triangulation.')

    #%%---------------------Find and match SIFT features---------------------#
    sift = cv.SIFT_create()
    features = [sift.detectAndCompute(cv.cvtColor(image, cv.COLOR_BGR2GRAY), None)
                for image in images]
    (keypoints1, descriptors1), (keypoints2, descriptors2) = features

    if any(descriptors is None or len(descriptors) < 2
           for descriptors in (descriptors1, descriptors2)):
        raise ValueError('Not enough distinctive features in these images.')
    
    candidates = cv.BFMatcher(cv.NORM_L2).knnMatch(descriptors1, descriptors2, k=2)

    # Keep matches whose best candidate is clearly better than the second best.
    matches = [pair[0] for pair in candidates
               if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance]
    
    if len(matches) < 8:
        raise ValueError(f'Only {len(matches)} matches; at least 8 are needed for RANSAC.')
    
    points1 = np.float64([keypoints1[match.queryIdx].pt for match in matches])
    points2 = np.float64([keypoints2[match.trainIdx].pt for match in matches])

    #%%--------------------Reject inconsistent matches----------------------#
    cv.setRNGSeed(0)
    fundamental, inliers = cv.findFundamentalMat(points1, points2, cv.FM_RANSAC, 2.0, 0.99)

    if fundamental is None or inliers is None:
        raise RuntimeError('RANSAC could not find consistent matches.')
    
    inliers = inliers.ravel().astype(bool)
    points1, points2 = points1[inliers], points2[inliers]
    matches = [match for match, keep in zip(matches, inliers) if keep]

    if len(matches) < 2:
        raise RuntimeError('Too few matches survived RANSAC.')

    #%%----------------------Triangulate and check points--------------------#
    points_4d = cv.triangulatePoints(projections[0], projections[1], points1.T, points2.T)

    with np.errstate(divide='ignore', invalid='ignore'):
        points_3d = (points_4d[:3] / points_4d[3]).T
        valid = np.isfinite(points_3d).all(axis=1)
        for projection, observed in zip(projections, (points1, points2)):
            projected = points_3d @ projection[:, :3].T + projection[:, 3]
            error = np.linalg.norm(projected[:, :2] / projected[:, 2:] - observed, axis=1)
            valid &= (projected[:, 2] > 0) & (error < MAX_ERROR_PX)

        # Nearly parallel viewing rays give unreliable depth estimates.
        rays = [points_3d - pose[:3, 3] for pose in camera_poses]
        cosine = np.sum(rays[0] * rays[1], axis=1) / (
            np.linalg.norm(rays[0], axis=1) * np.linalg.norm(rays[1], axis=1))
        valid &= np.degrees(np.arccos(np.clip(cosine, -1, 1))) > MIN_ANGLE_DEG

    #%%------------------------Save diagnostic and point cloud---------------#
    # Strip leading zeros from the image numbers, for example images_3_4.
    image_numbers = '_'.join(str(int(Path(name).stem.split('_')[-1])) for name in IMAGE_NAMES)
    output_dir = OUTPUT_DIR / f'images_{image_numbers}'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    preview = cv.drawMatches(images[0], keypoints1, images[1], keypoints2, matches,
                             None, flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    if not cv.imwrite(str(output_dir / 'matches_ransac.png'), preview):
        raise OSError('Could not save the match visualization.')
    print(f'Ratio test: {inliers.size}; RANSAC: {len(matches)}; valid 3D points: {valid.sum()}')
    if not valid.any():
        raise RuntimeError('No valid 3D points. Check camera transforms and image calibration.')
    pixels = np.rint(points1[valid]).astype(int)
    colors = images[0][pixels[:, 1], pixels[:, 0], ::-1]  # BGR to RGB.
    cloud = np.column_stack((points_3d[valid], colors))
    header = (f'ply\nformat ascii 1.0\ncomment Baxter base frame; meters\nelement vertex {len(cloud)}\n'
              'property float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header')
    np.savetxt(output_dir / 'points.ply', cloud, fmt=['%.6f']*3 + ['%d']*3,
               header=header, comments='')
    print(f'Saved points.ply and matches_ransac.png in {output_dir}')
    print('Matches include the background; this is a sparse scene cloud, not a segmented skull.')


if __name__ == '__main__':
    main()
