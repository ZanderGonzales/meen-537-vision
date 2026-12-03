# Baxter Multi-View 3D Reconstruction Plan

## 1. Prepare the capture system

- Confirm the Baxter camera, ROS workspace, Docker environment, and network
  connection work reliably.
- Verify the right-arm camera topic and record the camera resolution and
  intrinsic calibration parameters.
- Measure or obtain the fixed transform between Baxter's right-arm
  end-effector frame and the camera frame.

## 2. Calibrate the camera with a checkerboard

- Print a flat checkerboard with a known number of inner corners and measure
  the square width accurately.
- Capture 15–30 sharp images of the checkerboard at the same resolution and
  camera settings used for reconstruction.
- Vary the board's distance, tilt, position in the image, and rotation so
  corners cover the center, edges, and image corners.
- Detect the checkerboard corners and associate them with their known
  coordinates on the board.
- Estimate the camera matrix and radial/tangential distortion coefficients
  with OpenCV calibration routines.
- Reject unusable images and repeat calibration if the reprojection error is
  high. Save the calibration parameters and image resolution with the
  dataset.
- Undistort all reconstruction images using the saved parameters and verify
  the correction visually near the image edges.

## 3. Reconstruction data products and Python object types

The reconstruction pipeline should pass the following types of objects
between stages. Shapes are shown for an image with height `H`, width `W`, and
`N` detected features or matches.

| Stage | Inputs | Outputs |
| --- | --- | --- |
| Load images | Image file paths (`str` or `pathlib.Path`) | Image arrays (`numpy.ndarray`, usually `(H, W, 3)`) |
| Convert to grayscale | Color image (`numpy.ndarray`) | Grayscale image (`numpy.ndarray`, `(H, W)`, usually `uint8`) |
| Undistort | Image array, camera matrix `K` (`numpy.ndarray`, `(3, 3)`), distortion coefficients (`numpy.ndarray`) | Undistorted image (`numpy.ndarray`) |
| SIFT detection | Grayscale image (`numpy.ndarray`) | Keypoints (`list[cv2.KeyPoint]`) |
| SIFT description | Grayscale image and keypoints | Descriptor matrix (`numpy.ndarray`, `(N, 128)`, usually `float32`) |
| Descriptor matching | Left and right descriptor matrices | Candidate matches (`list[list[cv2.DMatch]]` or `list[cv2.DMatch]`) |
| Ratio test | Candidate `cv2.DMatch` objects | Filtered matches (`list[cv2.DMatch]`) and matched pixel coordinates (`numpy.ndarray`, `(M, 2)`) |
| RANSAC | Matched left/right coordinates (`numpy.ndarray`, `(M, 2)`) | Geometry matrix such as `F` (`numpy.ndarray`, `(3, 3)`) and inlier mask (`numpy.ndarray`, `(M, 1)`) |
| Camera pose | Calibration and verified matches | Rotation `R` (`numpy.ndarray`, `(3, 3)`) and translation `t` (`numpy.ndarray`, `(3, 1)`) |
| Projection matrices | Intrinsics, `R`, and `t` | Left/right projection matrices (`numpy.ndarray`, `(3, 4)`) |
| Sparse triangulation | Matched coordinates and projection matrices | Sparse homogeneous points (`numpy.ndarray`, `(4, M)`) converted to Cartesian points (`numpy.ndarray`, `(M, 3)`) |
| Stereo rectification | Intrinsics, distortion, `R`, `t`, and image size | Rectified images (`numpy.ndarray`), remap arrays (`numpy.ndarray`), and reprojection matrix `Q` (`numpy.ndarray`, `(4, 4)`) |
| Dense stereo | Rectified left/right images (`numpy.ndarray`) | Disparity image (`numpy.ndarray`, `(H, W)`, usually `float32` after scaling) |
| 3D reprojection | Disparity image and `Q` | Dense 3D array (`numpy.ndarray`, `(H, W, 3)`) |
| Filtering and export | Dense 3D array and validity mask (`numpy.ndarray`) | Point cloud (`numpy.ndarray`, `(P, 3)`) and optionally a mesh or point-cloud file |

The main hybrid approach is therefore: SIFT produces keypoints, descriptors,
and sparse matches; RANSAC selects geometrically consistent matches; dense
stereo produces the disparity image used for the final surface point cloud.

## 4. Characterize the camera

- Capture test images under the expected lighting and working-distance
  conditions.
- Check image quality, field of view, focus, exposure, and lens distortion.
- Apply distortion correction if the calibration data supports it.

## 5. Collect synchronized image and pose data

- Move the camera to several safe, distinct viewpoints around the subject.
- For each viewpoint, save the image, timestamp, joint state, and
  end-effector pose.
- Keep the subject and lighting fixed, and verify that every image has a
  corresponding valid pose.

## 6. Establish sparse correspondences and verify geometry

- Preprocess the undistorted images consistently.
- Use SIFT to detect repeatable keypoints and compute descriptors between
  image pairs.
- Match descriptors with a ratio test, then use RANSAC with the calibrated
  camera geometry to reject incorrect correspondences.
- Convert Baxter poses and camera calibration into camera projection matrices
  and verify the relative pose using the surviving matches.
- Triangulate the verified SIFT matches to obtain sparse 3D points.
- Evaluate reprojection error and remove points with poor geometric
  consistency. Use this sparse reconstruction as a geometry and quality
  check, not as the final representation of the object's complete surface.

## 7. Estimate dense surface shape

- Rectify each image pair using the camera calibration and relative pose so
  corresponding pixels lie on the same scanline.
- Compute a dense disparity map, initially using a tuned method such as
  OpenCV StereoSGBM.
- Use the SIFT correspondences and triangulated points to validate the dense
  disparity results and identify regions with correspondence failures.
- Filter invalid disparities, occlusion boundaries, speckle noise, and points
  with large reprojection or left-right consistency errors.
- Reproject the filtered disparity map into 3D using the stereo reprojection
  matrix and combine the pairwise point clouds in the Baxter/world frame.
- If the object is textureless or reflective, add projected texture or use
  additional viewpoints before relying on dense stereo.

## 8. Validate and visualize

- Compare the reconstruction against known dimensions or measured reference
  points.
- Compare sparse SIFT triangulation against dense depth at corresponding
  locations.
- Render the resulting dense point cloud or mesh, along with the sparse SIFT
  points for diagnostics.
- Document limitations caused by calibration, occlusion, image quality, and
  viewpoint selection.

## 9. Stretch goals

- Support more than two images and refine the camera poses and 3D points
  jointly.
- Improve the reconstruction with denser matching, additional viewpoints, or
  lens-distortion refinement.
