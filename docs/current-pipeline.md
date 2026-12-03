# Current Image-to-3D Pipeline

The proposed list is a good high-level summary, with two clarifications:

- The undistortion script writes color images. The 3D script converts those
  images to grayscale immediately before SIFT.
- The current 3D workflow also makes object masks, uses Baxter poses and a
  fixed end-effector-to-camera transform to compute camera projection
  matrices, and filters the triangulated points before saving them.

The calibration and capture stages are prerequisites to the two-image
reconstruction script; calibration is performed separately, not recalculated
each time the reconstruction script runs.

```mermaid
flowchart TD
    subgraph Capture["1. Capture images and poses"]
        A["Baxter right-hand camera<br/>ROS sensor_msgs.msg.Image"]
        B["cv_bridge.imgmsg_to_cv2(..., bgr8)<br/>OpenCV BGR image: numpy.ndarray"]
        C["cv2.imwrite(...)<br/>image_####.png"]
        D["baxter_interface.Limb('right').endpoint_pose()<br/>position + quaternion"]
        E["csv.DictWriter.writerow(...)<br/>poses.csv row: dict of strings"]
        A --> B --> C
        A --> D --> E
    end

    subgraph Calibration["2. Calibrate with checkerboards"]
        F["cv.imread(checkerboard)<br/>BGR numpy.ndarray"]
        G["cv.cvtColor(..., cv.COLOR_BGR2GRAY)<br/>grayscale numpy.ndarray"]
        H["cv.findChessboardCorners + cv.cornerSubPix<br/>image_points: list of numpy.ndarray"]
        I["Known grid coordinates<br/>object_points: list of numpy.ndarray"]
        J["cv.calibrateCamera(...)<br/>rms: float; camera_matrix: ndarray;<br/>distortion_coefficients: ndarray"]
        K["np.savez(...)<br/>camera_calibration.npz"]
        F --> G --> H --> J --> K
        I --> J
    end

    subgraph Undistort["3. Undistort captured object images"]
        L["cv.imread(image)<br/>BGR numpy.ndarray"]
        M["np.load(calibration.npz)<br/>camera_matrix + distortion_coefficients: ndarrays"]
        N["cv.undistort(...)<br/>undistorted BGR numpy.ndarray"]
        O["cv.imwrite(...)<br/>undistorted PNG"]
        L --> N --> O
        M --> N
    end

    subgraph Reconstruction["4. Match two selected views and estimate 3D points"]
        P["Read two original undistorted photos<br/>cv.imread -> BGR numpy.ndarray"]
        Q["Read same-size white-background cutouts<br/>cv.imread -> BGR numpy.ndarray"]
        R["skull_mask(): np.where(...) + cv.grabCut(...)<br/>uint8 mask numpy.ndarray per view"]
        S["cv.cvtColor(photo, cv.COLOR_BGR2GRAY)<br/>grayscale numpy.ndarray per view"]
        T["cv.SIFT_create().detectAndCompute(gray, mask)<br/>list[cv2.KeyPoint] + descriptor ndarray"]
        U["cv.BFMatcher(cv.NORM_L2, crossCheck=True).match(...)<br/>list[cv2.DMatch]"]
        V["Get matched pixel coordinates<br/>points1, points2: N x 2 numpy.ndarray"]
        W["poses.csv rows + quaternion + T_ENDPOINT_CAMERA<br/>camera_poses: 4 x 4 ndarrays"]
        X["camera_matrix @ inverse(camera_pose)<br/>projection matrices: 3 x 4 ndarrays"]
        Y["cv.findFundamentalMat(..., cv.FM_RANSAC, ...)<br/>fundamental matrix + inlier mask: ndarrays"]
        Z["Keep RANSAC inliers<br/>filtered matches and pixel-coordinate ndarrays"]
        AA["cv.triangulatePoints(projection1, projection2, ...)<br/>homogeneous 4 x N ndarray"]
        AB["Convert to XYZ and filter finite points,<br/>positive depth, reprojection error, ray angle<br/>points_3d: N x 3 ndarray + boolean valid mask"]
        AC["Add RGB colors from first photo<br/>cloud: N x 6 ndarray (XYZ + RGB)"]
        AD["np.savetxt(..., points.ply)<br/>ASCII PLY point cloud in Baxter base frame"]
        AE["cv.imwrite diagnostic images<br/>matches_ransac.png + keypoint and mask PNGs"]

        P --> R
        Q --> R
        P --> S --> T --> U --> V
        R --> T
        W --> X
        M -. calibration camera matrix .-> X
        V --> Y
        X --> Y
        Y --> Z --> AA --> AB --> AC --> AD
        Z --> AE
        T --> AE
        R --> AE
        P --> AC
    end

    C --> L
    E --> W
    O --> P
    K --> M
```

## Code and implementation notes

- Capture: `scripts/robot/capture_right_camera.py`
- Calibration: `scripts/local/calibrate_camera.py`
- Undistortion: `scripts/local/undistort_chessboards.py`
- Two-view matching and triangulation: `scripts/local/find_3d_points.py`
- The reconstruction script currently selects two skull views and saves
  versioned output folders under `output/skull_3d/`.
- SIFT keypoints are restricted to masks seeded from prepared cutout images.
  Matches are mutual-best matches (`crossCheck=True`), then filtered with
  fundamental-matrix RANSAC.
- Triangulation uses the saved camera intrinsics and reconstructed camera
  poses. Resulting points are filtered using positive depth, reprojection
  error, and viewing-ray angle before export.
- This is a sparse point-cloud pipeline; it does not yet implement dense
  stereo or mesh reconstruction.
