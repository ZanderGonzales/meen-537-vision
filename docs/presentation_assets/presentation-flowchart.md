# Image-to-3D Pipeline

```mermaid
flowchart TB
    subgraph row1[" "]
        direction LR
        A["Capture images & poses<br/><code>image.png</code>: BGR ndarray<br/><code>poses.csv</code>: pose rows"]
        B["Calibrate camera<br/>Checkerboard images<br/><code>camera_matrix</code> + distortion: ndarrays"]
        C["Undistort & grayscale<br/><code>cv.undistort</code> → BGR ndarray<br/><code>cv.cvtColor</code> → grayscale ndarray"]
        D["SIFT features<br/><code>KeyPoint</code> list + descriptor ndarray"]
        A --> B --> C --> D
    end

    subgraph row2[" "]
        direction LR
        E["Match keypoints<br/><code>DMatch</code> list + pixel-coordinate ndarrays"]
        F["RANSAC<br/>Inlier mask + filtered matches"]
        G["Triangulate 3D points<br/>Filtered XYZ ndarray → <code>points.ply</code>"]
        E --> F --> G
    end

    row1 --> row2
```

*Calibration uses a separate set of checkerboard images; its parameters are
applied to the captured object images. The camera matrix and recorded poses
are used together to triangulate points.*
