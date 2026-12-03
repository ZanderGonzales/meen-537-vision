# Class Presentation Outline: Baxter Multi-View 3D Reconstruction

**Target length:** 6 minutes (within the 4–7 minute limit)  
**Audience:** Students with little computer-vision background  
**Main message:** We have built the image-capture and camera-calibration stages; the early results support moving on to 3D reconstruction, which is still future work.

## 1. Reconstructing an Object from Multiple Views

**Time:** 0:30

- **Say:** “We want to use images taken from different camera positions to recover an object's shape in 3D. Before comparing images, we need to know how the camera sees the world.”
- Briefly explain the deliverable: a recognizable 3D representation of an object from multiple views.
- **Figure:** A simple three-step diagram: *take images from different viewpoints → find the same visual points → estimate their 3D positions*.

## 2. Capture Each View with Its Camera Pose

**Time:** 0:50

- **Method:** Baxter's right-hand camera captures an image at each manually selected, stationary arm pose. The capture script saves each image with its timestamp and the arm end-effector position and orientation.
- Explain “pose” in everyday terms: where the camera is and which way it is pointing.
- The current data include five skull views and four tape views, each with corresponding pose records.
- **Figure:** Show two or three captured views of the same object. Add small arrows or labels to indicate that the camera moved between views.

## 3. Calibrate the Camera with a Checkerboard

**Time:** 1:15

- **Why:** A real lens bends straight lines slightly, especially near image edges. Calibration estimates the camera's viewing geometry and this lens distortion.
- **Method:** Photograph a checkerboard from different positions and angles; the known grid gives the program reference points. OpenCV finds the 9-by-6 inner corners, refines their pixel locations, and estimates the camera parameters.
- **Result:** Of 23 checkerboard images, 22 had detectable corners and were used. At 1280 × 800 resolution, the saved calibration has a **0.915-pixel RMS reprojection error**.
- Explain the number simply: it summarizes how closely the calibrated model predicts the observed checkerboard-corner locations. It is a calibration fit measure, not a measure of final 3D accuracy.
- **Figure:** Use a checkerboard image with detected corners overlaid, plus a small “before / after” crop near the image edge. Put the 22/23 and RMS result beside it.

## 4. Correct Lens Distortion Before Comparing Images

**Time:** 0:50

- **Method:** Apply the saved calibration to remap each pixel, producing an undistorted image while retaining the original frame size by default.
- **Result:** Undistorted chessboard, skull, and tape image sets are present.
- **Figure:** Place one distorted image next to its undistorted version. Use a straight edge or checkerboard border near the edge to make the correction visible; keep the two images at the same scale.

## 5. Calibration Is Complete; 3D Reconstruction Is Next

**Time:** 1:10

- The capture workflow produces images and pose records; the calibration workflow estimates camera parameters; and those parameters are used to undistort the images.
- The calibration used most of the checkerboard set and achieved a subpixel RMS fit. This is a useful prerequisite, but does **not** by itself show that the object's 3D shape has been recovered.
- **Be transparent:** The current code does not yet implement feature matching, triangulation, or a reconstructed point cloud/mesh. Present 3D reconstruction as the next milestone, not as a completed result.
- **Figure:** A compact pipeline graphic with completed stages highlighted (*capture → calibrate → undistort*) and the remaining stages marked “next” (*match → triangulate → validate 3D*). Optionally add a bar chart of collected image counts (checkerboard 23, skull 5, tape 4).

## 6. Match Shared Features to Estimate 3D Points

**Time:** 1:00

- **Explain simply:** Find distinctive image details that appear in two views. Filter out pairs that do not agree with the camera geometry. With the camera positions known, the two viewing directions point toward an estimated 3D location.
- Planned methods from the project plan: SIFT for visual features, RANSAC to reject mismatched points, and triangulation to estimate sparse 3D points.
- Compare predicted image points with their observed positions (reprojection error) to check the geometry. Dense stereo and a fuller point cloud are later steps.
- **Figure:** Use a simple two-camera ray sketch: two viewing lines meet at a point on the object. Avoid equations or unexplained algorithm names on the slide.

## 7. What We Have Achieved—and What's Next

**Time:** 0:25

- **Say:** “We have established the capture, calibration, and undistortion pipeline, and measured the calibration fit. The next step is to match points across views and test whether the known poses produce a reliable 3D reconstruction.”
- End with the distorted/undistorted comparison or the completed-versus-next pipeline diagram.

## Speaker Notes (Not a Slide)

- Keep the story focused on the sequence of practical problems and what each method contributes; define “calibration,” “pose,” and “triangulation” briefly rather than teaching the equations.
- Use the actual image sets in `data/chessboards_distorted/`, `data/chessboards_undistorted/`, `data/skull_distorted/`, and `data/tape_distorted/` for figures.
- The saved calibration reports an overall RMS value. Do not present a per-image error plot unless those per-image errors are computed separately.
- If short on time, combine slides 3 and 4; preserve the distinction between measured calibration results and planned 3D reconstruction.
