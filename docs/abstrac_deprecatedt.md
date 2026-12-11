### Introduction
The scope of this project was to try and use the camera on Baxter, including taking the position of the camera at each photo, and use those photos and poses to create a 3d reconstruction of an object. We did this using multiple methods, trying to see which one works better. We primarily used tools in the Python library OpenCV to do this. Through the project we found that, things such as the resolution of the cameras, how many photos were taken, and especially what object you used were limiting factors in the quality of 3d object you could create.

### General Camera Preparation

### Finding Key Points and Making Sparse Clouds
The key idea of our first process of finding 3d points using OpenCV was to make a sparse point cloud, which involved finding points only at key features and mapping those in 3d. We first used an algorithm called SIFT, which would identify keypoints on an image. We then compared the keypoints on two images to see which ones matched, followed by running it through a more conservative algorithm called RANSAC, which would see if the matched points geometrically made sense after referencing them with the relative camera pose used to take the two photos.  
![alt text](image-6.png)
*Figure 1. Image pair with matches that passed RANSAC connected by lines  

Finally each succesfully passed point was checked using reprojection, which would project the theoretical 3d point back into the photo to see if it landed where the original feature had been drawn from. After making a script that ran this script on successive pairs of photos and saving each set of 3d points, we were able to make a sparse cloud. WHile this successful, it wasn't easily recognizable, so we continued to find other processes. 

### Stereo Rectification and Making Dense Clouds
In order to create a dense cloud to get more detail from the sparse cloud, we decided to use recitifciation of the image to create pairs. What this does is warp the images so that similar features appear on the same x-axis line. 
![alt text](image.png) 
*Figure 1. Image of rectified image pair*  

From this point we are able to match little grids of pixels that match each other. This creates a full image of how much of the image matches features, and then from there it compares to how far away the pixel grids are relative to one another on the image and keeps parts where the distances match.

This is used to find 3d point matches, converting the pixel distance to meters and then using the relative camera poses to place them in 3d space. Then we created a script that run each in order and found 3d points from each pair, combining them all into a full 3d point cloud.  
![alt text](image-3.png)  
*Figure 2. Dense point cloud of the skull 3d print*  

### Mask Projection and Making Silhouettes
After finding there was an upper limit to the resolution we could get on our dense point cloud, we decided to try and get a 3d image silhouette. To do this, we started by making a full cube of voxels, or small 3d cubes. We then project each binary mask over the cloud of voxels, and remove each voxel that isn't seen by at least two projected masks. This provided a shape of the skull, which we were able to convert into a mesh and open in CAD software.  
![alt text](image-5.png)
*Figure 3. Mesh silhouette created using binary masks projected on a cube of voxels*

### Filtering Clouds with Silhouettes

### BA Pose Refinement