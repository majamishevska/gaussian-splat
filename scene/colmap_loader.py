import os
import struct
import numpy as np
import open3d as o3d
from utils.graphics_utils import BasicPointCloud
from sklearn.neighbors import NearestNeighbors

'''colmap_loader reads COLMAP image data, loads and parses it into numpy arrays, and builds a BasicPointCloud of positions, colors for the images'''

# Qvec functions taken directly from GRAPHDECO
# COLMAP internally uses quaternions for camera rotations
def qvec2rotmat(qvec):
    """Convert quaternion to rotation matrix."""
    return np.array([
        [1 - 2 * qvec[2]**2 - 2 * qvec[3]**2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1]**2 - 2 * qvec[3]**2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1]**2 - 2 * qvec[2]**2]
    ])

def rotmat2qvec(R):
    """Convert rotation matrix to quaternion."""
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]
    ]) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec

#Read binary COLMAP

def read_cameras_binary(path):
    '''Opens cameras.bin to read all camera intrinsics: focal lengths, image size, distortion parameters'''
    cameras = {}
    with open(path, "rb") as f:
        num_cameras, = struct.unpack("<Q", f.read(8))
        for _ in range(num_cameras):
            #for each camera, get camera_id and model_id
            camera_id, model_id = struct.unpack("<ii", f.read(8))
            #for each camera, get width and height
            width, height = struct.unpack("<ii", f.read(8))
            num_params = 3 if model_id in [0, 1, 2] else 4  #simple pinhole models
            #for each camera, get params
            params = struct.unpack("<" + "d" * num_params, f.read(8 * num_params))
            #store camera intrinsics in dictionary by camera_id
            cameras[camera_id] = {
                "model": model_id,
                "width": width,
                "height": height,
                "params": params,
            }
    return cameras

def read_images_binary(path):
    '''Opens images.bin to read all camera extrinsics: orientation and position, and 2D feature matches'''
    images = {}
    with open(path, "rb") as f:
        num_images, = struct.unpack("<Q", f.read(8))
        for _ in range(num_images):
            #for each image, get id
            image_id, = struct.unpack("<i", f.read(4))
            #for each image, get qvec: orientation (quaternion) and tvec: position (3D translation vector)
            qvec = struct.unpack("<dddd", f.read(32))
            tvec = struct.unpack("<ddd", f.read(24))
            camera_id, = struct.unpack("<i", f.read(4))
            name = b""
            while True:
                char = f.read(1)
                if char == b"\x00":
                    break
                name += char
            name = name.decode("utf-8")
            #read how many 2d points were matched
            num_points2D, = struct.unpack("<Q", f.read(8))
            points2D = []
            for _ in range(num_points2D):
                x, y, point3D_id = struct.unpack("<ddq", f.read(24))
                points2D.append((x, y, point3D_id))
            #store camera extrinsics in dictionary by image_id
            images[image_id] = {
                "qvec": np.array(qvec),
                "tvec": np.array(tvec),
                "camera_id": camera_id,
                "name": name,
                "points2D": points2D,
            }
    return images

def read_points3D_binary(path):
    '''Opens points3D.bin to read all 3D points in world coordinates'''
    points3D = {}
    with open(path, "rb") as f:
        num_points, = struct.unpack("<Q", f.read(8))
        for _ in range(num_points):
            point3D_id, = struct.unpack("<Q", f.read(8))
            #for each point, get xyz coords
            xyz = struct.unpack("<ddd", f.read(24))
            #for each point, get rgb values
            rgb = struct.unpack("<BBB", f.read(3))
            track_length, = struct.unpack("<Q", f.read(8))
            #skip track elements
            f.read(track_length * (8 + 4))  

            #store 3d points in dictionary by points3D_id
            points3D[point3D_id] = {
                "xyz": np.array(xyz, dtype=np.float32),
                "rgb": np.array(rgb, dtype=np.uint8)
            }
    return points3D

#Same set of functions for reading txt files instead of bin files:
def read_cameras_text(path):
    cameras = {}
    with open(path, "r") as f:
        lines = f.readlines()
    for line in lines:
        if line.startswith("#") or len(line.strip()) == 0:
            continue
        elems = line.strip().split()
        camera_id = int(elems[0])
        model = elems[1]
        width = int(elems[2])
        height = int(elems[3])
        params = list(map(float, elems[4:]))
        cameras[camera_id] = {
            "model": model,
            "width": width,
            "height": height,
            "params": params,
        }
    return cameras

def read_images_text(path):
    images = {}
    with open(path, "r") as f:
        lines = f.readlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if line.startswith("#") or len(line.strip()) == 0:
            idx += 1
            continue
        elems = line.strip().split()
        image_id = int(elems[0])
        qvec = np.array(list(map(float, elems[1:5])))
        tvec = np.array(list(map(float, elems[5:8])))
        camera_id = int(elems[8])
        name = elems[9]
        idx += 1
        points2D = []
        if idx < len(lines):
            points_line = lines[idx]
            if not points_line.startswith("#") and len(points_line.strip()) > 0:
                points_elems = points_line.strip().split()
                for i in range(0, len(points_elems), 3):
                    x = float(points_elems[i])
                    y = float(points_elems[i+1])
                    point3D_id = int(points_elems[i+2])
                    points2D.append((x, y, point3D_id))
        images[image_id] = {
            "qvec": qvec,
            "tvec": tvec,
            "camera_id": camera_id,
            "name": name,
            "points2D": points2D,
        }
        idx += 1
    return images

def read_points3D_text(path):
    points3D = {}
    with open(path, "r") as f:
        lines = f.readlines()
    for line in lines:
        if line.startswith("#") or len(line.strip()) == 0:
            continue
        elems = line.strip().split()
        point3D_id = int(elems[0])
        xyz = np.array(list(map(float, elems[1:4])), dtype=np.float32)
        rgb = np.array(list(map(int, elems[4:7])), dtype=np.uint8)
        points3D[point3D_id] = {
            "xyz": xyz,
            "rgb": rgb,
        }
    return points3D

#load COLMAP data
#dataset path is dataset
def load_colmap_data(dataset_path):
    if os.path.exists(os.path.join(dataset_path, "cameras.bin")):
        cameras_file = os.path.join(dataset_path, "cameras.bin")
        images_file = os.path.join(dataset_path, "images.bin")
        points3D_file = os.path.join(dataset_path, "points3D.bin")

        cameras = read_cameras_binary(cameras_file)
        images = read_images_binary(images_file)
        points3D = read_points3D_binary(points3D_file)
    else:
        cameras_file = os.path.join(dataset_path, "cameras.txt")
        images_file = os.path.join(dataset_path, "images.txt")
        points3D_file = os.path.join(dataset_path, "points3D.txt")

        cameras = read_cameras_text(cameras_file)
        images = read_images_text(images_file)
        points3D = read_points3D_text(points3D_file)

    print("loaded colmap data")

    return cameras, images, points3D


#initialize pointcloud with xyz coordinates and rgb 
def load_pointcloud_from_colmap(dataset_path, apply_gaussian=True):
    print("loading pointclouds from colmap")
    cameras, images, points3D = load_colmap_data(dataset_path)

    points = []
    colors = []
    for p in points3D.values():
        points.append(p["xyz"])
        colors.append(p["rgb"])
       
    #normalize colors
    points = np.array(points, dtype=np.float32)
    colors = np.array(colors, dtype=np.uint8) / 255.0  # Normalize to [0, 1]

    #Option to apply Gaussian downsampling to reduce the size of the pointcloud
    if apply_gaussian:
        points, colors = gaussian_downsample_points(points, colors)

        print("Pointcloud size post filter: ", len(points))
    else:
        print("Pointcloud size no filter: ", len(points))
    
    #visualize_pointcloud(points, colors)
    #normals = compute_normals(points)
    normals = None
    return BasicPointCloud(points, colors, normals), cameras, images



# def compute_normals(points, k=10):
#     """Estimate normals using PCA on k-nearest neighbors."""
#     neigh = NearestNeighbors(n_neighbors=k + 1).fit(points)
#     _, idx = neigh.kneighbors(points)
#     normals = []
#     for i in range(len(points)):
#         neighbors = points[idx[i][1:]]
#         cov = np.cov(neighbors - points[i], rowvar=False)
#         _, eigvecs = np.linalg.eigh(cov)
#         normal = eigvecs[:, 0]
#         normals.append(normal)
#     return np.array(normals, dtype=np.float32)


# Option to apply Gaussian downsampling to reduce the size of the pointcloud
def gaussian_downsample_points(points, colors, sigma=0.5, k=30):
    """Apply Gaussian smoothing to pointcloud positions and colors so as to reduce the size of the pointcloud"""

    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm='auto').fit(points)
    distances, indices = nbrs.kneighbors(points)

    visited = np.zeros(len(points), dtype=bool)
    new_points = []
    new_colors = []

    for i in range(len(points)):
        if visited[i]:
            continue

        # fix: skip self
        neighbors = indices[i][1:]
        dists = distances[i][1:]

        # fix: remove already visited neighbors
        unvisited_mask = ~visited[neighbors]
        neighbors = neighbors[unvisited_mask]
        dists = dists[unvisited_mask]

        if len(neighbors) == 0:
            continue

        group = np.append(neighbors, i)
        visited[group] = True

        neighbor_pts = points[group]
        neighbor_colors = colors[group]

        weights = np.exp(-dists**2 / (2 * sigma**2))
        weights = np.append(weights, 1.0) 
        weights /= np.sum(weights) + 1e-8

        avg_pt = np.sum(neighbor_pts * weights[:, np.newaxis], axis=0)
        avg_color = np.sum(neighbor_colors * weights[:, np.newaxis], axis=0)

        new_points.append(avg_pt)
        new_colors.append(avg_color)

    return np.array(new_points, dtype=np.float32), np.array(new_colors, dtype=np.float32)


#dataset_path = "dataset/south-building"
#pointcloud = load_pointcloud_from_dataset(dataset_path)

#add points to colmap to get evenly distributed grid
#GOOD IDEA to downsample 

def visualize_pointcloud(points, colors=None):
    """
    Visualizes a point cloud using Open3D.
    
    Args:
        points (np.ndarray): Nx3 array of XYZ coordinates.
        colors (np.ndarray): (Optional) Nx3 array of RGB values in [0, 1].
    """
    if points.shape[1] != 3:
        raise ValueError("Points should be of shape (N, 3)")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    if colors is not None:
        if colors.shape[1] != 3:
            raise ValueError("Colors should be of shape (N, 3)")
        # Ensure colors are in [0, 1]
        colors = np.clip(colors, 0, 1)
        pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.visualization.draw_geometries([pcd])
