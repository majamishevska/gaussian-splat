import os
import sys

import numpy as np
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scene.gaussian_model import GaussianModel
from utils.loss_utils import l1_loss
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
from scene.colmap_loader import load_pointcloud_from_colmap
from render import render
from torchvision import transforms
from PIL import Image
from scene.colmap_loader import qvec2rotmat



def load_ground_truth_image(path, device):
    image = Image.open(path).convert('RGB')
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    return transform(image).to(device)


def dummy_renderer(xyz, scaling, colors, opacity, camera_params):
    weighted = colors * opacity
    return weighted.sum(dim=0).unsqueeze(0)

def training_step(model, gt_image, camera, num_steps=10):
    optimizer = model.optimizer
    for i in range(num_steps):
        optimizer.zero_grad()

        rendered = render(camera=camera[1], model=model)

        loss = l1_loss(rendered, gt_image)
        loss.backward()
        optimizer.step()

        if i % 5 == 0:  
            visualize_point_cloud(model.get_xyz(), model.get_color(), title=f"Step {i}")

        print(f"Step {i} — Loss: {loss.item():.8f}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ground_truth_path = "dataset/south-building/images/P1180141.JPG"
    ground_truth_image = load_ground_truth_image(ground_truth_path, device)

    #Dummy point cloud 
    N = 50
    points = torch.rand((N, 3), device=device)
    colors = torch.rand((N, 3), device=device)
    rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, device=device)
    opa = torch.full((N, 1), -2.2, device=device)
    dataset_path = "dataset/south-building/sparse"
    camera = None
    pointcloud, camera, image_details = load_pointcloud_from_colmap(dataset_path)
    print(f"camera: {camera}")

    model = GaussianModel(pointcloud, points, colors, rot, opa)

    ################## WE NEED TO FIX ################

    target_name = "P1180141.JPG"
    matching_image = None
    for image_info in image_details.values():
        if image_info['name'] == target_name:
            matching_image = image_info
            break

    if matching_image is None:
        raise ValueError(f"Ground truth image {target_name} not found in COLMAP images!")

    camera_id = matching_image['camera_id']
    camera_info = camera[camera_id]

    # intrinsics
    fx, cx, cy, _ = camera_info['params']
    intrinsics = torch.tensor([
        [fx, 0, cx],
        [0, fx, cy],
        [0, 0, 1]
    ], dtype=torch.float32, device=device)

    # extrinsics
    qvec = matching_image['qvec']
    tvec = matching_image['tvec']
    R = torch.tensor(qvec2rotmat(qvec), dtype=torch.float32, device=device)
    t = torch.tensor(tvec, dtype=torch.float32, device=device)
    extrinsics = torch.eye(4, dtype=torch.float32, device=device)
    extrinsics[:3, :3] = R
    extrinsics[:3, 3] = t

    height = camera_info['height']
    width = camera_info['width']

    camera = {1: {
        'intrinsics': intrinsics,
        'extrinsics': extrinsics,
        'height': height,
        'width': width
    }}
    
    ####################### FIX NEEDED ########################

    training_step(model, gt_image=ground_truth_image, camera=camera)

def visualize_point_cloud(xyz, colors, title="Point Cloud Visualization"):
    xyz = xyz.detach().cpu().numpy()
    colors = colors.detach().cpu().numpy()
    colors = np.clip(colors, 0.0, 1.0)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=colors, s=50)
    ax.set_title(title)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.show()

if __name__ == "__main__":
    main()
