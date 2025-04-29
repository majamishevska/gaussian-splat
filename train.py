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

# changed num_steps=10 -> 2
def training_step(model, gt_image, camera, num_steps=10):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    gt_image = gt_image.to(device)
    #camera = {k: v.to(device) for k, v in camera.items()} 
    print("Current device:", next(model.parameters()).device)

    optimizer = model.optimizer
    for i in range(num_steps):
        
        if i % 5 == 0:
            model.prune_points(threshold=0.01)

        print(f"Step number: {i}")
        optimizer.zero_grad()

        rendered = render(camera=camera, model=model)
        print(f"does render require grad: {rendered.requires_grad}")
        print(f"render dtype: {rendered.dtype} gt dtype: {gt_image.dtype}")

        print("Rendered image shape:", rendered.shape)

        print("Calculating loss")
        loss = l1_loss(rendered, gt_image)
        print(f"Loss value: {loss.item():.8f}")

        print("Backpropagating")
        loss.backward()

        print("Optimizer stepping")
        optimizer.step()

        #Print gradient stats
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                print(f"Gradient norm for {name}: {grad_norm:.6f}")
            else:
                print(f"No gradient for {name}")

        if i % 5 == 0:  
            visualize_point_cloud(model.get_xyz(), model.get_color(), title=f"Step {i}")

        #Print loss stats
        print(f"Step {i} — Loss: {loss.item():.8f}")

def main():
    torch.autograd.set_detect_anomaly(True)  
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ground_truth_path = "dataset/south-building/images/P1180141.JPG"
    ground_truth_image = load_ground_truth_image(ground_truth_path, device)

    dataset_path = "dataset/south-building/sparse"
    images_folder = "dataset/south-building/images"

    #Dummy point cloud 
    N = 50
    points = torch.rand((N, 3), device=device)
    colors = torch.rand((N, 3), device=device)
    rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, device=device)
    opa = torch.full((N, 1), -2.2, device=device)
    dataset_path = "dataset/south-building/sparse"
    camera = None

    pointcloud, cameras, image_details = load_pointcloud_from_colmap(dataset_path)
    print(f"cameras: {cameras}")

    model = GaussianModel(pointcloud, points, colors, rot, opa)

    for image_id, image_info in image_details.items():
        image_name = image_info['name']
        ground_truth_path = os.path.join(images_folder, image_name)

        ground_truth_image = load_ground_truth_image(ground_truth_path, device)

        camera_id = image_info['camera_id']
        camera_info = cameras[camera_id]

        # intrinsics
        fx, cx, cy, _ = camera_info['params']
        intrinsics = torch.tensor([
            [fx, 0, cx],
            [0, fx, cy],
            [0, 0, 1]
        ], dtype=torch.float32, device=device)

        # extrinsics
        qvec = image_info['qvec']
        tvec = image_info['tvec']
        R = torch.tensor(qvec2rotmat(qvec), dtype=torch.float32, device=device)
        T = torch.tensor(tvec, dtype=torch.float32, device=device)
        extrinsics = torch.eye(4, dtype=torch.float32, device=device)
        extrinsics[:3, :3] = R
        extrinsics[:3, 3] = T

        height = camera_info['height']
        width = camera_info['width']

        camera = {
            'intrinsics': intrinsics,
            'extrinsics': extrinsics,
            'height': height,
            'width': width
        }

        print(f"Training on image: {image_name}")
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
