import os

import numpy as np
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from scene.gaussian_model import GaussianModel
from utils.loss_utils import l1_loss
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
from scene.colmap_loader import load_pointcloud_from_colmap
from render import render

def dummy_renderer(xyz, scaling, colors, opacity, camera_params):
    weighted = colors * opacity
    return weighted.sum(dim=0).unsqueeze(0)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #Dummy point cloud 
    N = 50
    points = torch.rand((N, 3), device=device)
    colors = torch.rand((N, 3), device=device)
    rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, device=device)
    opa = torch.full((N, 1), -2.2, device=device)
    dataset_path = "dataset/south-building/sparse"
    camera = None
    pointcloud, camera = load_pointcloud_from_colmap(dataset_path)
    print(f"camera: {camera}")

    model = GaussianModel(pointcloud, points, colors, rot, opa)

    target_opacity = torch.full((N, 1), 0.2, device=device)
    dummy_image = (colors * target_opacity).sum(dim=0).unsqueeze(0).detach()

    def training_step(model, num_steps=10):
        optimizer = model.optimizer
        for i in range(num_steps):
            optimizer.zero_grad()
            #rendered = dummy_renderer(model.get_xyz(), model.get_scaling(), model.get_color(), model.get_opacity(), dummy_camera)
            rendered = render(camera=camera, model=model)
            loss = l1_loss(rendered, dummy_image)
            loss.backward()
            optimizer.step()

            if i % 5 == 0:  
                visualize_point_cloud(model.get_xyz(), model.get_color(), title=f"Step {i}")

            print(f"Step {i} — Loss: {loss.item():.8f}")

    training_step(model)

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
