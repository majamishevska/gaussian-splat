import open3d as o3d
import torch
import numpy as np
from scene.colmap_loader import load_pointcloud_from_colmap
from scene.gaussian_model import GaussianModel

DATASET_PATH = "dataset/south-building/sparse"


def save_model_torch(model, path="model.pt"):
    torch.save({
        "xyz": model.xyz,
        "colors": model.colors,
        "scaling": model.scaling,
        "opacity": model.opacity,
        "rotation": model.rotation,
        #"features_rest": model.features_rest,
    }, path)
    print(f"Saved state dict to {path}")


def load_model_torch(path="model.pt", device="cuda"):
    checkpoint = torch.load(path, map_location=device)
    pointcloud, cameras, image_details = load_pointcloud_from_colmap(DATASET_PATH, apply_gaussian=True)
    model = GaussianModel(pcd=pointcloud, device=device)
    for name in ['xyz', 'colors', 'scaling', 'opacity', 'rotation']: #'features_rest'
        setattr(model, name, torch.nn.Parameter(checkpoint[name].to(device), requires_grad=True))
    model.setup_optimizer()
    print(f"Loaded model from {path}")
    return model
