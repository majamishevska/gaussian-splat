import open3d as o3d
import torch
import numpy as np
from scene.colmap_loader import load_pointcloud_from_colmap
from scene.gaussian_model import GaussianModel

DATASET_PATH = "dataset/south-building/sparse"

# def save_model_ply(model, filename="model.ply"):
#     xyz = model.get_xyz().detach().cpu().numpy()
#     colors = model.get_color().detach().cpu().numpy().squeeze(-1)
#     scales = model.get_scaling().detach().cpu().numpy()
#     rotation = model.get_rotation().detach().cpu().numpy()
#     opacity = model.get_opacity().detach().cpu().numpy()

#     vertices = np.concatenate([xyz, colors, scales, rotation, opacity], axis=1)
#     N = vertices.shape[0]

#     header = f'''ply
# format ascii 1.0
# element vertex {N}
# """
# property float x
# property float y
# property float z
# property float red
# property float green
# property float blue
# property float scale_x
# property float scale_y
# property float scale_z
# property float rot_0
# property float rot_1
# property float rot_2
# property float rot_3
# property float opacity
# end_header
# '''    
#     with open(filename, 'w') as f:
#         f.write(header)
#         np.savetxt(f, vertices, fmt='%.6f')
#     print(f"Saved full-splat PLY to {filename}")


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

# def load_model_ply(filename='model.ply', device="cuda"):

#     with open(filename, 'r') as f:
#         lines = f.readlines()

#     data_start = 0
#     for i, line in enumerate(lines): #skip the header
#         if line.strip() == 'end_header':
#             data_start = i + 1
#             break

#     data = []
#     for line in lines[data_start:]:
#         parts = list(map(float, line.strip().split()))
#         data.append(parts)

#     data = np.array(data)
    
#     xyz = torch.tensor(data[:, 0:3], dtype=torch.float32, device=device)
#     colors = torch.tensor(data[:, 3:6], dtype=torch.float32, device=device).unsqueeze(2)  # (N, 3, 1)
#     scales = torch.tensor(data[:, 6:9], dtype=torch.float32, device=device)
#     rotation = torch.tensor(data[:, 9:13], dtype=torch.float32, device=device)
#     opacity = torch.tensor(data[:, 13:14], dtype=torch.float32, device=device)

#     N = xyz.shape[0]
#     #features_rest = torch.zeros((N, 3, 15), device=device)  # dummy if you need SH features
#     pointcloud, cameras, image_details = load_pointcloud_from_colmap(DATASET_PATH, apply_gaussian=True)
#     model = GaussianModel(pcd=pointcloud, device=device)
#     model.xyz = torch.nn.Parameter(xyz.requires_grad_(True))
#     model.colors = torch.nn.Parameter(colors.requires_grad_(True))
#     model.scaling = torch.nn.Parameter(scales.requires_grad_(True))
#     model.rotation = torch.nn.Parameter(rotation.requires_grad_(True))
#     model.opacity = torch.nn.Parameter(opacity.requires_grad_(True))
#     #model.features_rest = torch.nn.Parameter(features_rest.requires_grad_(True))

#     model.setup_optimizer()

#     print(f"Loaded model from {filename}")
#     return model
