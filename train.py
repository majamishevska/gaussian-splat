import os
import sys
from torch.cuda.amp import autocast, GradScaler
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


# def load_ground_truth_image(path, device):
#     image = Image.open(path).convert('RGB')
#     transform = transforms.Compose([
#         transforms.ToTensor(),
#     ])
#     return transform(image).to(device)
def load_ground_truth_image(path, device, target_height=None, target_width=None):
    image = Image.open(path).convert('RGB')
    if target_height and target_width:
        image = image.resize((target_width, target_height), Image.LANCZOS)

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    return transform(image).to(device)

scaler = GradScaler()
# changed num_steps=10 -> 2
def training_step(model, gt_image, camera, device, img_count, num_steps=10):
    gt_image = gt_image.to(device)
    print("Current device:", next(model.parameters()).device)

    optimizer = model.optimizer
    for i in range(num_steps):
        
        # if i % 5 == 0:
        #     model.prune_points(threshold=0.01)

        print(f"Step number: {i}")
        optimizer.zero_grad()
        
        with autocast(device_type="cuda"):
            print("Rendering")
            rendered = render(camera=camera, model=model, frame_id=i, image_id=img_count)
            loss = l1_loss(rendered, gt_image)
            print(f"Loss value: {loss.item():.8f}")

        print("Backpropping")
        with torch.autograd.set_detect_anomaly(True):
            scaler.scale(loss).backward()
        #scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            model.scaling.mul_(0.99)

        # print("Backpropagating")
        # loss.backward()

        # print("Optimizer stepping")
        # optimizer.step()

        #Print gradient stats
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                print(f"Gradient norm for {name}: {grad_norm:.6f}")
            else:
                print(f"No gradient for {name}")
        #Print loss stats
        print(f"Step {i} — Loss: {loss.item():.8f}")

def main():
    torch.autograd.set_detect_anomaly(True)  
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"
                          )
    # ground_truth_path = "dataset/south-building/images/P1180141.JPG"
    #For daphne's colab-ing
    ground_truth_path = "/content/drive/MyDrive/Splat/dataset/south-building/images/P1180141.JPG"
    ground_truth_image = load_ground_truth_image(ground_truth_path, device)

    # dataset_path = "dataset/south-building/sparse"
    # images_folder = "dataset/south-building/images"
    dataset_path = "/content/drive/MyDrive/Splat/dataset/south-building/sparse"
    images_folder = "/content/drive/MyDrive/Splat/dataset/south-building/images"
    

    #Dummy point cloud 
    N = 50
    points = torch.rand((N, 3), device=device)
    colors = torch.rand((N, 3), device=device)
    rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, device=device)
    opa = torch.full((N, 1), -2.2, device=device)
    # dataset_path = "dataset/south-building/sparse"
    dataset_path = "/content/drive/MyDrive/Splat/dataset/south-building/sparse"
    
    camera = None

    pointcloud, cameras, image_details = load_pointcloud_from_colmap(dataset_path, apply_gaussian=True)
    print(f"cameras: {cameras}")

    model = GaussianModel(pointcloud, points, colors, rot, opa, device)
    img_count = 0

    for image_id, image_info in image_details.items():
        image_name = image_info['name']

        camera_id = image_info['camera_id']
        camera_info = cameras[camera_id]
        
        ground_truth_path = os.path.join(images_folder, image_name)

        target_height = camera_info['height'] // 10
        target_width = camera_info['width'] // 10

        ground_truth_image = load_ground_truth_image(ground_truth_path, device, target_height, target_width)
        #ground_truth_image = load_ground_truth_image(ground_truth_path, device)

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
        
        img_count+=1
        
        print(f"Training on image: {image_name} \n Image Number: {img_count}")
        training_step(model, gt_image=ground_truth_image, camera=camera, device=device, img_count=img_count)
        save_model(model)


def save_model(model, path="model.pt"):
    torch.save({
        "xyz": model.xyz,
        "colors": model.colors,
        "scaling": model.scaling,
        "opacity": model.opacity,
        "rotation": model.rotation,
        "features_rest": model.features_rest,
    }, path)
    print(f"Saved model to {path}")

def load_model(path, device="cuda"):
    checkpoint = torch.load(path, map_location=device)
    model = GaussianModel(pcd=None, device=device)

    model.xyz = torch.nn.Parameter(checkpoint["xyz"].to(device), requires_grad=True)
    model.colors = torch.nn.Parameter(checkpoint["colors"].to(device), requires_grad=True)
    model.scaling = torch.nn.Parameter(checkpoint["scaling"].to(device), requires_grad=True)
    model.opacity = torch.nn.Parameter(checkpoint["opacity"].to(device), requires_grad=True)
    model.rotation = torch.nn.Parameter(checkpoint["rotation"].to(device), requires_grad=True)
    model.features_rest = torch.nn.Parameter(checkpoint["features_rest"].to(device), requires_grad=True)

    model.replace_tensor_to_optimizer()
    print(f"Loaded model from {path}")
    return model

if __name__ == "__main__":
    main()
