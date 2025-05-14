import os
import random
import sys
from torch.amp import autocast, GradScaler
import numpy as np
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scene.gaussian_model import GaussianModel
from utils.loss_utils import l1_loss, ssim
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
from model_storage import  save_model_torch
from scene.colmap_loader import load_pointcloud_from_colmap
from render import render
from torchvision import transforms
from PIL import Image
from scene.colmap_loader import qvec2rotmat
from model_storage import load_model_torch

DOWNSCALE = 10 #MUST BE SAME AS THAT IN RENDER
ITERATIONS = 20 #number of iterations over all images
GROUND_TRUTH_PATH = "dataset/south-building/images/P1180141.JPG"
DATASET_PATH = "dataset/south-building/sparse"
IMAGES_FOLDER = "dataset/south-building/images"

#For daphne's colab-ing 
#GROUND_TRUTH_PATH = "/content/drive/MyDrive/Splat/dataset/south-building/images/P1180141.JPG"
#DATASET_PATH = "/content/drive/MyDrive/Splat/dataset/south-building/sparse"
#IMAGES_FOLDER = "/content/drive/MyDrive/Splat/dataset/south-building/images"

''' Loads the ground truth image as a torch tensor '''
def load_ground_truth_image(path, device, target_height=None, target_width=None):
    image = Image.open(path).convert('RGB')
    if target_height and target_width:
        image = image.resize((target_width, target_height), Image.LANCZOS) #resizes with a specific lanczos downsampler

    transform = transforms.Compose([
        transforms.ToTensor(), #this does all the normalizing values and axes
    ])
    return transform(image).to(device)

scaler = GradScaler() #allows us to adjust gradients (increasing them during loss calc, decreasing during backprop)
                      #while using mixed precision

''' Defines each training step. Here, for each number of steps, we essentially 
call render, calculate the k1 loss between rendered image and ground truth,
and perform backprop on the model params with the optimizer.

We use GradScaler and mixed precision in an effort to train faster. We print device to make sure 
we use cuda. We also print out gradients for our model params and add our loss to the main loss array. '''
def training_step(model, gt_image, camera, device, img_count, num_steps=1, iteration=0, loss_log=None):
    #get ground truth image against which we will calc render loss
    gt_image = gt_image.to(device)
    print("Current device:", next(model.parameters()).device) #check that we using cuda

    optimizer = model.optimizer #we define diff optimizer learning rates for diff model params
    for i in range(num_steps):

        print(f"Step number: {i}")
        optimizer.zero_grad()
        
        #makes sure that we're using mixed precision for backprop
        with autocast(device_type="cuda"):
            print("Rendering")
            rendered = render(camera=camera, model=model, image_id=img_count, iteration=iteration)
            
            #rendered = rendered.clamp(0.0, 1.0)
            # lambda_dssim = 0.2
            
            loss = l1_loss(rendered, gt_image)   
            # l1 = l1_loss(rendered, gt_image)
            # ssim_val = ssim(rendered, gt_image)
            # loss = (1.0 - lambda_dssim) * l1 + lambda_dssim * (1.0 - ssim_val)
            print(f"Loss value: {loss.item():.8f}")


        print("Backpropping")
        #runs backprop on the operations under 'autocast' against the loss. 
        with torch.autograd.set_detect_anomaly(True):
            scaler.scale(loss).backward()
        #optimizing based on gradients
        scaler.step(optimizer)
        scaler.update()

        #printing gradients for each model parameter
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                print(f"Gradient norm for {name}: {grad_norm:.6f}")
            else:
                print(f"No gradient for {name}")

        #logs the loss! for our results graph
        if loss_log is not None:
            loss_log.append(loss.item())


''' This sets up training- initializes dummy params, loads colmap data,
intializes the model by passing the colmap pointcloud, or in later stages, by loading the saved model,
and calls the training step for ea  gets the gt image, '''
def main():
    torch.autograd.set_detect_anomaly(True)  
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"
                          )
    loss_log = []
    ground_truth_image = load_ground_truth_image(GROUND_TRUTH_PATH, device)

    #Dummy point cloud, used for when we did not have a dataset
    N = 50
    points = torch.rand((N, 3), device=device)
    colors = torch.rand((N, 3), device=device)
    rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, device=device)
    opa = torch.full((N, 1), -2.2, device=device)
    
    camera = None
    #loads pointcloud and camera/image deets from colmap functions
    pointcloud, cameras, image_details = load_pointcloud_from_colmap(DATASET_PATH, apply_gaussian=True)
    print(f"cameras: {cameras}")

    #initializes our model with the pointcloud (remaining arguments are not necessesary)
    model = GaussianModel(pointcloud, points, colors, rot, opa, device)

    #used to load a pre-existing model
    model = load_model_torch()
    
    for i in range(ITERATIONS):

        img_count = 0
        image_items = list(image_details.items())
        random.shuffle(image_items)

        for _, image_info in image_details.items():
            #first, we extract camera/intrinsics/extrinsics info and image name

            image_name = image_info['name']

            camera_id = image_info['camera_id']
            camera_info = cameras[camera_id]
            
            ground_truth_path = os.path.join(IMAGES_FOLDER, image_name) 

            target_height = camera_info['height'] // DOWNSCALE
            target_width = camera_info['width'] // DOWNSCALE #downscale as required

            #for each image, get its corresponding gt
            ground_truth_image = load_ground_truth_image(ground_truth_path, device, target_height, target_width)

            camera_id = image_info['camera_id']
            camera_info = cameras[camera_id]

            # loading camera intrinsics 
            fx, cx, cy, _ = camera_info['params']
            intrinsics = torch.tensor([
                [fx, 0, cx],
                [0, fx, cy],
                [0, 0, 1]
            ], dtype=torch.float32, device=device)

            #loading the extrinsics
            qvec = image_info['qvec']
            tvec = image_info['tvec']

            #qvec2rotmat defined in colmap_loader
            #the values for R and T are used to construct the covariance matrix

            R = torch.tensor(qvec2rotmat(qvec), dtype=torch.float32, device=device)
            T = torch.tensor(tvec, dtype=torch.float32, device=device)
            extrinsics = torch.eye(4, dtype=torch.float32, device=device)
            extrinsics[:3, :3] = R
            extrinsics[:3, 3] = T

            height = camera_info['height']
            width = camera_info['width']

            #we save a hashmap of camera for clean code since there are many params that 
            #we access in render
            camera = {
                'intrinsics': intrinsics,
                'extrinsics': extrinsics,
                'height': height,
                'width': width
            }
            
            img_count+=1
            
            #calls each training step
            print(f"Training on image: {image_name} \n Image Number: {img_count}")
            training_step(model, gt_image=ground_truth_image, camera=camera, device=device, img_count=img_count,
                          iteration=i, loss_log = loss_log)
            
                #we save the torch model after every 20 images, as well as every full dataset iteration
            if(img_count%20==0):
                print(f"Saving model at image number {img_count}")
                save_model_torch(model)

        print(f"Saving model after training on all 128 images for {i} times")
        save_model_torch(model)
        #save the loss to log it later
        np.savetxt('loss_log.txt', np.array(loss_log))
        print("Saved loss log to loss_log.txt")
        


if __name__ == "__main__":
    main()
