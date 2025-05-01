import torch
import torch.nn.functional as F
import torchvision.utils as vutils
import os
from utils.sh_utils import eval_sh


def render(camera, model, background=torch.tensor([0, 0, 0]), frame_id=0):
    device = model.get_xyz().device

    H, W = camera['height'], camera['width']
    K = camera['intrinsics']
    T = camera['extrinsics']

    # initialize rgb image and alpha channel
    image = torch.zeros((3, H, W), dtype=torch.float32, device=device)
    alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device)

    # get parameters from the model
    xyz = model.get_xyz()               
    colors = model.get_color()          
    opacities = model.get_opacity()     
    sizes = model.get_scaling()      

    #**************************************************
    ones = torch.ones((xyz.shape[0], 1), device=device)
    xyz_hom = torch.cat([xyz, ones], dim=1) 
    xyz_cam = (T @ xyz_hom.t()).t()[:, :3]   

    # points in front of camera
    in_front = xyz_cam[:, 2] > 0
    xyz_cam = xyz_cam[in_front]
    colors = colors[in_front]
    opacities = opacities[in_front]
    sizes = sizes[in_front]

    # project to screen
    proj = (K @ xyz_cam.t()).t()
    proj = proj[:, :2] / proj[:, 2:]

    # points inside screen
    in_screen = (proj[:, 0] >= 0) & (proj[:, 0] < W) & (proj[:, 1] >= 0) & (proj[:, 1] < H)

    xyz_cam = xyz_cam[in_screen]
    colors = colors[in_screen]
    opacities = opacities[in_screen]
    sizes = sizes[in_screen]
    proj = proj[in_screen]
    #**************************************************

    # loop through each (pre-checked) gaussian point
    for i in range(xyz_cam.shape[0]):
        if i%1000 == 0:
            print(f"Going through: {i}")

        pos_cam = xyz_cam[i]
        u = int(proj[i, 0])
        v = int(proj[i, 1])

        size = sizes[i].mean().item()

        if size < 0.001:
            continue


    # 4. Compute per-point Gaussian

    #Line 65 is flaky
    #size of gaussian meant to be fixed, not scaled based on depth

    mean_size = sizes.mean(dim=1)  # (N,)
    sigmas = mean_size * xyz_cam[:, 2] * 2.0  # (N,) #meshgrid on 71 will slow this down
    #instead, make a set of samples on the plane that relate to the number of xy positions needed to be sampled for gaussian
    #sigmas = sigmas.clamp(min=1e-6).view(N, 1, 1)  # prevent div by zero

    sigma = size * pos_cam[2] * 2.0  # depth-aware scaling
    radius = max(1, int(2.0 * sigma))
    radius = max(1, min(radius, 30))

    patch_size = radius * 2 + 1

    y, x = torch.meshgrid(torch.arange(patch_size, device=device), torch.arange(patch_size, device=device), indexing='ij')
    y = y - radius
    x = x - radius

    dist2 = (x**2 + y**2).float()
    gaussian = torch.exp(-dist2 / (2 * sigma**2))
    gaussian = gaussian / gaussian.max()

    # center in image coordinates
    cx, cy = u, v

    x0 = cx - radius
    x1 = cx + radius + 1
    y0 = cy - radius
    y1 = cy + radius + 1

    alpha_patch = gaussian * opacities[i]
    color_patch = colors[i].view(3, 1, 1) * alpha_patch

    # handle out-of-bounds patches
    patch_x0 = max(0, -x0)
    patch_y0 = max(0, -y0)
    patch_x1 = patch_x0 + min(x1, W) - max(x0, 0)
    patch_y1 = patch_y0 + min(y1, H) - max(y0, 0)


    patch_x0 = max(0, -x0) #functions must be differentiable, no min and max
    patch_y0 = max(0, -y0)
    patch_x1 = patch_x0 + min(x1, W) - max(x0, 0)
    patch_y1 = patch_y0 + min(y1, H) - max(y0, 0)



    alpha_patch_cropped = alpha_patch[patch_y0:patch_y1, patch_x0:patch_x1]
    color_patch_cropped = color_patch[:, patch_y0:patch_y1, patch_x0:patch_x1]

    # safer code to avoid gradient computation error in backward pass
    image_patch = image[:, y0:y1, x0:x1].clone()
    image[:, y0:y1, x0:x1] = image_patch * (1 - alpha_patch_cropped) + color_patch_cropped

    alpha_patch_full = alpha[:, y0:y1, x0:x1].clone()
    alpha[:, y0:y1, x0:x1] = alpha_patch_full + alpha_patch_cropped

    image = image + background.to(device).view(3, 1, 1) * (1 - alpha.clamp(0, 1))
    image = image.clamp(0, 1)

    # save the output
    save_path = "renders"
    os.makedirs(save_path, exist_ok=True)
    filename = os.path.join(save_path, f'render_{frame_id:04d}.png')
    vutils.save_image(image, filename)
    print(f"saved image to {filename}")

    return image


#use 1000 larger gaussians rather than more and sharper ones 
#need to have a gaussian covering each pixel; need coverage over image
