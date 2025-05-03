import torch
import torch.nn.functional as F
import torchvision.utils as vutils
import os
from utils.sh_utils import eval_sh


def render(camera, model, background=torch.tensor([0, 0, 0]), frame_id=0):
    device = model.get_xyz().device

    # get image resolution and camera matrices
    H, W = camera['height'], camera['width']
    K = camera['intrinsics']
    T = camera['extrinsics']

    # prepare empty RGB and alpha canvas
    image = torch.zeros((3, H, W), dtype=torch.float32, device=device)
    alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device)

    # get parameters from the model
    xyz = model.get_xyz()               
    colors = model.get_color()          
    opacities = model.get_opacity()     
    scalings = model.get_scaling()     
    rotations = model.get_rotation() 

    #**************************************************
    # transform 3d points into camera space
    ones = torch.ones((xyz.shape[0], 1), device=device)
    xyz_hom = torch.cat([xyz, ones], dim=1) 
    xyz_cam = (T @ xyz_hom.t()).t()[:, :3]   

    # keep only points in front of the camera
    in_front = xyz_cam[:, 2] > 0
    xyz_cam = xyz_cam[in_front]
    colors = colors[in_front]
    opacities = opacities[in_front]
    scalings = scalings[in_front]
    rotations = rotations[in_front]

    # project 3d points to 2d screen space
    proj = (K @ xyz_cam.t()).t()
    proj = proj[:, :2] / proj[:, 2:]

    # keep only points inside screen
    in_screen = (proj[:, 0] >= 0) & (proj[:, 0] < W) & (proj[:, 1] >= 0) & (proj[:, 1] < H)
    xyz_cam = xyz_cam[in_screen]
    proj = proj[in_screen]
    colors = colors[in_screen]
    opacities = opacities[in_screen]
    scalings = scalings[in_screen]
    rotations = rotations[in_screen]
    #**************************************************

    # define 2d grid to sample each gaussian
    num_samples = 32
    sample_range = torch.linspace(-1.0, 1.0, steps=num_samples, device=device)
    xv = sample_range.view(1, -1).expand(num_samples, num_samples)
    yv = sample_range.view(-1, 1).expand(num_samples, num_samples)
    coords = torch.stack([xv, yv], dim=-1).reshape(-1, 2)

    # loop through each (pre-checked) gaussian point
    for i in range(xyz_cam.shape[0]):
        if i % 1000 == 0:
            print(f"Rendering point {i}/{proj.shape[0]}")

        # apply differentiable [?] scaling
        sx, sy = F.softplus(scalings[i][:2]) + 1e-4

        # note implemented: size of gaussian meant to be fixed, not scaled based on depth
        # sx = sy = 0.1

        # compute rotation matrix (only around Z axis for now)
        qw, qx, qy, qz = rotations[i]
        theta = torch.atan2(2 * (qw*qz + qx*qy), 1 - 2 * (qy**2 + qz**2))
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)
        R = torch.tensor([[cos_theta, -sin_theta],[sin_theta,  cos_theta]], device=device)
        
        # 2D covariance matrix
        S = torch.diag(torch.tensor([sx**2, sy**2], device=device))
        cov = R @ S @ R.T
        inv_cov = torch.inverse(cov.to(dtype=torch.float32))  # must be float32
        #inv_cov = torch.inverse(cov)

        # Notes:
        # instead, make a set of samples on the plane that relate to the number of xy positions needed to be sampled for gaussian
        # sigmas = sigmas.clamp(min=1e-6).view(N, 1, 1)  # prevent div by zero

        # compute gaussian patch
        dists = (coords @ inv_cov @ coords.t()).diag().reshape(num_samples, num_samples)
        gaussian = torch.exp(-0.5 * dists)
        gaussian = gaussian / gaussian.max()

        # get screen center
        cx, cy = proj[i]
        cx = int(cx.item())
        cy = int(cy.item())

        # compute image region to blend into
        half = num_samples // 2
        x0, y0 = max(cx - half, 0), max(cy - half, 0)
        x1, y1 = min(cx + half, W), min(cy + half, H)

        # compute corresponding gaussian region
        px0 = x0 - (cx - half)
        py0 = y0 - (cy - half)
        px1 = px0 + (x1 - x0)
        py1 = py0 + (y1 - y0)

        # get gaussian patch and scale by opacity and color
        alpha_patch = gaussian[py0:py1, px0:px1] * opacities[i]
        color_patch = colors[i].view(3, 1, 1) * alpha_patch

        # blend into canvas
        # extract patch (detached copy for safety)
        image_patch = image[:, y0:y1, x0:x1].clone()
        alpha_patch_current = alpha[:, y0:y1, x0:x1].clone()

        # blend image and alpha
        new_image_patch = image_patch * (1 - alpha_patch) + color_patch
        new_alpha_patch = alpha_patch_current + alpha_patch

        # write back updated region (safe if not reused later)
        image[:, y0:y1, x0:x1] = new_image_patch
        alpha[:, y0:y1, x0:x1] = new_alpha_patch

    # composite final image with background
    image = image + background.to(device).view(3, 1, 1) * (1 - alpha.clamp(0, 1))
    image = image.clamp(0, 1)

    # save the output
    os.makedirs("renders", exist_ok=True)
    filename = os.path.join("renders", f"render_{frame_id:04d}.png")
    vutils.save_image(image, filename)
    print(f"saved image to {filename}")

    return image

#use 1000 larger gaussians rather than more and sharper ones 
#need to have a gaussian covering each pixel; need coverage over image
