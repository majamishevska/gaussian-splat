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
    scalings = model.get_scaling()     
    rotations = model.get_rotation() 

    #**************************************************
    ones = torch.ones((xyz.shape[0], 1), device=device)
    xyz_hom = torch.cat([xyz, ones], dim=1) 
    xyz_cam = (T @ xyz_hom.t()).t()[:, :3]   

    # points in front of camera
    in_front = xyz_cam[:, 2] > 0
    xyz_cam = xyz_cam[in_front]
    colors = colors[in_front]
    opacities = opacities[in_front]
    scalings = scalings[in_front]
    rotations = rotations[in_front]

    # project to screen
    proj = (K @ xyz_cam.t()).t()
    proj = proj[:, :2] / proj[:, 2:]

    # points inside screen
    in_screen = (proj[:, 0] >= 0) & (proj[:, 0] < W) & (proj[:, 1] >= 0) & (proj[:, 1] < H)

    proj = proj[in_screen]
    colors = colors[in_screen]
    opacities = opacities[in_screen]
    scalings = scalings[in_screen]
    rotations = rotations[in_screen]
    #**************************************************

    # render each Gaussian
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

        # compute rotation matrix (only around Z axis for now)
        qw, qx, qy, qz = rotations[i]
        theta = torch.atan2(2 * (qw*qz + qx*qy), 1 - 2 * (qy**2 + qz**2))
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)
        R = torch.stack([
            torch.stack([cos_theta, -sin_theta]),
            torch.stack([sin_theta,  cos_theta])
        ])

        # 2D covariance matrix
        S = torch.diag(torch.stack([sx**2, sy**2]))
        cov = R @ S @ R.T
        inv_cov = torch.inverse(cov.to(dtype=torch.float32))  # must be float32

        # Notes:
        # Line 65 is flaky
        # size of gaussian meant to be fixed, not scaled based on depth
        # (N,) #meshgrid on 71 will slow this down
        # instead, make a set of samples on the plane that relate to the number of xy positions needed to be sampled for gaussian
        # sigmas = sigmas.clamp(min=1e-6).view(N, 1, 1)  # prevent div by zero

        dists = (coords @ inv_cov @ coords.t()).diag().reshape(num_samples, num_samples)
        gaussian = torch.exp(-0.5 * dists)
        gaussian = gaussian / gaussian.max()

        # get screen center
        cx, cy = proj[i]

        # center grid coordinates around gaussian
        x_grid = cx + xv
        y_grid = cy + yv
        grid_x = (2.0 * x_grid / (W - 1)) - 1.0
        grid_y = (2.0 * y_grid / (H - 1)) - 1.0
        grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)

        # alpha and color patch
        alpha_patch = gaussian * opacities[i]
        color_patch = colors[i].view(3, 1, 1) * alpha_patch

        # sample from the current image and alpha
        sampled_image = F.grid_sample(image.unsqueeze(0), grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        sampled_alpha = F.grid_sample(alpha.unsqueeze(0), grid, mode='bilinear', padding_mode='zeros', align_corners=True)

        # blend the sampled values with the new patch
        blended_image = sampled_image * (1 - alpha_patch.unsqueeze(0)) + color_patch.unsqueeze(0)
        blended_alpha = sampled_alpha + alpha_patch.unsqueeze(0)

        # overwrite the image and alpha with the blended result
        image = blended_image.squeeze(0)
        alpha = blended_alpha.squeeze(0)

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
