import torch
import torch.nn.functional as F
import torchvision.utils as vutils
import os
from torch import inf
from utils.general_utils import build_scaling_rotation
from utils.sh_utils import eval_sh


def render(camera, model, frame_id, image_id=None, background=torch.tensor([1.0, 1.0, 1.0])):
    skipped_count = 0
    device = model.get_xyz().device
    dtype = model.get_xyz().dtype

    print(f"render dtype: {dtype}")
    # get image resolution and camera matrices
    H, W = camera['height'], camera['width']
    K = camera['intrinsics']
    print(f"intrinsics: {K}")
    T = camera['extrinsics']

    # prepare empty RGB and alpha canvas
    image = torch.zeros((3, H, W), dtype=torch.float32, device=device)
    alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device)

    # get parameters from the model                
    xyz = model.get_xyz()  
    opacities = model.get_opacity()
    colors = model.get_color()
    scalings = model.get_scaling()
    rotations = model.get_rotation()
    background.to(device=device, dtype=dtype)
    #features_rest = model.get_features_rest()  

    #**************************************************
    # transform 3d points into camera space
    ones = torch.ones((xyz.shape[0], 1), device=device)
    xyz_hom = torch.cat([xyz, ones], dim=1) 
    xyz_cam = (T @ xyz_hom.t()).t()[:, :3]   

    #view_dir = torch.nn.functional.normalize(-xyz_cam, dim=-1)  # [N, 3]

    # keep only points in front of the camera
    z_min = 1e-2 
    in_front = xyz_cam[:, 2] > z_min
    xyz_cam = xyz_cam[in_front]
    colors = colors[in_front]
    opacities = opacities[in_front]
    scalings = scalings[in_front]
    rotations = rotations[in_front]

    # compute SH colors
    # colors = eval_sh(2, features_rest, view_dir)
    # colors = colors.clamp(0.0, 1.0)

    # project 3d points to 2d screen space
    proj = (K @ xyz_cam.t()).t()
    proj = proj[:, :2] / proj[:, 2:]
    #**************************************************

    # define 2d grid to sample each gaussian
    num_samples = 86

    # scale coordinate grid to cover ~3 standard deviations of each Gaussian
    grid_std = 3.0
    coords_range = torch.linspace(-grid_std, grid_std, steps=num_samples, device=device)
    xv = coords_range.view(1, -1).expand(num_samples, num_samples)
    yv = coords_range.view(-1, 1).expand(num_samples, num_samples)
    coords = torch.stack([xv, yv], dim=-1).reshape(-1, 2).to(device=device, dtype=dtype)

    # loop through each (pre-checked) gaussian point
    for i in range(xyz_cam.shape[0]):
        if i % 500 == 0:
            print(f"Rendering point {i}/{proj.shape[0]}")

        cx, cy = K[0,2], K[1,2] 
        
        # note implemented?: size of gaussian meant to be fixed, not scaled based on depth
        sx = F.softplus(scalings[i][0]) + 1e-4
        sy = F.softplus(scalings[i][1]) + 1e-4

        cov2D_i = project_gaussian(sx, sy, rotations[i])
        cov2D_i = cov2D_i + 1e-5 * torch.eye(2, device=device, dtype=dtype)
        inv_cov = torch.inverse(cov2D_i).to(device=device, dtype=dtype)

        if torch.any(torch.isnan(cov2D_i)) or torch.any(torch.isinf(cov2D_i)):
            print(f"Skipping invalid gaussian {i}")
            continue

        #coords_trans = coords @ inv_cov
        # dists = (coords_trans * coords).sum(dim=-1).reshape(num_samples, num_samples)
        #dists = (coords @ inv_cov @ coords.t()).diag().reshape(num_samples, num_samples)
        dists = torch.einsum('ni,ij,nj->n', coords, inv_cov, coords).reshape(num_samples, num_samples)
        gaussian = torch.exp(-0.5 * dists)
        gaussian = gaussian / gaussian.max()

        # Notes:
        # instead, make a set of samples on the plane that relate to the number of xy positions needed to be sampled for gaussian
        # sigmas = sigmas.clamp(min=1e-6).view(N, 1, 1)  # prevent div by zero

        # get screen center
        cx, cy = proj[i]
        if (cx >= inf or cy >= inf):
            #print(f"Skipping gaussian {i} due to screen center size infinity")
            skipped_count+=1
            continue
        cx = int(cx.item())
        cy = int(cy.item())

        # compute image region to blend into
        half = num_samples // 2
        x0, y0 = max(cx - half, 0), max(cy - half, 0)
        x1, y1 = min(cx + half, W), min(cy + half, H)

        if (x1 <= x0) or (y1 <= y0):
            #print(f"Skipping gaussian {i} due to patch size 0")
            skipped_count+=1
            continue

        # compute corresponding gaussian region
        px0 = x0 - (cx - half)
        py0 = y0 - (cy - half)
        px1 = px0 + (x1 - x0)
        py1 = py0 + (y1 - y0)

        # get gaussian patch and scale by opacity and color
        alpha_patch = gaussian[py0:py1, px0:px1] * opacities[i]
        alpha_patch = alpha_patch.clamp(0.0, 1.0)

        color_patch = colors[i].view(3, 1, 1) * alpha_patch

        # blend into canvas
        # extract patch (detached copy for safety)
        image_patch = image[:, y0:y1, x0:x1].clone()
        alpha_patch_current = alpha[:, y0:y1, x0:x1].clone()

        # blend image and alpha
        new_image_patch = image_patch * (1 - alpha_patch) + color_patch
        new_alpha_patch = alpha_patch_current + (1 - alpha_patch_current) * alpha_patch.unsqueeze(0)
        # new_alpha_patch = alpha_patch_current + alpha_patch

        # write back updated region (safe if not reused later)
        image[:, y0:y1, x0:x1] = new_image_patch
        alpha[:, y0:y1, x0:x1] = new_alpha_patch

    # composite final image with background
    image = image + background.to(device).view(3, 1, 1) * (1 - alpha.clamp(0, 1))
    image = image.clamp(0, 1)

    print(f"total skipped points: {skipped_count}")
    # save the output
    folder = f"renders/image_{image_id:04d}" if image_id is not None else "renders"
    os.makedirs(folder, exist_ok=True)
    filename = os.path.join(folder, f"render_{frame_id:04d}.png")
    vutils.save_image(image, filename)
    print(f"saved image to {filename}")

    return image

#use 1000 larger gaussians rather than more and sharper ones 
#need to have a gaussian covering each pixel; need coverage over image
def project_gaussian(sx, sy, quat):
    """
    Projects a 3D Gaussian with anisotropic scaling (sx, sy) and quaternion rotation to 2D screen space.
    (assumes rotation only affects in-plane orientation!)
    """
    device = quat.device
    dtype = sx.dtype

    quat = F.normalize(quat, dim=0).to(dtype=dtype, device=device)
    qw, qx, qy, qz = quat
    theta = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2))
    cos_theta = torch.cos(theta).to(dtype=dtype, device=device)
    sin_theta = torch.sin(theta).to(dtype=dtype, device=device)
    R = torch.stack([torch.stack([cos_theta, -sin_theta]),
                     torch.stack([sin_theta,  cos_theta]) ], dim=0)  
    S = torch.diag(torch.stack([sx ** 2, sy ** 2])).to(dtype=dtype, device=device)

    cov = R @ S @ R.T

    return cov.to(device=device, dtype=dtype)
