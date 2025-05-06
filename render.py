import torch
import torch.nn.functional as F
import torchvision.utils as vutils
import os
from torch import inf
from utils.general_utils import build_scaling_rotation
from utils.sh_utils import eval_sh

DOWNSCALE = 10

def render(camera, model, image_id=None, background=torch.tensor([1.0, 1.0, 1.0]), iteration=0):
    device = model.get_xyz().device
    dtype = model.get_xyz().dtype
    H = camera['height'] // DOWNSCALE
    W = camera['width'] // DOWNSCALE
    # K = camera['intrinsics']
    K = camera['intrinsics'].clone()
    K[0, 0] /= DOWNSCALE  # fx
    K[1, 1] /= DOWNSCALE # fy (if different)
    K[0, 2] /= DOWNSCALE # cx
    K[1, 2] /= DOWNSCALE # cy

    T = camera['extrinsics'].to(dtype=dtype, device=device)

    # Prepare pixel coordinate grid
    yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    pixel_coords = torch.stack([xx, yy], dim=-1).float()  # (H, W, 2)

    image = torch.zeros((3, H, W), dtype=torch.float32, device=device)
    alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device)

    # Extract model parameters
    xyz = model.get_xyz()
    xyz_hom = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=1)
    xyz_cam = (T @ xyz_hom.t()).t()[:, :3]

    # Only use points in front of the camera
    in_front = xyz_cam[:, 2] > 1e-2
    xyz_cam = xyz_cam[in_front]

    # Project to image space
    proj = (K @ xyz_cam.t()).t()  # [N, 3]
    depth = proj[:, 2:3]

    # Avoid division by tiny numbers or zero, clamp depth in differentiable way using softplus
    safe_depth = F.softplus(depth - 1e-3) + 1e-3
    proj = proj[:, :2] / safe_depth

    # Now filter attributes (must be AFTER in_front mask)
    opacities = model.get_opacity()[in_front]
    colors = model.get_color()[in_front]
    scalings = model.get_scaling()[in_front]
    rotations = model.get_rotation()[in_front]

    skipped_count = 0

    for i in range(proj.shape[0]):
        mu = proj[i]  # (2,)
        sx = F.softplus(scalings[i][0]) + 1e-4
        sy = F.softplus(scalings[i][1]) + 1e-4

        try:
            cov2D = project_gaussian(sx, sy, rotations[i]) + 1e-5 * torch.eye(2, device=device, dtype=dtype)
            inv_cov = torch.inverse(cov2D)
        except RuntimeError:
            skipped_count += 1
            continue

        delta = (pixel_coords - mu.view(1, 1, 2)).to(dtype=torch.float32)
        inv_cov = inv_cov.to(dtype=torch.float32)
        dists = torch.einsum('hwk,kl,hwl->hw', delta, inv_cov, delta)

        gaussian = torch.exp(-0.5 * dists)
        alpha_patch = gaussian * opacities[i]
        color_patch = colors[i].view(3, 1, 1) * alpha_patch.unsqueeze(0)

        image = image * (1 - alpha_patch.unsqueeze(0)) + color_patch
        alpha = alpha + (1 - alpha) * alpha_patch.unsqueeze(0)

    # Composite with background
    image = image + background.to(device).view(3, 1, 1) * (1 - alpha.clamp(0, 1))
    image = image.clamp(0, 1)

    print(f"total skipped points: {skipped_count}")

    # Save to file
    folder = f"renders/image_{image_id:04d}" if image_id is not None else "renders"
    os.makedirs(folder, exist_ok=True)
    filename = os.path.join(folder, f"render_{iteration:04d}.png")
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


# def render(camera, model, frame_id, image_id=None, background=torch.tensor([1.0, 1.0, 1.0])):
#     skipped_count = 0
#     device = model.get_xyz().device
#     dtype = model.get_xyz().dtype

#     print(f"render dtype: {dtype}")
#     # get image resolution and camera matrices
#     H, W = camera['height'], camera['width']
#     K = camera['intrinsics']
#     print(f"intrinsics: {K}")
#     T = camera['extrinsics'].to(dtype=dtype, device=device)

#     # prepare empty RGB and alpha canvas
#     image = torch.zeros((3, H, W), dtype=torch.float32, device=device)
#     alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device)

#     # get parameters from the model                
#     xyz = model.get_xyz()  
#     opacities = model.get_opacity()
#     colors = model.get_color()
#     scalings = model.get_scaling()
#     rotations = model.get_rotation()
#     background.to(device=device, dtype=dtype)
#     #features_rest = model.get_features_rest()  

#     #**************************************************
#     # transform 3d points into camera space
#     ones = torch.ones((xyz.shape[0], 1), device=device, dtype=dtype)
#     xyz_hom = torch.cat([xyz, ones], dim=1) 
#     #xyz_cam = (T @ xyz_hom.t()).t()[:, :3]  
#     xyz_cam = (T @ xyz_hom.t()).t() 

#     #view_dir = torch.nn.functional.normalize(-xyz_cam, dim=-1)  # [N, 3]

#     # keep only points in front of the camera
#     z_min = 1e-2 
#     in_front = xyz_cam[:, 2] > z_min
#     # xyz = xyz[in_front]
#     colors = colors[in_front]
#     opacities = opacities[in_front]
#     scalings = scalings[in_front]
#     rotations = rotations[in_front]
#     xyz_cam = xyz_cam[in_front]

#     # project 3d points to 2d screen space
#     proj = (K @ xyz_cam[:, :3].t()).t()
#     proj = proj[:, :2] / proj[:, 2:]

#     # valid_proj_mask = torch.isfinite(proj).all(dim=1)
#     # proj = proj[valid_proj_mask]

#     #**************************************************

#     # define 2d grid to sample each gaussian
#     num_samples = 86
#     # scale coordinate grid to cover ~3 standard deviations of each Gaussian
#     grid_std = 3.0
#     coords_range = torch.linspace(-grid_std, grid_std, steps=num_samples, device=device)
#     xv = coords_range.view(1, -1).expand(num_samples, num_samples)
#     yv = coords_range.view(-1, 1).expand(num_samples, num_samples)
#     coords = torch.stack([xv, yv], dim=-1).reshape(-1, 2).to(device=device, dtype=dtype)

#     # loop through each (pre-checked) gaussian point
#     for i in range(xyz_cam.shape[0]):
#         if i % 500 == 0:
#             print(f"Rendering point {i}/{proj.shape[0]}")
        
#         # note implemented?: size of gaussian meant to be fixed, not scaled based on depth
#         sx = F.softplus(scalings[i][0]) + 1e-4
#         sy = F.softplus(scalings[i][1]) + 1e-4

#         cov2D_i = project_gaussian(sx, sy, rotations[i])
#         cov2D_i = cov2D_i + 1e-5 * torch.eye(2, device=device, dtype=dtype)
#         inv_cov = torch.inverse(cov2D_i).to(device=device, dtype=dtype)

#         valid = (~torch.isnan(cov2D_i)).all() and (~torch.isinf(cov2D_i)).all()
#         if not valid:
#             gaussian = torch.zeros((num_samples, num_samples), device=device)
#         else:
#             # normal computation
#             dists = torch.einsum('ni,ij,nj->n', coords, inv_cov, coords).reshape(num_samples, num_samples)
#             gaussian = torch.exp(-0.5 * dists)
#             gaussian = gaussian / (gaussian.max() + 1e-6)

#         # Notes:
#         # instead, make a set of samples on the plane that relate to the number of xy positions needed to be sampled for gaussian
#         # sigmas = sigmas.clamp(min=1e-6).view(N, 1, 1)  # prevent div by zero

#         # get screen center
#         cx, cy = proj[i]
#         offscreen = ((cx < 0) | (cx >= W) | (cy < 0) | (cy >= H))
#         if offscreen:
#             gaussian = torch.zeros((num_samples, num_samples), device=device)
#             #cx, cy = K[0, 2], K[1, 2] 

#         cx = torch.clamp(cx, 0, W - 1).long()
#         cy = torch.clamp(cy, 0, H - 1).long()

#         # compute image region to blend into
#         half = num_samples // 2
#         x0, y0 = max(cx - half, 0), max(cy - half, 0)
#         x1, y1 = min(cx + half, W), min(cy + half, H)

#         # compute corresponding gaussian region
#         px0 = x0 - (cx - half)
#         py0 = y0 - (cy - half)
#         px1 = px0 + (x1 - x0)
#         py1 = py0 + (y1 - y0)

#         invalid_patch = (x1 <= x0) or (y1 <= y0)

#         if invalid_patch:
#             height = max(y1 - y0, 1)
#             width = max(x1 - x0, 1)
#             alpha_patch = torch.zeros((height, width), device=device)
#             color_patch = torch.zeros((3, height, width), device=device)
#         else:
#             alpha_patch = gaussian[py0:py1, px0:px1] * opacities[i]
#             alpha_patch = alpha_patch.clamp(0.0, 1.0)
#             color_patch = colors[i].view(3, 1, 1) * alpha_patch

#         # blend into canvas
#         # extract patch (detached copy for safety)
#         image_patch = image[:, y0:y1, x0:x1].clone()
#         alpha_patch_current = alpha[:, y0:y1, x0:x1].clone()

#         # blend image and alpha
#         new_image_patch = image_patch * (1 - alpha_patch) + color_patch
#         new_alpha_patch = alpha_patch_current + (1 - alpha_patch_current) * alpha_patch.unsqueeze(0)
#         # new_alpha_patch = alpha_patch_current + alpha_patch

#         # write back updated region (safe if not reused later)
#         image[:, y0:y1, x0:x1] = new_image_patch
#         alpha[:, y0:y1, x0:x1] = new_alpha_patch

#     # composite final image with background
#     image = image + background.to(device).view(3, 1, 1) * (1 - alpha.clamp(0, 1))
#     image = image.clamp(0, 1)

#     print(f"total skipped points: {skipped_count}")
#     # save the output
#     folder = f"renders/image_{image_id:04d}" if image_id is not None else "renders"
#     os.makedirs(folder, exist_ok=True)
#     filename = os.path.join(folder, f"render_{frame_id:04d}.png")
#     vutils.save_image(image, filename)
#     print(f"saved image to {filename}")

#     return image

# def render(camera, model, frame_id, image_id=None, background=torch.tensor([1.0, 1.0, 1.0])):
#     skipped_count = 0
#     device = model.get_xyz().device
#     dtype = model.get_xyz().dtype

#     # H, W = camera['height'], camera['width']
#     H, W = camera['height'] // 2, camera['width'] // 2
#     K = camera['intrinsics']
#     T = camera['extrinsics']

#     image = torch.zeros((3, H, W), dtype=torch.float32, device=device)
#     alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device)

#     xyz = model.get_xyz()
#     opacities = model.get_opacity()
#     colors = model.get_color()
#     scalings = model.get_scaling()
#     rotations = model.get_rotation()
#     background = background.to(device=device, dtype=dtype)

#     ones = torch.ones((xyz.shape[0], 1), device=device)
#     xyz_hom = torch.cat([xyz, ones], dim=1)
#     xyz_cam = (T @ xyz_hom.t()).t()[:, :3]

#     z_min = 1e-2
#     in_front = xyz_cam[:, 2] > z_min
#     xyz_cam = xyz_cam[in_front]
#     colors = colors[in_front]
#     opacities = opacities[in_front]
#     scalings = scalings[in_front]
#     rotations = rotations[in_front]

#     proj = (K @ xyz_cam.t()).t()
#     proj = proj[:, :2] / proj[:, 2:]

#     num_samples = 86
#     grid_std = 3.0
#     coords_range = torch.linspace(-grid_std, grid_std, steps=num_samples, device=device)
#     xv = coords_range.view(1, -1).expand(num_samples, num_samples)
#     yv = coords_range.view(-1, 1).expand(num_samples, num_samples)
#     coords = torch.stack([xv, yv], dim=-1).reshape(-1, 2).to(device=device, dtype=dtype)

#     yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
#     screen_coords = torch.stack([xx, yy], dim=0).float()  # [2, H, W]

#     for i in range(xyz_cam.shape[0]):
#         if i % 500 == 0:
#             print(f"Rendering point {i}/{proj.shape[0]}")

#         sx = F.softplus(scalings[i][0]) + 1e-4
#         sy = F.softplus(scalings[i][1]) + 1e-4
#         cov2D_i = project_gaussian(sx, sy, rotations[i])
#         cov2D_i = cov2D_i + 1e-5 * torch.eye(2, device=device, dtype=dtype)

#         # ---- Differentiable "continue" ----
#         if torch.any(torch.isnan(cov2D_i)) or torch.any(torch.isinf(cov2D_i)):
#             skipped_count += 1
#             continue
#         # instead of skipping invalid gaussians -> nullify them with zero weights
#         # is_invalid = torch.any(torch.isnan(cov2D_i)) or torch.any(torch.isinf(cov2D_i))
#         # inv_cov = torch.inverse(cov2D_i).to(device=device,dtype=dtype) if not is_invalid else torch.eye(2, device=device, dtype=dtype)
#         # opacity_i = opacities[i] if not is_invalid else torch.tensor(0.0, device=device, dtype=dtype)
#         # -----------------------------------

#         inv_cov = torch.inverse(cov2D_i).to(device=device,dtype=dtype)

#         mu = proj[i]  
#         mu = mu.view(2, 1, 1)

#         # Compute offset from center
#         delta = screen_coords - mu  
#         delta = delta.permute(1, 2, 0)  

#         # Mahalanobis distance per pixel: delta^T @ inv_cov @ delta
#         dists = torch.einsum('...i,ij,...j->...', delta, inv_cov, delta).to(device=device,dtype=dtype)
#         gaussian = torch.exp(-0.5 * dists).to(device=device,dtype=dtype)
#         gaussian = gaussian / (gaussian.max() + 1e-8)  # [H, W]

#         #alpha_patch = gaussian * opacity_i
#         alpha_patch = gaussian * opacities[i]
#         color_patch = colors[i].view(3, 1, 1) * alpha_patch.unsqueeze(0)

#         image = image * (1 - alpha_patch.unsqueeze(0)) + color_patch
#         alpha = alpha + (1 - alpha) * alpha_patch.unsqueeze(0)

#         torch.cuda.empty_cache()

#     image = image + background.view(3, 1, 1) * (1 - alpha.clamp(0, 1))
#     image = image.clamp(0, 1)

#     print(f"total skipped points: {skipped_count}")
#     folder = f"renders/image_{image_id:04d}" if image_id is not None else "renders"
#     os.makedirs(folder, exist_ok=True)
#     filename = os.path.join(folder, f"render_{frame_id:04d}.png")
#     vutils.save_image(image, filename)
#     print(f"saved image to {filename}")

#     return image



