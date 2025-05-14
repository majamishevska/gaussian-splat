import torch
import torch.nn.functional as F
import torchvision.utils as vutils
import os

DOWNSCALE = 10

'''Our render function takes in the torch-based Gaussian Model, camera parameters,
    a background color and current iteration. We then create a pixel mesh grid, 
    extract camera parameters to find the points in view of the camera,'''
def render(camera, model, image_id=None, background=torch.tensor([1.0, 1.0, 1.0]), iteration=0):
    device = model.get_xyz().device
    dtype = model.get_xyz().dtype
    H = camera['height'] // DOWNSCALE
    W = camera['width'] // DOWNSCALE
    K = camera['intrinsics'].clone()
    K[0, 0] /= DOWNSCALE  # fx
    K[1, 1] /= DOWNSCALE # fy 
    K[0, 2] /= DOWNSCALE # cx
    K[1, 2] /= DOWNSCALE # cy

    T = camera['extrinsics'].to(dtype=dtype, device=device)

    # Prepare pixel coordinate grid
    yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    pixel_coords = torch.stack([xx, yy], dim=-1).float()  

    image = torch.zeros((3, H, W), dtype=torch.float32, device=device)
    alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device)

    # Extract model parameters
    xyz = model.get_xyz()
    xyz_hom = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=1) # Adding ones to make homogenous
    xyz_cam = (T @ xyz_hom.t()).t()[:, :3] # Converting real coords to camera space using extrinsics matrix

    # Only use points in front of the camera
    in_front = xyz_cam[:, 2] > 1e-2
    xyz_cam = xyz_cam[in_front]

    # Project to image space
    # This is using what we learnt in homework 3, where we use intrinsics to transform 3d coords to 2d homogenous
    proj = (K @ xyz_cam.t()).t()  
    depth = proj[:, 2:3] # Extracting the z axis for depth 

    # Avoid division by tiny numbers or zero, clamp depth in differentiable way using softplus
    safe_depth = F.softplus(depth - 1e-3) + 1e-3
    proj = proj[:, :2] / safe_depth # Dividing by depth gives us 2d pixel locations 

    # Now filter attributes (must be AFTER in_front mask)
    opacities = model.get_opacity()[in_front]
    colors = model.get_color()[in_front]
    scalings = model.get_scaling()[in_front]
    rotations = model.get_rotation()[in_front]

    # We keep count of skipped gaussians to print at the end of a render
    skipped_count = 0

    
    for i in range(proj.shape[0]):
        mu = proj[i]  
        # Makes sure sx and sy are positive (and not too close to 0) in a differentiable way 
        sx = F.softplus(scalings[i][0]) + 1e-4
        sy = F.softplus(scalings[i][1]) + 1e-4

        try: #We call the project gaussian method and invert the covariance matrix for distance computation
            cov2D = project_gaussian(sx, sy, rotations[i]) + 1e-5 * torch.eye(2, device=device, dtype=dtype)
            inv_cov = torch.inverse(cov2D)
        except RuntimeError:
            # If there's an invalid cov matrix, skip and add to count
            skipped_count += 1
            continue
        # Calculates offset between gaussian center and each pixel
        delta = (pixel_coords - mu.view(1, 1, 2)).to(dtype=torch.float32)
        inv_cov = inv_cov.to(dtype=torch.float32)
        # Mahalanobis distance calcuoation
        dists = torch.einsum('hwk,kl,hwl->hw', delta, inv_cov, delta)
        
        gaussian = torch.exp(-0.5 * dists) # Gaussian radial basis
        alpha_patch = gaussian * opacities[i] # Calculates gaussian opacity
        color_patch = colors[i].view(3, 1, 1) * alpha_patch.unsqueeze(0) #Computes color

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

def project_gaussian(sx, sy, quat):
    """
    Projects a 3D Gaussian with anisotropic scaling (sx, sy) and quaternion rotation to 2D screen space.
    (assumes rotation only affects in-plane orientation!)
    """
    device = quat.device
    dtype = sx.dtype

    quat = F.normalize(quat, dim=0).to(dtype=dtype, device=device) # We should only have unit quarternions
    qw, qx, qy, qz = quat
    # Calcuations below convert 3D Gaussian rotation to 2D rotation format
    theta = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2)) 
    cos_theta = torch.cos(theta).to(dtype=dtype, device=device)
    sin_theta = torch.sin(theta).to(dtype=dtype, device=device)
    R = torch.stack([torch.stack([cos_theta, -sin_theta]),
                     torch.stack([sin_theta,  cos_theta]) ], dim=0)  
    S = torch.diag(torch.stack([sx ** 2, sy ** 2])).to(dtype=dtype, device=device)

    # Covariance matrix 
    cov = R @ S @ R.T

    return cov.to(device=device, dtype=dtype)

