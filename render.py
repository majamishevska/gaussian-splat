import torch
import torch.nn.functional as F
import torchvision.utils as vutils
import os

def render(camera, model, background=torch.tensor([0, 0, 0]), frame_id=0):
    device = model.get_xyz().device

    H, W = camera['height'], camera['width']
    K = camera['intrinsics']
    T = camera['extrinsics']

    # initialize rgb image and alpha channel
    image = torch.zeros((3, H, W), dtype=torch.float32, device=device)
    alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device)

    # get parameters from the model
    xyz = model.get_xyz()                # (N, 3)
    colors = model.get_color()            # (N, 3, 1)
    opacities = model.get_opacity()       # (N, 1)
    sizes = model.get_scaling()           # (N, 3)

    # 1. Transform to camera coordinates
    ones = torch.ones((xyz.shape[0], 1), device=device)
    xyz_hom = torch.cat([xyz, ones], dim=1)
    xyz_cam = (T @ xyz_hom.t()).t()[:, :3]

    # Keep points in front
    in_front = xyz_cam[:, 2] > 0
    xyz_cam = xyz_cam[in_front]
    colors = colors[in_front]
    opacities = opacities[in_front]
    sizes = sizes[in_front]

    # 2. Project to screen
    proj = (K @ xyz_cam.t()).t()
    proj = proj[:, :2] / proj[:, 2:]

    # Keep points inside screen
    in_screen = (proj[:, 0] >= 0) & (proj[:, 0] < W) & (proj[:, 1] >= 0) & (proj[:, 1] < H)
    proj = proj[in_screen]
    xyz_cam = xyz_cam[in_screen]
    colors = colors[in_screen]
    opacities = opacities[in_screen]
    sizes = sizes[in_screen]

    N = xyz_cam.shape[0]

    if N == 0:
        print("No points inside screen. Skipping rendering.")
        return image

    # 3. Prepare 2D patches
    patch_radius = 15  # half of patch size
    patch_size = patch_radius * 2 + 1

    # Create a coordinate grid for patch
    y_grid, x_grid = torch.meshgrid(
        torch.arange(-patch_radius, patch_radius + 1, device=device),
        torch.arange(-patch_radius, patch_radius + 1, device=device),
        indexing='ij'
    )
    dist2 = (x_grid**2 + y_grid**2).float()  # (patch_size, patch_size)

    # 4. Compute per-point Gaussian

    #Line 65 is flaky
    #size of gaussian meant to be fixed, not scaled based on depth

    mean_size = sizes.mean(dim=1)  # (N,)
    sigmas = mean_size * xyz_cam[:, 2] * 2.0  # (N,) #meshgrid on 71 will slow this down
    #instead, make a set of samples on the plane that relate to the number of xy positions needed to be sampled for gaussian
    sigmas = sigmas.clamp(min=1e-6).view(N, 1, 1)  # prevent div by zero

    gaussians = torch.exp(-dist2.unsqueeze(0) / (2 * sigmas**2))  # (N, patch_size, patch_size)
    gaussians = gaussians / gaussians.view(N, -1).amax(dim=1, keepdim=True).unsqueeze(-1)

    # 5. Color and Alpha patches
    colors = colors.squeeze(2)  # (N, 3)
    alpha_patches = gaussians * opacities.view(N, 1, 1)  # (N, patch_size, patch_size)
    color_patches = colors.view(N, 3, 1, 1) * alpha_patches.unsqueeze(1)  # (N, 3, patch_size, patch_size)

    # 6. Where to splat
    cx = proj[:, 0]
    cy = proj[:, 1]
    cx = cx.round().long()
    cy = cy.round().long()

    # Compute bounding boxes
    x0 = cx - patch_radius
    x1 = cx + patch_radius + 1
    y0 = cy - patch_radius
    y1 = cy + patch_radius + 1

    # 7. Filter patches that go completely out of bounds
    valid = (x1 > 0) & (x0 < W) & (y1 > 0) & (y0 < H)
    x0 = x0[valid]
    x1 = x1[valid]
    y0 = y0[valid]
    y1 = y1[valid]
    color_patches = color_patches[valid]
    alpha_patches = alpha_patches[valid]

    N_valid = x0.shape[0]
    if N_valid == 0:
        print("No valid points after bounds check.")
        return image

    # 8. Batch splatting
    for i in range(N_valid):
        x0_i, x1_i = x0[i], x1[i]
        y0_i, y1_i = y0[i], y1[i]

        patch_x0 = max(0, -x0_i) #functions must be differentiable, no min and max
        patch_y0 = max(0, -y0_i)
        patch_x1 = patch_x0 + min(x1_i, W) - max(x0_i, 0)
        patch_y1 = patch_y0 + min(y1_i, H) - max(y0_i, 0)

        img_x0 = max(0, x0_i)
        img_y0 = max(0, y0_i)
        img_x1 = min(W, x1_i)
        img_y1 = min(H, y1_i)

        color_patch_cropped = color_patches[i, :, patch_y0:patch_y1, patch_x0:patch_x1]
        alpha_patch_cropped = alpha_patches[i, patch_y0:patch_y1, patch_x0:patch_x1]

        image_patch = image[:, img_y0:img_y1, img_x0:img_x1]
        image[:, img_y0:img_y1, img_x0:img_x1] = image_patch * (1 - alpha_patch_cropped) + color_patch_cropped

        alpha_patch = alpha[:, img_y0:img_y1, img_x0:img_x1]
        alpha[:, img_y0:img_y1, img_x0:img_x1] = alpha_patch + alpha_patch_cropped

    # 9. Final composition with background
    image = image + background.to(device).view(3, 1, 1) * (1 - alpha.clamp(0, 1))
    image = image.clamp(0, 1)

    # Save the output
    save_path = "renders"
    os.makedirs(save_path, exist_ok=True)
    filename = os.path.join(save_path, f'render_{frame_id:04d}.png')
    vutils.save_image(image, filename)
    print(f"Saved image to {filename}")

    return image


#use 1000 larger gaussians rather than more and sharper ones 
#need to have a gaussian covering each pixel; need coverage over image
