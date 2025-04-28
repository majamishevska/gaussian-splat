import torch
import torch.nn.functional as F
import torchvision.utils as vutils
import os

def render(camera, model, background=torch.tensor([0, 0, 0]), frame_id=0):
    # get image height and width
    #H, W = image_size
    H, W = (512,512)

    # get device from model tensors
    device = model.get_xyz().device

    # initialize rgb image and alpha channel
    image = torch.zeros((3, H, W), dtype=torch.float32, device=device)
    alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device)

    # camera matrices
    K = camera['intrinsics'][:3, :3]
    T = camera['extrinsics']

    # get parameters from the model
    xyz = model.get_xyz()               # [N, 3]
    colors = model.get_color()          # [N, 3]
    opacities = model.get_opacity()     # [N]
    sizes = model.get_scaling()         # [N, 3]

    # loop through each gaussian point
    for i in range(xyz.shape[0]):
        pos_world = xyz[i]
        pos_cam = (T @ torch.cat([pos_world, torch.tensor([1.], device=device)]))[:3]

        if pos_cam[2] <= 0:
            continue

        proj = (K @ pos_cam).detach()
        u = int(proj[0] / proj[2])
        v = int(proj[1] / proj[2])

        if 0 <= u < W and 0 <= v < H:
            size = sizes[i].mean().item()
            radius = max(1, int(size * 10))
            patch_size = radius * 2 + 1

            y, x = torch.meshgrid(torch.arange(patch_size), torch.arange(patch_size), indexing='ij')
            y = y - radius
            x = x - radius

            dist2 = (x**2 + y**2).float()
            sigma = size * 5
            gaussian = torch.exp(-dist2 / (2 * sigma**2))
            gaussian = gaussian / gaussian.max()

            cx = min(W - radius, max(radius, u))
            cy = min(H - radius, max(radius, v))
            x0, x1 = cx - radius, cx + radius + 1
            y0, y1 = cy - radius, cy + radius + 1

            alpha_patch = gaussian * opacities[i]
            color_patch = colors[i].view(3, 1, 1) * alpha_patch

            image[:, y0:y1, x0:x1] = image[:, y0:y1, x0:x1] * (1 - alpha_patch) + color_patch
            alpha[:, y0:y1, x0:x1] = alpha[:, y0:y1, x0:x1] + alpha_patch

    image = image + background.to(device).view(3, 1, 1) * (1 - alpha.clamp(0, 1))
    image = image.clamp(0, 1)

    # save the output
    save_path = "renders"
    os.makedirs(save_path, exist_ok=True)
    filename = os.path.join(save_path, f'render_{frame_id:04d}.png')
    vutils.save_image(image, filename)
    print(f"saved image to {filename}")

    return image
