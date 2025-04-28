import torch
import torch.nn.functional as F
import torchvision.utils as vutils
import os

def render(camera, model, background=torch.tensor([0, 0, 0]), frame_id=0):
    
    # get image height and width
    #H, W = image_size
    # get device from model tensors
    device = model.get_xyz().device
    # camera matrices

    camera_info = camera[1]  # Get the entry with ID=1
    camera_input = {
        'intrinsics': build_intrinsics(camera_info, device),
        'extrinsics': build_extrinsics(device)
    }

    H, W = camera_info['height'], camera_info['width']

    K = camera_input['intrinsics']
    T = camera_input['extrinsics']

    # initialize rgb image and alpha channel
    image = torch.zeros((3, H, W), dtype=torch.float32, device=device)
    alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device)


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

            # center in image coordinates
            cx, cy = u, v

            # patch range
            x0 = cx - radius
            x1 = cx + radius + 1
            y0 = cy - radius
            y1 = cy + radius + 1


            alpha_patch = gaussian * opacities[i]
            color_patch = colors[i].view(3, 1, 1) * alpha_patch
            # how much we are outside the image
            patch_x0 = max(0, -x0)
            patch_y0 = max(0, -y0)
            patch_x1 = patch_x0 + min(x1, W) - max(x0, 0)
            patch_y1 = patch_y0 + min(y1, H) - max(y0, 0)

            # clamp image region
            x0 = max(0, x0)
            y0 = max(0, y0)
            x1 = min(W, x1)
            y1 = min(H, y1)

            # crop patches
            alpha_patch_cropped = alpha_patch[patch_y0:patch_y1, patch_x0:patch_x1]
            color_patch_cropped = color_patch[:, patch_y0:patch_y1, patch_x0:patch_x1]

            image[:, y0:y1, x0:x1] = image[:, y0:y1, x0:x1] * (1 - alpha_patch_cropped) + color_patch_cropped
            alpha[:, y0:y1, x0:x1] = alpha[:, y0:y1, x0:x1] + alpha_patch_cropped

    image = image + background.to(device).view(3, 1, 1) * (1 - alpha.clamp(0, 1))
    image = image.clamp(0, 1)

    # save the output
    save_path = "renders"
    os.makedirs(save_path, exist_ok=True)
    filename = os.path.join(save_path, f'render_{frame_id:04d}.png')
    vutils.save_image(image, filename)
    print(f"saved image to {filename}")

    return image

def build_intrinsics(camera_info, device):
    fx, cx, cy, k1 = camera_info['params']
    K = torch.tensor([
        [fx, 0, cx],
        [0, fx, cy],
        [0, 0, 1]
    ], dtype=torch.float32, device=device)
    return K

def build_extrinsics(device):
    return torch.eye(4, dtype=torch.float32,device=device)