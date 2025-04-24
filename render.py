import torch
import torch.nn.functional as F
import torchvision.utils as vutils
import os

def render(camera, gaussians, image_size, background=torch.tensor([0, 0, 0]), save_path=None, frame_id=0):
    # get image height and width
    H, W = image_size

    # get device info from camera intrinsics (assumes they are already cuda or cpu)
    device = camera['intrinsics'].device

    # initialize empty rgb image (3 channels)
    image = torch.zeros((3, H, W), dtype=torch.float32, device=device)

    # alpha mask stores transparency
    alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device)

    # extract camera intrinsics (3x3 from top-left of 4x4) and full extrinsics (4x4)
    K = camera['intrinsics'][:3, :3]  # camera intrinsics matrix
    T = camera['extrinsics']          # camera world-to-camera matrix

    # loop over each gaussian point
    for g in gaussians:
        # convert world position to torch tensor
        pos_world = torch.tensor(g['position'], device=device).float()

        # apply camera extrinsics (4x4) to transform world -> camera space
        pos_cam = (T @ torch.cat([pos_world, torch.tensor([1.], device=device)]))[:3]

        # skip if point is behind the camera
        if pos_cam[2] <= 0:
            continue

        # project 3d point into 2d screen space using intrinsics
        proj = (K @ pos_cam).detach()  # result is [x, y, z] in image coords

        # divide by depth to get normalized screen coordinates
        u = int(proj[0] / proj[2])
        v = int(proj[1] / proj[2])

        # check if projected pixel is inside the image bounds
        if 0 <= u < W and 0 <= v < H:
            # estimate size of the gaussian splat in screen space
            radius = max(1, int(g['size'] * 10))  # very naive scaling factor
            patch_size = radius * 2 + 1          # square patch around center

            # create a grid around the patch center
            y, x = torch.meshgrid(torch.arange(patch_size), torch.arange(patch_size), indexing='ij')
            y = y - radius
            x = x - radius

            # compute squared distance from center
            dist2 = (x**2 + y**2).float()

            # turn distance into a gaussian falloff
            sigma = g['size'] * 5  # sigma controls softness
            gaussian = torch.exp(-dist2 / (2 * sigma**2))

            # normalize to max = 1 so alpha scales as expected
            gaussian = gaussian / gaussian.max()

            # clamp center of patch inside image borders
            cx = min(W - radius, max(radius, u))
            cy = min(H - radius, max(radius, v))

            # compute top-left and bottom-right patch corners
            x0, x1 = cx - radius, cx + radius + 1
            y0, y1 = cy - radius, cy + radius + 1

            # compute alpha patch (gaussian shape scaled by alpha)
            alpha_patch = gaussian * g['alpha']

            # multiply by color to get rgb values to add
            color_patch = torch.tensor(g['color'], device=device).view(3, 1, 1) * alpha_patch

            # alpha blending: accumulate weighted colors and alpha
            image[:, y0:y1, x0:x1] = image[:, y0:y1, x0:x1] * (1 - alpha_patch) + color_patch
            alpha[:, y0:y1, x0:x1] = alpha[:, y0:y1, x0:x1] + alpha_patch

    # blend the result with the background where alpha < 1
    image = image + background.view(3, 1, 1) * (1 - alpha.clamp(0, 1))

    image = image + background.view(3, 1, 1) * (1 - alpha.clamp(0, 1))
    image = image.clamp(0, 1)

    # if save_path is given, save the image
    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        filename = os.path.join(save_path, f'render_{frame_id:04d}.png')
        vutils.save_image(image, filename)
        print(f"saved image to {filename}")

    return image

# image = render(
#     camera=camera,
#     gaussians=gaussians,
#     image_size=(512, 512),
#     background=torch.tensor([1, 1, 1]),  # white bg
#     save_path="renders",                # folder to save into
#     frame_id=0                          # render_0000.png
# )
