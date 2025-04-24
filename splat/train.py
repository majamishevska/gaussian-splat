from scene.gaussian_model import GaussianModel
from utils.loss_utils import l1_loss
import torch

def dummy_renderer(xyz, scaling, colors, opacity, camera_params):
    weighted = colors * opacity
    return weighted.sum(dim=0).unsqueeze(0)

def main():
    #dummy point cloud (N=5)
    N = 5
    points = torch.rand((N, 3))
    colors = torch.rand((N, 3))
    rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N)  
    opa = torch.full((N, 1), -2.2) 

    model = GaussianModel(points, colors, rot, opa)

    #dummy dataset and gt 
    dummy_camera = None
    target_opacity = torch.full((N, 1), 0.2)
    dummy_image = (colors * target_opacity).sum(dim=0).unsqueeze(0).detach()

    def training_step(model, num_steps=10):
        optimizer = model.optimizer
        for i in range(num_steps):
            optimizer.zero_grad()
            rendered = dummy_renderer(model.get_xyz(), model.get_scaling(), model.get_color(), model.get_opacity(), dummy_camera)
            loss = l1_loss(rendered, dummy_image)
            loss.backward()
            optimizer.step()
            print(f"Step {i} — Loss: {loss.item():.4f}")

    training_step(model)

if __name__ == "__main__":
    main()