import torch
from utils.general_utils import build_scaling_rotation

class GaussianModel:

    def setup_covariance(scaling, rotation, scaling_modifier):
        pass

    def __init__(self, points, colors, rot, opa):
        self.xyz = torch.nn.Parameters(points, requires_grads=True)
        self.colors = torch.nn.Parameters(colors, requires_grads=True)
        self.rot = torch.nn.Parameters(rot, requires_grads=True)
        self.opa = torch.nn.Parameters(opa, requires_grads=True)


    def get_xyz(self):
        return self.xyz

    def get_color(self):
        return self.features_dc

    def get_scaling(self):
        return torch.exp(self.scaling)  # ensures positive scale

    def get_opacity(self):
        return torch.sigmoid(self.opacity)