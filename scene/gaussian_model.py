import torch
from utils.general_utils import build_scaling_rotation, strip_symmetric
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation

class GaussianModel:

    def setup(self):
        def setup_covariance(scaling, rotation, scaling_modifier):
            cov = build_scaling_rotation(scaling_modifier*scaling, rotation)
            cov = cov@cov.transpose(1,2)
            sym = strip_symmetric(cov)
            return sym


        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = setup_covariance

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

        def setup_optimizer():
            self.optimizer = torch.optim.Adam([
                {'params': self.xyz, 'lr': 1e-2},
                {'params': self.colors, 'lr': 1e-2},
                {'params': self.scaling, 'lr': 1e-3},
                {'params': self.opacity, 'lr': 1e-3}
            ])


    def __init__(self, points, colors, rot, opa):
        self.xyz = torch.nn.Parameter(points, requires_grad=True)
        self.colors = torch.nn.Parameter(colors, requires_grad=True)
        self.rot = torch.nn.Parameter(rot, requires_grad=True)
        self.opacity = torch.nn.Parameter(opa, requires_grad=True)
        self.scaling = torch.nn.Parameter(torch.zeros(points.shape[0], 3), requires_grad=True)

        self.setup()
        self.setup_optimizer()

    def training_step(self, camera_params, images, renderer):
        rendered = renderer(self.get_xyz(), self.get_scaling(), self.get_color(), self.get_opacity(), camera_params)
        loss = torch.nn.functional.mse_loss(rendered, images)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return loss.item()

    def get_covariance(self, scaling_modifier=1.0):
        return self.covariance_activation(self.get_scaling(), scaling_modifier, self.rot)

    def dummy_renderer(xyz, scaling, colors, opacity, camera_params):
        #summing the RGB colors as a single pixel for sanity check
        return colors.mean(dim=0).unsqueeze(0)


    def get_xyz(self):
        return self.xyz

    def get_color(self):
        return self.colors

    def get_scaling(self):
        return torch.exp(self.scaling) 

    def get_opacity(self):
        return torch.sigmoid(self.opacity)
    

