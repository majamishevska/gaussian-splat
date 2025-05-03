import torch
import numpy as np
from utils.general_utils import build_scaling_rotation, strip_symmetric
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from utils.graphics_utils import BasicPointCloud
from utils.sh_utils import RGB2SH
from plyfile import PlyData
import torch.nn as nn

class GaussianModel(nn.Module):

#create_from_pcd then load_ply then replace_tensor_to_optimizer then 
#prune_optimizer, prune_points, car_tensors to optimizer, densification_postfix,
#densify_and_clone, densify_and_split, densify_and_prune, add_densification_stats
    
    '''Sets up covariance, optimizer, initializes the required properties with init 
    ''' 

    def setup(self, scaling, rotation, scaling_modifier):
=======
    def setup_optimizer(self):
        self.optimizer = torch.optim.Adam([
            {'params': self.xyz, 'lr': 1e-2},
            {'params': self.colors, 'lr': 1e-2},
            {'params': self.scaling, 'lr': 1e-3},
            {'params': self.opacity, 'lr': 1e-3}
        ])
        
    def setup(self):

        def setup_covariance(scaling, rotation, scaling_modifier):
            cov = build_scaling_rotation(scaling_modifier * scaling, rotation) #s@r which gives oriented ellipse in space
            print(f"scaled oriented rotation matrix shape: {cov.shape}")
            cov = cov @ cov.transpose(1, 2) #ensures symmetry and non-negativity
            sym = strip_symmetric(cov) #throws away 3 elements to make a 6 element covariance matrix
            return sym

        self.covariance_activation = setup_covariance
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize

        def setup_optimizer(self):
            self.optimizer = torch.optim.Adam([
                {'params': self.xyz, 'lr': 1e-2},
                {'params': self.colors, 'lr': 1e-2},
                {'params': self.scaling, 'lr': 1e-3},
                {'params': self.opacity, 'lr': 1e-3}
            ])
        
        setup_optimizer(self)
        setup_covariance(scaling, rotation, scaling_modifier)

    ''' Uses the point cloud to initialize trainable parameters. If unavailable, intializes from other params'''
    def __init__(self, pcd: BasicPointCloud, points=None, colors=None, rot=None, opa=None, device=None):
        super().__init__()
        device = device
        
        if pcd is not None:
            points_np = np.asarray(pcd.points)
            min_bound = points_np.min(axis=0)
            max_bound = points_np.max(axis=0)
            scene_extent = np.linalg.norm(max_bound - min_bound)
            spatial_lr_scale = 1.0 / scene_extent

            self.create_from_pcd(pcd, cam_info=None, spatial_lr_scale=spatial_lr_scale)
        else:
            self.xyz = torch.nn.Parameter(points.to(device), requires_grad=True)
            self.colors = torch.nn.Parameter(colors.to(device), requires_grad=True)
            self.rotation = torch.nn.Parameter(rot.to(device), requires_grad=True)
            self.opacity = torch.nn.Parameter(opa.to(device), requires_grad=True)
            self.scaling = torch.nn.Parameter(torch.zeros(points.shape[0], 3, device=device), requires_grad=True)
        
        self.setup(self.scaling, self.rotation, scaling_modifier=1.0)

    def get_covariance(self, scaling_modifier=1.0):
        return self.covariance_activation(self.get_scaling(), scaling_modifier, self.rot)

    def get_xyz(self):
        return self.xyz

    def get_color(self):
        return self.colors

    def get_scaling(self):
        return torch.exp(self.scaling)

    def get_opacity(self):
        return torch.sigmoid(self.opacity)
    
    #Added this just for render, fix implementation
    def get_rotation(self):
        return self.rotation

    ''' Creates the trainable parameters from the provided point cloud '''
    def create_from_pcd(self, pcd: BasicPointCloud, cam_info=None, spatial_lr_scale=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        points = torch.tensor(np.asarray(pcd.points)).float().to(device)
        color = torch.tensor(np.asarray(pcd.colors)).float().to(device)
        #fused_color = RGB2SH(fused_color)

        N = points.shape[0]

        color = color.unsqueeze(2)
        features_rest = torch.zeros((N,3,15), device=device)

        scales = torch.full((N,3), 0.01, device=device)

        rots = torch.zeros((N,), device=device)

        # rots = torch.zeros((N,4), device=device)
        # rots[:,0] = 1.0

        opacity = torch.full((N,1), -2.2, device=device)
        #-2.2 is used because after sigmoid it gives 0.1

        self.xyz = torch.nn.Parameter(points.requires_grad_(True))
        self.colors = torch.nn.Parameter(color.requires_grad_(True))
        self.features_rest = torch.nn.Parameter(features_rest.requires_grad_(True))
        self.scaling = torch.nn.Parameter(scales.requires_grad_(True))
        self.rotation = torch.nn.Parameter(rots.requires_grad_(True))
        self.opacity = torch.nn.Parameter(opacity.requires_grad_(True))

        self.max_radii2D = torch.zeros((N,), device=device)

        return self.xyz, self.colors


    def replace_tensor_to_optimizer(self):
        self.setup_optimizer()

    def prune_points(self, threshold=0.01):
        """Prune Gaussians with sigmoid (opacity) below a threshold."""
        with torch.no_grad():
            #computing opacity and masking
            opacity_vals = torch.sigmoid(self.opacity).squeeze()
            keep_mask = opacity_vals > threshold

            original_count = self.opacity.shape[0]
            remaining_count = keep_mask.sum().item()
            print(f"Pruning: Keeping {remaining_count} / {original_count} points (threshold={threshold})")

            def prune_param(param):
                return torch.nn.Parameter(param[keep_mask], requires_grad=True)

            self.xyz = prune_param(self.xyz)
            self.colors = prune_param(self.colors)
            self.features_rest = prune_param(self.features_rest)
            self.scaling = prune_param(self.scaling)
            self.rotation = prune_param(self.rotation)
            self.opacity = prune_param(self.opacity)
            self.max_radii2D = self.max_radii2D[keep_mask]

            self.replace_tensor_to_optimizer()



''' Helper function to load the model'''
def load_ply(self, path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    plydata = PlyData.read(path)
    vertex = plydata['vertex'].data

    xyz = torch.tensor(np.stack([vertex['x'], vertex['y'], vertex['z']], axis=-1), dtype=torch.float32, device=device)
    
    colors = torch.tensor(np.stack([vertex['f_dc_0'], vertex['f_dc_1'], vertex['f_dc_2']], axis=-1), dtype=torch.float32, device=device)
    colors = colors.unsqueeze(2) 

    scales = torch.tensor(np.stack([vertex['scale_0'], vertex['scale_1'], vertex['scale_2']], axis=-1), dtype=torch.float32, device=device)

    rots = torch.tensor(np.stack([vertex['rot_0'], vertex['rot_1'], vertex['rot_2'], vertex['rot_3']], axis=-1), dtype=torch.float32, device=device)

    opacity = torch.tensor(vertex['opacity'], dtype=torch.float32, device=device).unsqueeze(1)

    N = xyz.shape[0]
    features_rest = torch.zeros((N, 3, 15), device=device)  # assuming rest of SH features are 0

    self.xyz = torch.nn.Parameter(xyz.requires_grad_(True))
    self.colors = torch.nn.Parameter(colors.requires_grad_(True))
    self.features_rest = torch.nn.Parameter(features_rest.requires_grad_(True))
    self.scaling = torch.nn.Parameter(scales.requires_grad_(True))
    self.rotation = torch.nn.Parameter(rots.requires_grad_(True))
    self.opacity = torch.nn.Parameter(opacity.requires_grad_(True))

    self.max_radii2D = torch.zeros((N,), device=device)

    print(f"Loaded {N} points from {path}")

