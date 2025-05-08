import torch
import numpy as np
from utils.general_utils import build_scaling_rotation, strip_symmetric
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from utils.graphics_utils import BasicPointCloud
from utils.sh_utils import RGB2SH
from plyfile import PlyData
import torch.nn as nn
import torch
import numpy as np
from scipy.spatial import cKDTree

class GaussianModel(nn.Module):
    '''Sets up covariance, optimizer, initializes the required properties with init 
    ''' 

    def setup_optimizer(self):
        self.optimizer = torch.optim.Adam([
            {'params': self.xyz, 'lr': 1e-2},
            {'params': self.colors, 'lr': 1e-3},
            {'params': self.scaling, 'lr': 1e-3},
            {'params': self.opacity, 'lr': 1e-3},
            {'params': self.rotation, 'lr': 1e-3},
            #{'params': self.features_rest, 'lr': 1e-3},  
        ])

    def replace_tensor_to_optimizer(self):
        self.optimizer = torch.optim.Adam([
            {'params': self.xyz, 'lr': 1e-2},
            {'params': self.colors, 'lr': 1e-3},
            {'params': self.scaling, 'lr': 1e-3},
            {'params': self.opacity, 'lr': 1e-3},
            {'params': self.rotation, 'lr': 1e-3},
            #{'params': self.features_rest, 'lr': 1e-3}, 
        ])


    def setup(self):

        #uses the build_scaling_rotation from utils and some other calculations to initialize a covariance matrix
        def setup_covariance(scaling, rotation, scaling_modifier):
            cov = build_scaling_rotation(scaling_modifier * scaling, rotation) #s@r which gives oriented ellipse in space
            print(f"scaled oriented rotation matrix shape: {cov.shape}")
            cov = cov @ cov.transpose(1, 2) #ensures symmetry and non-negativity
            sym = strip_symmetric(cov) #throws away 3 elements to make a 6 element covariance matrix
            return sym

        #the various activation functions for each parameter
        self.covariance_activation = setup_covariance
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize

    ''' Uses the point cloud to initialize trainable parameters. If unavailable, intializes from other params'''
    def __init__(self, pcd: BasicPointCloud, points=None, colors=None, rot=None, opa=None, device=None):
        super().__init__()
        device = device
        self.setup()
        
        if pcd is not None:
            points_np = np.asarray(pcd.points)
            min_bound = points_np.min(axis=0)
            max_bound = points_np.max(axis=0)
            scene_extent = np.linalg.norm(max_bound - min_bound)
            spatial_lr_scale = 1.0 / scene_extent

            self.create_from_pcd(pcd, cam_info=None, spatial_lr_scale=spatial_lr_scale)

        #from earlier, when we had not set up pointcloud loading
        else:
            self.xyz = torch.nn.Parameter(points.to(device), requires_grad=True)
            self.colors = torch.nn.Parameter(colors.to(device), requires_grad=True)
            self.rotation = torch.nn.Parameter(rot.to(device), requires_grad=True)
            self.opacity = torch.nn.Parameter(opa.to(device), requires_grad=True)
            self.scaling = torch.nn.Parameter(torch.zeros(points.shape[0], 3, device=device), requires_grad=True)

        self.setup_optimizer()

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

    def get_rotation(self):
        return self.rotation
    
    # def get_features_rest(self):
    #     return self.features_rest


    ''' Creates the trainable parameters from the provided point cloud '''
    def create_from_pcd(self, pcd: BasicPointCloud, cam_info=None, spatial_lr_scale=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        points = torch.tensor(np.asarray(pcd.points)).float().to(device)
        color = torch.tensor(np.asarray(pcd.colors)).float().to(device)
        #fused_color = RGB2SH(fused_color)

        N = points.shape[0]

        color = color.unsqueeze(2)
        #features_rest = torch.zeros((N,3,15), device=device)

        adaptive_scales = estimate_adaptive_scales(points) 
        adaptive_scales = adaptive_scales * 0.1  #0.5 is adjustable param
        adaptive_scales = torch.clamp(adaptive_scales, min=0.003, max=0.05)
        #scales = adaptive_scales.repeat(1, 3)  
        scales = adaptive_scales * torch.rand((N, 3), device=device) * 2.0  # adds some variation to scale


        rots = torch.randn((N, 4), device=device, dtype=torch.float32) * 0.01  
        rots[:,0] += 1.0 
        rots = torch.nn.functional.normalize(rots, dim=-1)  

        opacity = torch.full((N,1), 1.0, device=device)
        #-3.5 is used because after sigmoid it gives 0.3

        self.xyz = torch.nn.Parameter(points.requires_grad_(True))
        self.colors = torch.nn.Parameter(color.requires_grad_(True))
        #self.features_rest = torch.nn.Parameter(features_rest.requires_grad_(True))
        self.scaling = torch.nn.Parameter(scales.requires_grad_(True))
        self.rotation = torch.nn.Parameter(rots.requires_grad_(True))
        self.opacity = torch.nn.Parameter(opacity.requires_grad_(True))

        self.max_radii2D = torch.zeros((N,), device=device)

        return self.xyz, self.colors

def estimate_adaptive_scales(points, k=8):
    """
    returns average distance between a point and its nearest neighbors for scaling initialization
    """
    points_np = points.cpu().numpy()
    tree = cKDTree(points_np)
    dists, _ = tree.query(points_np, k=k+1)  #(N, k+1)

    mean_dist = np.mean(dists[:, 1:], axis=1)  #(N,)
    mean_dist = torch.tensor(mean_dist, device=points.device).unsqueeze(1)  # (N, 1)

    return mean_dist

