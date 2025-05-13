import torch
import numpy as np
from utils.graphics_utils import BasicPointCloud
import torch.nn as nn
import torch
import numpy as np
from scipy.spatial import cKDTree

#all commented out code referring to features_rest is for spherical harmonics that were not added
class GaussianModel(nn.Module):
    '''Sets up covariance, optimizer, initializes the required properties with init 
    ''' 

    ''' We use a higher learning rate for coordinates, because, to quote James,
    "moving points around is very hard" '''
    def setup_optimizer(self):
        self.optimizer = torch.optim.Adam([
            {'params': self.xyz, 'lr': 1e-2},
            {'params': self.colors, 'lr': 1e-3},
            {'params': self.scaling, 'lr': 1e-3},
            {'params': self.opacity, 'lr': 1e-3},
            {'params': self.rotation, 'lr': 1e-3},
            #{'params': self.features_rest, 'lr': 1e-3},  
        ])

    ''' Uses the point cloud to initialize trainable parameters. If unavailable, intializes from other params'''
    def __init__(self, pcd: BasicPointCloud, points=None, colors=None, rot=None, opa=None, device=None):
        super().__init__()
        device = device
        # self.setup()
        
        if pcd is not None:
            self.create_from_pcd(pcd)

        #from earlier, when we had not set up pointcloud loading
        else:
            self.xyz = torch.nn.Parameter(points.to(device), requires_grad=True)
            self.colors = torch.nn.Parameter(colors.to(device), requires_grad=True)
            self.rotation = torch.nn.Parameter(rot.to(device), requires_grad=True)
            self.opacity = torch.nn.Parameter(opa.to(device), requires_grad=True)
            self.scaling = torch.nn.Parameter(torch.zeros(points.shape[0], 3, device=device), requires_grad=True)

        self.setup_optimizer()

    '''below are functions that return each parameter (after activation for scaling and opacity) '''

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
    def create_from_pcd(self, pcd: BasicPointCloud):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        points = torch.tensor(np.asarray(pcd.points)).float().to(device)
        color = torch.tensor(np.asarray(pcd.colors)).float().to(device)

        N = points.shape[0] #the number of points

        color = color.unsqueeze(2) #in case we want spherical harmonics, this is the format we need it in
        #features_rest = torch.zeros((N,3,15), device=device)

        adaptive_scales = estimate_adaptive_scales(points) 
        adaptive_scales = adaptive_scales * 0.1  #changed to 0.1 from 0.5
        #adaptive scales lowered because of strange square like gaussians
        adaptive_scales = torch.clamp(adaptive_scales, min=0.003, max=0.05)
        #scales = adaptive_scales.repeat(1, 3)  
        scales = adaptive_scales * torch.rand((N, 3), device=device) * 2.0  
        # adds some variation to scale for better traiing


        rots = torch.randn((N, 4), device=device, dtype=torch.float32) * 0.01  
        rots[:,0] += 1.0 
        rots = torch.nn.functional.normalize(rots, dim=-1)  

        opacity = torch.full((N,1), 1.0, device=device)

        self.xyz = torch.nn.Parameter(points.requires_grad_(True))
        self.colors = torch.nn.Parameter(color.requires_grad_(True))
        #self.features_rest = torch.nn.Parameter(features_rest.requires_grad_(True))
        self.scaling = torch.nn.Parameter(scales.requires_grad_(True))
        self.rotation = torch.nn.Parameter(rots.requires_grad_(True))
        self.opacity = torch.nn.Parameter(opacity.requires_grad_(True))

        # self.max_radii2D = torch.zeros((N,), device=device)

        return self.xyz, self.colors

def estimate_adaptive_scales(points, k=8):
    """
    returns average distance between a point and its nearest neighbors for scaling initialization
    """
    points_np = points.cpu().numpy() #need to use numpy from the cpu for the ckdtree
    tree = cKDTree(points_np) #creates the tree
    dists, _ = tree.query(points_np, k=k+1)  #gets the distances for k points (+1 to account for self)

    mean_dist = np.mean(dists[:, 1:], axis=1)  #gets the mean of the distances and excludes self
    mean_dist = torch.tensor(mean_dist, device=points.device).unsqueeze(1) #converts back into a tensor, attaches to cuda and adds dimension

    return mean_dist

