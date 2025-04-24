import torch
import numpy as np
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
from utils.general_utils import PILtoTorch


#Camera stores intrinsics and extrinsics
#Camera type restricted to PINHOLE

class Camera:
    def __init__(self, K, W2C, C2W, resolution, device='gpu'):
        '''Camera class:
                - K: intrinsic matrix (3x3)
                - W2C: world to camera matrix (4x4)
                - C2W: camera to world matrix, inverse of W2C (4x4)
                - resolution: tuple of form (width, height)
                - device: gpu or cpu'''
        
        self.device = device
        self.resolution = resolution
        #Convert numpy input to torch tensor
        self.K = torch.tensor(K, dtype=torch.float32, device=device)      
        self.W2C = torch.tensor(W2C, dtype=torch.float32, device=device)  
        self.C2W = torch.tensor(C2W, dtype=torch.float32, device=device)  
        
    def get_projection_matrix(self):
        """
        Returns the 4x4 projection matrix: P = K [R|t]. This matrix allows for projection of 3D points into  camera's image plane. 
        """
        #Projection matrix has shape (3,4)

        #Includes rotation and translation from W2C
        P = self.K @ self.W2C[:3, :]
        #Append row to get 4x4 matrix 
        return torch.cat([P, torch.tensor([[0, 0, 0, 1]], device=self.device)], dim=0)  # (4,4)

    def get_camera_center(self):
        """
        Returns the camera center in world coordinates (3,)
        """
        return self.C2W[:3, 3]


