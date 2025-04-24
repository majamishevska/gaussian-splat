from collections import namedtuple
import numpy as np
import struct

Camera = namedtuple("Camera", ["id", "model", "width", "height", "params"])
Image = namedtuple("Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"])

def qvec2rotmat(qvec):
    ...

def read_intrinsics_binary(path):
    ...
    return cameras

def read_extrinsics_binary(path):
    ...
    return images

def read_points3D_binary(path):
    ...
    return xyzs, rgbs, errors
