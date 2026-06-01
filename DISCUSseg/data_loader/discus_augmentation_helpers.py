# -*- coding: utf-8 -*-
#
# Portions of this file are derived from PyTorch3D
# (https://github.com/facebookresearch/pytorch3d), used under the BSD-3-Clause
# license. The full PyTorch3D copyright and license text is reproduced in
# THIRD_PARTY_LICENSES at the repository root.
#
# Vendored from pytorch3d/transforms/rotation_conversions.py (code unchanged):
#   - quaternion_raw_multiply
#   - quaternion_invert
#   - quaternion_apply
#
# Original to this project:
#   - rotate_batch  (uniform random rotation per Shoemake 1992, batch interface)

import torch
import warnings
warnings.filterwarnings("ignore")

def quaternion_raw_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Multiply two quaternions.
    Usual torch rules for broadcasting apply.
    Args:
        a: Quaternions as tensor of shape (..., 4), real part first.
        b: Quaternions as tensor of shape (..., 4), real part first.
    Returns:
        The product of a and b, a tensor of quaternions shape (..., 4).
    """
    aw, ax, ay, az = torch.unbind(a, -1)
    bw, bx, by, bz = torch.unbind(b, -1)
    ow = aw * bw - ax * bx - ay * by - az * bz
    ox = aw * bx + ax * bw + ay * bz - az * by
    oy = aw * by - ax * bz + ay * bw + az * bx
    oz = aw * bz + ax * by - ay * bx + az * bw
    return torch.stack((ow, ox, oy, oz), -1)


def quaternion_invert(quaternion: torch.Tensor) -> torch.Tensor:
    """
    Given a quaternion representing rotation, get the quaternion representing
    its inverse.
    Args:
        quaternion: Quaternions as tensor of shape (..., 4), with real part
            first, which must be versors (unit quaternions).
    Returns:
        The inverse, a tensor of quaternions of shape (..., 4).
    """

    scaling = torch.tensor([1, -1, -1, -1], device=quaternion.device)
    return quaternion * scaling

def quaternion_apply(quaternion: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    """
    Apply the rotation given by a quaternion to a 3D point.
    Usual torch rules for broadcasting apply.
    Args:
        quaternion: Tensor of quaternions, real part first, of shape (..., 4).
        point: Tensor of 3D points of shape (..., 3).
    Returns:
        Tensor of rotated points of shape (..., 3).
    """
    if point.size(-1) != 3:
        raise ValueError(f"Points are not in 3D, {point.shape}.")
    real_parts = point.new_zeros(point.shape[:-1] + (1,))
    point_as_quaternion = torch.cat((real_parts, point), -1)
    out = quaternion_raw_multiply(
        quaternion_raw_multiply(quaternion, point_as_quaternion),
        quaternion_invert(quaternion),
    )
    return out[..., 1:]


def rotate_batch(x, pi, antipodal=False):

    """
    :param x: (batch_size, 3, number_dwis)
    :param pi: math.pi wrapped in torch.tensor mapped to device
    :param antipodal:
    :return: rotated vectors of shape (batch_size, 3, number_dwis)
    """

    # rotation ~unif(S³) according to Shoemake (1992)
    u,v,w = torch.rand(size=(3, x.shape[0]), device=x.device)
    sqrtum1 = torch.sqrt(1-u).to(x.device)
    sqrtu = torch.sqrt(u).to(x.device)
    quat = torch.stack(1*[torch.stack([sqrtu*torch.cos(2*pi*w),
                     sqrtum1*torch.sin(2*pi*v),
                     sqrtum1*torch.cos(2*pi*v),
                     sqrtu*torch.sin(2*pi*w)], dim=1)], dim=1)
    if not antipodal:
        return torch.transpose(quaternion_apply(quat, torch.transpose(x,1,2)), 1,2)
    else:
        return torch.cat([torch.transpose(quaternion_apply(quat, torch.transpose(x, 1, 2)), 1, 2), torch.transpose(quaternion_apply(quat, torch.transpose(-x, 1, 2)), 1, 2)], dim=0)
