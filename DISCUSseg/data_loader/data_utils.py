# Copyright 2023 Image Analysis Lab, German Center for Neurodegenerative Diseases (DZNE), Bonn
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# IMPORTS
from typing import Optional, Union

import numpy as np
from numpy import typing as npt
import torch
from skimage.measure import label, regionprops
from scipy.ndimage import gaussian_filter
import nibabel as nib
from nibabel.filebasedimages import FileBasedHeader as _Header

from DISCUSseg.utils import logging

##
# Global Vars
##
SUPPORTED_OUTPUT_FILE_FORMATS = ["mgz", "nii", "nii.gz"]
LOGGER = logging.getLogger(__name__)

##
# Helper Functions
##


# Save image routine
def save_image(
        header_info: _Header,
        affine_info: npt.NDArray,
        img_array: npt.NDArray,
        save_as: str,
        dtype: Optional[npt.DTypeLike] = None
) -> None:
    """Save an image (nibabel MGHImage), according to the desired output file format.

    Supported formats are defined in supported_output_file_formats. Saves predictions to save_as

    Parameters
    ----------
    header_info : _Header
        image header information
    affine_info : npt.NDArray
        image affine information
    img_array : npt.NDArray
        an array containing image data
    save_as : str
        name under which to save prediction; this determines output file format
    dtype : Optional[npt.DTypeLike]
        image array type; if provided, the image object is explicitly set to match this type
         (Default value = None)

    """

    if not isinstance(save_as, str):
        save_as = str(save_as)
    assert any(
        save_as.endswith(file_ext) for file_ext in SUPPORTED_OUTPUT_FILE_FORMATS
    ), (
        "Output filename does not contain a supported file format ("
        + ", ".join(file_ext for file_ext in SUPPORTED_OUTPUT_FILE_FORMATS)
        + ")!"
    )

    mgh_img = None
    if save_as.endswith("mgz"):
        mgh_img = nib.MGHImage(img_array, affine_info, header_info)
    elif any(save_as.endswith(file_ext) for file_ext in ["nii", "nii.gz"]):
        mgh_img = nib.nifti1.Nifti1Pair(img_array, affine_info, header_info)

    if dtype is not None:
        mgh_img.set_data_dtype(dtype)

    if any(save_as.endswith(file_ext) for file_ext in ["mgz", "nii"]):
        nib.save(mgh_img, save_as)
    elif save_as.endswith("nii.gz"):
        # For correct outputs, nii.gz files should be saved using the nifti1 sub-module's save():
        nib.nifti1.save(mgh_img, save_as)


# Label mapping functions (to aparc (eval) and to label (train))
def map_label2aparc_aseg(
        mapped_aseg: torch.Tensor,
        labels: Union[torch.Tensor, npt.NDArray]
) -> torch.Tensor:
    """Perform look-up table mapping from sequential label space to LUT space.

    Parameters
    ----------
    mapped_aseg : torch.Tensor
        label space segmentation (aparc.DKTatlas + aseg)
    labels : Union[torch.Tensor, npt.NDArray]
        list of labels defining LUT space

    Returns
    -------
    torch.Tensor
        labels in LUT space

    """
    if isinstance(labels, np.ndarray):
        labels = torch.from_numpy(labels)
    labels = labels.to(mapped_aseg.device)
    return labels[mapped_aseg]


def split_cortex_labels(aparc: npt.NDArray) -> np.ndarray:

    """Split cortex labels to completely de-lateralize structures.

    Parameters
    ----------
    aparc : npt.NDArray
        anatomical segmentation and parcellation from network

    Returns
    -------
    np.ndarray
        re-lateralized aparc

    """
    # Post processing - Splitting classes
    # Quick Fix for 2026 vs 1026; 2029 vs. 1029; 2025 vs. 1025
    rh_wm = get_largest_cc(aparc == 41)
    lh_wm = get_largest_cc(aparc == 2)
    rh_wm = regionprops(label(rh_wm, background=0))
    lh_wm = regionprops(label(lh_wm, background=0))
    centroid_rh = np.asarray(rh_wm[0].centroid)
    centroid_lh = np.asarray(lh_wm[0].centroid)

    labels_list = np.array([
        1003,
        1006,
        1007,
        1008,
        1009,
        1011,
        1015,
        1018,
        1019,
        1020,
        1025,
        1026,
        1027,
        1028,
        1029,
        1030,
        1031,
        1034,
        1035])

    for label_current in labels_list:

        label_img = label(aparc == label_current, connectivity=3, background=0)

        for region in regionprops(label_img):

            if region.label != 0:  # To avoid background

                if np.linalg.norm(
                    np.asarray(region.centroid) - centroid_rh
                ) < np.linalg.norm(np.asarray(region.centroid) - centroid_lh):
                    mask = label_img == region.label
                    aparc[mask] = label_current + 1000

    # Quick Fixes for overlapping classes
    aseg_lh = gaussian_filter(
        1000 * np.asarray(aparc == 2, dtype=float), sigma=3
    )
    aseg_rh = gaussian_filter(
        1000 * np.asarray(aparc == 41, dtype=float), sigma=3
    )

    lh_rh_split = np.argmax(
        np.concatenate(
            (np.expand_dims(aseg_lh, axis=3), np.expand_dims(aseg_rh, axis=3)), axis=3
        ),
        axis=3,
    )

    # Problematic classes: 1026, 1011, 1029, 1019
    for prob_class_lh in [1011, 1019, 1026, 1029]:
        prob_class_rh = prob_class_lh + 1000
        mask_prob_class = (aparc == prob_class_lh) | (aparc == prob_class_rh)
        mask_lh = np.logical_and(mask_prob_class, lh_rh_split == 0)
        mask_rh = np.logical_and(mask_prob_class, lh_rh_split == 1)

        aparc[mask_lh] = prob_class_lh
        aparc[mask_rh] = prob_class_rh

    return aparc


def get_largest_cc(segmentation: npt.NDArray) -> np.ndarray:
    """Find the largest connected component of a binary segmentation.

    Helper for split_cortex_labels: used to isolate the dominant left/right
    white-matter blob before deriving a per-side cortical-label split centroid.

    Parameters
    ----------
    segmentation : npt.NDArray
        Binary segmentation array.

    Returns
    -------
    np.ndarray
        Binary mask of the largest connected component (excluding background).
    """
    labels = label(segmentation, connectivity=3, background=0)

    bincount = np.bincount(labels.flat)
    background = np.argmax(bincount)
    bincount[background] = -1

    largest_cc = labels == np.argmax(bincount)

    return largest_cc


# Plane convention: LAS volumes with spatial axes (L=0, A=1, S=2).
# A "plane" is the 2D slice perpendicular to one of these axes.
PLANE_AXIS = {"sagittal": 0, "coronal": 1, "axial": 2}


def build_thick_slices_4d(part1, part2, plane_axis, indices, offset):
    """Assemble a 4D LAS volume into per-slice (samples, channels, in1, in2) thick stacks.

    For each position s in `indices`, produces one sample whose channels are:
      - `2*offset + 1` thick slices of `part1` at s-offset..s+offset along `plane_axis`
      - all `part2` channels at slice s along `plane_axis`

    `part1` is reflect-padded along `plane_axis` internally, so edge indices
    (e.g. 0, N-1) are handled by reflection. Callers pass `indices` in the
    original (unpadded) coordinate system.

    Parameters
    ----------
    part1 : np.ndarray, shape (L, A, S, 1)
        Non-diffusion channel (mean b0) — gets thickened.
    part2 : np.ndarray, shape (L, A, S, C2)
        DWI channels — not thickened.
    plane_axis : int
        Spatial axis the plane is perpendicular to (0=sag, 1=cor, 2=ax).
    indices : 1D array of int
        Slice positions along plane_axis, in unpadded coords (must be in-bounds for part2).
    offset : int
        Thick-slice half-width (e.g. 1 for thickness=3).

    Returns
    -------
    np.ndarray, shape (samples, (2*offset+1) + C2, in1, in2)
        Where (in1, in2) are the two non-plane spatial axes in their original order.
    """
    pad_width = [(0, 0)] * 4
    pad_width[plane_axis] = (offset, offset)
    part1_padded = np.pad(part1, pad_width, mode="reflect")
    padded_indices = indices + offset
    part1_thick = np.stack(
        [np.take(part1_padded, padded_indices + j, axis=plane_axis) for j in range(-offset, offset + 1)],
        axis=0,
    )[..., 0]
    part2_chf = np.moveaxis(np.take(part2, indices, axis=plane_axis), -1, 0)
    origs_thick = np.concatenate([part1_thick, part2_chf], axis=0)
    return np.moveaxis(origs_thick, plane_axis + 1, 0)


def select_plane_3d(volume_3d, plane_axis, indices):
    """Select slices from a 3D LAS volume along `plane_axis`, samples first.

    Returns shape (samples, in1, in2) where (in1, in2) are the two non-plane
    spatial axes in their original order. Used for label/weight/mask arrays.
    """
    return np.moveaxis(np.take(volume_3d, indices, axis=plane_axis), plane_axis, 0)


def slice_indices_from_labels(labels_vol, plane_axis, threshold=50):
    """Pick slice indices along `plane_axis` whose cross-section has >threshold non-bg label voxels."""
    other_axes = tuple(i for i in (0, 1, 2) if i != plane_axis)
    return np.flatnonzero(np.sum(labels_vol, axis=other_axes) > threshold)


def read_bvals(path):
    """Read a bvals file into a (1, N) numpy array.

    Two formats are accepted:
    - FSL-style: a single line of whitespace-separated floats (one per measurement).
    - One-per-line: N lines, each holding a single integer b-value.

    Parameters
    ----------
    path : str
        Path to bvals file.

    Returns
    -------
    bvals : np.ndarray of shape (1, N)
        b-values; row-vector layout for downstream compatibility.
    """
    with open(path, "r") as f:
        bvals = f.readlines()
    # Two FSL-compatible layouts: all values on one whitespace-separated line, or one per line.
    if len(bvals) == 1:
        bvals = np.array([float(x) for x in bvals[0].split()])
    else:
        bvals = np.array([float(line.strip()) for line in bvals])
    if len(bvals.shape) == 1:
        bvals = np.expand_dims(bvals, axis=0)
    return bvals


def read_bvecs(path):
    """Read a FSL-style bvecs file into a (3, N) numpy array.

    The file is expected to be plain text with whitespace-separated floats
    (spaces and/or tabs). Layout may be 3 rows of N values or N rows of 3 values;
    the result is transposed to (3, N) if needed.

    Parameters
    ----------
    path : str
        Path to bvecs file.

    Returns
    -------
    bvecs : np.ndarray of shape (3, N)
        Diffusion direction vectors, one column per measurement.
    """
    with open(path, "r") as f:
        bvecs = np.array([[float(x) for x in line.split()] for line in f])
    if bvecs.shape[0] != 3 and bvecs.shape[1] == 3:
        bvecs = bvecs.T
    return bvecs
