# Copyright 2019 Image Analysis Lab, German Center for Neurodegenerative Diseases (DZNE), Bonn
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
import time

import numpy as np
import torch
from torch.utils.data import Dataset

from DISCUSseg.data_loader import data_utils as du
from DISCUSseg.utils import logging
from DISCUSseg.data_loader.data_utils import read_bvecs, read_bvals
logger = logging.getLogger(__name__)
import nibabel as nib
import psutil
import yacs.config



class DiffusionDatasetCollector():
    """Builds per-subject paths and brain-slice indices for one mode/plane.

    Used by TrainValDataset. On __init__ it picks the active plane's label
    template and walks each subject's label volume to compute which slices
    contain enough brain to train on. assemble() then loads everything from
    disk into preallocated arrays and returns a dict of stacked tensors.
    """

    def __init__(
            self,
            mode: str,
            config: yacs.config.CfgNode,
    ):


        logger.info("Initializing collector object ...")
        self.mode = mode
        assert self.mode in ["train", "val"]
        
        self.plane = config.DATA.PLANE
        assert self.plane in ["axial", "coronal", "sagittal"]
      
        if mode == "train":
            self.subject_ids = [str(x) for x in config.PARTICIPANT_IDS.TRAIN]
        else:
            self.subject_ids = [str(x) for x in config.PARTICIPANT_IDS.VAL]
        
        restrict_subjects = config.DATA.RESTRICT_SUBJECTS
        assert type(restrict_subjects) == int
        
        if restrict_subjects:
            self.subject_ids = self.subject_ids[:restrict_subjects]
            
        assert (config.DATA.B0_SLICES-1) % 2 == 0
        self.offset = config.DATA.B0_SLICES // 2
        self.num_dwi = config.DATA.NUM_DWI
        self.nb_channels = (config.DATA.B0_SLICES + config.DATA.NUM_DWI)
        self.img_edge_length = config.DATA.IMG_EDGE_LENGTH

        if self.plane == "sagittal":
            self.weights_template = config.DATA.WEIGHTS_SAG
            self.labels_template = config.DATA.LABELS_SAG
        else:
            self.weights_template = config.DATA.WEIGHTS_AXI_COR
            self.labels_template = config.DATA.LABELS_AXI_COR

        # Slice indices: for each subject, determine which slices along the active plane
        # have enough label voxels to be worth training on.
        plane_axis = du.PLANE_AXIS[self.plane]
        self.slice_indices = {
            sid: du.slice_indices_from_labels(
                np.array(nib.load(self.labels_template.format(sid)).dataobj),
                plane_axis,
            )
            for sid in self.subject_ids
        }

        self.images_template = config.DATA.INPUT_IMGDATA
        self.mask_template = config.DATA.MASK
        self.bvecs_template = config.DATA.BVECS
        self.bvals_template = config.DATA.BVALS


    def assemble(self):
        """Load every subject's data into stacked, preallocated arrays.

        For each subject: loads meanb0 + DWIs + label + weights + mask, restricts
        to brain-bearing slices along the active plane, builds the thickslice stack
        (mean b0 slice with one neighbor to each side plus dwi slice for each frame), 
        and writes the result into the preallocated dataset-wide arrays.
        Returns one dict with all stacked arrays plus subject ids and the (legacy
        constant) per-sample zoom array.
        """
        start_time = time.time()
        image_paths = [[x.format(subject_id) for x in self.images_template] for subject_id in self.subject_ids]
        label_paths = [self.labels_template.format(subject_id) for subject_id in self.subject_ids]
        weights_paths = [self.weights_template.format(subject_id) for subject_id in self.subject_ids]

        mask_paths = [self.mask_template.format(subject_id) for subject_id in self.subject_ids]
        bvecs_paths = [self.bvecs_template.format(subject_id) for subject_id in self.subject_ids]
        bvals_paths = [self.bvals_template.format(subject_id) for subject_id in self.subject_ids]

        assert len(image_paths) == len(label_paths) == len(weights_paths)

        total_length = sum(len(self.slice_indices[subject_id]) for subject_id in self.subject_ids)

        images_dataset = np.empty((total_length, self.nb_channels, self.img_edge_length, self.img_edge_length), dtype=np.uint8)
        labels_dataset = np.empty((total_length, self.img_edge_length, self.img_edge_length), dtype=np.int16)
        weights_dataset = np.empty((total_length, self.img_edge_length, self.img_edge_length), dtype=np.float16)

        masks_dataset = np.empty((total_length, self.img_edge_length, self.img_edge_length), dtype=np.uint8)
        bvecs_dataset = np.empty((total_length, 3, self.num_dwi), dtype=np.float16)
        bvals_dataset = np.empty((total_length, 1, self.num_dwi), dtype=np.float16)

        counter = 0

        for idx, subject_id in enumerate(self.subject_ids):

            logger.info("Loading subject {} / {} with memory {}/{}".format(idx+1, len(self.subject_ids), int(psutil.virtual_memory()[3]/1024**3), int(psutil.virtual_memory()[0]/1024**3)))

            # Load as uint8 (input is pre-normalized)
            mean_b0_image = np.array(nib.load(image_paths[idx][0]).dataobj, dtype=np.uint8)
            if len(mean_b0_image.shape) == 3: mean_b0_image = np.expand_dims(mean_b0_image, axis=3)
            assert (np.isfinite(mean_b0_image) == False).sum() == 0
            affine = nib.load(image_paths[idx][0]).affine
            assert nib.aff2axcodes(affine) == ('L', 'A', 'S'), "Orientation is not LAS, Please check ..."
               
            dwi_images = np.array(nib.load(image_paths[idx][1]).dataobj, dtype=np.uint8)
            assert dwi_images.shape[3] == self.num_dwi
            assert (np.isfinite(dwi_images) == False).sum() == 0
            affine = nib.load(image_paths[idx][1]).affine
            assert nib.aff2axcodes(affine) == ('L', 'A', 'S'), "Orientation is not LAS, Please check ..."
              
            aseg = np.array(nib.load(label_paths[idx]).dataobj)
            weights = nib.load(weights_paths[idx]).get_fdata().astype(np.float16)

            mask = np.array(nib.load(mask_paths[idx]).dataobj)

            indices = self.slice_indices[subject_id]
            plane_axis = du.PLANE_AXIS[self.plane]
            origs_thick = du.build_thick_slices_4d(mean_b0_image, dwi_images, plane_axis, indices, self.offset)
            aseg = du.select_plane_3d(aseg, plane_axis, indices)
            weights = du.select_plane_3d(weights, plane_axis, indices)
            mask = du.select_plane_3d(mask, plane_axis, indices)

            counter_new = counter+origs_thick.shape[0]

            images_dataset[counter:counter_new, ...] = origs_thick
            labels_dataset[counter:counter_new, ...] = aseg
            weights_dataset[counter:counter_new, ...] = weights

            bvals = read_bvals(bvals_paths[idx])
            assert bvals.shape[1] == self.num_dwi
            bvecs = read_bvecs(bvecs_paths[idx])
            assert bvecs.shape[1] == self.num_dwi

            masks_dataset[counter:counter_new, ...] = mask
            bvecs_dataset[counter:counter_new, ...] = np.stack((counter_new-counter)*[bvecs], axis=0)
            bvals_dataset[counter:counter_new, ...] = np.stack((counter_new-counter)*[bvals], axis=0)

            counter = counter_new


        logger.info("Assembled the {} dataset with {} subjects in {} minutes ...".format(self.mode, len(self.subject_ids), int((time.time()-start_time)/60)))


        # NOTE on the trailing `np.ones((N, 2))` array (per-sample voxel zooms):
        # FastSurferVINN's input interpolation layer accepts a per-sample
        # `scale_factor` so it can train at mixed resolutions. This fork is
        # single-resolution (LAS, isotropic, 256-cropped), so we feed a constant
        # zoom of 1.0 in both x and y for every sample. The chain
        # (zooms -> _get_scale_factor -> "scale_factors" batch key -> model) is
        # preserved so the architecture stays a drop-in match for upstream
        # FastSurferVINN; reviving multi-resolution training only requires
        # reading the actual zooms from `nib.load(...).header.get_zooms()`
        # here instead of returning ones.
        return {
            "images": images_dataset,
            "bvecs": bvecs_dataset,
            "bvals": bvals_dataset,
            "masks": masks_dataset,
            "weights": weights_dataset,
            "labels": labels_dataset,
            "subjects": self.subject_ids,
            "zooms": np.ones((images_dataset.shape[0], 2)),
        }


class TestDataset(Dataset):
    """In-memory wrapper for inference over one subject's slices.

    Constructed by loader.get_dataloader(..., mode='test') after the caller
    has already loaded the subject's images/mask/bvecs/bvals. __getitem__
    returns a dict (image, bvecs, bvals, mask, scale_factors) — no labels
    or weights since there's no ground truth at inference time.
    """

    def __init__(self, images, masks, bvecs, bvals, transforms=None):

        self.images = images
        self.bvecs = bvecs
        self.bvals = bvals
        self.masks = masks
        # zooms hardcoded to 1.0 — see comment in DiffusionDatasetCollector.assemble()
        self.zooms = np.ones((images.shape[0], 2))
        self.count = len(self.images)
        self.transforms = transforms

    def __getitem__(self, index):

        # These are all input images, b=0 and DWIs
        img = self.images[index]
        scale_factor = self.zooms[index]

        mask = self.masks[index]

        if self.transforms is not None:

            img = np.transpose(img, (1,2,0)) # channels last

            tx_sample = self.transforms(
                {
                    "img": img,
                    "scale_factor": scale_factor,
                    "mask": mask
                }
            )

            img = tx_sample["img"] # channels last
            img = torch.permute(img, (2,0,1)) # channels first
            scale_factor = tx_sample["scale_factor"]
            mask = tx_sample["mask"]

        bvecs = self.bvecs[index]
        bvals = self.bvals[index]

        return {
                "image": img,
                "bvecs": bvecs,
                "bvals": bvals,
                "mask": mask,
                "scale_factors": scale_factor
            }


    def __len__(self):
        return self.count


class TrainValDataset(Dataset):
    """Stacked train/val slices for diffusion segmentation.

    Wraps DiffusionDatasetCollector to load all subjects' meanb0 + DWI
    thickslices, labels, weights, masks, and per-subject bvecs/bvals into
    preallocated arrays. __getitem__ returns a dict ready for the model
    (image, bvecs, bvals, mask, labels, weights, scale_factors).
    """

    def __init__(self, mode, cfg, transforms=None):

        self.base_res = cfg.MODEL.BASE_RES
        start = time.time()
        dset = DiffusionDatasetCollector(mode=mode, config=cfg)
        collected = dset.assemble()
        self.images = collected["images"]
        self.bvecs = collected["bvecs"]
        self.bvals = collected["bvals"]
        self.masks = collected["masks"]
        self.weights = collected["weights"]
        self.labels = collected["labels"]
        self.subjects = collected["subjects"]
        self.zooms = collected["zooms"]
        self.count = len(self.images)
        self.transforms = transforms
        logger.info("Successfully loaded {} data with plane {} in {:.3f} seconds".format(
                self.count, cfg.DATA.PLANE, time.time()-start))

    def _get_scale_factor(self, img_zoom):
        """Per-sample scale factor for FastSurferVINN's input interpolation layer.

        Currently a no-op constant: `img_zoom` is always `[1.0, 1.0]` (see
        DiffusionDatasetCollector.assemble()) and `base_res` defaults to 1.0,
        so the result is `[1.0, 1.0]` for every sample. Kept for parity with
        upstream FastSurferVINN and to leave a clean hook for multi-resolution
        training.
        """
        scale = self.base_res / img_zoom
        return scale

    def __getitem__(self, index):

        # These are all input images, b=0 and DWIs
        img = self.images[index] # channels first
        label = self.labels[index] # channels first
        weight = self.weights[index]
        scale_factor = self._get_scale_factor(self.zooms[index])


        if self.transforms is not None:

            img = np.transpose(img, (1,2,0)) # channels last
            mask = self.masks[index]
            tx_sample = self.transforms(
                {
                    "img": img,
                    "label": label,
                    "weight": weight,
                    "scale_factor": scale_factor,
                    "mask": mask
                }
            )

            img = tx_sample["img"] # channels last
            img = torch.permute(img, (2,0,1)) # channels first
            label = tx_sample["label"]
            weight = tx_sample["weight"]
            mask = tx_sample["mask"]
            scale_factor = tx_sample["scale_factor"]

        return {
            "image": img,
            "bvecs": self.bvecs[index],
            "bvals": self.bvals[index],
            "mask": mask,
            "labels": label,
            "weights": weight,
            "scale_factors": scale_factor,
        }

    def __len__(self):
        return self.count
