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

import os

# IMPORTS
import time
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import yacs.config
from torch.utils.data import DataLoader
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from DISCUSseg.models.discus import DISCUS
from DISCUSseg.data_loader.discus_preprocessing import preprocess_batch
from DISCUSseg.data_loader.dkt_labels import map_prediction_sagittal2full
from DISCUSseg.data_loader.evaluation_sampling_lookup import sampling_lookup
from DISCUSseg.data_loader import loader
from DISCUSseg.models.networks import build_model
from DISCUSseg.utils import logging

logger = logging.getLogger(__name__)

class Inference:
    """Model evaluation class to run inference using DISCUSseg.

    Attributes
    ----------
    permute_order : Dict[str, Tuple[int, int, int, int]]
        Permutation order for axial, coronal, and sagittal
    device : Optional[torch.device])
        Device specification for distributed computation usage.
    default_device : torch.device
        Default device specification for distributed computation usage.
    cfg : yacs.config.CfgNode
        Configuration Node
    model_parallel : bool
        Option for parallel run
    model : torch.nn.Module
        Neural network model
    model_name : str
        Name of the model
    alpha : Dict[str, float]
        Per-plane view-aggregation weights (coronal=0.4, axial=0.4, sagittal=0.2).
        Applied when accumulating per-plane predictions into the multi-view output.

    Methods
    -------
    setup_model
        Set up the initial model
    set_cfg
        Set configuration node
    to
        Moves and/or casts the parameters and buffers.
    load_checkpoint
        Load the checkpoint
    eval
        Evaluate predictions
    run
        Run the loaded model
    """

    permute_order: Dict[str, Tuple[int, int, int, int]]
    device: Optional[torch.device]
    default_device: torch.device

    def __init__(
        self,
        cfg: yacs.config.CfgNode,
        device: torch.device,
        ckpt: str = "",
        ckpt_discus: str = "",
        subsampling_name: Union[str, None] = None,
    ):
        """
        Construct Inference object.

        Parameters
        ----------
        cfg : yacs.config.CfgNode
            Configuration Node.
        device : torch.device
            Device specification for distributed computation usage.
        ckpt : str
            String or os.PathLike object containing the name to the checkpoint file (Default value = "").
        """
        # Set random seed from configs.
        np.random.seed(cfg.RNG_SEED)
        torch.manual_seed(cfg.RNG_SEED)
        self.cfg = cfg

        # Switch on denormal flushing for faster CPU processing
        # seems to have less of an effect on VINN than old CNN
        torch.set_flush_denormal(True)

        self.default_device = device

        # Options for parallel run
        self.model_parallel = (
            torch.cuda.device_count() > 1
            and self.default_device.type == "cuda"
            and self.default_device.index is None
        )

        # Initial model setup
        self.model = None
        self._model_not_init = None
        self.setup_model(cfg, device=self.default_device)
        self.model_name = self.cfg.MODEL.MODEL_NAME

        self.alpha = {
            "coronal": 0.4,
            "axial": 0.4,
            "sagittal": 0.2}
        self.permute_order = {
            "axial": (2, 0, 3, 1),
            "coronal": (2, 3, 0, 1),
            "sagittal": (0, 3, 2, 1),
        }

        # Initial checkpoint loading
        if ckpt:
            # this also moves the model to the para
            self.load_checkpoint(ckpt)

        # declare the discus model
        self.discus_model = DISCUS(cfg=cfg, encoder_only=True).to(self.device)

        # Initialize DISCUS
        checkpoint = torch.load(ckpt_discus, map_location='{}'.format(self.device))
        model_state = checkpoint["model_state"]

        # remove decoder keys (encoder-only checkpoint)
        model_state = {k: v for k, v in model_state.items() if "decoder" not in k}

        # strip "model.module." prefix (legacy DataParallel checkpoints); no-op if absent
        model_state = {
            k.replace("model.module.", "") if "model.module" in k else k: v
            for k, v in model_state.items()
        }

        self.discus_model.load_state_dict(model_state)
        logger.info("Initialized DISCUS from checkpoint {} ...".format(ckpt_discus))

        self.discus_prep = preprocess_batch(
            device=self.device,
            origin_augmentation=False,
            index_observation=True,
        )
        assert subsampling_name in sampling_lookup.keys()
        self.discus_prep.validation_indices = torch.tensor(sampling_lookup[subsampling_name])
        self.latent_dim = self.discus_model.latent_dim

        # Convention: first 3 channels are the non-diffusion (mean-b0 thick slices),
        # remaining channels are DWIs.
        self.non_diffusion_indices = [0, self.cfg.DATA.B0_SLICES]
        self.diffusion_indices = [self.cfg.DATA.B0_SLICES, self.cfg.DATA.B0_SLICES + self.cfg.DATA.NUM_DWI]
        nb_dwis = self.diffusion_indices[1] - self.diffusion_indices[0]
        assert nb_dwis > 0

    def setup_model(self, cfg=None, device: torch.device = None):
        """
        Set up the model.

        Parameters
        ----------
        cfg : yacs.config.CfgNode
            Configuration Node (Default value = None).
        device : torch.device
            Device specification for distributed computation usage. (Default value = None).
        """
        if cfg is not None:
            self.cfg = cfg
        if device is None:
            device = self.default_device

        # Set up model
        self._model_not_init = build_model(
            self.cfg
        )  # ~ model = DISCUSseg(params_network)
        self._model_not_init.to(device)
        self.device = None

    def set_cfg(self, cfg: yacs.config.CfgNode):
        """
        [MISSING].

        Parameters
        ----------
        cfg : yacs.config.CfgNode
            Configuration node.
        """
        self.cfg = cfg

    def to(self, device: Optional[torch.device] = None):
        """
        Move and/or cast the parameters and buffers.

        Parameters
        ----------
        device : Optional[torch.device]
            The desired device of the parameters and buffers in this module (Default value = None).
        """
        if self.model_parallel:
            raise RuntimeError(
                "Moving the model to other devices is not supported for multi-device models."
            )
        _device = self.default_device if device is None else device
        self.device = _device
        self.model.to(device=_device)

    def load_checkpoint(self, ckpt: Union[str, os.PathLike]):
        """
        Load the checkpoint and set device and model.

        Parameters
        ----------
        ckpt : Union[str, os.PathLike]
            String or os.PathLike object containing the name to the checkpoint file.
        """
        logger.info("Loading checkpoint {}".format(ckpt))

        self.model = self._model_not_init
        # If device is None, the model has never been loaded (still in random initial configuration)
        if self.device is None:
            self.device = self.default_device

        # workaround for mps (directly loading to map_location=mps results in zeros)
        device = self.device
        if self.device.type == "mps":
            self.model.to("cpu")
            device = "cpu"
        else:
            # make sure the model is, where it is supposed to be
            self.model.to(self.device)

        model_state = torch.load(ckpt, map_location=device)

        # strip "model.module." prefix (legacy DataParallel checkpoints); no-op for keys that don't have it
        model_state["model_state"] = {
            k.replace("model.module.", "") if "model.module" in k else k: v
            for k, v in model_state["model_state"].items()
        }

        self.model.load_state_dict(model_state["model_state"])

        # workaround for mps (move the model back to mps)
        if self.device.type == "mps":
            self.model.to(self.device)

        if self.model_parallel:
            self.model = torch.nn.DataParallel(self.model)

    def get_num_classes(self):
        """
        Return the number of classes.

        Returns
        -------
        int
            The number of classes.
        """
        return self.cfg.MODEL.NUM_CLASSES

    @torch.no_grad()
    def eval(
        self,
        init_pred: torch.Tensor,
        val_loader: DataLoader,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Perform prediction and inplace-aggregate views into pred_prob.

        Parameters
        ----------
        init_pred : torch.Tensor
            Initial prediction.
        val_loader : DataLoader
            Validation loader.
        out : Optional[torch.Tensor]
            Previous prediction tensor (Default value = None).

        Returns
        -------
        torch.Tensor
            Prediction probability tensor.
        """

        self.model.eval()
        self.discus_model.eval()

        # we should check here, whether the DataLoader is a Random or a SequentialSampler, but we cannot easily.
        if not isinstance(val_loader.sampler, torch.utils.data.SequentialSampler):
            logger.warning(
                "The Validation loader seems to not use the SequentialSampler. This might interfere with "
                "the assumed sorting of batches."
            )

        start_index = 0
        plane = self.cfg.DATA.PLANE
        target_shape = init_pred.shape

        if out is None:
            out = init_pred.detach().clone()

        with (logging_redirect_tqdm()):
            try:
                for batch_idx, batch in tqdm(enumerate(val_loader), total=len(val_loader), unit="batch"):

                    images = batch["image"].to(self.device).float()
                    scale_factors = batch["scale_factors"].to(self.device)

                    outer_mask = batch["mask"].to(self.device)
                    have_brain_voxels = (torch.ravel(batch["mask"]) > 0.5).any()
                    bvecs = batch["bvecs"].to(self.device).float()
                    bvals = batch["bvals"].to(self.device).float()

                    # Do some supporting ops
                    nb_batches, nb_dwis, first_spatial_dim, second_spatial_dim = images.shape

                    outer_mask_flattened = torch.ravel(outer_mask) > 0.5
                    non_diffusion_block = images[:, self.non_diffusion_indices[0]:self.non_diffusion_indices[1], ...]
                    diffusion_block = images[:, self.diffusion_indices[0]:self.diffusion_indices[1], ...]

                    # if values need to be predicted, do so
                    if have_brain_voxels:

                        # Prepare inputs for DISCUS
                        observation_bvecs, observation_bvals, signals, inner_mask, query_bvecs, query_bvals = self.discus_prep.compute(
                            bvecs, bvals, diffusion_block, outer_mask,
                            rotation=None, subsampling="fixed")

                        with torch.no_grad():

                            embeddings = self.discus_model(observation_bvecs, observation_bvals, signals, inner_mask)
                            embeddings = torch.clamp(embeddings, min=-1, max=1)

                        discus_embeddings = embeddings[...,0]

                        images_ = torch.zeros((nb_batches*first_spatial_dim*second_spatial_dim, self.latent_dim), device=self.device)
                        images_[outer_mask_flattened,:] = discus_embeddings
                        images_ = images_.reshape(nb_batches, first_spatial_dim, second_spatial_dim, self.latent_dim)
                        images_ = images_.permute(0,3,1,2) # pull latent to first dim
                    else:
                        images_ = torch.zeros((nb_batches, self.latent_dim, first_spatial_dim, second_spatial_dim), device=self.device)

                    images = torch.cat([non_diffusion_block, images_], dim=1)

                    pred = self.model(images, scale_factors)

                    batch_size = pred.shape[0]
                    end_index = start_index + batch_size

                    # sagittal needs label-space remap to full class set first (operates on (B, C, H, W))
                    if plane == "sagittal":
                        pred = map_prediction_sagittal2full(pred, num_classes=self.get_num_classes())

                    # common first permute: push classes to last dim -> (B, H, W, C)
                    pred = pred.permute((0, 2, 3, 1)).to(out.device)

                    # per-plane second permute + accumulate into the correct out slice
                    if plane == "coronal":
                        pred = pred.permute((1, 0, 2, 3))   # (B,H,W,C) -> (H,B,W,C)
                        out[:, start_index:end_index, :, :] += pred * self.alpha[plane]
                    elif plane == "axial":
                        pred = pred.permute((1, 2, 0, 3))   # (B,H,W,C) -> (H,W,B,C)
                        out[:, :, start_index:end_index, :] += pred * self.alpha[plane]
                    elif plane == "sagittal":
                        out[start_index:end_index, :, :, :] += pred * self.alpha[plane]

                    start_index = end_index

            except Exception:
                logger.exception(
                    "Exception in batch {} of {} inference.".format(batch_idx, plane)
                )
                raise
            else:
                logger.info(
                    "Inference on {} batches for {} successful".format(
                        batch_idx + 1, plane
                    )
                )
        return out

    @torch.no_grad()
    def run(self, init_pred, images, mask=None, bvecs=None, bvals=None, batch_size=None):

        """
        Run the loaded model on the data (T1) from orig_data and img_filename (for messages only)  with scale factors orig_zoom.

        Parameters
        ----------
        init_pred : torch.Tensor
            Initial prediction.
        img_filename : str
            Original image filename.
        out : Optional[torch.Tensor]
            Updated output tensor (Default = None).
        batch_size : int
            Batch size (Default = None).

        Returns
        -------
        torch.Tensor
            Prediction probability tensor.
        """

        # Set up DataLoader
        test_data_loader = loader.get_dataloader(self.cfg, mode="test", test_data=(images, mask, bvecs, bvals))

        # Run evaluation
        start = time.time()
        out = self.eval(init_pred, test_data_loader)
        time_delta = time.time() - start
        logger.info(
            f"{self.cfg.DATA.PLANE.capitalize()} inference finished in "
            f"{time_delta:0.4f} seconds"
        )

        return out
