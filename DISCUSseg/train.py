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
from DISCUSseg.utils import logging, checkpoint as cp
logger = logging.getLogger(__name__)
import pprint
import time
import os
from collections import defaultdict
from typing import Union
import torch
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import yacs.config
import numpy as np
from tqdm import tqdm
from DISCUSseg.data_loader import loader
from DISCUSseg.models.networks import build_model
from DISCUSseg.models.optimizer import get_optimizer
from DISCUSseg.models.losses import get_loss_func
from DISCUSseg.utils.lr_scheduler import get_lr_scheduler
from DISCUSseg.utils.meters import Diff_Meter
from DISCUSseg.utils.metrics import iou_score, precision_recall
from DISCUSseg.utils.misc import update_num_steps
from DISCUSseg.models.discus import DISCUS
from DISCUSseg.data_loader.discus_preprocessing import preprocess_batch
import torch.nn as nn


def _debug_save(tensors, batch_idx, save_dir, name):
    """Capture-mode helper for the smoke harness — disabled by default.

    Saves a dict of tensors to ``<save_dir>/batch_<idx>_<name>.pt``. Used only
    when ``cfg.DEBUG.CAPTURE_TENSORS=True`` (off by default). The captured files
    are byte-compared against a reference set by ``smoke_test/train_capture.py``
    to confirm bit-exact reproducibility after code changes. Not part of normal
    training; safe to ignore unless you are running the smoke harness.
    """
    if not save_dir:
        return
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"batch_{batch_idx}_{name}.pt")
    torch.save(
        {k: v.detach().cpu() for k, v in tensors.items() if v is not None},
        path,
    )


class _CustomDataParallel(nn.Module):

    # Compact wrapper for module access:
    # https://stackoverflow.com/questions/50442000/dataparallel-object-has-no-attribute-init-hidden
    def __init__(self, model):
        super(_CustomDataParallel, self).__init__()
        self.model = nn.DataParallel(model).cuda()

    def forward(self, *input):
        return self.model(*input)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model.module, name)


class Trainer:
    """Trainer for the networks."""

    def __init__(self, cfg: yacs.config.CfgNode):
        """Construct Trainer object.

        Parameters
        ----------
        cfg : yacs.config.CfgNode
            Node of configs to be used

        """

        # Set random seed from configs.

        np.random.seed(cfg.RNG_SEED)
        torch.manual_seed(cfg.RNG_SEED)
        self.cfg = cfg
        self._debug_batch_counter = 0  # smoke-capture-only; unused unless cfg.DEBUG.CAPTURE_TENSORS=True

        # Create the checkpoint dir
        self.checkpoint_dir = cp.create_checkpoint_dir(cfg.LOG_DIR, cfg.EXPR_NUM)
        self.log_path = os.path.join(cfg.LOG_DIR, "logs", cfg.EXPR_NUM + ".log")
        logging.setup_logging(self.log_path)
        logger.info("Training with config:")
        logger.info(pprint.pformat(cfg))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Device: {}".format(self.device))
        self.model = build_model(cfg)

        # Parameters for the DISCUS model
        self.discus_pretrained = cfg.DISCUS_MODEL.PRETRAINED
        self.discus_single_task = cfg.DISCUS_MODEL.SINGLE_TASK
        self.discus_dual_task = cfg.DISCUS_MODEL.DUAL_TASK
        self.train_discus_from_epoch = cfg.DISCUS_MODEL.TRAIN_DISCUS_FROM_EPOCH

        self.query_fraction = cfg.DISCUS_MODEL.QUERY_FRACTION
        option_count = np.array([self.discus_single_task, self.discus_dual_task]).sum()
        assert option_count == 1, "Exactly one of DISCUS_MODEL.SINGLE_TASK / DUAL_TASK must be True."
        assert (self.cfg.DATA.B0_SLICES + self.cfg.DATA.NUM_DWI) > 3, "This fork always uses DISCUS; need DWIs (B0_SLICES + NUM_DWI > 3)."

        if self.discus_single_task:
            self.discus_model = DISCUS(cfg=cfg, encoder_only=True).to(self.device)
        else:
            self.discus_model = DISCUS(cfg=cfg, encoder_only=False).to(self.device)

        if self.discus_pretrained:

            pretrained_parameters_path = cfg.DISCUS_MODEL.PRETRAINED_INITIALIZE_FROM

            if pretrained_parameters_path is not None:

                # Initialize DISCUS
                checkpoint = torch.load(pretrained_parameters_path, map_location='{}'.format(self.device))
                logger.info(f"Initializing DISCUS from path {pretrained_parameters_path} ...")
                model_state = checkpoint["model_state_dict"]

                # remove decoder keys if encoder only
                if self.discus_single_task:
                    logger.info("Removing decoder parameters from checkpoint ...")
                    model_state = {k: v for k, v in model_state.items() if "decoder" not in k}

                # strip "model.module." prefix (legacy DataParallel checkpoints); no-op for keys that don't have it
                model_state = {
                    k.replace("model.module.", "") if "model.module" in k else k: v
                    for k, v in model_state.items()
                }

                self.discus_model.load_state_dict(model_state)
            else:
                raise ValueError("You have not specified pre-trained DISCUS weights ...")

        self.discus_prep = preprocess_batch(
            device=self.device,
            origin_augmentation=cfg.DISCUS_MODEL.ORIGIN_AUGMENTATION,
        )
        self.discus_prep.validation_indices = torch.tensor(cfg.DISCUS_MODEL.VALIDATION_INDICES)
        # Convention: first B0_SLICES channels are the non-diffusion (mean-b0 thick slices),
        # remaining channels are DWIs.
        self.non_diffusion_indices = [0, cfg.DATA.B0_SLICES]
        self.diffusion_indices = [cfg.DATA.B0_SLICES, cfg.DATA.B0_SLICES + cfg.DATA.NUM_DWI]
        nb_dwis = self.diffusion_indices[1] - self.diffusion_indices[0]
        self.latent_dim = self.discus_model.latent_dim

        logger.info("Using {} DWIs for DISCUS ...".format(nb_dwis))

        self.loss_func = get_loss_func(cfg)

        # Set up logger format
        self.a = "{}\t" * (cfg.MODEL.NUM_CLASSES - 2) + "{}"
        self.num_classes = cfg.MODEL.NUM_CLASSES

    def _run_discus(self, diffusion_block, bvecs, bvals, outer_mask, train_mode):
        """Run DISCUS encoder (+ decoder for dual-task recon loss).

        Returns
        -------
        embeddings : tensor — per-voxel latent codes from DISCUS encoder.
        loss_reconstruction : scalar tensor — DISCUS reconstruction MSE
            (only nonzero in dual-task training; otherwise torch.tensor(0)).
        """
        loss_reconstruction = torch.tensor(0)

        if self.discus_single_task:
            if train_mode:
                rotation = self.cfg.DISCUS_MODEL.SINGLE_TASK_ROTATION
                subsampling = self.cfg.DISCUS_MODEL.SINGLE_TASK_SUBSAMPLING
            else:
                rotation, subsampling = None, "fixed"

            observation_bvecs, observation_bvals, signals, inner_mask, _, _ = \
                self.discus_prep.compute(bvecs, bvals, diffusion_block, outer_mask,
                                rotation=rotation, subsampling=subsampling)
            if self.train_discus:
                embeddings = self.discus_model(observation_bvecs, observation_bvals, signals, inner_mask)
            else:
                with torch.no_grad():
                    embeddings = self.discus_model(observation_bvecs, observation_bvals, signals, inner_mask)
            # Clamp to DISCUS embedding domain [-1, 1] (guards against early-training extremes).
            embeddings = torch.clamp(embeddings, min=-1, max=1)

        elif self.discus_dual_task:
            if not self.train_discus:
                raise ValueError("Training disabled in dual mode. Have a look!")

            # 1. Encoder+decoder forward → reconstruction loss (train only).
            if train_mode:
                observation_bvecs, observation_bvals, signals, inner_mask, query_bvecs, query_bvals = \
                    self.discus_prep.compute(bvecs, bvals, diffusion_block, outer_mask,
                                    rotation="voxel", subsampling="voxel")

                _, predictions = self.discus_model(
                    observation_bvecs, observation_bvals, signals, inner_mask, query_bvecs, query_bvals)

                discus_predictions = predictions[:,0,:]
                signals = signals[:,0,:]
                inner_mask = inner_mask[:,0,:]

                if self.cfg.DISCUS_MODEL.ORIGIN_AUGMENTATION:
                    # pad reconstruction targets
                    one = torch.ones((signals.shape[0], 1), device=self.device)
                    signals = torch.cat([signals, one], dim=1)
                    one = torch.zeros((inner_mask.shape[0], 1), device=self.device, dtype=torch.bool)
                    inner_mask = torch.cat([inner_mask, one], dim=1)

                loss = (discus_predictions - signals) ** 2
                inner_mask_sum = inner_mask.sum()
                observation_loss = (loss * inner_mask).sum() / inner_mask_sum
                query_loss = (loss * ~inner_mask).sum() / (torch.numel(inner_mask)-inner_mask_sum)
                loss_reconstruction = self.query_fraction * query_loss + (1 - self.query_fraction) * observation_loss
                loss_reconstruction = loss_reconstruction.mean()

            # 2. Encoder forward → embeddings for FS.
            observation_bvecs, observation_bvals, signals, inner_mask, query_bvecs, query_bvals = \
                self.discus_prep.compute(bvecs, bvals, diffusion_block, outer_mask,
                                rotation=None, subsampling="slice" if train_mode else "fixed")

            embeddings, predictions = self.discus_model(
                observation_bvecs, observation_bvals, signals, inner_mask, query_bvecs, query_bvals)
            embeddings = torch.clamp(embeddings, min=-1, max=1)
            predictions.detach_()
            del predictions

        return embeddings, loss_reconstruction

    def get_segmentation_from_batch(self, batch, train_mode=True):

        """
        Structure:
        1. Load DWIs as images
        2. Restructure data into one dimensional, masked batches
        3. Generate latent codes asn reconstructions data with DISCUS
        4. Reassemble latent codes into images
        5. Generate segmentation with FastSurfer
        """


        images = batch["image"].to(self.device, non_blocking=True).float()
        scale_factors = batch["scale_factors"].to(self.device, non_blocking=True)
        loss_reconstruction = torch.tensor(0)

        # Smoke-capture: per-batch inputs dump. No-op unless cfg.DEBUG.CAPTURE_TENSORS=True (default False).
        if self.cfg.DEBUG.CAPTURE_TENSORS and self._debug_batch_counter < self.cfg.DEBUG.CAPTURE_MAX_BATCHES:
            _debug_save({
                "image": batch["image"],
                "scale_factors": scale_factors,
                "mask": batch.get("mask"),
                "bvecs": batch.get("bvecs"),
                "bvals": batch.get("bvals"),
                "labels": batch.get("labels"),
                "weights": batch.get("weights"),
            }, self._debug_batch_counter, self.cfg.DEBUG.CAPTURE_DIR, "inputs")

        outer_mask = batch["mask"].to(self.device, non_blocking=True)
        have_brain_voxels = (torch.ravel(batch["mask"]) == 1).any()

        bvecs = batch["bvecs"].to(self.device, non_blocking=True).float()
        bvals = batch["bvals"].to(self.device, non_blocking=True).float()

        # Do some supporting ops
        nb_batches, nb_dwis, first_spatial_dim, second_spatial_dim = images.shape
        outer_mask_flattened = torch.ravel(outer_mask) == 1
        non_diffusion_block = images[:, self.non_diffusion_indices[0]:self.non_diffusion_indices[1], ...]
        diffusion_block = images[:, self.diffusion_indices[0]:self.diffusion_indices[1], ...]

        # if values need to be predicted, do so
        if have_brain_voxels:
            embeddings, loss_reconstruction = self._run_discus(
                diffusion_block, bvecs, bvals, outer_mask, train_mode)
            discus_embeddings = embeddings[...,0]

            # Smoke-capture: per-batch DISCUS embedding dump. No-op unless CAPTURE_TENSORS=True.
            if self.cfg.DEBUG.CAPTURE_TENSORS and self._debug_batch_counter < self.cfg.DEBUG.CAPTURE_MAX_BATCHES:
                _debug_save({
                    "discus_embeddings": discus_embeddings,
                }, self._debug_batch_counter, self.cfg.DEBUG.CAPTURE_DIR, "discus")

            # --- 4. Reassemble latent codes into images
            images = torch.zeros((nb_batches*first_spatial_dim*second_spatial_dim, self.latent_dim), device=self.device)
            images[outer_mask_flattened,:] = discus_embeddings
            images = images.reshape(nb_batches, first_spatial_dim, second_spatial_dim, self.latent_dim)
            # resphape to (samples, channels, spatial1, spatial2)
            images = images.permute(0,3,1,2)
        else:
            images = torch.zeros((nb_batches, self.latent_dim, first_spatial_dim, second_spatial_dim), device=self.device)
        images = torch.cat([non_diffusion_block, images], dim=1)

        segmentation_prediction = self.model(images, scale_factors)

        # Smoke-capture: per-batch outputs dump. No-op unless CAPTURE_TENSORS=True.
        if self.cfg.DEBUG.CAPTURE_TENSORS and self._debug_batch_counter < self.cfg.DEBUG.CAPTURE_MAX_BATCHES:
            _debug_save({
                "fs_inputs": images,
                "segmentation_prediction": segmentation_prediction,
            }, self._debug_batch_counter, self.cfg.DEBUG.CAPTURE_DIR, "outputs")
            self._debug_batch_counter += 1

        return segmentation_prediction, outer_mask, images, loss_reconstruction


    def train(
            self,
            train_loader: loader.DataLoader,
            optimizer: torch.optim.Optimizer,
            scheduler: Union[None, CosineAnnealingWarmRestarts],
            train_meter: Diff_Meter,
            epoch
    ) -> None:

        """Train the network to the given training data.

        Parameters
        ----------
        train_loader : loader.DataLoader
            data loader for the training
        optimizer : torch.optim.optimizer.Optimizer
            optimizer for the training
        scheduler : Union[None, CosineAnnealingWarmRestarts]
            lr scheduler for the training
        train_meter : Diff_Meter
            Meter for the training
        epoch : int
            Current epoch index (0-based).
        
        """

        # Smoke-capture branch: keep models in eval() so BatchNorm stats stay frozen
        # during the bit-exact capture. Normal training takes the else branch.
        if self.cfg.DEBUG.CAPTURE_TENSORS:
            self.model.eval()
            self.discus_model.eval()
        else:
            self.model.train()
            self.discus_model.train()
        epoch_start = time.time()

        if epoch >= self.train_discus_from_epoch-1:
            self.train_discus = True
            self.discus_model.train()
            logger.info("Set train_discus = True")
        else:
            self.train_discus = False
            self.discus_model.eval()
            logger.info("Set train_discus = False")


        for curr_iter, batch in tqdm(enumerate(train_loader), total=len(train_loader)):

            optimizer.zero_grad()

            labels = batch["labels"].to(self.device, non_blocking=True)
            weights = batch["weights"].float().to(self.device, non_blocking=True)

            segmentation_prediction, _, _, loss_reconstruction = self.get_segmentation_from_batch(batch, train_mode=True)
            loss_segmentation_total, loss_segmentation_dice, loss_segmentation_ce = self.loss_func(segmentation_prediction, labels, weights)

            # Smoke-capture skips backward + optimizer.step so the capture run is forward-only.
            if not self.cfg.DEBUG.CAPTURE_TENSORS:
                # Backward the dual-task reconstruction loss separately (independent graph from segmentation).
                if loss_reconstruction.requires_grad:
                    loss_reconstruction.backward()
                loss_segmentation_total.backward()
                optimizer.step()

            # CosineAnnealingWarmRestarts steps every iteration until
            # SCHEDULER_FREEZE_AFTER_EPOCH; remaining epochs hold the LR constant for fine-tuning.
            if isinstance(scheduler, CosineAnnealingWarmRestarts) \
                    and epoch < self.cfg.OPTIMIZER.SCHEDULER_FREEZE_AFTER_EPOCH:
                scheduler.step(epoch + curr_iter / len(train_loader))

            current_lr = optimizer.param_groups[0]['lr']

            # 6. Update stats in loss meter per iteration
            train_meter.update_stats(segmentation_prediction.detach(),
                           labels.detach(), loss_segmentation_total.detach(), loss_segmentation_total.detach(),
                           loss_segmentation_dice.detach(), loss_segmentation_ce.detach(), loss_reconstruction.detach(), current_lr)
            train_meter.write_summary()

        train_meter.log_epoch(epoch)

        # Reset the train meter
        train_meter.reset()


        logger.info("Training epoch {} finished in {:.04f} seconds".format(epoch+1, time.time() - epoch_start))


    @torch.no_grad()
    def eval(
            self,
            val_loader: loader.DataLoader,
            optimizer: torch.optim.Optimizer,
            scheduler: Union[None, CosineAnnealingWarmRestarts],
            val_meter: Diff_Meter,
            epoch: int
    ) -> float:
        """Run one validation epoch and log metrics.

        Parameters
        ----------
        val_loader : loader.DataLoader
            DataLoader for the validation set.
        optimizer : torch.optim.Optimizer
            Optimizer (unused here but kept for API symmetry with train()).
        scheduler : Union[None, CosineAnnealingWarmRestarts]
            Unused at eval time; accepted for API symmetry.
        val_meter : Diff_Meter
            Meter that accumulates per-iteration metrics for this epoch.
        epoch : int
            Current epoch index (0-based).

        Returns
        -------
        float
            Mean IoU across non-background classes.
        """
        logger.info(f"Evaluating model at epoch {epoch+1}")
        self.model.eval()
        self.discus_model.eval()

        val_loss_total = defaultdict(float)
        val_loss_dice = defaultdict(float)
        val_loss_ce = defaultdict(float)

        ints_ = defaultdict(lambda: np.zeros(self.num_classes - 1))
        unis_ = defaultdict(lambda: np.zeros(self.num_classes - 1))
        miou = np.zeros(self.num_classes - 1)
        per_cls_counts_gt = defaultdict(lambda: np.zeros(self.num_classes - 1))
        per_cls_counts_pred = defaultdict(lambda: np.zeros(self.num_classes - 1))
        accs = defaultdict(
            lambda: np.zeros(self.num_classes - 1)
        )  # -1 to exclude background (still included in val loss)

        val_start = time.time()

        for curr_iter, batch in tqdm(enumerate(val_loader), total=len(val_loader)):


            labels = batch["labels"].to(self.device, non_blocking=True)
            weights = batch["weights"].float().to(self.device, non_blocking=True)

            segmentation_prediction, _, _, loss_reconstruction = self.get_segmentation_from_batch(batch, train_mode=False)

            loss_segmentation_total, loss_segmentation_dice, loss_segmentation_ce = self.loss_func(segmentation_prediction, labels, weights)

            sf = torch.unique(batch["scale_factors"].float())

            if len(sf) == 1:
                sf = sf.item()
                val_loss_total[sf] += loss_segmentation_total.item()
                val_loss_dice[sf] += loss_segmentation_dice.item()
                val_loss_ce[sf] += loss_segmentation_ce.item()
                if curr_iter == 0:
                    logger.info(f"Validation Output Shape: {segmentation_prediction.shape}")
                _, batch_output = torch.max(segmentation_prediction, dim=1)

                # Calculate iou_scores, accuracy and dice confusion matrix + sum over previous batches
                int_, uni_ = iou_score(batch_output, labels, self.num_classes)
                ints_[sf] += int_
                unis_[sf] += uni_

                tpos, pcc_gt, pcc_pred = precision_recall(
                    batch_output, labels, self.num_classes
                )
                accs[sf] += tpos
                per_cls_counts_gt[sf] += pcc_gt
                per_cls_counts_pred[sf] += pcc_pred

            val_meter.update_stats(segmentation_prediction.detach(),
                                   labels.detach(),
                                   loss_segmentation_total.detach(),
                                   loss_segmentation_total.detach(),
                                   loss_segmentation_dice.detach(),
                                   loss_segmentation_ce.detach(),
                                   loss_reconstruction.detach())
            val_meter.write_summary()

        logger.info(
            "Validation epoch {} finished in {:.04f} seconds".format(
                epoch+1, time.time() - val_start
            )
        )

        # Get final measures and log them
        for key in accs.keys():

            ious = ints_[key] / unis_[key]
            miou += ious

            val_loss_total[key] /= curr_iter + 1
            val_loss_dice[key] /= curr_iter + 1
            val_loss_ce[key] /= curr_iter + 1

            # Log metrics
            logger.info(
                "[Epoch {} stats]: SF: {}, MIoU: {:.4f}; "
                "Mean Recall: {:.4f}; "
                "Mean Precision: {:.4f}; "
                "Avg loss total: {:.4f}; "
                "Avg loss dice: {:.4f}; "
                "Avg loss ce: {:.4f}".format(
                    epoch+1,
                    key,
                    np.mean(ious),
                    np.mean(accs[key] / per_cls_counts_gt[key]),
                    np.mean(accs[key] / per_cls_counts_pred[key]),
                    val_loss_total[key],
                    val_loss_dice[key],
                    val_loss_ce[key],
                )
            )
            logger.info(self.a.format(*ious))

        mean_iou = np.mean(miou)
        val_meter.log_epoch(epoch, mean_iou)

        val_meter.reset()
        return mean_iou

    def run(self):
        """Transfer the model to devices, create a tensor board summary writer and then perform the training loop."""

        if self.cfg.NUM_GPUS > 1:
            assert (
                    self.cfg.NUM_GPUS <= torch.cuda.device_count()
            ), "Cannot use more GPU devices than available"
            logger.info(f"Using {self.cfg.NUM_GPUS} GPUs!")
            self.discus_model = _CustomDataParallel(self.discus_model)
            self.model = _CustomDataParallel(self.model)

        train_loader = loader.get_dataloader(self.cfg, "train")
        update_num_steps(train_loader, self.cfg)
        val_loader = loader.get_dataloader(self.cfg, "val")

        # Transfer the model to device(s)
        self.model = self.model.to(self.device)
        self.discus_model = self.discus_model.to(self.device)

        optimizer = get_optimizer(self.model, self.cfg)
        optimizer.add_param_group({'params': self.discus_model.parameters()})

        scheduler = get_lr_scheduler(optimizer, self.cfg)
        # This returns a list of "Epoch*" checkpoint ordered by date not max epoch
        checkpoint_paths = cp.get_checkpoint_path(
            self.cfg.LOG_DIR, self.cfg.TRAIN.RESUME_EXPR_NUM
        )

        if self.cfg.TRAIN.RESUME and checkpoint_paths:
            try:
                checkpoint_paths_filtered = [checkpoint_path for checkpoint_path in checkpoint_paths if "discus" in checkpoint_path.name]
                checkpoint_path = checkpoint_paths_filtered.pop()

                # Initialize DISCUS
                checkpoint = torch.load(checkpoint_path, map_location='{}'.format(self.device))
                self.discus_model.load_state_dict(checkpoint["model_state"])
                logger.info("Initialized DISCUS from checkpoint {} ...".format(checkpoint_path))

                checkpoint_paths_filtered = [checkpoint_path for checkpoint_path in checkpoint_paths if "fastsurfer" in checkpoint_path.name]
                checkpoint_path = checkpoint_paths_filtered.pop()
                checkpoint_epoch, best_metric = cp.load_from_checkpoint(
                    checkpoint_path,
                    self.model,
                    optimizer,
                    scheduler,
                    self.cfg.TRAIN.FINE_TUNE,
                )
                start_epoch = checkpoint_epoch
                best_miou = best_metric
                logger.info(f"Resume training from epoch {start_epoch}")

            except Exception as e:
                logger.info(
                    "No model to restore. Resuming training from Epoch 0. {}".format(e)
                )
        else:
            logger.info("Training from scratch")
            start_epoch = 0
            best_miou = 0

        logger.info(
            "{} parameters in total".format(
                sum(x.numel() for x in self.model.parameters())
            )
        )

        # Create tensorboard summary writer

        writer = SummaryWriter(self.cfg.SUMMARY_PATH, flush_secs=15)
        logger.info(start_epoch*len(train_loader))
        logger.info(start_epoch)
        logger.info(len(train_loader))

        train_meter = Diff_Meter(
            self.cfg,
            mode="train",
            total_epochs=self.cfg.TRAIN.NUM_EPOCHS,
            device=self.device,
            writer=writer,
            start_iter=start_epoch*len(train_loader)
        )

        val_meter = Diff_Meter(
            self.cfg,
            mode="val",
            total_epochs=self.cfg.TRAIN.NUM_EPOCHS,
            device=self.device,
            writer=writer,
            start_iter=start_epoch*len(train_loader)
        )


        logger.info("Summary path {}".format(self.cfg.SUMMARY_PATH))
        # Perform the training loop
        logger.info("Start epoch: {}".format(start_epoch + 1))

        for epoch in range(start_epoch, self.cfg.TRAIN.NUM_EPOCHS):

            self.train(train_loader, optimizer, scheduler, train_meter, epoch=epoch)

            miou = self.eval(val_loader, optimizer, scheduler, val_meter, epoch=epoch)

            if (epoch + 1) % self.cfg.TRAIN.CHECKPOINT_PERIOD == 0:
                logger.info(f"Saving checkpoint at epoch {epoch+1}")
                cp.save_checkpoint(
                    self.checkpoint_dir,
                    epoch + 1,
                    best_miou,
                    self.cfg.NUM_GPUS,
                    self.cfg,
                    self.model,
                    optimizer,
                    scheduler,
                    discus=False
                )
                cp.save_checkpoint(
                    self.checkpoint_dir,
                    epoch + 1,
                    best_miou,
                    self.cfg.NUM_GPUS,
                    self.cfg,
                    self.discus_model,
                    optimizer,
                    scheduler,
                    discus=True
                    )

            if miou > best_miou:
                best_miou = miou
                logger.info(
                    f"New best checkpoint reached at epoch {epoch+1} with miou of {best_miou}\nSaving new best model."
                )

                cp.save_checkpoint(
                    self.checkpoint_dir,
                    epoch + 1,
                    best_miou,
                    self.cfg.NUM_GPUS,
                    self.cfg,
                    self.model,
                    optimizer,
                    scheduler,
                    best=True,
                    discus=False)

                cp.save_checkpoint(
                    self.checkpoint_dir,
                    epoch + 1,
                    best_miou,
                    self.cfg.NUM_GPUS,
                    self.cfg,
                    self.discus_model,
                    optimizer,
                    scheduler,
                    best=True,
                    discus=True
                    )

        torch.cuda.synchronize()