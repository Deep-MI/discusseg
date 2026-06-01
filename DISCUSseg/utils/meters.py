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
from typing import Any, Optional

import matplotlib.pyplot as plt

# IMPORTS
import numpy as np
import torch
import yacs.config

from DISCUSseg.utils import logging
from DISCUSseg.utils.metrics import DiceScore
from DISCUSseg.utils.misc import plot_confusion_matrix

logger = logging.getLogger(__name__)


class Diff_Meter:
    """Tracks training/validation losses and dice score for diffusion segmentation.

    Accumulates per-iteration losses (total, segmentation, dice, ce, reconstruction)
    over an epoch and writes per-iteration and per-epoch summaries to TensorBoard.
    """

    def __init__(
            self,
            cfg: yacs.config.CfgNode,
            mode: str,
            total_epochs: int,
            device: Optional[Any] = None,
            writer: Optional[Any] = None,
            start_iter: int = 0
    ):
        """
        Construct a Diff_Meter object.

        Parameters
        ----------
        cfg : yacs.config.CfgNode
            Full configuration node (used for class count and logging cadence).
        mode : str
            "train" or "val"; capitalized internally and used as TensorBoard tag prefix.
        total_epochs : int
            Total number of training epochs (for logging "[cur/total]" messages).
        device : Any, optional
            Device the model lives on (passed to DiceScore).
        writer : Any, optional
            TensorBoard SummaryWriter; required if `write_summary`/`log_epoch` are called.
        start_iter : int, default=0
            Initial value for the global iteration counter (used when resuming).
        """
        self._cfg = cfg
        self.total_epochs = total_epochs
        self.mode = mode.capitalize()
        self.confusion_mat = False
        self.class_names = [f"{c+1}" for c in range(cfg.MODEL.NUM_CLASSES)]

        self.dice_score = DiceScore(cfg.MODEL.NUM_CLASSES, device=device) # Leonies hard DSC
        self.writer = writer
        self.batch_loss_total = []
        self.batch_loss_segmentation = []
        self.batch_loss_dice = []
        self.batch_loss_ce = []
        self.batch_loss_reconstruction = []
        self.iteration_loss_total = None
        self.iteration_loss_segmentation = None
        self.iteration_loss_dice = None
        self.iteration_loss_ce = None
        self.iteration_loss_reconstruction = None
        self.iteration_learning_rate = None
        self.global_iter = start_iter

    def reset(self):
        """
        Reset batch losses and dice scores.
        """

        self.dice_score.reset()
        self.batch_loss_total = []
        self.batch_loss_segmentation = []
        self.batch_loss_dice = []
        self.batch_loss_ce = []
        self.batch_loss_reconstruction = []
        self.iteration_loss_total = None
        self.iteration_loss_segmentation = None
        self.iteration_loss_dice = None
        self.iteration_loss_ce = None
        self.iteration_loss_reconstruction = None
        self.iteration_learning_rate = None


    def enable_confusion_mat(self):
        """Enable confusion-matrix logging at epoch end."""
        self.confusion_mat = True

    def disable_confusion_mat(self):
        """Disable confusion-matrix logging at epoch end."""
        self.confusion_mat = False

    def update_stats(self, pred, labels,
                     loss_total=None,
                     loss_segmentation=None,
                     loss_dice=None,
                     loss_ce=None,
                     loss_reconstruction=None,
                     learning_rate=None):
        """Record one iteration's losses and update the dice-score accumulator.

        Parameters
        ----------
        pred : torch.Tensor
            Model prediction (passed to DiceScore).
        labels : torch.Tensor
            Ground-truth labels.
        loss_total, loss_segmentation, loss_dice, loss_reconstruction : optional
            Per-iteration loss values (already scalar floats from the train loop).
        loss_ce : torch.Tensor, optional
            Cross-entropy loss as a 0-d tensor; `.item()` is called internally.
        learning_rate : float, optional
            Current learning rate; if provided, stored for `write_summary`.
        """
        self.iteration_loss_total = loss_total
        self.batch_loss_total.append(loss_total)

        self.iteration_loss_segmentation = loss_segmentation
        self.batch_loss_segmentation.append(loss_segmentation)

        self.iteration_loss_dice = loss_dice
        self.batch_loss_dice.append(loss_dice)

        # loss_ce arrives as a 0-d torch.Tensor; the others are already Python floats.
        loss_ce = loss_ce.item()
        self.iteration_loss_ce = loss_ce
        self.batch_loss_ce.append(loss_ce)

        self.iteration_loss_reconstruction = loss_reconstruction
        self.batch_loss_reconstruction.append(loss_reconstruction)

        self.dice_score.update((pred, labels), self.confusion_mat)

        if learning_rate:
            self.iteration_learning_rate = learning_rate

    def write_summary(self):
        """Write the last iteration's losses + learning rate to TensorBoard.

        Increments the global iteration counter (Train mode only) so subsequent
        scalars are placed on the right x-axis tick.
        """
        if self.iteration_learning_rate:
            self.writer.add_scalar("{}/learning_rate".format(self.mode), self.iteration_learning_rate, self.global_iter)
        if self.iteration_loss_total:
            self.writer.add_scalar("{}/loss_total".format(self.mode), self.iteration_loss_total, self.global_iter)
        if self.iteration_loss_segmentation:
            self.writer.add_scalar("{}/loss_segmentation".format(self.mode), self.iteration_loss_segmentation, self.global_iter)
        if self.iteration_loss_dice:
            self.writer.add_scalar("{}/loss_dice".format(self.mode), self.iteration_loss_dice, self.global_iter)
        if self.iteration_loss_ce:
            self.writer.add_scalar("{}/loss_ce".format(self.mode), self.iteration_loss_ce, self.global_iter)
        if self.iteration_loss_reconstruction:
            self.writer.add_scalar("{}/loss_reconstruction".format(self.mode), self.iteration_loss_reconstruction, self.global_iter)
        if self.mode == "Train":
            self.global_iter += 1

    def log_epoch(self,
                  cur_epoch,
                  hard_dice=None,
                  log=True):
        """Log epoch-level summaries: mean losses, dice score, optional confusion matrix.

        Parameters
        ----------
        cur_epoch : int
            Current epoch (0-based internal counter; logged as `cur_epoch+1`).
        hard_dice : float, optional
            Externally computed hard-DSC for the epoch; logged if provided.
        log : bool, default=True
            If False, skip the human-readable logger.info output but still write
            TensorBoard scalars.
        """

        dice_score = self.dice_score.compute_dsc()
        self.writer.add_scalar(f"{self.mode}/mean_dice_score", dice_score, cur_epoch)
        self.combined_loss_mean = torch.tensor(self.batch_loss_total).float().mean()
        segmentation_loss_mean = torch.tensor(self.batch_loss_segmentation).float().mean()
        reconstruction_loss_mean = torch.tensor(self.batch_loss_reconstruction).float().mean()
        ce_loss_mean = torch.tensor(self.batch_loss_ce).float().mean()
        dice_loss_mean = torch.tensor(self.batch_loss_dice).float().mean()

        self.writer.add_scalar(f"{self.mode}/mean_combined_loss", self.combined_loss_mean, cur_epoch)
        self.writer.add_scalar(f"{self.mode}/mean_segmentation_loss", segmentation_loss_mean, cur_epoch)
        self.writer.add_scalar(f"{self.mode}/mean_reconstruction_loss", reconstruction_loss_mean, cur_epoch)
        self.writer.add_scalar(f"{self.mode}/mean_ce_loss", ce_loss_mean, cur_epoch)
        self.writer.add_scalar(f"{self.mode}/mean_dice_loss", dice_loss_mean, cur_epoch)

        if log:

            logger.info(
                "{} Epoch [{}/{}] with total/segmentation/reconstruction loss {:.4f}, {:.4f}, {:.4f}".format(
                    self.mode, cur_epoch + 1, self.total_epochs,
                    self.combined_loss_mean,
                    segmentation_loss_mean,
                    reconstruction_loss_mean
                    ))

            if hard_dice:
                logger.info(
                    "{} Epoch [{}/{}] with total mean_ce/mean_dice_loss/mean_dice_meter/mean_dice_validation {:.4f}, {:.4f}, {:.4f}, {:.4f} ".format(
                        self.mode, cur_epoch + 1, self.total_epochs,
                        ce_loss_mean,
                        dice_loss_mean,
                        dice_score,
                        hard_dice))
                self.writer.add_scalar(f"{self.mode}/mean_hard_dice", hard_dice, cur_epoch)
            else:
                logger.info(
                    "{} Epoch [{}/{}] with total mean_ce/mean_dice_loss/mean_dice_meter {:.4f}, {:.4f}, {:.4f} ".format(
                        self.mode, cur_epoch + 1, self.total_epochs,
                        ce_loss_mean,
                        dice_loss_mean,
                        dice_score))

        if self.confusion_mat:

            confusion_mat = self.dice_score.comput_dice_cnf()
            fig = plot_confusion_matrix(confusion_mat, self.class_names)
            self.writer.add_figure(f"{self.mode}/confusion_mat", fig, cur_epoch)
            plt.close("all")



