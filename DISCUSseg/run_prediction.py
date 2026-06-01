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

"""
This is the FastSurfer/run_prediction.py script, the backbone for whole brain
segmentation.

Usage:

See Also
--------
:doc:`/scripts/fastsurfercnn`
`run_prediction.py --help`
"""


# IMPORTS
import argparse
import sys
import os
from concurrent.futures import Executor, ThreadPoolExecutor, Future
from pathlib import Path
from typing import Any, Literal, Optional

import nibabel as nib
import numpy as np
import torch
import yacs.config
from DISCUSseg.data_loader import data_utils as du
from DISCUSseg.data_loader.data_utils import read_bvecs, read_bvals
from DISCUSseg.data_loader.dkt_labels import DKT_FULL_LABELS
from DISCUSseg.inference import Inference
from DISCUSseg.utils import logging, parser_defaults, Plane
from DISCUSseg.utils.arg_types import VoxSizeOption
from DISCUSseg.utils.load_config import load_config
from DISCUSseg.utils.common import (
    SerialExecutor,
    find_device,
    assert_no_root,
    handle_cuda_memory_exception,
)
from DISCUSseg.utils.quick_qc import check_volume

LOGGER = logging.getLogger(__name__)

##
# Processing
##
def set_up_cfgs(
        cfg_file: str | Path,
        batch_size: int = 1,
) -> yacs.config.CfgNode:
    """
    Set up configuration.

    Sets up configurations with given arguments inside the yaml file.

    Parameters
    ----------
    cfg_file : Path, str
        Path to yaml file of configurations.
    batch_size : int, default=1
        The batch size to use.

    Returns
    -------
    yacs.config.CfgNode
        Node of configurations.
    """
    cfg = load_config(str(cfg_file))
    cfg.OUT_LOG_NAME = "fastsurfer"
    cfg.TEST.BATCH_SIZE = batch_size

    cfg.MODEL.OUT_TENSOR_WIDTH = cfg.DATA.PADDED_SIZE
    cfg.MODEL.OUT_TENSOR_HEIGHT = cfg.DATA.PADDED_SIZE
    return cfg


def args2cfg(
    cfg_ax: Optional[str] = None,
    cfg_cor: Optional[str] = None,
    cfg_sag: Optional[str] = None,
    batch_size: int = 1,
) -> tuple[
    yacs.config.CfgNode, yacs.config.CfgNode, yacs.config.CfgNode, yacs.config.CfgNode
]:
    """
    Extract the configuration objects from the arguments.

    Parameters
    ----------
    cfg_ax : str, optional
        The path to the axial network YAML config file.
    cfg_cor : str, optional
        The path to the coronal network YAML config file.
    cfg_sag : str, optional
        The path to the sagittal network YAML config file.
    batch_size : int, default=1
        The batch size for the network.

    Returns
    -------
     yacs.config.CfgNode
        Configurations for all planes.
    """
    if cfg_cor is not None:
        cfg_cor = set_up_cfgs(cfg_cor, batch_size)
    if cfg_sag is not None:
        cfg_sag = set_up_cfgs(cfg_sag, batch_size)
    if cfg_ax is not None:
        cfg_ax = set_up_cfgs(cfg_ax, batch_size)

    cfgs = (cfg_cor, cfg_sag, cfg_ax)

    try:
        cfg_fin = next(filter(None, cfgs))
    except StopIteration:
        raise RuntimeError("No valid configuration passed!")

    # All provided cfgs must agree on INPUT_IMGDATA
    data_paths = [cfg.DATA.INPUT_IMGDATA for cfg in cfgs if cfg is not None]
    assert all(p == data_paths[0] for p in data_paths), \
        "INPUT_IMGDATA must match across provided plane configs"

    return (cfg_fin,) + cfgs


##
# Input array preparation
##


class RunModelOnData:
    """
    Run the model prediction on given data.

    Attributes
    ----------
    vox_size : float, 'min'
    models : Dict[str, Inference]
    view_ops : Dict[str, Dict[str, Any]]
    conform_to_1mm_threshold : float, optional
        threshold until which the image will be conformed to 1mm res

    Methods
    -------
    __init__()
        Construct object: load per-plane configs and checkpoints, build the
        per-plane Inference objects.
    get_prediction()
        Run all available plane models on a single subject, aggregate the views,
        and return the final hard segmentation in FreeSurfer label space.
    save_img()
        Save a segmentation volume to disk (synchronous).
    async_save_img()
        Same as save_img, but submitted to the executor pool.
    """

    vox_size: float | Literal["min"]
    models: dict[Plane, Inference]
    view_ops: dict[Plane, dict[str, Any]]
    conform_to_1mm_threshold: Optional[float]
    device: torch.device
    viewagg_device: torch.device
    _pool: Executor

    def __init__(
            self,
            *,
            ckpt_ax: Optional[Path] = None,
            ckpt_sag: Optional[Path] = None,
            ckpt_cor: Optional[Path] = None,
            ckpt_ax_discus: Optional[Path] = None,
            ckpt_sag_discus: Optional[Path] = None,
            ckpt_cor_discus: Optional[Path] = None,
            cfg_ax: Optional[Path] = None,
            cfg_sag: Optional[Path] = None,
            cfg_cor: Optional[Path] = None,
            device: str = "auto",
            viewagg_device: str = "auto",
            threads: int = 1,
            batch_size: int = 1,
            vox_size: VoxSizeOption = "min",
            async_io: bool = False,
            conform_to_1mm_threshold: float = 0.95,
            subsampling_name: str,
            mean_b0_path: str,
            dwi_path: str,
            bvals_path: str,
            bvecs_path: str,
            mask_path: str,
    ):
        """
        Construct RunModelOnData object.

        Loads the per-plane yaml configs and FastSurfer/DISCUS checkpoints, builds
        the per-plane Inference objects, and resolves devices for inference and
        view-aggregation. Any plane whose (cfg, ckpt) pair is None is silently
        skipped, allowing single- or two-plane evaluation.

        Parameters
        ----------
        ckpt_ax, ckpt_sag, ckpt_cor : Path, optional
            Per-plane FastSurfer-VINN segmentation checkpoint paths.
        ckpt_ax_discus, ckpt_sag_discus, ckpt_cor_discus : Path, optional
            Per-plane pretrained DISCUS encoder checkpoint paths.
        cfg_ax, cfg_sag, cfg_cor : Path, optional
            Per-plane yacs yaml config paths.
        device : str, default="auto"
            Torch device for inference. "auto" picks CUDA if available.
        viewagg_device : str, default="auto"
            Torch device for view aggregation. "auto" reuses ``device`` if it has
            enough memory (>= 4 GiB), otherwise falls back to CPU.
        threads : int, default=1
            Torch CPU thread count.
        batch_size : int, default=1
            Per-batch sample count passed to each plane's Inference.
        vox_size : VoxSizeOption, default="min"
            Target voxel size (currently unused at inference; kept for upstream
            FastSurfer parity).
        async_io : bool, default=False
            If True, segmentation saves run in a thread pool instead of inline.
        conform_to_1mm_threshold : float, default=0.95
            Currently unused (kept for upstream FastSurfer parity).
        subsampling_name : str
            Key into ``evaluation_sampling_lookup.sampling_lookup`` selecting
            which fixed DWI observation set the DISCUS encoder receives.
        mean_b0_path : str
            Format-string template for the per-subject mean-b0 NIfTI path. Must
            contain a ``{}`` placeholder for the subject id.
        dwi_path : str
            Format-string template for the per-subject normalized DWI NIfTI path.
        bvals_path, bvecs_path : str
            Format-string templates for the per-subject b-value / b-vector files.
        mask_path : str
            Format-string template for the per-subject brain mask NIfTI path.
        """
        self._threads = threads
        torch.set_num_threads(self._threads)
        self._async_io = async_io

        self.device = find_device(device)

        if self.device.type == "cpu" and viewagg_device in ("auto", "cpu"):
            self.viewagg_device = self.device
        else:
            # check, if GPU is big enough to run view agg on it
            # (this currently takes the memory of the passed device)
            self.viewagg_device = find_device(
                viewagg_device,
                flag_name="viewagg_device",
                min_memory=4 * (2**30),
            )

        LOGGER.info(f"Running view aggregation on {self.viewagg_device}")

        self.cfg_fin, cfg_cor, cfg_sag, cfg_ax = args2cfg(
            cfg_ax, cfg_cor, cfg_sag, batch_size=batch_size,
        )

        # the order in this dictionary dictates the order in the view aggregation
        self.view_ops = {
            "coronal": {"cfg": cfg_cor, "ckpt": ckpt_cor, "ckpt_discus": ckpt_cor_discus},
            "sagittal": {"cfg": cfg_sag, "ckpt": ckpt_sag, "ckpt_discus": ckpt_sag_discus},
            "axial": {"cfg": cfg_ax, "ckpt": ckpt_ax, "ckpt_discus": ckpt_ax_discus}
        }
        self.num_classes = max(
            view["cfg"].MODEL.NUM_CLASSES for view in self.view_ops.values() if view["cfg"] is not None
        )
        self.models = {}
        for plane, view in self.view_ops.items():
            if all(view[key] is not None for key in ("cfg", "ckpt")):
                self.models[plane] = Inference(
                    view["cfg"], ckpt=view["ckpt"], ckpt_discus=view["ckpt_discus"], device=self.device, subsampling_name=subsampling_name
                )

        if vox_size == "min":
            self.vox_size = "min"
        elif 0.0 < float(vox_size) <= 1.0:
            self.vox_size = float(vox_size)
        else:
            raise ValueError(
                f"Invalid value for vox_size, must be between 0 and 1 or 'min', was "
                f"{vox_size}."
            )
        self.conform_to_1mm_threshold = conform_to_1mm_threshold

    @property
    def pool(self) -> Executor:
        """
        Return, and maybe create the objects executor object (with the number of threads
        specified in __init__).
        """
        if not hasattr(self, "_pool"):
            if not self._async_io:
                self._pool = SerialExecutor()
            else:
                self._pool = ThreadPoolExecutor(self._threads)
        return self._pool

    def __del__(self):
        """Class destructor."""
        if hasattr(self, "_pool"):
            # only wait on futures, if we specifically ask (see end of the script, so we
            # do not wait if we encounter a fail case)
            self._pool.shutdown(True)

    def get_prediction(self, input_images, mask_path=None, bvecs_path=None, bvals_path=None):
        """
        Run all configured plane models on one subject and return the final segmentation.

        Loads the mean-b0 and DWI NIfTIs, the brain mask, and the b-vectors/b-values;
        runs each per-plane Inference; accumulates the per-plane softmax outputs into
        a single multi-view tensor; takes argmax; remaps the integer class labels to
        the full FreeSurfer label space (DKT); and splits the cortex labels into
        left/right hemispheres.

        Parameters
        ----------
        input_images : Sequence[str]
            Two paths: ``[mean_b0_nifti, dwi_nifti]``. Mean-b0 can be 3D or 4D
            (auto-expanded to 4D). DWI must be 4D with last-dim == cfg.DATA.NUM_DWI.
        mask_path : str
            Path to the brain mask NIfTI (binary or near-binary).
        bvecs_path : str
            Path to the FSL-style bvecs file (3 rows or 3 columns).
        bvals_path : str
            Path to the FSL-style bvals file (one row, length == cfg.DATA.NUM_DWI).

        Returns
        -------
        np.ndarray
            The 3D integer-label segmentation volume in DKT FreeSurfer label IDs,
            with cortical labels split into left/right hemispheres.
        """

        mean_b0_image = np.array(nib.load(input_images[0]).dataobj, dtype=np.uint8)
        if len(mean_b0_image.shape) == 3:
            mean_b0_image = np.expand_dims(mean_b0_image, axis=3)
        assert (np.isfinite(mean_b0_image) == False).sum() == 0
        affine = nib.load(input_images[0]).affine
        assert nib.aff2axcodes(affine) == ('L', 'A', 'S'), "Orientation is not LAS, Please Check ..."

        dwi_images = np.array(nib.load(input_images[1]).dataobj, dtype=np.uint8)
        assert dwi_images.shape[3] == self.cfg_fin.DATA.NUM_DWI
        assert (np.isfinite(dwi_images) == False).sum() == 0
        affine = nib.load(input_images[1]).affine
        assert nib.aff2axcodes(affine) == ('L', 'A', 'S'), "Orientation is not LAS, Please Check ..."

        offset = self.cfg_fin.DATA.B0_SLICES // 2

        # Load DISCUS inputs here
        # Load core mask
        mask = np.array(nib.load(mask_path).dataobj)

        # load bvals
        bvals = read_bvals(bvals_path)
        assert bvals.shape[1] == self.cfg_fin.DATA.NUM_DWI

        # load bvecs
        bvecs = read_bvecs(bvecs_path)
        assert bvecs.shape[1] == self.cfg_fin.DATA.NUM_DWI

        shape = mean_b0_image.shape[:3] + (self.num_classes,)
        kwargs = {
            "device": self.viewagg_device,
            "dtype": torch.float16,
            "requires_grad": False,
        }
        pred_prob = torch.zeros(shape, **kwargs)

        # inference and view aggregation
        for plane, model in self.models.items():

            LOGGER.info(f"Run {plane} prediction (DISCUS observation set: {len(model.discus_prep.validation_indices)} DWIs)")
            plane_axis = du.PLANE_AXIS[plane]
            indices = np.arange(dwi_images.shape[plane_axis])
            origs_thick = du.build_thick_slices_4d(mean_b0_image, dwi_images, plane_axis, indices, offset)
            mask_ = du.select_plane_3d(mask, plane_axis, indices)

            bvecs_ = np.stack(pred_prob.shape[0]*[bvecs], axis=0)
            bvals_ = np.stack(pred_prob.shape[0]*[bvals], axis=0)

            pred_prob = model.run(pred_prob, origs_thick, mask_, bvecs_, bvals_)

        # Get hard predictions
        pred_classes = torch.argmax(pred_prob, dim=3)
        del pred_prob
        # map to freesurfer label space
        pred_classes = du.map_label2aparc_aseg(pred_classes, DKT_FULL_LABELS)

        # TODO: split_cortex_labels requires a numpy ndarray input, maybe we can also
        #  use Mapper here
        pred_classes = du.split_cortex_labels(pred_classes.cpu().numpy())

        return pred_classes

    def save_img(
        self,
        save_as: str | Path,
        data: np.ndarray | torch.Tensor,
        orig: nib.analyze.SpatialImage,
        dtype: Optional[type] = None,
    ) -> None:
        """
        Save image as a file.

        Parameters
        ----------
        save_as : str, Path
            Filename to give the image.
        data : np.ndarray, torch.Tensor
            Image data.
        orig : nib.analyze.SpatialImage
            Original Image.
        dtype : type, optional
            Data type to use for saving the image. If None, the original data type is
            used (Default value = None).
        """
        save_as = Path(save_as)
        # Create output directory if it does not already exist.
        if not save_as.parent.exists():
            LOGGER.info(
                f"Output image directory {save_as.parent} does not exist. "
                f"Creating it now..."
            )
            save_as.parent.mkdir(parents=True)

        np_data = data if isinstance(data, np.ndarray) else data.cpu().numpy()
        if dtype is not None:
            _header = orig.header.copy()
            _header.set_data_dtype(dtype)
        else:
            _header = orig.header
        du.save_image(_header, orig.affine, np_data, save_as, dtype=dtype)

        LOGGER.info(
            f"Successfully saved image {'asynchronously ' if self._async_io else ''}  as {save_as}."
        )

    def async_save_img(
        self,
        save_as: str | Path,
        data: np.ndarray | torch.Tensor,
        orig: nib.analyze.SpatialImage,
        dtype: type | None = None,
    ) -> Future[None]:
        """
        Save the image asynchronously and return a concurrent.futures.Future to track,
        when this finished.

        Parameters
        ----------
        save_as : str, Path
            Filename to give the image.
        data : Union[np.ndarray, torch.Tensor]
            Image data.
        orig : nib.analyze.SpatialImage
            Original Image.
        dtype : type, optional
            Data type to use for saving the image. If None, the original data type is
            used.

        Returns
        -------
        Future[None]
            A Future object to synchronize (and catch/handle exceptions in the save_img
            method).
        """
        return self.pool.submit(self.save_img, save_as, data, orig, dtype)


def make_parser():
    """
    Create the argparse object.

    Returns
    -------
    argparse.ArgumentParser
        The parser object.
    """
    parser = argparse.ArgumentParser(description="Evaluation metrics")

    # 1. Options for input directories and filenames
    parser = parser_defaults.add_arguments(
        parser, ["t1", "sid", "in_dir", "tag", "csv_file", "remove_suffix"]
    )

    # 2. Options for output
    parser = parser_defaults.add_arguments(
        parser,
        [
            "asegdkt_segfile",
            "conformed_name",
            "brainmask_name",
            "aseg_name",
            "sd",
            "seg_log",
            "qc_log",
        ],
    )

    # 5. technical parameters
    parser = parser_defaults.add_arguments(
        parser,
        [
            "vox_size",
            "conform_to_1mm_threshold",
            "device",
            "viewagg_device",
            "batch_size",
            "async_io",
            "threads",
            "allow_root",
        ],
    )
    return parser

def main(
        *,
        orig_name: Path | str,
        out_dir: Path,
        pred_name: str,
        ckpt_ax: Path,
        ckpt_sag: Path,
        ckpt_cor: Path,
        ckpt_ax_discus: Path,
        ckpt_sag_discus: Path,
        ckpt_cor_discus: Path,
        cfg_ax: Path,
        cfg_sag: Path,
        cfg_cor: Path,
        mean_b0_path: Path,
        dwi_path: Path,
        bvals_path: Path,
        bvecs_path: Path,
        mask_path: Path,
        qc_log: str = "",
        log_name: str = "",
        allow_root: bool = False,
        conf_name: str = "mri/orig.mgz",
        in_dir: Optional[Path] = None,
        sid: Optional[str] = None,
        search_tag: Optional[str] = None,
        csv_file: Optional[str | Path] = None,
        remove_suffix: str = "",
        brainmask_name: str = "mri/mask.mgz",
        aseg_name: str = "mri/aseg.auto_noCC.mgz",
        vox_size: VoxSizeOption = "min",
        device: str = "auto",
        viewagg_device: str = "auto",
        batch_size: int = 1,
        async_io: bool = True,
        threads: int = -1,
        subsampling_name: str,
        conform_to_1mm_threshold: float = 0.95,
        **kwargs,
) -> Literal[0] | str:
    """
    CLI entry point: run DISCUSseg inference on all subjects listed in a CSV file.

    For each subject id in ``csv_file`` (one id per line), formats the per-subject
    paths from the supplied templates, calls ``RunModelOnData.get_prediction``,
    saves the segmentation (optionally asynchronously), and runs a volume-based
    QC check. Returns 0 on success, or the first ``RuntimeError`` message on
    failure during setup.

    Parameters
    ----------
    ckpt_ax, ckpt_sag, ckpt_cor : Path
        Per-plane FastSurfer-VINN segmentation checkpoint paths.
    ckpt_ax_discus, ckpt_sag_discus, ckpt_cor_discus : Path
        Per-plane pretrained DISCUS encoder checkpoint paths.
    cfg_ax, cfg_sag, cfg_cor : Path
        Per-plane yacs yaml config paths.
    mean_b0_path, dwi_path, bvals_path, bvecs_path, mask_path : Path
        Format-string templates for per-subject input files (must contain ``{}``
        for the subject id).
    subsampling_name : str
        Key into ``evaluation_sampling_lookup.sampling_lookup`` selecting which
        fixed DWI observation set the DISCUS encoder consumes.
    out_dir : Path
        Root directory for output segmentations. One subdirectory per subject.
    pred_name : str
        Output segmentation filename (must end in ``.nii.gz`` or ``.mgz``). The
        ``subsampling_name`` is appended before the extension.
    csv_file : Path
        Text file with one subject id per line.
    qc_log : str, default=""
        Path to a file recording subjects that fail the volume QC check.
        Empty string disables the log.
    log_name : str, default=""
        Path to the main log file (set up by ``__main__`` before calling main).
    allow_root : bool, default=False
        If False (default), refuse to run as root user.
    vox_size, device, viewagg_device, batch_size, async_io, threads, conform_to_1mm_threshold
        Forwarded to ``RunModelOnData``; see its docstring.
    in_dir, sid, search_tag, remove_suffix, brainmask_name, aseg_name, conf_name
        Inherited FastSurfer args, currently unused in the DWI pipeline.

    Returns
    -------
    int or str
        ``0`` on success; a ``RuntimeError`` message string on setup failure.
    """
    # Warning if run as root user
    allow_root or assert_no_root()


    if len(kwargs) > 0:
        LOGGER.warning(f"Unknown arguments {list(kwargs.keys())} in {__file__}:main.")

    qc_file_handle = None
    if qc_log:
        try:
            qc_file_handle = open(qc_log, "w")
        except NotADirectoryError:
            LOGGER.warning(
                "The directory in the provided QC log file path does not exist!"
            )
            LOGGER.warning("The QC log file will not be saved.")

    try:

        eval = RunModelOnData(
            ckpt_ax=ckpt_ax,
            ckpt_sag=ckpt_sag,
            ckpt_cor=ckpt_cor,
            ckpt_ax_discus=ckpt_ax_discus,
            ckpt_sag_discus=ckpt_sag_discus,
            ckpt_cor_discus=ckpt_cor_discus,
            cfg_ax=cfg_ax,
            cfg_sag=cfg_sag,
            cfg_cor=cfg_cor,
            device=device,
            viewagg_device=viewagg_device,
            threads=threads,
            batch_size=batch_size,
            vox_size=vox_size,
            async_io=async_io,
            conform_to_1mm_threshold=conform_to_1mm_threshold,
            subsampling_name=subsampling_name,
            mean_b0_path=mean_b0_path,
            dwi_path=dwi_path,
            bvals_path=bvals_path,
            bvecs_path=bvecs_path,
            mask_path=mask_path
        )

        # Get all subjects of interest
        with open(csv_file, "r") as f:
            subject_ids = f.readlines()
        subject_ids = [subject_id.replace("\n", "") for subject_id in subject_ids]

        input_path_templates = [mean_b0_path, dwi_path]
        input_paths = [[x.format(subject_id) for x in input_path_templates] for subject_id in subject_ids]

        mask_paths = [mask_path.format(subject_id) for subject_id in subject_ids]
        bvecs_paths = [bvecs_path.format(subject_id) for subject_id in subject_ids]
        bvals_paths = [bvals_path.format(subject_id) for subject_id in subject_ids]

        assert pred_name.endswith((".nii.gz", ".mgz")), f"pred_name must end with .nii.gz or .mgz, got {pred_name!r}"
        for suffix in (".nii.gz", ".mgz"):
            if pred_name.endswith(suffix):
                pred_name = pred_name[:-len(suffix)] + f"_{subsampling_name}" + suffix
                break
        output_paths = [os.path.join(str(out_dir), subject_id, pred_name) for subject_id in subject_ids]
        os.makedirs(out_dir, exist_ok=True)

    except RuntimeError as e:
        return e.args[0]

    qc_failed_subject_count = 0

    # Skipping conforming and saving orig as our images have been preprocessed before independently of this script

    futures = []
    for (subject_id, input_path, mask_path, bvecs_path, bvals_path, output_path) in zip(subject_ids, input_paths, mask_paths, bvecs_paths, bvals_paths, output_paths):

        try:
            pred_data = eval.get_prediction(input_path, mask_path, bvecs_path, bvals_path)

            mean_b0_nifti = nib.load(input_path[0])
            futures.append(eval.async_save_img(output_path, pred_data, mean_b0_nifti, dtype=np.int16))

            # Run QC check
            LOGGER.info("Running volume-based QC check on segmentation...")
            seg_voxvol = np.prod(mean_b0_nifti.header.get_zooms())

            if not check_volume(pred_data, seg_voxvol):
                LOGGER.warning("Total segmentation volume is too small. Segmentation may be corrupted.")

                if qc_file_handle is not None:
                    qc_file_handle.write(subject_id + "\n")
                    qc_file_handle.flush()
                qc_failed_subject_count += 1

        except RuntimeError as e:
            if not handle_cuda_memory_exception(e):
                return e.args[0]

    if qc_file_handle is not None:
        qc_file_handle.close()

    # Batch case: report ratio of QC warnings
    if len(subject_ids) > 1:
        LOGGER.info(
            f"Segmentations from {qc_failed_subject_count} out of {len(subject_ids)} "
            f"processed cases failed the volume-based QC check."
        )

    # wait for async processes to finish
    for f in futures:
        _ = f.result()
    return 0


if __name__ == "__main__":

    parser = make_parser()
    parser.add_argument("--ckpt_ax", dest="ckpt_ax", type=str, default=None)
    parser.add_argument("--ckpt_cor", dest="ckpt_cor", type=str, default=None)
    parser.add_argument("--ckpt_sag", dest="ckpt_sag", type=str, default=None)
    parser.add_argument("--ckpt_ax_discus", dest="ckpt_ax_discus", type=str, default=None)
    parser.add_argument("--ckpt_cor_discus", dest="ckpt_cor_discus", type=str, default=None)
    parser.add_argument("--ckpt_sag_discus", dest="ckpt_sag_discus", type=str, default=None)
    parser.add_argument("--cfg_ax", dest="cfg_ax", type=str, default=None)
    parser.add_argument("--cfg_cor", dest="cfg_cor", type=str, default=None)
    parser.add_argument("--cfg_sag", dest="cfg_sag", type=str, default=None)
    parser.add_argument("--subsampling_name", dest="subsampling_name", type=str, required=True)
    parser.add_argument("--mean_b0_path", dest="mean_b0_path", type=str, required=True)
    parser.add_argument("--dwi_path", dest="dwi_path", type=str, required=True)
    parser.add_argument("--bvals_path", dest="bvals_path", type=str, required=True)
    parser.add_argument("--bvecs_path", dest="bvecs_path", type=str, required=True)
    parser.add_argument("--mask_path", dest="mask_path", type=str, required=True)
    _args = parser.parse_args()

    # Set up logging
    from DISCUSseg.utils.logging import setup_logging
    setup_logging(_args.log_name)
    LOGGER.info(_args)
    sys.exit(main(**vars(_args)))
