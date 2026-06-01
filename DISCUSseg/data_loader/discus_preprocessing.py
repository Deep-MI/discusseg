"""Per-batch preprocessing for the DISCUS encoder.

Given a stack of 2D slices with per-slice b-vectors and b-values, produces
the flat per-voxel tensors that DISCUS expects (observation set + optional
query set). See ``preprocess_batch.compute`` for the full contract.
"""
import math
import torch

from DISCUSseg.data_loader.discus_augmentation_helpers import rotate_batch


class preprocess_batch():
    """Per-batch preprocessing for the DISCUS encoder.

    Takes a stack of 2D image slices (with their per-slice b-vectors and
    b-values) and produces flat per-voxel tensors suitable for the DISCUS
    encoder forward. This includes:
      - flattening the spatial dims and dropping non-brain voxels using
        ``outer_mask``;
      - optionally rotating the b-vectors per voxel (data augmentation);
      - building the per-voxel observation-set mask (random or fixed);
      - optionally building a separate "query" set with an origin sample
        appended (used by the dual-task DISCUS reconstruction loss);
      - optionally slicing the observation set down to a fixed index list
        (inference-only path).

    Attributes
    ----------
    device : torch.device
        Target device for all generated tensors.
    origin_augmentation : bool
        Append the (b-vector=[0,0,1], b-value=0) origin sample to the query
        set. Used by the dual-task reconstruction loss.
    index_observation : bool
        If True, slice the returned bvecs/bvals/signals/inner_mask down to
        ``self.validation_indices`` (inference path).
    validation_indices : torch.Tensor
        Fixed DWI index set used both for ``subsampling="fixed"`` (mask
        construction) and for ``index_observation=True`` (tensor slicing).
        Must be set externally after construction.
    """

    def __init__(self, *, device, origin_augmentation=True, index_observation=False):
        self.device = device
        self.origin_augmentation = origin_augmentation
        self.index_observation = index_observation
        self.validation_indices = None  # set externally before first compute() call
        self.origin_query_bvec = torch.tensor([0., 0., 1.]).to(self.device)
        self.origin_query_bval = torch.tensor([0.]).to(self.device)
        self.pi = torch.tensor([math.pi]).to(self.device)

    def compute(self, bvecs, bvals, signals, outer_mask, *, rotation, subsampling):
        """Build per-voxel DISCUS inputs (observation + query sets).

        Parameters
        ----------
        bvecs : torch.Tensor of shape (nb_batches, 3, nb_dwis)
            Per-slice b-vectors (one set per slice in the batch).
        bvals : torch.Tensor of shape (nb_batches, 1, nb_dwis)
            Per-slice b-values. Divided by 1000 inside (Bruker convention).
        signals : torch.Tensor of shape (nb_batches, nb_dwis, H, W)
            DWI signal volume for each batch sample (slice).
        outer_mask : torch.Tensor of shape (nb_batches, H, W)
            Binary brain mask (voxels with value > 0.5 are kept).
        rotation : {"voxel", None}
            "voxel" applies an independent uniform-random rotation to the
            b-vectors of each kept voxel (training augmentation).
            None keeps b-vectors untouched (eval/inference).
        subsampling : {"voxel", "slice", "fixed"}
            How to build ``inner_mask`` (which DWIs are passed to the encoder):
            "voxel" — independent random subset per voxel (training);
            "slice" — random subset shared by all voxels in a slice (training);
            "fixed" — exactly the DWIs at ``self.validation_indices`` (eval/inference).

        Returns
        -------
        bvecs : torch.Tensor (N_voxels, 3, nb_dwis_kept)
        bvals : torch.Tensor (N_voxels, 1, nb_dwis_kept)
        signals : torch.Tensor (N_voxels, 1, nb_dwis_kept)
        inner_mask : torch.Tensor (N_voxels, 1, nb_dwis_kept), bool
            True at positions the encoder should attend to.
        query_bvecs : torch.Tensor (N_voxels, 3, nb_query)
        query_bvals : torch.Tensor (N_voxels, 1, nb_query)
            Query set used by the decoder during dual-task reconstruction;
            equal to bvecs/bvals (+ optional origin sample appended).

        ``N_voxels`` is the number of brain voxels in the batch (sum of
        ``outer_mask > 0.5`` across slices). ``nb_dwis_kept`` equals the
        original ``nb_dwis`` unless ``index_observation=True`` (then it
        equals ``len(self.validation_indices)``).
        """
        assert rotation in (None, "voxel"), rotation
        assert subsampling in ("voxel", "slice", "fixed"), subsampling

        # Flatten spatial dims and drop non-brain voxels using outer_mask.
        signals = signals.permute(0, 2, 3, 1)
        nb_batches, first_spatial_dim, second_spatial_dim, nb_dwis = signals.shape
        signals = signals.reshape(nb_batches*first_spatial_dim*second_spatial_dim, 1, nb_dwis)
        outer_mask_ = outer_mask.reshape(nb_batches*first_spatial_dim*second_spatial_dim) > 0.5
        signals = signals[outer_mask_, :]

        # Broadcast bvecs from per-slice (nb_batches, 3, nb_dwis) to per-voxel
        # (N_voxels, 3, nb_dwis), then optionally rotate per voxel.
        bvecs = bvecs.repeat_interleave(first_spatial_dim*second_spatial_dim, dim=0)
        bvecs = bvecs[outer_mask_, ...]
        if rotation == "voxel":
            bvecs = rotate_batch(bvecs, self.pi)

        # Same broadcast for bvals (after the Bruker /1000 scaling).
        bvals = bvals/1000.
        bvals = bvals.repeat_interleave(first_spatial_dim*second_spatial_dim, dim=0)
        bvals = bvals[outer_mask_, ...]

        # Build the per-voxel observation-set mask. "voxel"/"slice" use random
        # thresholds during training; "fixed" uses self.validation_indices (eval).
        if subsampling == "voxel":
            nb_samples = bvals.shape[0]
            thresholds = ((torch.rand(nb_samples)*(nb_dwis-6) + 6)/nb_dwis).reshape((-1, 1, 1))
            inner_mask = torch.rand(bvals.shape) < thresholds
            inner_mask = inner_mask.to(self.device)
        elif subsampling == "slice":
            samples_per_slice = torch.sum(outer_mask, dim=(1, 2))
            thresholds = ((torch.rand(nb_batches*nb_dwis, device=self.device)*(nb_dwis-6) + 6)/nb_dwis).reshape(nb_batches, 1, nb_dwis)
            inner_mask = torch.rand(thresholds.shape, device=self.device) < thresholds
            inner_mask = torch.cat([inner_mask[i, ...].repeat_interleave(samples_per_slice[i], dim=0) for i in range(nb_batches)], dim=0)
            inner_mask = torch.unsqueeze(inner_mask, dim=1)
        else:  # "fixed"
            inner_mask = torch.zeros(bvals.shape, device=self.device).bool()
            inner_mask[..., self.validation_indices] = True

        # Query set = observation set, optionally with the origin sample appended
        # (used as a known anchor by the dual-task reconstruction decoder).
        query_bvals = bvals.clone()
        query_bvecs = bvecs.clone()
        if self.origin_augmentation:
            query_bvecs = torch.cat([query_bvecs, torch.stack(query_bvecs.shape[0]*[torch.stack(1*[self.origin_query_bvec], dim=-1)], dim=0)], dim=2)
            query_bvals = torch.cat([query_bvals, torch.stack(query_bvals.shape[0]*[torch.stack(1*[self.origin_query_bval], dim=-1)], dim=0)], dim=2)

        # Inference-only: physically slice the observation tensors down to the
        # fixed index list (vs. leaving them full-width with inner_mask gating).
        if self.index_observation:
            bvecs = bvecs[..., self.validation_indices]
            bvals = bvals[..., self.validation_indices]
            signals = signals[..., self.validation_indices]
            inner_mask = inner_mask[..., self.validation_indices]
            assert (inner_mask == 1).all()
            assert bvecs.shape[-1] == bvals.shape[-1] == signals.shape[-1] == inner_mask.shape[-1] == len(self.validation_indices)

        return bvecs, bvals, signals, inner_mask, query_bvecs, query_bvals
