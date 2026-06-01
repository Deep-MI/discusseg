# DISCUS encoder for diffusion-MRI signal reconstruction.
# Reference: Ewert C, Kügler D, Stirnberg R, Koch A, Yendiki A, Reuter M.
#            Geometric Deep Learning for Diffusion MRI Signal Reconstruction
#            with Continuous Samplings (DISCUS).
#            Imaging Neuroscience 2 (2024), 1-18.
#            https://doi.org/10.1162/imag_a_00121

import torch
from torch import nn
from torch.nn import Tanh, ReLU
from collections import OrderedDict
from DISCUSseg.utils import logging
from torch.utils.checkpoint import checkpoint
import functools

checkpoint = functools.partial(checkpoint, use_reentrant=False)
logger = logging.getLogger(__name__)


class DISCUS(nn.Module):
   """Geometric deep-learning encoder/decoder for diffusion-MRI signals.

   For each voxel, takes a set of (b-vector, b-value, signal) triples
   (the "observation set"), passes them through a sign-invariant b-vector
   embedding (``si``) followed by an order-invariant encoder, and produces
   a fixed-length latent code. Optionally, a decoder reconstructs signals
   at arbitrary query (b-vector, b-value) positions from the latent.

   Architecture (see Ewert et al. 2024, doi:10.1162/imag_a_00121):
   - ``si``: pair of MLPs whose outputs are summed; ensures the embedding
     of a b-vector equals that of its antipode (b-vectors define
     directions, not orientations).
   - ``encoder``: stack of PointNet-style blocks that combine per-sample
     ("local") features with masked-max ("global") features. The mask
     determines which observation samples contribute.
   - ``decoder`` (optional): MLP that maps (latent, query bvec, query bval)
     to a reconstructed signal value. Skipped if ``encoder_only=True``.

   Parameters
   ----------
   cfg : yacs.config.CfgNode
       Reads ``cfg.DISCUS_MODEL.{SI_DIMS, ENCODER_DIMS, DECODER_DIMS,
       CHECKPOINTING_SI, CHECKPOINTING_ENCODER, CHECKPOINTING_DECODER}``.
   encoder_only : bool
       If True, build only the si + encoder modules (used at inference and
       in single-task training where DISCUS is a frozen feature extractor).
       If False, also build the decoder (used in dual-task training, which
       includes a reconstruction loss).
   """

   def __init__(self, cfg, encoder_only=False):
       super().__init__()
       self.use_checkpointing_si = cfg.DISCUS_MODEL.CHECKPOINTING_SI
       self.use_checkpointing_encoder = cfg.DISCUS_MODEL.CHECKPOINTING_ENCODER
       self.use_checkpointing_decoder = cfg.DISCUS_MODEL.CHECKPOINTING_DECODER
       self.encoder_activation = Tanh()
       self.decoder_activation = ReLU()
       self.si_activation = ReLU()
       self.encoder_batchnorm = True
       self.decoder_batchnorm = False
       si_dims = cfg.DISCUS_MODEL.SI_DIMS #[3, 128, 128, 128,128]
       encoder_dims = cfg.DISCUS_MODEL.ENCODER_DIMS #[128+2,128,128,128],[256,128,128,128],[256,128,128,16]]
       decoder_dims = cfg.DISCUS_MODEL.DECODER_DIMS# [128+16+1,128,128,1]
       self.latent_dim = encoder_dims[-1][-1]
       self.encoder_only = encoder_only

       self.encoder_blocks = nn.ModuleList()
       for block_id in range(len(encoder_dims)):

           block = OrderedDict()
           for layer_id in range(len(encoder_dims[block_id])-1):

               block[f"encoder_block_{block_id+1}_conv_{layer_id+1}"] = nn.Conv1d(encoder_dims[block_id][layer_id], encoder_dims[block_id][layer_id+1], 1, padding=0)

               if self.encoder_batchnorm:

                   block[f"encoder_block_{block_id+1}_bn_{layer_id+1}"] = nn.BatchNorm1d(encoder_dims[block_id][layer_id+1])

               block[f"encoder_block_{block_id+1}_activation_{layer_id+1}"] = self.encoder_activation
           self.encoder_blocks.append(nn.Sequential(block))

       # Layers of the sign invariant module
       self.si_sequential = nn.Sequential(OrderedDict([
           ('si_conv_1', nn.Conv1d(si_dims[0], si_dims[1], 1, padding=0)),
           ('si_act_1', self.si_activation),
           ('si_conv_2', nn.Conv1d(si_dims[1], si_dims[2], 1, padding=0)),
           ('si_act_2', self.si_activation),
           ('si_conv_3', nn.Conv1d(si_dims[2], si_dims[3], 1, padding=0)),
           ('si_act_3', self.si_activation),
           ('si_conv_4', nn.Conv1d(si_dims[3], si_dims[4], 1, padding=0)),
           ('si_act_4', self.si_activation)]))

       if not self.encoder_only:

           # Define the decoder as Sequential

           self.decoder_sequential = OrderedDict()
           for layer_id in range(len(decoder_dims)-2):

               self.decoder_sequential[f"decoder_conv_{layer_id+1}"] = nn.Conv1d(decoder_dims[layer_id], decoder_dims[layer_id+1], 1, padding=0)

               if self.decoder_batchnorm:

                   self.decoder_sequential[f"decoder_bn_{layer_id+1}"] = nn.BatchNorm1d(decoder_dims[layer_id+1])

               self.decoder_sequential[f"decoder_activation_{layer_id+1}"] = self.decoder_activation

           self.decoder_sequential[f"decoder_conv_{layer_id+2}"] = nn.Conv1d(decoder_dims[layer_id+1], decoder_dims[layer_id+2], 1, padding=0)
           self.decoder_sequential = nn.Sequential(self.decoder_sequential)


   def forward(self, observation_bvecs, observation_bvals, observation_signals, keep_mask, query_bvecs=None, query_bvals=None):
       """Encode the observation set into a latent code; optionally decode signals at query positions.

       Parameters
       ----------
       observation_bvecs : torch.Tensor of shape (N_voxels, 3, nb_obs)
       observation_bvals : torch.Tensor of shape (N_voxels, 1, nb_obs)
       observation_signals : torch.Tensor of shape (N_voxels, 1, nb_obs)
       keep_mask : torch.Tensor of shape (N_voxels, 1, nb_obs), bool
           True at positions the encoder should attend to (preprocess_batch
           convention). The encoder inverts this internally for the
           masked-max trick.
       query_bvecs, query_bvals : torch.Tensor, optional
           Query positions for decoding. Required iff ``encoder_only=False``.

       Returns
       -------
       latent : torch.Tensor of shape (N_voxels, latent_dim, 1)
           Per-voxel DISCUS embedding.
       signals : torch.Tensor of shape (N_voxels, 1, nb_query)
           Reconstructed signals at the query positions.
           Only returned when ``encoder_only=False``.
       """
       if self.encoder_only:

            observation_bvecs_si = self.si(observation_bvecs)
            latent = self.encoder(torch.cat([observation_bvecs_si, observation_bvals, observation_signals], dim=1), keep_mask)
            return latent

       else:
            observation_bvecs_si = self.si(observation_bvecs)
            query_bvecs_si = self.si(query_bvecs)
            latent = self.encoder(torch.cat([observation_bvecs_si, observation_bvals, observation_signals], dim=1), keep_mask)
            signals = self.decoder(latent, query_bvecs_si, query_bvals)
            return latent, signals


   def encoderblock(self, block_id, x, drop_mask):
        """One PointNet-style encoder block.

        Applies the block's stack of 1D convs (+ BatchNorm + activation) to get
        per-sample local features, then aggregates a masked max across the
        sample axis to get a global feature. Returns ``local || broadcast(global)``
        for all but the last block, which returns the global feature only.

        Parameters
        ----------
        block_id : int
            Index into ``self.encoder_blocks``.
        x : torch.Tensor of shape (N_voxels, in_channels, nb_obs)
        drop_mask : torch.Tensor of shape (N_voxels, 1, nb_obs), bool
            True at positions to drop from the masked-max (encoder convention).
        """
        input_points = x.shape[-1]

        x = self.encoder_blocks[block_id](x)
        local_features = x
        # Global feature = max over the observation set, excluding dropped positions.
        # The `-2*drop_mask` trick pushes dropped positions below the unmasked range
        # (the encoder ends in Tanh so kept features are in [-1, 1]; dropped become <= -1).
        global_features = torch.amax(local_features - 2*drop_mask, dim=2, keepdim=True)

        if block_id == len(self.encoder_blocks)-1:

            # last encoder block -> don't need broadcasted outputs
            return global_features

        else:

            global_features_block = torch.stack(input_points * [global_features], 2)[...,0]
            out = torch.cat([global_features_block, local_features], dim=1)
            return out


   def encoder(self, x, keep_mask):
        """Run the stack of encoder blocks to produce the latent code.

        Inverts the mask convention from "True = keep" (used outside) to
        "True = drop" (used by ``encoderblock``'s masked-max), then runs each
        block sequentially. The final block returns only the global feature,
        which is the per-voxel latent.
        """
        drop_mask = ~keep_mask  # True at positions to drop from masked-max.

        for block_id in range(len(self.encoder_blocks)):

            if self.use_checkpointing_encoder:

                x = checkpoint(self.encoderblock, block_id, x, drop_mask)

            else:

                x = self.encoderblock(block_id, x, drop_mask)

        return x

   def decoder(self, latent, bvecs, bvals):
        """Reconstruct signals at query (bvec, bval) positions from a latent.

        Concatenates the latent (broadcast across query positions) with the
        query bvec+bval, then runs the decoder MLP.
        """
        query = torch.cat([bvecs, bvals], dim=1)
        x = torch.cat([torch.cat(query.shape[-1]*[latent], dim=2), query], dim=1)

        if self.use_checkpointing_decoder:

            x = checkpoint(self.decoder_sequential, x)

        else:

            x = self.decoder_sequential(x)

        return x

   def si(self, input):
        """Sign-invariant b-vector embedding.

        Diffusion b-vectors define directions, not orientations: the signal
        S(b, g) equals S(b, -g). To bake this symmetry into the embedding,
        ``si(g) = f(g) + f(-g)`` where ``f`` is a shared MLP, so
        ``si(g) == si(-g)`` by construction.
        """
        if self.use_checkpointing_si:

            x1 = checkpoint(self.si_sequential, input)
            x2 = checkpoint(self.si_sequential, -input)

        else:

            x1 = self.si_sequential(input)
            x2 = self.si_sequential(-input)

        return x1 + x2

