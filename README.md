# DISCUSseg

Learning-based anatomical segmentation of **diffusion-weighted MR (dMRI) images** with **arbitrary q-space sampling**. A trained model handles datasets that differ in the number of DWIs and their b-vector / b-value distributions without per-protocol retraining or diffusion-tensor pre-fitting.

DISCUSseg combines two ideas:
- **DISCUS** — a geometric deep-learning encoder that maps an arbitrarily-sampled set of (b-vector, b-value, signal) triples per voxel into a fixed-length latent code (see [Ewert and Kügler et al., *Imaging Neuroscience* 2024](https://doi.org/10.1162/imag_a_00121)).
- **FastSurferVINN** — a resolution-independent segmentation network for brain MRI (see [Henschel and Kügler et al., *NeuroImage* 2022](https://doi.org/10.1016/j.neuroimage.2022.118933)).

The DISCUS encoder converts the variable-size DWI stack into per-voxel feature vectors of fixed dimension; FastSurferVINN consumes those features (plus the mean-b0 image) to produce a DKT-atlas brain segmentation.

![DISCUSseg method overview: DISCUS encodes a variable number of DWIs (with their q-vectors) into a fixed-dimension per-voxel embedding, which is concatenated with the mean-b0 image and segmented by FastSurferVINN.](method.png)

> **About this fork:** DISCUSseg is a fork of [FastSurfer](https://github.com/Deep-MI/FastSurfer). The FastSurfer license and architecture are preserved; this fork adds the DISCUS diffusion-signal encoder and modifies training/inference for DWI data.

## Quick start

### Inference

Once you have the trained checkpoints (3 segmentation networks + 3 DISCUS encoders, one per anatomical plane) and have prepared a CSV listing your subject ids, run:

```bash
python -m DISCUSseg.run_prediction \
    --ckpt_ax        <axial_checkpoint.pkl> \
    --ckpt_cor       <coronal_checkpoint.pkl> \
    --ckpt_sag       <sagittal_checkpoint.pkl> \
    --ckpt_ax_discus  <axial_discus_checkpoint.pkl> \
    --ckpt_cor_discus <coronal_discus_checkpoint.pkl> \
    --ckpt_sag_discus <sagittal_discus_checkpoint.pkl> \
    --cfg_ax  <axial_config.yaml> \
    --cfg_cor <coronal_config.yaml> \
    --cfg_sag <sagittal_config.yaml> \
    --subsampling_name hcp-b1000-10 \
    --mean_b0_path "/path/to/{}/mean_b0.nii.gz" \
    --dwi_path     "/path/to/{}/dwi.nii.gz" \
    --bvals_path   "/path/to/{}/bvals" \
    --bvecs_path   "/path/to/{}/bvecs" \
    --mask_path    "/path/to/{}/brain_mask.nii.gz" \
    --csv_file <subject_ids.txt> \
    --sd       <output_dir>
```

Paths with `{}` are formatted per subject id. `--subsampling_name` selects a fixed DWI observation set from `DISCUSseg/data_loader/evaluation_sampling_lookup.py` (e.g. `hcp-b1000-10`, `adni_b1000_48`, ...). The output segmentation uses FreeSurfer label IDs — see `discusseg_label_lut.tsv` at the project root for the id → name mapping.

### Training

```bash
python -m DISCUSseg.run_model --cfg DISCUSseg/config/example_discusseg_config.yaml
```

Train one segmentation network per anatomical plane (`axial`, `coronal`, `sagittal`). For each plane, copy the example config, set `DATA.PLANE`, and adjust paths + hyperparameters for your site.

## Configuration

- **Template config**: [`DISCUSseg/config/example_discusseg_config.yaml`](DISCUSseg/config/example_discusseg_config.yaml) — heavily commented; placeholders marked with `# <— specify` for everything you need to set per site (input/label paths, subject id lists, pretrained DISCUS encoder path, validation indices).
- **All available options and defaults**: [`DISCUSseg/config/defaults.py`](DISCUSseg/config/defaults.py).
- **Output label LUT**: [`discusseg_label_lut.tsv`](discusseg_label_lut.tsv) — the 80 FreeSurfer label IDs DISCUSseg outputs in the DKT scheme, mapped to their names.

## Citing

If you use DISCUSseg in your work, please cite the DISCUSseg paper:

> _Ewert C, Kügler D, Reuter M. **Learning-based Segmentation of Diffusion-Weighted MR Images with Arbitrary q-Space Samplings**. Imaging Neuroscience 2026._ https://doi.org/10.1162/IMAG.a.1183

## Built on

DISCUSseg builds on and incorporates work from:

- **DISCUS** — the diffusion-signal encoder (Ewert and Kügler et al., 2024). https://doi.org/10.1162/imag_a_00121
- **FastSurfer / FastSurferVINN** — the segmentation backbone (Henschel et al., 2020 / 2022). https://github.com/Deep-MI/FastSurfer
- **PyTorch3D** — three quaternion utility functions vendored under BSD-3-Clause; see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) for details. https://github.com/facebookresearch/pytorch3d

## References

_Ewert C, Kügler D, Reuter M. Learning-based Segmentation of Diffusion-Weighted MR Images with Arbitrary q-Space Samplings. Imaging Neuroscience 2026. https://doi.org/10.1162/IMAG.a.1183_

_Ewert C*, Kügler D*, Stirnberg R, Koch A, Yendiki A, Reuter M (*co-first). Geometric Deep Learning for Diffusion MRI Signal Reconstruction with Continuous Samplings (DISCUS). Imaging Neuroscience 2 (2024), 1-18. https://doi.org/10.1162/imag_a_00121_

_Henschel L, Conjeti S, Estrada S, Diers K, Fischl B, Reuter M. FastSurfer - A fast and accurate deep learning based neuroimaging pipeline. NeuroImage 219 (2020), 117012. https://doi.org/10.1016/j.neuroimage.2020.117012_

_Henschel L*, Kuegler D*, Reuter M. (*co-first). FastSurferVINN: Building Resolution-Independence into Deep Learning Segmentation Methods - A Solution for HighRes Brain MRI. NeuroImage 251 (2022), 118933. http://dx.doi.org/10.1016/j.neuroimage.2022.118933_

## Intended use

This software is intended for **research** purposes only. Outputs may be used to aggregate population data, compare groups, etc. The results should not be used for clinical decision support in individual cases. For any single image, results may be unreliable (head motion, imaging artefacts, processing errors, sequences outside the trained distribution). Always perform visual QC on outputs. No contributor shall be liable for any damages; see [LICENSE](LICENSE).

## License

This project is released under the [Apache License 2.0](LICENSE).

A small number of utility functions are vendored from third-party projects under their own permissive licenses. See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) for the full list and original copyright notices.
