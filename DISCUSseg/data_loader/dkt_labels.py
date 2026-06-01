"""
DKT label-scheme constants and helpers.

This fork uses the DKT (Desikan-Killiany-Tourville) label scheme exclusively.

- ``DKT_FULL_LABELS``: FreeSurfer label IDs corresponding to the full label
  space (used for the axial/coronal networks and the final post-processed
  prediction).
- ``map_prediction_sagittal2full``: remaps a sagittal-network prediction
  (reduced 52-class space) onto the full label space.
"""
import numpy as np
from numpy import typing as npt


DKT_FULL_LABELS = np.array([   0,    2,    4,    5,    7,    8,   10,   11,   12,   13,   14,
                               15,   16,   17,   18,   24,   26,   28,   31,   41,   43,   44,
                               46,   47,   49,   50,   51,   52,   53,   54,   58,   60,   63,
                               77,  192, 1002, 1003, 1005, 1006, 1007, 1008, 1009, 1010, 1011,
                               1012, 1013, 1014, 1015, 1016, 1017, 1018, 1019, 1020, 1021, 1022,
                               1023, 1024, 1025, 1026, 1027, 1028, 1029, 1030, 1031, 1034, 1035,
                               2002, 2005, 2010, 2012, 2013, 2014, 2016, 2017, 2021, 2022, 2023,
                               2024, 2025, 2028])


def map_prediction_sagittal2full(
        prediction_sag: npt.NDArray,
        num_classes: int = 52,
) -> np.ndarray:
    """Remap the prediction on the sagittal network to full label space used by coronal and axial networks.

    Create full aparc.DKTatlas+aseg.mgz.

    Parameters
    ----------
    prediction_sag : npt.NDArray
        sagittal prediction (labels)
    num_classes : int
        number of SAGITTAL classes. Only DKT (52) is supported in this fork (Default value = 52).

    Returns
    -------
    np.ndarray
        Remapped prediction
    """
    if num_classes != 52:
        raise ValueError(f"Unsupported num_classes={num_classes} (this fork only supports the DKT sagittal scheme with 52 classes)")

    # DKT sagittal -> full label space
    idx_list = np.array([ 0,  5,  6,  7,  8,  9, 10, 11, 12, 13,  1,  2,  3, 14, 15,  4, 16,
                          17, 18,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
                          20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
                          37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 21, 23,
                          28, 30, 31, 32, 34, 35, 39, 40, 41, 42, 43, 46], dtype=np.int16)
    return prediction_sag[:, idx_list, :, :]
