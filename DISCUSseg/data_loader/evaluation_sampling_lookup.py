"""
Named DWI subsampling index sets used at evaluation/inference time.

Each entry maps a sampling name to the array of DWI indices that the DISCUS
encoder consumes as its fixed observation set (see preprocess_batch with
`index_observation=True` and `subsampling="fixed"`).
"""
import numpy as np

sampling_lookup = dict()
sampling_lookup["hcp-b1000-90"] = np.arange(90)
sampling_lookup["hcp-b1000-50"] = np.array([0,1,2,3,4,5,7,8,9,11,12,13,14,15,16,17,18,19,20,21,23,25,26,27,29,30,31,32,33,35,37,38,39,40,41,43,44,45,46,47,48,49,52,55,56,59,62,71,74,77])
sampling_lookup["hcp-b1000-30"] = np.array([0,2,3,4,5,7,9,11,12,13,17,18,19,20,21,23,25,26,27,29,30,31,32,33,43,45,47,55,62,74])
sampling_lookup["hcp-b1000-20"] = np.array([0,2,5,7,12,17,18,19,21,23,25,26,27,30,31,45,47,55,62,74])
sampling_lookup["hcp-b1000-10"] = np.array([17,19,21,25,26,27,30,31,45,55])
sampling_lookup["hcp-b1000-6"] = np.array([17, 19, 21, 26, 30, 31])
sampling_lookup["hcp-ss-first-30"] = np.array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29])
sampling_lookup["adni_b1000_48"] = np.arange(48)
