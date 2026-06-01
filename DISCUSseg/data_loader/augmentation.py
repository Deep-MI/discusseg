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
from numbers import Number, Real
from typing import Union, Tuple, Any, Dict
import numpy as np
import torch


class ToTensor(object):
    """
    Convert ndarrays in sample to Tensors.
    
    Methods
    -------
    __call__
        Convert image.
    """

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Convert numpy arrays in the sample dict to torch tensors.

        `sample` is the dict produced by TrainValDataset/TestDataset
        __getitem__. `img` is rescaled to float32 in [0, 1]; all other
        present keys are wrapped with `torch.from_numpy`. Keys absent at
        inference time (label/weight) are skipped silently.
        """

        img = sample["img"]
        img = img.astype(np.float32)

        # Normalize image and clamp between 0 and 1
        img = np.clip(img / 255.0, a_min=0.0, a_max=1.0)

        # (HWC<->CHW transpose is handled in the dataset __getitem__, not here)
        sample["img"] = torch.from_numpy(img)
        sample["scale_factor"] = torch.from_numpy(sample["scale_factor"])

        # label and weight not included at inference time
        if "label" in sample:
            sample["label"] = torch.from_numpy(sample["label"])
        if "weight" in sample:
            sample["weight"] = torch.from_numpy(sample["weight"])
        if "bvecs" in sample:
            sample["bvecs"] = torch.from_numpy(sample["bvecs"])
        if "bvals" in sample:
            sample["bvals"] = torch.from_numpy(sample["bvals"])
        if "mask" in sample:
            sample["mask"] = torch.from_numpy(sample["mask"])

        return sample


class ZeroPad2D(object):
    """
    Pad the input with zeros to get output size.

    Attributes
    ----------
    output_size : Union[Number, Tuple[Number, Number]]
        Size of the output image either as Number or tuple of two Number.
    pos : str, Optional
        Position to put the input.

    Methods
    -------
    _pad
        Pads zeroes of image.
    __call__
        Cals _pad for sample.
    """
    def __init__(
            self,
            output_size: Union[Number, Tuple[Number, Number]],
            pos: Union[None, str] = 'top_left'
    ):
        """
        Initialize position and output_size (as Tuple[float]).

        Parameters
        ----------
        output_size : Union[Number, Tuple[Number, Number]]
            Size of the output image either as Number or
            tuple of two Number.
        pos : str, Optional
            Position to put the input. Default = 'top_left'.
        """
        if isinstance(output_size, Number):
            output_size = (int(output_size),) * 2
        self.output_size = output_size
        self.pos = pos

    def _pad(self, image: np.ndarray) -> np.ndarray:
        """
        Pad the input image with zeros.

        Parameters
        ----------
        image : np.ndarray
            The image to pad.

        Returns
        -------
        padded_img : np.ndarray
            Original image with padded zeros.
        """
        if len(image.shape) == 2:
            h, w = image.shape
            padded_img = np.zeros(self.output_size, dtype=image.dtype)
            if self.pos == "top_left":
                padded_img[0:h, 0:w] = image
        else:
            h, w, c = image.shape
            padded_img = np.zeros(self.output_size + (c,), dtype=image.dtype)
            if self.pos == "top_left":
                padded_img[0:h, 0:w, 0:c] = image

        return padded_img

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        Pad the image, label and weights.

        Parameters
        ----------
        sample : Dict[str, Any]
            Sample image.

        Returns
        -------
        Dict[str, Any]
            Dictionary including the padded image, label, weight and scale factor.
        """

        sample["img"] = self._pad(sample["img"])
        if "label" in sample:
            sample["label"] = self._pad(sample["label"])
        if "weight" in sample:
            sample["weight"] = self._pad(sample["weight"])
        if "mask" in sample:
            sample["mask"] = self._pad(sample["mask"])

        return sample


class AddGaussianNoise(object):
    """
    Add gaussian noise to sample.

    Attributes
    ----------
    std
        Standard deviation.
    mean
        Gaussian mean.

    Methods
    -------
    __call__
        Adds noise to scale factor.
    """
    def __init__(self, mean: Real = 0, std: Real = 0.1):
        """
        Construct object.

        Parameters
        ----------
        mean : Real
            Gaussian mean. Default = 0.
        std : Real
            Standard deviation. Default = 0.1.
        """
        self.std = std
        self.mean = mean

    def __call__(self, sample: Dict[str, Real]) -> Dict[str, Real]:
        """
        Add gaussian noise to scalefactor.

        Parameters
        ----------
        sample : Dict[str, Real]
            Sample data to add noise.

        Returns
        -------
        Dict[str, Real]
            Sample with noise.
        """

        sf = sample["scale_factor"]
        sample["scale_factor"] = sf + torch.randn(1) * self.std + self.mean

        return sample

