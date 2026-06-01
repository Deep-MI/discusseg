# Copyright 2019 Image Analysis Lab, German Center for Neurodegenerative Diseases (DZNE), Bonn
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
from torchvision import transforms
from torch.utils.data import DataLoader
import yacs.config
from DISCUSseg.data_loader import dataset as dset
from DISCUSseg.data_loader.augmentation import ToTensor, ZeroPad2D, AddGaussianNoise

def get_dataloader(cfg: yacs.config.CfgNode, mode: str, test_data=None):

    """Create the dataset and pytorch data loader.

    Parameters
    ----------
    cfg : yacs.config.CfgNode
        configuration node
    mode : str
        loading data for train, val and test mode
    test_data : tuple, optional
        Only used in test mode. A (images, mask, bvecs, bvals) tuple of
        pre-loaded arrays from the caller. Required for mode='test'.

    Returns
    -------
    torch.utils.data.DataLoader
        dataloader with given configs and mode
    """
    assert mode in ["train", "val", "test"], f"dataloader mode is incorrect {mode}"

    padding_size = cfg.DATA.PADDED_SIZE
    # ToTensor divides uint8 by 255 and scales to [0,1]
    tfs = [ZeroPad2D((padding_size, padding_size)), ToTensor()]
    if mode == "train" and "Gaussian" in cfg.DATA.AUG:
        # Gaussian noise on the scale_factors
        tfs.append(AddGaussianNoise(mean=0, std=0.1))
    transform = transforms.Compose(tfs)

    if mode == "train":
        dataset = dset.TrainValDataset(mode, cfg, transform)
        dataloader = DataLoader(
            dataset,
            batch_size=cfg.TRAIN.BATCH_SIZE,
            num_workers=cfg.TRAIN.NUM_WORKERS,
            shuffle=True,
            pin_memory=True,
        )

    elif mode == "val":
        dataset = dset.TrainValDataset(mode, cfg, transform)
        dataloader = DataLoader(
            dataset,
            batch_size=cfg.TRAIN.VAL_BATCH_SIZE,
            num_workers=cfg.TRAIN.NUM_WORKERS,
            shuffle=False,
            pin_memory=True,
        )

    elif mode == "test":
        images, mask, bvecs, bvals = test_data
        dataset = dset.TestDataset(images, masks=mask, bvecs=bvecs, bvals=bvals, transforms=transform)
        dataloader = DataLoader(
            dataset,
            batch_size=cfg.TEST.BATCH_SIZE,
            num_workers=cfg.TRAIN.NUM_WORKERS,
            shuffle=False,
            pin_memory=True,
        )

    return dataloader
