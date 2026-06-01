from yacs.config import CfgNode as CN

_C = CN()

# ---------------------------------------------------------------------------- #
# Model options
# ---------------------------------------------------------------------------- #
_C.MODEL = CN()

# Name of model
_C.MODEL.MODEL_NAME = "FastSurferVINN"

# Number of classes to predict, including background
_C.MODEL.NUM_CLASSES = 79

# Loss function, combined = dice loss + cross entropy, combined2 = dice loss + boundary loss
_C.MODEL.LOSS_FUNC = "combined"

# Filter dimensions for DenseNet (all layers same)
_C.MODEL.NUM_FILTERS = 71

# Filter dimensions for Input Interpolation block (currently all the same)
_C.MODEL.NUM_FILTERS_INTERPOL = 32

# Number of UNet layers in Basenetwork (including bottleneck layer!)
_C.MODEL.NUM_BLOCKS = 5

# Number of input channels (slice thickness)
_C.MODEL.NUM_CHANNELS = 7

# Height of convolution kernels
_C.MODEL.KERNEL_H = 3

# Width of convolution kernels
_C.MODEL.KERNEL_W = 3

# size of Classifier kernel
_C.MODEL.KERNEL_C = 1

# Stride during convolution
_C.MODEL.STRIDE_CONV = 1

# Stride during pooling
_C.MODEL.STRIDE_POOL = 2

# Size of pooling filter
_C.MODEL.POOL = 2

# The height of segmentation model (after interpolation layer)
_C.MODEL.HEIGHT = 256

# The width of segmentation model
_C.MODEL.WIDTH = 256

# The base resolution of the segmentation model (after interpolation layer)
_C.MODEL.BASE_RES = 1.0

# Interpolation mode for up/downsampling in Flex networks
_C.MODEL.INTERPOLATION_MODE = "bilinear"

# Crop positions for up/downsampling in Flex networks
_C.MODEL.CROP_POSITION = "top_left"

# Out Tensor dimensions for interpolation layer
_C.MODEL.OUT_TENSOR_WIDTH = 320
_C.MODEL.OUT_TENSOR_HEIGHT = 320

_C.DISCUS_MODEL = CN()
_C.DISCUS_MODEL.PRETRAINED = False
_C.DISCUS_MODEL.PRETRAINED_INITIALIZE_FROM = None
_C.DISCUS_MODEL.SINGLE_TASK = False
_C.DISCUS_MODEL.DUAL_TASK = False
_C.DISCUS_MODEL.SINGLE_TASK_ROTATION = None        # "voxel" | None
_C.DISCUS_MODEL.SINGLE_TASK_SUBSAMPLING = "slice"  # "voxel" | "slice" | "fixed"
_C.DISCUS_MODEL.ORIGIN_AUGMENTATION = True
_C.DISCUS_MODEL.VALIDATION_INDICES = []
_C.DISCUS_MODEL.QUERY_FRACTION = 0.4
_C.DISCUS_MODEL.SI_DIMS = [3, 128, 128, 128,128]
_C.DISCUS_MODEL.ENCODER_DIMS = [[130,128,128,128],[256,128,128,128],[256,128,128,16]]
_C.DISCUS_MODEL.DECODER_DIMS = [145,128,128,1]
_C.DISCUS_MODEL.CHECKPOINTING_SI = False
_C.DISCUS_MODEL.CHECKPOINTING_ENCODER = False
_C.DISCUS_MODEL.CHECKPOINTING_DECODER = False
_C.DISCUS_MODEL.TRAIN_DISCUS_FROM_EPOCH = -1

# ---------------------------------------------------------------------------- #
# Training options
# ---------------------------------------------------------------------------- #
_C.TRAIN = CN()

# input batch size for training
_C.TRAIN.BATCH_SIZE = 16

# how many batches to wait before logging training status
_C.TRAIN.LOG_INTERVAL = 50

# Resume training from the latest checkpoint in the output directory.
_C.TRAIN.RESUME = False

# The experiment number to resume from
_C.TRAIN.RESUME_EXPR_NUM = "Default"

# number of epochs to train
_C.TRAIN.NUM_EPOCHS = 30

# number of steps (iteration) which depends on dataset
_C.TRAIN.NUM_STEPS = 10

# To fine tune model or not
_C.TRAIN.FINE_TUNE = False

# checkpoint period
_C.TRAIN.CHECKPOINT_PERIOD = 2

# number of worker for dataloader
_C.TRAIN.NUM_WORKERS = 8

_C.TRAIN.VAL_BATCH_SIZE = 8

# ---------------------------------------------------------------------------- #
# Testing options
# ---------------------------------------------------------------------------- #
_C.TEST = CN()

# input batch size for testing
_C.TEST.BATCH_SIZE = 16

# ---------------------------------------------------------------------------- #
# Participant ID splits (train / val / test subject IDs)
# ---------------------------------------------------------------------------- #
_C.PARTICIPANT_IDS = CN()
_C.PARTICIPANT_IDS.TRAIN = []
_C.PARTICIPANT_IDS.VAL = []
_C.PARTICIPANT_IDS.TEST = []
# ---------------------------------------------------------------------------- #
# Data options
# ---------------------------------------------------------------------------- #

_C.DATA = CN()


_C.DATA.B0_SLICES = 3
_C.DATA.NUM_DWI = 0
_C.DATA.INPUT_IMGDATA = []
_C.DATA.WEIGHTS_AXI_COR = None
_C.DATA.WEIGHTS_SAG = None
_C.DATA.LABELS_AXI_COR = None
_C.DATA.LABELS_SAG = None
_C.DATA.MASK = None
_C.DATA.BVECS = None
_C.DATA.BVALS = None
_C.DATA.RESTRICT_SUBJECTS = 0

# The plane to load ['axial', 'coronal', 'sagittal']
_C.DATA.PLANE = "coronal"

# Edge length of one (square) input slice in pixels.
_C.DATA.IMG_EDGE_LENGTH = 256

# the size that all inputs are padded to
_C.DATA.PADDED_SIZE = 320

# Augmentations
_C.DATA.AUG = ["Scaling", "Translation"]

# ---------------------------------------------------------------------------- #
# DataLoader options (common for test and train)
# ---------------------------------------------------------------------------- #
_C.DATA_LOADER = CN()

# Number of data loader workers
_C.DATA_LOADER.NUM_WORKERS = 8

# Load data to pinned host memory.
_C.DATA_LOADER.PIN_MEMORY = True

# ---------------------------------------------------------------------------- #
# Optimizer options
# ---------------------------------------------------------------------------- #
_C.OPTIMIZER = CN()

# Base learning rate.
_C.OPTIMIZER.BASE_LR = 0.01

# Learning rate scheduler: "cosineWarmRestarts" or "NoScheduler"/None.
_C.OPTIMIZER.LR_SCHEDULER = "cosineWarmRestarts"

# cosineWarmRestarts parameters
_C.OPTIMIZER.ETA_MIN = 0.0001
_C.OPTIMIZER.T_ZERO = 10
_C.OPTIMIZER.T_MULT = 2

# Stop stepping the scheduler after this epoch; remaining epochs train at the last LR.
_C.OPTIMIZER.SCHEDULER_FREEZE_AFTER_EPOCH = 70

# L2 regularization (used by adam, adamW)
_C.OPTIMIZER.WEIGHT_DECAY = 1e-4

# Optimization method: "adam", "adamW", or "rmsprop"
_C.OPTIMIZER.OPTIMIZING_METHOD = "adamW"

# ---------------------------------------------------------------------------- #
# Misc options
# ---------------------------------------------------------------------------- #

# Number of GPUs to use
_C.NUM_GPUS = 1

# log directory for run
_C.LOG_DIR = "./experiments"

# experiment number
_C.EXPR_NUM = "Default"

# Note that non-determinism may still be present due to non-deterministic
# operator implementations in GPU operator libraries.
_C.RNG_SEED = 1

_C.SUMMARY_PATH = "FastSurferVINN/summary/FastSurferVINN_coronal"
_C.CONFIG_LOG_PATH = "FastSurferVINN/config/FastSurferVINN_coronal"


# ---------------------------------------------------------------------------- #
# Debug capture — for the smoke-test harness only (smoke_test/train_capture.py)
#
# Defaults are OFF; normal training never enters the capture path.
#
# When CAPTURE_TENSORS is True, the training loop becomes a forward-only
# capture: it saves per-batch input / DISCUS-embedding / output tensors to
# CAPTURE_DIR (one .pt per batch), skips the backward and optimizer.step()
# calls, and switches the model to .eval() so BatchNorm statistics do not
# update. The captured tensors are then byte-compared against a reference
# set to confirm bit-exact reproducibility after code changes.
#
# Leave CAPTURE_TENSORS False unless you are running the smoke harness.
# ---------------------------------------------------------------------------- #
_C.DEBUG = CN()
_C.DEBUG.CAPTURE_TENSORS = False     # OFF by default; only True in the smoke capture run.
_C.DEBUG.CAPTURE_DIR = ""            # output dir for per-batch .pt dumps; ignored when CAPTURE_TENSORS=False.
_C.DEBUG.CAPTURE_MAX_BATCHES = 5     # only the first N batches are captured.


def get_cfg_defaults():
    """Get a yacs CfgNode object with default values for my_project."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    return _C.clone()
