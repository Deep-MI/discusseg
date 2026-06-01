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

import argparse
import json
import sys

# IMPORTS
from DISCUSseg.train import Trainer
from DISCUSseg.utils import misc
from DISCUSseg.utils.load_config import get_config
from DISCUSseg.utils.parser_defaults import FASTSURFER_ROOT
from os.path import join
import faulthandler
faulthandler.enable()
from DISCUSseg.utils import logging
logger = logging.getLogger(__name__)

def make_parser() -> argparse.ArgumentParser:
    """
    Build the CLI argument parser for training (run_model.py).

    Flags:
      --cfg <path>     : path to the yacs yaml config (required).
      --aug <name> ... : repeatable; overrides cfg.DATA.AUG.
      opts             : trailing key/value pairs, merged into the cfg
                          (see DISCUSseg/config/defaults.py).

    Returns
    -------
    argparse.ArgumentParser
        The parser object.
    """
    parser = argparse.ArgumentParser(description="Segmentation")

    parser.add_argument(
        "--cfg",
        dest="cfg_file",
        help="Path to the config file",
        default=FASTSURFER_ROOT / "DISCUSseg/config/example_discusseg_config.yaml",
        type=str,
    )
    parser.add_argument(
        "--aug", action="append", help="List of augmentations to use.", default=None
    )

    parser.add_argument(
        "opts",
        help="See DISCUSseg/config/defaults.py for all options",
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser



def main(args):
    """
    Load the cfg, resolve the experiment id and summary/config log paths,
    persist the resolved cfg, then construct and run the Trainer.
    """
    cfg = get_config(args)

    if args.aug is not None:
        cfg.DATA.AUG = args.aug

    summary_path = misc.check_path(join(cfg.LOG_DIR, "summary"))
    if cfg.EXPR_NUM == "Default":
        cfg.EXPR_NUM = str(
            misc.find_latest_experiment(join(cfg.LOG_DIR, "summary")) + 1
        )

    if cfg.TRAIN.RESUME and cfg.TRAIN.RESUME_EXPR_NUM != "Default":
        cfg.EXPR_NUM = cfg.TRAIN.RESUME_EXPR_NUM

    cfg.SUMMARY_PATH = misc.check_path(join(summary_path, "{}".format(cfg.EXPR_NUM)))
    cfg.CONFIG_LOG_PATH = misc.check_path(
        join(cfg.LOG_DIR, "config", "{}".format(cfg.EXPR_NUM))
    )

    with open(join(cfg.CONFIG_LOG_PATH, "config.yaml"), "w") as json_file:
        json.dump(cfg, json_file, indent=2)

    trainer = Trainer(cfg=cfg)
    trainer.run()


if __name__ == "__main__":
    parser = make_parser()
    if len(sys.argv) == 1:
        parser.print_help()
    args = parser.parse_args()
    main(args)
