#!/usr/bin/env python3
"""Run the repository's MMDetection test.py after fixing all RNG seeds."""

import argparse
import os
import random
import runpy
import sys

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--seed", type=int, required=True)
    args, remaining = parser.parse_known_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(args.seed)

    print("P4_REPEAT_EVAL_SEED={}".format(args.seed), flush=True)
    sys.argv = ["test.py"] + remaining
    runpy.run_path("test.py", run_name="__main__")


if __name__ == "__main__":
    main()
