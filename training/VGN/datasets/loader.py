# datasets/loader.py

import random
import numpy as np
import torch
import yaml

from torch.utils.data import DataLoader

from .rugd import RUGDDataset
from .rellis import RellisDataset
from .goose import GooseDataset
from .tartan import TartanDataset
from .navitrace import NaviTraceDataset
from .cityscapes import CityscapesDataset

from .pipelines.transforms import build_pipeline


# --------------------------------------------------------
# Worker seed init
# --------------------------------------------------------

def worker_init_fn(worker_id):
    seed = 0 + worker_id
    np.random.seed(seed)
    random.seed(seed)


# --------------------------------------------------------
# Build DataLoader
# --------------------------------------------------------

def build_loader(cfg_path, split="train"):

    # ---- Load config ----
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    dataset_name = cfg["name"].lower()

    # ---- Build pipeline ----
    pipeline_cfg = cfg[f"{split}_pipeline"]
    pipeline = build_pipeline(pipeline_cfg)

    # ---- Dataset selection ----
    if dataset_name == "rugd":

        dataset = RUGDDataset(
            root=cfg["root"],
            split=split,
            pipeline=pipeline
        )

    elif dataset_name == "rellis":

        dataset = RellisDataset(
            root=cfg["root"],
            split=split,
            pipeline=pipeline
        )

    elif dataset_name == "goose":

        dataset = GooseDataset(
            root=cfg["root"],
            split=split,
            pipeline=pipeline
        )

    elif dataset_name == "navitrace":

        dataset = NaviTraceDataset(
            root=cfg["root"],
            split=split,
            pipeline=pipeline
        )

    elif dataset_name == "cityscapes":

        dataset = CityscapesDataset(
            root=cfg["root"],
            split=split,
            pipeline=pipeline
        )


    elif dataset_name == "tartan":

        dataset = TartanDataset(
            root=cfg["root"],
            split=split,
            pipeline=pipeline
        )

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # ---- Deterministic generator ----
    g = torch.Generator()
    g.manual_seed(0)

    # ---- DataLoader ----
    loader = DataLoader(
        dataset,
        batch_size=cfg[split]["batch_size"],
        shuffle=cfg[split]["shuffle"],
        num_workers=cfg["num_workers"],
        pin_memory=True,
        drop_last=True,
        worker_init_fn=worker_init_fn,
        generator=g
    )

    return loader