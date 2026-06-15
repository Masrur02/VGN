import sys
import random
from pathlib import Path

import numpy as np
import torch

from VGN.trainer import TravLiteTrainer


THIS_DIR = Path(__file__).resolve().parent


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":

    set_seed(0)

    if len(sys.argv) < 2:
        raise ValueError(
            "Usage: python train.py <exp_name>"
        )

    exp_name = sys.argv[1]

    exp_cfg_path = str(
        THIS_DIR / "config" / "exp" / f"{exp_name}.yaml"
    )

    print(f"[INFO] Using experiment config: {exp_cfg_path}")

    trainer = TravLiteTrainer(
        exp_cfg_path=exp_cfg_path
    )

    trainer.run()