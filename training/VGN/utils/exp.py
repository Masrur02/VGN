# utils/exp.py
import datetime
from pathlib import Path
import shutil

def setup_workdir(cfg, cfg_path=None, task_name=None):
    now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    if task_name is None:
        task_name = cfg["exp_name"]

    work_dir = Path(cfg["work_dir"]) / task_name / now

    ckpt_dir = work_dir / "checkpoints"
    log_dir  = work_dir / "logs"
    vis_dir  = work_dir / "vis"

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    # ---- CONFIG COPY ----
    if cfg_path is not None:
        shutil.copy(cfg_path, work_dir / "config.yaml")

    if task_name is not None:
        exp_cfg_path = f"config/exp/{task_name}.yaml"
        if Path(exp_cfg_path).exists():
            shutil.copy(exp_cfg_path, work_dir / "exp_config.yaml")

    return work_dir, ckpt_dir, log_dir, vis_dir