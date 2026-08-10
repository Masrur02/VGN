
"""
Cross-dataset evaluation for VGN.

Example:
    cd training

    python3 -m VGN.evaluation \
        --exp rellis2cityscapes \
        --ckpt ../checkpoints/vgn_latest_rellis.pth \
        --val-dir VGN/Dataset/cityscapes/val
"""

import argparse
import os

import cv2
import numpy as np
import torch
from tqdm import tqdm
from torchvision import transforms

from .trainer import TravLiteTrainer
from .utils.metrics import compute_full_metrics, compute_value_metrics


CUR_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CUR_DIR, "..", ".."))


def parse_args():
    parser = argparse.ArgumentParser("VGN Cross-Dataset Evaluation")

    parser.add_argument(
        "--exp",
        required=True,
        help="Experiment name, e.g. rugd2rellis or rellis2cityscapes",
    )

    parser.add_argument(
        "--ckpt",
        required=True,
        help="Path to trained VGN checkpoint",
    )

    parser.add_argument(
        "--val-dir",
        required=True,
        help="Target dataset validation image directory",
    )

    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional cache directory. Default: <val-dir>/<target>_cache",
    )

    parser.add_argument(
        "--save-dir",
        default=None,
        help="Optional output directory. Default: <repo>/<exp>_eval_results",
    )

    return parser.parse_args()


def load_model(trainer, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=trainer.device)

    trainer.trav_head.load_state_dict(ckpt["trav_head"])
    trainer.semantic_module.load_state_dict(ckpt["semantic_module"])
    trainer.student_planner.load_state_dict(ckpt["student_planner"])

    trainer.trav_head.eval()
    trainer.semantic_module.eval()
    trainer.student_planner.eval()

    print(f"Loaded checkpoint: {ckpt_path}")


def save_trav_map(trav, path):
    trav = np.squeeze(trav)
    trav = np.clip(trav, 0.0, 1.0)

    heat = cv2.applyColorMap(
        (trav * 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )

    cv2.imwrite(path, heat)


def save_value_map(value, path, goal, start=(1.0, 0.5)):
    value = np.squeeze(value)
    value = np.nan_to_num(value, nan=1.0, posinf=1.0)
    value = np.clip(value, 0.0, 1.0)

    heat = cv2.applyColorMap(
        ((1.0 - value) * 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )

    h, w = heat.shape[:2]

    sy, sx = int(start[0] * (h - 1)), int(start[1] * (w - 1))
    gy, gx = int(goal[0] * (h - 1)), int(goal[1] * (w - 1))

    cv2.circle(heat, (sx, sy), 10, (0, 255, 0), -1)
    cv2.circle(heat, (gx, gy), 10, (0, 0, 255), -1)

    cv2.imwrite(path, heat)


@torch.no_grad()
def run_evaluation(args):

    # ---------------------------------------------------------
    # Experiment setup
    # ---------------------------------------------------------

    if "2" not in args.exp:
        raise ValueError(
            "--exp must follow <source>2<target>, e.g. rugd2rellis"
        )

    target_dataset = args.exp.split("2", 1)[1]

    exp_cfg = os.path.join(
        CUR_DIR,
        "config",
        "exp",
        f"{args.exp}.yaml",
    )

    if not os.path.isfile(exp_cfg):
        raise FileNotFoundError(
            f"Experiment config not found: {exp_cfg}"
        )

    val_dir = os.path.abspath(args.val_dir)
    ckpt_path = os.path.abspath(args.ckpt)

    cache_dir = (
        os.path.abspath(args.cache_dir)
        if args.cache_dir
        else os.path.join(val_dir, f"{target_dataset}_cache")
    )

    save_root = (
        os.path.abspath(args.save_dir)
        if args.save_dir
        else os.path.join(
            PROJECT_ROOT,
            f"{args.exp}_eval_results",
        )
    )

    # ---------------------------------------------------------
    # Model
    # ---------------------------------------------------------

    trainer = TravLiteTrainer(exp_cfg_path=exp_cfg)
    device = trainer.device

    load_model(trainer, ckpt_path)

    # ---------------------------------------------------------
    # Output directories
    # ---------------------------------------------------------

    output_dirs = {
        "rgb": os.path.join(save_root, "rgb"),
        "trav_pred": os.path.join(save_root, "trav_pred"),
        "trav_gt": os.path.join(save_root, "trav_gt"),
        "value_pred": os.path.join(save_root, "value_pred"),
        "value_gt": os.path.join(save_root, "value_gt"),
    }

    for directory in output_dirs.values():
        os.makedirs(directory, exist_ok=True)

    # ---------------------------------------------------------
    # Image transform
    # ---------------------------------------------------------

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    images = sorted(
        x for x in os.listdir(val_dir)
        if x.lower().endswith((".png", ".jpg", ".jpeg"))
    )

    print(f"\nExperiment : {args.exp}")
    print(f"Target     : {target_dataset}")
    print(f"Images     : {len(images)}")
    print(f"Cache      : {cache_dir}")
    print(f"Output     : {save_root}\n")

    all_preds = []
    all_gts = []
    all_value_preds = []
    all_value_gts = []

    # ---------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------

    for name in tqdm(images, desc=f"Evaluating {target_dataset}"):

        img_path = os.path.join(val_dir, name)
        sample_id = os.path.splitext(name)[0]

        sample_cache = os.path.join(cache_dir, sample_id)

        trav_path = os.path.join(sample_cache, "trav.npy")
        goal_path = os.path.join(sample_cache, "goal.npy")
        value_path = os.path.join(sample_cache, "value.npy")

        if not all(
            os.path.isfile(p)
            for p in (trav_path, goal_path, value_path)
        ):
            continue

        # RGB
        img_bgr = cv2.imread(img_path)

        if img_bgr is None:
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        img_tensor = (
            transform(img_rgb)
            .unsqueeze(0)
            .to(device)
        )

        # Ground truth
        trav_gt = np.load(trav_path).astype(np.float32)

        goal = (
            np.load(goal_path)
            .astype(np.float32)
            .reshape(-1)
        )

        value_gt = np.load(value_path).astype(np.float32)

        # Traversability prediction
        _, _, hr_feats = trainer.loftup(img_tensor)

        sem_out = trainer.semantic_module(
            hr_feats.detach()
        )

        features = (
            sem_out[0]
            if isinstance(sem_out, tuple)
            else sem_out
        )

        trav_pred = torch.sigmoid(
            trainer.trav_head(
                features,
                out_size=(224, 224),
            )
        )

        # Value prediction
        goal_t = (
            torch.from_numpy(goal)
            .unsqueeze(0)
            .float()
            .to(device)
        )

        start_t = torch.tensor(
            [[1.0, 0.5]],
            dtype=torch.float32,
            device=device,
        )

        value_pred = trainer.student_planner(
            cost_map=1.0 - trav_pred,
            start=start_t,
            goal=goal_t,
        )

        trav_pred_np = trav_pred[0, 0].cpu().numpy()
        value_pred_np = value_pred[0, 0].cpu().numpy()

        # Save visualizations
        cv2.imwrite(
            os.path.join(
                output_dirs["rgb"],
                f"{sample_id}.png",
            ),
            img_bgr,
        )

        save_trav_map(
            trav_pred_np,
            os.path.join(
                output_dirs["trav_pred"],
                f"{sample_id}.png",
            ),
        )

        save_trav_map(
            trav_gt,
            os.path.join(
                output_dirs["trav_gt"],
                f"{sample_id}.png",
            ),
        )

        save_value_map(
            value_pred_np,
            os.path.join(
                output_dirs["value_pred"],
                f"{sample_id}.png",
            ),
            goal,
        )

        save_value_map(
            value_gt,
            os.path.join(
                output_dirs["value_gt"],
                f"{sample_id}.png",
            ),
            goal,
        )

        # Metrics
        all_preds.append(
            torch.from_numpy(trav_pred_np)[None, None]
        )

        all_gts.append(
            torch.from_numpy(trav_gt)[None, None]
        )

        all_value_preds.append(
            torch.from_numpy(value_pred_np)[None, None]
        )

        all_value_gts.append(
            torch.from_numpy(value_gt)[None, None]
        )

    if not all_preds:
        raise RuntimeError(
            "No valid evaluation samples found. "
            "Check --val-dir and cache directory."
        )

    # ---------------------------------------------------------
    # Final metrics
    # ---------------------------------------------------------

    metrics = compute_full_metrics(
        torch.cat(all_preds),
        torch.cat(all_gts),
    )

    metrics.update(
        compute_value_metrics(
            torch.cat(all_value_preds),
            torch.cat(all_value_gts),
        )
    )

    print("\n========== FINAL METRICS ==========")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    metrics_path = os.path.join(
        save_root,
        "metrics.txt",
    )

    with open(metrics_path, "w") as f:
        for key, value in metrics.items():
            f.write(f"{key}: {value}\n")

    print(f"\nResults saved to: {save_root}")


if __name__ == "__main__":
    run_evaluation(parse_args())

