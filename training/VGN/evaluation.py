# ---- This code is for generating the Cross-environment generalization results -------

import os
import sys
import cv2
import torch
import numpy as np

from tqdm import tqdm
from torchvision import transforms

# =========================================================
# PATH FIX
# =========================================================

CUR_DIR = os.path.dirname(os.path.abspath(__file__))

FU_ROOT = os.path.abspath(
    os.path.join(CUR_DIR, "..")
)

sys.path.insert(0, FU_ROOT)

# =========================================================
# IMPORTS
# =========================================================

from .trainer import TravLiteTrainer

from .utils.metrics import (
    compute_full_metrics,
    compute_value_metrics
)

# =========================================================
# CONFIG
# =========================================================

CKPT_PATH = "/home/soicroot/Downloads/test/VGN/work_dirs/vgn_latest_rellis.pth"

VAL_DIR = "/home/soicroot/Downloads/test/VGN/training/VGN/Dataset/cityscapes/val"

CACHE_DIR = "/home/soicroot/Downloads/test/VGN/training/VGN/Dataset/cityscapes/val/cityscapes_cache"

SAVE_ROOT = "/home/soicroot/Downloads/test/VGN/rellis2cityscapes_eval_results"

DATASET_NAME = "cityscapes"

# =========================================================
# LOAD MODEL
# =========================================================

def load_model(trainer, ckpt_path, device):

    ckpt = torch.load(
        ckpt_path,
        map_location=device
    )

    trainer.trav_head.load_state_dict(
        ckpt["trav_head"]
    )

    trainer.semantic_module.load_state_dict(
        ckpt["semantic_module"]
    )

    trainer.student_planner.load_state_dict(
        ckpt["student_planner"]
    )

    trainer.trav_head.eval()

    trainer.semantic_module.eval()

    trainer.student_planner.eval()

    print(f"\nLoaded checkpoint:\n{ckpt_path}")

# =========================================================
# SAVE FUNCTIONS
# =========================================================

def save_trav_map(trav, save_path):

    if isinstance(trav, torch.Tensor):
        trav = trav.detach().cpu().numpy()

    trav = np.squeeze(trav)

    trav = np.clip(trav, 0.0, 1.0)

    heat = (trav * 255).astype(np.uint8)

    heat = cv2.applyColorMap(
        heat,
        cv2.COLORMAP_JET
    )

    cv2.imwrite(save_path, heat)

def draw_start_goal(img, start, goal):

    H, W = img.shape[:2]

    sy = int(start[0] * (H - 1))
    sx = int(start[1] * (W - 1))

    gy = int(goal[0] * (H - 1))
    gx = int(goal[1] * (W - 1))

    cv2.circle(
        img,
        (sx, sy),
        10,
        (0, 255, 0),
        -1
    )

    cv2.circle(
        img,
        (gx, gy),
        10,
        (0, 0, 255),
        -1
    )

    return img

def save_cost_vis(
    cost_field,
    save_path,
    goal,
    start=(1.0, 0.5)
):

    if isinstance(cost_field, torch.Tensor):
        cost_field = cost_field.detach().cpu().numpy()

    cost_field = np.squeeze(cost_field)

    cost_field = np.nan_to_num(
        cost_field,
        nan=1.0,
        posinf=1.0
    )

    cost_field = np.clip(
        cost_field,
        0.0,
        1.0
    )

    vis = 1.0 - cost_field

    heat = (vis * 255).astype(np.uint8)

    heat = cv2.applyColorMap(
        heat,
        cv2.COLORMAP_JET
    )

    overlay = np.ascontiguousarray(
        heat.copy()
    )

    overlay = draw_start_goal(
        overlay,
        start,
        goal
    )

    cv2.imwrite(save_path, overlay)

# =========================================================
# MAIN
# =========================================================

@torch.no_grad()
def run_evaluation():

    # =====================================================
    # MODEL
    # =====================================================

    trainer = TravLiteTrainer(
    exp_cfg_path="VGN/config/exp/rellis2cityscapes.yaml"
        )

    device = trainer.device

    load_model(
        trainer,
        CKPT_PATH,
        device
    )

    # =====================================================
    # OUTPUT DIRS
    # =====================================================

    rgb_dir         = os.path.join(SAVE_ROOT, "rgb")
    trav_pred_dir   = os.path.join(SAVE_ROOT, "trav_pred")
    trav_gt_dir     = os.path.join(SAVE_ROOT, "trav_gt")
    value_pred_dir  = os.path.join(SAVE_ROOT, "value_pred")
    value_gt_dir    = os.path.join(SAVE_ROOT, "value_gt")

    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(trav_pred_dir, exist_ok=True)
    os.makedirs(trav_gt_dir, exist_ok=True)
    os.makedirs(value_pred_dir, exist_ok=True)
    os.makedirs(value_gt_dir, exist_ok=True)

    # =====================================================
    # TRANSFORM
    # =====================================================

    transform = transforms.Compose([

        transforms.ToPILImage(),

        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])

    # =====================================================
    # IMAGE LIST
    # =====================================================

    img_list = sorted(os.listdir(VAL_DIR))

    img_list = [

        x for x in img_list

        if x.lower().endswith(
            (".png", ".jpg", ".jpeg")
        )

    ]

    print(f"\nTotal images: {len(img_list)}")

    # =====================================================
    # METRICS STORAGE
    # =====================================================

    all_preds = []
    all_gts = []

    all_value_preds = []
    all_value_gts = []

    # =====================================================
    # LOOP
    # =====================================================

    for name in tqdm(
        img_list,
        desc=f"Evaluating {DATASET_NAME}"
    ):

        img_path = os.path.join(
            VAL_DIR,
            name
        )

        img_name = os.path.splitext(name)[0]

        cache_sample_dir = os.path.join(
            CACHE_DIR,
            img_name
        )

        # =================================================
        # CHECK CACHE
        # =================================================

        if not os.path.exists(cache_sample_dir):

            print(f"[WARN] Missing cache: {img_name}")

            continue

        trav_path = os.path.join(
            cache_sample_dir,
            "trav.npy"
        )

        goal_path = os.path.join(
            cache_sample_dir,
            "goal.npy"
        )

        value_path = os.path.join(
            cache_sample_dir,
            "value.npy"
        )

        if (
            not os.path.exists(trav_path)
            or not os.path.exists(goal_path)
            or not os.path.exists(value_path)
        ):

            print(f"[WARN] Missing npy: {img_name}")

            continue

        # =================================================
        # LOAD IMAGE
        # =================================================

        img_bgr = cv2.imread(img_path)

        img_rgb = cv2.cvtColor(
            img_bgr,
            cv2.COLOR_BGR2RGB
        )

        img_tensor = transform(
            img_rgb
        ).unsqueeze(0).to(device)

        # =================================================
        # LOAD GT CACHE
        # =================================================

        trav_gt_np = np.load(
            trav_path
        ).astype(np.float32)

        goal_np = np.load(
            goal_path
        ).astype(np.float32).reshape(-1)

        value_gt_np = np.load(
            value_path
        ).astype(np.float32)

        # =================================================
        # STUDENT TRAV
        # =================================================

        _, _, hr_feats = trainer.loftup(
            img_tensor
        )

        hr_feats = hr_feats.detach()

        sem_out = trainer.semantic_module(
            hr_feats
        )

        F_proj = (
            sem_out[0]
            if isinstance(sem_out, tuple)
            else sem_out
        )

        trav_pred = torch.sigmoid(

            trainer.trav_head(
                F_proj,
                out_size=(224, 224)
            )

        )

        # =================================================
        # VALUE PRED
        # =================================================

        costmap = 1.0 - trav_pred

        goal_t = torch.from_numpy(
            goal_np
        ).unsqueeze(0).float().to(device)

        start_t = torch.tensor(
            [[1.0, 0.5]],
            dtype=torch.float32,
            device=device
        )

        value_pred = trainer.student_planner(
            cost_map=costmap,
            start=start_t,
            goal=goal_t
        )

        # =================================================
        # TO NUMPY
        # =================================================

        trav_pred_np = (
            trav_pred[0, 0]
            .cpu()
            .numpy()
        )

        value_pred_np = (
            value_pred[0, 0]
            .cpu()
            .numpy()
        )

        # =================================================
        # SAVE RGB
        # =================================================

        cv2.imwrite(

            os.path.join(
                rgb_dir,
                f"{img_name}.png"
            ),

            img_bgr

        )

        # =================================================
        # SAVE TRAV
        # =================================================

        save_trav_map(

            trav_pred_np,

            os.path.join(
                trav_pred_dir,
                f"{img_name}.png"
            )

        )

        save_trav_map(

            trav_gt_np,

            os.path.join(
                trav_gt_dir,
                f"{img_name}.png"
            )

        )

        # =================================================
        # SAVE VALUE
        # =================================================

        save_cost_vis(

            value_pred_np,

            os.path.join(
                value_pred_dir,
                f"{img_name}.png"
            ),

            goal_np

        )

        save_cost_vis(

            value_gt_np,

            os.path.join(
                value_gt_dir,
                f"{img_name}.png"
            ),

            goal_np

        )

        # =================================================
        # STORE METRICS
        # =================================================

        all_preds.append(

            torch.from_numpy(
                trav_pred_np
            ).unsqueeze(0).unsqueeze(0)

        )

        all_gts.append(

            torch.from_numpy(
                trav_gt_np
            ).unsqueeze(0).unsqueeze(0)

        )

        all_value_preds.append(

            torch.from_numpy(
                value_pred_np
            ).unsqueeze(0).unsqueeze(0)

        )

        all_value_gts.append(

            torch.from_numpy(
                value_gt_np
            ).unsqueeze(0).unsqueeze(0)

        )

    # =====================================================
    # CONCAT
    # =====================================================

    all_preds = torch.cat(all_preds, dim=0)

    all_gts = torch.cat(all_gts, dim=0)

    all_value_preds = torch.cat(
        all_value_preds,
        dim=0
    )

    all_value_gts = torch.cat(
        all_value_gts,
        dim=0
    )

    # =====================================================
    # METRICS
    # =====================================================

    metrics = compute_full_metrics(
        all_preds,
        all_gts
    )

    value_metrics = compute_value_metrics(
        all_value_preds,
        all_value_gts
    )

    metrics.update(value_metrics)

    # =====================================================
    # PRINT
    # =====================================================

    print("\n====================================")
    print("FINAL METRICS")
    print("====================================\n")

    for k, v in metrics.items():

        print(f"{k}: {v}")

    # =====================================================
    # SAVE METRICS
    # =====================================================

    metrics_path = os.path.join(
        SAVE_ROOT,
        "metrics.txt"
    )

    with open(metrics_path, "w") as f:

        for k, v in metrics.items():

            f.write(f"{k}: {v}\n")

    print(f"\nSaved metrics to:\n{metrics_path}")

# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    run_evaluation()