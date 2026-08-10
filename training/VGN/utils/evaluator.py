import torch
from tqdm import tqdm
import numpy as np
import cv2
import os
from .metrics import compute_full_metrics, compute_value_metrics

# =========================================================
# -------- VALUE OVERLAY --------
# =========================================================
def save_value_overlay(img_rgb, value_map, save_path, start_norm, goal_norm, alpha=0.5):

    img = np.ascontiguousarray(img_rgb.copy())
    H, W = img.shape[:2]

    value = (value_map - value_map.min()) / (value_map.max() - value_map.min() + 1e-6)

    value_vis = cv2.applyColorMap(
        (value * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(img, 1 - alpha, value_vis, alpha, 0)

    # start
    sy = int(start_norm[0] * (H - 1))
    sx = int(start_norm[1] * (W - 1))
    cv2.circle(overlay, (sx, sy), 6, (0, 255, 0), -1)

    # goal
    gy = int(goal_norm[0] * (H - 1))
    gx = int(goal_norm[1] * (W - 1))
    cv2.circle(overlay, (gx, gy), 6, (0, 0, 255), -1)

    cv2.imwrite(save_path, overlay[:, :, ::-1])


# =========================================================
# -------- EVALUATION --------
# =========================================================
@torch.no_grad()
def evaluate_with_cache(trainer, val_loader, device):

    trainer.trav_head.eval()
    trainer.semantic_module.eval()
    trainer.student_planner.eval()

    all_preds = []
    all_gts = []
    all_value_preds = []
    all_value_gts = []

    # output dirs (inside work_dir)
    base_vis = os.path.join(trainer.work_dir, "val_vis")

    pred_dir      = os.path.join(base_vis, "trav_pred")
    gt_dir        = os.path.join(base_vis, "trav_gt")
    value_pred_dir = os.path.join(base_vis, "value_pred")
    value_gt_dir   = os.path.join(base_vis, "value_gt")

    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    os.makedirs(value_pred_dir, exist_ok=True)
    os.makedirs(value_gt_dir, exist_ok=True)

    for i, batch in enumerate(tqdm(val_loader, desc="Validation")):

        imgs_norm = batch["img"].to(device)
        img_paths = batch["path"]

        # -------------------------------------------------
        # RAW IMAGE
        # -------------------------------------------------
        imgs_raw = trainer._denorm(imgs_norm)
        imgs_raw_np = (imgs_raw.permute(0, 2, 3, 1).cpu().numpy() * 255).astype("uint8")

        trav_list = []
        goal_list = []
        value_gt_list = []
        valid_indices = []

        # -------------------------------------------------
        # LOAD CACHE
        # -------------------------------------------------
        for b in range(len(img_paths)):

            img_path = img_paths[b]

            img_name = os.path.splitext(os.path.basename(img_path))[0]

            dataset_root = os.path.dirname(os.path.dirname(img_path))
            dataset_name = os.path.basename(dataset_root)

            cache_folder = f"{dataset_name}_cache"
            val_dir = os.path.dirname(img_path)

            cache_dir = os.path.join(val_dir, cache_folder, img_name)

            if not os.path.exists(cache_dir):
                print(f"[WARN] Missing cache: {cache_dir}")
                continue

            trav = np.load(os.path.join(cache_dir, "trav.npy")).astype(np.float32)
            goal = np.load(os.path.join(cache_dir, "goal.npy")).astype(np.float32)
            goal = goal.reshape(-1)
            value_gt = np.load(os.path.join(cache_dir, "value.npy")).astype(np.float32)

            trav_list.append(trav)
            goal_list.append(goal)
            value_gt_list.append(value_gt)
            valid_indices.append(b)

        if len(trav_list) == 0:
            continue

        trav_gts_np = np.stack(trav_list)
        goals_np = np.stack(goal_list)
        values_gt_np = np.stack(value_gt_list)

        trav_gt = torch.from_numpy(trav_gts_np).float().to(device).unsqueeze(1)
        goals   = torch.from_numpy(goals_np).float().to(device)

        # -------------------------------------------------
        # STUDENT TRAV
        # -------------------------------------------------
        _, _, hr_feats = trainer.loftup(imgs_norm)
        #--------- For Dino Only ------------------
        '''hr_feats = trainer._extract_dino_feats(imgs_norm)
        hr_feats = trainer.proj(hr_feats)'''

        #hr_feats = trainer._extract_resnet_feats(imgs_norm)
        #-------------------------------------
        sem_out = trainer.semantic_module(hr_feats.detach())
        F_proj = sem_out[0] if isinstance(sem_out, tuple) else sem_out

        trav_pred = torch.sigmoid(
            trainer.trav_head(F_proj, out_size=imgs_norm.shape[-2:]) # F_proj
        )

        trav_pred = trav_pred[valid_indices]

        # -------------------------------------------------
        # VALUE PRED
        # -------------------------------------------------
        start_points = torch.tensor(
            [[1.0, 0.5]],
            device=device,
            dtype=trav_pred.dtype
        ).repeat(trav_pred.shape[0], 1)

        costmap = 1.0 - trav_pred

        value_pred = trainer.student_planner(
            cost_map=costmap,
            start=start_points,
            goal=goals,
        )

        all_value_preds.append(value_pred.cpu())

        value_gt_tensor = torch.from_numpy(values_gt_np).float().unsqueeze(1).cpu()
        all_value_gts.append(value_gt_tensor)

        # -------------------------------------------------
        # VISUALIZATION
        # -------------------------------------------------
        for k, b in enumerate(valid_indices):

            img = imgs_raw_np[b]

            pred = trav_pred[k, 0].cpu().numpy()
            gt   = trav_list[k]

            val_pred = value_pred[k, 0].cpu().numpy()
            val_gt   = value_gt_list[k]

            goal = goals[k].cpu().numpy()
            start = np.array([1.0, 0.5], dtype=np.float32)

            # -------- trav_pred --------
            cv2.imwrite(
                os.path.join(pred_dir, f"{img_name}.png"),
                cv2.applyColorMap((pred * 255).astype(np.uint8), cv2.COLORMAP_JET)
            )

            # -------- trav_gt --------
            cv2.imwrite(
                os.path.join(gt_dir, f"{img_name}.png"),
                cv2.applyColorMap((gt * 255).astype(np.uint8), cv2.COLORMAP_JET)
            )

            # -------- value_pred --------
            save_value_overlay(
                img,
                val_pred,
                os.path.join(value_pred_dir, f"{img_name}.png"),
                start,
                goal
            )

            # -------- value_gt --------
            save_value_overlay(
                img,
                val_gt,
                os.path.join(value_gt_dir, f"{img_name}.png"),
                start,
                goal
            )

        all_preds.append(trav_pred.cpu())
        all_gts.append(trav_gt.cpu())
        

    if len(all_preds) == 0:
        print("[ERROR] No validation samples!")
        return {}

    all_preds = torch.cat(all_preds)
    all_gts   = torch.cat(all_gts)
    value_preds = torch.cat(all_value_preds)
    value_gts   = torch.cat(all_value_gts)

    metrics = compute_full_metrics(all_preds, all_gts)
    value_metrics = compute_value_metrics(value_preds, value_gts)
    metrics.update(value_metrics)

    return metrics