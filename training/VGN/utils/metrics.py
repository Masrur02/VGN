import torch


# ==========================================================
# 1️⃣ Training-Time Mini-Batch Metrics (Fast, Noisy)
# ==========================================================
def compute_metrics(preds, gts):
    """
    Used during training logging (per mini-batch).
    preds, gts: [B,1,H,W]
    """

    mae  = torch.mean(torch.abs(preds - gts))
    mean = preds.mean()
    var  = preds.var()

    return {
        "mae": mae.item(),
        "mean": mean.item(),
        "var": var.item()
    }

# ==========================================================
# 1️⃣ Training-Time Mini-Batch Metrics for value function (Fast, Noisy)
# ==========================================================
def compute_value_train_metrics(preds, gts):
    """
    preds, gts: [B,1,H,W]
    lightweight version for training logs
    """

    diff = preds - gts

    mae  = diff.abs().mean().item()
    rmse = torch.sqrt((diff ** 2).mean()).item()

    return {
        "v_mae": mae,
        "v_rmse": rmse
    }


# ==========================================================
# 2️⃣ Traversability Metrics (Full Validation)
# ==========================================================
def compute_full_metrics(preds, gts, eps=1e-6):
    """
    preds, gts: [N,1,H,W] in [0,1]
    """

    preds = preds.float()
    gts   = gts.float()

    diff = preds - gts

    mae  = diff.abs().mean().item()
    mse  = (diff ** 2).mean().item()
    rmse = mse ** 0.5

    # IoU@0.5
    preds_bin = preds > 0.5
    gts_bin   = gts > 0.5

    intersection = (preds_bin & gts_bin).float().sum()
    union        = (preds_bin | gts_bin).float().sum()

    iou05 = ((intersection + eps) / (union + eps)).item()

    # correlation (your "kendall")
    preds_flat = preds.view(-1)
    gts_flat   = gts.view(-1)

    if torch.std(preds_flat) < eps or torch.std(gts_flat) < eps:
        kendall = 0.0
    else:
        kendall = torch.corrcoef(
            torch.stack([preds_flat, gts_flat])
        )[0,1].item()

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "iou05": iou05,
        "kendall": kendall
    }


# ==========================================================
# 3️⃣ Gradient Cosine Similarity (VALUE FUNCTION)
# ==========================================================
def compute_gradient_cosine(preds, gts, eps=1e-6):
    """
    preds, gts: [N,1,H,W]
    """

    preds = preds.float()
    gts   = gts.float()

    # --------------------------------------------------
    # Compute gradients
    # --------------------------------------------------
    dy_pred = preds[:, :, 1:, :] - preds[:, :, :-1, :]
    dx_pred = preds[:, :, :, 1:] - preds[:, :, :, :-1]

    dy_gt = gts[:, :, 1:, :] - gts[:, :, :-1, :]
    dx_gt = gts[:, :, :, 1:] - gts[:, :, :, :-1]

    # --------------------------------------------------
    # 🔥 FIX: align spatial sizes (robust way)
    # --------------------------------------------------
    h = min(dy_pred.shape[2], dx_pred.shape[2])
    w = min(dy_pred.shape[3], dx_pred.shape[3])

    dy_pred = dy_pred[:, :, :h, :w]
    dx_pred = dx_pred[:, :, :h, :w]

    dy_gt = dy_gt[:, :, :h, :w]
    dx_gt = dx_gt[:, :, :h, :w]

    # --------------------------------------------------
    # Stack gradients → shape [B,2,H,W]
    # --------------------------------------------------
    grad_pred = torch.stack([dy_pred, dx_pred], dim=2)
    grad_gt   = torch.stack([dy_gt, dx_gt], dim=2)

    # --------------------------------------------------
    # Flatten → [B,2,H*W]
    # --------------------------------------------------
    grad_pred = grad_pred.view(grad_pred.shape[0], 2, -1)
    grad_gt   = grad_gt.view(grad_gt.shape[0], 2, -1)

    # --------------------------------------------------
    # Normalize
    # --------------------------------------------------
    grad_pred = grad_pred / (torch.norm(grad_pred, dim=1, keepdim=True) + eps)
    grad_gt   = grad_gt / (torch.norm(grad_gt, dim=1, keepdim=True) + eps)

    # --------------------------------------------------
    # Cosine similarity
    # --------------------------------------------------
    cos = (grad_pred * grad_gt).sum(dim=1)

    return cos.mean().item()


# ==========================================================
# 4️⃣ VALUE FUNCTION METRICS
# ==========================================================
def compute_value_metrics(preds, gts, eps=1e-6):
    """
    preds, gts: [N,1,H,W]
    """

    preds = preds.float()
    gts   = gts.float()

    diff = preds - gts

    mae  = diff.abs().mean().item()
    mse  = (diff ** 2).mean().item()
    rmse = mse ** 0.5

    # correlation
    preds_flat = preds.view(-1)
    gts_flat   = gts.view(-1)

    if torch.std(preds_flat) < eps or torch.std(gts_flat) < eps:
        corr = 0.0
    else:
        corr = torch.corrcoef(
            torch.stack([preds_flat, gts_flat])
        )[0,1].item()

    # 🔥 key metric
    grad_cos = compute_gradient_cosine(preds, gts)

    return {
        "v_mae": mae,
        "v_mse": mse,
        "v_rmse": rmse,
        "v_corr": corr,
        "v_grad_cos": grad_cos
    }


# ==========================================================
# 5️⃣ Logging Formatters
# ==========================================================
def build_train_msg(iter_id, loss, metric_dict, eta):

    return (
        f"Iter {iter_id} | "
        f"Loss {loss:.4f} | "
        f"MAE {metric_dict['mae']:.4f} | "
        f"Mean {metric_dict['mean']:.3f} | "
        f"Var {metric_dict['var']:.3f} | "
        f"ETA {eta}"
    )


def build_val_msg(iter_id, metric_dict):

    return (
        f"[VAL @ {iter_id}] "
        f"MAE {metric_dict['mae']:.4f} | "
        f"RMSE {metric_dict['rmse']:.4f} | "
        f"IoU@0.5 {metric_dict['iou05']:.4f} | "
        f"Kendall {metric_dict['kendall']:.4f} || "
        f"V_RMSE {metric_dict['v_rmse']:.4f} | "
        f"V_MAE {metric_dict['v_mae']:.4f} | "
        f"V_Corr {metric_dict['v_corr']:.4f} | "
        f"V_GradCos {metric_dict['v_grad_cos']:.4f}"
    )