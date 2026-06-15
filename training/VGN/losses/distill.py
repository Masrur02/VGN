import torch
import torch.nn.functional as F


def semantic_alignment_loss(
    F_ground,
    teacher_regions,
    min_mask_px=10,
    normalize=True,
    weight_by_area=True,
):
    """
    F_ground: [B, C, Hf, Wf]
    teacher_regions: list(B) of list(region dict)

    region dict:
        "mask": [H, W] bool
        "feat": [C]
    """

    B, C, Hf, Wf = F_ground.shape
    device = F_ground.device

    total_loss = 0.0
    total_weight = 0.0

    for b in range(B):

        regions = teacher_regions[b]

        for region in regions:

            mask = region["mask"]
            teacher_feat = region["feat"].to(device)

            # ignore tiny regions
            if mask.sum() < min_mask_px:
                continue

            mask = torch.from_numpy(mask).to(device).float()

            # resize mask to feature resolution
            mask = mask.unsqueeze(0).unsqueeze(0)
            mask = F.interpolate(mask, size=(Hf, Wf), mode="nearest")
            mask = mask[0,0]

            if mask.sum() == 0:
                continue

            # region pooling
            student_feat = (F_ground[b] * mask).sum(dim=(1,2)) / (mask.sum() + 1e-6)

            if normalize:
                student_feat = F.normalize(student_feat, dim=0)
                teacher_feat = F.normalize(teacher_feat, dim=0)

            loss_k = 1 - torch.sum(student_feat * teacher_feat)

            if weight_by_area:
                area = mask.sum().item()
                total_loss += loss_k * area
                total_weight += area
            else:
                total_loss += loss_k
                total_weight += 1

    if total_weight == 0:
        return torch.tensor(0.0, device=device)

    return total_loss / total_weight