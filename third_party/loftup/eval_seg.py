from upsamplers import norm, unnorm
from featurizers import get_featurizer

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
featurizer_class = "dinov2"
torch_hub_name   = "loftup_dinov2s"

image_path = "examples/5344.jpg"
output_dir = "examples"

trav_name    = "traversability_plasma.png"
overlay_name = "traversability_overlay.png"

device = "cuda"
os.makedirs(output_dir, exist_ok=True)

# ------------------------------------------------------------
# Load feature extractor
# ------------------------------------------------------------
model, patch_size, dim = get_featurizer(featurizer_class)
model = model.to(device).eval()

upsampler = torch.hub.load(
    "andrehuang/loftup",
    torch_hub_name,
    pretrained=True
).to(device).eval()

# ------------------------------------------------------------
# Image preprocessing
# ------------------------------------------------------------
load_size = 224

transform = T.Compose([
    T.Resize(load_size, T.InterpolationMode.BILINEAR),
    T.CenterCrop(load_size),
    T.ToTensor(),
    norm
])

img = Image.open(image_path).convert("RGB")
img_tensor = transform(img).unsqueeze(0).to(device)

# ------------------------------------------------------------
# Feature extraction
# ------------------------------------------------------------
with torch.no_grad():
    lr_feats = model(img_tensor)                 # [1, C, h, w]
    hr_feats = upsampler(lr_feats, img_tensor)   # [1, C, 224, 224]

# ============================================================
# TRAVERSABILITY / AFFORDANCE COMPUTATION
# ============================================================

feat = hr_feats[0]                 # [C, H, W]
C, H, W = feat.shape

# 1. Channel-wise L2 normalization
feat_norm = F.normalize(feat, dim=0)

# 2. Ground reference prototype (bottom-center heuristic)
h0, h1 = int(0.70 * H), int(0.95 * H)
w0, w1 = int(0.30 * W), int(0.70 * W)

ground_feats = feat_norm[:, h0:h1, w0:w1]
ground_proto = ground_feats.mean(dim=(1, 2))
ground_proto = F.normalize(ground_proto, dim=0)

# 3. Similarity-to-ground
sim_map = torch.einsum("chw,c->hw", feat_norm, ground_proto)

# 4. Feature gradient magnitude (structure penalty)
gx = feat_norm[:, :, 1:] - feat_norm[:, :, :-1]
gy = feat_norm[:, 1:, :] - feat_norm[:, :-1, :]

edge_map = torch.zeros((H, W), device=device)
edge_map[:, :-1] += gx.norm(dim=0)
edge_map[:-1, :] += gy.norm(dim=0)

edge_map = (edge_map - edge_map.min()) / (edge_map.max() + 1e-6)

# 5. Final traversability
lambda_edge = 0.7
traversability = torch.sigmoid(sim_map - lambda_edge * edge_map)

traversability = (
    (traversability - traversability.min()) /
    (traversability.max() + 1e-6)
)

# ============================================================
# SAVE TRAVERSABILITY (PLASMA)
# ============================================================

trav_np = traversability.detach().cpu().numpy()

plt.figure(figsize=(6, 6))
plt.imshow(trav_np, cmap="plasma")
plt.axis("off")
plt.tight_layout(pad=0)

trav_path = os.path.join(output_dir, trav_name)
plt.savefig(trav_path, dpi=300, bbox_inches="tight", pad_inches=0)
plt.close()

# ============================================================
# OVERLAY TRAVERSABILITY ON RGB
# ============================================================

# Unnormalize RGB
rgb = unnorm(img_tensor)[0]                      # [3, H, W]
rgb = rgb.permute(1, 2, 0).cpu().numpy()
rgb = (rgb * 255).astype(np.uint8)

# Traversability heatmap (Plasma)
trav_uint8 = (trav_np * 255).astype(np.uint8)
trav_color = cv2.applyColorMap(trav_uint8, cv2.COLORMAP_PLASMA)
trav_color = cv2.cvtColor(trav_color, cv2.COLOR_BGR2RGB)

# Overlay
alpha = 0.5
overlay = cv2.addWeighted(rgb, 1 - alpha, trav_color, alpha, 0)

overlay_path = os.path.join(output_dir, overlay_name)
cv2.imwrite(overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

# ------------------------------------------------------------
# Done
# ------------------------------------------------------------
print("Saved outputs:")
print(f" - {trav_path}")
print(f" - {overlay_path}")
