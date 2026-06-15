import torch
import torch.nn as nn
import torch.nn.functional as F

class TravAdapter(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 128, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1)   # logits
        )

    def forward(self, feat, out_size=None):
        logits = self.net(feat)  # [B,1,h,w]
        if out_size is not None:
            logits = F.interpolate(
                logits, size=out_size,
                mode="bilinear", align_corners=False
            )
        return logits  # logits, sigmoid outside
