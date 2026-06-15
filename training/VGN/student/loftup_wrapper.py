from loftup.featurizers import get_featurizer
from loftup.utils import plot_feats
from loftup.upsamplers.upsamplers import LoftUp

import torch
import torch.nn as nn
import os


class LoftUpWrapper(nn.Module):

    def __init__(self):
        super().__init__()

        self.featurizer_class = "dinov2"

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # ==================================================
        # FEATURIZER
        # ==================================================
        self.model, self.patch_size, self.dim = get_featurizer(
            self.featurizer_class
        )

        self.model = self.model.to(self.device)

        self.kernel_size = self.patch_size
        self.lr_size = 224 // self.patch_size
        self.load_size = 224

        # ==================================================
        # OFFLINE LOFTUP CHECKPOINT
        # ==================================================
        vgn_root = os.environ.get("VGN_ROOT")

        if vgn_root is None:
            raise RuntimeError(
                "VGN_ROOT not set. Run: source setup_vgn.sh"
            )

        loftup_ckpt = os.path.join(
            vgn_root,
            "checkpoints",
            "loftup_dinov2s.bin"
        )

        if not os.path.exists(loftup_ckpt):
            raise FileNotFoundError(
                f"LoftUp checkpoint not found:\n{loftup_ckpt}"
            )

        self.upsampler = LoftUp(
            self.dim,
            lr_size=self.lr_size,
            lr_pe_type="sine"
        )

        ckpt = torch.load(
            loftup_ckpt,
            map_location="cpu"
        )

        # HF checkpoint keys:
        # upsampler.xxx
        ckpt = {
            k.replace("upsampler.", ""): v
            for k, v in ckpt.items()
            if k.startswith("upsampler.")
        }

        missing, unexpected = self.upsampler.load_state_dict(
            ckpt,
            strict=False
        )

        print(
            f"[LoftUp] missing={len(missing)} "
            f"unexpected={len(unexpected)}"
        )

        if len(missing) > 0:
            print("[LoftUp] Missing keys:")
            for k in missing[:20]:
                print("  ", k)

        if len(unexpected) > 0:
            print("[LoftUp] Unexpected keys:")
            for k in unexpected[:20]:
                print("  ", k)

        self.upsampler = self.upsampler.to(self.device)

        # ==================================================
        # FREEZE
        # ==================================================
        self.model.eval()
        self.upsampler.eval()

        for p in self.model.parameters():
            p.requires_grad = False

        for p in self.upsampler.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, imgs):

        lr_feats = self.model(imgs)

        hr_feats = self.upsampler(
            lr_feats,
            imgs
        )

        return imgs, lr_feats, hr_feats