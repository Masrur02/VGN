# datasets/tartan.py
import os
import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class TartanDataset(Dataset):
    """
    Returns:
      img        : RGB PIL/tensor (goes through pipeline -> 224x224 normalized)
      depth      : normalized [0,1], resized -> for the TRAINER network
      depth_raw  : raw metric meters, 640x640, UN-resized, UN-normalized
                   -> ONLY for the GroundedSAM geometry teacher
      path       : rgb path
    """

    def __init__(self, root, split="train", pipeline=None):

        self.root = root
        self.split = split
        self.pipeline = pipeline

        self.rgb_dir = os.path.join(root, split, "RGB")
        self.depth_dir = os.path.join(root, split, "depth")

        assert os.path.exists(self.rgb_dir), f"{self.rgb_dir} not found"
        assert os.path.exists(self.depth_dir), f"{self.depth_dir} not found"

        self.images = sorted([
            f for f in os.listdir(self.rgb_dir)
            if f.lower().endswith((".jpg", ".png"))
        ])

        print(f"[TartanDataset] {split}: {len(self.images)} images")

    def __len__(self):
        return len(self.images)

    def _load_depth_meters(self, depth_path):
        """Load raw metric depth in meters (TartanGround RGBA-packed float32)."""
        depth_rgba = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth_rgba is None:
            raise FileNotFoundError(depth_path)

        # RGBA bytes reinterpreted as float32 -> [H,W]
        depth_m = depth_rgba.view(np.float32).squeeze(-1)
        return depth_m.astype(np.float32)

    def __getitem__(self, idx):

        rgb_name = self.images[idx]
        rgb_path = os.path.join(self.rgb_dir, rgb_name)

        depth_name = rgb_name.replace(".png", "_depth.png")
        depth_path = os.path.join(self.depth_dir, depth_name)

        # ---------------- RGB ----------------
        img = Image.open(rgb_path).convert("RGB")

        # ---------------- DEPTH (raw metric meters) ----------------
        depth_m = self._load_depth_meters(depth_path)   # e.g. 640x640, meters

        # >>> RAW metric copy for the geometry teacher  <<<
        # NO normalize, NO resize, NO clip beyond removing sky garbage.
        depth_raw = depth_m.copy()

        # ---------------- DEPTH for the TRAINER network ----------------
        depth_train = np.clip(depth_m, 0.0, 50.0)
        depth_train = depth_train / 50.0                 # normalized [0,1]

        data = {
            "img": img,
            "depth": depth_train.astype(np.float32),     # -> pipeline (224, norm)
            "depth_raw": depth_raw,                      # -> teacher (metric, 640)
            "path": rgb_path,
        }

        if self.pipeline is not None:
            data = self.pipeline(data)

        # make sure pipeline did NOT touch depth_raw; restore if it did
        data["depth_raw"] = depth_raw
        return data