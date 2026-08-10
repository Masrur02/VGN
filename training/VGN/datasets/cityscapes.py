# datasets/cityscapes.py
import os
from PIL import Image
import torch
from torch.utils.data import Dataset

class CityscapesDataset(Dataset):
    def __init__(self, root, split="train", pipeline=None):
        self.root = root
        self.split = split
        self.pipeline = pipeline

        self.img_dir = os.path.join(root, split)
        assert os.path.exists(self.img_dir), f"{self.img_dir} not found"

        self.images = sorted([
            os.path.join(self.img_dir, f)
            for f in os.listdir(self.img_dir)
            if f.lower().endswith((".jpg", ".png"))
        ])

        print(f"[CityscapesDataset] {split}: {len(self.images)} images")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = Image.open(img_path).convert("RGB")

        data = {
            "img": img,
            "path": img_path
        }

        if self.pipeline is not None:
            data = self.pipeline(data)

        return data