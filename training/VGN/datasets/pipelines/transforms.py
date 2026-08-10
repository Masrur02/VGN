import torchvision.transforms as T
import torch
import cv2
import numpy as np

# -------- registry --------
TRANSFORMS = {}

def register_transform(cls):
    TRANSFORMS[cls.__name__] = cls
    return cls


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, data):
        for t in self.transforms:
            data = t(data)
        return data


def build_pipeline(cfg_list):
    transforms = []

    for cfg in cfg_list:
        cfg = cfg.copy()
        t_type = cfg.pop("type")
        transforms.append(TRANSFORMS[t_type](**cfg))

    return Compose(transforms)


# --------------------------------------------------
# Resize
# --------------------------------------------------
@register_transform
class Resize:
    def __init__(self, size):
        self.size = size  # (H,W)

    def __call__(self, data):

        data["img"] = data["img"].resize(self.size[::-1])

        if "depth" in data:

            depth = data["depth"]

            depth = cv2.resize(
                depth,
                (self.size[1], self.size[0]),
                interpolation=cv2.INTER_NEAREST
            )

            data["depth"] = depth

        return data


# --------------------------------------------------
# ToTensor
# --------------------------------------------------
@register_transform
class ToTensor:
    def __init__(self):
        self.t = T.ToTensor()

    def __call__(self, data):

        data["img"] = self.t(data["img"])

        if "depth" in data:

            depth = data["depth"]

            if depth.ndim == 2:
                depth = depth[None, :, :]

            data["depth"] = torch.from_numpy(
                depth.astype(np.float32)
            )

        return data


# --------------------------------------------------
# Normalize
# --------------------------------------------------
@register_transform
class Normalize:
    def __init__(self, mean, std):
        self.t = T.Normalize(mean, std)

    def __call__(self, data):

        data["img"] = self.t(data["img"])

        # depth untouched
        return data