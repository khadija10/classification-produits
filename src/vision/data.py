"""Jeu de données image et transformations (prétraitements + augmentations)."""
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T


def build_transforms(cfg, mean, std):
    c, a = cfg["common"], cfg["common"]["augment"]
    size = c["image_size"]
    train = T.Compose([
        T.RandomResizedCrop(size, scale=tuple(a["random_resized_crop_scale"]), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(a["hflip"]),
        T.RandomRotation(a["rotation"], fill=255),          # fond blanc des visuels produits
        T.ColorJitter(a["color_jitter"], a["color_jitter"], a["color_jitter"]),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    evaluation = T.Compose([
        T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train, evaluation


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, image_dir, transform):
        self.files = [str(image_dir / f) for f in df["image_file"]]
        self.labels = df["label"].to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        return self.transform(img), int(self.labels[i])
