from __future__ import annotations
import os

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class TinyImageNetFolder(Dataset):

    def __init__(self, root: str, split: str, V: int = 1, img_size: int = 64):
        import torchvision
        self.V = V
        self.is_train = split == "train"
        self.root = root

        if self.is_train:
            self.ds = torchvision.datasets.ImageFolder(os.path.join(root, "train"))
            self.classes = self.ds.classes
        else:
            self.classes = sorted(
                d for d in os.listdir(os.path.join(root, "train"))
                if os.path.isdir(os.path.join(root, "train", d))
            )
            class_to_idx = {c: i for i, c in enumerate(self.classes)}
            ann_path = os.path.join(root, "val", "val_annotations.txt")
            self.samples = []
            with open(ann_path) as f:
                for line in f:
                    parts = line.strip().split("\t")
                    fname, wnid = parts[0], parts[1]
                    if wnid in class_to_idx:
                        self.samples.append(
                            (os.path.join(root, "val", "images", fname), class_to_idx[wnid])
                        )

        aug = [
            v2.RandomResizedCrop(img_size, scale=(0.4, 1.0)),
            v2.RandomApply([v2.ColorJitter(0.6, 0.6, 0.6, 0.1)], p=0.8),
            v2.RandomGrayscale(p=0.15),
            v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.3),
            v2.RandomHorizontalFlip(),
            v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
        test = [
            v2.Resize(img_size), v2.CenterCrop(img_size),
            v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
        self.aug, self.test = v2.Compose(aug), v2.Compose(test)

    def __len__(self):
        return len(self.ds) if self.is_train else len(self.samples)

    def __getitem__(self, idx):
        if self.is_train:
            img, label = self.ds[idx]
        else:
            path, label = self.samples[idx]
            img = Image.open(path)
        img = img.convert("RGB")
        transform = self.aug if self.is_train else self.test
        n_views = self.V if self.is_train else 1
        views = torch.stack([transform(img) for _ in range(n_views)])
        return views, label
