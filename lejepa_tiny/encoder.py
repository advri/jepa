from __future__ import annotations
import torch
import torch.nn as nn


class Projector(nn.Module):
    def __init__(self, in_dim: int, hidden: int, proj_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.GELU(),
            nn.Linear(hidden, proj_dim),
        )

    def forward(self, x):
        return self.net(x)


class LeJEPANet(nn.Module):

    def __init__(self, img_size=64, embed_dim=384, proj_hidden=512, proj_dim=64,
                 backbone: str = "vit_small_patch8_224"):
        super().__init__()
        import timm
        self.embed_dim = embed_dim
        self.backbone = timm.create_model(backbone, pretrained=False, num_classes=embed_dim, img_size=img_size)
        self.proj = Projector(embed_dim, proj_hidden, proj_dim)

    def forward(self, x: torch.Tensor):
        N, V = x.shape[:2]
        emb = self.backbone(x.flatten(0, 1))
        proj = self.proj(emb).reshape(N, V, -1).transpose(0, 1)
        return emb.reshape(N, V, -1), proj
