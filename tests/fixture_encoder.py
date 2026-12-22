"""Synthetic modules for isolated worker round trips."""
from torch import nn


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 1)
        self.bn = nn.BatchNorm2d(4).eval().requires_grad_(False)
        self.head = nn.Linear(4, 5)

    def forward(self, x):
        return {"views": self.head(self.bn(self.conv(x)).mean((2, 3))), "aux": (x.mean((2, 3)),)}


class PlanModel(nn.Module):
    def forward(self, plan):
        return {"ids": plan[:, 0, :1], "summary": plan.float().mean((1, 2))}
