# srm3.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================
# 标准 SRM 核
# ============================================================
def get_srm_kernels():

    f1 = np.array([
        [0, 0, 0, 0, 0],
        [0,-1, 2,-1, 0],
        [0, 2,-4, 2, 0],
        [0,-1, 2,-1, 0],
        [0, 0, 0, 0, 0]
    ], dtype=np.float32)

    f2 = np.array([
        [-1, 2,-2, 2,-1],
        [ 2,-6, 8,-6, 2],
        [-2, 8,-12,8,-2],
        [ 2,-6, 8,-6, 2],
        [-1, 2,-2, 2,-1]
    ], dtype=np.float32)

    f3 = np.array([
        [0,0,0,0,0],
        [0,0,0,0,0],
        [0,1,-2,1,0],
        [0,0,0,0,0],
        [0,0,0,0,0]
    ], dtype=np.float32)

    q = [4.0, 12.0, 2.0]

    kernels = []
    for f, qq in zip([f1,f2,f3], q):
        kernels.append(f / qq)

    kernels = np.stack(kernels)   # [3,5,5]

    return kernels


# ============================================================
# Learnable SRM Layer
# ============================================================
class LearnableSRM(nn.Module):

    def __init__(self):

        super().__init__()

        kernels = get_srm_kernels()

        self.srm_conv = nn.Conv2d(
            in_channels=1,
            out_channels=3,
            kernel_size=5,
            stride=1,
            padding=2,
            bias=False
        )

        # SRM初始化
        self.srm_conv.weight.data = torch.tensor(
            kernels
        ).unsqueeze(1)

        # 可学习
        self.srm_conv.weight.requires_grad = True

    def forward(self, x):

        # x: [B,1,H,W]

        x = F.pad(x, (2,2,2,2), mode='replicate')

        x = self.srm_conv(x)

        x = torch.clamp(x, -2., 2.) / 2.0

        return x