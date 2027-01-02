"""
Yo file le GELU activation class dincha.
Feed-forward ma use hune GELU math yei file ma cha.
"""

import torch
import torch.nn as nn
import math


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3)))) #GELU activation function formula