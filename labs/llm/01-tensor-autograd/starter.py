"""Lab 01: tensor -> autograd -> training loop.

Fill every TODO. Do not edit test_lab.py.
"""

import torch
from torch import nn
from torch.nn import functional as F


def linear(x, w, b):
    """x [N, in], w [out, in], b [out] -> [N, out]."""
    raise NotImplementedError("TODO: linear")


def softmax(logits):
    """Numerically stable softmax over the last dimension."""
    raise NotImplementedError("TODO: softmax")


def cross_entropy(logits, targets):
    """Mean cross entropy for logits [N, C] and integer targets [N]."""
    raise NotImplementedError("TODO: cross_entropy")


def sgd_step(param, grad, lr):
    """Return param - lr * grad without tracking gradients."""
    raise NotImplementedError("TODO: sgd_step")


class MLP(nn.Module):
    """2 -> hidden -> 2 with Tanh."""

    def __init__(self, in_dim=2, hidden=8, out_dim=2):
        super().__init__()
        raise NotImplementedError("TODO: define fc1 and fc2")

    def forward(self, x):
        raise NotImplementedError("TODO: forward")


def train_xor(steps=5000, lr=0.1, seed=0):
    """Train MLP on XOR. Return (model, losses)."""
    raise NotImplementedError("TODO: build data/model/optimizer and train")
