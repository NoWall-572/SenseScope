"""Reference implementation of the paper's privacy-learning objective.

This module implements one alternating update. The example runs on synthetic
frames and does not estimate post-hoc probe accuracy.
"""
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F

from bfm_localization import WiFiLocNet


def encode(locator, frames):
    conv = locator.features(frames).flatten(1)
    z = locator.classifier[:2](conv)
    return conv, z


def conditional_input(z, grids):
    return torch.cat((z, F.one_hot(grids, num_classes=25).to(z.dtype)), dim=1)


def penalties(z, grids, devices, device_logits):
    """Average over observed devices, within-cell device pairs, and cells."""
    def average(terms):
        return torch.stack(terms).mean() if terms else z.sum() * 0

    uniform = -F.log_softmax(device_logits, dim=1).mean()
    moments = []
    for device in devices.unique():
        group = z[devices == device]
        sd = (group.var(dim=0, unbiased=False) + 1e-5).sqrt()
        moments.append(torch.cat((group.mean(dim=0), sd)))
    global_loss = average([(a - b).square().mean() for a, b in combinations(moments, 2)])
    within, compact = [], []
    for grid in grids.unique():
        mask = grids == grid
        group, labels = z[mask], devices[mask]
        means = [group[labels == d].mean(dim=0) for d in labels.unique()]
        within.extend((a - b).square().mean() for a, b in combinations(means, 2))
        compact.append((group - group.mean(dim=0)).square().mean())
    return uniform, global_loss, average(within), average(compact)


class PrivacyUpdate:
    """Keep optimizer state across minibatches. The caller supplies balanced replay."""

    def __init__(self, locator):
        self.locator = locator
        self.head = nn.Sequential(
            nn.Linear(281, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 3)
        ).to(next(locator.parameters()).device)
        self.net_opt = torch.optim.AdamW(locator.parameters(), lr=3e-5)
        self.head_opt = torch.optim.Adam(self.head.parameters(), lr=1e-3)

    def step(self, frames, grids, devices, *, calibration_count=None):
        """Use zero-based labels. In adaptation, put calibration before replay."""
        if calibration_count is not None and not 0 < calibration_count < len(frames):
            raise ValueError("Adaptation requires both calibration and replay examples")
        self.locator.train()
        self.head.train()
        self.net_opt.zero_grad(set_to_none=True)
        # A single forward pass updates batch-normalization statistics once.
        _, z = encode(self.locator, frames)
        inputs = conditional_input(z, grids)
        for _ in range(5):
            self.head_opt.zero_grad(set_to_none=True)
            head_loss = F.cross_entropy(self.head(inputs.detach()), devices)
            head_loss.backward()
            nn.utils.clip_grad_norm_(self.head.parameters(), 5.0)
            self.head_opt.step()

        self.head.requires_grad_(False)
        try:
            loc = F.cross_entropy(self.locator.classifier[2:](z), grids, reduction="none")
            k = calibration_count
            utility = loc.mean() if k is None else loc[:k].mean() + 0.75 * loc[k:].mean()
            uniform, align, cond, compact = penalties(z, grids, devices, self.head(inputs))
            loss = utility + 3 * uniform + 0.10 * align + 2 * cond + 0.20 * compact
            loss.backward()
            nn.utils.clip_grad_norm_(self.locator.parameters(), 5.0)
            self.net_opt.step()
        finally:
            self.head.requires_grad_(True)
        return float(loss.detach())


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(2)
    for carriers in (122, 250):
        update = PrivacyUpdate(WiFiLocNet())
        grids = torch.arange(4).repeat(3)
        devices = torch.arange(3).repeat_interleave(4)
        global_loss = update.step(torch.randn(12, 2, carriers, 4), grids, devices)
        adapt_loss = update.step(torch.randn(16, 2, carriers, 4),
                                 torch.cat((grids[:4], grids)), torch.cat((devices[:4], devices)),
                                 calibration_count=4)
        assert torch.isfinite(torch.tensor([global_loss, adapt_loss])).all()
        print(f"PASS | {carriers} subcarriers | synthetic global and calibration updates")
