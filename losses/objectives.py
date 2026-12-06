import torch
import torch.nn as nn
import torch.nn.functional as F


class GANLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.MSELoss()

    def __call__(self, pred, target_is_real):
        target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
        return self.loss(pred, target)


def cycle_l1(recon, src):
    return torch.mean(torch.abs(recon - src))


def background_l1(out, src, mask):
    bg = 1.0 - mask
    return torch.mean(torch.abs((out - src) * bg))


def alpha_align(alpha, mask):
    return torch.mean(torch.abs(alpha - mask))


def alpha_edge(alpha, mask):
    def _grad(t):
        dx = t[:, :, :, 1:] - t[:, :, :, :-1]
        dy = t[:, :, 1:, :] - t[:, :, :-1, :]
        return dx, dy

    ax, ay = _grad(alpha)
    mx, my = _grad(mask)
    return torch.mean(torch.abs(ax - mx)) + torch.mean(torch.abs(ay - my))


def object_gan(pred, target_is_real, mask):
    target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
    weight = F.interpolate(mask, size=pred.shape[-2:], mode="bilinear", align_corners=False)
    if float(weight.detach().sum()) < 1e-4:
        return pred.new_zeros(())
    weight = weight / weight.mean(dim=(2, 3), keepdim=True).clamp_min(1e-3)
    return torch.mean((pred - target) ** 2 * weight)
