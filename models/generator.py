import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3),
            nn.InstanceNorm2d(dim),
            nn.ReLU(True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, 3),
            nn.InstanceNorm2d(dim),
        )

    def forward(self, x):
        return x + self.block(x)


class ResnetGenerator(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, ngf=64, n_blocks=6):
        super().__init__()
        layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_ch, ngf, 7),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(True),
        ]
        n_down = 2
        ch = ngf
        for _ in range(n_down):
            layers += [
                nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1),
                nn.InstanceNorm2d(ch * 2),
                nn.ReLU(True),
            ]
            ch *= 2
        for _ in range(n_blocks):
            layers += [ResidualBlock(ch)]
        for _ in range(n_down):
            layers += [
                nn.ConvTranspose2d(ch, ch // 2, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(ch // 2),
                nn.ReLU(True),
            ]
            ch //= 2
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ch, out_ch, 7), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MaskGuidedGenerator(nn.Module):
    """Translate with a mask prior instead of pasting the background afterwards.

    The mask is concatenated to the RGB input and used to modulate the
    bottleneck. A learned alpha blends the translation into the source image.
    """

    def __init__(self, ngf=64, n_blocks=6):
        super().__init__()
        self.enc = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(4, ngf, 7),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(True),
            nn.Conv2d(ngf, ngf * 2, 3, stride=2, padding=1),
            nn.InstanceNorm2d(ngf * 2),
            nn.ReLU(True),
            nn.Conv2d(ngf * 2, ngf * 4, 3, stride=2, padding=1),
            nn.InstanceNorm2d(ngf * 4),
            nn.ReLU(True),
        )
        ch = ngf * 4
        self.blocks = nn.ModuleList([ResidualBlock(ch) for _ in range(n_blocks)])
        self.mask_proj = nn.Sequential(
            nn.Conv2d(1, ch, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(ch, ch * 2, 1),
        )
        nn.init.zeros_(self.mask_proj[-1].weight)
        nn.init.zeros_(self.mask_proj[-1].bias)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(ch, ngf * 2, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 2, ngf, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(True),
        )
        self.rgb = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7), nn.Tanh())
        self.alpha_head = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(ngf, 1, 7))
        nn.init.zeros_(self.alpha_head[-1].weight)
        nn.init.zeros_(self.alpha_head[-1].bias)

    def forward(self, x, mask):
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        h = self.enc(torch.cat([x, mask], dim=1))
        m = nn.functional.interpolate(mask, size=h.shape[-2:], mode="bilinear", align_corners=False)
        gamma, beta = self.mask_proj(m).chunk(2, dim=1)
        h = h * (1 + gamma) + beta
        for block in self.blocks:
            h = block(h)
        h = self.dec(h)
        rgb = self.rgb(h)
        alpha = torch.sigmoid(self.alpha_head(h))
        fake = alpha * rgb + (1.0 - alpha) * x
        return fake, rgb, alpha
