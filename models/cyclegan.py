import torch.nn as nn

from .discriminator import NLayerDiscriminator
from .generator import MaskGuidedGenerator, ResnetGenerator


class CycleGAN(nn.Module):
    def __init__(self, guided=False, n_blocks=6):
        super().__init__()
        gen = MaskGuidedGenerator if guided else ResnetGenerator
        self.G_AB = gen(n_blocks=n_blocks)
        self.G_BA = gen(n_blocks=n_blocks)
        self.D_A = NLayerDiscriminator()
        self.D_B = NLayerDiscriminator()
        self.guided = guided
