
import torch
import torch.nn as nn

from basicsr.utils.registry import ARCH_REGISTRY
from .safmn_arch import LayerNorm, SAFM, CCM


class FiLM(nn.Module):
    """Feature-wise affine modulation from pooled input features."""

    def __init__(self, dim):
        super().__init__()

        self.generator = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim * 2)
        )

        # Start as identity modulation: gamma=1, beta=0
        final = self.generator[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        with torch.no_grad():
            final.bias[:dim].fill_(1.0)

    def forward(self, condition):
        gamma, beta = self.generator(condition).chunk(2, dim=1)
        return gamma[:, :, None, None], beta[:, :, None, None]


class AttBlockFiLM(nn.Module):
    def __init__(self, dim, ffn_scale=2.0):
        super().__init__()

        self.norm1 = LayerNorm(dim)
        self.norm2 = LayerNorm(dim)

        self.safm = SAFM(dim)
        self.film = FiLM(dim)
        self.ccm = CCM(dim, ffn_scale)

    def forward(self, x, condition):
        feature = self.safm(self.norm1(x))

        gamma, beta = self.film(condition)
        feature = gamma * feature + beta

        x = feature + x
        x = self.ccm(self.norm2(x)) + x

        return x


@ARCH_REGISTRY.register()
class SAFMNFiLM(nn.Module):
    def __init__(
        self,
        dim=36,
        n_blocks=8,
        ffn_scale=2.0,
        upscaling_factor=4
    ):
        super().__init__()

        self.to_feat = nn.Conv2d(3, dim, 3, 1, 1)

        self.blocks = nn.ModuleList([
            AttBlockFiLM(dim, ffn_scale)
            for _ in range(n_blocks)
        ])

        self.to_img = nn.Sequential(
            nn.Conv2d(
                dim,
                3 * upscaling_factor**2,
                3, 1, 1
            ),
            nn.PixelShuffle(upscaling_factor)
        )

    def forward(self, x):
        x = self.to_feat(x)

        # Shared learned conditioning from input features
        condition = torch.nn.functional.adaptive_avg_pool2d(
            x, 1
        ).flatten(1)

        residual = x

        for block in self.blocks:
            x = block(x, condition)

        x = x + residual
        return self.to_img(x)
