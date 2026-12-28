"""ConvNeXt feature maps using the names and tensor layouts in BirdCODE."""

import torch
from torch import nn


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.dwconv = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.layernorm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, 4 * width)
        self.pwconv2 = nn.Linear(4 * width, width)
        self.layer_scale_parameter = nn.Parameter(torch.ones(width))

    def forward(self, x):
        y = self.layernorm(self.dwconv(x).movedim(1, -1))
        y = self.pwconv2(nn.functional.gelu(self.pwconv1(y)))
        return x + (y * self.layer_scale_parameter).movedim(-1, 1)


class ConvNext(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config["model_type"] != "convnext" or config["hidden_act"] != "gelu":
            raise ValueError("Unsupported BirdCODE backbone")
        widths = config["hidden_sizes"]
        patch = config["patch_size"]
        self.embeddings = nn.Module()
        self.embeddings.patch_embeddings = nn.Conv2d(1, widths[0], patch, stride=patch)
        self.embeddings.layernorm = ChannelNorm(widths[0], eps=1e-6)
        self.encoder = nn.Module()
        self.encoder.stages = nn.ModuleList()
        for i, (width, depth) in enumerate(zip(widths, config["depths"], strict=True)):
            stage = nn.Module()
            stage.downsampling_layer = (
                nn.Identity()
                if i == 0
                else nn.Sequential(
                    ChannelNorm(widths[i - 1], eps=1e-6),
                    nn.Conv2d(widths[i - 1], width, 2, stride=2),
                )
            )
            stage.layers = nn.Sequential(*(Block(width) for _ in range(depth)))
            self.encoder.stages.append(stage)
        # The checkpoint includes the pooled output norm even though we use spatial features.
        self.layernorm = nn.LayerNorm(widths[-1], eps=config["layer_norm_eps"])

    def forward(self, x):
        x = self.embeddings.layernorm(self.embeddings.patch_embeddings(x))
        for stage in self.encoder.stages:
            x = stage.layers(stage.downsampling_layer(x))
        return x
