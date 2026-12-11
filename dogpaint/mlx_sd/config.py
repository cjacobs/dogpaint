# Copyright © 2023 Apple Inc.
#
# UNetConfig vendored from ml-explore/mlx-examples (stable_diffusion/config.py) under the
# MIT license in LICENSE-mlx-examples, with added ``mid_block`` and ``only_cross_attention`` fields.

from dataclasses import dataclass


@dataclass
class UNetConfig:
    in_channels: int = 4
    out_channels: int = 4
    conv_in_kernel: int = 3
    conv_out_kernel: int = 3
    block_out_channels: tuple[int] = (320, 640, 1280, 1280)
    layers_per_block: tuple[int] = (2, 2, 2, 2)
    mid_block_layers: int = 2
    transformer_layers_per_block: tuple[int] = (1, 1, 1, 1)
    num_attention_heads: tuple[int] = (5, 10, 20, 20)
    cross_attention_dim: tuple[int] = (1024,) * 4
    norm_num_groups: int = 32
    down_block_types: tuple[str] = (
        "CrossAttnDownBlock2D",
        "CrossAttnDownBlock2D",
        "CrossAttnDownBlock2D",
        "DownBlock2D",
    )
    up_block_types: tuple[str] = (
        "UpBlock2D",
        "CrossAttnUpBlock2D",
        "CrossAttnUpBlock2D",
        "CrossAttnUpBlock2D",
    )
    addition_embed_type: str | None = None
    addition_time_embed_dim: int | None = None
    projection_class_embeddings_input_dim: int | None = None
    mid_block: bool = True
    only_cross_attention: tuple[bool, ...] = (False, False, False, False)
