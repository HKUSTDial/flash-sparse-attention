# Copyright (c) 2025, Jingze Shi.

__version__ = "2.0.6"

from flash_sparse_attn.ops.triton.interface import (
    flash_attn_func,
    flash_attn_varlen_func,
)


__all__ = [
    "flash_attn_func",
    "flash_attn_varlen_func",
]
