# Copyright (c) 2025, Jingze Shi.
import torch

from flash_sparse_attn.ops.triton.utils import is_gfx936

if torch.cuda.is_available():
    device = torch.device("cuda")
    major, minor = torch.cuda.get_device_capability(device)
    # gfx936 reports major version 9 but requires the HIP Triton backend.
    if major in [8, 9] and not is_gfx936(device):
        from flash_sparse_attn.ops.gluon.interface import flash_attn_func, flash_attn_varlen_func
    else:
        from flash_sparse_attn.ops.triton.interface import flash_attn_func, flash_attn_varlen_func
else:
    from flash_sparse_attn.ops.triton.interface import flash_attn_func, flash_attn_varlen_func


__version__ = "2.0.7"


__all__ = [
    "flash_attn_func",
    "flash_attn_varlen_func",
]
