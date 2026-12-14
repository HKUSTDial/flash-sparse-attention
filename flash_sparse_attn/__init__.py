# Copyright (c) 2025, Jingze Shi.
import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
    major, minor = torch.cuda.get_device_capability(device)
    is_bw = torch.version.hip is not None and getattr(
        torch.cuda.get_device_properties(device), "gcnArchName", ""
    ).split(":")[0] == "gfx936"
    if major in [8, 9] and not is_bw:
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
