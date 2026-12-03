from dataclasses import dataclass
from functools import wraps
from importlib import import_module
from pathlib import Path
import sys
from typing import Callable


SUPPORTED_BACKENDS = ("triton", "gluon")

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


@dataclass(frozen=True)
class AttentionBackend:
    """Attention entry points and capabilities used by the test suite."""

    name: str
    flash_attn_func: Callable
    flash_attn_varlen_func: Callable
    window_sizes_heuristic: Callable


def _ignore_autotune(function: Callable) -> Callable:
    """Drop the Triton-only autotune control before calling Gluon."""

    @wraps(function)
    def wrapped(*args, **kwargs):
        kwargs.pop("is_autotune", None)
        return function(*args, **kwargs)

    return wrapped


def get_attention_backend(name: str) -> AttentionBackend:
    """Load one backend without going through package-level auto dispatch."""

    if name not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported attention backend: {name}")

    interface = import_module(f"flash_sparse_attn.ops.{name}.interface")
    utils = import_module(f"flash_sparse_attn.ops.{name}.utils")
    if name == "gluon":
        return AttentionBackend(
            name=name,
            flash_attn_func=_ignore_autotune(interface.flash_attn_func),
            flash_attn_varlen_func=_ignore_autotune(interface.flash_attn_varlen_func),
            window_sizes_heuristic=utils.window_sizes_heuristic,
        )
    return AttentionBackend(
        name=name,
        flash_attn_func=interface.flash_attn_func,
        flash_attn_varlen_func=interface.flash_attn_varlen_func,
        window_sizes_heuristic=utils.window_sizes_heuristic,
    )
