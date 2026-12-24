# Copyright (c) 2026, Jingze Shi.
from typing import Optional

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import _core
from triton.experimental.gluon.language.nvidia.hopper import (
    tma,
    warpgroup_mma,
    warpgroup_mma_wait as _warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


_TMA_DTYPES = {
    torch.float16: gl.float16,
    torch.bfloat16: gl.bfloat16,
    torch.float32: gl.float32,
    torch.float8_e4m3fn: gl.float8e4nv,
    torch.float8_e5m2: gl.float8e5,
}


def make_tma_desc(
    tensor: torch.Tensor,
    block_shape: list[int],
    *,
    num_ctas: int = 1,
    cta_axis: Optional[int] = None,
    ragged: bool = False,
) -> TensorDescriptor:
    """
    Create a TMA descriptor for a shared memory tile.

    :param tensor: global tensor view, flattened to [total, heads, dim] for ragged access
    :param block_shape: TMA block shape including any virtual dimensions
    :param num_ctas: number of physical CTAs in the cluster
    :param cta_axis: block axis split between CTAs, or None to replicate the tile
    :param ragged: align the sequence end with the virtual bound used by tma_coords

    :return: tensor descriptor for the requested tile
    """
    if num_ctas not in (1, 2):
        raise ValueError("num_ctas must be 1 or 2")
    cga_layout = ()
    if num_ctas == 2:
        basis = [0] * len(block_shape)
        if cta_axis is not None:
            basis[cta_axis] = 1
        cga_layout = (tuple(basis),)

    layout = gl.NVMMASharedLayout.get_default_for(
        block_shape, _TMA_DTYPES[tensor.dtype], cga_layout=cga_layout
    )
    if not ragged:
        return TensorDescriptor.from_tensor(tensor, block_shape, layout)

    desc = TensorDescriptor(
        tensor,
        [0x7FFF0000, 0x7FFF0000, 0x40000000, *tensor.shape[1:]],
        [2**34 - tensor.stride(0), tensor.stride(0), *tensor.stride()],
        block_shape,
        layout,
    )
    # TODO: remove once virtual ragged bounds are supported by TensorDescriptor.
    # https://github.com/triton-lang/triton/issues/13001
    desc.allow_small_alloc = True
    return desc


@gluon.jit
def tma_coords(
    desc,
    batch_idx,
    offset,
    seqlen,
    row,
    head_idx,
    HEAD_MAJOR: gl.constexpr = False,
    split_idx=None,
    group_idx=None,
):
    """
    Map a logical sequence row to the coordinates expected by a TMA descriptor.

    :param desc: descriptor created by make_tma_desc
    :param batch_idx: batch index, or None for flattened head-major sequences
    :param offset: starting row of the sequence in flattened storage
    :param seqlen: actual sequence length used to align the ragged upper bound
    :param row: tile start relative to the sequence
    :param head_idx: head index in the descriptor
    :param HEAD_MAJOR: whether the head dimension precedes the sequence dimension
    :param split_idx: optional leading split coordinate for head-major storage
    :param group_idx: optional head coordinate within a packed group

    :return: one coordinate per descriptor dimension
    """
    if HEAD_MAJOR:
        if batch_idx is None:
            coords = [head_idx, offset + row]
        else:
            coords = [batch_idx, head_idx, row]
        if split_idx is not None:
            coords = [split_idx] + coords
        if group_idx is not None:
            coords = coords + [group_idx]
        if gl.constexpr(len(desc.block_shape) == len(coords) + 1):
            coords = coords + [0]
    elif group_idx is not None:
        coords = [batch_idx, row, head_idx, group_idx, 0]
    elif gl.constexpr(len(desc.block_shape) == 5):
        # Align the sequence end with the virtual TMA bound
        coords = [0x40000000, offset + seqlen, 0x40000000 - seqlen + row, head_idx, 0]
    elif gl.constexpr(len(desc.block_shape) == 3):
        coords = [offset + row, head_idx, 0]
    else:
        coords = [batch_idx, row, head_idx, 0]
    return coords


@gluon.jit
def async_load(tile, desc, coords, ready):
    """
    Issue a TMA load against the ready barrier armed by producer_acquire.

    :param tile: destination SMEM tile
    :param desc: TMA descriptor for the source tensor in global memory
    :param coords: starting coordinates in descriptor order
    :param ready: barrier tracking completion of the expected transfer bytes
    """
    tma.async_load(
        desc, coords, ready, tile.reinterpret(shape=desc.block_shape, layout=desc.layout)
    )


@gluon.jit
def async_store(tile, desc, coords, FRAGMENT_IDX: gl.constexpr = 0, ADD: gl.constexpr = False):
    """
    Store or accumulate one TMA tile at a fragment offset along the last dimension.

    :param tile: source SMEM tile
    :param desc: TMA descriptor for the destination tensor in global memory
    :param coords: starting coordinates of fragment zero in descriptor order
    :param FRAGMENT_IDX: fragment index in units of desc.block_shape[-1] elements
    :param ADD: atomically add to the destination instead of overwriting it
    """
    if gl.constexpr(FRAGMENT_IDX != 0):
        coords = coords[:-1] + [coords[-1] + FRAGMENT_IDX * desc.block_shape[-1]]
    tile = tile.reinterpret(shape=desc.block_shape, layout=desc.layout)
    if ADD:
        tma.async_atomic_add(desc, coords, tile)
    else:
        tma.async_store(desc, coords, tile)


store_wait = tma.store_wait


@_core.builtin
def warpgroup_mma_wait(num_outstanding=0, deps=None, _semantic=None):
    """
    Wait for this warpgroup's MMA groups and mark the results as warpgroup-local.

    :param num_outstanding: maximum number of recent groups allowed to remain in flight
    :param deps: accumulators and operands that must stay live through the wait
    :param _semantic: compiler context supplied by Gluon to annotate the wait results

    :return: dependency values after the wait
    """
    result = _warpgroup_mma_wait(num_outstanding=num_outstanding, deps=deps, _semantic=_semantic)
    results = result if isinstance(result, tuple) else (result,)
    for value in results:
        value.handle.set_attr("warpGroupLocal", _semantic.builder.get_unit_attr())
    return result


@_core.builtin
def warpgroup_mma_wait_rs(pending, rA, _semantic=None):
    """
    Drain a register x SMEM WGMMA while keeping its register operand live.

    :param pending: pending FP32 accumulator returned by gemm_rs
    :param rA: unpacked FP16 or BF16 register operand returned by gemm_rs
    :param _semantic: compiler context supplied by Gluon for the operand layouts

    :return: completed FP32 accumulator
    """
    # A multi-result wait puts warpGroupLocal on tt.annotate instead of the wait
    acc = warpgroup_mma_wait(num_outstanding=0, deps=(pending,), _semantic=_semantic)

    # Tie each output to its accumulator input and keep rA live through the wait
    builder = _semantic.builder
    num_acc = builder.get_total_elems_per_thread(acc.type.to_ir(builder))
    num_a = builder.get_total_elems_per_thread(rA.type.to_ir(builder))
    constraints = ["=f"] * num_acc + [str(i) for i in range(num_acc)] + ["h"] * num_a
    return gl.inline_asm(
        "// keep register operand live through WGMMA wait",
        constraints=",".join(constraints),
        args=(acc, rA),
        result_types=acc.type,
        is_pure=True,
        _semantic=_semantic,
    )


@gluon.jit
def pack_mma_operand(rA, dtype: gl.constexpr, layout: gl.constexpr):
    """
    Convert a register operand and pack adjacent columns into 32-bit words.

    :param rA: FP32 operand of shape [M, N]
    :param dtype: target FP16, BF16 or FP8 element type
    :param layout: operand layout before packing

    :return: packed tile with two 16-bit or four 8-bit elements per word
    """
    gl.static_assert(dtype == gl.bfloat16 or dtype == gl.float16 or dtype.is_fp8())
    rA = gl.convert_layout(rA, layout)
    TILE_M: gl.constexpr = rA.shape[0]
    TILE_N: gl.constexpr = rA.shape[1]
    if gl.constexpr(dtype.is_fp8()):
        rA = rA.to(dtype).to(gl.uint8, bitcast=True)
        a, b = rA.reshape([TILE_M, TILE_N // 4, 2, 2]).split()
        a0, a1 = a.split()
        b0, b1 = b.split()
        packed = (
            a0.to(gl.uint32)
            | (b0.to(gl.uint32) << 8)
            | (a1.to(gl.uint32) << 16)
            | (b1.to(gl.uint32) << 24)
        )
    else:
        a, b = rA.reshape([TILE_M, TILE_N // 2, 2]).split()
        asm: gl.constexpr = (
            "cvt.rn.bf16x2.f32 $0, $2, $1;"
            if dtype == gl.bfloat16
            else "cvt.rn.f16x2.f32 $0, $2, $1;"
        )
        packed = gl.inline_asm_elementwise(
            asm,
            constraints="=r,f,f",
            args=[a, b],
            dtype=gl.uint32,
            is_pure=True,
            pack=1,
        )
    return packed


@gluon.jit
def unpack_mma_operand(rA, dtype: gl.constexpr, layout: gl.constexpr):
    """
    Restore a 16-bit WGMMA operand from the low and high halves of each word.

    :param rA: packed register tile of shape [M, N // 2]
    :param dtype: FP16 or BF16 element type used when packing
    :param layout: target register layout for the left WGMMA operand

    :return: unpacked register tile of shape [M, N]
    """
    TILE_M: gl.constexpr = rA.shape[0]
    TILE_N: gl.constexpr = rA.shape[1] * 2
    a, b = gl.inline_asm_elementwise(
        "mov.b32 {$0, $1}, $2;",
        constraints="=h,=h,r",
        args=[rA],
        dtype=(gl.uint16, gl.uint16),
        is_pure=True,
        pack=1,
    )
    a = a.to(dtype, bitcast=True)
    b = b.to(dtype, bitcast=True)
    rA = gl.join(a, b)
    return gl.convert_layout(rA.reshape([TILE_M, TILE_N]), layout)


# TODO: Enable descriptor_mode="inline" for both WGMMA paths to reduce register pressure
# once supported upstream: https://github.com/triton-lang/triton/issues/12631
@gluon.jit
def gemm(acc, sA, sB, use_acc=True):
    """
    Issue asynchronous SMEM x SMEM WGMMA.

    :param acc: register accumulator defining the output shape and layout
    :param sA: left SMEM tile of shape [M, K]
    :param sB: right SMEM tile of shape [K, N]
    :param use_acc: add to the current accumulator instead of starting from zero

    :return: pending accumulator to pass to warpgroup_mma_wait
    """
    return warpgroup_mma(sA, sB, acc, use_acc=use_acc, is_async=True)


@gluon.jit
def gemm_rs(acc, rA, sB, lhs_layout: gl.constexpr):
    """
    Issue asynchronous register x SMEM WGMMA.

    :param acc: initial register accumulator
    :param rA: left operand packed as two 16-bit elements per word
    :param sB: right SMEM tile whose dtype determines how to unpack rA
    :param lhs_layout: register layout for the unpacked left operand

    :return: pending accumulator and unpacked operand to keep live through warpgroup_mma_wait
    """
    rA = unpack_mma_operand(rA, sB.dtype, lhs_layout)
    pending = warpgroup_mma(rA, sB, acc, is_async=True)
    return pending, rA
