# Copyright (c) 2026, Jingze Shi.
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import _core
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2


@_core.builtin
def async_load(
    tile, ptrs, mask=None, CACHE_MODIFIER=".cg", EVICTION_POLICY="evict_first", _semantic=None
):
    """
    Issue a global-to-SMEM copy without committing the copy group.

    :param tile: destination SMEM tile
    :param ptrs: source pointers in global memory
    :param mask: optional predicate for each source element
    :param CACHE_MODIFIER: cache modifier for the global load
    :param EVICTION_POLICY: cache eviction hint for the global load
    :param _semantic: compiler context supplied by Gluon for the copy operation
    """
    async_copy.async_load(
        tile,
        ptrs,
        mask=mask,
        cache_modifier=CACHE_MODIFIER,
        eviction_policy=EVICTION_POLICY,
        _semantic=_semantic,
    )


@gluon.jit
def convert_layout_smem(sTile, rTile, layout: gl.constexpr):
    """
    Convert a register tile to another distributed layout through shared memory.

    :param sTile: shared memory tile available for reuse
    :param rTile: source register tile
    :param layout: target distributed layout

    :return: register tile in the target layout with the dtype of sTile
    """
    sTile.store(rTile.to(sTile.dtype))
    gl.barrier()
    return sTile.load(layout)


@gluon.jit
def reshape_acc_to_frgA(acc):
    """
    Split an accumulator along N for use as the register A operand of the next MMA.

    :param acc: register tile of shape [M, N] with N in {16, 32, 64, 128}

    :return: tuple of [M, 16] fragments in increasing K order
    """
    MMA_K: gl.constexpr = 16
    TILE_M: gl.constexpr = acc.shape[0]
    TILE_N: gl.constexpr = acc.shape[1]

    if TILE_N == MMA_K:
        return (acc,)
    elif TILE_N == 2 * MMA_K:
        a0, a1 = acc.reshape((TILE_M, 2, MMA_K)).permute(0, 2, 1).split()
        return (a0, a1)
    elif TILE_N == 4 * MMA_K:
        a02, a13 = (
            acc.reshape((TILE_M, 4, MMA_K)).permute(0, 2, 1).reshape((TILE_M, MMA_K, 2, 2)).split()
        )
        a0, a2 = a02.split()
        a1, a3 = a13.split()
        return (a0, a1, a2, a3)
    elif TILE_N == 8 * MMA_K:
        a0246, a1357 = (
            acc.reshape((TILE_M, 8, MMA_K))
            .permute(0, 2, 1)
            .reshape((TILE_M, MMA_K, 2, 2, 2))
            .split()
        )
        a04, a26 = a0246.split()
        a15, a37 = a1357.split()
        a0, a4 = a04.split()
        a2, a6 = a26.split()
        a1, a5 = a15.split()
        a3, a7 = a37.split()
        return (a0, a1, a2, a3, a4, a5, a6, a7)
    else:
        gl.static_assert(False, "reshape_acc_to_frgA requires TILE_N in {16, 32, 64, 128}")


@gluon.jit
def gemm(
    acc,
    sA,
    sB,
    lhs_layout: gl.constexpr,
    rhs_layout: gl.constexpr,
    hook_fn=None,
    hook_args=(),
):
    """
    Accumulate SMEM x SMEM tiles, preloading the next K step before each MMA.

    :param acc: initial register accumulator
    :param sA: left SMEM tile of shape [M, K]
    :param sB: right SMEM tile of shape [K, N]
    :param lhs_layout: register layout for the A fragments
    :param rhs_layout: register layout for the B fragments
    :param hook_fn: optional hook called once after the first MMA
    :param hook_args: positional arguments for the hook

    :return: updated register accumulator
    """
    MMA_K: gl.constexpr = 16
    TILE_K: gl.constexpr = sA.shape[1]
    rA = sA.slice(0, MMA_K, dim=1).load(lhs_layout)
    rB = sB.slice(0, MMA_K, dim=0).load(rhs_layout)
    for k in gl.static_range(0, TILE_K, MMA_K):
        if k + MMA_K < TILE_K:
            rA_next = sA.slice(k + MMA_K, MMA_K, dim=1).load(lhs_layout)
            rB_next = sB.slice(k + MMA_K, MMA_K, dim=0).load(rhs_layout)
        acc = mma_v2(rA, rB, acc)
        if k == 0 and hook_fn is not None:
            hook_fn(*hook_args)
        if k + MMA_K < TILE_K:
            rA = rA_next
            rB = rB_next
    return acc


@gluon.jit
def gemm_rs(
    acc,
    rA,
    sB,
    lhs_layout: gl.constexpr,
    rhs_layout: gl.constexpr,
    hook_fn=None,
    hook_args=(),
):
    """
    Accumulate register x SMEM tiles, converting A to the B dtype one K step at a time.

    :param acc: initial register accumulator
    :param rA: left register tile of shape [M, K]
    :param sB: right SMEM tile of shape [K, N]
    :param lhs_layout: register layout for the A fragments
    :param rhs_layout: register layout for the B fragments
    :param hook_fn: optional hook called once after the first MMA
    :param hook_args: positional arguments for the hook

    :return: updated register accumulator
    """
    MMA_K: gl.constexpr = 16
    TILE_K: gl.constexpr = rA.shape[1]
    frgA = reshape_acc_to_frgA(rA)
    rA = gl.convert_layout(frgA[0].to(sB.dtype), lhs_layout)
    rB = sB.slice(0, MMA_K, dim=0).load(rhs_layout)
    for k in gl.static_range(0, TILE_K, MMA_K):
        if k + MMA_K < TILE_K:
            rA_next = gl.convert_layout(frgA[k // MMA_K + 1].to(sB.dtype), lhs_layout)
            rB_next = sB.slice(k + MMA_K, MMA_K, dim=0).load(rhs_layout)
        acc = mma_v2(rA, rB, acc)
        if k == 0 and hook_fn is not None:
            hook_fn(*hook_args)
        if k + MMA_K < TILE_K:
            rA = rA_next
            rB = rB_next
    return acc


@gluon.jit
def atomic_add(
    base_ptr,
    values,
    mn_block,
    stride_seq,
    offs_mn,
    offs_k,
    TILE_MN: gl.constexpr,
):
    """
    Atomically add an FP32 tile to global memory without reading back the old values.

    All addresses must be valid, including any padding in the last block.

    :param base_ptr: base pointer to the FP32 accumulator
    :param values: register tile to add
    :param mn_block: block index along the sequence dimension
    :param stride_seq: sequence stride in elements
    :param offs_mn: row offsets within the block
    :param offs_k: column offsets along the contiguous dimension
    :param TILE_MN: number of sequence rows per block
    """
    # Form each 64-bit address at the reduction rather than keeping a pointer tile live.
    base_addr = (base_ptr + mn_block * TILE_MN * stride_seq).to(gl.uint64)
    element_offsets = offs_mn[:, None] * stride_seq + offs_k[None, :]
    # gl.inline_asm_elementwise(
    #     """
    #     {
    #         .reg .u64 addr;
    #         .reg .pred p;
    #         mul.wide.u32 addr, $2, 4;
    #         add.u64 addr, $1, addr;
    #         setp.ne.s32 p, $4, 0;
    #         @p red.global.add.f32 [addr], $3;
    #         mov.u32 $0, 0;
    #     }
    #     """,
    #     "=r,l,r,f,r",
    #     [base_addr, element_offsets, values, mask],
    #     dtype=gl.int32,
    #     is_pure=False,
    #     pack=1,
    # )
    gl.inline_asm_elementwise(
        """
        {
            .reg .u64 addr;
            mul.wide.u32 addr, $2, 4;
            add.u64 addr, $1, addr;
            red.global.add.f32 [addr], $3;
            mov.u32 $0, 0;
        }
        """,
        "=r,l,r,f",
        [base_addr, element_offsets, values],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )
