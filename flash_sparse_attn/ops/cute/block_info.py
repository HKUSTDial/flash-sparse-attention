# Copyright (c) 2026, Jingze Shi.
# Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
from typing import Tuple, Optional
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Int32, const_expr

from flash_sparse_attn.ops.cute.seqlen_info import SeqlenInfoQK, SeqlenInfoQKNewK


@dataclass(frozen=True)
class BlockInfo:
    tile_m: cutlass.Constexpr[int]
    tile_n: cutlass.Constexpr[int]
    is_causal: cutlass.Constexpr[bool]
    is_local: cutlass.Constexpr[bool] = False
    is_split_kv: cutlass.Constexpr[bool] = False
    window_size_sink: Optional[Int32] = None
    window_size_left: Optional[Int32] = None
    window_size_right: Optional[Int32] = None
    window_size_near: Optional[Int32] = None
    qhead_per_kvhead_packgqa: cutlass.Constexpr[int] = 1
    num_splits: Int32 = 1
    # If True, the scheduler packs num_splits into the top 16 bits of split_idx
    pack_split_idx: cutlass.Constexpr[bool] = False
    num_n_blocks_per_split: Optional[cutlass.Constexpr[Int32]] = None

    @cute.jit
    def get_n_block_min_max(
        self,
        seqlen_info: SeqlenInfoQK,
        m_block: Int32,
        split_idx: Int32 = 0,
        num_splits: Int32 = 1,
    ) -> Tuple[Int32, Int32, Int32, Int32, Int32, Int32]:
        n_block_max = cute.ceil_div(seqlen_info.seqlen_k, self.tile_n)
        n_block_min = Int32(0)
        n_block_window_max = n_block_max
        n_block_window_min = n_block_min
        n_block_sink_min = Int32(0)
        n_block_sink_max = Int32(0)
        if const_expr(self.is_causal or self.is_local):
            m_idx_max = (m_block + 1) * self.tile_m
            if const_expr(self.qhead_per_kvhead_packgqa > 1):
                m_idx_max = cute.ceil_div(m_idx_max, self.qhead_per_kvhead_packgqa)
            m_idx_max = cutlass.min(m_idx_max, seqlen_info.seqlen_q)
            n_idx = m_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q
            n_block_max = cutlass.min(n_block_max, cute.ceil_div(n_idx, self.tile_n))
            if const_expr(self.is_local):
                n_idx_right = n_idx - self.window_size_near - self.window_size_right
                n_block_window_max = cutlass.min(
                    n_block_window_max,
                    cutlass.max(cute.ceil_div(n_idx_right, self.tile_n), 0),
                )
        if const_expr(self.is_local):
            n_block_sink_max = cutlass.min(
                cute.ceil_div(self.window_size_sink, self.tile_n),
                cutlass.max(cute.ceil_div(n_idx, self.tile_n), 0),
            )
            n_block_sink_exclude_max = cute.ceil_div(self.window_size_sink, self.tile_n)
            m_idx_min = m_block * self.tile_m
            if const_expr(self.qhead_per_kvhead_packgqa > 1):
                m_idx_min = m_idx_min // self.qhead_per_kvhead_packgqa
            n_idx = m_idx_min + seqlen_info.seqlen_k - seqlen_info.seqlen_q
            n_idx_near = n_idx - self.window_size_near
            n_block_min = cutlass.max(n_idx_near // self.tile_n, 0)
            n_block_min = cutlass.max(n_block_min, n_block_sink_exclude_max)
            n_idx_left = (
                n_idx - self.window_size_near - self.window_size_right - self.window_size_left
            )
            n_block_window_min = cutlass.max(n_idx_left // self.tile_n, 0)
            n_block_window_min = cutlass.max(n_block_window_min, n_block_sink_exclude_max)
        if const_expr(self.is_split_kv):
            if const_expr(self.pack_split_idx):
                # Unpack num_splits from top 16 bits of split_idx (packed by scheduler)
                num_splits = split_idx >> 16
                split_idx = split_idx & 0xFFFF
            else:
                num_splits = self.num_splits
            if const_expr(self.num_n_blocks_per_split is not None):
                num_n_blocks_per_split = self.num_n_blocks_per_split
                n_block_min = n_block_min + split_idx * num_n_blocks_per_split
                n_block_max = cutlass.min(n_block_min + num_n_blocks_per_split, n_block_max)
                n_block_sink_max = n_block_sink_max if split_idx == 0 else Int32(0)
                if const_expr(self.is_local):
                    n_block_window_min = n_block_min
                    n_block_window_max = n_block_min
            elif const_expr(self.is_local):
                n_block_diag_min = (
                    cutlass.max(
                        cute.ceil_div(cutlass.max(n_idx_near + 1, 0), self.tile_n),
                        0,
                    )
                    if seqlen_info.seqlen_q == 1
                    else n_block_min
                )
                n_block_diag_min = cutlass.max(n_block_diag_min, n_block_sink_exclude_max)
                n_block_diag_max = n_block_max
                n_block_window_max = cutlass.max(n_block_window_max, n_block_window_min)
                total_n_blocks = cutlass.max(n_block_window_max - n_block_window_min, 0)
                base = total_n_blocks // num_splits
                extra = total_n_blocks % num_splits
                n_block_window_min_new = n_block_window_min + (
                    split_idx * (base + 1)
                    if split_idx < extra
                    else extra * (base + 1) + (split_idx - extra) * base
                )
                n_block_count = base + 1 if split_idx < extra else base
                n_block_window_max = cutlass.min(
                    n_block_window_min_new + n_block_count,
                    n_block_window_max,
                )
                n_block_window_min = n_block_window_min_new
                n_block_sink_max = n_block_sink_max if split_idx == 0 else Int32(0)
                n_block_non_diag_max = cutlass.max(n_block_window_max, n_block_sink_max)
                n_block_max = (
                    n_block_diag_max if split_idx >= num_splits - 1 else n_block_non_diag_max
                )
                n_block_min = (
                    n_block_diag_min if split_idx >= num_splits - 1 else n_block_non_diag_max
                )
            else:
                total_n_blocks = cutlass.max(n_block_max - n_block_min, 0)
                base = total_n_blocks // num_splits
                extra = total_n_blocks % num_splits
                n_block_min_new = n_block_min + (
                    split_idx * (base + 1)
                    if split_idx < extra
                    else extra * (base + 1) + (split_idx - extra) * base
                )
                n_block_count = base + 1 if split_idx < extra else base
                n_block_max = cutlass.min(n_block_min_new + n_block_count, n_block_max)
                n_block_min = n_block_min_new
                n_block_sink_max = n_block_sink_max if split_idx == 0 else Int32(0)
        n_block_min = cutlass.min(n_block_min, n_block_max)
        if const_expr(self.is_local):
            n_block_window_max = cutlass.max(
                cutlass.min(n_block_window_max, n_block_min),
                n_block_window_min,
            )
            n_block_sink_max = cutlass.max(n_block_sink_max, n_block_sink_min)
        else:
            n_block_window_min = Int32(0)
            n_block_window_max = Int32(0)
        return (
            n_block_min,
            n_block_max,
            n_block_window_min,
            n_block_window_max,
            n_block_sink_min,
            n_block_sink_max,
        )

    @cute.jit
    def get_m_block_min_max(
        self,
        seqlen_info: SeqlenInfoQK,
        n_block: Int32,
    ) -> Tuple[Int32, Int32, Int32, Int32, Int32, Int32]:
        g = self.qhead_per_kvhead_packgqa
        m_block_max = cute.ceil_div(seqlen_info.seqlen_q * g, self.tile_m)
        m_block_min = Int32(0)
        m_block_window_max = m_block_max
        m_block_window_min = m_block_min
        m_block_sink_min = Int32(0)
        m_block_sink_max = Int32(0)
        if const_expr(self.is_causal or self.is_local):
            n_idx_min = n_block * self.tile_n
            m_idx = n_idx_min + seqlen_info.seqlen_q - seqlen_info.seqlen_k
            m_block_min = cutlass.max(m_block_min, m_idx * g // self.tile_m)
            if const_expr(self.is_local):
                m_idx_right = m_idx + self.window_size_near + self.window_size_right
                m_block_window_min = cutlass.max(m_block_window_min, m_idx_right * g // self.tile_m)
        if const_expr(self.is_local):
            n_block_sink_exclude_max = cute.ceil_div(self.window_size_sink, self.tile_n)
            is_sink_block = n_block < n_block_sink_exclude_max
            n_idx_min = n_block * self.tile_n
            m_idx_sink = n_idx_min + seqlen_info.seqlen_q - seqlen_info.seqlen_k
            m_block_sink_min = cutlass.max(m_idx_sink * g // self.tile_m, 0)
            m_block_sink_max = (
                cute.ceil_div(seqlen_info.seqlen_q * g, self.tile_m) if is_sink_block else Int32(0)
            )
            m_block_sink_min = m_block_sink_min if is_sink_block else Int32(0)
            n_idx_max = (n_block + 1) * self.tile_n
            m_idx = n_idx_max + seqlen_info.seqlen_q - seqlen_info.seqlen_k
            m_idx_near = m_idx + self.window_size_near
            m_block_max = cutlass.min(m_block_max, cute.ceil_div(m_idx_near * g, self.tile_m))
            m_idx_left = (
                m_idx + self.window_size_near + self.window_size_right + self.window_size_left
            )
            m_block_window_max = cutlass.min(
                m_block_window_max,
                cute.ceil_div(m_idx_left * g, self.tile_m),
            )
            m_block_min = Int32(0) if is_sink_block else m_block_min
            m_block_max = Int32(0) if is_sink_block else m_block_max
            m_block_window_min = Int32(0) if is_sink_block else m_block_window_min
            m_block_window_max = Int32(0) if is_sink_block else m_block_window_max
        m_block_min = cutlass.min(m_block_min, m_block_max)
        if const_expr(self.is_local):
            m_block_window_min = cutlass.min(
                cutlass.max(m_block_window_min, m_block_max),
                m_block_window_max,
            )
            m_block_sink_min = cutlass.min(m_block_sink_min, m_block_sink_max)
        else:
            m_block_window_min = Int32(0)
            m_block_window_max = Int32(0)
        return (
            m_block_min,
            m_block_max,
            m_block_window_min,
            m_block_window_max,
            m_block_sink_min,
            m_block_sink_max,
        )

    @cute.jit
    def get_n_block_min_causal_local_mask(
        self,
        seqlen_info: SeqlenInfoQK,
        m_block: Int32,
        n_block_min: Int32,
        is_local: cutlass.Constexpr[Optional[bool]] = None,
    ) -> Int32:
        """If we have separate iterations with causal or local masking at the start, where do we stop"""
        is_local = self.is_local if const_expr(is_local is None) else is_local
        m_idx_min = m_block * self.tile_m
        if const_expr(self.qhead_per_kvhead_packgqa > 1):
            m_idx_min = m_idx_min // self.qhead_per_kvhead_packgqa
        n_idx = m_idx_min + seqlen_info.seqlen_k - seqlen_info.seqlen_q
        n_idx_right = (
            n_idx
            if const_expr(not is_local)
            else n_idx - self.window_size_near - self.window_size_right
        )
        return cutlass.max(n_block_min, n_idx_right // self.tile_n)

    @cute.jit
    def get_n_block_min_before_local_mask(
        self,
        seqlen_info: SeqlenInfoQK,
        m_block: Int32,
        n_block_min: Int32,
    ) -> Int32:
        """If we have separate iterations with local masking at the end, where do we stop the non-masked iterations"""
        if const_expr(not self.is_local):
            return n_block_min
        else:
            m_idx_max = (m_block + 1) * self.tile_m
            if const_expr(self.qhead_per_kvhead_packgqa > 1):
                m_idx_max = cute.ceil_div(m_idx_max, self.qhead_per_kvhead_packgqa)
            n_idx = m_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q
            n_idx_left = (
                n_idx - self.window_size_near - self.window_size_right - self.window_size_left
            )
            return cutlass.max(n_block_min, cute.ceil_div(n_idx_left, self.tile_n))

    @cute.jit
    def get_m_block_min_causal_local_mask(
        self,
        seqlen_info: SeqlenInfoQK,
        n_block: Int32,
        m_block_min: Int32,
    ) -> Int32:
        if const_expr(not self.is_causal and not self.is_local):
            return m_block_min
        n_idx_max = (n_block + 1) * self.tile_n
        m_idx = n_idx_max + seqlen_info.seqlen_q - seqlen_info.seqlen_k
        m_idx_right = (
            m_idx
            if const_expr(not self.is_local)
            else m_idx + self.window_size_near + self.window_size_right
        )
        return cutlass.max(m_block_min, cute.ceil_div(m_idx_right, self.tile_m))

    @cute.jit
    def get_m_block_max_before_local_mask(
        self,
        seqlen_info: SeqlenInfoQK,
        n_block: Int32,
        m_block_max: Int32,
    ) -> Int32:
        if const_expr(not self.is_local):
            return m_block_max
        n_idx_min = n_block * self.tile_n
        m_idx = n_idx_min + seqlen_info.seqlen_q - seqlen_info.seqlen_k
        m_idx_left = m_idx + self.window_size_near + self.window_size_right + self.window_size_left
        return cutlass.min(m_block_max, m_idx_left // self.tile_m)

    @cute.jit
    def get_n_block_max_for_m_block(
        self,
        seqlen_info: SeqlenInfoQK,
        m_block: Int32,
    ) -> Int32:
        n_block_max = cute.ceil_div(seqlen_info.seqlen_k, self.tile_n)
        if const_expr(self.is_causal or self.is_local):
            m_idx_max = (m_block + 1) * self.tile_m
            if const_expr(self.qhead_per_kvhead_packgqa > 1):
                m_idx_max = cute.ceil_div(m_idx_max, self.qhead_per_kvhead_packgqa)
            n_idx_right = m_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q
            n_block_max = cutlass.min(n_block_max, cute.ceil_div(n_idx_right, self.tile_n))
        return n_block_max


# Upstream kernels consume a single contiguous interval, not FSA's three ranges.
@dataclass(frozen=True)
class StandardBlockInfo:
    tile_m: cutlass.Constexpr[int]
    tile_n: cutlass.Constexpr[int]
    is_causal: cutlass.Constexpr[bool]
    is_local: cutlass.Constexpr[bool] = False
    is_split_kv: cutlass.Constexpr[bool] = False
    window_size_left: Optional[Int32] = None
    window_size_right: Optional[Int32] = None
    qhead_per_kvhead_packgqa: cutlass.Constexpr[int] = 1
    num_splits: Int32 = 1
    # If True, the scheduler packs num_splits into the top 16 bits of split_idx
    pack_split_idx: cutlass.Constexpr[bool] = False
    num_n_blocks_per_split: Optional[cutlass.Constexpr[Int32]] = None

    @cute.jit
    def get_n_block_min_max(
        self,
        seqlen_info: SeqlenInfoQK,
        m_block: Int32,
        split_idx: Int32 = 0,
        num_splits: Int32 = 1,
    ) -> Tuple[Int32, Int32]:
        n_block_max = cute.ceil_div(seqlen_info.seqlen_k, self.tile_n)
        if const_expr(self.is_causal or (self.is_local and self.window_size_right is not None)):
            m_idx_max = (m_block + 1) * self.tile_m
            if const_expr(self.qhead_per_kvhead_packgqa > 1):
                m_idx_max = cute.ceil_div(m_idx_max, self.qhead_per_kvhead_packgqa)
            n_idx = m_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q
            n_idx_right = n_idx if const_expr(self.is_causal) else n_idx + self.window_size_right
            n_block_max = min(n_block_max, cute.ceil_div(n_idx_right, self.tile_n))
        n_block_min = 0
        if const_expr(self.is_local and self.window_size_left is not None):
            m_idx_min = m_block * self.tile_m
            if const_expr(self.qhead_per_kvhead_packgqa > 1):
                m_idx_min = m_idx_min // self.qhead_per_kvhead_packgqa
            n_idx = m_idx_min + seqlen_info.seqlen_k - seqlen_info.seqlen_q
            n_idx_left = n_idx - self.window_size_left
            n_block_min = cutlass.max(n_idx_left // self.tile_n, 0)
        if cutlass.const_expr(self.is_split_kv):
            if const_expr(self.pack_split_idx):
                # Unpack num_splits from top 16 bits of split_idx (packed by scheduler)
                num_splits = split_idx >> 16
                split_idx = split_idx & 0xFFFF
            else:
                num_splits = self.num_splits
            if const_expr(self.num_n_blocks_per_split is not None):
                num_n_blocks_per_split = self.num_n_blocks_per_split
            else:
                num_n_blocks_per_split = (
                    Int32(0)
                    if n_block_max <= n_block_min
                    else (n_block_max - n_block_min + num_splits - 1) // num_splits
                )
            n_block_min = n_block_min + split_idx * num_n_blocks_per_split
            n_block_max = cutlass.min(n_block_min + num_n_blocks_per_split, n_block_max)
        return n_block_min, n_block_max

    def has_kv_work(self, n_block_min: Int32, n_block_max: Int32):
        """Whether a (tile, split) owns KV blocks.

        With SplitKV, ceil-divided ranges can leave a split with no blocks, and the count
        from get_n_block_min_max can be negative. Every warp role must skip such a split
        with this same predicate. Without SplitKV this is always True: callers handle an
        empty range themselves (e.g. with one fully masked iteration).
        """
        if const_expr(not self.is_split_kv):
            return True
        return n_block_min < n_block_max

    @cute.jit
    def get_m_block_min_max(self, seqlen_info: SeqlenInfoQK, n_block: Int32) -> Tuple[Int32, Int32]:
        # pack_gqa (backward): a Q position spans qhead_per_kvhead_packgqa consecutive rows, so
        # position bounds scale by it before they are turned into m blocks.
        g = self.qhead_per_kvhead_packgqa
        m_block_max = cute.ceil_div(seqlen_info.seqlen_q * g, self.tile_m)
        m_block_min = 0
        if const_expr(self.is_causal or (self.is_local and self.window_size_right is not None)):
            n_idx_min = n_block * self.tile_n
            m_idx = n_idx_min + seqlen_info.seqlen_q - seqlen_info.seqlen_k
            m_idx_right = m_idx if const_expr(self.is_causal) else m_idx - self.window_size_right
            m_block_min = max(m_block_min, (m_idx_right * g) // self.tile_m)
        if const_expr(self.is_local and self.window_size_left is not None):
            n_idx_max = (n_block + 1) * self.tile_n
            m_idx = n_idx_max + seqlen_info.seqlen_q - seqlen_info.seqlen_k
            m_idx_left = m_idx + self.window_size_left
            m_block_max = min(m_block_max, cute.ceil_div(m_idx_left * g, self.tile_m))
        return m_block_min, m_block_max

    @cute.jit
    def get_n_block_k_new_min_max(
        self,
        seqlen_info: SeqlenInfoQKNewK,
        m_block: Int32,
        split_idx: Int32 = 0,
        num_splits: Int32 = 1,
    ) -> Tuple[Int32, Int32]:
        """Get the block range for new K tokens (append KV).

        First computes the full n_block range via get_n_block_min_max, then maps
        those blocks into the new-K index space by subtracting seqlen_k_og.
        """
        n_block_min, n_block_max = self.get_n_block_min_max(
            seqlen_info,
            m_block,
            split_idx,
            num_splits,
        )
        idx_k_new_min = cutlass.max(n_block_min * self.tile_n - seqlen_info.seqlen_k_og, 0)
        idx_k_new_max = cutlass.min(
            n_block_max * self.tile_n - seqlen_info.seqlen_k_og, seqlen_info.seqlen_k_new
        )
        n_block_new_min = idx_k_new_min // self.tile_n
        n_block_new_max = (
            cute.ceil_div(idx_k_new_max, self.tile_n)
            if idx_k_new_max > idx_k_new_min
            else n_block_new_min
        )
        return n_block_new_min, n_block_new_max

    @cute.jit
    def get_n_block_min_causal_local_mask(
        self,
        seqlen_info: SeqlenInfoQK,
        m_block: Int32,
        n_block_min: Int32,
    ) -> Int32:
        """If we have separate iterations with causal or local masking at the start, where do we stop"""
        m_idx_min = m_block * self.tile_m
        if const_expr(self.qhead_per_kvhead_packgqa > 1):
            m_idx_min = m_idx_min // self.qhead_per_kvhead_packgqa
        n_idx = m_idx_min + seqlen_info.seqlen_k - seqlen_info.seqlen_q
        n_idx_right = (
            n_idx
            if const_expr(not self.is_local or self.window_size_right is None)
            else n_idx + self.window_size_right
        )
        return cutlass.max(n_block_min, n_idx_right // self.tile_n)

    @cute.jit
    def get_n_block_min_before_local_mask(
        self,
        seqlen_info: SeqlenInfoQK,
        m_block: Int32,
        n_block_min: Int32,
    ) -> Int32:
        """If we have separate iterations with local masking at the end, where do we stop the non-masked iterations"""
        if const_expr(not self.is_local or self.window_size_left is None):
            return n_block_min
        else:
            m_idx_max = (m_block + 1) * self.tile_m
            if const_expr(self.qhead_per_kvhead_packgqa > 1):
                m_idx_max = cute.ceil_div(m_idx_max, self.qhead_per_kvhead_packgqa)
            n_idx = m_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q
            n_idx_left = n_idx - self.window_size_left
            return cutlass.max(n_block_min, cute.ceil_div(n_idx_left, self.tile_n))

    @cute.jit
    def get_n_block_max_for_m_block(
        self,
        seqlen_info: SeqlenInfoQK,
        m_block: Int32,
    ) -> Int32:
        n_block_max = cute.ceil_div(seqlen_info.seqlen_k, self.tile_n)
        if const_expr(self.is_causal or self.window_size_right is not None):
            m_idx_max = (m_block + 1) * self.tile_m
            if const_expr(self.qhead_per_kvhead_packgqa > 1):
                m_idx_max = cute.ceil_div(m_idx_max, self.qhead_per_kvhead_packgqa)
            n_idx_right = m_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q
            if const_expr(self.window_size_right is not None):
                n_idx_right += self.window_size_right
            n_block_max = min(n_block_max, cute.ceil_div(n_idx_right, self.tile_n))
        return n_block_max
