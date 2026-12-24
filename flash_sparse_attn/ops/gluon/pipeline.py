# Copyright (c) 2026, Jingze Shi.
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import _core
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.blackwell import (
    tcgen05_commit,
    tensor_memory_descriptor,
)
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier

from flash_sparse_attn.ops.gluon.hopper_helpers import async_store, store_wait
from flash_sparse_attn.ops.gluon.blackwell_helpers import store_tmem


@gluon.aggregate
class PipelineState:
    """
    Track nonempty tiles and streaming iterations independently within a partition.

    :param tile_epoch: number of nonempty work tiles completed by this partition
    :param iteration: streaming iteration count carried across tile boundaries
    """

    tile_epoch: gl.tensor
    iteration: gl.tensor

    @staticmethod
    @gluon.jit
    def create():
        """
        Initialize both counters before processing the first work tile.

        :return: pipeline state with both counters set to zero
        """
        return PipelineState(gl.to_tensor(0), gl.to_tensor(0))

    @gluon.must_use_result
    @gluon.jit
    def advance(self):
        """
        Advance one streaming iteration without resetting at tile boundaries.

        :return: new state with iteration incremented and tile_epoch unchanged
        """
        return PipelineState(self.tile_epoch, self.iteration + 1)

    @gluon.must_use_result
    @gluon.jit
    def advance_tile(self):
        """
        Advance one nonempty tile without changing the streaming iteration.

        :return: new state with tile_epoch incremented and iteration unchanged
        """
        return PipelineState(self.tile_epoch + 1, self.iteration)


@gluon.aggregate
class PipelineStage:
    """
    Map a logical iteration to a physical buffer slot and barrier phase.

    :param index: physical slot in the channel
    :param phase: barrier parity for the current use of the slot
    :param reuse: whether the producer must wait for the previous use of the slot
    """

    index: gl.tensor
    phase: gl.tensor
    reuse: gl.tensor

    @staticmethod
    @gluon.jit
    def get_transfer(
        state: PipelineState,
        USE_TILE_EPOCH: gl.constexpr = False,
        STRIDE: gl.constexpr = 1,
        OFFSET: gl.constexpr = 0,
    ):
        """
        Map a pipeline counter to a transfer number for interleaved or prefetched loads.

        :param state: partition counters used to select the transfer
        :param USE_TILE_EPOCH: use the nonempty tile count instead of the streaming iteration
        :param STRIDE: number of transfers per tick of the selected counter
        :param OFFSET: signed transfer offset applied after scaling by STRIDE

        :return: selected counter multiplied by STRIDE plus OFFSET
        """
        iteration = state.tile_epoch if USE_TILE_EPOCH else state.iteration
        return iteration * STRIDE + OFFSET

    @staticmethod
    @gluon.jit
    def create(iteration, NUM_STAGES: gl.constexpr, STAGE: gl.constexpr = None):
        """
        Select a rotating slot or advance the phase of a fixed slot.

        :param iteration: logical transfer number, or epoch when STAGE is fixed
        :param NUM_STAGES: number of slots in the ring
        :param STAGE: fixed slot, or None to rotate through the ring

        :return: slot index, current phase and whether this slot has been used before
        """
        if STAGE is not None:
            # Explicit stages share the same epoch within a work tile.
            return PipelineStage(gl.to_tensor(STAGE), iteration & 1, iteration > 0)
        return PipelineStage(
            iteration % NUM_STAGES,
            (iteration // NUM_STAGES) & 1,
            iteration >= NUM_STAGES,
        )


@gluon.aggregate
class Channel:
    """
    Own the payload and optional ready/release barriers, not the transfer protocol.

    :param mem: SMEM or TMEM descriptor, or tuple of payload descriptors
    :param ready: barrier signaling that a payload is ready, or None for external synchronization
    :param release: barrier signaling that storage can be reused, or None if not needed
    :param num_stages: stage count, or None for an unbatched barrier
    """

    mem: gl.shared_memory_descriptor | tensor_memory_descriptor | gl.tuple
    ready: gl.shared_memory_descriptor | gl.constexpr
    release: gl.shared_memory_descriptor | gl.constexpr
    num_stages: gl.constexpr

    @staticmethod
    @gluon.jit
    def create_smem(mem):
        """
        Group SMEM tiles synchronized by copy groups or CTA barriers.

        :param mem: nonempty tuple of SMEM descriptors with a common leading stage count

        :return: channel with external synchronization and no allocated barriers
        """
        gl.static_assert(isinstance(mem, gl.tuple))
        gl.static_assert(len(mem) > 0)
        num_stages: gl.constexpr = mem[0].shape[0]
        for i in gl.static_range(len(mem)):
            gl.static_assert(isinstance(mem[i], gl.shared_memory_descriptor))
            gl.static_assert(mem[i].shape[0] == num_stages)
        return Channel(mem, None, None, num_stages)

    @staticmethod
    @gluon.jit
    def create(
        mem,
        NUM_STAGES: gl.constexpr = None,
        READY_COUNT: gl.constexpr = 1,
        RELEASE_COUNT: gl.constexpr = 1,
    ):
        """
        Allocate and initialize the barriers for a payload.

        :param mem: payload descriptor or tuple of descriptors
        :param NUM_STAGES: number of barrier slots, or None for a single unbatched exchange
        :param READY_COUNT: arrivals required to publish each payload
        :param RELEASE_COUNT: arrivals required for reuse, or zero to omit the release barrier

        :return: channel with initialized ready and optional release barriers
        """
        # A resident tile or a single exchange uses an unbatched barrier.
        ready = mbarrier.allocate_mbarrier(batch=NUM_STAGES)
        if RELEASE_COUNT:
            release = mbarrier.allocate_mbarrier(batch=NUM_STAGES)
        else:
            release = None
        if NUM_STAGES is None:
            mbarrier.init(ready, count=READY_COUNT)
            if RELEASE_COUNT:
                mbarrier.init(release, count=RELEASE_COUNT)
        else:
            for slot in gl.static_range(NUM_STAGES):
                mbarrier.init(ready.index(slot), count=READY_COUNT)
                if RELEASE_COUNT:
                    mbarrier.init(release.index(slot), count=RELEASE_COUNT)
        return Channel(mem, ready, release, NUM_STAGES)

    @_core.builtin
    def get_smem_deps(self, _semantic=None):
        """
        Keep shared allocations alive even when the payload also contains TMEM.

        :param _semantic: compiler context supplied by Gluon

        :return: tuple of SMEM descriptors with their stage dimensions intact
        """
        tiles = self.mem if isinstance(self.mem, gl.tuple) else (self.mem,)
        return gl.tuple(tile for tile in tiles if isinstance(tile, gl.shared_memory_descriptor))

    @_core.builtin
    def get_tile(self, index=0, _semantic=None):
        """
        Select a physical slot without waiting for the producer.

        :param index: zero-based index along the leading stage dimension
        :param _semantic: compiler context supplied by Gluon

        :return: indexed descriptor or tuple with None in place of non-SMEM entries
        """
        if isinstance(self.mem, gl.tuple):
            return gl.tuple(
                mem.index(index, _semantic=_semantic)
                if isinstance(mem, gl.shared_memory_descriptor)
                else gl.constexpr(None)
                for mem in self.mem
            )
        return self.mem.index(index, _semantic=_semantic)

    @_core.builtin
    def get_smem_tile(self, index, _semantic=None):
        """
        Collect the SMEM tiles and their wait dependencies.

        :param index: physical slot to select
        :param _semantic: compiler context supplied by Gluon

        :return: selected payload and a tuple containing only its SMEM dependencies
        """
        tiles = self.get_tile(index, _semantic=_semantic)
        if isinstance(tiles, gl.tuple):
            deps = gl.tuple(tile for tile in tiles if isinstance(tile, gl.shared_memory_descriptor))
            return gl.tuple((tiles, deps))
        return gl.tuple((tiles, gl.tuple((tiles,))))

    @gluon.jit
    def producer_acquire(self, stage: PipelineStage):
        """
        Wait for the previous release only when reusing a slot.

        :param stage: slot and phase of the incoming transfer

        :return: selected payload, ready barrier and SMEM dependencies
        """
        tile, deps = self.get_smem_tile(stage.index)
        if stage.reuse:
            mbarrier.wait(self.release.index(stage.index), phase=stage.phase ^ 1, deps=deps)
        return tile, self.ready.index(stage.index), deps

    @gluon.jit
    def producer_wait_release(self, stage: PipelineStage):
        """
        Wait for the consumer to release the specified transfer.

        :param stage: slot and phase of the transfer being drained
        """
        _, deps = self.get_smem_tile(stage.index)
        mbarrier.wait(self.release.index(stage.index), phase=stage.phase, deps=deps)

    @gluon.jit
    def consumer_wait(self, stage: PipelineStage):
        """
        Wait until the producer has published the selected payload.

        :param stage: slot and phase of the transfer to consume

        :return: selected payload and the barrier to signal after its last use
        """
        tile, deps = self.get_smem_tile(stage.index)
        mbarrier.wait(self.ready.index(stage.index), phase=stage.phase, deps=deps)
        return tile, self.release.index(stage.index)

    @gluon.jit
    def invalidate(self):
        """Keep SMEM alive through the final use and invalidate all allocated barriers."""
        deps = self.get_smem_deps()
        for i in gl.static_range(len(deps)):
            deps[i]._keep_alive()
        if self.ready is None:
            return
        if self.num_stages is None:
            mbarrier.invalidate(self.ready)
            if self.release is not None:
                mbarrier.invalidate(self.release)
        else:
            for slot in gl.static_range(self.num_stages):
                mbarrier.invalidate(self.ready.index(slot))
                if self.release is not None:
                    mbarrier.invalidate(self.release.index(slot))


@gluon.aggregate
class PipelineCpAsyncSM80:
    """
    Select SMEM tiles while sharing the thread's ordered cp.async groups.

    :param channel: staged SMEM destinations synchronized by copy groups and CTA barriers
    """

    channel: Channel

    @staticmethod
    @gluon.jit
    def create(mem):
        """
        Group copy destinations that advance together.

        :param mem: nonempty tuple of SMEM descriptors with a common leading stage count

        :return: pipeline sharing the issuing thread's copy-group order
        """
        return PipelineCpAsyncSM80(Channel.create_smem(mem))

    @gluon.jit
    def get_tile(self, iteration=0):
        """
        Select tiles without issuing another wait.

        :param iteration: logical iteration mapped to a slot modulo the stage count

        :return: tuple of SMEM tiles for this iteration
        """
        return self.channel.get_tile(iteration % self.channel.num_stages)

    @gluon.jit
    def producer_acquire(self, iteration=0):
        """
        Select the producer slot without waiting for prior readers.

        :param iteration: logical iteration mapped to a slot modulo the stage count

        :return: tuple of writable SMEM tiles
        """
        return self.get_tile(iteration)

    @_core.builtin
    def producer_commit(self, _semantic=None):
        """
        Commit the copies issued since the previous cp.async group boundary.

        :param _semantic: compiler context supplied by Gluon
        """
        async_copy.commit_group(_semantic=_semantic)

    @gluon.jit
    def consumer_wait(self, iteration=0, NUM_PENDING: gl.constexpr = 0):
        """
        Wait for copy groups and make the completed tiles visible to the CTA.

        :param iteration: logical iteration mapped to a slot modulo the stage count
        :param NUM_PENDING: maximum number of recent copy groups allowed to remain in flight

        :return: tuple of SMEM tiles selected after the wait and CTA barrier
        """
        async_copy.wait_group(NUM_PENDING)
        gl.barrier()
        return self.get_tile(iteration)

    @_core.builtin
    def consumer_release(self, _semantic=None):
        """
        Synchronize readers before the next overwrite of shared storage.

        :param _semantic: compiler context supplied by Gluon
        """
        gl.barrier(_semantic=_semantic)

    @gluon.jit
    def consumer_tail(self):
        """Synchronize consumers before reusing resident shared memory."""
        self.consumer_release()


@gluon.aggregate
class PipelineAsyncMmaSM80:
    """
    Stage warp-written SMEM operands for MMA.

    :param channel: staged SMEM operands written by the producer warps
    """

    channel: Channel

    @staticmethod
    @gluon.jit
    def create(mem):
        """
        Group operands published together for MMA.

        :param mem: nonempty tuple of SMEM descriptors with a common leading stage count

        :return: pipeline for warp-written MMA operands
        """
        return PipelineAsyncMmaSM80(Channel.create_smem(mem))

    @gluon.jit
    def get_tile(self, iteration=0):
        """
        Select tiles without issuing another wait.

        :param iteration: logical iteration mapped to a slot modulo the stage count

        :return: tuple of SMEM tiles for this iteration
        """
        return self.channel.get_tile(iteration % self.channel.num_stages)

    @gluon.jit
    def producer_acquire(self, iteration=0):
        """
        Select the producer slot without waiting for prior readers.

        :param iteration: logical iteration mapped to a slot modulo the stage count

        :return: tuple of writable SMEM tiles
        """
        return self.get_tile(iteration)

    @gluon.jit
    def producer_commit(self):
        """Synchronize the CTA after writing the MMA operands."""
        gl.barrier()


@_core.builtin
def _get_transaction_bytes(deps, _semantic=None):
    """
    Count the bytes loaded per CTA for one ready barrier.

    :param deps: SMEM tiles targeted by the transfers sharing this barrier
    :param _semantic: compiler context supplied by Gluon

    :return: total expected byte count per CTA for the selected stage
    """
    return gl.constexpr(sum(tile.nbytes_per_cta for tile in deps))


@gluon.aggregate
class PipelineTmaAsyncSM90:
    """
    Stage TMA loads for asynchronous warpgroup consumers.

    :param channel: TMA destinations with a ready barrier and optional release barrier
    """

    channel: Channel

    @staticmethod
    @gluon.jit
    def create(mem, SINGLE_USE: gl.constexpr = False):
        """
        Set up a resident TMA load or a ring of reusable destinations.

        :param mem: nonempty tuple of SMEM descriptors with a common leading stage count
        :param SINGLE_USE: load a single resident stage once and omit its release barrier

        :return: TMA load pipeline for warpgroup consumers
        """
        gl.static_assert(isinstance(mem, gl.tuple))
        gl.static_assert(len(mem) > 0)
        num_stages: gl.constexpr = mem[0].shape[0]
        for i in gl.static_range(len(mem)):
            gl.static_assert(isinstance(mem[i], gl.shared_memory_descriptor))
            gl.static_assert(mem[i].shape[0] == num_stages)

        # Resident tiles are loaded once and never need a release barrier.
        if SINGLE_USE:
            gl.static_assert(num_stages == 1)
            return PipelineTmaAsyncSM90(Channel.create(mem, RELEASE_COUNT=0))
        else:
            return PipelineTmaAsyncSM90(Channel.create(mem, NUM_STAGES=num_stages))

    @gluon.jit
    def get_tile(self, iteration=0):
        """
        Select tiles without issuing another barrier wait.

        :param iteration: logical iteration, ignored for a resident tile

        :return: tuple of SMEM tiles for the selected slot
        """
        if self.channel.release is None:
            return self.channel.get_tile()
        else:
            return self.channel.get_tile(iteration % self.channel.num_stages)

    @gluon.jit
    def producer_acquire(self, iteration=None):
        """
        Acquire the destination and arm its ready barrier for all TMA loads.

        :param iteration: logical iteration for a rotating slot, or None for a resident tile

        :return: tuple of destination tiles and their shared ready barrier
        """
        if self.channel.release is None:
            tiles, ready = self.get_tile(), self.channel.ready
        else:
            stage = PipelineStage.create(iteration, self.channel.num_stages)
            tiles, ready, _ = self.channel.producer_acquire(stage)
        mbarrier.expect(ready, _get_transaction_bytes(tiles))
        return tiles, ready

    @gluon.jit
    def consumer_wait(self, iteration=None):
        """
        Wait for all TMA loads targeting the selected slot.

        :param iteration: logical iteration for a rotating slot, or None for a resident tile

        :return: tuple of SMEM tiles ready for consumption
        """
        if self.channel.release is None:
            tiles = self.get_tile()
            mbarrier.wait(self.channel.ready, phase=0, deps=tiles)
            return tiles
        else:
            stage = PipelineStage.create(iteration, self.channel.num_stages)
            tiles, _ = self.channel.consumer_wait(stage)
            return tiles

    @gluon.jit
    def consumer_release(self, iteration):
        """
        Release a rotating slot after its last consumer has finished reading it.

        :param iteration: logical iteration that acquired the slot
        """
        gl.static_assert(self.channel.release is not None)
        mbarrier.arrive(self.channel.release.index(iteration % self.channel.num_stages))

    @gluon.jit
    def consumer_tail(self):
        """Synchronize consumers before reusing resident shared memory."""
        gl.static_assert(self.channel.release is None)
        gl.barrier()

    @gluon.jit
    def invalidate(self):
        """Invalidate the channel barriers after all users have finished."""
        self.channel.invalidate()


@gluon.aggregate
class PipelineAsyncWgmmaSM90:
    """
    Stage warp-written SMEM operands for WGMMA.

    :param channel: staged SMEM operands written by the producer warps
    """

    channel: Channel

    @staticmethod
    @gluon.jit
    def create(mem):
        """
        Group operands published together for WGMMA.

        :param mem: nonempty tuple of SMEM descriptors with a common leading stage count

        :return: pipeline for warp-written WGMMA operands
        """
        return PipelineAsyncWgmmaSM90(Channel.create_smem(mem))

    @gluon.jit
    def get_tile(self, iteration=0):
        """
        Select tiles without issuing another wait.

        :param iteration: logical iteration mapped to a slot modulo the stage count

        :return: tuple of SMEM tiles for this iteration
        """
        return self.channel.get_tile(iteration % self.channel.num_stages)

    @gluon.jit
    def producer_acquire(self, iteration=0):
        """
        Select the producer slot without waiting for prior readers.

        :param iteration: logical iteration mapped to a slot modulo the stage count

        :return: tuple of writable SMEM tiles
        """
        return self.get_tile(iteration)

    @gluon.jit
    def producer_commit(self):
        """Fence SMEM writes for the async proxy and synchronize before WGMMA."""
        fence_async_shared()
        gl.barrier()


@gluon.aggregate
class PipelineTmaStoreSM90:
    """
    Stage one TMA store per iteration in a ring of shared-memory tiles.

    :param channel: ring of SMEM source tiles for outgoing TMA stores
    """

    channel: Channel

    @staticmethod
    @gluon.jit
    def create(mem):
        """
        Create a store ring from the leading stage dimension.

        :param mem: one-element tuple containing a staged SMEM descriptor

        :return: pipeline issuing one TMA store per iteration
        """
        gl.static_assert(len(mem) == 1)
        return PipelineTmaStoreSM90(Channel.create_smem(mem))

    @gluon.jit
    def producer_acquire(self, iteration=0):
        """
        Wait for prior TMA reads before overwriting a reused slot.

        :param iteration: logical iteration mapped to a slot modulo the stage count

        :return: one-element tuple containing the writable SMEM tile
        """
        # Wait until the previous store has finished reading this slot.
        if iteration >= self.channel.num_stages:
            store_wait(self.channel.num_stages - 1)
            gl.barrier()
        return self.channel.get_tile(iteration % self.channel.num_stages)

    @gluon.jit
    def producer_commit(self, tile, desc, coords, ADD: gl.constexpr = False):
        """
        Fence the completed tile and issue its TMA store.

        :param tile: SMEM source tile filled by the producer
        :param desc: TMA descriptor for the destination tensor
        :param coords: starting coordinates in descriptor order
        :param ADD: atomically add to the destination instead of overwriting it
        """
        fence_async_shared()
        gl.barrier()
        async_store(tile, desc, coords, ADD=ADD)

    @gluon.jit
    def producer_tail(self, READ_ONLY: gl.constexpr = False, REUSE: gl.constexpr = False):
        """
        Drain all outstanding TMA store groups.

        :param READ_ONLY: wait for SMEM reads only if true, otherwise also wait for global writes
        :param REUSE: synchronize producer warps after the wait before reusing shared memory
        """
        store_wait(0, read_only=READ_ONLY)
        if REUSE:
            gl.barrier()


@gluon.aggregate
class PipelineTmaUmmaSM100:
    """
    Stage TMA loads for the MMA warp.

    :param channel: staged SMEM destinations and their ready and release barriers
    :param USE_TILE_EPOCH: use the nonempty tile count instead of the streaming iteration
    :param STRIDE: number of transfers per tick of the selected counter
    """

    channel: Channel
    USE_TILE_EPOCH: gl.constexpr
    STRIDE: gl.constexpr

    @staticmethod
    @gluon.jit
    def create(
        mem,
        USE_TILE_EPOCH: gl.constexpr = False,
        STRIDE: gl.constexpr = 1,
    ):
        """
        Set up TMA loads on the tile or streaming counter.

        :param mem: nonempty tuple of SMEM descriptors with a common leading stage count
        :param USE_TILE_EPOCH: use the nonempty tile count instead of the streaming iteration
        :param STRIDE: number of transfers per tick of the selected counter

        :return: pipeline with one ready and release barrier pair per stage
        """
        gl.static_assert(isinstance(mem, gl.tuple))
        gl.static_assert(len(mem) > 0)
        num_stages: gl.constexpr = mem[0].shape[0]
        for i in gl.static_range(len(mem)):
            gl.static_assert(isinstance(mem[i], gl.shared_memory_descriptor))
            gl.static_assert(mem[i].shape[0] == num_stages)

        channel = Channel.create(mem, NUM_STAGES=num_stages)
        return PipelineTmaUmmaSM100(channel, USE_TILE_EPOCH, STRIDE)

    @_core.builtin
    def get_smem_deps(self, _semantic=None):
        """
        Collect the SMEM allocations shared with other pipelines.

        :param _semantic: compiler context supplied by Gluon

        :return: tuple of SMEM descriptors including their stage dimensions
        """
        return self.channel.get_smem_deps(_semantic=_semantic)

    @gluon.jit
    def get_tile(self, STAGE: gl.constexpr = 0):
        """
        Select SMEM tiles for a physical stage without issuing a barrier wait.

        :param STAGE: physical slot along the leading stage dimension

        :return: tuple of SMEM tiles in the selected slot
        """
        return self.channel.get_tile(STAGE)

    @gluon.jit
    def get_stage(self, state: PipelineState, STAGE: gl.constexpr = None, OFFSET: gl.constexpr = 0):
        """
        Resolve a logical transfer to its slot and barrier phase.

        :param state: partition counters used to select the transfer
        :param STAGE: fixed slot, or None to rotate through the ring
        :param OFFSET: signed transfer offset applied after scaling by STRIDE

        :return: stage for the selected transfer
        """
        iteration = PipelineStage.get_transfer(state, self.USE_TILE_EPOCH, self.STRIDE, OFFSET)
        return PipelineStage.create(iteration, self.channel.num_stages, STAGE)

    @gluon.jit
    def producer_acquire(
        self, state: PipelineState, STAGE: gl.constexpr = None, OFFSET: gl.constexpr = 0
    ):
        """
        Acquire a load slot and arm its ready barrier for the combined byte count.

        :param state: partition counters used to select the transfer
        :param STAGE: fixed slot, or None to rotate through the ring
        :param OFFSET: signed transfer offset applied after scaling by STRIDE

        :return: tuple of destination tiles and the barrier to pass to each TMA load
        """
        tile, ready, deps = self.channel.producer_acquire(self.get_stage(state, STAGE, OFFSET))
        mbarrier.expect(ready, _get_transaction_bytes(deps))
        return tile, ready

    @gluon.jit
    def producer_wait_release(
        self, state: PipelineState, STAGE: gl.constexpr = None, OFFSET: gl.constexpr = 0
    ):
        """
        Wait for the last reader without starting a new TMA load.

        :param state: partition counters used to select the transfer
        :param STAGE: fixed slot, or None to rotate through the ring
        :param OFFSET: signed transfer offset applied after scaling by STRIDE
        """
        self.channel.producer_wait_release(self.get_stage(state, STAGE, OFFSET))

    @gluon.jit
    def consumer_wait(
        self,
        state: PipelineState,
        STAGE: gl.constexpr = None,
        NUM_CONSUMERS: gl.constexpr = 1,
        OFFSET: gl.constexpr = 0,
    ):
        """
        Wait for TMA completion and assign release to the last ordered MMA reader.

        :param state: partition counters used to select the transfer
        :param STAGE: fixed slot, or None to rotate through the ring
        :param NUM_CONSUMERS: number of ordered readers sharing the same SMEM tiles
        :param OFFSET: signed transfer offset applied after scaling by STRIDE

        :return: tiles and a release barrier, or a tuple with only the last release populated
        """
        gl.static_assert(NUM_CONSUMERS >= 1)
        stage = self.get_stage(state, STAGE, OFFSET)
        tile, release = self.channel.consumer_wait(stage)
        if NUM_CONSUMERS == 1:
            return tile, release
        else:
            return tile, (None,) * (NUM_CONSUMERS - 1) + (release,)

    @_core.builtin
    def consumer_release(self, release, _semantic=None):
        """
        Commit an explicit UMMA release when the MMA did not signal it directly.

        :param release: release barrier returned for the final reader
        :param _semantic: compiler context supplied by Gluon
        """
        tcgen05_commit(release, _semantic=_semantic)

    @gluon.jit
    def consumer_release_async(
        self, state: PipelineState, STAGE: gl.constexpr = None, OFFSET: gl.constexpr = 0
    ):
        """
        Signal release directly after the caller has finished reading the slot.

        :param state: partition counters used to select the transfer
        :param STAGE: fixed slot, or None to rotate through the ring
        :param OFFSET: signed transfer offset applied after scaling by STRIDE
        """
        stage = self.get_stage(state, STAGE, OFFSET)
        mbarrier.arrive(self.channel.release.index(stage.index))

    @gluon.jit
    def invalidate(self):
        """Invalidate the channel barriers after all users have finished."""
        self.channel.invalidate()


@gluon.aggregate
class PipelineTmaFoldUmmaSM100:
    """
    Stage TMA-loaded statistics and warp-folded operands for the MMA warp.

    :param raw: channel carrying TMA-loaded FP32 statistics to the fold warp
    :param folded: channel carrying BF16 components from the fold warp to UMMA
    :param sOnes: SMEM operand shared by the LSE and dPsum folds
    :param layout: register layout used to load statistics and form BF16 components
    :param INIT_ONES: initialize the shared ones operand on the first fold of this pipeline
    """

    raw: Channel
    folded: Channel
    sOnes: gl.shared_memory_descriptor
    layout: gl.constexpr
    INIT_ONES: gl.constexpr

    @staticmethod
    @gluon.jit
    def create(raw, folded, sOnes, INIT_ONES: gl.constexpr = False):
        """
        Connect a raw statistics ring and a folded operand ring of equal depth.

        :param raw: one-element tuple containing the staged FP32 statistics buffer
        :param folded: one-element tuple containing the staged BF16 operand buffer
        :param sOnes: single-stage SMEM allocation shared by both fold pipelines
        :param INIT_ONES: initialize the shared ones operand on the first fold of this pipeline

        :return: pipeline with independent raw and folded barriers
        """
        gl.static_assert(isinstance(raw, gl.tuple) and len(raw) == 1)
        gl.static_assert(isinstance(folded, gl.tuple) and len(folded) == 1)
        num_stages: gl.constexpr = raw[0].shape[0]
        gl.static_assert(folded[0].shape[0] == num_stages)
        gl.static_assert(sOnes.shape[0] == 1)
        raw_channel = Channel.create(raw, NUM_STAGES=num_stages)
        folded_channel = Channel.create(folded, NUM_STAGES=num_stages)
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 1], [1, 0])
        return PipelineTmaFoldUmmaSM100(
            raw_channel, folded_channel, sOnes.index(0), layout, INIT_ONES
        )

    @gluon.jit
    def producer_acquire(self, state: PipelineState):
        """
        Reserve a raw statistics slot and arm its TMA ready barrier.

        :param state: state whose iteration counts transfers across tile boundaries

        :return: tuple containing the statistics destination and its TMA ready barrier
        """
        stage = PipelineStage.create(state.iteration, self.raw.num_stages)
        tile, ready, deps = self.raw.producer_acquire(stage)
        mbarrier.expect(ready, _get_transaction_bytes(deps))
        return tile, ready

    @gluon.jit
    def fold_acquire(self, state: PipelineState):
        """
        Release raw statistics before waiting for the previous MMA reader.

        :param state: state whose iteration counts transfers across tile boundaries

        :return: FP32 values in registers, writable folded tile and its ready barrier
        """
        stage = PipelineStage.create(state.iteration, self.raw.num_stages)
        (stats,), release = self.raw.consumer_wait(stage)
        values = stats.load(gl.SliceLayout(0, self.layout))
        fence_async_shared()
        mbarrier.arrive(release)

        (tile,), ready, _ = self.folded.producer_acquire(stage)
        if self.INIT_ONES:
            # The first LSE fold publishes the shared operand for both MMAs.
            if state.iteration == 0:
                k = gl.arange(0, 16, layout=gl.SliceLayout(1, self.layout))[:, None]
                ones = gl.full(self.sOnes.shape, 1.0, self.sOnes.dtype, layout=self.layout)
                self.sOnes.store(ones * (k < 3).to(self.sOnes.dtype))
        return values, tile, ready

    @gluon.jit
    def fold_commit(self, tile, x, ready):
        """
        Encode FP32 statistics as three BF16 components and publish the tile.

        :param tile: folded SMEM destination returned by fold_acquire
        :param x: FP32 values to decompose into high, middle and low components
        :param ready: barrier to signal after fencing the SMEM writes
        """
        k = gl.arange(0, 16, layout=gl.SliceLayout(1, self.layout))[:, None]

        # Preserve the FP32 exponent range even when QKV are FP16.
        hi = x.to(gl.bfloat16)
        rem = x - hi.to(gl.float32)
        rem = gl.where(rem != rem, 0.0, rem)
        mid = rem.to(gl.bfloat16)
        lo = (rem - mid.to(gl.float32)).to(gl.bfloat16)
        tile.store(
            gl.where(
                k == 0,
                hi[None, :],
                gl.where(k == 1, mid[None, :], gl.where(k == 2, lo[None, :], 0.0)),
            ).to(gl.bfloat16)
        )
        fence_async_shared()
        mbarrier.arrive(ready)

    @gluon.jit
    def fold_tail(self, state: PipelineState):
        """
        Wait for the final MMA release of each occupied fold slot.

        :param state: state advanced past the last folded iteration
        """
        for offset in gl.static_range(self.folded.num_stages):
            if state.iteration > offset:
                stage = PipelineStage.create(state.iteration - 1 - offset, self.folded.num_stages)
                self.folded.producer_wait_release(stage)

    @gluon.jit
    def consumer_wait(self, state: PipelineState, OFFSET: gl.constexpr = 0):
        """
        Wait for the folded operands of the requested iteration.

        :param state: state whose iteration counts transfers across tile boundaries
        :param OFFSET: signed iteration offset for the folded statistics

        :return: pair of shared ones and folded statistics, and the MMA release barrier
        """
        stage = PipelineStage.create(state.iteration + OFFSET, self.folded.num_stages)
        (stats,), release = self.folded.consumer_wait(stage)
        return (self.sOnes, stats), release

    @gluon.jit
    def invalidate(self):
        """Invalidate both channels after the raw and folded transfers have drained."""
        self.folded.invalidate()
        self.raw.invalidate()


@gluon.aggregate
class PipelineUmmaAsyncSM100:
    """
    Publish UMMA accumulators with an optional release barrier for reuse.

    :param channel: TMEM accumulators and their completion and optional release barriers
    :param USE_TILE_EPOCH: use the nonempty tile count instead of the streaming iteration
    :param STRIDE: number of transfers per tick of the selected counter
    """

    channel: Channel
    USE_TILE_EPOCH: gl.constexpr
    STRIDE: gl.constexpr

    @staticmethod
    @gluon.jit
    def create(
        mem,
        HAS_RELEASE: gl.constexpr = False,
        USE_TILE_EPOCH: gl.constexpr = False,
        STRIDE: gl.constexpr = 1,
    ):
        """
        Set up UMMA completion tracking for individual stages or a single tuple.

        :param mem: TMEM descriptor or tuple of accumulators published together
        :param HAS_RELEASE: require consumers to release the accumulator before reuse
        :param USE_TILE_EPOCH: use the nonempty tile count instead of the streaming iteration
        :param STRIDE: number of transfers per tick of the selected counter

        :return: pipeline tracking completion of UMMA writes to TMEM
        """
        # A tuple is published as a whole, even when its accumulators have a stage axis.
        num_stages: gl.constexpr = (
            1 if gl.constexpr(isinstance(mem, gl.tuple)) or len(mem.shape) == 2 else mem.shape[0]
        )
        channel = Channel.create(
            mem,
            NUM_STAGES=num_stages,
            RELEASE_COUNT=1 if HAS_RELEASE else 0,
        )
        return PipelineUmmaAsyncSM100(channel, USE_TILE_EPOCH, STRIDE)

    @gluon.jit
    def get_tile(self, STAGE: gl.constexpr = 0):
        """
        Select the TMEM payload without waiting for UMMA.

        :param STAGE: physical slot for a staged descriptor, ignored for tuples and 2D tiles

        :return: selected accumulator or the entire tuple of accumulators
        """
        if gl.constexpr(isinstance(self.channel.mem, gl.tuple)) or len(self.channel.mem.shape) == 2:
            return self.channel.mem
        else:
            return self.channel.mem.index(STAGE)

    @gluon.jit
    def producer_acquire(self, state=None, STAGE: gl.constexpr = 0, OFFSET: gl.constexpr = 0):
        """
        Wait for the previous release before writing any alias of the accumulator.

        :param state: partition counters, required only when release tracking is enabled
        :param STAGE: physical accumulator slot and barrier index
        :param OFFSET: signed transfer offset applied after scaling by STRIDE

        :return: accumulator payload and ready barrier for a fused MMA commit
        """
        tile = self.get_tile(STAGE)
        if self.channel.release is not None:
            # Acquire before the first write to any alias of the accumulator.
            iteration = PipelineStage.get_transfer(state, self.USE_TILE_EPOCH, self.STRIDE, OFFSET)
            if iteration > 0:
                phase = (iteration - 1) & 1
                deps = tile if gl.constexpr(isinstance(tile, gl.tuple)) else (tile,)
                mbarrier.wait(self.channel.release.index(STAGE), phase=phase, deps=deps)
        return tile, self.channel.ready.index(STAGE)

    @gluon.jit
    def producer_commit(self, STAGE: gl.constexpr = 0):
        """
        Signal completion explicitly when the MMA does not commit the barrier.

        :param STAGE: physical accumulator slot and barrier index
        """
        tcgen05_commit(self.channel.ready.index(STAGE))

    @gluon.jit
    def consumer_wait(
        self, state: PipelineState, STAGE: gl.constexpr = 0, deps=(), OFFSET: gl.constexpr = 0
    ):
        """
        Wait for the selected UMMA result and its dependent storage.

        :param state: partition counters used to select the transfer
        :param STAGE: physical accumulator slot and barrier index
        :param deps: additional descriptors to keep live through the wait
        :param OFFSET: signed transfer offset applied after scaling by STRIDE

        :return: completed accumulator or tuple of accumulators
        """
        tile = self.get_tile(STAGE)
        tiles = tile if gl.constexpr(isinstance(tile, gl.tuple)) else (tile,)
        iteration = PipelineStage.get_transfer(state, self.USE_TILE_EPOCH, self.STRIDE, OFFSET)
        phase = iteration & 1
        mbarrier.wait(self.channel.ready.index(STAGE), phase=phase, deps=tiles + deps)
        return tile

    @gluon.jit
    def consumer_release(self, STAGE: gl.constexpr = 0):
        """
        Release a reusable accumulator after its final read.

        :param STAGE: physical accumulator slot and barrier index
        """
        mbarrier.arrive(self.channel.release.index(STAGE))

    @gluon.jit
    def invalidate(self):
        """Invalidate the channel barriers after all users have finished."""
        self.channel.invalidate()


@gluon.aggregate
class PipelineUmmaSoftmaxSM100:
    """
    Exchange MMA accumulators and softmax operands using one ready barrier per direction.

    :param acc: channel publishing S or dP from UMMA to compute
    :param operands: channel publishing P or dS from compute to UMMA
    :param STRIDE: number of accumulator transfers per streaming iteration
    """

    acc: Channel
    operands: Channel
    STRIDE: gl.constexpr

    @staticmethod
    @gluon.jit
    def create(acc, operands, STRIDE: gl.constexpr = 1):
        """
        Create a bidirectional exchange with separate ready barriers.

        :param acc: TMEM accumulator written by UMMA
        :param operands: tuple of TMEM and optional SMEM operands written by compute
        :param STRIDE: number of accumulator transfers per streaming iteration

        :return: exchange for S and P or for dP and dS
        """
        acc_channel = Channel.create(acc, RELEASE_COUNT=0)
        operand_channel = Channel.create(operands, RELEASE_COUNT=0)
        return PipelineUmmaSoftmaxSM100(acc_channel, operand_channel, STRIDE)

    @_core.builtin
    def get_smem_deps(self, _semantic=None):
        """
        Collect shared allocations from the operand channel.

        :param _semantic: compiler context supplied by Gluon

        :return: tuple of SMEM operands excluding TMEM aliases
        """
        return self.operands.get_smem_deps(_semantic=_semantic)

    @gluon.jit
    def get_operands(self, STAGE: gl.constexpr = 0):
        """
        Select operands without waiting for publication.

        :param STAGE: slot for staged operands, ignored for unbatched operands

        :return: operand tuple with the requested stage selected
        """
        # Staged SMEM operands can share a single TMEM accumulator.
        tiles = ()
        for i in gl.static_range(len(self.operands.mem)):
            tile = self.operands.mem[i]
            tiles += (tile.index(STAGE) if gl.constexpr(len(tile.shape) == 3) else tile,)
        return tiles

    @gluon.jit
    def producer_acquire(self):
        """
        Return the accumulator and completion barrier for a fused MMA commit.

        :return: TMEM accumulator and its ready barrier
        """
        return self.acc.mem, self.acc.ready

    @gluon.jit
    def consumer_wait_acc(self, state: PipelineState, OFFSET: gl.constexpr = 0):
        """
        Wait for the accumulator before compute reads or overwrites its storage.

        :param state: partition counters used to select the transfer
        :param OFFSET: signed transfer offset applied after scaling by STRIDE

        :return: TMEM accumulator published by UMMA
        """
        iteration = PipelineStage.get_transfer(state, STRIDE=self.STRIDE, OFFSET=OFFSET)
        phase = iteration & 1
        mbarrier.wait(self.acc.ready, phase=phase, deps=(self.acc.mem,))
        return self.acc.mem

    @gluon.jit
    def producer_commit_operands(self):
        """Notify the MMA warp that compute has finished writing the operands."""
        mbarrier.arrive(self.operands.ready)

    @gluon.jit
    def consumer_wait_operands(self, state: PipelineState, STAGE: gl.constexpr = 0):
        """
        Wait for the operand publication corresponding to this iteration.

        :param state: partition counters used to select the transfer
        :param STAGE: physical operand slot, independent of the barrier phase

        :return: operand tuple ready for UMMA
        """
        tiles = self.get_operands(STAGE)
        iteration = PipelineStage.get_transfer(state, STRIDE=self.STRIDE)
        phase = iteration & 1
        mbarrier.wait(self.operands.ready, phase=phase, deps=tiles)
        return tiles

    @gluon.jit
    def invalidate(self):
        """Invalidate both directions after the final exchange."""
        self.acc.invalidate()
        self.operands.invalidate()


@gluon.aggregate
class PipelineSoftmaxUmmaSM100:
    """
    Publish P in two parts, joining the first part with the O credit.

    :param channel: P tiles and the joint ready barrier for P96 and O credit
    :param p_last_ready: per-stage barrier for the remaining 32 columns of P
    :param sSkip: optional SMEM skip flag for each Q stage
    :param K_STEPS: ordered (offset, width) pairs along the reduction dimension of PV
    """

    channel: Channel
    p_last_ready: gl.shared_memory_descriptor
    sSkip: gl.shared_memory_descriptor | gl.constexpr
    K_STEPS: gl.tuple

    @staticmethod
    @gluon.jit
    def create(mem, IS_SPARSE: gl.constexpr):
        """
        Set up two publications per P tile for the PV MMA.

        :param mem: tuple of 128-column TMEM tiles, one per Q stage
        :param IS_SPARSE: allocate a skip flag for each Q stage

        :return: pipeline joining the first P publication with permission to update O
        """
        num_stages: gl.constexpr = len(mem)
        # Consume the upper 96 columns of P before waiting for the last 32.
        gl.static_assert(mem[0].shape[1] == 128)
        K_STEPS: gl.constexpr = ((64, 64), (32, 32), (0, 32))

        # P96 and O credit share a ready barrier. P32 is a second publication, not a release.
        channel = Channel.create(mem, NUM_STAGES=num_stages, READY_COUNT=2, RELEASE_COUNT=0)
        p_last_ready = mbarrier.allocate_mbarrier(batch=num_stages)
        if IS_SPARSE:
            sSkip_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
            sSkip = gl.allocate_shared_memory(gl.int32, [num_stages, 1], sSkip_layout)
        else:
            sSkip = None
        for q_stage in gl.static_range(num_stages):
            mbarrier.init(p_last_ready.index(q_stage), count=1)
        return PipelineSoftmaxUmmaSM100(channel, p_last_ready, sSkip, K_STEPS)

    @gluon.jit
    def get_tile(self, Q_STAGE: gl.constexpr):
        """
        Select a P tile without waiting for publication.

        :param Q_STAGE: Q stage owning the tile and its barriers

        :return: TMEM descriptor for the selected P tile
        """
        return self.channel.mem[Q_STAGE]

    @gluon.jit
    def producer_store(self, rP, Q_STAGE: gl.constexpr, FRAGMENT_IDX: gl.constexpr):
        """
        Store P from high to low columns and publish the first 96 when complete.

        :param rP: register fragment to cast to the P tile dtype
        :param Q_STAGE: Q stage owning the tile and its barriers
        :param FRAGMENT_IDX: zero-based column fragment index, issued in descending order

        :return: converted register fragment used by subsequent softmax arithmetic
        """
        tP = self.get_tile(Q_STAGE)
        rP = store_tmem(tP, rP, FRAGMENT_IDX=FRAGMENT_IDX)
        if gl.constexpr(FRAGMENT_IDX * rP.shape[1] == self.K_STEPS[-2][0]):
            self.producer_commit_first(Q_STAGE)
        return rP

    @gluon.jit
    def producer_store_skip(self, is_skip, Q_STAGE: gl.constexpr):
        """
        Store the sparse decision before publishing the first part of P.

        :param is_skip: whether the MMA warp should skip PV for this iteration
        :param Q_STAGE: Q stage owning the tile and its barriers
        """
        skip_layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
        self.sSkip.index(Q_STAGE).store(gl.full([1], is_skip, gl.int32, skip_layout))

    @gluon.jit
    def release_o(self, Q_STAGE: gl.constexpr):
        """
        Grant the MMA warp permission to update O for the next PV.

        :param Q_STAGE: Q stage owning the tile and its barriers
        """
        mbarrier.arrive(self.channel.ready.index(Q_STAGE), count=1)

    @gluon.jit
    def producer_commit_first(self, Q_STAGE: gl.constexpr):
        """
        Publish the first P fragments or the sparse skip decision.

        :param Q_STAGE: Q stage owning the tile and its barriers
        """
        mbarrier.arrive(self.channel.ready.index(Q_STAGE), count=1)

    @gluon.jit
    def producer_commit_last(self, Q_STAGE: gl.constexpr):
        """
        Signal the final P32 phase, including iterations that skip PV.

        :param Q_STAGE: Q stage owning the tile and its barriers
        """
        mbarrier.arrive(self.p_last_ready.index(Q_STAGE), count=1)

    @gluon.jit
    def consumer_wait_first(self, state: PipelineState, Q_STAGE: gl.constexpr, tO):
        """
        Wait for both P96 and permission to update O.

        :param state: state whose iteration counts transfers across tile boundaries
        :param Q_STAGE: Q stage owning the tile and its barriers
        :param tO: optional O accumulator to keep live through the wait

        :return: P tile and skip decision; the final 32 columns require a separate wait
        """
        tP = self.get_tile(Q_STAGE)
        sSkip = self.sSkip.index(Q_STAGE) if self.sSkip is not None else None
        deps = ()
        for i in gl.static_range(len(self.K_STEPS) - 1):
            deps += (tP.slice(self.K_STEPS[i][0], self.K_STEPS[i][1]),)
        if tO is not None:
            deps += (tO,)
        if sSkip is not None:
            deps += (sSkip,)
        phase = state.iteration & 1
        mbarrier.wait(self.channel.ready.index(Q_STAGE), phase=phase, deps=deps)
        if sSkip is not None:
            skip_layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
            is_skip = gl.max(sSkip.load(skip_layout), 0) != 0
        else:
            is_skip: gl.constexpr = False
        return tP, is_skip

    @gluon.jit
    def consumer_wait_last(self, state: PipelineState, Q_STAGE: gl.constexpr):
        """
        Wait for columns 0 through 31 before issuing the last PV step.

        :param state: state whose iteration counts transfers across tile boundaries
        :param Q_STAGE: Q stage owning the tile and its barriers
        """
        tP = self.get_tile(Q_STAGE)
        tail: gl.constexpr = self.K_STEPS[-1]
        phase = state.iteration & 1
        mbarrier.wait(
            self.p_last_ready.index(Q_STAGE), phase=phase, deps=[tP.slice(tail[0], tail[1])]
        )

    @gluon.jit
    def invalidate(self):
        """Invalidate both publication barriers and keep the skip buffer live through teardown."""
        self.channel.invalidate()
        for q_stage in gl.static_range(self.channel.num_stages):
            mbarrier.invalidate(self.p_last_ready.index(q_stage))
        if self.sSkip is not None:
            self.sSkip._keep_alive()


# TODO: use native warp-pair named barriers for stats publication once supported upstream
# https://github.com/triton-lang/triton/issues/13248
@gluon.aggregate
class PipelineSoftmaxCorrectionSM100:
    """
    Share final row statistics with correction once per active tile and Q stage.

    :param channel: row statistics and their per-stage ready and release barriers
    """

    channel: Channel

    @staticmethod
    @gluon.jit
    def create(sRowSum, sRowMax):
        """
        Group row sums and maxima under the same publication barrier.

        :param sRowSum: SMEM row sums indexed by Q stage
        :param sRowMax: SMEM row maxima with the same stage count

        :return: statistics pipeline shared by compute and correction
        """
        gl.static_assert(sRowSum.shape[0] == sRowMax.shape[0])
        channel = Channel.create((sRowSum, sRowMax), NUM_STAGES=sRowSum.shape[0])
        return PipelineSoftmaxCorrectionSM100(channel)

    @gluon.jit
    def producer_acquire(self, state: PipelineState, Q_STAGE: gl.constexpr):
        """
        Wait for correction to release the previous tile's statistics.

        :param state: state whose tile_epoch counts nonempty work tiles
        :param Q_STAGE: Q stage owning the tile and its barriers

        :return: writable row sum and row max tiles
        """
        stats, deps = self.channel.get_smem_tile(Q_STAGE)
        # Phase 1 is already complete on the first tile.
        phase = (state.tile_epoch - 1) & 1
        mbarrier.wait(self.channel.release.index(Q_STAGE), phase=phase, deps=deps)
        return stats

    @gluon.jit
    def producer_commit(self, Q_STAGE: gl.constexpr):
        """
        Publish both statistics after compute has written them.

        :param Q_STAGE: Q stage owning the tile and its barriers
        """
        mbarrier.arrive(self.channel.ready.index(Q_STAGE), count=1)

    @gluon.jit
    def consumer_wait(self, state: PipelineState, Q_STAGE: gl.constexpr):
        """
        Wait for the final statistics of the current work tile.

        :param state: state whose tile_epoch counts nonempty work tiles
        :param Q_STAGE: Q stage owning the tile and its barriers

        :return: row sum and row max tiles ready for correction
        """
        stats, deps = self.channel.get_smem_tile(Q_STAGE)
        mbarrier.wait(self.channel.ready.index(Q_STAGE), phase=state.tile_epoch & 1, deps=deps)
        return stats

    @gluon.jit
    def consumer_release(self, Q_STAGE: gl.constexpr):
        """
        Release both statistics after correction has read them.

        :param Q_STAGE: Q stage owning the tile and its barriers
        """
        mbarrier.arrive(self.channel.release.index(Q_STAGE), count=1)

    @gluon.jit
    def invalidate(self):
        """Invalidate the channel barriers after all users have finished."""
        self.channel.invalidate()


@gluon.aggregate
class PipelineTmaZeroSM100:
    """
    Borrow the first load tile for consecutive zero stores from the load warp.

    :param load_pipeline: tile-epoch load pipeline lending its first SMEM tile
    :param pending: whether a sequence of zero stores still needs to be drained
    :param READ_ONLY: wait for SMEM reads only if true, otherwise also wait for global writes
    """

    load_pipeline: PipelineTmaUmmaSM100
    pending: gl.tensor
    READ_ONLY: gl.constexpr

    @staticmethod
    @gluon.jit
    def create(load_pipeline: PipelineTmaUmmaSM100, READ_ONLY: gl.constexpr = True):
        """
        Borrow a resident load slot without advancing its epoch for empty work.

        :param load_pipeline: load pipeline indexed by tile epoch with unit stride
        :param READ_ONLY: wait for SMEM reads only if true, otherwise also wait for global writes

        :return: zero-store pipeline with no pending transfers
        """
        gl.static_assert(load_pipeline.USE_TILE_EPOCH and load_pipeline.STRIDE == 1)
        return PipelineTmaZeroSM100(load_pipeline, gl.to_tensor(False), READ_ONLY)

    @gluon.jit
    def get_tile(self):
        """
        Select the first payload of load stage zero.

        :return: borrowed SMEM tile used as the source of zero stores
        """
        return self.load_pipeline.get_tile(0)[0]

    @gluon.must_use_result
    @gluon.jit
    def producer_acquire(self, state: PipelineState):
        """
        Clear the borrowed tile once and reuse it across consecutive empty tiles.

        :param state: state whose tile_epoch counts nonempty work tiles

        :return: updated pipeline with pending set; retain it for the next acquire or drain
        """
        tile = self.get_tile()
        if self.pending:
            # Consecutive empty tiles share the same read-only source.
            store_wait(4, read_only=self.READ_ONLY, deps=[tile])
        else:
            # Empty tiles do not advance the load pipeline's barrier phase.
            if state.tile_epoch > 0:
                self.load_pipeline.producer_wait_release(state, 0, OFFSET=-1)
            zero_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [1, 1], [1, 0])
            tile.store(gl.zeros(tile.shape, tile.dtype, layout=zero_layout))
            fence_async_shared()
            gl.barrier()
        return PipelineTmaZeroSM100(self.load_pipeline, gl.to_tensor(True), self.READ_ONLY)

    @gluon.jit
    def producer_commit(self, desc, coords):
        """
        Issue a TMA store from the borrowed zero tile.

        :param desc: TMA descriptor for the destination tensor
        :param coords: starting coordinates in descriptor order
        """
        async_store(self.get_tile(), desc, coords)

    @gluon.must_use_result
    @gluon.jit
    def producer_drain(self):
        """
        Drain outstanding zero stores before the next nonempty load.

        :return: updated pipeline with pending cleared
        """
        if self.pending:
            self.producer_tail()
        return PipelineTmaZeroSM100(self.load_pipeline, gl.to_tensor(False), self.READ_ONLY)

    @gluon.jit
    def producer_tail(self):
        """Wait for outstanding zero stores according to the READ_ONLY policy."""
        store_wait(0, read_only=self.READ_ONLY, deps=[self.get_tile()])


@gluon.aggregate
class PipelineTmaStoreSM100:
    """
    Stage fragmented TMA stores issued by the partition that fills SMEM.

    :param channel: staged SMEM buffers used as sources for fragmented stores
    :param SYNC_THREADS: synchronize producers between the SMEM fence and the TMA store
    """

    channel: Channel
    SYNC_THREADS: gl.constexpr

    @staticmethod
    @gluon.jit
    def create(mem, SYNC_THREADS: gl.constexpr = False):
        """
        Create a store pipeline for fragments written and issued by the same partition.

        :param mem: nonempty tuple of SMEM descriptors with a common leading stage count
        :param SYNC_THREADS: synchronize producers between the SMEM fence and the TMA store

        :return: pipeline for rotating or fixed SMEM store slots
        """
        return PipelineTmaStoreSM100(Channel.create_smem(mem), SYNC_THREADS)

    @gluon.jit
    def producer_acquire(
        self, FRAGMENT_IDX: gl.constexpr, STAGE: gl.constexpr = None, TILE_IDX: gl.constexpr = 0
    ):
        """
        Wait for prior TMA reads before reusing a fragment buffer.

        :param FRAGMENT_IDX: zero-based fragment number within the output tile
        :param STAGE: fixed slot drained between tiles, or None to rotate by fragment index
        :param TILE_IDX: index of the source buffer in the channel payload

        :return: writable SMEM tile for this fragment
        """
        if STAGE is None:
            # The ring can still hold stores from the previous work tile.
            tile = self.channel.get_tile(FRAGMENT_IDX % self.channel.num_stages)[TILE_IDX]
            store_wait(self.channel.num_stages - 1, deps=[tile])
        else:
            # A fixed stage is drained before release. Only later fragments reuse it.
            tile = self.channel.get_tile(STAGE)[TILE_IDX]
            if FRAGMENT_IDX > 0:
                store_wait(0, deps=[tile])
        return tile

    @gluon.jit
    def producer_commit(
        self, tile, desc, coords, FRAGMENT_IDX: gl.constexpr, ADD: gl.constexpr = False
    ):
        """
        Fence the fragment and issue its TMA store.

        :param tile: SMEM source tile filled by the producer
        :param desc: TMA descriptor for the destination tensor
        :param coords: starting coordinates of fragment zero in descriptor order
        :param FRAGMENT_IDX: offset along the last dimension in units of desc.block_shape[-1]
        :param ADD: atomically add to the destination instead of overwriting it
        """
        fence_async_shared()
        if self.SYNC_THREADS:
            gl.barrier()
        async_store(tile, desc, coords, FRAGMENT_IDX=FRAGMENT_IDX, ADD=ADD)

    @gluon.jit
    def producer_tail(self, STAGE: gl.constexpr = None):
        """
        Wait for all issued stores to finish their global writes.

        :param STAGE: slot to keep live through the wait, or None for all SMEM allocations
        """
        if STAGE is None:
            deps = self.channel.get_smem_deps()
        else:
            deps = self.channel.get_tile(STAGE)
        store_wait(0, read_only=False, deps=deps)


@gluon.aggregate
class PipelineAsyncTmaSM100:
    """
    Stage warp-written SMEM tiles for a dedicated TMA store warp.

    :param channel: SMEM output stages shared by producer threads and the TMA store warp
    """

    channel: Channel

    @staticmethod
    @gluon.jit
    def create(mem):
        """
        Allocate ready and release barriers for each output stage.

        :param mem: one-element tuple containing the staged SMEM output descriptor

        :return: pipeline connecting the writers to the dedicated store warp
        """
        gl.static_assert(isinstance(mem, gl.tuple))
        gl.static_assert(len(mem) == 1)
        gl.static_assert(isinstance(mem[0], gl.shared_memory_descriptor))
        return PipelineAsyncTmaSM100(Channel.create(mem, NUM_STAGES=mem[0].shape[0]))

    @gluon.jit
    def producer_acquire(self, state: PipelineState, STAGE: gl.constexpr):
        """
        Acquire an output stage after TMA has finished reading its previous contents.

        :param state: state whose tile_epoch counts nonempty work tiles
        :param STAGE: physical output slot within the work tile

        :return: one-element tuple of writable tiles and the corresponding ready barrier
        """
        stage = PipelineStage.create(state.tile_epoch, self.channel.num_stages, STAGE)
        tiles, ready, _ = self.channel.producer_acquire(stage)
        return tiles, ready

    @gluon.jit
    def producer_commit(self, ready):
        """
        Fence SMEM writes and notify the TMA store warp.

        :param ready: ready barrier returned by producer_acquire
        """
        fence_async_shared()
        mbarrier.arrive(ready)

    @gluon.jit
    def consumer_store(self, state: PipelineState, STAGE: gl.constexpr, desc, coords):
        """
        Wait for the output, issue the store and release the slot after TMA reads it.

        :param state: state whose tile_epoch counts nonempty work tiles
        :param STAGE: physical output slot within the work tile
        :param desc: TMA descriptor for the destination tensor
        :param coords: starting coordinates in descriptor order
        """
        stage = PipelineStage.create(state.tile_epoch, self.channel.num_stages, STAGE)
        (tile,), release = self.channel.consumer_wait(stage)
        async_store(tile, desc, coords)

        # Release the slot once TMA has finished reading it.
        store_wait(0, deps=[tile])
        mbarrier.arrive(release)

    @gluon.jit
    def invalidate(self):
        """Invalidate the channel barriers after all users have finished."""
        self.channel.invalidate()
