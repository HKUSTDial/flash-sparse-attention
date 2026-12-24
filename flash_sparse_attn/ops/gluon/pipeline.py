# Copyright (c) 2026, Jingze Shi.
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import _core
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier

from flash_sparse_attn.ops.gluon.hopper_helpers import async_store, store_wait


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
    def create(iteration, NUM_STAGES: gl.constexpr):
        """
        Map a logical iteration to a rotating slot and its barrier phase.

        :param iteration: logical transfer number
        :param NUM_STAGES: number of slots in the ring

        :return: slot index, current phase and whether this slot has been used before
        """
        return PipelineStage(
            iteration % NUM_STAGES,
            (iteration // NUM_STAGES) & 1,
            iteration >= NUM_STAGES,
        )


@gluon.aggregate
class Channel:
    """
    Own the payload and optional ready/release barriers, not the transfer protocol.

    :param mem: tuple of SMEM descriptors
    :param ready: barrier signaling that a payload is ready, or None for external synchronization
    :param release: barrier signaling that storage can be reused, or None if not needed
    :param num_stages: stage count, or None for an unbatched barrier
    """

    mem: gl.tuple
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

        :param mem: tuple of SMEM descriptors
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
    def get_tile(self, index=0, _semantic=None):
        """
        Select a physical slot without waiting for the producer.

        :param index: zero-based index along the leading stage dimension
        :param _semantic: compiler context supplied by Gluon

        :return: tuple of SMEM descriptors for the selected slot
        """
        return gl.tuple(mem.index(index, _semantic=_semantic) for mem in self.mem)

    @gluon.jit
    def producer_acquire(self, stage: PipelineStage):
        """
        Wait for the previous release only when reusing a slot.

        :param stage: slot and phase of the incoming transfer

        :return: selected payload and ready barrier
        """
        tile = self.get_tile(stage.index)
        if stage.reuse:
            mbarrier.wait(self.release.index(stage.index), phase=stage.phase ^ 1, deps=tile)
        return tile, self.ready.index(stage.index)

    @gluon.jit
    def consumer_wait(self, stage: PipelineStage):
        """
        Wait until the producer has published the selected payload.

        :param stage: slot and phase of the transfer to consume

        :return: selected payload and the barrier to signal after its last use
        """
        tile = self.get_tile(stage.index)
        mbarrier.wait(self.ready.index(stage.index), phase=stage.phase, deps=tile)
        return tile, self.release.index(stage.index)

    @gluon.jit
    def invalidate(self):
        """Keep SMEM alive through the final use and invalidate all allocated barriers."""
        for i in gl.static_range(len(self.mem)):
            self.mem[i]._keep_alive()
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
            tiles, ready = self.channel.producer_acquire(stage)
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
    def producer_tail(self, READ_ONLY: gl.constexpr = False):
        """
        Drain all outstanding TMA store groups.

        :param READ_ONLY: wait for SMEM reads only if true, otherwise also wait for global writes
        """
        store_wait(0, read_only=READ_ONLY)
