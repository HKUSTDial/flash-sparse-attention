# Copyright (c) 2026, Jingze Shi.
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import _core
from triton.experimental.gluon.language.nvidia.ampere import async_copy


@gluon.aggregate
class Channel:
    """
    Group SMEM tiles that advance together under external synchronization.

    :param mem: tuple of SMEM descriptors with a common leading stage dimension
    :param num_stages: number of physical slots in each descriptor
    """

    mem: gl.tuple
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
        return Channel(mem, num_stages)

    @_core.builtin
    def get_tile(self, index=0, _semantic=None):
        """
        Select a physical slot without waiting for the producer.

        :param index: zero-based index along the leading stage dimension
        :param _semantic: compiler context supplied by Gluon

        :return: tuple of SMEM descriptors for the selected slot
        """
        return gl.tuple(mem.index(index, _semantic=_semantic) for mem in self.mem)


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
