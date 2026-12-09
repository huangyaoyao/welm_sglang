"""Fixed-bucket WeLM decode and draft execution on the SGLang MK backend."""

import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import cache
from hashlib import sha256
from importlib.util import find_spec

from sglang.srt.model_executor.runner_backend.base_cuda_graph_backend import (
    BaseCudaGraphBackend,
)

_capturing = ContextVar("sglang_welm_native_capture", default=False)
_branch_activations = ContextVar("welm_decode_branch_activations", default=None)


def keep_branch_activations(*values):
    """Reserve these tensors until fixed capture has bound the decode graph."""
    activations = _branch_activations.get()
    if activations is not None:
        activations.extend(values)


@contextmanager
def _bind_branch_activations():
    token = _branch_activations.set([])
    try:
        yield
    finally:
        _branch_activations.reset(token)


@contextmanager
def welm_native_capture_scope():
    token = _capturing.set(True)
    try:
        yield
    finally:
        _capturing.reset(token)


def welm_native_capture_active() -> bool:
    return _capturing.get()


def welm_native_decode_capture_active(forward_batch) -> bool:
    # Ordinary decode is captured on a single stream.
    return (
        welm_native_capture_active()
        and forward_batch is not None
        and forward_batch.spec_info is None
        and forward_batch.forward_mode.is_decode_or_idle()
    )


def welm_ll_weights_only_used_by_combine(experts) -> bool:
    """The default Ascend LL strategy dispatches by ID and combines per source row."""
    from sglang.srt.layers.moe.token_dispatcher.deepep import (
        DeepEPBuffer,
        DeepEPDispatcher,
        _use_zbal,
    )

    runner = getattr(experts.quant_method, "runner", None)
    if (
        _use_zbal
        or runner is None
        or not runner.runner_backend.is_ascend()
        or runner.fused_func is not None
        or runner.lora_enabled
        or experts._forward_pre_hooks
        or experts._forward_hooks
    ):
        return False
    dispatcher = experts.dispatcher
    inners = getattr(dispatcher, "_inners", ())
    if len(inners) != 1 or not isinstance(inners[0], DeepEPDispatcher):
        return False
    inner = inners[0]
    # Registered hooks can inspect route weights before the transport mask.
    if any(
        d._original_dispatch_func or d._original_combine_func
        for d in (dispatcher, inner)
    ):
        return False
    if inner._deepep_dispatch_hooks and inner._deepep_dispatch_hooks.hook_dict:
        return False
    strategy = getattr(DeepEPBuffer._state().buffer, "low_latency_strategy", None)
    return strategy is not None and strategy.get_name() == "default"


@cache
def get_welm_triton_native():
    """Return the public MK binder when Triton supports the MK child ABI."""
    from sglang.srt.utils import is_npu

    if not is_npu() or find_spec("megakernel") is None:
        return None
    from triton.backends.ascend.compiler import NPUOptions

    if "mk_kernel" not in NPUOptions.__dataclass_fields__:
        return None
    from megakernel.triton import native

    return native


def use_welm_native_triton() -> bool:
    """Use MK Triton only in this backend's forward and with a compatible compiler."""
    return welm_native_capture_active() and get_welm_triton_native() is not None


class WelmTritonKernel:
    """Select a declared MK binding or the original JIT at kernel[grid]."""

    def __init__(self, jit, binding, *, mk_global=None):
        self.jit = jit
        self.mk = binding(jit if mk_global is None else mk_global)

    def __getitem__(self, grid):
        kernel = self.mk if use_welm_native_triton() else self.jit
        return kernel[grid]

    def __getattr__(self, name):
        return getattr(self.jit, name)


class WelmMegakernelNativeBackend(BaseCudaGraphBackend):
    def __init__(self, runner):
        model_runner = runner.model_runner
        architectures = model_runner.model_config.hf_config.architectures or ()
        if not {"WeLMV4MoeForCausalLM", "WeLMV4MoeForCausalLMNextN"}.intersection(
            architectures
        ):
            raise ValueError("megakernel-native requires a WeLMV4 target or draft")

        from megakernel._failure import quarantine, retain_if_failed
        from megakernel._launch_capture import _library
        from megakernel._runtime import _HOME

        _library()
        self.device = runner.device_module
        self.tp_group = model_runner.tp_group
        self._retain_if_failed = retain_if_failed
        self._quarantine = quarantine
        self.directory = _HOME / "sglang_native_compile" / str(os.getpid()) / type(runner).__name__
        self._plans = {}
        self._schedules = {}

    def capture_session(self, stream):
        # The runner establishes its device stream before calling the backend.
        return nullcontext()

    def replay_session(self):
        return nullcontext()

    def _check_worker(self):
        if self._retain_if_failed(self):
            raise RuntimeError(
                "MK quarantined a failed device submission. Please restart the worker."
            )

    def capture_one(
        self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        from megakernel._fixed import capture_fixed, prepare_static
        from megakernel.triton import prepare_bindings
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from .welm_flash_metadata import DecodeFlashSchedules

        self._check_worker()
        self._release_bucket(shape_key)
        schedules = None
        key = sha256(repr(shape_key).encode()).hexdigest()[:16]
        directory = self.directory / key
        directory.mkdir(exist_ok=True, parents=True)
        try:
            with welm_native_capture_scope():
                for _ in range(2):
                    self.device.synchronize()
                    self.tp_group.barrier()
                    forward_fn()
                    if post_warmup_hook is not None:
                        post_warmup_hook()

                self.device.synchronize()
                self.tp_group.barrier()
                if capture_inputs is not None and capture_inputs.forward_mode.is_decode_or_idle():
                    attention = get_attn_backend()
                    metadata = getattr(attention, "forward_metadata", None)
                    if (getattr(attention, "use_welm_flash_attn", False)
                            and getattr(metadata, "welm_decode_metadata_in_graph", False)):
                        try:
                            schedules = DecodeFlashSchedules.capture(metadata, capture_inputs.seq_lens)
                        except BaseException as exc:
                            self._quarantine(self, exc)
                            raise
                        available = schedules is not None
                        if getattr(self.tp_group, "world_size", 1) > 1:
                            import torch
                            vote = torch.tensor(int(available), dtype=torch.int32, device="cpu")
                            torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN,
                                                         group=self.tp_group.cpu_group)
                            available = bool(vote.item())
                        if not available:
                            self.device.synchronize()
                            metadata.welm_flash_schedules_bound = False
                            metadata.welm_flash_schedules.clear()
                            return
                        try:
                            schedules.replay()
                            self.device.synchronize()
                        except BaseException:
                            self._quarantine(self, schedules)
                            raise
                with prepare_bindings():
                    prepare_static(forward_fn, directory)
                if post_warmup_hook is not None:
                    post_warmup_hook()
                self.device.synchronize()
                self.tp_group.barrier()
                if welm_native_decode_capture_active(capture_inputs):
                    from megakernel.native.welm import FIXED_ACCESS_BUILDERS, FIXED_TENSOR_ABIS, FIXED_TILE_PLAN_BUILDERS

                    options = {}
                    if os.getenv("SGLANG_WELM_MOE_SCHEDULE_EDGES") == "1":
                        from .welm_schedule_edges import moe_schedule_edges

                        options["schedule_edges"] = moe_schedule_edges
                    with _bind_branch_activations():
                        plan = capture_fixed(
                            forward_fn, directory, prepared=True, tensor_abis=FIXED_TENSOR_ABIS,
                            tile_plan_builders=FIXED_TILE_PLAN_BUILDERS, preserve_sdk_order=False,
                            access_builders=FIXED_ACCESS_BUILDERS, **options,
                        )
                else:
                    plan = capture_fixed(forward_fn, directory, prepared=True)
        except BaseException:
            self._retain_if_failed(self, forward_fn, capture_inputs, schedules)
            raise

        self._plans[shape_key] = (plan, capture_inputs)
        if schedules is not None:
            self._schedules[shape_key] = schedules

    def _release_bucket(self, shape_key):
        previous = self._plans.get(shape_key)
        if previous is not None:
            self.device.synchronize()
            previous[0].reset()
            del self._plans[shape_key]
            schedules = self._schedules.pop(shape_key, None)
            if schedules is not None:
                schedules.unbind()

    def can_run(self, forward_batch, shape_key):
        self._check_worker()
        return shape_key in self._plans

    def replay(self, shape_key, static_forward_batch, **kwargs):
        self._check_worker()
        schedules = self._schedules.get(shape_key)
        if schedules is not None:
            try:
                schedules.replay()
            except BaseException:
                self._quarantine(self)
                raise
        return self._plans[shape_key][0].replay()

    def replay_with_input_update(
        self, shape_key, seq_lens, attr_name=None, attr_type=None, cpu_update_input=None
    ):
        import torch

        self._check_worker()
        if cpu_update_input is None:
            if isinstance(attr_type, torch.Tensor):
                seq_lens = torch.as_tensor(seq_lens, dtype=torch.int32, device="cpu")
            cpu_update_input = [{attr_name: seq_lens}]
        plan, _ = self._plans[shape_key]
        plan.update(cpu_update_input=cpu_update_input)
        return self.replay(shape_key, None)

    def cleanup(self):
        if self._retain_if_failed(self):
            return
        for shape_key in tuple(self._plans):
            self._release_bucket(shape_key)
