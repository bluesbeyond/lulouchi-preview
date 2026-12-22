"""First-order activation replay on one replica, shared by both ends of the pool."""
import random

import torch
from torch import nn
from torch.autograd.function import once_differentiable

if __package__:
    from .batch_tree import TensorTree, require_independent_forward, vector_jacobian
else:
    from batch_tree import TensorTree, require_independent_forward, vector_jacobian


def validate_replay(module):
    """Run before any rank is dispatched, even for a single-row tail."""
    require_independent_forward(module)
    hooks = nn.modules.module
    if any(getattr(hooks, key, None) for key in (
            "_global_forward_hooks", "_global_forward_pre_hooks",
            "_global_backward_hooks", "_global_backward_pre_hooks")):
        raise ValueError("Gradient replay cannot repeat global module hooks")
    for name, layer in module.named_modules():
        label = name or "<root>"
        if isinstance(layer, (nn.Embedding, nn.EmbeddingBag)) and layer.max_norm is not None:
            raise ValueError(f"Gradient replay cannot renormalize embedding weights at {label}")
        if layer.training and (
                isinstance(layer, nn.RReLU)
                or isinstance(layer, nn.RNNBase) and layer.dropout
                or isinstance(layer, nn.modules.instancenorm._InstanceNorm) and layer.track_running_stats):
            raise ValueError(f"Gradient replay requires deterministic, stateless layers at {label}")
        if (layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks
                or layer._backward_pre_hooks):
            raise ValueError(f"Gradient replay cannot repeat module hooks at {label}")


def _identity(module):
    return (tuple((id(m), m.training) for m in module.modules()),
            tuple((name, id(t), t._version, t.requires_grad) for collection in
                  (module.named_parameters(), module.named_buffers()) for name, t in collection))


def _leaves(tensors):
    return [t.detach().requires_grad_(t.requires_grad) for t in tensors]


def _representation(tensor):
    # A narrow feature view must not pin all intermediate channels until backward.
    value = tensor.detach()
    if value.untyped_storage().nbytes() > value.numel() * value.element_size():
        return value.clone(memory_format=torch.preserve_format)
    return value


class RankReplay:
    """One immutable rank assignment. No remote calls or optimizer operations here."""

    def __init__(self, module, params, buffers, precision):
        validate_replay(module)
        self.module = module
        self.params = params
        self.buffers = {k: v.detach().clone() for k, v in buffers.items()}
        self.precision = precision
        self.identity = _identity(module)
        self.completed = []

    def run(self, call, inputs, params):
        if self.identity != _identity(self.module):
            raise RuntimeError("Gradient replay model state or training mode changed")
        args, kwargs = call.rebuild(inputs)
        state = dict(zip(self.params, params, strict=True))
        state.update(self.buffers)
        original = state.copy()
        tensors = [*inputs, *state.values()]
        versions = [t._version for t in tensors]
        cpu, python = torch.random.get_rng_state(), random.getstate()
        mps = torch.mps.get_rng_state() if any(t.device.type == "mps" for t in tensors) else None
        # Capture and recomputation see identical grad and autocast settings.
        with torch.enable_grad(), torch.autocast("mps", dtype=torch.bfloat16,
                                                enabled=self.precision == "bf16", cache_enabled=False):
            result = TensorTree(torch.func.functional_call(self.module, state, args, kwargs, strict=True))
        if (any(t._version != version for t, version in zip(tensors, versions))
                or any(state.get(k) is not v for k, v in original.items())):
            raise RuntimeError("Gradient replay forbids changes to inputs, parameters or buffers")
        if (not torch.equal(cpu, torch.random.get_rng_state()) or python != random.getstate()
                or mps is not None and not torch.equal(mps, torch.mps.get_rng_state())):
            raise RuntimeError("Gradient replay detected a random forward")
        return result

    def __call__(self, *args, **kwargs):
        call = TensorTree((args, kwargs))
        inputs, call.tensors = call.tensors, []
        # Detect detached heads using a temporary graph for just this block.
        # Only detached representations and the inputs survive this call.
        params = list(self.params.values())
        result = self.run(call, _leaves(inputs), _leaves(params))
        active = tuple(t.requires_grad for t in result.tensors)
        outputs = tuple(_representation(t) for t in result.tensors)
        result.tensors = []
        index = len(self.completed)
        self.completed.append(0)
        if any(active):
            outputs = _ReplayBlock.apply(self, index, call, result, active, outputs, *inputs, *params)
        return result.rebuild(outputs)


class _ReplayBlock(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rank, index, call, result, active, outputs, *sources):
        ctx.rank, ctx.index = rank, index
        ctx.call, ctx.result, ctx.active = call, result, active
        ctx.count = len(sources)
        ctx.save_for_backward(*sources, *outputs)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(*(y for y, flag in zip(outputs, active) if not flag))
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, *seeds):
        rank = ctx.rank
        if rank.completed[ctx.index]:
            raise RuntimeError("Only one backward is supported for each replayed block")
        validate_replay(rank.module)
        saved = ctx.saved_tensors
        sources, expected = _leaves(saved[:ctx.count]), saved[ctx.count:]
        n = len(sources) - len(rank.params)
        actual = rank.run(ctx.call, sources[:n], sources[n:])
        if (actual.spec != ctx.result.spec or actual.constants != ctx.result.constants
                or tuple(t.requires_grad for t in actual.tensors) != ctx.active
                or any(a.dtype != b.dtype or a.device != b.device or not torch.equal(a.detach(), b)
                       for a, b in zip(actual.tensors, expected, strict=True))):
            raise RuntimeError("Gradient replay produced different outputs for a physical block")
        grads = vector_jacobian(actual.tensors, sources, seeds)
        rank.completed[ctx.index] = sources[0].shape[0]
        return (None,) * 6 + tuple(grads)
