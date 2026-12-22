"""Batch-first Torch arguments and results shared by both ends of the SSH session."""

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten


def require_independent_forward(module):
    """Reject known batch/RNG-dependent modules before a shard is evaluated."""
    for name, layer in module.named_modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            if layer.training or layer.running_mean is None or layer.running_var is None:
                raise ValueError(f"Splitting BatchNorm at {name or '<root>'} changes batch statistics; use parallelize_layers")
        if isinstance(layer, torch.nn.modules.dropout._DropoutNd) and layer.training and 0 < layer.p < 1:
            raise ValueError(f"Splitting {name or '<root>'} changes dropout RNG; use parallelize_layers")


class TensorTree:
    def __init__(self, value):
        leaves, self.spec = tree_flatten(value)
        self.tensors = []
        self.constants = {}
        for index, leaf in enumerate(leaves):
            if isinstance(leaf, torch.Tensor):
                self.tensors.append(leaf)
            elif type(leaf) in (type(None), bool, int, float, str):
                self.constants[index] = leaf
            else:
                raise TypeError("Use tensors or scalar options inside tuples, lists or dictionaries")
        if not self.tensors:
            raise ValueError("A pooled call or result must contain a batch-first tensor")

    def batch_size(self, expected=None):
        for tensor in self.tensors:
            if tensor.ndim == 0 or tensor.size(0) == 0:
                raise ValueError("Pooled tensors need a nonempty batch dimension")
            if expected is None:
                expected = tensor.size(0)
            if tensor.size(0) != expected:
                raise ValueError("All pooled tensors must have the same leading batch size")
        return expected

    def rebuild(self, tensors):
        tensors = iter(tensors)
        leaves = [self.constants[i] if i in self.constants else next(tensors)
                  for i in range(self.spec.num_leaves)]
        return tree_unflatten(leaves, self.spec)


def rank_forward(call, inputs, invoke, limit=None, *, layouts=False):
    """Run a single shard locally. Keep the graph for the caller's global loss."""
    size = inputs[0].size(0)
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Expected a positive rank microbatch")
    width = limit or size
    parts, sizes, traces = [], [], []
    for start in range(0, size, width):
        block = inputs if width >= size else [x.narrow(0, start, min(width, size-start)) for x in inputs]
        args, kwargs = call.rebuild(block)
        value = invoke(*args, **kwargs)
        result = TensorTree(value)
        sizes.append(result.batch_size(block[0].size(0)))
        if layouts and width < size:
            traces.append(dict(input=tensor_layouts(block), output=tensor_layouts(result.tensors)))
        if width >= size:
            return value, sizes, traces
        if parts and (result.spec != parts[0].spec or result.constants != parts[0].constants):
            raise ValueError("Rank microbatches returned different output structures or metadata")
        parts.append(result)
    columns = zip(*(part.tensors for part in parts), strict=True)
    return parts[0].rebuild(torch.cat(tensors) for tensors in columns), sizes, traces


def vector_jacobian(outputs, sources, gradients):
    """Skip unused heads and leaves, retaining None for absent gradients."""
    active = [(y, g) for y, g in zip(outputs, gradients, strict=True)
              if y.requires_grad and g is not None]
    indices = [i for i, t in enumerate(sources) if t.requires_grad]
    result = [None] * len(sources)
    if active and indices:
        values, seeds = zip(*active)
        grads = torch.autograd.grad(values, [sources[i] for i in indices], seeds, allow_unused=True)
        for i, grad in zip(indices, grads, strict=True):
            result[i] = grad
    return result


def compact_wire_tensor(tensor):
    """Detach a remote shard without serializing unrelated parent storage."""
    result = tensor.detach().cpu()
    if result.storage_offset() or result.untyped_storage().nbytes() != result.numel() * result.element_size():
        result = result.clone(memory_format=torch.preserve_format)
    return result


def tensor_layouts(tensors):
    """Opt-in diagnostics: metadata only, with no tensor values or copies."""
    return [None if t is None else dict(shape=tuple(t.shape), stride=t.stride(), offset=t.storage_offset(),
                 storage_bytes=t.untyped_storage().nbytes(), dtype=str(t.dtype), device=str(t.device),
                 contiguous=t.is_contiguous(),
                 channels_last=t.ndim == 4 and t.is_contiguous(memory_format=torch.channels_last))
            for t in tensors]
