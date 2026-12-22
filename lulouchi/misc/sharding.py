"""Explicit row placement for a single native pool call. No registration required."""

from collections.abc import Sequence
from numbers import Integral

import torch

from lulouchi.batch_tree import TensorTree


def _plan(rows_by_rank, ranks, batch):
    if not isinstance(rows_by_rank, Sequence) or len(rows_by_rank) != ranks:
        raise ValueError("Supply one ordered list of batch positions per Mac, controller first")
    active = min(ranks, batch)
    sizes, order = [], []
    inverse = [-1] * batch
    for rank, rows in enumerate(rows_by_rank):
        if isinstance(rows, torch.Tensor):
            if rows.device.type != "cpu" or rows.ndim != 1 or rows.dtype not in (torch.int32, torch.int64):
                raise TypeError("Use one-dimensional CPU integer indices")
            rows = rows.tolist()
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
            raise TypeError("Each assignment must be an ordered sequence of row positions")
        if bool(len(rows)) != (rank < active):
            raise ValueError("Only trailing Macs beyond the batch size can have empty assignments")
        sizes.append(len(rows))
        for row in rows:
            if isinstance(row, bool) or not isinstance(row, Integral):
                raise TypeError("Batch positions must be integers")
            row = int(row)
            if not 0 <= row < batch:
                raise ValueError("Batch position out of range")
            if inverse[row] != -1:
                raise ValueError("Duplicate batch position")
            inverse[row] = len(order)
            order.append(row)
    if len(order) != batch:
        raise ValueError("Missing batch position")
    return sizes[:active], order, inverse


def _reorder(tree, order):
    # Reuse a single index per device for a nested call. Keep both permutations
    # inside autograd so input gradients and output seeds follow their rows.
    indices = {}

    def select(x):
        if x.device not in indices:
            indices[x.device] = torch.tensor(order, dtype=torch.long, device=x.device)
        return x.index_select(0, indices[x.device])

    return tree.rebuild(select(x) for x in tree.tensors)


def manual_forward(pool, rows_by_rank, /, *args, **kwargs):
    """Call a native pool once with explicit row ownership. Return outputs in input order.

    For example, manual_forward(pool, [[0, 2], [1]], x) sends row 1 to
    the worker. Positions refer to this batch, never to dataset keys.
    Use one caller at a time on this pool. Keep the usual global loss,
    backward and optimizer step. Per-rank microbatch limits still apply.
    """
    if pool.microbatch_limits is not None:
        raise ValueError("Manual placement conflicts with microbatch_limits. Use rank_microbatches instead.")
    inputs = TensorTree((args, kwargs))
    batch = inputs.batch_size()
    sizes, order, inverse = _plan(rows_by_rank, len(pool.nodes), batch)
    permute = any(i != row for i, row in enumerate(order))
    if permute:
        args, kwargs = _reorder(inputs, order)

    # Counts summing to the batch size give exact cuts in the native splitter.
    # Backward uses the recorded shard sizes, so restore the policy immediately.
    previous = pool.shard_weights
    try:
        pool.shard_weights = sizes + [1] * (len(pool.nodes) - len(sizes))
        output = pool(*args, **kwargs)
    finally:
        pool.shard_weights = previous

    calls = pool.last_batch.get("calls")
    if (not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict)
            or calls[0].get("sizes") not in (sizes, tuple(sizes))):
        raise RuntimeError("Native dispatch did not match the requested manual placement")
    if permute:
        result = TensorTree(output)
        result.batch_size(batch)
        return _reorder(result, inverse)
    return output
