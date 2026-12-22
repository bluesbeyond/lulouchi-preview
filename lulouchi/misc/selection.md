# Choose rows on the controller and check distributed work

For conventional training, use your own loader unchanged. When the loss needs the whole group, keep the group intact in the loader, run the independent encoder on the pool and compute the objective after gather. This optional [selection module](selection.py) has no registration step or dependency on a worker. It never opens a device, stores a data path or calls a model service.

Use this helper only when the application already needs a rule for selecting rows or pairs. A logical group may span Macs. To keep multiple views in a single forward, pack them into the same leading row and preserve that dimension in the output. For an explicit per-Mac assignment after sampling, use the separate [manual forward](sharding.md).

## One group per DataLoader batch

In this synthetic example the dataset accepts a key consisting of three binary factors. A real dataset can resolve a key to a row, a view or a compact instruction for a reader. The controller supplies the key order. The selector may instead return integer indices for an existing dataset.

~~~python
from itertools import product
import torch
from torch.utils.data import DataLoader
from lulouchi.misc.selection import GroupSampler, pair_indices

class Rows:
    def __getitem__(self, key):
        return torch.tensor(key, dtype=torch.int32)

groups = GroupSampler([0], lambda group: product(range(2), repeat=3), size=8)
loader = DataLoader(Rows(), batch_sampler=groups)
plan = next(iter(loader))
keys = plan.tolist()
a, b, positive = pair_indices(keys, lambda x, y: x[0] == y[0])
assert len(a) == 56 and positive.sum().item() == 24
~~~

Each selected key produces one row. Repeated keys retain their positions. A fixed size rejects incomplete groups before dispatch. For variable groups omit `size` and define how your loss handles the tail. The input sampler controls ordering, randomness and epochs. Use a re-iterable sampler for multiple epochs.

`pair_indices` visits ordered positions within the supplied group and skips self-pairs. The callback returns Python `True`, `False` or `None` for positive, negative or excluded. Under the rule above each anchor has three positives and four negatives. Evaluate pairs after the pool restores the full group in order. Computing a separate loss on each Mac would discard every comparison that spans two devices. To narrow the comparison while preserving balance, change only the callback.

~~~python
def compare(x, y):
    if x[0] != y[0] or x[2] == y[2]:
        return None
    return x[1] == y[1]

a, b, positive = pair_indices(keys, compare)
assert len(a) == 16 and positive.sum().item() == 8
~~~

Use small host-side groups. This enumerates quadratic pairs. A group with no eligible comparisons raises an error. For larger batches use vectorized masks in your own criterion. With multiple groups, keep their boundaries explicit. Each callback and any label-dependent weights remain with the application.

## Use the same loss with a pool

Here the encoder accepts a three-field integer plan. Each replica needs equivalent local data for that plan. Only enable `cluster.plan_columns = 3` for such a reader. Keep a pixel-input model on its usual input path.

~~~python
# pool = parallelize(encoder, "pool.json")
for plan in loader:
    optimizer.zero_grad(set_to_none=True)
    z = pool(plan)
    a, b, positive = pair_indices(plan.tolist(), compare, device=z.device)
    loss = objective(z[a], z[b], positive)
    loss.backward()
    optimizer.step()
~~~

The [CPU regression](../../tests/test_selection.py) checks all six assignments of the three factors to the comparison rules. It also checks ordered outputs, a global loss, gradients and one AdamW update through a 5 + 3 CPU worker round trip. The selection rules stay outside the training framework.

## Audit a run offline

For a native pool set `training.profile_steps = true` in your existing configuration. Timing adds synchronization. Use a fresh run directory with the existing `train run` launcher or export `LULOUCHI_RUN_DIR` before opening the pool. Disable profiling after diagnosis. The reader uses only the Python standard library and the installed package.

~~~sh
python -m lulouchi.misc.contribution runs/first > contribution.json
~~~

| Question | Evidence |
| --- | --- |
| Who selected examples and defined loss? | The application supplies its sampler, labels, comparison rules, denominator and native optimizer. The log cannot reconstruct them. |
| Did workers participate? | `native.ranks` reports actual rows and calls. Check each worker's `worker_backward.verified`, missing, incomplete and absent-ticket counts. Compare logical forwards with the application's optimizer ledger. |
| Which end waited? | Positive `worker_minus_local_ms` means the reply arrived after local completion. Check forward and backward separately. `absolute_gap_ms_per_logical_call` sums absolute differences over physical calls. `join_ms_per_logical_call` measures blocking at joins. A reply can be early even when the controller never blocks. |
| Did the scheduler change placement? | Prepared jobs record measured candidates in the probe and `prepared.balance` trial, accept and rollback counts in fit. Compare `delivery_spread_ms` with `join_ms` and each rank's physical calls. Probe and discarded steps are excluded. A native fixed split does not establish automatic balancing. |
| Did it run faster? | Compare identical inputs, precision, optimizer updates, warmups and timing boundaries with a matched single-Mac run. A 3/8 row share establishes work assigned to a worker. It cannot establish a speedup or a share of FLOPs. |

In native records, `native.physical_calls` counts pool dispatches. Each rank's `physical_calls` counts local model forwards inside them. A three-row shard split into two plus one can return a single backward receipt. Old records without chunk lists count one model call per dispatched shard. Any user code inside a model is opaque to that counter.

For native gradient replay, read `recomputed_calls` and `recomputed_rows` separately for each rank. A 5 + 3 assignment can have two worker calls, two worker recomputations and just one worker backward receipt. Its share remains three of eight rows. Check `replay.verified`, `replay.missing` and `replay.incomplete`. Missing or invalid replay records give null totals for the affected rank. A single-rank tail has no remote backward record. Keep the live pool receipt when checking that case.

The report uses nearest-rank p95. It leaves incomplete timing summaries null and marks invalid records. Keep raw logs private. The report cannot establish what generated the script or prove network isolation. [Short two-Mac comparison](arrival-check.md) · [Release history](../../docs/manual/11-version-history.md)
