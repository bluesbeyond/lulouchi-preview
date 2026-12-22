"""Optional controller-side group selection for ordinary PyTorch DataLoaders.

Keys, labels and selection rules belong to the user. Nothing in the pool or
scheduler imports this module. Callbacks run on host metadata, never on pixels.
"""


class GroupSampler:
    """Use as DataLoader(batch_sampler=...). Each selected group is one batch.

    groups can be a native sampler. select(group) must yield dataset keys in
    logical order. Repeated keys are meaningful and are left intact.
    """

    def __init__(self, groups, select, *, size=None):
        if size is not None and (type(size) is not int or size < 1):
            raise ValueError("size must be a positive integer")
        self.groups = groups
        self.select = select
        self.size = size

    def __iter__(self):
        for group in self.groups:
            keys = list(self.select(group))
            if not keys or (self.size is not None and len(keys) != self.size):
                raise ValueError("Incomplete or unexpected group size")
            yield keys

    def __len__(self):
        return len(self.groups)


def pair_indices(keys, classify, *, device=None):
    """Index one ordered group after gather. Return (left, right, positive).

    classify(a, b) returns True for a positive, False for a negative and
    None to skip that ordered pair. Only row positions define self-pairs.
    Use this quadratic helper for small groups of CPU keys.
    """
    import torch

    rows = list(keys)
    left, right, positive = [], [], []
    for i, a in enumerate(rows):
        for j, b in enumerate(rows):
            if i == j:
                continue
            decision = classify(a, b)
            if decision is None:
                continue
            if type(decision) is not bool:
                raise TypeError("classify must return a Python bool or None")
            left.append(i)
            right.append(j)
            positive.append(decision)
    if not left:
        raise ValueError("No eligible comparisons in this group")
    return (torch.tensor(left, dtype=torch.long, device=device),
            torch.tensor(right, dtype=torch.long, device=device),
            torch.tensor(positive, dtype=torch.bool, device=device))
