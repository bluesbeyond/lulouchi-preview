"""One synthetic MNIST-style step on a trusted two-Mac native pool."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from lulouchi import parallelize
from lulouchi.misc.sharding import manual_forward


def digits():
    # Six distinct 28 x 28 grayscale images. No external data or weights.
    labels = torch.tensor([1, 0, 0, 1, 1, 0])
    images = torch.zeros(len(labels), 1, 28, 28)
    for i, digit in enumerate(labels.tolist()):
        left = 6 + i
        if digit:
            images[i, 0, 5:23, left + 5] = 1
        else:
            images[i, 0, 5:23, left:left + 10] = 1
            images[i, 0, 7:21, left + 2:left + 8] = 0
    return images, labels


def run(config):
    torch.manual_seed(42)
    images, labels = digits()
    model = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))
    reference = deepcopy(model).to("mps")
    with parallelize(model, config, precision="fp32") as pool:
        if len(pool.nodes) != 2:
            raise ValueError("Use a native pool with the controller and one worker")
        # Reproduce a fixed assignment from the dataset's sample IDs.
        sample_ids = [12, 7, 36, 90, 15, 88]
        rows = [[i for i, key in enumerate(sample_ids) if key % 2 == rank] for rank in range(2)]
        target = labels.to(pool.device)
        optimizer = torch.optim.SGD(pool.parameters(), lr=0.01)
        optimizer.zero_grad(set_to_none=True)
        logits = manual_forward(pool, rows, images)
        loss = F.cross_entropy(logits, target)
        loss.backward()
        optimizer.step()

        # Check against one ordinary full-batch step with the original labels.
        baseline = torch.optim.SGD(reference.parameters(), lr=0.01)
        expected = reference(images.to(pool.device))
        expected_loss = F.cross_entropy(expected, target)
        expected_loss.backward()
        baseline.step()
        torch.testing.assert_close(logits, expected)
        torch.testing.assert_close(loss, expected_loss)
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad)
            torch.testing.assert_close(p, q)
        call, = pool.last_batch["calls"]
        print("Matched one full-batch SGD step. Physical forwards per Mac", call["physical_calls"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path, help="Native pool TOML or JSON")
    run(parser.parse_args().pool)
