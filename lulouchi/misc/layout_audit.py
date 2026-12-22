"""Independent, single-update references for the prepared FP32 image tutorial."""

import math
import sys

import torch
from torch.utils._pytree import tree_flatten, tree_map_only
from torch.utils.data import default_collate

from ..fixed_training import input_digest, sample_digests
from ..job_files import save
from ..train_memory import sample


# Fixed before measurement. The norm and largest coordinate must BOTH pass.
ATOL = 1e-6
RTOL = 1e-5


def compare(reference, actual):
    left, structure = tree_flatten(reference)
    right, other = tree_flatten(actual)
    if structure != other:
        raise ValueError("State structure changed")
    squared = error = peak = maximum = 0.
    exact = discrete = True
    for a, b in zip(left, right, strict=True):
        if not isinstance(a, torch.Tensor):
            if type(b) is not type(a) or b != a:
                discrete = exact = False
            continue
        if not isinstance(b, torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("State shape or dtype changed")
        if not a.is_floating_point():
            if not torch.equal(a, b.cpu()):
                discrete = exact = False
            continue
        if not a.numel():
            continue
        x, y = a.double(), b.detach().cpu().double()
        delta = x - y
        if not torch.isfinite(delta).all():
            raise ValueError("Nonfinite state during numerical comparison")
        squared += float(x.square().sum())
        error += float(delta.square().sum())
        peak = max(peak, float(x.abs().max()))
        maximum = max(maximum, float(delta.abs().max()))
    limit = ATOL + RTOL * math.sqrt(squared)
    linf_limit = ATOL + RTOL * peak
    return dict(exact=exact and maximum == 0, discrete_equal=discrete,
                l2_error=math.sqrt(error), l2_limit=limit, max_error=maximum, max_limit=linf_limit,
                passed=discrete and math.sqrt(error) <= limit and maximum <= linf_limit)


def layouts(plan):
    """Distribute four ordered two-row calls, then shorten only the final call."""
    n = len(plan["shards"])
    if not 1 <= n <= 3 or sum(plan["shards"]) != 8:
        raise ValueError("Use an eight-image prefix job with one to three Macs")
    yield "selected", plan["shards"], plan["microbatches"]
    counts = [2 * (4 // n + int(i < 4 % n)) for i in range(n)]
    yield "matched", counts, [2] * n
    tail = [*counts[:-1], counts[-1] - 1]
    yield "tail", tail, [min(2, k) for k in tail]


def states(local, optimizer):
    return dict(gradients={k: t.grad for k, t in local.model.named_parameters()},
                bn={k: tuple(v.buffers()) for k, v in local.bn.items()},
                parameters=dict(local.model.named_parameters()), optimizer=optimizer.state_dict())


def serial(group, calls, offset):
    """Ordinary sequential PyTorch. Bypass the sampler, gradient transport and BN merge."""
    local = group.local
    model = local.model
    opt = local.spec.optimizer(model.parameters())
    model.zero_grad(set_to_none=True)
    hashes, losses = [], []
    dataset = local.loader.dataset.data
    for width in calls:
        local.check_physical([sample()], "before audit reference")
        items = default_collate([dataset[i] for i in range(offset, offset + width)])
        hashes.extend(sample_digests(items[:-1], width))
        x, y = items[0]
        loss = torch.nn.functional.cross_entropy(model(x.to("mps")), y.to("mps")) * width
        (loss / sum(calls)).backward()
        losses.append(loss.item())
        del loss
        offset += width
    opt.step()
    torch.mps.synchronize()
    local.check_physical([sample()], "after audit reference")
    state = tree_map_only(torch.Tensor, lambda t: t.detach().to("cpu", copy=True), states(local, opt))
    return hashes, math.fsum(losses) / sum(calls), state


def run(group, cfg, folder, detect, update):
    local = group.local
    if (cfg.get("precision", "fp32") != "fp32" or cfg["workload"].get("dataset") != "dataset"
            or cfg["workload"].get("loss") != "loss" or cfg.get("data_source", "node") != "node"
            or group.members[0]["samples"] != 128 or not local.bn
            or any(m.get("mps_cpu_fallback") is not False for m in group.members)):
        raise ValueError("Use the trusted native FP32 128-image ResNet-50 tutorial with local readers")
    initial = {k: t.detach().to("cpu", copy=True) for k, t in local.model.state_dict().items()}
    report = dict(atol=ATOL, rtol=RTOL, nodes=len(group.members), seed=cfg["seed"],
                  initial_model=group.members[0]["model"], manifest=cfg["manifest"], checks=[])
    for training in (True, False):
        for label, shards, micro in layouts(cfg["plan"]):
            calls = [[min(w, n - i) for i in range(0, n, w)] for n, w in zip(shards, micro, strict=True)]
            count = sum(shards)
            offset = 128 - count if label == "tail" else 0
            print(f"[audit] {label} train_bn={training} calls={calls}", file=sys.stderr, flush=True)
            for layer in local.bn.values():
                layer.train(training)
            for link in group.links:
                if not link.call(dict(op="audit_bn", training=training)).get("ready"):
                    raise ValueError("Worker did not acknowledge the BN mode")
            local.model.load_state_dict(initial)
            expected, value, reference = serial(group, sum(calls, []), offset)
            local.model.load_state_dict(initial)
            group.configure(shards, micro, count, offset=offset)
            opt = local.spec.optimizer(local.params)
            row = update(group, opt, detect)
            items = [h for r in row["ranks"] for h in r["sample_sha256"]]
            actual = states(local, opt)
            checks = {k: compare(v, actual[k]) for k, v in reference.items()}
            loss_error = abs(value - row["loss"])
            loss_limit = ATOL + RTOL * abs(value)
            ordered = (items == expected and len(items) == count and row["loss_units"] == count
                       and [r["physical_calls"] for r in row["ranks"]] == calls)
            result = dict(layout=label, bn="training" if training else "frozen", calls=calls,
                          sample_start=offset, sample_stop=offset + count, updates=1,
                          inputs_sha256=input_digest(items), inputs_calls_denominator_match=ordered,
                          serial_state_sha256={k: input_digest(v) for k, v in reference.items()},
                          denominator=row["loss_units"], serial_loss=value, distributed_loss=row["loss"],
                          loss_error=loss_error, loss_limit=loss_limit, states=checks,
                          passed=ordered and loss_error <= loss_limit and all(v["passed"] for v in checks.values()))
            report["checks"].append(result)
            del actual, reference, opt
    report["passed"] = all(row["passed"] for row in report["checks"])
    save(folder / "audit.json", report)
    if not report["passed"]:
        raise ValueError("Numerical mismatch. Inspect audit.json for the failed controls.")
    return report
