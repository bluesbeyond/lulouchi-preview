"""Compare a single MPS model with retained and replayed two-Mac forwards.

Run on two idle Macs with matching wheels. Capture stderr as JSONL. Each case
starts from the same weights and uses one global loss and one AdamW update.
Use separate runs to evaluate capacity or speed.
"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import tempfile
import time

from lulouchi.pair_check import emit, report, restrict


# Rows, rank weights, local limits, expected physical model calls.
CASES = (
    (8, [5, 3], [5, 2], [[5], [2, 1]]),
    (23, [14, 10], [7, 5], [[7, 6], [5, 5]]),
    (24, [14, 10], [7, 5], [[7, 7], [5, 5]]),
)
RTOL, ATOL = 2e-4, 2e-5


class CheckFailed(RuntimeError):
    """Only pass fixed labels to this exception. The CLI logs no tensor values."""


def require(condition, label):
    if not condition:
        raise CheckFailed(label)


def make_model(torch):
    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(4, 6)
            self.norm = torch.nn.BatchNorm1d(6).eval().requires_grad_(False)
            self.head = torch.nn.Linear(6, 4)
            self.unused = torch.nn.Linear(6, 2)
            with torch.no_grad():
                for layer in (self.projection, self.head, self.unused):
                    for param in layer.parameters():
                        values = torch.arange(param.numel(), dtype=torch.float32).reshape_as(param)
                        param.copy_((values.remainder(9) + 4) / 64)

        def forward(self, x):
            h = self.norm(self.projection(x)).tanh()
            return {"score": self.head(h), "aux": (self.unused(h), h.detach())}

    return Encoder()


def snapshot(torch, data):
    from torch.utils._pytree import tree_map
    return tree_map(lambda t: t.detach().cpu().clone() if torch.is_tensor(t) else t, data)


def compare(torch, reference, actual):
    from torch.utils._pytree import tree_flatten
    require(reference.keys() == actual.keys(), "result_fields")
    errors = {}
    for name, expected in reference.items():
        left, spec = tree_flatten(expected)
        right, other = tree_flatten(actual[name])
        require(spec == other, name + "_structure")
        worst = 0.
        for a, b in zip(left, right, strict=True):
            require(type(a) is type(b), name + "_type")
            if not torch.is_tensor(a):
                require(a == b, name + "_metadata")
                continue
            require(a.shape == b.shape and a.dtype == b.dtype, name + "_layout")
            if name == "buffers" or not a.is_floating_point():
                require(torch.equal(a, b), name + "_exact")
            else:
                require(torch.isfinite(b).all().item() and torch.allclose(b, a, rtol=RTOL, atol=ATOL), name)
                worst = max(worst, (a - b).abs().max().item())
        errors[name] = worst
    return errors


def update(torch, forward, module, initial, rows, sample):
    module.load_state_dict(initial)
    optimizer = torch.optim.AdamW(module.parameters(), lr=.001, foreach=False)
    optimizer.zero_grad(set_to_none=True)
    data = (torch.arange(1, 4 * rows + 1, dtype=torch.float32) / (4 * rows)).view(rows, 4)
    x = data.to("mps").requires_grad_()
    result = forward(x)
    score, (unused, frozen) = result["score"], result["aux"]
    require(score.requires_grad and unused.requires_grad and not frozen.requires_grad, "output_masks")
    sample("forward")
    # Adjacent pairs cross the rank cut and every local chunk boundary, including odd tails.
    loss = (score[1:] - score[:-1]).square().mean() + score.mean().square()
    require(torch.isfinite(loss).item(), "finite_loss")
    loss.backward()
    sample("backward")
    require(x.grad is not None and torch.isfinite(x.grad).all().item(), "input_gradient")
    gradients = {}
    for name, parameter in module.named_parameters():
        grad = parameter.grad
        if not parameter.requires_grad or name.startswith("unused."):
            require(grad is None, "inactive_gradient")
        else:
            require(grad is not None and torch.isfinite(grad).all().item(), "parameter_gradient")
        gradients[name] = grad
    optimizer.step()
    sample("update")
    for param in module.parameters():
        if param.grad is None:
            require(param not in optimizer.state, "inactive_optimizer_state")
        else:
            require(optimizer.state[param]["step"].item() == 1, "optimizer_cursor")
    return snapshot(torch, dict(outputs=result, loss=loss, input_gradient=x.grad, gradients=gradients,
                                parameters=dict(module.named_parameters()), buffers=dict(module.named_buffers()),
                                optimizer=optimizer.state_dict()))


def receipt(pool, replay, expected):
    calls = pool.last_batch["calls"]
    require(len(calls) == 1 and calls[0]["physical_calls"] == expected, "physical_calls")
    call = calls[0]
    require(tuple(call["sizes"]) == tuple(map(sum, expected)), "row_ownership")
    if replay:
        record = call["replay"]
        require(record["captured"] == record["recomputed"] == expected, "replay_trace")
    else:
        require("replay" not in call, "unexpected_replay")
    times = call["timings"]["remote_backward_s"]
    require(len(times) == 1 and math.isfinite(times[0]) and times[0] >= 0, "worker_backward")
    return dict(physical_calls=call["physical_calls"], remote_backward_s=times[0],
                recomputed=call["replay"]["recomputed"] if replay else None)


def check_training_bn(torch, pool):
    pool.gradient_replay = True
    layer = pool.module.norm
    before = snapshot(torch, layer.state_dict())
    layer.train()
    try:
        pool(torch.ones(8, 4, device="mps"))
    except (ValueError, RuntimeError) as error:
        text = str(error).lower()
        require("batch statistics" in text or "batchnorm" in text, "batchnorm_rejection_reason")
    else:
        raise CheckFailed("batchnorm_not_rejected")
    finally:
        layer.eval()
    compare(torch, {"buffers": before}, {"buffers": snapshot(torch, layer.state_dict())})
    emit("training_bn_rejected", state_unchanged=True)


def check_full_batch_bn(torch, path):
    """Run an unchanged training BN once and distribute only its following linear map."""
    from lulouchi import parallelize_layers

    model = torch.nn.Sequential(torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 2, bias=False))
    with torch.no_grad():
        model[1].weight.copy_(torch.arange(1, 9, dtype=torch.float32).view(2, 4) / 16)
    reference = deepcopy(model).to("mps")
    model.to("mps")
    data = torch.arange(32, dtype=torch.float32).view(8, 4) / 32
    data = data.to("mps")

    def step(net):
        x = data.detach().clone().requires_grad_()
        output = net(x)
        loss = (output[1:] - output[:-1]).square().mean() + output.square().mean()
        loss.backward()
        gradients = dict(net.named_parameters())
        require(all(p.grad is not None for p in gradients.values()), "training_bn_gradient")
        require(net[0].num_batches_tracked.item() == 1, "training_bn_count")
        return snapshot(torch, dict(outputs=output, loss=loss, input_gradient=x.grad,
                                    gradients={n: p.grad for n, p in gradients.items()},
                                    buffers=dict(net.named_buffers())))

    gold = step(reference)
    with parallelize_layers(model, ["1"], path, precision="fp32") as receipt:
        actual = step(model)
        require(receipt.calls == {"1": 1} and receipt.shards == {("1", (5, 3)): 1}
                and receipt.physical_calls == {("1", 0, 5): 1, ("1", 1, 2): 1, ("1", 1, 1): 1},
                "training_bn_dispatch")
    errors = compare(torch, gold, actual)
    emit("training_bn_verified", rows=8, bn_updates=1, physical_calls=[[5], [2, 1]], max_abs=errors)


def run(args):
    audit = restrict(args.host)
    import torch
    from lulouchi import parallelize

    worker = dict(host=args.host, python=args.python, _pair_check=True)
    if args.bind_address:
        worker["bind_address"] = args.bind_address
    config = dict(cluster=dict(workers=[worker], timeout_seconds=45),
                  training=dict(profile_steps=True, gradient_replay=True))
    model = make_model(torch)
    # AdamW lazily imports optimizer support. Account for it on CPU before
    # opening the measured pool. Each real case still gets a fresh optimizer.
    begin = time.monotonic()
    torch.optim.AdamW(model.parameters(), lr=.001, foreach=False)
    emit("optimizer_setup", device="cpu", elapsed_s=time.monotonic()-begin)
    initial = snapshot(torch, model.state_dict())
    single = deepcopy(model)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pool.json"
        path.write_text(json.dumps(config))
        with parallelize(model, path, precision="fp32") as pool:
            require(pool.gradient_replay, "replay_configuration")
            monitor = pool.physical_memory(target=.65, stop_free=.20)

            def sample(stage):
                torch.mps.synchronize()
                previous = monitor.last_observed_at
                ranks = monitor.sample(step_complete=stage == "update")
                gap = None if previous is None else monitor.last_observed_at - previous
                report(stage, ranks, observation_gap_s=gap, max_age_s=monitor.max_age)
                require(len(ranks) == 2 and all(r["memory_action"] == "stable" and r["thermal"] == "nominal"
                                               for r in ranks), "memory_or_thermal_guard")

            sample("baseline")
            single.to(pool.device)
            for rows, weights, limits, expected in CASES:
                pool.shard_weights = weights
                pool.set_rank_microbatches(limits)
                emit("case", rows=rows, mode="single")
                gold = update(torch, single, single, initial, rows, sample)
                for replay in (False, True):
                    pool.gradient_replay = replay
                    mode = "replay" if replay else "retained"
                    emit("case", rows=rows, mode=mode)
                    actual = update(torch, pool, pool.module, initial, rows, sample)
                    evidence = receipt(pool, replay, expected)
                    errors = compare(torch, gold, actual)
                    emit("verified", rows=rows, mode=mode, **evidence, max_abs=errors, optimizer_steps=1)
            check_training_bn(torch, pool)
            sample("final")
        config["cluster"].update(shard_weights=[5, 3], rank_microbatches=[5, 2])
        path.write_text(json.dumps(config))
        check_full_batch_bn(torch, path)
    require(audit["ssh"] == 2 and not audit["blocked"] and not audit["socket_attempts"], "controller_audit")
    emit("complete", comparisons=2 * len(CASES), rtol=RTOL, atol=ATOL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--python", required=True, help="Absolute path to the worker interpreter")
    parser.add_argument("--bind-address")
    args = parser.parse_args()
    if not args.host or not Path(args.python).is_absolute():
        parser.error("Supply --host and an absolute --python path")
    try:
        run(args)
    except Exception as error:
        emit("failed", check=str(error) if isinstance(error, CheckFailed) else type(error).__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
