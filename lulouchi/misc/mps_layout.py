"""Single-Mac MPS layout checks, using synthetic inputs and metadata-only reports."""
import json
import platform

import torch
from torch import nn

from ..batch_tree import tensor_layouts


def check(case, prepare):
    stage = "setup"
    row = {"case": case}
    try:
        inputs, forward, expected = prepare()
        row["layouts"] = tensor_layouts(inputs)
        stage = "forward"
        loss = forward()
        torch.mps.synchronize()
        stage = "backward"
        actual, = torch.autograd.grad(loss, inputs[0])
        torch.mps.synchronize()
        stage = "compare"
        torch.testing.assert_close(actual.cpu(), expected, atol=1.e-5, rtol=1.e-4)
        row["result"] = "matched"
    except (RuntimeError, AssertionError) as exc:
        reason = "stride" if "size and stride" in str(exc) else type(exc).__name__
        if stage == "compare" and isinstance(exc, AssertionError):
            reason = "gradient_mismatch"
        row.update(result="failed", stage=stage, reason=reason)
    return row


def loss_inputs(materialize_x, materialize_y, criterion=nn.functional.smooth_l1_loss):
    cpu = torch.arange(40, dtype=torch.float32).reshape(8, 5).div(32)[:, :4]
    target = torch.linspace(.1, .7, 4).expand_as(cpu)
    x = torch.arange(40, device="mps", dtype=torch.float32).reshape(8, 5).div(32)[:, :4]
    y = target[0].to("mps").expand_as(x)
    if materialize_x:
        x = x.contiguous()
    if materialize_y:
        y = y.contiguous()
    x.requires_grad_()
    return (x, y), lambda: criterion(x, y), (cpu - target).clamp(-1, 1) / x.numel()


def frozen_bn(layout):
    cpu = torch.arange(8*4*5*6, dtype=torch.float32).reshape(8, 4, 5, 6) / 1024
    x = cpu.to("mps", memory_format=layout).requires_grad_()
    layer = nn.BatchNorm2d(4).eval().requires_grad_(False).to("mps")
    return (x,), lambda: layer(x).square().sum(), 2 * cpu / (1 + layer.eps)


def conv_chain(layout):
    """Catch silent input-gradient drift even if a particular backward succeeds."""
    torch.manual_seed(497)
    model = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4), nn.AdaptiveAvgPool2d(1),
                          nn.Flatten(), nn.Linear(4, 5)).eval()
    model[1].requires_grad_(False)
    cpu = torch.randn(8, 3, 4, 5, requires_grad=True)
    expected, = torch.autograd.grad(model(cpu).square().mean(), cpu)
    model.to("mps", memory_format=layout)
    x = cpu.detach().to("mps", memory_format=layout).requires_grad_()
    return (x,), lambda: model(x).square().mean(), expected


def cases():
    rows = [check(f"smooth_l1_copy_x{int(a)}_y{int(b)}", lambda: loss_inputs(a, b))
             for a in (False, True) for b in (False, True)]
    rows += [check("frozen_bn_nchw", lambda: frozen_bn(torch.contiguous_format)),
              check("frozen_bn_channels_last", lambda: frozen_bn(torch.channels_last)),
              check("encoder_nchw", lambda: conv_chain(torch.contiguous_format)),
              check("encoder_channels_last", lambda: conv_chain(torch.channels_last))]
    return rows


def main():
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS required")
    rows = cases()
    print(json.dumps(dict(torch=str(torch.__version__), macos=platform.mac_ver()[0], cases=rows)))
    if any(c["result"] != "matched" for c in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
