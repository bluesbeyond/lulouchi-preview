"""Run both ends of the packaged protocol locally with CPU tensor operations."""
from contextlib import contextmanager, ExitStack
import inspect
import textwrap
from unittest.mock import patch

from lulouchi import peer

def simulate_mps_on_cpu(stack):
    """Use real BF16 tensors and autograd while replacing the hardware backend."""
    import torch
    from unittest.mock import patch

    def on_cpu(device):
        return "cpu" if str(device).split(":")[0] == "mps" else device

    def only_device(func):
        def call(*args, **kwargs):
            if "device" in kwargs:
                kwargs["device"] = on_cpu(kwargs["device"])
            return func(*args, **kwargs)
        return call

    original_to = torch.Tensor.to

    def to(tensor, *args, **kwargs):
        if args:
            args = (on_cpu(args[0]), *args[1:])
        return only_device(original_to)(tensor, *args, **kwargs)

    native_autocast = torch.autocast
    native_enabled = torch.is_autocast_enabled
    stack.enter_context(patch.object(torch.Tensor, "to", to))
    stack.enter_context(patch.object(torch, "ones", only_device(torch.ones)))
    stack.enter_context(patch.object(
        torch, "autocast", lambda device, *a, **kw: native_autocast(on_cpu(device), *a, **kw)
    ))
    stack.enter_context(patch.object(
        torch, "is_autocast_enabled", lambda device="cuda": native_enabled(on_cpu(device))
    ))
    stack.enter_context(patch.object(torch.backends.mps, "is_available", return_value=True))
    stack.enter_context(patch.object(torch.backends.mps, "is_macos_or_newer", return_value=True))
    stack.enter_context(patch.object(torch.mps, "recommended_max_memory", return_value=0))
    stack.enter_context(patch.object(torch.mps, "synchronize"))


@contextmanager
def cpu_worker():
    body = "from contextlib import ExitStack\n" + inspect.getsource(simulate_mps_on_cpu)
    body += "\nwith ExitStack() as stack:\n    simulate_mps_on_cpu(stack)\n    from worker import main\n    main(reader, writer)\n"
    boot = peer.BOOT.replace("    from worker import main\n    main(reader, writer)\n", textwrap.indent(body, "    "))
    with ExitStack() as stack:
        simulate_mps_on_cpu(stack)
        stack.enter_context(patch.object(peer, "BOOT", boot))
        stack.enter_context(patch.object(peer, "ssh_args", return_value=["/bin/sh", "-c"]))
        yield
