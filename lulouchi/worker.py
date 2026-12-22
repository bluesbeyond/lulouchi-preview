"""Remote MPS process. Only executed inside a per-session source bundle."""

import importlib
import importlib.util
import os
from pathlib import Path
import sys
import time
import traceback

import torch

from batch_tree import TensorTree, compact_wire_tensor, rank_forward, tensor_layouts, vector_jacobian
from awake import prevent_idle_sleep
from replay import RankReplay
from precision import autocast, check_precision, precision_mode
from wire import node_info, pack_tensors, receive, send, signature, unpack_tensors


@prevent_idle_sleep()
def main(reader, writer):
    graphs = {}
    next_id = 0
    try:
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable on this worker")
        setup = receive(reader)
        if setup.get("instance"):
            tag = Path(__file__).with_name("bytecode.tag")
            if tag.exists() and tag.read_bytes() != importlib.util.MAGIC_NUMBER:
                raise ValueError(f"Model instance requires matching Python bytecode versions: "
                                 f"controller {setup['python']}, worker {sys.version.split()[0]}. "
                                 "Select a matching Python or define the class in an importable module.")
            # Executable model code from the trusted coordinator's session bundle,
            # just like the factory source. All network data frames stay weights-only.
            module = torch.load(Path(__file__).with_name("replica.pt"), map_location="cpu", weights_only=False)
        else:
            factory = getattr(importlib.import_module("_lulouchi_model"), setup["factory"])
            module = factory(**setup["kwargs"])
        supported_precision = precision_mode(setup.get("precision", "fp32"))
        check_precision(supported_precision, module)
        module = module.to("mps")
        parameters = dict(module.named_parameters())
        submodules = dict(module.named_modules())
        info = node_info()
        connection = os.environ.get("SSH_CONNECTION", "").split()
        if len(connection) == 4:
            info.update(controller_address=connection[0], worker_address=connection[2])
        send(writer, dict(info, signature=signature(module), precision=supported_precision))

        while True:
            request = receive(reader)
            for index in request.get("discard", ()):
                graphs.pop(index, None)
            op = request["op"]
            if op == "close":
                return
            if op == "memory":
                from train_memory import sample
                row = sample(request.get("target"), include_thermal=request.get("include_thermal", False),
                             physical_target=request.get("physical_target"), stop_free=request.get("stop_free", .20),
                             previous_reserve=request.get("previous_reserve"),
                             release_cache=request.get("release_cache", False),
                             collect_garbage=request.get("collect_garbage", False))
                send(writer, dict(row, poll_id=request["poll_id"]))
                continue
            if op == "forward":
                mode = precision_mode(request.get("precision", "fp32"))
                if mode == "bf16" and supported_precision != "bf16":
                    raise ValueError("This worker was opened in FP32 mode")
                if "weights" in request:
                    with torch.no_grad():
                        weights = unpack_tensors(request["weights"], len(parameters), "mps")
                        for param, tensor in zip(parameters.values(), weights, strict=True):
                            param.copy_(tensor)
                        if weights:
                            del tensor
                        del weights
                for param, active in zip(parameters.values(), request["trainable"], strict=True):
                    param.requires_grad_(active)
                for child, training in zip(submodules.values(), request["modes"], strict=True):
                    child.training = training
                buffers = {name: value.to("mps") for name, value in request["buffers"].items()}
                call = TensorTree(request["call"])
                batch = call.batch_size()
                inputs = [x.to("mps").requires_grad_(grad) for x, grad in
                          zip(call.tensors, request["input_grad"], strict=True)]
                # Hooks on factory parameters belong to the controller's merged
                # gradient. Each remote graph gets its own trainable leaves.
                replica = {name: p.detach().requires_grad_(p.requires_grad)
                           for name, p in parameters.items()} if request["grad"] else {}
                profile = request.get("profile", False)
                if profile:
                    torch.mps.synchronize()
                    started = time.perf_counter()
                with (torch.inference_mode(request["inference"]),
                      torch.set_grad_enabled(request["grad"]), autocast(mode)):
                    replay = None
                    if request.get("gradient_replay"):
                        invoke = replay = RankReplay(module, replica, buffers, mode)
                    else:
                        def invoke(*a, **k):
                            return torch.func.functional_call(module, (replica, buffers), a, k)
                    value, calls, traces = rank_forward(
                        call, inputs, invoke,
                        request.get("rank_microbatch"), layouts=request.get("profile_layouts", False))
                if profile:
                    torch.mps.synchronize()
                    elapsed = time.perf_counter() - started
                result = TensorTree(value)
                result.batch_size(batch)
                active = [y.requires_grad and request["grad"] for y in result.tensors]
                ticket = None
                if any(active):
                    next_id += 1
                    ticket = next_id
                    graphs[ticket] = (result.tensors, [*inputs, *replica.values()],
                                      replay.completed if replay is not None else None)
                output = result.rebuild(compact_wire_tensor(y) for y in result.tensors)
                reply = {"output": output, "physical_calls": calls, "ticket": ticket, "active": active, "compute_s": elapsed if profile else None}
                if request.get("profile_layouts", False):
                    reply["layouts"] = dict(chunks=traces, received=tensor_layouts(call.tensors), input=tensor_layouts(inputs),
                                            output=tensor_layouts(result.tensors),
                                            sent=tensor_layouts(TensorTree(output).tensors))
                send(writer, reply)
                del reply
                # Only live tickets should own these between calls. In particular the
                # last validation output need not survive until the next forward.
                del result, value, output, replica, inputs, buffers, call, invoke, replay
            elif op == "backward":
                index = request["ticket"]
                if index not in graphs:
                    raise RuntimeError("Each remote forward supports one backward pass")
                outputs, sources, replay_calls = graphs.pop(index)
                seeds = unpack_tensors(request["gradients"], len(outputs), "mps")
                profile = request.get("profile", False)
                if profile:
                    torch.mps.synchronize()
                    started = time.perf_counter()
                grads = vector_jacobian(outputs, sources, seeds)
                if profile:
                    torch.mps.synchronize()
                    elapsed = time.perf_counter() - started
                reply = {"gradients": pack_tensors(grads), "compute_s": elapsed if profile else None}
                if replay_calls is not None:
                    reply["recomputed"] = replay_calls
                if request.get("profile_layouts"):
                    reply["seeds"] = tensor_layouts(seeds)
                send(writer, reply)
                del reply
                del grads, outputs, sources, seeds
            else:
                raise ValueError(f"Unknown worker operation {op!r}")
    except EOFError:
        return
    except Exception:
        send(writer, {"error": traceback.format_exc()})
        raise
