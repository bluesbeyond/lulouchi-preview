"""Compare one local iNaturalist physical call across devices without a training link."""
import json
import os
import sys

import torch
from torch.utils.data import default_collate

from lulouchi.core.workload import Workload
from lulouchi.fixed_training import hash_model, input_digest, update_audit


def measure(session, start, count):
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1" or not torch.backends.mps.is_available():
        raise RuntimeError("Use native MPS with CPU fallback disabled")
    batch = sum(session["initial_shards"])
    if (session.get("precision", "fp32") != "fp32" or start < 0 or count <= 0
            or start + count > batch or session["workload"].get("dataset") != "dataset"):
        raise ValueError("Choose a physical block in the first update of the FP32 image exercise")
    # Use the trusted prepared workload and the local replica, just as train fit does.
    sys.path.insert(0, session["code_dir"])
    try:
        spec = Workload(session["workload"])
        torch.set_num_threads(2)
        torch.manual_seed(session["seed"])
        model = spec.model()
        data = spec.dataset(session["data"], session["seed"])
        initial = hash_model(model)
        if initial != session["plan"]["qualification"]["initial_model"]:
            raise ValueError("Initial model does not match the measured plan")
        model.to("mps").train()
        items = default_collate([data[i] for i in range(start, start + count)])
        loss, units = spec.loss_parts(model, items[0], count, "mps")
        (loss / batch).backward()
        torch.mps.synchronize()
        bn = {name: layer for name, layer in model.named_modules()
              if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm) and layer.track_running_stats}
        return dict(start=start, count=count, denominator=batch, loss_units=units, loss_sum=loss.item(),
                    input_sha256=input_digest(items[:-1]), initial_model=initial, **update_audit(model, bn))
    finally:
        sys.path.pop(0)


def execute(args):
    print(json.dumps(measure(json.loads(args.session.read_text()), args.start, args.count), indent=2))
