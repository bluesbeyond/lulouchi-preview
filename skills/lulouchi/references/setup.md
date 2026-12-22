# Turn a machine list into an operator plan

Start with what the user has. Identify the coordinator running the program, each worker, chip and memory if known, the existing script or starter, and whether inputs originate on the coordinator or are local to every Mac. Keep unknown fields blank or use explicit variable names. Never invent an address or a working route.

## What the user receives

1. A short role table. The coordinator contributes a local replica. Workers each need enough memory for the model, their own native interpreter and an SSH route from the coordinator. Different chips and memory sizes are fine. Their RAM is not pooled.
2. One supported entry path. For a normal PyTorch script see [integration](integration.md). Keep an existing pool if possible. For the prepared example with node-local data follow the [three-Mac handbook](https://github.com/bluesbeyond/lulouchi-preview/blob/v0.8.1/docs/three-mac-acceptance/README.md). Its one or two workers each need a checked route and local data. Avoid a custom launcher.
3. The minimum operator steps, where to run each, what to expect and when to stop. Offer a one-Mac baseline, then the same small workload with the worker. Label proposed commands. The user's request for a plan leaves the machines untouched.

## Connectivity

Neither Thunderbolt 5 nor RDMA is required. Lulouchi exchanges data over trusted SSH connections. [Recorded groups](https://github.com/bluesbeyond/lulouchi-preview/blob/v0.8.1/docs/manual/machine-groups.md) include Thunderbolt 4 and USB4 links. A connector label alone cannot establish routing, available bandwidth or speedup. For the prepared example check the configured interface and the coordinator's source address for each worker. A successful login on a different route is insufficient. Never bypass host key verification.

## Commands for the operator

On **each Mac**, check the [matching wheel and dependencies](https://github.com/bluesbeyond/lulouchi-preview/blob/v0.8.1/docs/manual/01-commands.md#download-and-verify-the-release) in its own environment. Use `lulouchi --version`. With permission for live MPS checks, set `PYTORCH_ENABLE_MPS_FALLBACK=0` before starting Python and use `lulouchi train doctor`. A health check is separate from qualifying a workload.

On **the coordinator**, this example creates a new three-Mac pool. Omit the second worker line and its preceding line continuation for a pair. It writes a file. Use a new path. For each worker, HOST is the trusted SSH destination, BIND is the **coordinator's** source IP for that route and PY is the **worker's** absolute environment interpreter. The prepared workflow requires matching literal IP families and distinct worker addresses. In a plan, leave these shell variables unset until the operator supplies verified values.

~~~sh
lulouchi pool write pool.toml \
  --worker W1 "$HOST1" "$BIND1" "$PY1" \
  --worker W2 "$HOST2" "$BIND2" "$PY2"
lulouchi pool list pool.toml
~~~

Listing that static file should show local, W1 and W2. It verifies configuration only. Do not infer readiness or use dynamic discovery on an untrusted pool.

- For the [starter](https://github.com/bluesbeyond/lulouchi-preview/blob/v0.8.1/docs/manual/01-commands.md#run-on-one-mac) use `lulouchi train init first-run` in a clean parent. It creates its own `pool.toml`. Keep that file for the local baseline. Use a different filename for an additional pool and pass it to status and run. The starter uses the command-line pool automatically.
- For an integrated script, `lulouchi train status pool.toml` opens the pool and can execute its configured factory. Without a factory it tests an identity model. `lulouchi train run --run-dir runs/pair pool.toml train.py` starts the user's program. Check that the script uses the intended pool and limits its own run. A launcher alone does not parallelize an unwrapped model.
- For a prepared job, separate data sync, environment setup, probe and fit. A prepared preflight can request a system-wide disk cache reset with the default `--purge auto`. Explain the effect before execution. Keep the existing memory guard. Inspect the actual qualification with [saved reports](evidence.md) before proceeding. If a worker is missing or a probe is partial, do not present a successful multi-Mac run.
