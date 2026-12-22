# Comparing local completion with worker replies

**The closest pooled arrival times in this run came from caps (5, 2).** The controller handled five rows together. The worker split its three rows into two and one. The median combined gap was 3.258 ms. The reverse pass alone favored (3, 2), so this short comparison cannot establish a universal setting.

These measurements used the original 0.8.0rc1 wheel (SHA256 `e5e0062a1bf7dbd6c04d469ccb28d3ba1bc817200b21446a499a001ee8e950e6`) and external scripts. Build 2 packaged these tools. Build 3 moves the physical split out of the test model and into the native pool. The historical times below apply only to the original measurement. Older captures have no controller build identifier.

## Reproduce

Follow [pair setup](../../docs/manual/10-pair-check.md) with matching Build 1 wheels, PyTorch, NumPy and cloudpickle. Use the controller environment and trusted worker from that guide. Start with the small CPU reference check.

~~~sh
"$PY" -I -B -m lulouchi.misc.knee_check --cpu-only
~~~

Run the following only on idle, ventilated machines with a private, fresh capture location. On each Mac the initial checks require at least 128 GiB of RAM, 64 GiB and 55% genuinely free, and 16 GiB of allocator headroom. The experiment stops on a non-stable memory decision, non-nominal thermal state or free memory at or below 35%. Monitor both hosts for competing jobs. The test releases only its own prefetch mappings and process caches.

~~~sh
umask 077
"$PY" -I -B -m lulouchi.misc.knee_check --host "$WORKER" --python "$REMOTE_PY" \
  2>"$LAB/knee.jsonl" &&
"$PY" -I -B -m lulouchi.misc.knee_report "$LAB/knee.jsonl" >"$LAB/knee-summary.json"
~~~

Verify the build identifiers, `physical_calls` and reader counters. The controller passes local limits through `set_rank_microbatches`. Check `median_forward_ms`, `median_backward_ms`, peak driver, tensor and inactive bytes for each rank. Timings include local work between synchronization points and can include data preparation. Use `--bind-address` if needed. The offline report accepts optional `--samples controller.jsonl worker.jsonl` streams with `adjusted` (epoch seconds on the controller clock), `gpu` and `cpu` (whole-machine percentages). Missing utilization or bandwidth observations stay unavailable. Keep captures private. The verifier checks two Python audit receipts and one worker SSH session. Native code and unrelated processes need independent monitoring.

## What was compared

The controller was an M3 Ultra (512 GiB, 80 GPU cores) and the worker an M2 Ultra (192 GiB, 76 GPU cores), connected by Thunderbolt Bridge. Both used Python 3.10.13 and PyTorch 2.12.0. Each FP32 row used 4096 × 1024 local features and 64 matrix/ReLU stages. One pool call split eight ordered rows 5+3. Each model concatenated its local chunks in order and retained all graphs through the global paired loss and one AdamW update. Prepared-fit microbatches follow a different execution path.

Each candidate ran in table order and again in reverse. Each window reset weights, optimizer and process-local MPS cache, then used the same one warmup and four timed updates. This gives eight timed updates per candidate. The boundary call synchronized the warmup weights, making the first timed frame lighter in every window.

Subtract local completion from receipt of the full worker reply on the controller clock, separately for forward and backward. Positive values mean the reply arrived later. The primary gap per update is `abs(forward) + abs(backward)`. The report interpolates p95 at zero-based position `0.95 × (n − 1)`. Join measures time spent in `future.result()` across both phases. Both measures include scheduling effects and cannot isolate GPU idle time or network latency.

| Caps | Forward ms | Backward ms | Gap ms | Gap p95 ms | Join ms | Rows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3, 2 | +0.218 | +3.588 | 3.820 | 11.027 | 3.787 | 17.681 |
| 4, 2 | +0.194 | +3.415 | 3.693 | 4.402 | 3.612 | 17.540 |
| 5, 2 | +0.248 | +2.960 | 3.258 | 3.669 | 3.232 | 18.908 |
| 3, 3 | +0.260 | +5.866 | 6.125 | 6.668 | 5.953 | 17.539 |
| 5, 3 | +0.223 | +4.263 | 4.464 | 7.164 | 4.501 | 18.716 |

Times are medians except p95. Throughput uses the two timed windows combined. The following pairs are controller / worker. GPU means use 8–10 independent whole-machine snapshots per rank and candidate. Memory peaks are sampled after forward and after update.

| Caps | GPU % | Driver MiB | Tensor MiB | M3 high-band % | M2 GB/local row | M2 GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3, 2 | 97.40 / 93.25 | 6223 / 4138 | 5284 / 3124 | 3.10 | 5.86 | 38.59 |
| 4, 2 | 96.88 / 94.80 | 6223 / 4146 | 5236 / 3124 | 6.06 | 6.01 | 39.22 |
| 5, 2 | 97.25 / 93.75 | 6223 / 4146 | 5212 / 3124 | 9.36 | 5.84 | 41.10 |
| 3, 3 | 96.90 / 93.25 | 6223 / 4146 | 5284 / 3124 | 3.01 | 9.05 | 58.84 |
| 5, 3 | 96.88 / 94.67 | 6223 / 4146 | 5212 / 3124 | 9.19 | 9.05 | 62.87 |

DRAM counters cover the whole machine, including a short control boundary around each timed window. M3 reports mean controller residency in bands labeled at least 256 GB/s. M2 reports read plus write byte deltas, normalized by elapsed counter time or worker rows. These units are incomparable. No candidate crossed a safety threshold. Neither memory-limit recovery nor full-epoch training was exercised.
