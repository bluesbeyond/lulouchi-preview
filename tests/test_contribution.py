"""Offline rank accounting, including receipts emitted by the native CPU pool."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lulouchi.misc.contribution import report
from lulouchi.monitoring.metrics_log import MetricsLog


class ContributionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "training.sqlite3"
        self.log = MetricsLog(self.db)

    def test_native_cpu_pool_and_cli_without_torch_or_site_packages(self):
        import torch
        from tests.test_batch_runtime import native_pool
        with patch.dict(os.environ, LULOUCHI_RUN_DIR=str(self.root)):
            with native_pool(torch.nn.Linear(3, 2), microbatch_limits=[2, 1]) as pool:
                pool(torch.randn(7, 3)).sum().backward()
                with torch.no_grad():
                    pool(torch.randn(3, 3))
        before = self.db.read_bytes()
        text = subprocess.check_output([sys.executable, "-BS", "-m", "lulouchi.misc.contribution",
                                        str(self.root)], text=True)
        self.assertNotIn("loopback.invalid", text)
        self.assertNotIn(str(self.root), text)
        self.assertEqual(json.loads(text), report(self.db))
        self.assertEqual(self.db.read_bytes(), before)
        result = json.loads(text)["native"]
        self.assertEqual((result["logical_calls"], result["physical_calls"], result["rows"]), (2, 4, 10))
        local, worker = result["ranks"]
        self.assertNotIn("recomputed_rows", local)
        self.assertEqual((local["rows"], local["physical_calls"]), (7, 4))
        self.assertEqual((worker["row_share"], worker["physical_calls"]), (.3, 3))
        self.assertEqual(worker["worker_backward"], dict(verified=2, no_ticket=1, incomplete=0, missing=0))
        self.assertEqual(worker["backward"]["absolute_gap_ms"]["observed"], 2)
        self.assertIsNotNone(result["join_ms_per_logical_call"]["median"])

    def test_per_worker_direction_does_not_cancel_opposite_phase_or_merge_join_twice(self):
        self.log.append("pool-forward", dict(id=1, logical_batch=5, calls=[
            dict(start=0, sizes=[2, 1, 2], timings=dict(forward_ready_s=[.125, .25, .0625], forward_join_s=.125))]))
        self.log.append("pool-backward", dict(id=1, index=0, timings=dict(
            backward_ready_s=[.25, .125, .25], backward_rpc=[dict(received_bytes=10)] * 2,
            backward_join_s=.03125)))
        result = report(self.db)["native"]
        _, first, second = result["ranks"]
        self.assertEqual(first["forward"]["worker_minus_local_ms"]["median"], 125)
        self.assertEqual(first["backward"]["worker_minus_local_ms"]["median"], -125)
        self.assertEqual(second["forward"]["local_later"], 1)
        self.assertEqual(first["absolute_gap_ms_per_logical_call"]["median"], 250)
        self.assertEqual(result["join_ms_per_logical_call"]["median"], 156.25)

    def test_missing_incomplete_duplicate_or_out_of_scope_replies_are_not_verified(self):
        call = dict(start=0, sizes=[3, 2])
        forward = dict(id=1, logical_batch=5, calls=[call])
        backward = dict(id=1, index=0, timings=dict(backward_ready_s=[.1, .2],
                                                    backward_rpc=[dict(received_bytes=32)]))
        self.log.append("pool-forward", forward)
        self.log.append("pool-backward", dict(backward, index=1))
        self.log.append("setup", {"host": "private"})
        self.log.append("pool-backward", backward)
        self.log.append("pool-forward", forward)
        self.log.append("pool-backward", dict(backward, timings={"backward_ready_s": [.1, .2]}))
        self.log.append("pool-forward", dict(forward, id=2))
        for _ in range(2):
            self.log.append("pool-backward", dict(backward, id=2))
        self.log.append("pool-forward", dict(forward, id=3, calls=[dict(call, start=1)]))
        self.log.append("pool-forward", dict(forward, id=4, logical_batch=9))
        result = report(self.root)["native"]
        self.assertEqual(result["invalid_forwards"], 2)
        self.assertEqual((result["unmatched_backwards"], result["duplicate_backwards"]), (2, 1))
        worker = result["ranks"][1]
        self.assertEqual(worker["worker_backward"], dict(verified=0, no_ticket=0, incomplete=2, missing=1))
        self.assertIsNone(worker["absolute_gap_ms_per_logical_call"]["median"])
        self.assertIsNone(result["backward_join_ms"]["median"])

    def test_ambiguous_ids_are_excluded_and_layout_only_has_no_timing(self):
        workers = [dict(rank=1, ticket=3)]
        call = dict(start=0, sizes=[2, 1], layouts=dict(workers=workers))
        forward = dict(id=1, logical_batch=3, calls=[call])
        self.log.append("pool-forward", forward)
        self.log.append("pool-forward", forward)
        self.log.append("pool-forward", dict(forward, id=2))
        self.log.append("pool-backward", dict(id=2, index=0,
                        layouts=dict(workers=[dict(workers[0], gradient_seeds=[{"shape": [1]}])])))
        native = report(self.root)["native"]
        self.assertEqual((native["logical_calls"], native["invalid_forwards"], native["rows"]), (1, 2, 3))
        self.assertEqual(native["ranks"][1]["worker_backward"]["verified"], 1)
        self.assertIsNone(native["ranks"][1]["absolute_gap_ms_per_logical_call"]["median"])

    def test_recomputation_uses_backward_by_call_without_inflating_work(self):
        chunks = [[5], [2, 1]]
        call = dict(start=0, sizes=[5, 3], physical_calls=chunks,
                    replay=dict(captured=chunks, recomputed=[[0], []]))
        self.log.append("pool-forward", dict(id=4, logical_batch=16, calls=[call, dict(call, start=8)]))
        for index, actual in [(1, [[0], [2, 0]]), (0, chunks)]:
            self.log.append("pool-backward", dict(id=4, index=index,
                            replay=dict(captured=chunks, recomputed=actual)))
        self.log.append("pool-forward", dict(id=5, logical_batch=2, calls=[dict(start=0, sizes=[1, 1])]))
        self.log.append("pool-backward", dict(id=5, index=0, replay=None))
        data = report(self.db)["native"]
        self.assertEqual((data["rows"], data["logical_calls"], data["physical_calls"]), (18, 2, 3))
        local, worker = data["ranks"]
        self.assertEqual((local["rows"], local["physical_calls"], local["row_share"]), (11, 3, 11/18))
        self.assertEqual((worker["rows"], worker["physical_calls"]), (7, 5))
        self.assertEqual((local["recomputed_calls"], local["recomputed_rows"]), (1, 5))
        self.assertEqual((worker["recomputed_calls"], worker["recomputed_rows"]), (3, 5))
        self.assertEqual(worker["replay"], dict(verified=2, missing=0, incomplete=0))

    def test_unobserved_replay_and_invalid_blocks_do_not_become_zero_work(self):
        chunks = [[2], [1]]
        call = dict(start=0, sizes=[2, 1], physical_calls=chunks, replay=dict(captured=chunks))
        def record(i, captured, parts):
            self.log.append("pool-forward", dict(id=i, logical_batch=3, calls=[call]))
            self.log.append("pool-backward", dict(id=i, index=0,
                            replay=dict(captured=captured, recomputed=parts)))
        record(1, chunks, [[0], [True]])
        local, worker = report(self.db)["native"]["ranks"]
        self.assertEqual((local["recomputed_calls"], local["recomputed_rows"]), (0, 0))
        self.assertIsNone(worker["recomputed_calls"])
        self.assertEqual(worker["replay"]["incomplete"], 1)
        record(2, [[1, 1], [1]], chunks)
        record(3, chunks, [[1], []])
        record(4, chunks, chunks)
        self.log.append("pool-backward", dict(id=4, index=0))
        self.log.append("pool-forward", dict(id=5, logical_batch=1, calls=[
            dict(start=0, sizes=[1], physical_calls=[[1]], replay=dict(captured=[[1]], recomputed=[[0]]))]))
        local, worker = report(self.db)["native"]["ranks"]
        self.assertEqual(local["replay"], dict(verified=1, missing=1, incomplete=3))
        self.assertEqual(worker["replay"], dict(verified=0, missing=0, incomplete=4))
        for rank in (local, worker):
            self.assertIsNone(rank["recomputed_calls"])
            self.assertIsNone(rank["recomputed_rows"])

    def test_prepared_excludes_discarded_records_and_probe(self):
        ranks = [dict(count=5, physical_calls=[2, 2, 1], gradient_delivery_s=.125),
                 dict(count=3, physical_calls=[2, 1], gradient_delivery_s=.25)]
        row = dict(step=1, shards=[5, 3], images=80, ranks=ranks, sync_wait_s=.12, loss=17.234567,
                   names=["private", "secret"])
        for stream in ("probe-step", "discarded-steps", "steps"):
            self.log.append(stream, row)
        self.log.append("steps", dict(row, step=2, shards=[7, 1]))
        for action in ("trial", "accept", "trial", "rollback", "pressure_observed"):
            self.log.append("balance", dict(action=action))
        self.log.append("discarded-balance", dict(action="trial"))
        result = report(self.root)
        self.assertIsNone(result["native"])
        self.assertFalse(any(s in json.dumps(result) for s in ("private", "secret", "17.234567")))
        data = result["prepared"]
        self.assertEqual((data["steps"], data["invalid_steps"], data["rows"]), (1, 1, 8))
        self.assertEqual([r["physical_calls"] for r in data["ranks"]], [3, 2])
        self.assertEqual(data["ranks"][1]["delivery"]["worker_minus_local_ms"]["median"], 125)
        self.assertEqual(data["delivery_spread_ms"]["median"], 125)
        self.assertEqual(data["balance"], dict(trial=2, accept=1, rollback=1))
        self.log.append("steps", dict(step=2, shards=[1, 1], ranks=[dict(count=1), dict(count=1)]))
        partial = report(self.root)["prepared"]
        self.assertIsNone(partial["ranks"][0]["physical_calls"])
        self.assertIsNone(partial["delivery_spread_ms"]["p95"])
        self.assertEqual(partial["join_ms"]["observed"], 1)

    def test_no_evidence_and_missing_file_do_not_create_measurements(self):
        self.log.append("steps", dict(step=1, batch_images=3))
        self.assertEqual(report(self.root), dict(native=None, prepared=None, unreadable_records=0))
        missing = self.root / "private.db"
        run = subprocess.run([sys.executable, "-BS", "-m", "lulouchi.misc.contribution", str(missing)],
                             capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertNotIn("private", run.stdout + run.stderr)
        self.assertFalse(missing.exists())
