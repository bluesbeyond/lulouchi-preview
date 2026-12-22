"""Regression tests for explicit layouts, launch context and repeat preparation."""
import contextlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

import torch

from lulouchi.core.job import _run, probe, ProbeBudgetExpired
from lulouchi.core.probe_policy import POLICY, probe_strategy, choose_layout
from lulouchi.fixed_training import input_digest, update_audit, ProbeCeilingExceeded
from lulouchi.monitoring.metrics_log import MetricsLog
from lulouchi.monitoring.probe import view
from lulouchi.prepare.node_setup import fingerprint
from lulouchi.prepare.project import Project
from lulouchi.prepare.qualification import measured_shards
from lulouchi.prepare.session import launch
from lulouchi.train_preflight import check
from lulouchi.train_clean_node import disk_cache, sustained_cpu, cpu_advice


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.log = MetricsLog(self.root / "training.sqlite3")
        self.config = self.root / "job.toml"
        self.config.write_text(f'[cluster]\nworkers=[]\n[prepare]\nworkspace="{self.root}/store"\n'
                               'code="code"\ndataset="images"\n')
        self.cfg = dict(names=["c", "f", "e"], peers=[], initial_shards=[560,480,240],
                        initial_micro=[280,240,120], micro_limits=dict(c=288,f=240,e=176),
                        probe_policy=POLICY, require_shard_probe=True, physical_memory_target=.60,
                        probe=dict(seconds=600, windows=2, sample_offsets=[0,250000],
                                   candidates=[dict(shards=s, microbatches=[i//2 for i in s])
                                               for s in ([560,464,256], [576,448,256], [528,480,272],
                                                         [512,448,320], [512,432,336])]))
        self.group = Mock(members=[dict(samples=500000)])
        self.group.local.model = torch.nn.Linear(1, 1)
        self.group.clear_trial_cache.return_value = []

    def test_default_managed_and_cloud_job_locations(self):
        from lulouchi.prepare.workspace import job_state, sync_risk
        location = self.root / "Documents"
        location.mkdir()
        config = location / "example.toml"
        config.write_text('[cluster]\nworkers=[]\n[prepare]\ncode="code"\ndataset="images"\n')
        messages = io.StringIO()
        with patch("pathlib.Path.home", return_value=self.root), contextlib.redirect_stderr(messages):
            project = Project(config)
            base = self.root / "workspace/lulouchi"
            self.assertEqual(project.workspace, base / "objects")
            self.assertTrue(project.state.is_relative_to(base / ".jobs"))
            self.assertEqual(job_state(config), project.state)
            self.assertIn("iCloud", messages.getvalue())
            self.assertFalse((location / ".lulouchi").exists())
            (self.root / "workspace").symlink_to(location)
            self.assertTrue(sync_risk(self.root / "workspace" / "folder"))
            with self.assertRaisesRegex(ValueError, "Default workspace"):
                Project(config)

    def test_workspace_never_reads_cloud_payloads(self):
        from lulouchi.prepare.workspace import inspect_path
        folder = self.root / "cloud"
        folder.mkdir()
        (folder / "placeholder").write_bytes(b"abc")
        (folder / "link").symlink_to(self.root)
        with patch("lulouchi.prepare.workspace.dataless", side_effect=lambda info: info.st_size == 3), \
             patch("pathlib.Path.open", side_effect=AssertionError("payload opened")):
            result = inspect_path(folder, scan=True)
        self.assertEqual((result["placeholders"], result["placeholder_bytes"], result["skipped_links"]), (1,3,1))
        with patch("lulouchi.prepare.node_setup.dataless", return_value=True), \
             patch("os.walk", side_effect=AssertionError("entered dataless directory")):
            with self.assertRaisesRegex(ValueError, "Cloud placeholder"):
                fingerprint(folder)

    def test_no_automatic_settings_or_overwrite(self):
        from lulouchi.__main__ import main
        path = self.root / "local-job"
        with patch("subprocess.run", side_effect=AssertionError("external command")), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            main(["prepare","workspace","--create-local",str(path)])
            self.assertTrue(path.is_dir())
            for dest in (path, self.root / "Desktop" / "training"):
                with self.assertRaises(SystemExit):
                    main(["prepare","workspace","--create-local",str(dest)])
            self.assertFalse((self.root / "Desktop").exists())

    def test_fit_comparison_requires_equal_work(self):
        from lulouchi.reports import inspect_run as reader
        paths = [self.root / "baseline", self.root / "pair"]
        session = dict(manifest="data", code_digest="source", env_key="same", seed=197,
                       workload={}, initial_shards=[2])
        row = dict(step=1, images=2, sample_start=0, sample_stop=2, loss_units=2,
                   loss=3., sync_wait_s=.25, step_s=1., shards=[2],
                   ranks=[dict(count=2,sample_start=0,sample_stop=2)])
        streams = dict(steps=[(10.,row)], setup=[(0.,dict(members=[dict(model="m",samples=2)]))],
                       state=[(10.,dict(phase="complete",result=dict(train_s=1.)))], elastic=[], recovery=[])
        for run in paths:
            (run / "fit-checkpoints").mkdir(parents=True)
            (run / "session.json").write_text(json.dumps(session))
            (run / "timing.json").write_text(json.dumps(dict(total_process_s=2.,attempts=1,exit_code=0)))
            (run / "last.pt").write_bytes(b"ok")
            sha = reader.digest(run / "last.pt")
            (run / "fit-checkpoints/checkpoints.json").write_text(json.dumps(
                dict(generations=[dict(step=1,cursor=2,sha256=sha)])))
        with patch.object(reader, "fixed_rows", side_effect=lambda run, key: streams[key]):
            self.assertEqual(reader.compare_fit(paths)["fits"][1]["training_speedup"],1.)
            (paths[1] / "session.json").write_text(json.dumps(dict(session, seed=2)))
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                reader.compare_fit(paths)
            row["ranks"][0].update(sample_start=1)
            with self.assertRaisesRegex(ValueError, "Rank coverage"):
                reader.compare_fit(paths)

    def step(self, *_):
        shards, micro, _ = self.group.configure.call_args.args
        ranks = [dict(count=count, physical_calls=[min(limit, count-j) for j in range(0,count,limit)],
                      loader_wait_s=.01, mps_forward_s=.5, mps_backward_s=.2, system_peak_bytes=10,
                      gradient_delivery_s=.8+i*.02,
                      memory=dict(physical_free_fraction=.45, driver_bytes=2, allocator_budget_bytes=10))
                 for i,(count,limit) in enumerate(zip(shards,micro))]
        return dict(step_s=1 if shards[0]==576 else 1.2, ranks=ranks, sync_wait_s=.04)

    def test_generated_elastic_source_has_bounded_qualification(self):
        from lulouchi.prepare.cases import configure
        args = SimpleNamespace(worker=[("192.0.2.2","192.0.2.1",sys.executable),
                                       ("192.0.2.3","192.0.2.1",sys.executable)],
                               workspace=self.root,base_python=Path(sys.executable),
                               interface="bridge0",ssh_config=None)
        with patch("lulouchi.prepare.cases.write") as write, \
             patch("pathlib.Path.mkdir"), patch("shutil.copyfile"):
            configure(args)
        source = write.call_args.args[1]
        self.assertEqual(source["workload"]["dataset"], "repeated_dataset")
        self.assertEqual(source["probe"]["strategy"], "layouts")
        self.assertEqual(source["probe"]["refinements"], 0)
        self.assertEqual(len(source["probe"]["candidates"]), 3)
        self.assertEqual(source["probe"]["seconds"], 120)

    def test_six_pairs_without_expansion(self):
        self.log.append("state", dict(action="probe", phase="running"))
        with patch("lulouchi.core.job.update", side_effect=self.step), contextlib.redirect_stderr(io.StringIO()) as out:
            result = probe(self.group, self.cfg, self.log, None)
        self.assertIn("planned_steps=48", out.getvalue())
        self.assertEqual(result["shards"], [576,448,256])
        self.assertEqual(result["microbatches"], [288,224,128])
        self.assertEqual(len(self.log.latest("probe-step")), 48)
        trials = self.log.latest("trials")
        self.assertEqual(len(trials), 6)
        self.assertTrue(all(t["replicates"]==6 and len(t["rank_profiles"])==3 for t in trials))
        self.assertEqual(self.log.latest("micro-trials"), [])
        self.assertEqual(view(self.config, self.root)["progress"]["completed_steps"], 48)
        self.assertTrue(measured_shards(self.cfg, dict(result,shard_probe=dict(splits=[t["shards"] for t in trials]))))

    def test_rejection_does_not_publish_an_incomplete_layout(self):
        def step(*args):
            if self.group.configure.call_count == 2:
                raise ProbeCeilingExceeded("worker", ranks=[2])
            return self.step(*args)
        with patch("lulouchi.core.job.update", side_effect=step), contextlib.redirect_stderr(io.StringIO()):
            probe(self.group, self.cfg, self.log, lambda: None)
        self.assertEqual(self.log.latest("probe-rejection")[0]["ranks"], [2])
        self.assertEqual([t["trial"] for t in self.log.latest("trials")], [2,3,4,5,6])

    def test_auto_and_explicit_calibration(self):
        table = self.cfg["probe"]["candidates"]
        for options in (dict(strategy="calibrate"), dict(refinements=1)):
            self.assertEqual(probe_strategy(options, table), "calibrate")
        self.assertEqual(probe_strategy({}, table[:1]), "calibrate")
        self.assertEqual(probe_strategy(dict(strategy="layouts", refinements=1), table), "layouts")
        with self.assertRaises(ValueError):
            probe_strategy(dict(strategy="auto-magic"), table)

    def test_legacy_preferences_only_use_qualified_layouts(self):
        base = dict(shards=[2, 3],images_s=10.,root_wait_s=.2,arrival_gap_s=.3,
                    physical_used_fraction=[.5,.5],max_physical_used_fraction=[.5,.5])
        close = dict(base,images_s=9.,physical_used_fraction=[.59,.57],max_physical_used_fraction=[.6,.58])
        unsafe = dict(close,images_s=12.,arrival_gap_s=0.,max_physical_used_fraction=[.61,.58])
        trials = [base, close, unsafe]
        self.assertEqual(choose_layout(trials,.60,0,"throughput")["images_s"],10.)
        self.assertEqual(choose_layout(trials,.60,0,"memory_and_arrival")["images_s"],9.)
        with self.assertRaises(ValueError):
            choose_layout(trials,None,0,"memory_and_arrival")

    def test_bounded_refinement_after_explicit_trials(self):
        self.cfg["probe"].update(strategy="layouts", refinements=1)
        with patch("lulouchi.core.job.update", side_effect=self.step), contextlib.redirect_stderr(io.StringIO()):
            probe(self.group, self.cfg, self.log, None)
        trials = self.log.latest("trials")
        self.assertEqual(len(trials),7)
        self.assertEqual(trials[-1]["origin"],"refinement")
        self.assertEqual(sum(trials[-1]["shards"]),1280)

    def test_budget_failure_and_transport_timeout_are_distinct(self):
        for exc, kind in ((TimeoutError("socket"), "link"), (ProbeBudgetExpired("budget"), "probe_budget")):
            with patch("lulouchi.train_preflight.check"), patch("lulouchi.core.job.thermal_pressure",
                    return_value="nominal"), patch("lulouchi.metal.metal_failures", side_effect=exc):
                with self.assertRaises(type(exc)):
                    _run("probe", self.root, self.cfg)
            self.assertEqual(self.log.latest("state", 1)[0]["failure_kind"], kind)
        self.assertEqual(self.log.latest("probe-timeout")[0]["last_progress"]["stage"], "setup")
        self.assertTrue(view(self.config,self.root)["budget_expired"])

    def test_deadline_survives_lost_alarm_and_rejects_late_update(self):
        import signal
        self.assertFalse(issubclass(ProbeBudgetExpired, OSError))
        before = signal.getsignal(signal.SIGALRM)
        self.group.members = [dict(samples=500000, probe_policy=POLICY)] * 3
        self.group.prime_loaders.return_value = []
        clock = [0.]
        def step(*args):
            clock[0] += 3
            return self.step(*args)
        self.cfg["probe"]["seconds"] = 1
        with patch("lulouchi.train_preflight.check"), patch("lulouchi.core.job.thermal_pressure",
                return_value="nominal"), patch("lulouchi.metal.metal_failures"), \
                patch("lulouchi.core.job.prevent_idle_sleep", return_value=contextlib.nullcontext()), \
                patch("lulouchi.core.job.ActiveGroup", return_value=self.group), \
                patch("time.monotonic", side_effect=lambda: clock[0]), patch("signal.setitimer"), \
                patch("lulouchi.core.job.update", side_effect=step) as updates, \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(ProbeBudgetExpired):
                _run("probe", self.root, self.cfg)
        self.assertEqual(updates.call_count, 1)
        self.assertEqual(self.log.latest("state", 1)[0]["failure_kind"], "probe_budget")
        self.assertEqual(signal.getsignal(signal.SIGALRM), before)
        self.assertFalse(self.log.latest("trials"))
        self.assertFalse((self.root / "selection.json").exists())

    def test_all_layouts_above_ceiling_is_a_resource_failure(self):
        self.group.members = [dict(samples=500000, probe_policy=POLICY)] * 3
        self.group.prime_loaders.return_value = []
        with patch("lulouchi.train_preflight.check"), patch("lulouchi.core.job.thermal_pressure",
                return_value="nominal"), patch("lulouchi.metal.metal_failures", return_value=lambda: None), \
                patch("lulouchi.core.job.prevent_idle_sleep", return_value=contextlib.nullcontext()), \
                patch("lulouchi.core.job.ActiveGroup", return_value=self.group), \
                patch("lulouchi.core.job.update", side_effect=ProbeCeilingExceeded("cap", ranks=[1])), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "per-node memory ceiling"):
                _run("probe", self.root, self.cfg)
        self.assertEqual(self.log.latest("state", 1)[0]["failure_kind"], "resource")
        self.assertEqual([r["ranks"] for r in self.log.latest("probe-rejection")], [[1]] * 6)
        self.assertFalse((self.root / "selection.json").exists())

    def test_only_complete_windows_can_survive_a_budget_cutoff(self):
        self.group.members = [dict(samples=500000, probe_policy=POLICY)]*3
        self.group.prime_loaders.return_value = []
        def step(*args):
            if self.group.configure.call_count == 6:
                raise ProbeBudgetExpired("budget")
            return self.step(*args)
        with patch("lulouchi.train_preflight.check"), patch("lulouchi.core.job.thermal_pressure",
                return_value="nominal"), patch("lulouchi.metal.metal_failures"), \
                patch("lulouchi.core.job.prevent_idle_sleep", return_value=contextlib.nullcontext()), \
                patch("lulouchi.core.job.ActiveGroup",return_value=self.group), \
                patch("lulouchi.core.job.update",side_effect=step), contextlib.redirect_stderr(io.StringIO()):
            _run("probe", self.root, self.cfg)
        plan = json.loads((self.root/"selection.json").read_text())
        self.assertTrue(plan["shard_probe"]["timed_out"])
        self.assertEqual(len(plan["shard_probe"]["splits"]),2)
        self.assertEqual(self.log.latest("probe-timeout")[0]["last_progress"]["window"], 2)

    def test_incremental_and_forced_content_scan(self):
        images = self.root / "images"
        images.mkdir()
        for name in ("x","y"):
            (images/name).write_bytes(b"abc")
        workspace = self.root / "managed"
        counts = {}
        def scan(full=False):
            return fingerprint(images,workspace=workspace,counts=counts,verify_content=full)
        first = scan()
        self.assertEqual(counts["hashed"],2)
        self.assertEqual(scan(),first)
        self.assertEqual(counts["reused"],2)
        path = images/"x"
        stamp = path.stat().st_mtime_ns
        tmp = images/"new"
        tmp.write_bytes(b"def")
        os.utime(tmp, ns=(stamp,stamp))
        tmp.replace(path)
        self.assertNotEqual(scan(),first)
        self.assertEqual(counts["hashed"],1)
        self.assertEqual(scan(True),fingerprint(images))
        self.assertEqual(counts["reused"],0)
        path.unlink()
        self.assertEqual(scan(),fingerprint(images))

    def test_snapshot_reuse_across_projects_and_staged_corruption(self):
        p = Project(self.config)
        with self.assertRaisesRegex(ValueError,"prepare sync"):
            p.record_for("sync")
        for name in ("code","images"):
            (self.root/name).mkdir()
            (self.root/name/"sample").write_text(name)
        original = p.sync()
        self.config.with_name("pair.toml").write_text(self.config.read_text())
        other = Project(self.config.with_name("pair.toml"))
        self.assertEqual(other.sync(),original)
        receipt = other.record_for("sync")["verification"]["dataset"]
        self.assertEqual(receipt["nodes"]["local"]["reused"],1)
        self.assertEqual(receipt["source"]["reused"],1)
        (Path(original["dataset"]["path"])/"sample").write_text("corrupt")
        with self.assertRaisesRegex(ValueError,"failed during stage"):
            other.sync()

    def test_prepared_elastic_uses_its_own_model(self):
        code = self.root/"prepared"
        code.mkdir()
        (self.root/"model.py").write_text("raise RuntimeError('wrong module')")
        (code/"model.py").write_text("origin='prepared'")
        # Exercise the actual Python flags and module lookup with a tiny launch fixture.
        job = code/"lulouchi"/"core"
        job.mkdir(parents=True)
        (job.parent/"__init__.py").touch()
        (job/"__init__.py").touch()
        (job/"job.py").write_text("import model, sys\nprint(sys.argv[1],model.origin)")
        with patch.dict(os.environ, PYTHONPATH=str(self.root)):
            result, _ = launch(dict(runtime=sys.executable,code_dir=str(code)), "elastic", self.root, False)
        self.assertEqual(result.returncode,0)
        self.assertEqual((self.root/"coordinator.log").read_text().strip(),"elastic prepared")

    def test_transient_interpreter_requires_an_entire_clean_retry(self):
        def sample(block=False):
            processes = [dict(role="Python interpreter",pid=8,allowed=False)] if block else []
            return dict(processes=processes, swapins=1, swapouts=0)
        def report(block):
            return json.dumps(dict(host="node", ready=not block, samples=[sample(),sample(block),sample()],
                                  reasons=["PID 8 Python interpreter present during sampling"] if block else []))
        with patch("subprocess.check_output", side_effect=[report(True),report(False)]):
            result = check(self.config)
            self.assertTrue(result["ready"])
            self.assertFalse(result["previous_window"][0]["ready"])
        with patch("subprocess.check_output", side_effect=[report(True),report(True)]):
            with self.assertRaisesRegex(RuntimeError,"Preflight blocked"):
                check(self.config)

    def test_purge_requires_evidence_and_never_escalates(self):
        gib = 2**30
        base = dict(pressure=1, physical_free_bytes=30*gib, inactive_bytes=28*gib,
                    file_backed_bytes=20*gib, swapins=0, swapouts=0, processes=[])
        sample = Mock(return_value=dict(base, physical_free_bytes=38*gib))
        with patch("subprocess.run") as run:
            for change, reason in ((dict(physical_free_bytes=48*gib),"headroom"),
                                   (dict(file_backed_bytes=0),"insufficient_cache_evidence"),
                                   (dict(inactive_bytes=0),"insufficient_cache_evidence"),
                                   (dict(pressure=2),"guard"),(dict(swapins=1),"guard"),
                                   (dict(physical_free_bytes=20*gib),"guard"),
                                   (dict(processes=[dict(allowed=False)]),"busy")):
                result = disk_cache([base,dict(base,**change)],100*gib,0,.60,"auto",sample)
                self.assertEqual(result["status"],reason)
            self.assertEqual(disk_cache([base,base],100*gib,0,.60,"off",sample)["status"],"disabled")
            run.assert_not_called()
            run.return_value = SimpleNamespace(returncode=0, stderr="")
            result = disk_cache([base,base],100*gib,0,.60,"auto",sample)
            self.assertEqual(run.call_args.args[0],["/usr/sbin/purge"])
            self.assertEqual(run.call_count,1)
            self.assertEqual(result["free_change_bytes"],8*gib)
            self.assertLess(result["after"]["physical_free_bytes"],result["requested_free_bytes"])
            run.return_value = SimpleNamespace(returncode=1, stderr="Operation not permitted")
            self.assertEqual(disk_cache([base,base],100*gib,0,.60,"auto",sample)["status"],"permission_denied")
            run.side_effect = PermissionError()
            self.assertEqual(disk_cache([base,base],100*gib,0,.60,"auto",sample)["status"],"unavailable")

    def test_system_cpu_is_advisory_with_one_bounded_retry(self):
        def record(cpu):
            samples = [dict(at=i*4, processes=[],swapins=1,swapouts=0,
                            cpu_consumers=[dict(pid=12,executable="mds",cpu_pct=110.)]) for i in range(3)]
            summary = sustained_cpu(samples)
            for item in summary:
                item["advice"] = cpu_advice(item["executable"])
            return json.dumps(dict(ready=True,reasons=[],samples=samples,
                                   idle_window=dict(system_cpu_pct=cpu),cpu_advisory=summary))
        with patch("time.sleep"), patch("subprocess.check_output", side_effect=[
                record([35,60]), record([63,51]),record([27,34]),record([65,68]),record([61,72])
                ]) as call, contextlib.redirect_stderr(io.StringIO()) as messages:
            self.assertTrue(check(self.config)["ready"])
            self.assertEqual(call.call_count,1)
            self.assertTrue(check(self.config)["ready"])
            self.assertNotIn("mds",messages.getvalue())
            self.assertTrue(check(self.config)["ready"])
            self.assertIn("Spotlight",messages.getvalue())
            self.assertEqual(call.call_count,5)

    def test_numerics_audit_preserves_gradients_and_buffers(self):
        layer = torch.nn.BatchNorm1d(3)
        x = torch.arange(12.).view(4,3)
        layer(x).sum().backward()
        grad = layer.bias.grad.clone()
        count = layer.num_batches_tracked.item()
        self.assertNotEqual(input_digest(x),input_digest(x.flip(0)))
        result = update_audit(layer,{"bn":layer})
        self.assertGreater(result["gradient_l2"],0)
        self.assertEqual(count,layer.num_batches_tracked.item())
        self.assertTrue(torch.equal(grad,layer.bias.grad))
        layer.running_mean.add_(1)
        self.assertNotEqual(result["bn_buffers_sha256"],update_audit(layer,{"bn":layer})["bn_buffers_sha256"])
