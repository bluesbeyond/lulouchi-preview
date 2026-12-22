from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import os
import time

from lulouchi.core.torch import _ParallelModel
from lulouchi.physical_memory import PhysicalMemory
from lulouchi.train_memory import sample, physical_margins


def snapshot(host, occupied, total=1000):
    row = dict(host=host, boot_id='boot', at=time.time(), tensor_bytes=80, physical_bytes=total, physical_free_bytes=total-occupied,
               physical_free_fraction=(total-occupied)/total, pressure=1, thermal='nominal',
               vm_pages={'Swapins': 0, 'Swapouts': 0}, driver_bytes=100, process_bytes=120, allocator_budget_bytes=500)
    physical_margins(row, .7, .2)
    return row


class PhysicalTest(TestCase):
    def setUp(self):
        self.pool = SimpleNamespace(nodes=[dict(host='a'), dict(host='b')])
        self.policy = PhysicalMemory(self.pool, .70)

    def feed(self, n, a, b, end=False):
        return self.policy.observe([snapshot('a', a), snapshot('b', b)], n, step_complete=end)

    def test_host_local_backoff_and_recovery(self):
        for i in range(5):
            a,b=self.feed(i, 700 if i%2==0 else 630, 700 if i%2 else 640)
            self.assertEqual(a['memory_action'], 'lower' if i==4 else 'hold')
            self.assertNotEqual(b['memory_action'], 'lower')
        self.assertEqual(self.feed(6, 500, 640)[0]['memory_action'],'lower')
        self.policy.acknowledge('a')
        for i in range(5):
            self.feed(7+i, 660+i, 620)
            a,b=self.feed(7.5+i, 600, 600, True)
            self.assertEqual(a['recovery_margin_bytes'],36 if i==4 else 0)
        self.assertEqual(a['memory_action'],'stable')

    def test_continuous_or_short(self):
        self.feed(0, 710, 700)
        a,b=self.feed(3, 690, 721)
        self.assertEqual((a['memory_action'],b['memory_action']),('hold','lower'))
        self.assertEqual(b['memory_action_reason'], 'sustained_target_crossing')

    def test_recover_only_after_entire_clean_steps(self):
        for j in range(5):
            self.feed(j, 630, 640, True)
        self.feed(6, 715, 635)
        for j in range(5):
            a,b=self.feed(7+j, 630, 640, True)
            self.assertEqual(a['recovery_margin_bytes'],0)
            self.assertGreater(b['recovery_margin_bytes'],0)
        self.assertEqual(self.feed(14, 640, 630, True)[0]['recovery_margin_bytes'],60)

    def test_hard_guards(self):
        self.feed(0, 620, 630)
        for changes in [dict(pressure=2),dict(thermal='serious'),
                        dict(vm_pages={'Swapins':0,'Swapouts':1}),dict(physical_bytes=900)]:
            with self.assertRaises(RuntimeError):
                self.policy.observe([snapshot('a', 500),snapshot('b',500)|changes],1)
        with self.assertRaises(RuntimeError):
            self.policy.observe([snapshot('b', 500)],2)
        with self.assertRaises(RuntimeError):
            snapshot('b',800)
        with self.assertRaises(ValueError):
            PhysicalMemory(self.pool,.8,.2)

    def test_dynamic_free_and_allocator(self):
        with patch('lulouchi.train_memory.counters') as counters, patch('torch.mps') as mps, \
                patch.dict(os.environ, {'PYTORCH_MPS_HIGH_WATERMARK_RATIO':'1'}):
            mps.driver_allocated_memory.return_value=100
            mps.recommended_max_memory.return_value=1000
            caps=[]
            for taken in [500,620,705,510]:
                counters.return_value.read.return_value=snapshot('a',taken)
                r=sample(physical_target=.7,stop_free=.2)
                self.assertEqual(r['physical_margin_bytes'],700-taken)
                caps.append(r['allocator_budget_bytes'])
            self.assertEqual(caps,[400,280,195,390])
            self.assertTrue(all(0<call.args[0]<=1 for call in mps.set_per_process_memory_fraction.call_args_list))
            with patch.dict(os.environ, {'PYTORCH_MPS_HIGH_WATERMARK_RATIO':'0.2'}):
                self.assertEqual(sample(physical_target=.7)['allocator_budget_bytes'],200)
            with self.assertRaises(ValueError):
                sample(.5, physical_target=.7)

    def test_pool_arguments_and_worker_receipt(self):
        seen=[]
        def worker(msg):
            seen.append(msg)
            return snapshot('b', 650) | dict(poll_id=msg["poll_id"], at=time.time()+30)
        with ThreadPoolExecutor(1) as exe, patch('lulouchi.train_memory.sample', return_value=snapshot('a',500)) as local:
            self.pool._executor=exe
            self.pool._peers=[SimpleNamespace(call=worker)]
            self.pool.memory_stats=lambda **kw:_ParallelModel.memory_stats(self.pool,**kw)
            monitor=_ParallelModel.physical_memory(self.pool,target=.7)
            self.assertEqual([r['physical_margin_bytes'] for r in monitor.sample()],[200,50])
            self.assertEqual(local.call_args.kwargs['physical_target'],.70)
            self.assertEqual(seen[-1]['physical_target'],.70)
            self.assertEqual(seen[-1]['stop_free'],.20)
            self.pool.memory_stats()
            self.assertNotIn('physical_target',seen[-1])
            self.assertNotIn('previous_reserve', seen[-1])
            local.return_value = snapshot('a', 500) | dict(pending_driver_bytes=0, allocator_budget_bytes=400)
            with self.assertRaisesRegex(RuntimeError, "reserve receipt"):
                monitor.sample()  # The worker omitted its required follow-up receipt.
            self.assertFalse(monitor.latest)

    def test_legacy_readings_hold_until_driver_growth_is_accounted_for(self):
        self.feed(0, 600, 650)
        for n in (1, 2):
            b = snapshot("b", 650) | dict(driver_bytes=175)
            self.policy.observe([snapshot("a", 600), b], n)
            self.assertEqual((b["pending_driver_bytes"], b["planning_margin_bytes"]), (75, -25))
            self.assertEqual(b["memory_action"], "hold")
        b = self.feed(3, 600, 650)[1]
        self.assertEqual((b["pending_driver_bytes"], b["planning_margin_bytes"]), (0, 50))
        with self.assertRaisesRegex(RuntimeError, "pending driver"):
            self.policy.observe([snapshot("a", 600), snapshot("b", 650) | dict(driver_bytes=250)], 4)

    def test_lagging_free_pages_do_not_fund_the_next_allocation(self):
        # Run the controller and worker poll sequentially with independent counters.
        def worker(msg):
            return dict(sample(physical_target=msg["physical_target"], stop_free=msg["stop_free"],
                               previous_reserve=msg.get("previous_reserve")), poll_id=msg["poll_id"])

        self.pool._executor = SimpleNamespace(submit=lambda fn, arg: SimpleNamespace(result=lambda: fn(arg)))
        self.pool._peers = [SimpleNamespace(call=worker)]
        self.pool.memory_stats = lambda **kw: _ParallelModel.memory_stats(self.pool, **kw)
        policy = PhysicalMemory(self.pool, .70, window=3, hits=2)
        with patch("lulouchi.train_memory.counters") as counters, patch("torch.mps") as mps, \
                patch.dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO="1"):
            mps.recommended_max_memory.return_value = 1000
            mps.current_allocated_memory.return_value = 80

            def poll(driver, occupied=640, done=False):
                counters.return_value.read.side_effect = [
                    snapshot("a", 510), snapshot("b", occupied) | dict(inactive_bytes=250)]
                mps.driver_allocated_memory.side_effect = [100, driver]
                a, b = policy.sample(step_complete=done)
                self.assertEqual((a["allocator_budget_bytes"], a["memory_action"]), (390, "stable"))
                self.assertEqual(mps.set_per_process_memory_fraction.call_args.args, (b["allocator_budget_bytes"]/1000,))
                return b

            self.assertEqual(poll(100)["allocator_budget_bytes"], 260)
            self.assertEqual(poll(140)["pending_driver_bytes"], 40)
            b = poll(180)
            self.assertEqual((b["physical_free_bytes"], b["physical_margin_bytes"]), (360, 60))
            self.assertEqual((b["pending_driver_bytes"], b["planning_margin_bytes"]), (80, -20))
            self.assertEqual((b["allocator_budget_bytes"], b["memory_action"]), (260, "hold"))
            self.assertEqual(b["memory_action_reason"], "pending_driver_growth")
            self.assertEqual(poll(180)["memory_action"], "lower")
            self.assertEqual(policy.adjust([4, 3], item_bytes=[25, 25]), [4, 2])
            for occupied, pending in [(690, 30), (720, 0)]:
                b = poll(180, occupied)
                self.assertEqual((b["pending_driver_bytes"], b["planning_margin_bytes"]), (pending, -20))
            # A driver release can precede the rise in free pages. Do not keep
            # that temporarily low budget forever or exceed the original cap.
            self.assertEqual(poll(100, 720)["allocator_budget_bytes"], 180)
            policy.acknowledge("b")
            for _ in range(5):
                b = poll(100, 550, done=True)
                self.assertEqual((b["allocator_budget_bytes"], b["pending_driver_bytes"]), (260, 0))
            self.assertEqual(policy.adjust([4, 2], item_bytes=[25, 25]), [4, 3])
            # Even after replacing the policy, reaching the original hard cap
            # must stop before a larger allocation fraction can be installed.
            policy = PhysicalMemory(self.pool, .70)
            mps.set_per_process_memory_fraction.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "no safe reserve"):
                poll(260, 550)
            mps.set_per_process_memory_fraction.assert_called_once_with(.39)

    def test_five_steps_to_restore_only_affected_machine(self):
        pair = [7, 5]
        for j in range(3):
            self.feed(j, 540, 703)
        self.assertEqual(self.policy.adjust(pair, item_bytes=[40,50]), [7,4])
        for j in range(5):
            self.feed(4+j, 540, 665, True)
        self.assertEqual(self.policy.adjust([7,4],item_bytes=[40,50]), [7,4])
        for j in range(5):
            self.feed(10+j, 540, 610, True)
            self.assertEqual(self.policy.adjust([7,4],item_bytes=[40,50]), [7, 5 if j==4 else 4])
        self.assertEqual(self.policy.adjust(pair,item_bytes=[40,50]),pair)

    def test_minimum_does_not_modify_other_rank(self):
        for j in range(3):
            self.feed(j, 720, 705)
        with self.assertRaises(MemoryError):
            self.policy.adjust([4,1],item_bytes=[40,50])
        self.assertEqual(self.policy.pending, {'a','b'})
        self.assertFalse(self.policy.restore['a'])

    def test_reject_boot_change_and_do_not_keep_previous_adjustment(self):
        good = [snapshot('a', 680) | {'boot_id': 'previous'}, snapshot('b', 680)]
        self.policy.observe(good, 1)
        bad = [snapshot('a', 705) | {'boot_id': 'previous'}, snapshot('b', 680) | {'boot_id': 'new'}]
        with self.assertRaisesRegex(RuntimeError, 'boot'):
            self.policy.observe(bad, 2)
        self.assertEqual(list(self.policy.windows['a'].recent), [])
        with self.assertRaisesRegex(ValueError, 'Sample every rank'):
            self.policy.adjust([7, 5], item_bytes=[25, 25])
        with self.assertRaisesRegex(RuntimeError, 'Stale'):
            self.policy.observe(good, 1)

    def test_delayed_poll_invalidates_last_decision(self):
        self.feed(0, 660, 640)
        self.pool.memory_stats = lambda **_: [snapshot('a', 630), snapshot('b', 640)]
        with patch('lulouchi.physical_memory.time.monotonic', side_effect=[1., 5.]):
            with self.assertRaisesRegex(RuntimeError, 'too late'):
                self.policy.sample()
        with self.assertRaises(ValueError):
            self.policy.adjust([7, 5], item_bytes=[25, 25])

    def test_replayed_peer_cannot_restore_after_four_clean_updates(self):
        for step in range(3):
            rows = self.feed(step, 710, 510)
        self.assertEqual(rows[0]["memory_action_reason"], "repeated_target_crossing")
        self.assertEqual(self.policy.adjust([7, 5], item_bytes=[25, 25]), [6, 5])
        for step in range(3, 7):
            rows = self.feed(step, 510, 510, True)
        with self.assertRaisesRegex(RuntimeError, "Stale.*b"):
            self.policy.observe([snapshot("a", 510), rows[1]], 7, step_complete=True)
        with self.assertRaises(ValueError):
            self.policy.adjust([6, 5], item_bytes=[25, 25])
        self.feed(8, 500, 500, True)
        self.assertEqual(self.policy.adjust([6, 5], item_bytes=[25, 25]), [6, 5])

    def test_expired_decision_and_failed_poll_break_recovery(self):
        self.feed(1, 510, 510, True)
        with patch("lulouchi.physical_memory.time.monotonic", return_value=self.policy.expiry + .1):
            with self.assertRaises(ValueError):
                self.policy.adjust([7, 5], item_bytes=[10, 10])
        self.feed(2, 510, 510, True)
        self.pool.memory_stats = lambda **kw: (_ for _ in ()).throw(TimeoutError())
        with self.assertRaises(TimeoutError):
            self.policy.sample()
        self.assertFalse(self.policy.latest)
        self.assertFalse(any(self.policy.history.values()))

    def test_reject_partial_invalid_and_old_rank(self):
        for change in (dict(boot_id=""), dict(at=time.time()-60), dict(at=float("nan")),
                       dict(physical_free_fraction=.8), dict(driver_bytes=-1),
                       dict(vm_pages={"Swapins": None, "Swapouts": 0})):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                self.policy.observe([snapshot("a", 710), snapshot("b", 500) | change], 1)
            self.assertFalse(self.policy.latest)
            self.assertFalse(self.policy.windows["a"].recent)

    def test_swap_change_requires_new_qualification_even_after_old_rows_return(self):
        self.feed(1, 510, 510)
        other = snapshot("b", 510)
        other["vm_pages"]["Swapins"] += 1
        with self.assertRaisesRegex(RuntimeError, "swap"):
            self.policy.observe([snapshot("a", 510), other], 2)
        with self.assertRaisesRegex(RuntimeError, "requalify"):
            self.feed(3, 510, 510)

    def test_live_clocks_can_differ_but_old_poll_cannot_be_replayed(self):
        def poll(**kw):
            current = time.monotonic_ns()
            return [snapshot("a", 510) | dict(poll_id=current),
                    snapshot("b", 510) | dict(poll_id=current, at=time.time() - 45)]
        self.pool.memory_stats = poll
        rows = self.policy.sample()
        self.assertTrue(all(0 <= r["sample_age_s"] < 3 for r in rows))
        self.pool.memory_stats = lambda **kw: rows
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            self.policy.sample()
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            PhysicalMemory(self.pool, .7).observe(rows, 2)
