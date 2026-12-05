"""Vast.ai fallback launcher (multiautoresearch/adapters/amazon4u_vast.py), with a fake CLI and shell."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from multiautoresearch.adapters import amazon4u_vast as va
from multiautoresearch.adapters.amazon4u import Amazon4UError

OFFERS = [{'id': 1, 'gpu_name': 'RTX A4000', 'dph_total': 0.09, 'geolocation': 'Guangdong, CN'},
          {'id': 2, 'gpu_name': 'RTX A4000', 'dph_total': 0.10, 'geolocation': 'Utah, US'},
          {'id': 3, 'gpu_name': 'RTX A4000', 'dph_total': 0.12, 'geolocation': 'Quebec, CA'}]


class FakeVast:
    def __init__(self, offers=OFFERS):
        self.calls, self.offers = [], offers

    def __call__(self, *args):
        self.calls.append(args)
        if args[:2] == ('search', 'offers'):
            return self.offers
        if args[:2] == ('create', 'instance'):
            return {'success': True, 'new_contract': 77}
        if args[:2] == ('show', 'instance'):
            return {'actual_status': 'running', 'ssh_host': 'h', 'ssh_port': 22}
        if args[0] == 'destroy':
            # The real CLI asks for confirmation unless given --yes, and prints nothing under --raw.
            if '--yes' not in args:
                raise Amazon4UError('Aborted.')
            return {}
        return {'success': True}

    def did(self, *prefix):
        return [c for c in self.calls if c[:len(prefix)] == prefix]


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def shell_finishing_after(polls, exit_code='0'):
    state = {'polls': 0}

    def shell(cmd, **_):
        if cmd[0] == 'ssh' and cmd[-1].startswith('test -e'):
            state['polls'] += 1
            return SimpleNamespace(returncode=0 if state['polls'] >= polls else 1, stdout='', stderr='')
        if cmd[0] == 'ssh' and cmd[-1].startswith('cat ') and cmd[-1].endswith('exit_code'):
            return SimpleNamespace(returncode=0, stdout=exit_code + '\n', stderr='')
        if cmd[0] == 'scp' and cmd[-2].endswith('/out'):
            Path(cmd[-1]).mkdir()
        if cmd[0] == 'scp' and cmd[-2].endswith('kernel.log'):
            Path(cmd[-1]).write_text('log')
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    return shell


class Launch(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.key = self.tmp / 'key'
        self.key.write_text('k')
        self.approval = self.tmp / 'approval.json'
        self.approval.write_text('{}')
        self.reports = self.tmp / 'runs-vast'
        self.ledger = self.tmp / 'vast-ledger'
        self.collect = mock.Mock(return_value={'run': 47})
        for p in (mock.patch.object(va, 'load_bundle', return_value=({'run': 47}, 'sha')),
                  mock.patch.object(va, 'family', return_value=(mock.Mock(), self.collect, self.reports)),
                  mock.patch.object(va, 'datasets', return_value=[]),
                  mock.patch.object(va, 'project_of', return_value=Path('/p')),
                  mock.patch.object(va, '_upload')):
            p.start()
            self.addCleanup(p.stop)

    def launch(self, vast, shell=None, clock=None, **kw):
        clock = clock or Clock()
        return va.launch('kg_gnn_v3_hillclimb', self.tmp, self.approval, self.key, ledger=self.ledger, vast=vast,
                         shell=shell or shell_finishing_after(2), clock=clock, sleep=clock.sleep,
                         out=lambda s: None, **{'budget_usd': 5.0, **kw})

    def test_offers_keep_allowed_regions_cheapest_first(self):
        self.assertEqual([o['id'] for o in va.offers(FakeVast(), 0.15)], [2, 3])

    def test_without_yes_nothing_is_rented_or_booked(self):
        vast = FakeVast()
        self.assertIsNone(self.launch(vast))
        self.assertEqual(vast.did('create'), [])
        self.assertFalse(self.ledger.exists())

    def test_budget_refuses_before_renting(self):
        vast = FakeVast()
        with self.assertRaises(Amazon4UError):
            self.launch(vast, yes=True, budget_usd=0.1)
        self.assertEqual(vast.did('create'), [])

    def test_success_collects_destroys_and_settles_the_actual_cost(self):
        vast = FakeVast()
        self.assertEqual(self.launch(vast, yes=True), {'run': 47})
        self.assertEqual(self.collect.call_args.args[1], self.reports / 'run-47')
        self.assertEqual(vast.did('create', 'instance')[0][2], '2')
        self.assertEqual(vast.did('destroy', 'instance', '77'), [('destroy', 'instance', '77', '--yes')])
        self.assertEqual((self.ledger / 'kg_gnn_v3_hillclimb-run-47.kernel.log').read_text(), 'log')
        entry = json.loads((self.ledger / 'kg_gnn_v3_hillclimb-run-47.json').read_text())
        self.assertEqual(entry['booked_usd'], 0.15)
        self.assertAlmostEqual(entry['actual_usd'], 0.10 * 120 / 3600, places=4)
        self.assertAlmostEqual(va.spent_usd(self.ledger), entry['actual_usd'])

    def test_a_run_past_max_hours_is_destroyed(self):
        vast = FakeVast()
        with self.assertRaises(Amazon4UError):
            self.launch(vast, shell=shell_finishing_after(10 ** 6), yes=True, max_hours=0.1)
        self.assertEqual(len(vast.did('destroy')), 1)
        self.assertIn('actual_usd', json.loads((self.ledger / 'kg_gnn_v3_hillclimb-run-47.json').read_text()))

    def test_a_failed_kernel_keeps_its_log_is_not_collected_and_destroys(self):
        vast = FakeVast()
        with self.assertRaisesRegex(Amazon4UError, 'exited with code 1.*log'):
            self.launch(vast, shell=shell_finishing_after(1, exit_code='1'), yes=True)
        self.collect.assert_not_called()
        self.assertEqual(len(vast.did('destroy')), 1)
        self.assertEqual((self.ledger / 'kg_gnn_v3_hillclimb-run-47.kernel.log').read_text(), 'log')
        self.assertTrue(json.loads((self.ledger / 'kg_gnn_v3_hillclimb-run-47.json').read_text())['destroyed'])

    def test_start_command_finds_a_python_with_torch_and_falls_back_on_pep_668(self):
        cmd = va._start_command()
        self.assertIn('import torch', cmd)
        self.assertIn('--break-system-packages', cmd)
        self.assertIn('/opt/conda/bin/python', cmd)
        self.assertLess(cmd.index('pip install'), cmd.index('kernel.main'))

    def test_waits_for_ssh_before_uploading(self):
        state = {'tries': 0}
        finish = shell_finishing_after(1)

        def shell(cmd, **kw):
            if cmd[0] == 'ssh' and cmd[-1] == 'true':
                state['tries'] += 1
                return SimpleNamespace(returncode=255 if state['tries'] < 3 else 0, stdout='',
                                       stderr='Connection refused')
            return finish(cmd, **kw)
        self.assertEqual(self.launch(FakeVast(), shell=shell, yes=True), {'run': 47})
        self.assertEqual(state['tries'], 3)

    def test_ssh_that_never_opens_is_refused_and_destroyed(self):
        def shell(cmd, **_):
            return SimpleNamespace(returncode=255, stdout='', stderr='Connection refused')
        vast = FakeVast()
        with self.assertRaisesRegex(Amazon4UError, 'SSH'):
            self.launch(vast, shell=shell, yes=True)
        self.assertEqual(len(vast.did('destroy')), 1)

    def test_a_failed_collect_still_destroys(self):
        vast = FakeVast()
        self.collect.side_effect = Amazon4UError('bad result')
        with self.assertRaises(Amazon4UError):
            self.launch(vast, yes=True)
        self.assertEqual(len(vast.did('destroy')), 1)

    def test_the_same_run_is_never_rented_twice(self):
        self.launch(FakeVast(), yes=True)
        vast = FakeVast()
        with self.assertRaises(Exception):
            self.launch(vast, yes=True)
        self.assertEqual(vast.did('create'), [])


    def test_a_failed_destroy_is_recorded_and_raised(self):
        class NoDestroy(FakeVast):
            def __call__(self, *args):
                if args[0] == 'destroy':
                    raise Amazon4UError('api down')
                return super().__call__(*args)
        warnings = []
        with self.assertRaises(Amazon4UError):
            va.launch('kg_gnn_v3_hillclimb', self.tmp, self.approval, self.key, ledger=self.ledger,
                      vast=NoDestroy(), shell=shell_finishing_after(1), clock=Clock(), sleep=lambda s: None,
                      out=warnings.append, budget_usd=5.0, yes=True)
        entry = json.loads((self.ledger / 'kg_gnn_v3_hillclimb-run-47.json').read_text())
        self.assertFalse(entry['destroyed'])
        self.assertIn('NOT destroyed', warnings[-1])


class Family(unittest.TestCase):
    def test_each_training_family_brings_its_own_approval_collector_and_folder(self):
        from multiautoresearch.adapters import amazon4u_graph_check as gc, amazon4u_kg_gnn_v3_hillclimb as hc, \
            amazon4u_training as tr
        approve, collect, reports = va.family('kg_gnn_v3_hillclimb', Path('/p'))
        self.assertIs(approve, hc.approve)
        self.assertIs(collect, gc.collect)
        self.assertEqual(reports, Path('/p/data/reports/kg-gnn-v3-hillclimb-v1/runs-vast'))
        self.assertIs(va.family('training', Path('/p'))[1], tr.collect)
        with self.assertRaises(Amazon4UError):
            va.family('../evil', Path('/p'))


class Datasets(unittest.TestCase):
    def test_finds_the_folders_whose_manifests_the_kernel_pins(self):
        tmp = Path(tempfile.mkdtemp())
        a, b, other = tmp / 'data/a', tmp / 'data/b', tmp / 'data/c'
        for d, text in ((a, 'A'), (b, 'B'), (other, 'C')):
            d.mkdir(parents=True)
            (d / 'x-manifest.json').write_text(text)
        import hashlib
        pins = [hashlib.sha256(t.encode()).hexdigest() for t in ('A', 'B')]
        bundle = tmp / 'bundle'
        bundle.mkdir()
        (bundle / 'kernel.py').write_text(f'M = "{pins[0]}"\nF = "{pins[1]}"\n'
                                          'def main(device="cuda:0", out=None, inputs=None):\n    pass\n')
        (bundle / 'kernel-metadata.json').write_text(json.dumps({'dataset_sources': ['o/a', 'o/b']}))
        self.assertEqual(va.datasets(bundle, (tmp / 'data',)), [a, b])
        (bundle / 'kernel-metadata.json').write_text(json.dumps({'dataset_sources': ['o/a', 'o/b', 'o/z']}))
        with self.assertRaises(Amazon4UError):
            va.datasets(bundle, (tmp / 'data',))
        (bundle / 'kernel.py').write_text('def main(device="cuda:0", out=None):\n    pass\n')
        with self.assertRaises(Amazon4UError):
            va.datasets(bundle, (tmp / 'data',))


if __name__ == '__main__':
    unittest.main()
