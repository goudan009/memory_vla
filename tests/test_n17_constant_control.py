"""CPU-only native scheduler and detached instrumentation evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch
    from transformers import get_scheduler
except ImportError:
    torch = None

from benchmarks.b1k2026.training.worker import (
    ACTION_GROUPS, archive_training_metrics, detached_flow_statistics, parameter_module)


@unittest.skipIf(torch is None, 'requires installed native torch/transformers, no GPU')
class NativeControlTests(unittest.TestCase):
    def test_actual_scheduler_curve_and_full_state_resume(self):
        def make():
            p = torch.nn.Parameter(torch.ones(()))
            optimizer = torch.optim.AdamW([p], lr=1e-5)
            scheduler = get_scheduler('constant_with_warmup', optimizer, num_warmup_steps=300,
                                      num_training_steps=6000)
            return p, optimizer, scheduler
        p, optimizer, scheduler = make()
        snapshots, rates = {}, []
        for step in range(6001):
            rates.append(optimizer.param_groups[0]['lr'])
            if step in (50, 100, 299, 300, 2000, 4000):
                snapshots[step] = (copy.deepcopy(optimizer.state_dict()), copy.deepcopy(scheduler.state_dict()))
            if step < 6000:
                p.grad = torch.ones_like(p)
                optimizer.step()
                scheduler.step()
        for step, rate in enumerate(rates):
            self.assertAlmostEqual(rate, 1e-5 * min(step / 300, 1.0), places=15)
        for step, (opt_state, sched_state) in snapshots.items():
            q, restored_optimizer, restored_scheduler = make()
            restored_optimizer.load_state_dict(opt_state)
            restored_scheduler.load_state_dict(sched_state)
            self.assertEqual(restored_scheduler.last_epoch, step)
            q.grad = torch.ones_like(q)
            restored_optimizer.step()
            restored_scheduler.step()
            self.assertEqual(restored_optimizer.param_groups[0]['lr'], rates[step + 1])

    def test_group_loss_does_not_change_training_gradient_or_rng(self):
        values = torch.ones(2, 40, 132, requires_grad=True)
        mask = torch.zeros_like(values)
        mask[:, :16, :23] = 1
        masked_loss = values.square() * mask
        before = torch.get_rng_state().clone()
        statistics = detached_flow_statistics(masked_loss, mask)
        self.assertFalse(statistics.requires_grad)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(statistics[0].tolist(), [736, 736])
        self.assertEqual(statistics[1:].sum(0).tolist(), [736, 736])
        loss = masked_loss.sum() / mask.sum()
        loss.backward()
        self.assertTrue(torch.equal(values.grad, 2 * values.detach() * mask / mask.sum()))


class ArchiveTests(unittest.TestCase):
    def test_global_means_use_1000_steps_not_last_point(self):
        rows = [dict(step=i, flow_loss={g: float(i) for g in ['total', *ACTION_GROUPS]})
                for i in range(1, 1002)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_training_metrics(root, rows)
            windows = json.loads((root/'loss_windows_1000.json').read_text())['windows']
            self.assertTrue(windows[0]['complete'])
            self.assertEqual(windows[0]['mean_flow_loss']['total'], 500.5)
            self.assertFalse(windows[1]['complete'])
            self.assertEqual(windows[1]['recorded_steps'], 1)
            self.assertEqual(len((root/'training_curves.csv').read_text().splitlines()), 1002)
            self.assertIn('<svg', (root/'flow_loss_curves.svg').read_text())

    def test_module_labels_do_not_collapse_action_head(self):
        self.assertEqual(parameter_module('module.action_head.state_encoder.weight'), 'action_head.state_encoder')
        self.assertEqual(parameter_module('action_head.vlln.weight'), 'action_head.vlln')


if __name__ == '__main__':
    unittest.main()
