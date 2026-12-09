"""Regression for native strict continuation queue negotiation."""
import unittest
from unittest.mock import AsyncMock
from workbench.mcp.job_control import JobControl


class ResumeQueueContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_false_is_not_overridden(self):
        run = 'b1k2026__v0__v00__train010'
        control = JobControl.__new__(JobControl)
        control.detail = AsyncMock(return_value={'job': {
            'id': run, 'state': 'failed', 'worker_alive': False,
            'resume': {'available': True, 'default_enqueue': False,
                       'enqueue_editable': False, 'unsaved_steps': 0,
                       'recovery_confirmation': {
                           'expected_checkpoint': '/test/step006000/checkpoint',
                           'expected_adapter_source_sha256': {'worker.py': 'new'}}}}})
        control._post = AsyncMock(return_value={'state': 'preview', 'run': run})
        preview = await control._resume_preview({
            'operation': 'resume', 'run_id': run, 'reason': 'repair strict continuation'})
        self.assertIs(preview['native_request']['enqueue'], False)
        self.assertEqual(preview['native_request']['expected_adapter_source_sha256'],
                         {'worker.py': 'new'})
        self.assertEqual(control._post.await_args.args[2], preview['native_request'])

    async def test_legacy_queue_default_stays_true(self):
        run = 'b1k2026__v0__v00__train010'
        control = JobControl.__new__(JobControl)
        control.detail = AsyncMock(return_value={'job': {
            'id': run, 'state': 'paused', 'worker_alive': False,
            'resume': {'available': True, 'unsaved_steps': 0}}})
        control._post = AsyncMock(return_value={'state': 'preview', 'run': run})
        preview = await control._resume_preview({
            'operation': 'resume', 'run_id': run, 'reason': 'normal pause'})
        self.assertIs(preview['native_request']['enqueue'], True)


if __name__ == '__main__':
    unittest.main()
