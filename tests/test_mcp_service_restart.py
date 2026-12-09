"""Mocked service maintenance; never restart a real service in unit tests."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from workbench.maintenance import maintenance_guard, MaintenanceBusy
from workbench.mcp import service_restart as s


def active_training():
    return {'id':'b1k2026__v0__v00__train010','kind':'training','device':'a100',
            'state':'running','progress':{'step':6175,'worker_alive':True}}


class MaintenanceTests(unittest.IsolatedAsyncioTestCase):
    def test_active_remote_training_only(self):
        job = active_training()
        data = {'status':'ok','read_errors':[],'active_jobs':[job]}
        self.assertEqual(s.protected_jobs(data)[0]['step'],6175)
        for bad in (dict(job,device='local'),dict(job,state='starting'),
                    dict(job,kind='evaluation'),dict(job,progress={'step':6175})):
            with self.assertRaises(ValueError):
                s.protected_jobs(dict(data,active_jobs=[bad]))
        with self.assertRaises(ValueError):
            s.protected_jobs(dict(data,status='partial'))

    def test_mutations_block_exclusive_maintenance(self):
        with tempfile.TemporaryDirectory() as root:
            with maintenance_guard(root):
                with self.assertRaises(MaintenanceBusy):
                    with maintenance_guard(root,exclusive=True):
                        self.fail('unexpected exclusive lock')
            with maintenance_guard(root,exclusive=True):
                with self.assertRaises(MaintenanceBusy):
                    with maintenance_guard(root):
                        self.fail('unexpected shared lock')

    async def test_preview_rejects_child_processes_and_unknown_target(self):
        with patch.object(s,'source_check'), patch.object(s,'inventory',new=AsyncMock(return_value=[])), \
                patch.object(s,'unit_state',return_value={'pid':1,'child_pids':[2]}):
            with self.assertRaisesRegex(ValueError,'child processes'):
                await s.preview('/tmp',None,'both','a'*40)
            with self.assertRaisesRegex(ValueError,'target'):
                await s.preview('/tmp',None,'ssh','a'*40)

    async def test_preview_stable_as_remote_step_advances(self):
        unit={'unit':s.TARGETS['workbench'][0],'pid':1,'child_pids':[]}
        with patch.object(s,'source_check'),patch.object(s,'unit_state',return_value=unit), \
                patch.object(s,'inventory',new=AsyncMock(side_effect=[
                    [{'id':'train','step':6001}],[{'id':'train','step':6002}]])):
            one=await s.preview('/tmp',None,'workbench','a'*40)
            two=await s.preview('/tmp',None,'workbench','a'*40)
            self.assertEqual(one['preview_sha256'],two['preview_sha256'])

    async def test_schedule_deduplicates_and_uses_fixed_timer(self):
        with tempfile.TemporaryDirectory() as root:
            plan={'preview_sha256':'abc','target':'mcp','expected_commit':'a'*40}
            with patch.object(s,'preview',new=AsyncMock(return_value=plan)),patch.object(s.subprocess,'run') as run:
                with self.assertRaisesRegex(ValueError,'fresh preview'):
                    await s.schedule(root,None,'request-01','mcp','a'*40,'wrong')
                run.assert_not_called()
                row=await s.schedule(root,None,'request-01','mcp','a'*40,'abc')
                self.assertEqual(row['status'],'scheduled')
                self.assertEqual(s.read_receipt(root,'request-01')['status'],'scheduled')
                self.assertIn('systemd-run',run.call_args.args[0])
                self.assertIn('workbench.mcp.service_restart',run.call_args.args[0])
                with self.assertRaises(ValueError):
                    await s.schedule(root,None,'request-02','mcp','a'*40,'abc')
                run.assert_called_once()

    async def test_changed_state_prevents_restart(self):
        with tempfile.TemporaryDirectory() as root:
            s.write_receipt(root,{'request_id':'request-01','status':'scheduled',
                'target':'mcp','expected_commit':'a'*40,'preview_sha256':'old'})
            with patch.object(s,'preview',new=AsyncMock(return_value={'preview_sha256':'new'})), \
                    patch.object(s.subprocess,'run') as run:
                await s.execute(root,'request-01')
                run.assert_not_called()
            self.assertEqual(s.read_receipt(root,'request-01')['status'],'blocked')


if __name__=='__main__':
    unittest.main()
