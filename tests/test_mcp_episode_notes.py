import unittest
from unittest.mock import AsyncMock, patch
from workbench.mcp.episode_notes import append_notes, read_notes
from workbench.mcp.workbench_client import WorkbenchError


class EpisodeNoteTests(unittest.IsolatedAsyncioTestCase):
    async def test_preview_and_verified_append_preserves_existing(self):
        key = "native:env01/json/episode.json"
        row = {"native_episode_keys": ["env01/json/episode.json"]}
        stored = {"notes": "old"}
        wb = AsyncMock()
        async def request(route, params):
            if route == "/api/human-review":
                return {"episodes": {key: {"notes": dict(key=key, episode_index=1, **stored)}}}
            return dict(key=key, episode_index=1, **stored)
        wb._request.side_effect = request
        async def post(wb, job, index, episode_key, notes):
            stored["notes"] = notes
        entries = [dict(episode_index=1, episode_key=key, notes="new")]
        with patch("workbench.mcp.episode_notes._post", side_effect=post) as write:
            preview = await append_notes(wb, "job", row, entries, True, "")
            self.assertEqual(stored["notes"], "old")
            with self.assertRaises(WorkbenchError):
                await append_notes(wb, "job", row, entries, False, "wrong")
            result = await append_notes(wb, "job", row, entries, False, preview["preview_sha256"])
            self.assertTrue(result["ok"])
            self.assertEqual(stored["notes"], "old\n\nnew")
            preview = await append_notes(wb, "job", row, entries, True, "")
            result = await append_notes(wb, "job", row, entries, False, preview["preview_sha256"])
            self.assertEqual(write.await_count, 1)
            self.assertTrue(result["ok"])

    async def test_reject_mismatched_key_before_api(self):
        wb = AsyncMock()
        with self.assertRaises(WorkbenchError):
            await append_notes(wb, "job", {"native_episode_keys": ["x"]},
                               [dict(episode_index=1,episode_key="native:y",notes="bad")],True,"")
        wb._request.assert_not_awaited()


    def test_script_mode_import(self):
        import os
        import subprocess
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONPATH=str(root))
        proc = subprocess.run([sys.executable, "-c", "import operations; assert callable(operations.read_notes)"],
                              cwd=root / "workbench" / "mcp", env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
