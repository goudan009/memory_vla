import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from workbench.mcp import server

class NotificationMCPTests(unittest.TestCase):
    def test_history_filter(self):
        with patch.object(server, "notification_status", AsyncMock(return_value={"ok": True, "value": {"history": [{"id":"a"},{"id":"b"}]}})):
            self.assertEqual(asyncio.run(server.notification_history("b")), {"ok":True,"history":[{"id":"b"}]})

    def test_status(self):
        with patch.object(server.workbench, "_request", AsyncMock(return_value={"configured":True})) as request:
            self.assertEqual(asyncio.run(server.notification_status()), {"ok":True,"value":{"configured":True}})
            request.assert_awaited_once_with("/api/notifications")

    def test_submission_and_duplicate(self):
        response = MagicMock()
        response.json.return_value = {"queued":True,"id":"delivery"}
        client = AsyncMock()
        client.post.return_value = response
        context = MagicMock()
        context.__aenter__ = AsyncMock(return_value=client)
        context.__aexit__ = AsyncMock(return_value=False)
        with patch.object(server,"ledger") as ledger, patch("httpx.AsyncClient",return_value=context):
            ledger.begin.side_effect = [None, {"ok":False,"status":"duplicate_replayed"}]
            self.assertEqual(asyncio.run(server.notification_test("test-request-001"))["id"],"delivery")
            self.assertEqual(asyncio.run(server.notification_test("test-request-001"))["status"],"duplicate_replayed")
            client.post.assert_awaited_once_with("/api/notifications/test",json={})
            ledger.finish.assert_called_once()
