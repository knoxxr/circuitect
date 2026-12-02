"""Tests for PanelCraft AI <-> KOrchestra Live Hub bidirectional Zero-Copy integration."""

from __future__ import annotations

import http.server
import json
import threading
import unittest

from backend.korchestra_bridge import korchestra_inbox
from backend.mcp_server import handle_mcp_jsonrpc


class TestKOrchestraBridge(unittest.TestCase):
    def setUp(self) -> None:
        korchestra_inbox.clear()

    def test_twin_patch_notification_and_orphan_tracking(self) -> None:
        # Incoming mechanical upsert notification from KAgent -> returns None and populates inbox
        resp = handle_mcp_jsonrpc(
            {
                "jsonrpc": "2.0",
                "method": "notifications/twin_patch",
                "params": {
                    "seq": 5,
                    "entity_uid": "ent:cyl_09",
                    "layer": "mech",
                    "op": "upsert",
                    "patch_json": {"stroke_mm": 80, "position_mm": [2000, 1000, 0]},
                },
            }
        )
        self.assertIsNone(resp)

        # Incoming orphan alert -> moves entity to orphaned_entities list!
        handle_mcp_jsonrpc(
            {
                "jsonrpc": "2.0",
                "method": "notifications/twin_patch",
                "params": {
                    "seq": 6,
                    "entity_uid": "ent:cyl_09",
                    "layer": "mech",
                    "op": "orphan",
                    "patch_json": {"reason": "replaced"},
                },
            }
        )

        inbox_resp = handle_mcp_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "get_korchestra_inbox", "arguments": {}},
            }
        )
        assert inbox_resp is not None
        sc = inbox_resp["result"]["structuredContent"]
        self.assertEqual(len(sc["unwired_mech_updates"]), 0)
        self.assertEqual(len(sc["orphaned_entities"]), 1)
        self.assertEqual(sc["orphaned_entities"][0]["entity_uid"], "ent:cyl_09")

    def test_sync_project_and_rebind_against_mock_korchestra(self) -> None:
        calls: list[dict] = []

        class MockHub(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                calls.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}).encode("utf-8"))

            def log_message(self, format: str, *args: object) -> None:
                return

        httpd = http.server.HTTPServer(("127.0.0.1", 0), MockHub)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            hub_url = f"http://127.0.0.1:{httpd.server_port}"
            sync_resp = handle_mcp_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "sync_project_to_korchestra",
                        "arguments": {
                            "project_id": "PRJ-BAT01",
                            "hub_url": hub_url,
                            "korchestra_project_id": 1,
                            "hub_token": "elec-secret",
                        },
                    },
                }
            )
            assert sync_resp is not None
            self.assertFalse(sync_resp["result"]["isError"])
            sc = sync_resp["result"]["structuredContent"]
            self.assertGreaterEqual(sc["pushed_count"], 5)
            self.assertTrue(all(c["path"] == "/mcp/elec" and c["auth"] == "Bearer elec-secret" for c in calls))

            # Verify rebind_korchestra_entity dispatches twin.rebind_entity and clears orphan inbox!
            korchestra_inbox.record_patch({"entity_uid": "ent:cyl_old", "layer": "mech", "op": "orphan"})
            rebind_resp = handle_mcp_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "tools/call",
                    "params": {
                        "name": "rebind_korchestra_entity",
                        "arguments": {
                            "hub_url": hub_url,
                            "korchestra_project_id": 1,
                            "from_uid": "ent:cyl_old",
                            "to_uid": "ent:cyl_new",
                            "hub_token": "elec-secret",
                        },
                    },
                }
            )
            assert rebind_resp is not None
            self.assertFalse(rebind_resp["result"]["isError"])
            self.assertEqual(calls[-1]["body"]["params"]["name"], "twin.rebind_entity")
            self.assertEqual(len(korchestra_inbox.snapshot()["orphaned_entities"]), 0)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
