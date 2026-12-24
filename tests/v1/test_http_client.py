"""Persistent HTTP transport equivalence test (local fake server, no GPU)."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        payload = json.dumps({
            "echo": json.loads(body)["messages"][0]["content"],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        return


def test_chat_client_matches_urllib_and_reuses_connection():
    sys.path.insert(0, str(ROOT / "scripts" / "v1"))
    from capacity_harness import ChatClient, call_chat

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        messages = [{"role": "user", "content": "merhaba"}]
        reference = call_chat(endpoint, "m", messages, 16, 10)
        client = ChatClient(endpoint, timeout=10)
        first = client.chat("m", messages, 16, 10)
        second = client.chat("m", messages, 16, 10)
        assert first == reference == second
        assert client._connection() is client._connection()
    finally:
        server.shutdown()
        server.server_close()
