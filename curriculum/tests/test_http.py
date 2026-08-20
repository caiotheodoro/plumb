"""HttpProposer: OpenAI-compatible endpoint parsing + wiring."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from plumb_curriculum.proposer import HttpProposer, make_proposer
from plumb_curriculum.schema import Proposal


class _Handler(BaseHTTPRequestHandler):
    responses = {}

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n).decode())
        proposal = {
            "seed": 5, "n_lines": 6, "n_decoy": 1, "n_exceptions": 1,
            "injections": ["MATH_ERROR"], "difficulty": 0.7, "state": "CA",
            "rationale": "http test", "scaffold": {"extraction": "sov_table", "checks": []},
        }
        content = self.responses.get("content", json.dumps(proposal))
        payload = {"choices": [{"message": {"content": content}}]}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def _serve():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, f"http://127.0.0.1:{server.server_port}/v1"


def test_http_proposer_roundtrip():
    server, url = _serve()
    try:
        p = HttpProposer(base_url=url, model="ornith-9b")
        prop = p.propose([], [], seed=5)
        assert isinstance(prop, Proposal)
        assert prop.difficulty == 0.7
        assert [i.value for i in prop.injections] == ["MATH_ERROR"]
    finally:
        server.shutdown()


def test_http_proposer_rejects_garbage():
    server, url = _serve()
    try:
        _Handler.responses["content"] = "sorry, no json here"
        p = HttpProposer(base_url=url, model="ornith-9b")
        try:
            p.propose([], [], seed=5)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
    finally:
        _Handler.responses.pop("content", None)
        server.shutdown()


def test_make_proposer_http():
    p = make_proposer("http", base_url="http://localhost:8000/v1", model="ornith-9b")
    assert p.name == "http"
    assert p.model == "ornith-9b"