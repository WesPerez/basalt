"""Socket-level checks for the opt-in Responses handler mixin."""
import http.client
import io
import json
import threading
import unittest

from serve.engine.mock import MockEngine
from serve.handler import Server, make_handler
from serve.response_keepalive import ResponsesKeepAlive, _Chunks
from serve.service import Service
from serve.tests.test_responses import ANSWER, TEMPLATE
from serve.util.text import ByteTokenizer


class Streams(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, ANSWER), tok, TEMPLATE)
        svc.api_key = "test"

        class Handler(ResponsesKeepAlive, make_handler(svc)):
            pass

        self.server = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, args=(0.03,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.c = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=4)
        self.addCleanup(self.c.close)

    def post(self, *, headers=None, stream=True, **params):
        body = json.dumps(dict(model="basalt", input="Hi", stream=stream, **params)).encode()
        self.c.request("POST", "/v1/responses", body,
                       {"Content-Type": "application/json", "Authorization": "Bearer test", **(headers or {})})
        r = self.c.getresponse()
        return r, r.read()

    def test_reuse_and_reauthorize(self):
        self.c.connect()
        sock = self.c.sock
        ids = set()
        for params, status in (({}, "completed"), (dict(max_output_tokens=2), "incomplete"), ({}, "completed")):
            r, raw = self.post(**params)
            self.assertEqual(r.status, 200)
            self.assertTrue(r.chunked)
            self.assertIs(self.c.sock, sock)
            events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b"data: ")]
            self.assertEqual(events[0]["type"], "response.created")
            self.assertEqual(events[-1]["type"], "response." + status)
            self.assertEqual(events[-1]["response"]["id"], r.getheader("X-Request-Id"))
            ids.add(r.getheader("X-Request-Id"))
        self.assertEqual(len(ids), 3)
        r, _ = self.post(headers={"Authorization": ""})
        self.assertEqual(r.status, 401)
        self.assertIsNone(r.getheader("X-Request-Id"))
        self.assertTrue(r.will_close)

    def test_close_delimited_and_errors(self):
        for args, status in ((dict(headers={"Connection": "close"}), 200),
                             (dict(stream=False), 200), (dict(max_output_tokens=-3), 400)):
            r, raw = self.post(**args)
            self.assertEqual(r.status, status)
            self.assertTrue(raw)
            self.assertFalse(r.chunked)
            self.assertTrue(r.will_close)

    def test_other_route_after_stream(self):
        first, _ = self.post()
        self.assertTrue(first.chunked)
        self.c.request("GET", "/v1/models", headers={"Authorization": "Bearer test"})
        second = self.c.getresponse()
        self.assertEqual(second.status, 200)
        self.assertIsNone(second.getheader("X-Request-Id"))
        self.assertIn("data", json.loads(second.read()))
        self.assertTrue(second.will_close)

    def test_reuse_requires_unambiguous_framing(self):
        for header, value in (("Content-Length", "repeat"), ("Connection", "keep-alive, close"),
                              ("Upgrade", "websocket"), ("Expect", "100-continue")):
            with self.subTest(header=header):
                body = json.dumps(dict(model="basalt", input="Hi", stream=True)).encode()
                self.c.putrequest("POST", "/v1/responses")
                self.c.putheader("Content-Type", "application/json")
                self.c.putheader("Authorization", "Bearer test")
                self.c.putheader("Content-Length", str(len(body)))
                self.c.putheader(header, str(len(body)) if value == "repeat" else value)
                self.c.endheaders(body)
                response = self.c.getresponse()
                self.assertTrue(response.will_close)
                self.assertFalse(response.chunked)
                self.assertIn(b"event: response.completed", response.read())

    def test_chunked_request_stays_close_delimited(self):
        data = json.dumps(dict(model="basalt", input="Hi", stream=True)).encode()
        self.c.request("POST", "/v1/responses", iter([data]),
                       {"Content-Type": "application/json", "Authorization": "Bearer test"}, encode_chunked=True)
        response = self.c.getresponse()
        self.assertTrue(response.will_close)
        self.assertFalse(response.chunked)
        self.assertIn(b"event: response.completed", response.read())

    def test_no_end_chunk_on_an_interrupted_stream(self):
        out = io.BytesIO()
        chunks = _Chunks(out)
        chunks.write(b": keep-alive\n\n")
        self.assertFalse(chunks.finished)
        self.assertFalse(out.getvalue().endswith(b"\r\n0\r\n\r\n"))
        chunks.write(b"event: response.failed\ndata: {}\n\n")
        self.assertTrue(out.getvalue().endswith(b"\r\n0\r\n\r\n"))
        with self.assertRaises(ConnectionError):
            chunks.write(b"duplicate")
