"""Opt-in HTTP/1.1 reuse for complete Responses streams on a dedicated desktop listener."""
from __future__ import annotations

from serve.handler import request_path


class _Chunks:
    """Frame each SSE write. Send the terminator with the final event for readers that stop there."""
    def __init__(self, out):
        self.out = out
        self.finished = False

    def flush(self):
        self.out.flush()

    def write(self, data):
        if not data:
            return 0
        if self.finished:
            raise ConnectionError("write after final Responses event")
        final = data.startswith((b"event: response.completed\n", b"event: response.incomplete\n",
                                 b"event: response.failed\n", b"event: error\n")) and data.endswith(b"\n\n")
        end = b"\r\n0\r\n\r\n" if final else b"\r\n"
        self.out.write(b"%x\r\n" % len(data) + data + end)
        self.finished = final
        return len(data)


class ResponsesKeepAlive:
    """Put before the desktop host's handler mixins. All other routes retain close-delimited HTTP/1.0."""
    def handle_one_request(self):
        self.svc = self.turn = self.live = self.cancel = self.watch_done = None
        self._body_read = self.sse_open = False
        self._chunks = None
        self.protocol_version = "HTTP/1.0"
        out = self.wfile
        try:
            super().handle_one_request()
        finally:
            self.wfile = out
            if self._chunks is None or not self._chunks.finished or (self.cancel and self.cancel.is_set()):
                self.close_connection = True

    def _can_reuse(self):
        if (self.command != "POST" or request_path(self.path) != "/v1/responses"
                or self.request_version != "HTTP/1.1" or not self._body_read or self.live is None):
            return False
        # Stay close-delimited for ambiguous framing, upgrades and explicit opt-outs.
        if any(key in self.headers for key in ("Transfer-Encoding", "Expect", "Upgrade")):
            return False
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal():
            return False
        return all(v.strip().lower() == "keep-alive" for v in self.headers.get_all("Connection", []))

    def _sse(self):
        if not self.sse_open and self._can_reuse():
            self.protocol_version = "HTTP/1.1"
        super()._sse()

    def end_headers(self):
        if self.protocol_version == "HTTP/1.1" and self.sse_open:
            self.send_header("Transfer-Encoding", "chunked")
            self.close_connection = False
        super().end_headers()

    def flush_headers(self):
        super().flush_headers()
        if self.protocol_version == "HTTP/1.1" and self.sse_open:
            self._chunks = self.wfile = _Chunks(self.wfile)
