import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class Server:
    """Answers each request with the next reply (the last one repeats) and records what was sent.

    A reply is a body, or a (status, body) pair.
    """

    def __init__(self):
        self.replies, self.sent = [], []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def answer(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                reply = outer.replies[min(len(outer.sent), len(outer.replies) - 1)]
                outer.sent.append((self.command, self.path, {k.lower(): v for k, v in self.headers.items()}, json.loads(body or "null")))
                status, text = reply if isinstance(reply, tuple) else (200, reply)
                self.send_response(status)
                self.send_header("Retry-After", "0")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for byte in text.encode():  # One byte at a time, as a slow network might.
                    self.wfile.write(b"1\r\n" + bytes([byte]) + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")

            do_GET = do_POST = do_DELETE = answer

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def reply(self, *replies):
        self.replies, self.sent = list(replies), []


@pytest.fixture
def server():
    server = Server()
    yield server
    server.http.shutdown()
    server.http.server_close()
