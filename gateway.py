"""One loopback-only, ephemeral DeskDive brain session. Python 3.11+, stdlib."""
from contextlib import contextmanager, suppress
from dataclasses import dataclass
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import select
import socket
import threading
import time

from routing import choose, classify_payload, classify_score, upstream_payload

LOOP = "127.0.0.1"
CHAT = "/v1/chat/completions"
MAX_REQUEST = 16 * 1024 * 1024
MAX_LINE = 1024 * 1024
IO_ERRORS = (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, RecursionError)


@dataclass(frozen=True)
class Endpoint:
    port: int
    alias: str


class Session(ThreadingHTTPServer):
    allow_reuse_address = False

    def __init__(self, port, alias, key, d1, fast, deep, record):
        self.alias = alias
        self.token = secrets.token_hex(32)
        self.key = key
        self.d1 = d1
        self.backends = {"fast": fast, "deep": deep}
        self.record = record
        self.stopping = threading.Event()
        super().__init__((LOOP, port), Handler)

    def handle_error(self, request, client_address):
        # Do not dump request data or headers from the desktop.
        request.close()


@contextmanager
def gateway(port, alias, key, d1, fast, deep, record):
    with Session(port, alias, key, d1, fast, deep, record) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        worker.start()
        try:
            yield server
        finally:
            server.stopping.set()
            server.shutdown()
            worker.join()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()


def usage_counts(usage):
    """Only copy known integer counters. Unsupported metrics remain absent."""
    if not isinstance(usage, dict):
        return {}
    counts = {}
    for block, keys in [(usage, ("prompt_tokens", "completion_tokens")),
                        (usage.get("prompt_tokens_details"), ("cached_tokens",)),
                        (usage.get("completion_tokens_details"), ("reasoning_tokens",))]:
        if isinstance(block, dict):
            for key in keys:
                value = block.get(key)
                if type(value) is int and value >= 0:
                    counts[key] = value
    if 0 <= counts.get("cached_tokens", -1) <= counts.get("prompt_tokens", -1):
        counts["uncached_tokens"] = counts["prompt_tokens"] - counts["cached_tokens"]
    return counts


class Handler(BaseHTTPRequestHandler):
    # One request per connection. A dropped downstream must retire its upstream,
    # even if llama-server hasn't produced headers or its first token yet.
    timeout = 10

    def log_message(self, *args):
        pass

    def reply(self, status, obj):
        data = encode(obj)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        offered = self.headers.get("Authorization", "").encode("latin-1")
        return secrets.compare_digest(offered, ("Bearer " + self.server.token).encode())

    def do_GET(self):
        if self.path in ("/health", "/v1", "/v1/"):
            self.reply(200, {"status": "ok"})
        elif self.path == "/v1/models" and self.authorized():
            self.reply(200, {"object": "list", "data": [{"id": self.server.alias, "object": "model"}]})
        else:
            self.reply(404, {})

    def do_POST(self):
        if self.path != CHAT:
            return self.reply(404, {})
        if not self.authorized():
            return self.reply(401, {})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if (not 0 < size <= MAX_REQUEST or "Transfer-Encoding" in self.headers
                    or len(self.headers.get_all("Content-Length", [])) != 1):
                return self.reply(413, {})
            raw = self.rfile.read(size)
            if len(raw) != size:
                return self.reply(400, {})
            body = json.loads(raw)
            if (not isinstance(body, dict) or body.get("model") != self.server.alias
                    or body.get("stream") is not True or not isinstance(body.get("messages"), list)
                    or not body["messages"] or not all(isinstance(m, dict) for m in body["messages"])):
                return self.reply(400, {})
        except IO_ERRORS:
            return self.reply(400, {})

        self.start = time.monotonic()
        mode = "shared" if self.server.backends["fast"] == self.server.backends["deep"] else "dual"
        self.metrics = {"mode": mode, "tier": "local", "reason": "unrouted", "status": "error"}
        self.streaming = False
        self.cancelled = threading.Event()
        self.complete = threading.Event()
        self.upstream = None
        watcher = threading.Thread(target=self.watch, daemon=True)
        watcher.start()
        try:
            route = choose(body["messages"], self.classify)
            self.metrics.update(tier=route.tier, reason=route.reason, route_ms=self.ms())
            if self.cancelled.is_set():
                return
            if route.tier == "local":
                self.hold(route.reason)
            else:
                target = self.server.backends[route.tier]
                self.relay(target, upstream_payload(body, route, target.alias))
            self.metrics["status"] = "ok"
        except IO_ERRORS:
            if not self.streaming and not self.cancelled.is_set():
                with suppress(OSError):
                    self.reply(502, {"error": {"message": "Desktop model unavailable"}})
        finally:
            self.complete.set()
            if self.cancelled.is_set():
                self.metrics["status"] = "cancelled"
            self.metrics["total_ms"] = self.ms()
            self.server.record(self.metrics)

    def ms(self):
        return round((time.monotonic() - self.start) * 1000, 2)

    def watch(self):
        while not self.complete.wait(0.025):
            try:
                gone = select.select([self.connection], [], [], 0)[0]
            except (OSError, ValueError):
                gone = True
            if gone or self.server.stopping.is_set() or self.ms() > 89000:
                self.cancelled.set()
                sock = self.upstream
                if sock is not None:
                    with suppress(OSError):
                        sock.shutdown(socket.SHUT_RDWR)
                return

    @contextmanager
    def post(self, port, path, data, timeout, key=None):
        client = http.client.HTTPConnection(LOOP, port, timeout=timeout)
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        try:
            client.connect()
            self.upstream = client.sock
            if self.cancelled.is_set() or self.server.stopping.is_set():
                raise ConnectionAbortedError
            client.request("POST", path, encode(data), headers)
            with client.getresponse() as response:
                if response.status != 200:
                    raise ValueError("Unexpected backend HTTP status")
                yield response
        finally:
            self.upstream = None
            client.close()

    def classify(self, text):
        # The optional routing question is independent of DeskDive's own d1 checks.
        d1 = self.server.d1
        try:
            with self.post(d1.port, "/v1/systemone", classify_payload(text, d1.alias), 0.35) as res:
                return classify_score(json.loads(res.read(65536)))
        except IO_ERRORS:
            return None

    def write_sse(self, data):
        try:
            self.wfile.write(data)
        except OSError:
            self.cancelled.set()
            raise

    def headers_sse(self):
        self.streaming = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

    def hold(self, reason):
        text = ("连续两轮未能完成操作，已停止重试。请检查当前画面并给出新指令。"
                if reason == "repeated_failure" else
                "操作结果需要核对。请检查当前画面后再继续，我不会自动重试。")
        choice = {"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        self.headers_sse()
        self.write_sse(b"data: " + encode({"choices": [choice]}) + b"\n\ndata: [DONE]\n\n")

    def relay(self, target, payload):
        with self.post(target.port, CHAT, payload, 85, self.server.key) as res:
            if res.headers.get_content_type() != "text/event-stream":
                raise ValueError("Expected SSE")
            self.headers_sse()
            while not self.cancelled.is_set():
                line = res.readline(MAX_LINE + 1)
                if not line or len(line) > MAX_LINE:
                    raise ValueError("Incomplete or oversized SSE")
                if line.startswith(b"data:"):
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        if "first_output_ms" not in self.metrics:
                            raise ValueError("Empty stream")
                        self.write_sse(b"data: [DONE]\n\n")
                        return
                    event = json.loads(data)
                    if not isinstance(event, dict) or "error" in event:
                        raise ValueError("Upstream error")
                    self.metrics.update(usage_counts(event.get("usage")))
                    for item in event.get("choices", []):
                        if not isinstance(item, dict) or item.get("finish_reason") in ("length", "content_filter"):
                            raise ValueError("Truncated completion")
                        delta = item.get("delta") or {}
                        if not isinstance(delta, dict):
                            raise ValueError("Bad stream delta")
                        if delta.get("content") or delta.get("tool_calls") or delta.get("reasoning_content"):
                            self.metrics.setdefault("first_output_ms", self.ms())
                        if delta.get("tool_calls"):
                            self.metrics.setdefault("first_tool_ms", self.ms())
                # Pass through partial tool arguments, reasoning and usage unmodified.
                if not self.cancelled.is_set():
                    self.write_sse(line)
