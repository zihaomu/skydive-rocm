"""Real loopback HTTP, synthetic DeskDive client and model servers. No GPU/SSH required."""
from contextlib import chdir, contextmanager, ExitStack, redirect_stdout, redirect_stderr
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import desk395 as app
from gateway import gateway, CHAT, Endpoint, encode, usage_counts
from report import summary
from test_desk395 import stream
from test_routing import user, tool


@contextmanager
def backend(reply):
    class Peer(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply(self, body)

    with ThreadingHTTPServer((app.LOOP, 0), Peer) as server:
        t = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        t.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            t.join()


def send(peer, data, mime="text/event-stream", status=200):
    peer.send_response(status)
    peer.send_header("Content-Type", mime)
    peer.end_headers()
    peer.wfile.write(data)


def payload(messages):
    return {"model": app.AUTO_ALIAS, "messages": messages, "stream": True,
            "tools": [{"type": "function", "function": {"name": "click"}}],
            "chat_template_kwargs": {"enable_thinking": False}}


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.calls = []
        self.log = []
        self.waiting = threading.Event()
        self.disconnected = threading.Event()
        self.score = .93
        self.d1 = self.stack.enter_context(backend(self.classifier))
        self.fast = self.stack.enter_context(backend(self.model))
        self.deep = self.stack.enter_context(backend(self.model))
        self.gw = self.stack.enter_context(gateway(
            0, app.AUTO_ALIAS, "private-upstream-key", Endpoint(self.d1, app.DALIAS),
            Endpoint(self.fast, app.QALIAS), Endpoint(self.deep, app.DEEP_ALIAS), self.log.append))
        self.port = self.gw.server_port

    def classifier(self, peer, body):
        self.calls.append((peer.server.server_port, peer.headers.get("Authorization"), body))
        send(peer, encode({"answers": {"plan": {"type": "noul", "noul": self.score}}}),
             "application/json")

    def model(self, peer, body):
        self.calls.append((peer.server.server_port, peer.headers.get("Authorization"), body))
        content = body["messages"][-1].get("content")
        if content in ("深度规划 stall", "深度规划 partial"):
            peer.connection.settimeout(4)
            if content == "深度规划 partial":
                # Keep the backend open after the first event. A buffering proxy would hang here.
                send(peer, b'data: {"choices":[{"delta":{"reasoning_content":"working"}}]}\n\n')
            self.waiting.set()
            try:
                if peer.connection.recv(1) == b"":
                    self.disconnected.set()
            except ConnectionResetError:
                self.disconnected.set()
            return
        if content == "点击故障":
            return send(peer, b"private-upstream-key", "application/json", 500)
        if content == "点击截断":
            return send(peer, b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n')
        x, y = .2, .25
        if isinstance(content, list) and "image_url" in content[0]:
            for cx, cy in app.TARGETS:
                if content[0]["image_url"]["url"] == app.picture(cx, cy):
                    x, y = cx/960, cy/540
        usage = 'data: {"choices":[],"usage":{"prompt_tokens":900,"completion_tokens":53,' \
                '"prompt_tokens_details":{"cached_tokens":700}}}\n\n'
        send(peer, stream(x, y).replace("data: [DONE]", usage + "data: [DONE]\n\n").encode())

    def post(self, messages):
        return app.request(self.port, CHAT, payload(messages), self.gw.token)[0]

    def test_d1_deep_then_fast_preserves_image_and_tool(self):
        messages = [user("请梳理这几份报告")]
        self.assertEqual(app.parse_point(self.post(messages)), (.2, .25))
        self.assertEqual([p for p, _, _ in self.calls], [self.d1, self.deep])
        _, token, local = self.calls[0]
        self.assertIsNone(token)
        self.assertEqual(local["state"], {"instruction": messages[0]["content"]})
        _, token, deep = self.calls[1]
        self.assertEqual(token, "Bearer private-upstream-key")
        self.assertEqual(deep["reasoning_effort"], "high")
        self.assertEqual(deep["model"], app.DEEP_ALIAS)
        self.assertTrue(deep["chat_template_kwargs"]["enable_thinking"])
        messages += [{"role": "assistant", "tool_calls": []}, tool("executed"),
                     user([{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}}])]
        self.post(messages)
        port, _, fast = self.calls[-1]
        self.assertEqual(port, self.fast)
        self.assertEqual(fast["messages"], messages)
        self.assertEqual(fast["tools"], payload(messages)["tools"])
        self.assertFalse(fast["chat_template_kwargs"]["enable_thinking"])
        self.assertNotIn("reasoning_effort", fast)
        self.assertEqual([row["reason"] for row in self.log], ["d1_plan", "progress"])
        self.assertEqual(self.log[0]["uncached_tokens"], 200)
        self.assertLessEqual(self.log[0]["first_tool_ms"], self.log[0]["total_ms"])
        for secret in ["报告", "private", "base64", self.gw.token]:
            self.assertNotIn(secret, json.dumps(self.log, ensure_ascii=False))

    def test_recovery_hold_and_new_turn(self):
        failed = [user("点击保存"), tool("failed")]
        self.post(failed)
        self.assertEqual(self.calls[-1][0], self.deep)
        uncertain = failed + [{"role": "assistant"}, tool("applied_unverified", retryable=False)]
        result = self.post(uncertain)
        self.assertIn("[DONE]", result)
        self.assertNotIn("tool_calls", result)
        self.assertEqual(len(self.calls), 1)
        self.post(uncertain + [user("点击另存为")])
        self.assertEqual(self.calls[-1][0], self.fast)

    def test_malformed_d1_is_not_a_permission(self):
        self.score = "bad"
        self.post([user("处理表格")])
        self.assertEqual(self.log[-1]["reason"], "classifier_unavailable")
        self.assertEqual(self.calls[-1][0], self.fast)

    def test_fail_closed_and_never_replay(self):
        with self.assertRaisesRegex(ValueError, "401"):
            app.request(self.port, CHAT, payload([user("test")]), "private-upstream-key")
        with self.assertRaisesRegex(ValueError, "400"):
            app.request(self.port, CHAT, {"stream": False}, self.gw.token)
        self.assertFalse(self.calls)
        with self.assertRaisesRegex(ValueError, "502"):
            self.post([user("点击故障")])
        self.assertNotIn("[DONE]", self.post([user("点击截断")]))
        self.assertEqual([row["status"] for row in self.log], ["error", "error"])
        self.assertEqual([p for p, _, _ in self.calls], [self.fast, self.fast])

    def test_cancel_while_waiting_for_first_token(self):
        client = http.client.HTTPConnection(app.LOOP, self.port, timeout=3)
        client.request("POST", CHAT, encode(payload([user("深度规划 stall")])),
                       {"Authorization": "Bearer " + self.gw.token})
        self.assertTrue(self.waiting.wait(2))
        client.close()
        self.assertTrue(self.disconnected.wait(2), "old deep connection still alive")
        self.assertEqual(app.parse_point(self.post([user("点击草稿")])), (.2, .25))
        self.assertEqual(self.calls[-1][0], self.fast)
        self.assertIn("cancelled", [row["status"] for row in self.log])

    def test_stream_and_interrupt_before_tools(self):
        client = http.client.HTTPConnection(app.LOOP, self.port, timeout=2)
        try:
            client.request("POST", CHAT, encode(payload([user("深度规划 partial")])),
                           {"Authorization": "Bearer " + self.gw.token})
            with client.getresponse() as response:
                self.assertIn(b"reasoning_content", response.readline())
        finally:
            client.close()
        self.assertTrue(self.disconnected.wait(2))
        self.post([user("打开文档")])
        self.assertEqual([p for p, _, _ in self.calls], [self.deep, self.fast])
        self.assertIn("cancelled", [row["status"] for row in self.log])

    def test_counters_and_failures(self):
        self.assertEqual(usage_counts(None), {})
        self.assertEqual(usage_counts({"prompt_tokens": 100, "secret": "x"}), {"prompt_tokens": 100})
        self.assertNotIn("uncached_tokens", usage_counts({"prompt_tokens": 10,
                                                          "prompt_tokens_details": {"cached_tokens": 11}}))
        rows = [{"tier": "fast", "status": status, "reason": "simple", "total_ms": n}
                for status, n in [("ok", 10), ("ok", 20), ("cancelled", 300), ("error", 500)]]
        self.assertIn("p95=    20.0", summary(rows))

    def test_probe_through_cli(self):
        real_request = app.request

        def fake_readiness(port, path, body=None, key=None):
            if path == "/health":
                return "{}", 1
            if path == "/v1/models":
                alias = app.QALIAS if port == self.fast else app.DEEP_ALIAS
                return json.dumps({"data": [{"id": alias}]}), 1
            if path == "/v1/systemone" and "plan" not in body["questions"]:
                name = next(iter(body["questions"]))
                imgs = body.get("images")
                yes = (imgs[0] != imgs[1]) if imgs else "助手" in body["state"]["transcript"]
                return json.dumps({"answers": {name: {"type": "noul", "noul": int(yes)}}}), 1
            return real_request(port, path, body, key)

        with tempfile.TemporaryDirectory() as folder, chdir(folder), \
                patch.multiple(app, QPORT=self.fast, DPORT=self.d1, DEEP_PORT=self.deep,
                            request=fake_readiness), patch.object(app, "tunnel") as tunnel, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            tunnel.return_value.__enter__.return_value = "secret"
            self.assertEqual(app.main(["probe", "fakehost"]), 0)
            self.assertEqual([p for p, _, _ in self.calls], [self.d1] + [self.fast]*4 + [self.deep])
            self.calls.clear()
            self.assertEqual(app.main(["probe", "fakehost", "--shared", "--trace"]), 0)
            tunnel.assert_called_with("fakehost", True)
            self.assertEqual([p for p, _, _ in self.calls], [self.d1] + [self.fast]*5)
            self.assertEqual(self.calls[-1][2]["reasoning_effort"], "high")
            self.assertEqual(self.calls[-1][2]["model"], app.QALIAS)
            trace = next(Path("results").glob("routes-*.jsonl")).read_text(encoding="utf-8")
            self.assertNotIn("secret", trace)
            self.assertNotIn("image", trace)
            rows = [json.loads(line) for line in trace.splitlines()]
            self.assertEqual([r["tier"] for r in rows], ["fast"]*4 + ["deep"])
            self.assertTrue(all(r["mode"] == "shared" for r in rows))
            self.assertIn("uncached_tokens", summary(rows))


if __name__ == "__main__":
    unittest.main()
