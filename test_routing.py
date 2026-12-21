import json
import tomllib
import unittest
from unittest.mock import Mock, patch

import desk395 as app
import routing


def user(text):
    return {"role": "user", "content": text}


def tool(status, **kwargs):
    return {"role": "tool", "tool_call_id": "call_1",
            "content": json.dumps({"status": status, **kwargs})}


class RoutingTests(unittest.TestCase):
    def test_rules_and_ambiguous(self):
        for text, tier in [("打开浏览器", "fast"), ("Click Save", "fast"),
                           ("深入分析原因", "deep"), ("重新规划", "deep")]:
            score = Mock()
            self.assertEqual(routing.choose([user(text)], score).tier, tier)
            score.assert_not_called()
        for probability, expected in [(0, "fast"), (.799, "fast"), (.8, "deep"), (None, "fast")]:
            score = Mock(return_value=probability)
            text = "打开表格再比较各部门预算"
            self.assertEqual(routing.choose([user(text)], score).tier, expected)
            score.assert_called_once_with(text)

    def test_tool_batches_and_history(self):
        assistant = {"role": "assistant", "tool_calls": []}
        frame = user([{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}}])
        start = [user("深度规划"), assistant]
        failed = start + [tool("failed"), tool("skipped"), frame]
        score = Mock()
        self.assertEqual(routing.choose(failed, score).reason, "recover")
        self.assertEqual(routing.choose(failed + [assistant, tool("failed")], score).reason,
                         "repeated_failure")
        for result in (tool("verified", verdict={"confirmed": {"reason": "saved"}}),
                       tool("executed"), tool("planned")):
            self.assertEqual(routing.choose(failed + [assistant, result, frame], score).tier, "fast")
        self.assertEqual(routing.choose(start + [tool("verified", verdict={"contradicted": {}})],
                                        score).tier, "deep")
        for result in (tool("applied_unverified", retryable=False), tool("nack"),
                       tool("verified", verdict={"uncertain": {}}), tool("unknown"),
                       {"role": "tool", "content": "bad"}):
            items = start + [result, tool("failed"), frame]
            self.assertEqual(routing.choose(items, score).tier, "local")
            self.assertEqual(routing.choose(items + [user("点击保存")], score).tier, "fast")
        score.assert_not_called()

    def test_score_validation(self):
        for v in (True, -1, 2, "0.1", float("nan")):
            with self.assertRaises(ValueError):
                routing.classify_score({"answers": {"plan": {"type": "noul", "noul": v}}})

    def test_profiles_and_legacy(self):
        q = app.model_cmd("qwen", "file", tier="deep")
        for flag, expected in [("--port", "18241"), ("--reasoning", "on"),
                               ("--reasoning-effort", "high"), ("--alias", app.DEEP_ALIAS)]:
            self.assertEqual(q[q.index(flag) + 1], expected)
        self.assertEqual(app.ssh_args("server").count("-L"), 2)
        self.assertEqual(app.ssh_args("server", True).count("-L"), 1)
        cfg = tomllib.loads(app.config(single=True))
        self.assertEqual(cfg["providers"]["qwen4"]["model"], app.QALIAS)
        self.assertIn("18240", cfg["providers"]["qwen4"]["endpoint"])
        self.assertEqual(cfg["control"]["execution_mode"], "dry_run")
        with patch.object(app, "request", return_value=('{"data":[{"id":"desk-qwen4"}]}', 1)):
            app.check_backends("key", True)
            with self.assertRaisesRegex(ValueError, "18241"):
                app.check_backends("key", False)


if __name__ == "__main__":
    unittest.main()
