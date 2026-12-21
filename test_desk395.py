import base64
import contextlib
import io
import json
from pathlib import Path
import struct
import tomllib
import unittest
from unittest.mock import patch
import zlib

import desk395 as app


def stream(x, y, name="click", count=1):
    args = json.dumps({"target": {"point": {"x": x, "y": y}}, "count": count})
    def event(fn):
        delta = {"tool_calls": [{"index": 0, "function": fn}]}
        return "data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n"
    return event({"name": name, "arguments": args[:11]}) + event({"arguments": args[11:]}) + "data: [DONE]"


class Tests(unittest.TestCase):
    def test_checked_in_voice_config(self):
        sample = Path(__file__).parent / "examples" / "desk395.voice.toml"
        self.assertEqual(tomllib.loads(sample.read_text(encoding="utf-8")),
                         tomllib.loads(app.config(voice=True)))

    def test_config(self):
        for voice in (False, True):
            for confirm in (False, True):
                cfg = tomllib.loads(app.config(voice, confirm))
                self.assertEqual(cfg["control"]["execution_mode"], "step_confirm" if confirm else "dry_run")
                self.assertFalse(cfg["control"]["wake_enabled"])
                self.assertEqual(cfg["routing"]["speech"], "whisper" if voice else "disabled")
                self.assertEqual(cfg["routing"]["brain"], "qwen4")
                self.assertEqual(cfg["routing"]["decide"], "d1")
                self.assertEqual(cfg["routing"]["verify"], "d1")
                self.assertEqual(cfg["providers"]["d1"]["protocol"], "systemone")
                for provider in cfg["providers"].values():
                    self.assertTrue(provider["endpoint"].startswith("http://127.0.0.1:"))

    def test_models(self):
        q = app.model_cmd("qwen", "fakefile")
        self.assertIn("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M", q)
        self.assertIn("--api-key-file", q)
        self.assertIn("--jinja", q)
        self.assertIn("LiquidAI/d1-2B-GGUF:Q8_0", app.model_cmd("d1"))
        d = app.model_cmd("d1", model="m", mmproj="p")
        self.assertNotIn("-hf", d)
        self.assertIn("--mmproj", d)
        with self.assertRaises(ValueError):
            app.model_cmd("d1", model="m")

    def test_tunnel(self):
        args = app.ssh_args("my-server")
        self.assertIn("StrictHostKeyChecking=yes", args)
        self.assertIn("127.0.0.1:18240:127.0.0.1:18240", args)
        for bad in ("-Foops", "my host", "host;ls", "host\nother"):
            with self.assertRaises(ValueError):
                app.ssh_args(bad)

    def test_synthetic_image(self):
        for x, y in app.TARGETS:
            png = base64.b64decode(app.picture(x, y).split(",")[1])
            self.assertEqual(struct.unpack(">II", png[16:24]), (960, 540))
            size = struct.unpack(">I", png[33:37])[0]
            rows = zlib.decompress(png[41:41+size])
            self.assertEqual(len(rows), 540 * 2881)
            for a, b in app.TARGETS:
                at = 2881 * b + 1 + a * 3
                self.assertEqual(rows[at:at+3] == b"\x05\x55\xed", (a, b) == (x, y))

    def test_sse(self):
        self.assertEqual(app.parse_point(stream(0.2, 0.25)), (0.2, 0.25))
        for bad in [stream(1.1, 0.5), stream(192, 135), stream(True, 0.2), stream(.2, .25, "move"),
                    stream(.2, .25, count=2), stream(.2, .25).split("data: [DONE]")[0],
                    stream(.1, .2).replace('"index": 0', '"index": 1')]:
            with self.assertRaises(ValueError):
                app.parse_point(bad)

    def test_mock_probe(self):
        def synthetic(port, path, body, key=None):
            if port == app.DPORT:
                self.assertIsNone(key)
                self.assertEqual(path, "/v1/systemone")
                name = next(iter(body["questions"]))
                self.assertEqual(body["questions"][name]["type"], "noul")
                images = body.get("images")
                truth = images[0] != images[1] if images else "助手" in body["state"]["transcript"]
                result = {name: {"type": "noul", "noul": 0.9 if truth else 0.1}}
                return json.dumps({"answers": result}), 2
            self.assertEqual(key, "fake")
            self.assertEqual(path, "/v1/chat/completions")
            self.assertTrue(body["stream"])
            card = body["messages"][0]["content"][0]["image_url"]["url"]
            for x, y in app.TARGETS:
                if card == app.picture(x, y):
                    return stream(x/960, y/540), 5
            self.fail("unexpected image")
        with patch.object(app, "request", side_effect=synthetic), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(app.probe("fake", 1), 0)

    def test_misses(self):
        with patch.object(app, "request", return_value=(stream(.5,.5), 1)), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(app.qwen_probe("fake")[0], 0)
        wrong = '{"answers":{"command":{"type":"noul","noul":1.5}}}'
        with patch.object(app, "request", return_value=(wrong, 2)), self.assertRaises(ValueError):
            app.d1_probe()


if __name__ == "__main__":
    unittest.main()
