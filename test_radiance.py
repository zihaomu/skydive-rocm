import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import desk395 as app


class RadianceTests(unittest.TestCase):
    def test_yaml(self):
        yaml = app.radiance_config('/folder/a: "model".rad', "fast")
        self.assertIn('model: "/folder/a: \\"model\\".rad"', yaml)
        for fragment in ("api-key-env: RADIANCE_API_KEY", "host: 127.0.0.1",
                         "port: 18240", "desk-qwen4:", "tp: 2", "kv-cache-dtype: i4r",
                         "num-speculative-tokens: 3", "checkpoint-slots: 32", "max-model-len: 16384"):
            self.assertIn(fragment, yaml)
        self.assertNotIn("api-key:", yaml)
        with self.assertRaises(ValueError):
            app.radiance_config("model.gguf", "fast")

    @unittest.skipUnless(sys.platform.startswith("linux"), "real POSIX file permissions")
    def test_radiance_key_and_gpu_selection(self):
        previous = os.umask(0o077)
        self.addCleanup(os.umask, previous)
        with tempfile.TemporaryDirectory() as tmp, patch.object(Path, "home", return_value=Path(tmp)):
            bundle = Path(tmp) / "m.rad"
            bundle.touch()
            calls = []

            def start(cmd, env):
                config = Path(cmd[2]).read_text(encoding="utf-8")
                calls.append((cmd, env["HIP_VISIBLE_DEVICES"], env["RADIANCE_API_KEY"], config))
                return 0

            with patch.object(app.subprocess, "call", side_effect=start):
                base = ["qwen", "--engine", "radiance", "--model", str(bundle)]
                self.assertEqual(app.main(base + ["--check"]), 0)
                self.assertEqual(app.main(base + ["--tier", "deep", "--context", "147456"]), 0)
                with self.assertRaises(ValueError):
                    app.main(base + ["--gpu", "7"])
                with self.assertRaises(ValueError):
                    app.main(base + ["--mmproj", "mm.gguf"])
                key = (Path(tmp) / app.KEY)
                self.assertEqual(key.stat().st_mode & 0o077, 0)
                self.assertEqual(calls[0][2], key.read_text().strip())
                key.chmod(0o644)
                with self.assertRaises(ValueError):
                    app.main(base)
            fast, deep = calls
            self.assertEqual(fast[0][-1], "--check")
            self.assertNotIn("--check", deep[0])
            self.assertEqual((fast[1], deep[1]), ("0,1", "2,3"))
            self.assertEqual(fast[2], deep[2])
            self.assertIn("port: 18241", deep[3])
            self.assertIn("desk-qwen4-deep:", deep[3])
            self.assertIn("max-model-len: 147456", deep[3])
            self.assertNotIn(deep[2], deep[3])
            self.assertNotIn(deep[2], deep[0])
            self.assertFalse(Path(deep[0][2]).exists())


if __name__ == "__main__":
    unittest.main()
