"""Offline backend selection, local probe and failure handling."""
import contextlib
import io
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import d1_runtime as runtime
import desk395 as app


HIP = "ggml_cuda_init: found 1 ROCm devices:\nAvailable devices:\n ROCm0: AMD Radeon 8060S Graphics\n"
VK = "Available devices:\n Vulkan0: Discrete\n Vulkan1: AMD Radeon 8060S Graphics\n"


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_windows_default_uses_wsl(self):
        with patch.object(runtime.sys, "platform", "win32"), patch.object(runtime.shutil, "which", return_value="wsl.exe"), \
                patch.object(runtime, "require_free_port") as guard, patch.object(subprocess, "call", return_value=3) as launch:
            self.assertEqual(app.main(["d1"]), 3)
            guard.assert_called_once_with(app.DPORT)
            cmd = launch.call_args.args[0]
            self.assertEqual(cmd[:4], ["wsl.exe", "--distribution", "Ubuntu-24.04", "--cd"])
            self.assertEqual(Path(cmd[4]), Path(app.__file__).resolve().parent)
            self.assertEqual(cmd[5:], ["--exec", "python3", "-B", "desk395.py", "d1", "--backend", "wsl-rocm"])

    def test_wsl_path_and_device_forwarding(self):
        with patch.object(runtime.sys, "platform", "win32"), patch.object(runtime.shutil, "which", return_value="wsl.exe"), \
                patch.object(subprocess, "call", return_value=0) as launch:
            app.main(["d1", "--check", "--distro", "Ubuntu", "--server", "/home/me/my build/llama-server",
                      "--model", "/mnt/d/my weights/model.gguf", "--mmproj", "/mnt/d/vision.gguf", "--device", "ROCm2"])
            cmd = launch.call_args.args[0]
            self.assertEqual(cmd[2], "Ubuntu")
            self.assertEqual(cmd[cmd.index("--model")+1], "/mnt/d/my weights/model.gguf")
            self.assertEqual(cmd[cmd.index("--mmproj")+1], "/mnt/d/vision.gguf")
            self.assertEqual(cmd[cmd.index("--server")+1], "/home/me/my build/llama-server")
            self.assertIn("--check", cmd)
            self.assertIn("ROCm2", cmd)
            with self.assertRaisesRegex(ValueError, "WSL path"):
                app.main(["d1", "--check", "--server", r"C:\Bad.exe"])
            launch.assert_called_once()

    def test_no_implicit_fallback(self):
        with patch.object(runtime.sys, "platform", "win32"), patch.object(runtime.shutil, "which", return_value=None), \
                patch.object(subprocess, "call") as launch:
            with self.assertRaisesRegex(ValueError, "WSL2"):
                app.main(["d1"])
            launch.assert_not_called()
        with patch.object(runtime.sys, "platform", "linux"), patch.object(Path, "exists", return_value=False):
            with self.assertRaisesRegex(ValueError, "/dev/dxg"):
                app.main(["d1", "--check"])
            with self.assertRaisesRegex(ValueError, "Windows"):
                app.main(["d1", "--backend", "vulkan"])

    def test_device_matching(self):
        self.assertEqual(runtime.pick_device(HIP, "wsl-rocm"), "ROCm0")
        self.assertEqual(runtime.pick_device(" HIP0: gfx1151", "wsl-rocm"), "HIP0")
        self.assertEqual(runtime.pick_device(VK, "vulkan"), "Vulkan1")
        self.assertEqual(runtime.pick_device(VK, "vulkan", "Vulkan0"), "Vulkan0")
        for device_list, backend, choice in [(HIP, "vulkan", None), (VK, "wsl-rocm", None),
                                              ("CPU: Ryzen", "wsl-rocm", None),
                                              (HIP, "wsl-rocm", "ROCm1"),
                                              ("Vulkan0: A\nVulkan1: B", "vulkan", None)]:
            with self.assertRaises(ValueError):
                runtime.pick_device(device_list, backend, choice)

    def test_native_vulkan_same_endpoint(self):
        with patch.object(runtime.sys, "platform", "win32"), patch.object(runtime, "server_path", return_value="vk.exe"), \
                patch.object(runtime, "require_free_port"), patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, VK)), \
                patch.object(subprocess, "call", return_value=0) as launch:
            self.assertEqual(app.main(["d1", "--backend", "vulkan", "--check"]), 0)
            launch.assert_not_called()
            self.assertEqual(app.main(["d1", "--backend", "vulkan"]), 0)
            cmd = launch.call_args.args[0]
            self.assertEqual(cmd, ["vk.exe"] + app.model_cmd("d1")[1:] + ["--device", "Vulkan1"])
            self.assertEqual(cmd[cmd.index("--host")+1], "127.0.0.1")
            self.assertEqual(cmd[cmd.index("--port")+1], str(app.DPORT))

    def test_linux_child_checks_and_execs_hip(self):
        with patch.object(runtime.sys, "platform", "linux"), patch.object(Path, "exists", return_value=True), \
                patch.object(runtime, "server_path", return_value="/opt/llama-server"), patch.object(runtime, "require_free_port"), \
                patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, HIP)) as devices, \
                patch.object(runtime.os, "execv") as launch:
            self.assertEqual(app.main(["d1", "--check"]), 0)
            self.assertEqual(devices.call_args.args[0], ["/opt/llama-server", "--list-devices"])
            launch.assert_not_called()
            app.main(["d1"])
            self.assertEqual(launch.call_args.args[1], ["/opt/llama-server"] + app.model_cmd("d1")[1:] + ["--device", "ROCm0"])

    def test_port_guard(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.listen()
            with self.assertRaisesRegex(ValueError, "unavailable"):
                runtime.require_free_port(port)
        runtime.require_free_port(port)

    def test_probe_only_no_ssh_no_capture(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(app, "Path", return_value=Path(tmp)), \
                patch.object(app, "tunnel") as ssh, patch.object(app, "request") as http, \
                patch.object(app, "d1_probe", side_effect=[
                    (0, {"command": [999, 999], "effect": [999, 999]}),
                    (4, {"command": [1, 2], "effect": [3, 4]}),
                    (3, {"command": [2, 3], "effect": [4, 5]})]):
            status = app.main(["probe-d1", "--rounds", "2", "--warmup", "--save", "wsl-rocm"])
            self.assertEqual(status, 2)
            http.assert_called_once_with(app.DPORT, "/health")
            ssh.assert_not_called()
            files = list(Path(tmp).glob("*.json"))
            self.assertEqual(len(files), 1)
            report = json.loads(files[0].read_text())
            self.assertEqual((report["correct"], report["total"]), (7, 8))
            self.assertEqual(report["median_ms"], {"command": 2, "effect": 4})
            self.assertNotIn("images", report)

    def test_probe_missing_service_before_ssh(self):
        with patch.object(app, "request", side_effect=ConnectionRefusedError()), patch.object(app, "tunnel") as ssh:
            with self.assertRaisesRegex(ValueError, "18202"):
                app.main(["run", "w7900"])
            ssh.assert_not_called()


if __name__ == "__main__":
    unittest.main()
