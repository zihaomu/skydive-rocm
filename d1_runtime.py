"""Launch local d1 in WSL2/HIP, or explicitly request native Windows/Vulkan."""
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import socket
import subprocess
import sys

DEFAULT_DISTRO = "Ubuntu-24.04"
HIP_BUILD = ".local/share/skydive-rocm/llama-b13562-gfx1151/bin/llama-server"


def wsl_command(args, root):
    distro = args.distro or DEFAULT_DISTRO
    if not distro.strip() or distro.startswith("-") or any(c in distro for c in "\r\n\0"):
        raise ValueError("Pass a distribution name from wsl.exe --list --verbose.")
    # Run the same checkout in Linux. No shell interpolation or host-side model downloads.
    cmd = ["wsl.exe", "--distribution", distro, "--cd", str(root), "--exec",
           "python3", "-B", "desk395.py", "d1", "--backend", "wsl-rocm"]
    for flag in ("server", "model", "mmproj", "device"):
        value = getattr(args, flag)
        if value:
            if flag != "device" and PureWindowsPath(value).drive:
                raise ValueError(f"--{flag} must use a WSL path, e.g. /mnt/d/models/file.gguf")
            cmd.extend(["--" + flag, value])
    if args.check:
        cmd.append("--check")
    return cmd


def pick_device(output, backend, requested=None):
    """Read actual --list-devices records, ignoring backend initialization chatter."""
    prefix = r"(?:ROCm|HIP)" if backend == "wsl-rocm" else "Vulkan"
    lines = re.sub(r"\x1b\[[0-9;]*m", "", output)
    records = re.findall(rf"^[ \t]*({prefix}\d+):[ \t]*(.*)$", lines, flags=re.M | re.I)
    choices = dict(records)
    if requested:
        if requested not in choices:
            raise ValueError(f"{requested} unavailable for {backend}. Found {list(choices)}.")
        return requested
    if not choices:
        raise ValueError(f"No {backend} GPU in llama-server --list-devices. Check the build and driver.")
    target = [name for name, desc in records if re.search(r"8060S|gfx1151", desc, flags=re.I)]
    if len(target) == 1:
        return target[0]
    if len(choices) == 1:
        return next(iter(choices))
    raise ValueError(f"Select the intended GPU with --device from {list(choices)}.")


def server_path(args):
    program = args.server
    if not program and args.backend == "wsl-rocm":
        built = Path.home() / HIP_BUILD
        if built.is_file():
            program = str(built)
    executable = shutil.which(os.path.expanduser(program or "llama-server"))
    if not executable:
        raise ValueError(f"Missing {args.backend} llama-server. See README or set --server.")
    if args.backend == "wsl-rocm" and executable.lower().endswith(".exe"):
        raise ValueError("Select a Linux HIP binary inside WSL, not a Windows executable.")
    return executable


def require_free_port(port):
    # A short connect timeout can falsely reject a free Windows loopback port.
    # Bind briefly without listening, then release it for llama-server.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sys.platform.startswith("linux"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            raise ValueError(f"Local port {port} unavailable. Stop the old d1 server or check port reservations.") from exc


def start(args, cmd, port):
    windows = sys.platform == "win32"
    if args.backend == "wsl-rocm" and windows:
        if not shutil.which("wsl.exe"):
            raise ValueError("WSL2 is unavailable. Install WSL2 or explicitly use --backend vulkan.")
        child = wsl_command(args, Path(__file__).resolve().parent)
        if not args.check:
            require_free_port(port)
        print(f"Starting WSL2 distribution {args.distro or DEFAULT_DISTRO}", flush=True)
        return subprocess.call(child)

    if args.distro:
        raise ValueError("--distro only selects the WSL2 distribution from Windows.")
    if args.backend == "wsl-rocm":
        if not sys.platform.startswith("linux") or not Path("/dev/dxg").exists():
            raise ValueError("WSL2 /dev/dxg missing. Check WSL version and the Windows GPU driver.")
        print("WSL2 /dev/dxg present", flush=True)
    elif not windows:
        raise ValueError("Launch --backend vulkan from Windows PowerShell.")

    cmd[0] = server_path(args)
    print(f"Checking {cmd[0]}", flush=True)
    info = subprocess.run([cmd[0], "--list-devices"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", timeout=60)
    print(info.stdout.strip(), flush=True)
    info.check_returncode()
    device = pick_device(info.stdout, args.backend, args.device)
    print(f"d1 backend={args.backend} device={device} target=127.0.0.1:{port}", flush=True)
    if args.check:
        return 0

    require_free_port(port)
    if args.model:
        for flag in ("-m", "--mmproj"):
            index = cmd.index(flag) + 1
            path = Path(cmd[index]).expanduser()
            if not path.is_file():
                raise ValueError(f"File missing in {args.backend}: {path}")
            cmd[index] = str(path)
    cmd.extend(["--device", device])
    if not windows:
        # Replace the WSL child so Ctrl+C reaches the foreground model process.
        return os.execv(cmd[0], cmd)
    return subprocess.call(cmd)
