"""Windows DeskDive + WSL2 ROCm d1 (optional native Vulkan) + Linux W7900 Qwen4."""
import argparse
import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import tomllib
import zlib

LOOP = "127.0.0.1"
QPORT, DPORT, ASR = 18240, 18202, 18100
QALIAS, DALIAS = "desk-qwen4", "desk-d1"
KEY = ".local/share/desk395/qwen.key"


def config(voice=False, confirm=False):
    audio = f'''[providers.whisper]
kind = "openai-transcribe"
endpoint = "http://{LOOP}:{ASR}/v1"
model = "whisper-1"
''' if voice else ""
    return f'''version = 1

[providers.qwen4]
kind = "openai-compat"
endpoint = "http://{LOOP}:{QPORT}/v1"
model = "{QALIAS}"
api_key_env = "DESK395_KEY"
vision_max_edge = 1280
thinking = false

[providers.d1]
kind = "llama.cpp"
protocol = "systemone"
endpoint = "http://{LOOP}:{DPORT}/v1"
model = "{DALIAS}"
vision_max_edge = 768

{audio}
[routing]
brain = "qwen4"
decide = "d1"
verify = "d1"
motor = "direct"
speech = "{"whisper" if voice else "disabled"}"

[control]
execution_mode = "{"step_confirm" if confirm else "dry_run"}"
wake_enabled = false
action_block_enabled = false
pacing = "calm"
model_timeout_secs = 90
'''


def model_cmd(role, keyfile=None, model=None, mmproj=None):
    if bool(model) != bool(mmproj):
        raise ValueError("Supply both --model and --mmproj for local weights.")
    if role not in ("qwen", "d1"):
        raise ValueError("Invalid model role")
    qwen = role == "qwen"
    repo = ("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M" if qwen
            else "LiquidAI/d1-2B-GGUF:Q8_0")
    cmd = ["llama-server", "--host", LOOP, "--port", str(QPORT if qwen else DPORT),
           "--no-webui", "--alias", QALIAS if qwen else DALIAS, "-ngl", "99", "-np", "1"]
    cmd += ["-m", model, "--mmproj", mmproj] if model else ["-hf", repo]
    if qwen:
        if not keyfile:
            raise ValueError("Missing key file")
        return cmd + ["--api-key-file", str(keyfile), "-c", "16384", "--jinja", "--reasoning", "off"]
    return cmd + ["-b", "8192", "-ub", "8192"]


def serve(args):
    if args.action == "d1":
        # The standalone Qwen4 server needs only desk395.py.
        from d1_runtime import start
        return start(args, model_cmd("d1", model=args.model, mmproj=args.mmproj), DPORT)
    if not sys.platform.startswith("linux"):
        raise ValueError("Start qwen on the Linux W7900 server.")
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = str(args.gpu)
    os.umask(0o077)
    keyfile = Path.home() / KEY
    keyfile.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not keyfile.exists():
        with keyfile.open("x", encoding="ascii") as file:
            file.write(secrets.token_hex(32) + "\n")
    if (keyfile.is_symlink() or not keyfile.is_file() or keyfile.stat().st_mode & 0o077
            or not re.fullmatch(rb"[a-f0-9]{64}\n", keyfile.read_bytes())):
        raise ValueError("Expected an owner-only key file at " + str(keyfile))
    cmd = model_cmd("qwen", keyfile, args.model, args.mmproj)
    if args.server:
        cmd[0] = str(Path(args.server).expanduser())
    return subprocess.call(cmd, env=env)


def ssh_args(host):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", host):
        raise ValueError("Use a verified SSH alias or user@hostname.")
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ForwardAgent=no", "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=10",
            "-o", "ControlPath=none", "-o", "ControlMaster=no", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=2", "-L", f"{LOOP}:{QPORT}:{LOOP}:{QPORT}", host,
            f'cat "$HOME/{KEY}" && exec cat >/dev/null']


@contextmanager
def tunnel(host):
    p = subprocess.Popen(ssh_args(host), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        key = p.stdout.readline(128).strip()
        if not re.fullmatch(rb"[0-9a-f]{64}", key) or p.poll() is not None:
            raise ValueError("Check SSH public-key login, known_hosts, local port and qwen server.")
        yield key.decode("ascii")
    finally:
        p.stdin.close()
        p.stdout.close()
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait(timeout=5)


def request(port, path, body=None, key=None):
    conn = http.client.HTTPConnection(LOOP, port, timeout=90 if body else 6)
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    data = json.dumps(body, ensure_ascii=False).encode() if body else None
    t = time.perf_counter()
    try:
        conn.request("POST" if body else "GET", path, data, headers)
        response = conn.getresponse()
        raw = response.read(2000001)
        if response.status != 200 or len(raw) > 2000000:
            raise ValueError(f"Port {port} {path} HTTP {response.status}, check backend log")
        return raw.decode(), (time.perf_counter() - t) * 1000
    finally:
        conn.close()


def picture(cx, cy, blue=True):
    """Generate a 960x540 test surface, with a 160x80 target and gray distractors."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    rows = [bytearray(b"\0" + b"\xf6\xf7\xfa" * 960) for _ in range(540)]
    for x, y in TARGETS:
        active = blue and (x, y) == (cx, cy)
        pixel = b"\x05\x55\xed" if active else b"\xb0\xb4\xbb"
        for row in rows[y-40:y+40]:
            row[1+(x-80)*3:1+(x+80)*3] = pixel * 160
    header = struct.pack(">IIBBBBB", 960, 540, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


TARGETS = ((192, 135), (768, 405), (768, 135), (192, 405))


def d1_probe():
    samples = []
    for text, positive in [("电脑助手，请打开浏览器。", True), ("小王，午饭一起吃面吗？", False)]:
        samples.append(("command", {"transcript": text, "recent_lines": []},
                        "Is the speaker instructing the desktop assistant?", [], positive))
    before, after = picture(*TARGETS[0], False), picture(*TARGETS[0])
    for last, positive in [(after, True), (before, False)]:
        samples.append(("effect", {"expected_effect": "One gray rectangle became blue."},
                        "Do the two images show the expected change in order?", [before, last], positive))
    ok = 0
    times = {"command": [], "effect": []}
    for name, state, prompt, images, positive in samples:
        body = {"model": DALIAS, "state": state, "questions": {name: {"type": "noul", "instructions": prompt}}}
        if images:
            body["images"] = images
        raw, ms = request(DPORT, "/v1/systemone", body)
        answer = json.loads(raw)["answers"][name]
        prob = answer["noul"]
        if answer["type"] != "noul" or type(prob) not in (float, int) or not 0 <= prob <= 1:
            raise ValueError("Expected SystemOne typed noul probability")
        hit = prob > 0.5 if positive else prob < 0.5
        ok += hit
        times[name].append(ms)
        print(f"d1 {name} expected={positive} p={prob:.3f} {ms:.0f} ms {'OK' if hit else 'MISS'}")
    return ok, times


def check_d1():
    try:
        request(DPORT, "/health")
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise ValueError(
            f"d1 not ready on {LOOP}:{DPORT} ({exc}). Check the d1 terminal and wait for loading. "
            "For WSL2, compare /health inside Linux and Windows localhost forwarding."
        ) from exc


def local_probe(args):
    """Exercise the same loopback address used by DeskDive, independently of SSH."""
    check_d1()
    if args.warmup:
        print("Warm-up (excluded from scores and timings)")
        d1_probe()
    counts = 0
    stats = {"command": [], "effect": []}
    for _ in range(args.rounds):
        hits, times = d1_probe()
        counts += hits
        for name, values in times.items():
            stats[name].extend(values)
    total = 4 * args.rounds
    print(f"d1 {counts}/{total} on {LOOP}:{DPORT}")
    for name, values in stats.items():
        print(f"{name} n={len(values)} median={statistics.median(values):.1f} ms max={max(values):.1f} ms")
    if args.save:
        now = datetime.now(timezone.utc)
        folder = Path("results")
        folder.mkdir(exist_ok=True)
        file = folder / f"d1-{args.save}-{now:%Y%m%dT%H%M%S%fZ}.json"
        report = {"label": args.save, "utc": now.isoformat(), "warmup": args.warmup,
                  "rounds": args.rounds, "correct": counts, "total": total,
                  "latency_ms": stats, "median_ms": {k: statistics.median(v) for k, v in stats.items()}}
        with file.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2, allow_nan=False)
        print(f"Saved {file} (label supplied by user)")
    return 0 if counts == total else 2


def parse_point(raw):
    name, args = "", ""
    done = False
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        event = line[5:].strip()
        if event == "[DONE]":
            done = True
            break
        for choice in json.loads(event).get("choices", []):
            for call in choice.get("delta", {}).get("tool_calls") or []:
                if call.get("index", 0) != 0:
                    raise ValueError("Multiple tool calls")
                fn = call.get("function", {})
                name += fn.get("name") or ""
                args += fn.get("arguments") or ""
    if not done or name != "click":
        raise ValueError("Incomplete click stream")
    obj = json.loads(args)
    if obj.get("button", "left") != "left" or obj.get("count", 1) != 1:
        raise ValueError("Expected single left click")
    pt = obj["target"]["point"]
    xy = pt["x"], pt["y"]
    if not all(type(v) in (int, float) and 0 <= v <= 1 for v in xy):
        raise ValueError("Expected normalized [0,1] coordinates")
    return xy


def qwen_probe(key):
    def schema(props):
        return {"type": "object", "properties": props, "required": list(props)}
    number = {"type": "number", "minimum": 0, "maximum": 1}
    point = schema({"x": number, "y": number})
    fn = {"name": "click", "description": "Single left click. Use screen fractions in [0,1] from top left.",
          "parameters": schema({"target": schema({"point": point})})}
    ok, times = 0, []
    for cx, cy in TARGETS:
        content = [{"type": "image_url", "image_url": {"url": picture(cx, cy)}},
                   {"type": "text", "text": "请只调用一次 click 点击蓝色矩形中心。坐标为 0 到 1 的小数。"}]
        payload = {"model": QALIAS, "messages": [{"role": "user", "content": content}],
                   "tools": [{"type": "function", "function": fn}], "stream": True,
                   "temperature": 0, "max_tokens": 256}
        raw, ms = request(QPORT, "/v1/chat/completions", payload, key)
        times.append(ms)
        try:
            x, y = parse_point(raw)
            hit = cx-80 <= x*960 < cx+80 and cy-40 <= y*540 < cy+40
            ok += hit
            print(f"Qwen4 ({x:.3f},{y:.3f}) {ms:.0f} ms {'OK' if hit else 'MISS'}")
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"Qwen4 invalid tool response ({type(exc).__name__}) {ms:.0f} ms MISS")
    return ok, times


def probe(key, rounds):
    stats = {"command": [], "effect": [], "click": []}
    dtotal = qtotal = 0
    for _ in range(rounds):
        hits, times = d1_probe()
        dtotal += hits
        for name, values in times.items():
            stats[name].extend(values)
        hits, times = qwen_probe(key)
        qtotal += hits
        stats["click"].extend(times)
    print(f"d1 {dtotal}/{4*rounds} | Qwen4 {qtotal}/{4*rounds}")
    for name, values in stats.items():
        print(f"{name} n={len(values)} median={statistics.median(values):.0f} ms max={max(values):.0f} ms")
    return 0 if dtotal == qtotal == 4 * rounds else 2


def desktop(args, key):
    if sys.platform != "win32":
        raise ValueError("Use Windows for the desktop launcher.")
    exe = shutil.which("deskdive")
    if not exe or not re.search(r"\b0\.4\.1\b", subprocess.check_output([exe, "--version"], text=True)):
        raise ValueError("Install DeskDive 0.4.1 in PATH.")
    if b"deskdive.exe" in subprocess.check_output(["tasklist.exe", "/FI", "IMAGENAME eq deskdive.exe",
                                                    "/FO", "CSV", "/NH"]).lower():
        raise ValueError("Close the existing DeskDive session and daemon first.")
    cfg = config(args.voice, args.confirm)
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
    env.update(NO_PROXY="127.0.0.1,localhost,::1", DESK395_KEY=key)
    with tempfile.TemporaryDirectory(prefix="desk395-") as tmp:
        file = Path(tmp) / "deskdive.toml"
        file.write_text(cfg, encoding="utf-8")
        cmd = [exe, args.action, "--config", str(file)]
        if args.action == "doctor":
            cmd.append("--json")
        elif not args.voice:
            cmd.append("--text-only")
        print("Mode", tomllib.loads(cfg)["control"]["execution_mode"], "mic", args.voice, flush=True)
        print("Run shares screen and instructions with the SSH host. Double Esc to exit.", flush=True)
        return subprocess.call(cmd, env=env)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("qwen", "d1"):
        p = sub.add_parser(name)
        p.add_argument("--server", help="Path to llama-server in the selected OS")
        p.add_argument("--model")
        p.add_argument("--mmproj")
        if name == "qwen":
            p.add_argument("--gpu", type=int, default=0, choices=range(8))
        else:
            p.add_argument("--backend", choices=("wsl-rocm", "vulkan"), default="wsl-rocm",
                           help="WSL2 HIP (default) or native Windows Vulkan")
            p.add_argument("--distro", help="Windows WSL distribution name (default Ubuntu-24.04)")
            p.add_argument("--device", help="Exact llama.cpp device name, e.g. ROCm0 or Vulkan0")
            p.add_argument("--check", action="store_true",
                           help="Check GPU visibility without loading weights or starting the server")
    p = sub.add_parser("probe-d1", help="Test local d1 only, without SSH, Qwen4, mic or screen capture")
    p.add_argument("--rounds", type=int, choices=range(1, 21), default=1)
    p.add_argument("--warmup", action="store_true", help="Run one unscored warm-up round")
    p.add_argument("--save", choices=("wsl-rocm", "vulkan"), metavar="LABEL",
                   help="Save measurements in results/ with user label wsl-rocm or vulkan")
    for name in ("config", "probe", "doctor", "run"):
        p = sub.add_parser(name)
        if name != "config":
            p.add_argument("host", help="Verified SSH alias for the W7900 host")
        p.add_argument("--voice", action="store_true")
        if name == "probe":
            p.add_argument("--rounds", type=int, choices=range(1, 21), default=1)
        elif name != "doctor":
            p.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)
    if args.action in ("qwen", "d1"):
        return serve(args)
    if args.action == "config":
        print(config(args.voice, args.confirm))
        return 0
    if args.action == "probe-d1":
        return local_probe(args)
    check_d1()
    with tunnel(args.host) as key:
        raw, _ = request(QPORT, "/v1/models", key=key)
        if not any(m.get("id") == QALIAS for m in json.loads(raw)["data"]):
            raise ValueError("Unexpected Qwen4 model alias")
        if args.voice:
            request(ASR, "/health")
        if args.action == "probe":
            return probe(key, args.rounds)
        if args.action == "doctor":
            args.confirm = False
        return desktop(args, key)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, TypeError, ValueError, http.client.HTTPException, subprocess.SubprocessError) as error:
        sys.exit(f"desk395: {error}")
    except KeyboardInterrupt:
        sys.exit(130)
