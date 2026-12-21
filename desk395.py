"""Windows DeskDive + local d1 + fast and deep Qwen4 over one SSH connection."""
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
import threading
import time
import tomllib
import zlib

LOOP = "127.0.0.1"
QPORT, DPORT, ASR = 18240, 18202, 18100
QALIAS, DALIAS = "desk-qwen4", "desk-d1"
DEEP_PORT, DEEP_ALIAS = 18241, "desk-qwen4-deep"
AUTO_PORT, AUTO_ALIAS = 18239, "desk-auto"
KEY = ".local/share/desk395/qwen.key"


def config(voice=False, confirm=False, single=False, port=AUTO_PORT):
    audio = f'''[providers.whisper]
kind = "openai-transcribe"
endpoint = "http://{LOOP}:{ASR}/v1"
model = "whisper-1"
''' if voice else ""
    return f'''version = 1

[providers.qwen4]
kind = "openai-compat"
endpoint = "http://{LOOP}:{QPORT if single else port}/v1"
model = "{QALIAS if single else AUTO_ALIAS}"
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


def model_cmd(role, keyfile=None, model=None, mmproj=None, tier="fast"):
    if bool(model) != bool(mmproj):
        raise ValueError("Supply both --model and --mmproj for local weights.")
    if role not in ("qwen", "d1") or tier not in ("fast", "deep") or (role == "d1" and tier != "fast"):
        raise ValueError("Invalid model role")
    qwen = role == "qwen"
    port, alias = ((DEEP_PORT, DEEP_ALIAS) if tier == "deep" else
                   (QPORT, QALIAS) if qwen else (DPORT, DALIAS))
    repo = ("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M" if qwen
            else "LiquidAI/d1-2B-GGUF:Q8_0")
    cmd = ["llama-server", "--host", LOOP, "--port", str(port),
           "--no-webui", "--alias", alias, "-ngl", "99", "-np", "1"]
    cmd += ["-m", model, "--mmproj", mmproj] if model else ["-hf", repo]
    if qwen:
        if not keyfile:
            raise ValueError("Missing key file")
        cmd += ["--api-key-file", str(keyfile), "-c", "16384", "--jinja"]
        if tier == "deep":
            return cmd + ["--reasoning", "on", "--reasoning-effort", "high", "--reasoning-budget", "2048"]
        return cmd + ["--reasoning", "off"]
    return cmd + ["-b", "8192", "-ub", "8192"]


def radiance_config(model, tier, context=16384):
    """Radiance 2.11.0 TP2 with a vision + DFlash2 bundle supplied by the operator."""
    if not model or not str(model).endswith(".rad"):
        raise ValueError("Radiance needs --model /path/to/Qwen4-vision-DFlash2.rad")
    port, alias = (DEEP_PORT, DEEP_ALIAS) if tier == "deep" else (QPORT, QALIAS)
    return f"""server:
  host: {LOOP}
  port: {port}
  api-key-env: RADIANCE_API_KEY
models:
  {alias}:
    model: {json.dumps(str(model), ensure_ascii=False)}
    tp: 2
    max-model-len: {context}
    max-num-seqs: 2
    kv-cache-dtype: i4r
    checkpoint-slots: 32
    num-speculative-tokens: 3
    reasoning-effort-budgets:
      high: {{min-tokens: 0, max-tokens: 2048}}
"""


def serve(args):
    if args.action == "d1":
        # The standalone Qwen4 server needs only desk395.py.
        from d1_runtime import start
        return start(args, model_cmd("d1", model=args.model, mmproj=args.mmproj), DPORT)
    if not sys.platform.startswith("linux"):
        raise ValueError("Start qwen on the Linux W7900 server.")
    env = os.environ.copy()
    rad = args.engine == "radiance"
    width = 2 if rad else 1
    gpu = args.gpu if args.gpu is not None else (width if args.tier == "deep" else 0)
    if rad:
        if gpu > 6 or args.mmproj or not args.model:
            raise ValueError("Radiance TP2: pass --gpu 0..6 and --model FILE.rad without --mmproj")
        bundle = Path(args.model).expanduser().resolve(strict=True)
        if not bundle.is_file():
            raise ValueError("Expected a local .rad file")
        yaml = radiance_config(bundle, args.tier, args.context)
    elif args.check or args.context != 16384:
        raise ValueError("Use --engine radiance for --check or a custom --context")
    env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(gpu, gpu+width))
    os.umask(0o077)
    keyfile = Path.home() / KEY
    keyfile.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not keyfile.exists():
        # Both tiers may start concurrently. Publish one complete key atomically.
        with tempfile.NamedTemporaryFile(dir=keyfile.parent) as file:
            file.write((secrets.token_hex(32) + "\n").encode("ascii"))
            file.flush()
            try:
                os.link(file.name, keyfile)
            except FileExistsError:
                pass
    if (keyfile.is_symlink() or not keyfile.is_file() or keyfile.stat().st_mode & 0o077
            or not re.fullmatch(rb"[a-f0-9]{64}\n", keyfile.read_bytes())):
        raise ValueError("Expected an owner-only key file at " + str(keyfile))
    if rad:
        env["RADIANCE_API_KEY"] = keyfile.read_text(encoding="ascii").strip()
        with tempfile.TemporaryDirectory(prefix="desk395-rad-") as folder:
            path = Path(folder) / "radiance.yaml"
            path.write_text(yaml, encoding="utf-8")
            cmd = [str(Path(args.server).expanduser()) if args.server else "radiance",
                   "--config", str(path)]
            if args.check:
                cmd.append("--check")
            return subprocess.call(cmd, env=env)
    cmd = model_cmd("qwen", keyfile, args.model, args.mmproj, args.tier)
    if args.server:
        cmd[0] = str(Path(args.server).expanduser())
    return subprocess.call(cmd, env=env)


def ssh_args(host, single=False):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", host):
        raise ValueError("Use a verified SSH alias or user@hostname.")
    ports = (QPORT,) if single else (QPORT, DEEP_PORT)
    forwards = [arg for port in ports for arg in ("-L", f"{LOOP}:{port}:{LOOP}:{port}")]
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ForwardAgent=no", "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=10",
            "-o", "ControlPath=none", "-o", "ControlMaster=no", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=2", *forwards, host,
            f'cat "$HOME/{KEY}" && exec cat >/dev/null']


@contextmanager
def tunnel(host, single=False):
    p = subprocess.Popen(ssh_args(host, single), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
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


def qwen_probe(key, port=QPORT, alias=QALIAS, *, deep=False):
    def schema(props):
        return {"type": "object", "properties": props, "required": list(props)}
    number = {"type": "number", "minimum": 0, "maximum": 1}
    point = schema({"x": number, "y": number})
    fn = {"name": "click", "description": "Single left click. Use screen fractions in [0,1] from top left.",
          "parameters": schema({"target": schema({"point": point})})}
    ok, times = 0, []
    for cx, cy in (TARGETS[:1] if deep else TARGETS):
        instruction = "请只调用一次 click 点击蓝色矩形中心。坐标为 0 到 1 的小数。"
        if deep:
            instruction = "深度规划测试。" + instruction
        content = [{"type": "image_url", "image_url": {"url": picture(cx, cy)}},
                   {"type": "text", "text": instruction}]
        payload = {"model": alias, "messages": [{"role": "user", "content": content}],
                   "tools": [{"type": "function", "function": fn}], "stream": True,
                   "temperature": 0, "max_tokens": 3072 if deep else 256,
                   "stream_options": {"include_usage": True},
                   "chat_template_kwargs": {"enable_thinking": deep}}
        raw, ms = request(port, "/v1/chat/completions", payload, key)
        times.append(ms)
        try:
            x, y = parse_point(raw)
            hit = cx-80 <= x*960 < cx+80 and cy-40 <= y*540 < cy+40
            ok += hit
            print(f"Qwen4 ({x:.3f},{y:.3f}) {ms:.0f} ms {'OK' if hit else 'MISS'}")
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"Qwen4 invalid tool response ({type(exc).__name__}) {ms:.0f} ms MISS")
    return ok, times


def probe(key, rounds, port=QPORT, alias=QALIAS):
    stats = {"command": [], "effect": [], "click": []}
    auto = alias == AUTO_ALIAS
    if auto:
        stats["deep"] = []
    dtotal = qtotal = deep_total = 0
    for _ in range(rounds):
        hits, times = d1_probe()
        dtotal += hits
        for name, values in times.items():
            stats[name].extend(values)
        hits, times = qwen_probe(key, port, alias)
        qtotal += hits
        stats["click"].extend(times)
        if auto:
            hits, times = qwen_probe(key, port, alias, deep=True)
            deep_total += hits
            stats["deep"].extend(times)
    print(f"d1 {dtotal}/{4*rounds} | fast {qtotal}/{4*rounds}" +
          (f" | deep {deep_total}/{rounds}" if auto else ""))
    for name, values in stats.items():
        print(f"{name} n={len(values)} median={statistics.median(values):.0f} ms max={max(values):.0f} ms")
    return 0 if dtotal == qtotal == 4 * rounds and (not auto or deep_total == rounds) else 2


def desktop(args, key, port):
    if sys.platform != "win32":
        raise ValueError("Use Windows for the desktop launcher.")
    exe = shutil.which("deskdive")
    if not exe or not re.search(r"\b0\.4\.1\b", subprocess.check_output([exe, "--version"], text=True)):
        raise ValueError("Install DeskDive 0.4.1 in PATH.")
    if b"deskdive.exe" in subprocess.check_output(["tasklist.exe", "/FI", "IMAGENAME eq deskdive.exe",
                                                    "/FO", "CSV", "/NH"]).lower():
        raise ValueError("Close the existing DeskDive session and daemon first.")
    cfg = config(args.voice, args.confirm, args.single, port)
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


def check_backends(key, one_endpoint):
    targets = [(QPORT, QALIAS)]
    if not one_endpoint:
        targets.append((DEEP_PORT, DEEP_ALIAS))
    for port, alias in targets:
        try:
            raw, _ = request(port, "/v1/models", key=key)
            if not any(m.get("id") == alias for m in json.loads(raw)["data"]):
                raise ValueError("Unexpected model alias")
        except (ValueError, KeyError, OSError, http.client.HTTPException) as exc:
            hint = (" Start qwen --tier deep, use --shared for Radiance TP2, or --single for fast only."
                    if port == DEEP_PORT else "")
            raise ValueError(f"Expected {alias} on {LOOP}:{port}.{hint}") from exc


def recorder(save):
    lock = threading.Lock()
    path = None
    if save:
        folder = Path("results")
        folder.mkdir(exist_ok=True)
        now = datetime.now(timezone.utc)
        path = folder / f"routes-{now:%Y%m%dT%H%M%S%fZ}.jsonl"
        path.touch(mode=0o600, exist_ok=False)
        print(f"Route metrics: {path}", file=sys.stderr)

    def record(row):
        with lock:
            if path:
                with path.open("a", encoding="utf-8") as out:
                    out.write(json.dumps(row, allow_nan=False) + "\n")
            print(f"[{row['tier']}/{row['reason']}] {row['status']} {row['total_ms']:.0f} ms",
                  file=sys.stderr, flush=True)
    return record


def launch(args, remote_key):
    if args.single:
        if args.action == "probe":
            return probe(remote_key, args.rounds)
        return desktop(args, remote_key, QPORT)

    from gateway import Endpoint, gateway
    fast = Endpoint(QPORT, QALIAS)
    deep = fast if args.shared else Endpoint(DEEP_PORT, DEEP_ALIAS)
    with gateway(0, AUTO_ALIAS, remote_key, Endpoint(DPORT, DALIAS), fast,
                 deep, recorder(args.trace)) as server:
        if args.action == "probe":
            from routing import classify_payload, classify_score
            body = classify_payload("梳理这几份报告的共同风险并提出应对方案。", DALIAS)
            raw, ms = request(DPORT, "/v1/systemone", body)
            print(f"d1 plan p={classify_score(json.loads(raw)):.3f} {ms:.0f} ms (diagnostic only)")
            return probe(server.token, args.rounds, server.server_port, AUTO_ALIAS)
        return desktop(args, server.token, server.server_port)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("qwen", "d1"):
        p = sub.add_parser(name)
        p.add_argument("--server", help="Path to llama-server or radiance in the selected OS")
        p.add_argument("--model")
        p.add_argument("--mmproj")
        if name == "qwen":
            p.add_argument("--tier", choices=("fast", "deep"), default="fast")
            p.add_argument("--engine", choices=("llama", "radiance"), default="llama")
            p.add_argument("--gpu", type=int, choices=range(8), help="First GPU. Radiance uses two adjacent GPUs.")
            p.add_argument("--context", type=int, default=16384, choices=(16384, 32768, 65536, 131072, 147456),
                           help="Radiance total context, including generated tokens")
            p.add_argument("--check", action="store_true", help="Validate the generated Radiance config only")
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
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("--single", action="store_true", help="Use original fast-only Qwen4 path")
        mode.add_argument("--shared", action="store_true", help="Route both efforts to the same Radiance TP2 server")
        if name != "config":
            p.add_argument("host", help="Verified SSH alias for the W7900 host")
            p.add_argument("--trace", action="store_true", help="Save route timings only under results/")
        p.add_argument("--voice", action="store_true")
        if name == "probe":
            p.add_argument("--rounds", type=int, choices=range(1, 21), default=1)
        elif name != "doctor":
            p.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)
    if args.action in ("qwen", "d1"):
        return serve(args)
    if args.action == "config":
        print(config(args.voice, args.confirm, args.single))
        return 0
    if args.action == "probe-d1":
        return local_probe(args)
    if args.trace and args.single:
        parser.error("--trace requires the automatic router, remove --single")
    check_d1()
    one_endpoint = args.single or args.shared
    with tunnel(args.host, one_endpoint) as key:
        check_backends(key, one_endpoint)
        if args.voice:
            request(ASR, "/health")
        if args.action == "doctor":
            args.confirm = False
        return launch(args, key)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, TypeError, ValueError, http.client.HTTPException, subprocess.SubprocessError) as error:
        sys.exit(f"desk395: {error}")
    except KeyboardInterrupt:
        sys.exit(130)
