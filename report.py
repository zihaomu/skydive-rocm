"""Read numeric-only route logs. No network, credentials, model or GPU required."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics

TIMINGS = ("route_ms", "first_output_ms", "first_tool_ms", "total_ms")
COUNTS = ("prompt_tokens", "cached_tokens", "uncached_tokens", "completion_tokens", "reasoning_tokens")


def summary(rows):
    lines = []
    for tier in ("local", "fast", "deep"):
        group = [r for r in rows if r["tier"] == tier]
        if not group:
            continue
        statuses = Counter(r["status"] for r in group)
        reasons = Counter(r["reason"] for r in group)
        lines.append(f"{tier} n={len(group)} ok={statuses['ok']} "
                     f"error={statuses['error']} cancelled={statuses['cancelled']}")
        lines.append("  " + " ".join(f"{k}={v}" for k, v in reasons.most_common()))
        for key in TIMINGS + COUNTS:
            values = sorted(r[key] for r in group if r["status"] == "ok" and key in r)
            if values:
                p95 = values[math.ceil(.95 * len(values)) - 1]
                lines.append(f"  {key:20} n={len(values):3d}  p50={statistics.median(values):8.1f}  p95={p95:8.1f}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="?", help="Default: most recent results/routes-*.jsonl")
    path = parser.parse_args().trace or max(Path("results").glob("routes-*.jsonl"), default=None)
    if path is None:
        parser.error("No trace found. Add --trace to probe or run first.")
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        print(path)
        print(summary(rows) or "No brain requests in this session.")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
