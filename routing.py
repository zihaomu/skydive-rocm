"""Per-turn DeskDive routing. No shared conversation state or desktop privileges."""
from dataclasses import dataclass
import json
import re


@dataclass(frozen=True)
class Route:
    tier: str
    reason: str


# A high d1 score means a planning pass may help. Never use it as consent.
DEEP_THRESHOLD = 0.8
COMPLEX = re.compile(
    r"深度规划|深入分析|重新规划|跨应用|根因分析|制定.{0,8}计划|综合分析|对比.{0,15}总结|"
    r"\b(deep plan|replan|root cause|multi[- ]step|compare and summarize)\b", re.I)
SIMPLE = re.compile(
    r"^(?:请|帮我|请帮我)?(?:打开|点击|单击|滚动|选中|切换到|关闭窗口|只调用一次 click)|"
    r"^(?:please )?(?:click|open|scroll|select|switch to)\b", re.I)
MULTI = re.compile(r"再|然后|之后|接着|并|同时|[;；]|\b(?:then|and)\b", re.I)


def user_text(message):
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(part["text"] for part in content
                         if isinstance(part, dict) and part.get("type") == "text"
                         and isinstance(part.get("text"), str)).strip()
    return ""


def outcome(message):
    """Decode ResultMsg::wire_payload or invalid-call feedback from DeskDive 0.4.1."""
    try:
        data = json.loads(message.get("content"))
    except (TypeError, ValueError):
        return "hold"
    if not isinstance(data, dict) or data.get("retryable") is False:
        return "hold"
    status = data.get("status")
    if status == "verified":
        verdict = data.get("verdict")
        if isinstance(verdict, dict) and len(verdict) == 1:
            status = next(iter(verdict))
    if status in ("executed", "confirmed", "planned"):
        return "ok"
    if status in ("failed", "skipped", "contradicted"):
        return "recover"
    # Includes nack, applied_unverified, uncertain, and unknown payloads.
    return "hold"


def choose(messages, classify):
    """Reuse DeskDive's history, including tool batches and image-only user frames."""
    batches = []
    current = []
    text = ""
    for msg in reversed(messages):
        role = msg.get("role")
        if role == "user":
            text = user_text(msg)
            if text and text != "[prior screenshot omitted]":
                break
        elif role == "tool":
            current.append(outcome(msg))
        elif role == "assistant" and current:
            batches.append(current)
            current = []
            if len(batches) == 2:
                break
    if current:
        batches.append(current)
    if batches:
        last = batches[0]
        if "hold" in last:
            return Route("local", "check_effect")
        if "recover" in last:
            if len(batches) > 1 and "recover" in batches[1]:
                return Route("local", "repeated_failure")
            return Route("deep", "recover")
        return Route("fast", "progress")
    if COMPLEX.search(text):
        return Route("deep", "plan")
    if len(text) <= 64 and SIMPLE.search(text) and not MULTI.search(text):
        return Route("fast", "simple")
    if not text:
        return Route("fast", "observation")
    score = classify(text[:2048])
    if score is None:
        return Route("fast", "classifier_unavailable")
    if score >= DEEP_THRESHOLD:
        return Route("deep", "d1_plan")
    return Route("fast", "d1_routine")


def classify_payload(text, alias):
    return {
        "model": alias,
        "state": {"instruction": text},
        "questions": {"plan": {
            "type": "noul",
            "instructions": (
                "Does the user request require substantial planning, comparing information "
                "across sources or diagnosing a complex problem? Answer no for ordinary "
                "desktop navigation, typing, clicks and short edits."
            ),
        }},
    }


def classify_score(response):
    answer = response["answers"]["plan"]
    value = answer["noul"]
    if answer["type"] != "noul" or type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Bad routing probability")
    return value


def upstream_payload(body, route, alias):
    """Allow only the chat fields used by the client. Never forward endpoint overrides."""
    request = {k: body[k] for k in (
        "messages", "tools", "tool_choice", "stream_options", "temperature", "max_tokens",
        "parallel_tool_calls", "top_p", "stop", "seed", "prompt_cache_key",
    ) if k in body}
    deep = route.tier == "deep"
    request.update(model=alias, stream=True, chat_template_kwargs={"enable_thinking": deep})
    if deep:
        request["reasoning_effort"] = "high"
    return request
