"""Local estimates for model IDs served through compatible gateways."""

import re
from typing import Optional


# Use exact model aliases, not provider-wide guesses. A relay may impose a lower limit.
_WINDOWS = {
    8192: "gpt-4",
    128_000: "gpt-4o gpt-4o-mini gpt-4-turbo gpt-5-chat-latest gpt-5.2-chat-latest gpt-5.3-chat-latest",
    200_000: "claude-haiku-4-5 claude-opus-4-5 claude-sonnet-4-5 o1 o1-pro o3 o3-mini o3-pro o4-mini glm-5-turbo",
    204_800: "minimax-m2.7 minimax-m2.7-highspeed glm-4.7",
    262_144: "kimi-k2.6 kimi-k2.7-code kimi-k2.7-code-highspeed",
    272_000: "gpt-5.6-luna gpt-5.6-sol gpt-5.6-terra gpt-6-astra",
    400_000: "gpt-5 gpt-5-mini gpt-5-nano gpt-5-pro gpt-5.1 gpt-5.2 gpt-5.2-pro gpt-5.3-codex gpt-5.4-mini gpt-5.4-nano",
    500_000: "grok-4.5 grok-4.6 grok-4.7",
    1_000_000: (
        "claude-fable-5 claude-fable-5-1 claude-fable-5-2 claude-opus-4-6 claude-opus-4-7 claude-opus-4-8 "
        "claude-opus-5 claude-opus-5-5 claude-opus-5-6 claude-sonnet-4-6 claude-sonnet-5 "
        "claude-sonnet-5-5 claude-sonnet-5-6 claude-haiku-5-5 grok-4.3 minimax-m3.1-flash minimax-m4 "
        "glm-5.2 glm-5.2-highspeed glm-5.3 glm-5.3-flash glm-5.3-highspeed"
    ),
    1_047_576: "gpt-4.1 gpt-4.1-mini gpt-4.1-nano",
    1_048_576: (
        "gemini-2.5-flash gemini-2.5-flash-lite gemini-2.5-pro gemini-3-flash-preview "
        "gemini-3.1-flash-lite gemini-3.1-pro-preview gemini-3.5-flash gemini-3.5-flash-lite "
        "gemini-3.6-flash gemini-3.7-flash gemini-3.8-flash minimax-m3 kimi-k3 kimi-k3.1-pro kimi-k3.1-pro-highspeed"
    ),
    1_050_000: (
        "gpt-5.4 gpt-5.4-pro gpt-5.5-pro gpt-6-luna gpt-6-sol gpt-6.1-sol gpt-6.1-terra "
        "gpt-6.2-astra gpt-6.2-sol gpt-6.3-astra"
    ),
}
_BY_ID = {name: limit for limit, names in _WINDOWS.items() for name in names.split()}
FALLBACK_WINDOW = 64_000


def _alias(model_id: str) -> str:
    name = model_id.rsplit("/", 1)[-1].lower()
    return re.sub(r"-(?:\d{4}-\d{2}-\d{2}|\d{8}|\d{4})$", "", name)


def is_deepseek_v4(model_id: str) -> bool:
    return _alias(model_id) in {
        "deepseek-flash", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp",
        "deepseek-v4-pro", "deepseek-v4.1-flash", "deepseek-v4.1-pro",
    }


def resolve_window(model_id: str, configured: Optional[int], reported: Optional[int]) -> tuple[int, str]:
    if configured is not None:
        return configured, "配置"
    if reported is not None:
        return reported, "接口返回"
    if is_deepseek_v4(model_id):
        return 1_000_000, "型号估算"
    name = _alias(model_id)
    if re.fullmatch(r"gemini-4-(?:carbon|neon|hydrogen)(?:-low|-medium|-high|-xhigh)?", name):
        return 1_048_576, "型号估算"
    estimate = _BY_ID.get(name)
    return (estimate, "型号估算") if estimate else (FALLBACK_WINDOW, "默认预算")


def parse_window(value: str) -> int:
    match = re.fullmatch(r"([0-9]{1,9})([km]?)", value.strip().lower())
    if match:
        tokens = int(match[1]) * {"": 1, "k": 1_000, "m": 1_000_000}[match[2]]
        if 1024 <= tokens <= 100_000_000:
            return tokens
    raise ValueError("请输入有效的上下文窗口，例如 128k、200000、1M。")
