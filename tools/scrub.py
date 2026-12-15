"""Final anti-cheat filter. Every tool result passes through here before the agent sees it."""

BLOCKED_KEY_PREFIXES = ("feature_flag", "demo.feature_flag")
BLOCKED_KEYS = {"hidden_ref"}  # private column in the change log


def _is_blocked_key(key: str) -> bool:
    return key in BLOCKED_KEYS or key.startswith(BLOCKED_KEY_PREFIXES)


def _is_flag_event(item) -> bool:
    # Span events like {"name": "feature_flag.evaluation", ...}
    return isinstance(item, dict) and str(item.get("name", "")).startswith(BLOCKED_KEY_PREFIXES)


def scrub(data):
    """Return a copy of data with all feature-flag info and private fields removed."""
    if isinstance(data, dict):
        return {k: scrub(v) for k, v in data.items() if not _is_blocked_key(str(k))}
    if isinstance(data, list):
        return [scrub(x) for x in data if not _is_flag_event(x)]
    return data