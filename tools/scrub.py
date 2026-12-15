"""Final anti-cheat filter. Every tool result passes through here before the agent sees it."""
import re

from tools.config import FLAG_NAMES

BLOCKED_KEY_PREFIXES = ("feature_flag", "demo.feature_flag")
BLOCKED_KEYS = {"hidden_ref"}  # private column in the change log
REDACTED = "[redacted]"

_NAMES = "|".join(map(re.escape, FLAG_NAMES))
# Free text that talks about the flag system, e.g. "Product Catalog Fail Feature Flag Enabled"
FLAG_TEXT = re.compile(rf"feature[\s_.-]?flags?|flagd|flagservice|{_NAMES}", re.IGNORECASE)
FLAG_NAME = re.compile(_NAMES, re.IGNORECASE)


def _is_blocked_key(key: str) -> bool:
    return key in BLOCKED_KEYS or key.startswith(BLOCKED_KEY_PREFIXES)


def _is_flag_item(item) -> bool:
    # Span events like {"name": "feature_flag.evaluation", ...} and
    # OTLP attributes like {"key": "feature_flag.key", "value": {...}}
    return isinstance(item, dict) and any(
        str(item.get(field, "")).startswith(BLOCKED_KEY_PREFIXES) for field in ("name", "key")
    )


def scrub(data):
    """Return a copy of data with all feature-flag info and private fields removed.

    A string that mentions the flag system is replaced whole: hiding only the
    words would still say a flag was involved.
    """
    if isinstance(data, dict):
        return {k: scrub(v) for k, v in data.items() if not _is_blocked_key(str(k))}
    if isinstance(data, list):
        return [scrub(x) for x in data if not _is_flag_item(x)]
    if isinstance(data, str) and FLAG_TEXT.search(data):
        return REDACTED
    return data


def redact_flag_names(text: str) -> tuple[str, list[str]]:
    """Last line of defence on the final text: replace any flag name still in it.

    Returns the safe text and the names found (empty when scrub() did its job).
    """
    found = sorted({m.group(0) for m in FLAG_NAME.finditer(text)})
    return (FLAG_NAME.sub(REDACTED, text), found) if found else (text, [])
