"""Bounded JSON decoding with redacted validation failures."""

import json
import math
from typing import Any

from clauselens.rag_models import ResponseValidationError


def load_json(raw: str, *, max_bytes: int = 65536) -> Any:
    """Reject extensions, duplicate keys, excessive nesting, and invalid Unicode."""
    if type(max_bytes) is not int or not 0 < max_bytes <= 1048576:
        raise ValueError("JSON size limit must be an integer between 1 and 1048576")
    if type(raw) is not str or len(raw) > max_bytes:
        raise ResponseValidationError("invalid JSON response size or type")

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    def constant(value: str) -> None:
        raise ValueError("nonfinite constant")

    def check(value: Any) -> None:
        if isinstance(value, str):
            value.encode("utf-8", errors="strict")
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError("nonfinite number")
        elif isinstance(value, dict):
            for k, v in value.items():
                check(k)
                check(v)
        elif isinstance(value, list):
            for v in value:
                check(v)

    try:
        if len(raw.encode("utf-8", errors="strict")) > max_bytes:
            raise ValueError("size")
        depth = 0
        quoted = escaped = False
        for char in raw:
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in "[{":
                depth += 1
                if depth > 32:
                    raise ValueError("depth")
            elif char in "]}":
                depth -= 1
        result = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
        check(result)
        return result
    except (ValueError, UnicodeError, RecursionError):
        pass
    # Raise outside the exception handler: decoder exceptions retain raw input.
    raise ResponseValidationError("invalid JSON response")
