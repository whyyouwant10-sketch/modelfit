"""Locale-independent size parsing and bounded numeric validation."""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
from typing import Optional

from .errors import ValidationError

MAX_SIZE = 1 << 50  # 1 PiB
MAX_COUNT = 1_000_000
MAX_CONTEXT = 16_000_000
_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([kmgt]?i?b)?\s*$", re.I)
_UNITS = {
    "b": 1,
    "kb": 1000,
    "mb": 1000 ** 2,
    "gb": 1000 ** 3,
    "tb": 1000 ** 4,
    "kib": 1024,
    "mib": 1024 ** 2,
    "gib": 1024 ** 3,
    "tib": 1024 ** 4,
}


def parse_size(value: str, *, allow_zero: bool = False) -> int:
    """Parse a decimal size, rounding down to integer bytes."""
    if not isinstance(value, str):
        raise ValidationError("size must be text such as 16GiB")
    match = _SIZE_RE.match(value)
    if not match:
        raise ValidationError(f"invalid size {value!r}; use B, KB, MB, GB, TB, KiB, MiB, GiB, or TiB")
    try:
        amount = Decimal(match.group(1))
        result = int((amount * _UNITS[(match.group(2) or "b").lower()]).to_integral_value(rounding=ROUND_FLOOR))
    except (InvalidOperation, KeyError):
        raise ValidationError(f"invalid size {value!r}") from None
    if result < 0 or result > MAX_SIZE or (result == 0 and (not allow_zero or amount != 0)):
        raise ValidationError(f"size {value!r} must be between 1 byte and 1 PiB")
    return result


def positive_int(value: str, label: str, *, maximum: int = MAX_COUNT) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValidationError(f"{label} must be a positive integer") from None
    if str(value).strip().startswith(("+", "-")) and number <= 0:
        raise ValidationError(f"{label} must be a positive integer")
    if number <= 0 or number > maximum:
        raise ValidationError(f"{label} must be between 1 and {maximum}")
    return number


def nonnegative_int(value: str, label: str, *, maximum: int = MAX_COUNT) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValidationError(f"{label} must be a non-negative integer") from None
    if number < 0 or number > maximum:
        raise ValidationError(f"{label} must be between 0 and {maximum}")
    return number


def finite_float(value: str, label: str, *, low: Optional[float] = None, high: Optional[float] = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValidationError(f"{label} must be a finite number") from None
    if not math.isfinite(number) or (low is not None and number < low) or (high is not None and number > high):
        bounds = ""
        if low is not None and high is not None:
            bounds = f" between {low} and {high}"
        elif low is not None:
            bounds = f" at least {low}"
        raise ValidationError(f"{label} must be finite{bounds}")
    return number
