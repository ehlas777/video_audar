from __future__ import annotations


def clamp_ms(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, value))


def ms_to_seconds(value: int) -> float:
    return value / 1000.0


def ms_to_tc(value: int) -> str:
    value = max(0, int(value))
    hours, remainder = divmod(value, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"

