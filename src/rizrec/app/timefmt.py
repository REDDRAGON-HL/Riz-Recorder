"""Time formatting helpers shared by the preview and the export dialog."""

from __future__ import annotations

import re

from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox, QWidget

_TIME_RE = re.compile(r"^\s*(?:(\d+)\s*:)?\s*(\d+(?:\.\d*)?)\s*$")
_PARTIAL_RE = re.compile(r"^\s*\d{0,4}(?::\d{0,5})?(?:[.,]\d{0,4})?\s*$")


def fmt_time(seconds: float) -> str:
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    total_ms = int(round(seconds * 1000))
    minutes, rem = divmod(total_ms, 60000)
    secs, ms = divmod(rem, 1000)
    return f"{sign}{minutes:02d}:{secs:02d}.{ms:03d}"


def parse_time(text: str) -> float | None:
    """Accept ``mm:ss.mmm``, ``mm:ss``, bare seconds and a leading minus."""
    t = text.strip().replace("，", ",")
    if not t:
        return None
    sign = 1.0
    if t.startswith("-"):
        sign = -1.0
        t = t[1:].lstrip()
    t = t.replace(",", ".")
    m = _TIME_RE.match(t)
    if not m:
        return None
    minutes = float(m.group(1) or 0)
    secs = float(m.group(2))
    return sign * (minutes * 60.0 + secs)


class TimeSpinBox(QDoubleSpinBox):
    """Seconds value shown as ``mm:ss.mmm`` so the copied labels paste in."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDecimals(3)
        self.setRange(0.0, 9999.0)
        self.setSingleStep(0.1)
        self.setKeyboardTracking(False)

    def textFromValue(self, value: float) -> str:  # noqa: N802 (Qt override)
        return fmt_time(value)

    def valueFromText(self, text: str) -> float:  # noqa: N802 (Qt override)
        parsed = parse_time(text)
        if parsed is None:
            return float(self.value())
        return max(self.minimum(), min(self.maximum(), parsed))

    def validate(self, text: str, pos: int):  # noqa: N802 (Qt override)
        if parse_time(text) is not None:
            return QValidator.Acceptable, text, pos
        if not text.strip() or _PARTIAL_RE.match(text.strip()):
            return QValidator.Intermediate, text, pos
        return QValidator.Invalid, text, pos
