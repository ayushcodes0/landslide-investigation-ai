"""Temporal expression parsing used to order witness statements chronologically.

Witness testimony mixes absolute dates ("23 July 1994"), clock times
("8:45 p.m.") and relative markers ("a few days before the landslide"). To
build the chronological summary the paper produces, these must be mapped onto
a single sortable axis.

The axis is ``(day_offset, minute_of_day)`` where ``day_offset`` is measured in
days relative to the landslide event (negative = before).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime

MONTHS = {
    m.lower(): i
    for i, m in enumerate(
        [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ],
        start=1,
    )
}
MONTHS.update({m[:3].lower(): i for m, i in list(MONTHS.items())})

# Relative day markers -> approximate day offset relative to the event.
RELATIVE_DAYS: list[tuple[str, float]] = [
    (r"\ba few weeks before\b", -21),
    (r"\bweeks before\b", -14),
    (r"\bthe week before\b", -7),
    (r"\bseveral days (?:before|earlier)\b", -5),
    (r"\ba few days (?:before|earlier|previously)\b", -4),
    (r"\bthree or four days\b", -3.5),
    (r"\btwo or three days\b", -2.5),
    (r"\bthree days (?:before|earlier)\b", -3),
    (r"\btwo days (?:before|earlier)\b", -2),
    (r"\bthe day before\b", -1),
    (r"\bthe previous (?:day|evening|night)\b", -1),
    (r"\byesterday\b", -1),
    (r"\bearlier that (?:day|morning|evening)\b", -0.1),
    (r"\bthat (?:morning|afternoon|evening|night)\b", 0),
    (r"\bon the day of the (?:landslide|failure|incident)\b", 0),
    (r"\bimmediately before\b", -0.01),
    (r"\bjust before\b", -0.01),
    (r"\bduring the (?:landslide|failure|collapse)\b", 0.001),
    (r"\bimmediately after\b", 0.01),
    (r"\bshortly after\b", 0.02),
    (r"\bafterwards\b", 0.05),
    (r"\bthe next day\b", 1),
    (r"\bthe following day\b", 1),
]

# Rough minute-of-day anchors for vague parts of the day.
DAYPART_MINUTES = {
    "early morning": 6 * 60,
    "morning": 9 * 60,
    "midday": 12 * 60,
    "noon": 12 * 60,
    "lunchtime": 12 * 60 + 30,
    "afternoon": 15 * 60,
    "evening": 19 * 60,
    "night": 22 * 60,
    "midnight": 0,
}

_CLOCK_RE = re.compile(
    r"\b(\d{1,2})\s*[:.]\s*(\d{2})\s*(a\.?m\.?|p\.?m\.?)?|\b(\d{1,2})\s*(a\.?m\.?|p\.?m\.?)",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+([A-Za-z]{3,9})\.?\s+(\d{4})\b|"
    r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2}),?\s+(\d{4})\b|"
    r"\b(\d{4})-(\d{2})-(\d{2})\b"
)


@dataclass
class TemporalRef:
    """A parsed temporal reference."""

    raw: str | None
    absolute_date: date | None
    minute_of_day: int | None
    day_offset: float | None
    confidence: str  # "absolute" | "relative" | "clock-only" | "none"

    def effective_day_offset(self, event_date: date | None = None) -> float | None:
        """Day offset actually used for ordering and for the timeline label.

        Both the sort key and the printed bucket heading derive from this one
        value, so a statement can never be sorted into one bucket and labelled
        with another.
        """
        if self.day_offset is not None:
            return float(self.day_offset)
        if self.absolute_date is not None and event_date is not None:
            return float((self.absolute_date - event_date).days)
        if self.minute_of_day is not None:
            # A bare clock time with no date is assumed to be the event day.
            return 0.0
        return None

    def sort_key(self, event_date: date | None = None) -> tuple[float, float]:
        """Sortable key; statements with no time at all land at the end."""
        day = self.effective_day_offset(event_date)
        day = 9_999.0 if day is None else day
        minute = float(self.minute_of_day if self.minute_of_day is not None else 12 * 60)
        return (day, minute)


def parse_clock(text: str) -> int | None:
    """Return minutes since midnight for the first clock time in ``text``."""
    m = _CLOCK_RE.search(text)
    if not m:
        low = text.lower()
        for word, minutes in DAYPART_MINUTES.items():
            if word in low:
                return minutes
        return None

    if m.group(1) is not None:
        hour, minute, meridiem = int(m.group(1)), int(m.group(2)), (m.group(3) or "")
    else:
        hour, minute, meridiem = int(m.group(4)), 0, (m.group(5) or "")

    meridiem = meridiem.lower().replace(".", "")
    if meridiem == "pm" and hour != 12:
        hour += 12
    elif meridiem == "am" and hour == 12:
        hour = 0
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        return None
    return hour * 60 + minute


def parse_date(text: str) -> date | None:
    """Return the first absolute date found in ``text``."""
    m = _DATE_RE.search(text)
    if not m:
        return None
    try:
        if m.group(1):
            day, month_name, year = int(m.group(1)), m.group(2).lower(), int(m.group(3))
            month = MONTHS.get(month_name) or MONTHS.get(month_name[:3])
            if not month:
                return None
            return date(year, month, day)
        if m.group(4):
            month_name, day, year = m.group(4).lower(), int(m.group(5)), int(m.group(6))
            month = MONTHS.get(month_name) or MONTHS.get(month_name[:3])
            if not month:
                return None
            return date(year, month, day)
        return date(int(m.group(7)), int(m.group(8)), int(m.group(9)))
    except ValueError:
        return None


def parse_relative_days(text: str) -> float | None:
    low = text.lower()
    for pattern, offset in RELATIVE_DAYS:
        if re.search(pattern, low):
            return offset
    return None


def parse_temporal(text: str, event_date: date | None = None) -> TemporalRef:
    """Parse any temporal information out of a witness statement."""
    abs_date = parse_date(text)
    minute = parse_clock(text)
    rel = parse_relative_days(text)

    day_offset: float | None = None
    confidence = "none"
    if abs_date is not None:
        confidence = "absolute"
        if event_date is not None:
            day_offset = float((abs_date - event_date).days)
            # "a few days before 23 July 1994" anchors on the date AND the
            # relative marker, so the two must be combined rather than the
            # absolute date silently winning.
            if rel is not None and rel < 0:
                day_offset += rel
                confidence = "absolute+relative"
    elif rel is not None:
        confidence = "relative"
        day_offset = rel
    elif minute is not None:
        confidence = "clock-only"

    raw_bits = [b for b in (
        abs_date.strftime("%d %B %Y") if abs_date else None,
        f"{minute // 60:02d}:{minute % 60:02d}" if minute is not None else None,
    ) if b]

    return TemporalRef(
        raw=" ".join(raw_bits) or None,
        absolute_date=abs_date,
        minute_of_day=minute,
        day_offset=day_offset,
        confidence=confidence,
    )


def infer_event_date(texts: list[str]) -> date | None:
    """Pick the most frequently mentioned date; ties break toward the latest."""
    counts: dict[date, int] = {}
    for t in texts:
        d = parse_date(t)
        if d:
            counts[d] = counts.get(d, 0) + 1
    if not counts:
        return None
    best = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
    return best[0]


def format_day_offset(offset: float | None, event_date: date | None) -> str:
    """Human-readable label for a timeline bucket."""
    from datetime import timedelta

    if offset is None or offset >= 9_000:
        return "Timing not stated"
    if event_date is not None and float(offset).is_integer():
        return (event_date + timedelta(days=int(offset))).strftime("%d %B %Y")
    if offset <= -1:
        return f"About {abs(int(round(offset)))} day(s) before the failure"
    if offset < 0:
        return "Immediately before the failure"
    if offset == 0:
        return "On the day of the failure"
    if offset < 1:
        return "During / immediately after the failure"
    return f"About {int(round(offset))} day(s) after the failure"
