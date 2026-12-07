"""Spatiotemporal rainfall integration (paper Section 3.1.4, Fig. 3).

Workflow reproduced here:

  text summary -> extract location + date -> human review -> geocode with
  OpenStreetMap Nominatim -> build a date window around the event -> retrieve
  rainfall for nearby points -> plot and compare against the event date.

DATA SOURCE NOTE
----------------
The paper retrieves raingauge records from the Hong Kong CSDI (Common Spatial
Data Infrastructure). CSDI historical raingauge series are not available
through an open, key-free HTTP API, so this project offers:

  1. **CSV upload** - the faithful path. Export raingauge data from CSDI (or
     any other authority) and upload it. Columns: ``date``, ``rainfall_mm``,
     optional ``station``.
  2. **Open-Meteo ERA5 archive** - a live, free, key-free reanalysis archive
     covering 1940 to the present. This is real data, but it is *reanalysis on
     a coarse grid*, which smooths localised convective extremes: for the
     Kwun Lung Lau event it reports a far lower daily peak than the Hong Kong
     raingauge network did. The app states this wherever ERA5 data is shown.
  3. **Bundled sample CSVs** - cached ERA5 responses, for offline demos.

No rainfall value is ever synthesised.
"""
from __future__ import annotations

import json
import logging
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date, timedelta

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Step 1: extract location and date from the generated summary
# --------------------------------------------------------------------------- #
@dataclass
class EventLocation:
    location: str | None
    event_date: date | None
    source: str              # "llm" | "deterministic" | "manual"
    confidence: str = "medium"
    notes: list[str] = field(default_factory=list)


RECOGNISER_SYSTEM = (
    "You extract structured metadata from landslide investigation summaries. "
    "You return strict JSON and never guess: if a field is absent, return null."
)

RECOGNISER_USER = """Extract the landslide location and occurrence date from the summary below.

Return JSON: {{"date": "YYYYMMDD" or null, "location": "<place name>" or null}}

The location should be a geocodable place name (estate, street, district, city),
exactly as the summary states it. Do not invent a location.

SUMMARY:
{summary}
"""

_PROPER_NOUN_RE = re.compile(
    r"\b(?:below|at|near|in|on|of)\s+((?:[A-Z][\w'\-]+\s+){1,4}"
    r"(?:Lau|Road|Street|Estate|Avenue|Lane|Terrace|Hill|Path|Court|Garden|Village|Bay|Island))\b"
)


def extract_event_metadata_deterministic(summary_text: str) -> EventLocation:
    """Rule-based location/date extraction (Local Mode)."""
    from core.temporal import infer_event_date, parse_date

    notes: list[str] = []
    event_date = infer_event_date(summary_text.splitlines()) or parse_date(summary_text)

    counts: dict[str, int] = {}
    for m in _PROPER_NOUN_RE.finditer(summary_text):
        name = re.sub(r"\s+", " ", m.group(1)).strip()
        counts[name] = counts.get(name, 0) + 1
    location = max(counts, key=counts.get) if counts else None
    if location is None:
        notes.append(
            "No place name matching a street/estate pattern was found. Enter the location manually."
        )
    return EventLocation(
        location=location,
        event_date=event_date,
        source="deterministic",
        confidence="low" if location is None else "medium",
        notes=notes,
    )


def extract_event_metadata(summary_text: str, client=None) -> EventLocation:
    """Extract with the LLM recogniser when available, else deterministically."""
    if client is not None and client.available:
        data, resp = client.chat_json(
            RECOGNISER_SYSTEM, RECOGNISER_USER.format(summary=summary_text[:16000]),
            temperature=0.0,
        )
        if data:
            raw_date = data.get("date")
            parsed: date | None = None
            if raw_date:
                digits = re.sub(r"\D", "", str(raw_date))
                if len(digits) == 8:
                    try:
                        parsed = date(int(digits[:4]), int(digits[4:6]), int(digits[6:8]))
                    except ValueError:
                        parsed = None
            return EventLocation(
                location=(data.get("location") or None),
                event_date=parsed,
                source="llm",
                confidence="medium",
                notes=["Review and correct these values before retrieving rainfall data."],
            )
        logger.warning("LLM recogniser failed: %s", resp.error)
    return extract_event_metadata_deterministic(summary_text)


# --------------------------------------------------------------------------- #
# Step 2: geocoding (OpenStreetMap Nominatim, as in the paper)
# --------------------------------------------------------------------------- #
@dataclass
class GeocodeResult:
    query: str
    latitude: float
    longitude: float
    display_name: str
    provider: str = "OpenStreetMap Nominatim"
    licence: str = ""


def geocode(query: str, settings: Settings | None = None) -> GeocodeResult:
    """Resolve a place name to coordinates. Raises on failure."""
    settings = settings or get_settings()
    url = f"{settings.nominatim_url}?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "limit": 1}
    )
    req = urllib.request.Request(url, headers={"User-Agent": settings.http_user_agent})
    with urllib.request.urlopen(req, timeout=settings.network_timeout_s) as resp:
        payload = json.load(resp)
    if not payload:
        raise LookupError(f"Nominatim returned no match for {query!r}.")
    first = payload[0]
    return GeocodeResult(
        query=query,
        latitude=float(first["lat"]),
        longitude=float(first["lon"]),
        display_name=str(first.get("display_name", query)),
        licence=str(first.get("licence", "")),
    )


# --------------------------------------------------------------------------- #
# Step 3: date window
# --------------------------------------------------------------------------- #
def build_date_window(event_date: date, days: int = 14) -> tuple[date, date]:
    """Window of +/- ``days`` around the event (the paper uses two weeks)."""
    if days < 1:
        raise ValueError("window must be at least one day")
    return event_date - timedelta(days=days), event_date + timedelta(days=days)


# --------------------------------------------------------------------------- #
# Step 4: rainfall retrieval
# --------------------------------------------------------------------------- #
@dataclass
class RainfallSeries:
    station: str
    latitude: float | None
    longitude: float | None
    distance_km: float | None
    dates: list[date]
    values_mm: list[float]
    source: str
    source_detail: str = ""

    @property
    def total_mm(self) -> float:
        return float(sum(v for v in self.values_mm if v is not None))

    def peak(self) -> tuple[date, float] | None:
        pairs = [(d, v) for d, v in zip(self.dates, self.values_mm) if v is not None]
        return max(pairs, key=lambda p: p[1]) if pairs else None


@dataclass
class RainfallBundle:
    series: list[RainfallSeries]
    source: str
    available: bool
    detail: str
    event_date: date | None = None
    window: tuple[date, date] | None = None
    caveats: list[str] = field(default_factory=list)


# The Open-Meteo ERA5 archive serves an effective cell of roughly 0.25 degrees
# (~25-30 km). Smaller offsets resolve to the SAME cell and return identical
# series, so the offsets below are spaced to hit genuinely distinct cells.
ERA5_CELL_DEG = 0.25
_GRID_OFFSETS = [
    (0.00, 0.00),
    (ERA5_CELL_DEG, 0.00), (-ERA5_CELL_DEG, 0.00),
    (0.00, ERA5_CELL_DEG), (0.00, -ERA5_CELL_DEG),
    (ERA5_CELL_DEG, ERA5_CELL_DEG), (-ERA5_CELL_DEG, -ERA5_CELL_DEG),
    (ERA5_CELL_DEG, -ERA5_CELL_DEG), (-ERA5_CELL_DEG, ERA5_CELL_DEG),
]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    import math

    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def fetch_open_meteo(
    latitude: float,
    longitude: float,
    start: date,
    end: date,
    *,
    n_points: int = 5,
    settings: Settings | None = None,
) -> RainfallBundle:
    """Retrieve daily precipitation from the Open-Meteo ERA5 archive.

    Several surrounding grid points are queried so the spatial variability can
    be inspected, mirroring the paper's "five nearest raingauges" view. These
    are ERA5 grid points, NOT raingauges, and are labelled as such.
    """
    settings = settings or get_settings()
    caveats = [
        "Source: Open-Meteo ERA5 reanalysis archive (free, no API key).",
        "ERA5 is a gridded reanalysis, not a gauge record. It smooths localised "
        "convective extremes, so daily peaks are typically LOWER than a nearby "
        "raingauge would record. For quantitative work, upload the authority's "
        "raingauge CSV instead.",
        "These are ERA5 grid points, not physical raingauges. Distinct values appear "
        "only about 0.25 degrees (~25-30 km) apart in this archive, so the "
        "surrounding points are far coarser than a municipal raingauge network.",
    ]

    series: list[RainfallSeries] = []
    errors: list[str] = []
    for i, (dlat, dlon) in enumerate(_GRID_OFFSETS[: max(1, n_points)]):
        lat, lon = latitude + dlat, longitude + dlon
        params = urllib.parse.urlencode({
            "latitude": f"{lat:.6f}", "longitude": f"{lon:.6f}",
            "start_date": start.isoformat(), "end_date": end.isoformat(),
            "daily": "precipitation_sum", "timezone": "auto",
        })
        url = f"{settings.open_meteo_url}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": settings.http_user_agent})
        try:
            with urllib.request.urlopen(req, timeout=settings.network_timeout_s) as resp:
                payload = json.load(resp)
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))
            continue

        daily = payload.get("daily") or {}
        times = daily.get("time") or []
        values = daily.get("precipitation_sum") or []
        if not times:
            continue
        glat, glon = float(payload.get("latitude", lat)), float(payload.get("longitude", lon))
        series.append(
            RainfallSeries(
                station=f"ERA5 grid {i + 1} ({glat:.3f}, {glon:.3f})",
                latitude=glat, longitude=glon,
                distance_km=round(_haversine_km(latitude, longitude, glat, glon), 2),
                dates=[date.fromisoformat(t) for t in times],
                values_mm=[float(v) if v is not None else 0.0 for v in values],
                source="open-meteo-era5",
                source_detail="ERA5 reanalysis via the Open-Meteo archive API.",
            )
        )

    # Different offsets can land in the same ERA5 cell while the API echoes back
    # slightly different coordinates, so de-duplicate on the returned VALUES.
    unique: dict[tuple, RainfallSeries] = {}
    for item in series:
        key = tuple(round(v, 3) for v in item.values_mm)
        existing = unique.get(key)
        if existing is None or (item.distance_km or 0) < (existing.distance_km or 0):
            unique[key] = item
    series = sorted(unique.values(), key=lambda it: it.distance_km or 0.0)
    for rank, item in enumerate(series, start=1):
        item.station = f"ERA5 cell {rank} ({item.latitude:.2f}, {item.longitude:.2f})"

    if not series:
        return RainfallBundle(
            [], "open-meteo-era5", False,
            "Could not retrieve ERA5 rainfall data. " + ("; ".join(errors[:2]) if errors else ""),
            caveats=caveats,
        )

    if len(series) < n_points:
        caveats.append(
            f"{len(series)} distinct ERA5 grid cell(s) resolved from {n_points} requested "
            "sample points (neighbouring offsets fall in the same cell)."
        )

    return RainfallBundle(
        series, "open-meteo-era5", True,
        f"Retrieved {len(series)} ERA5 grid series from the Open-Meteo archive.",
        window=(start, end), caveats=caveats,
    )


def load_rainfall_csv(file_or_path, *, source_label: str = "user CSV upload") -> RainfallBundle:
    """Load rainfall from a CSV with columns: date, rainfall_mm, [station]."""
    import pandas as pd

    df = pd.read_csv(file_or_path)
    cols = {c.lower().strip(): c for c in df.columns}

    date_col = next((cols[c] for c in ("date", "day", "datetime", "time") if c in cols), None)
    value_col = next(
        (cols[c] for c in ("rainfall_mm", "rainfall", "precipitation_mm", "precipitation",
                           "rain_mm", "value", "mm") if c in cols),
        None,
    )
    station_col = next((cols[c] for c in ("station", "gauge", "raingauge", "name") if c in cols), None)

    if date_col is None or value_col is None:
        raise ValueError(
            "CSV must contain a date column ('date') and a rainfall column "
            f"('rainfall_mm'). Found: {list(df.columns)}"
        )

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    before = len(df)
    df = df.dropna(subset=[date_col])
    dropped = before - len(df)

    series: list[RainfallSeries] = []
    groups = df.groupby(station_col) if station_col else [("Uploaded series", df)]
    for name, sub in groups:
        sub = sub.sort_values(date_col)
        series.append(
            RainfallSeries(
                station=str(name),
                latitude=None, longitude=None, distance_km=None,
                dates=[d.date() for d in sub[date_col]],
                values_mm=[float(v) if v == v else 0.0 for v in sub[value_col]],
                source="csv",
                source_detail=source_label,
            )
        )

    caveats = [f"Source: {source_label}. Values are used exactly as supplied."]
    if dropped:
        caveats.append(f"{dropped} row(s) with unparseable dates were skipped.")
    return RainfallBundle(
        series, "csv", True, f"Loaded {len(series)} series from CSV.", caveats=caveats
    )


# --------------------------------------------------------------------------- #
# Step 5: peak detection and event comparison
# --------------------------------------------------------------------------- #
@dataclass
class RainfallPeak:
    station: str
    date: date
    value_mm: float
    days_from_event: int | None


def find_peaks(
    bundle: RainfallBundle, event_date: date | None, *, top_n: int = 3, min_mm: float = 1.0
) -> list[RainfallPeak]:
    """Return the largest daily totals per series, with their offset from the event."""
    peaks: list[RainfallPeak] = []
    for s in bundle.series:
        pairs = sorted(
            ((d, v) for d, v in zip(s.dates, s.values_mm) if v is not None and v >= min_mm),
            key=lambda p: -p[1],
        )
        for d, v in pairs[:top_n]:
            peaks.append(
                RainfallPeak(
                    station=s.station, date=d, value_mm=float(v),
                    days_from_event=(d - event_date).days if event_date else None,
                )
            )
    return sorted(peaks, key=lambda p: -p.value_mm)


def antecedent_totals(
    series: RainfallSeries, event_date: date, windows: tuple[int, ...] = (1, 3, 7, 14, 15)
) -> dict[str, float]:
    """Rolling rainfall totals before and including the event day."""
    lookup = {d: (v or 0.0) for d, v in zip(series.dates, series.values_mm)}
    out: dict[str, float] = {}
    for w in windows:
        total = sum(lookup.get(event_date - timedelta(days=i), 0.0) for i in range(w))
        out[f"{w}-day antecedent (to event day)"] = round(total, 1)
    out["Event day"] = round(lookup.get(event_date, 0.0), 1)
    return out


def summarise_rainfall(bundle: RainfallBundle, event_date: date | None) -> list[str]:
    """Plain-language findings, stated only where the data supports them."""
    if not bundle.available or not bundle.series:
        return ["No rainfall data is available, so no rainfall interpretation is offered."]

    lines: list[str] = []
    nearest = bundle.series[0]
    peak = nearest.peak()
    if peak:
        lines.append(
            f"At {nearest.station}, the largest daily total in the window was "
            f"{peak[1]:.1f} mm on {peak[0].strftime('%d %B %Y')}."
        )
    if event_date:
        totals = antecedent_totals(nearest, event_date)
        lines.append(
            f"Rainfall on the event day ({event_date.strftime('%d %B %Y')}) was "
            f"{totals['Event day']:.1f} mm; the 3-day antecedent total was "
            f"{totals['3-day antecedent (to event day)']:.1f} mm and the 14-day total "
            f"{totals['14-day antecedent (to event day)']:.1f} mm."
        )
        if peak:
            offset = (peak[0] - event_date).days
            if offset == 0:
                lines.append("The largest daily rainfall in the window fell on the event day itself.")
            elif -3 <= offset < 0:
                lines.append(
                    f"The largest daily rainfall fell {abs(offset)} day(s) BEFORE the landslide, "
                    "consistent with failure following a period of intense rainfall."
                )
            elif 0 < offset <= 3:
                lines.append(
                    f"The largest daily rainfall fell {offset} day(s) AFTER the landslide, so the "
                    "peak in this window did not trigger the event."
                )
            else:
                lines.append(
                    f"The largest daily rainfall in the window is {abs(offset)} day(s) from the "
                    "event and is unlikely to be directly related."
                )
    lines.extend(bundle.caveats)
    return lines
