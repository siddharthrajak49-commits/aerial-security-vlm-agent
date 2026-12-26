"""Schema-realistic simulated dock telemetry and zone resolution.

Note: Public overhead parking-lot videos do not ship with MAVLink dock logs.
This module explicitly generates *simulated* synchronized telemetry matched to
real video timestamps so telemetry-fusion rules (zones, night escalation,
battery safety, altitude corridor, and clock-skew detection) can be exercised
honestly without pretending the flight logs came from a physical drone.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any


def point_in_polygon(x: float, y: float, polygon: list[list[float]]) -> bool:
    """Ray-casting point-in-polygon check in normalized image coords [0..1]."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def resolve_zone(
    cx_norm: float,
    cy_norm: float,
    zones: list[dict[str, Any]],
) -> tuple[str, str]:
    """Return (zone_id, zone_label) for a normalized bounding-box bottom-center."""
    for zone in zones:
        if point_in_polygon(cx_norm, cy_norm, zone["polygon_norm"]):
            return zone["id"], zone["label"]
    return "unassigned", "Unassigned Area"


def generate_telemetry_packet(
    scenario: dict[str, Any],
    frame_idx: int,
    timestamp_sec: float,
    zones: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build one MAVLink-style dock telemetry snapshot aligned to timestamp_sec."""
    start_dt = datetime.fromisoformat(scenario["simulated_clock_start_iso"])
    wall_dt = start_dt + timedelta(seconds=timestamp_sec)

    # Gentle hover drift simulating a stationed drone holding position above the lot
    lat = scenario["base_lat"] + math.sin(timestamp_sec * 0.17) * 0.000018
    lon = scenario["base_lon"] + math.cos(timestamp_sec * 0.13) * 0.000021
    alt_m = scenario["base_altitude_m"] + math.sin(timestamp_sec * 0.25) * 0.35
    yaw_deg = (180.0 + math.sin(timestamp_sec * 0.08) * 3.5) % 360.0
    gimbal_pitch_deg = float(scenario["gimbal_pitch_deg"])

    # Linear battery drain (approx 0.08%/s during hover for demonstration visibility)
    battery_pct = float(scenario["start_battery_pct"]) - timestamp_sec * 0.08
    clock_skew_ms = round(abs(math.sin(timestamp_sec * 0.7)) * 120.0 + 35.0, 1)

    fault = scenario.get("inject_fault") or {}
    if "battery_drop_at_sec" in fault and timestamp_sec >= fault["battery_drop_at_sec"]:
        extra = (timestamp_sec - fault["battery_drop_at_sec"]) * fault.get(
            "battery_drop_rate_per_sec", 0.4
        )
        battery_pct -= extra

    if "altitude_breach_window_sec" in fault:
        lo, hi = fault["altitude_breach_window_sec"]
        if lo <= timestamp_sec <= hi:
            alt_m = float(fault.get("breach_altitude_m", 41.5))

    if "clock_skew_window_sec" in fault:
        lo, hi = fault["clock_skew_window_sec"]
        if lo <= timestamp_sec <= hi:
            clock_skew_ms = float(fault.get("clock_skew_ms", 2200.0))

    battery_pct = max(0.0, min(100.0, battery_pct))
    # Dock camera boresight points near center-lower frame
    zone_id, zone_label = resolve_zone(0.5, 0.5, zones)

    return {
        "drone_id": scenario["drone_id"],
        "frame_idx": frame_idx,
        "timestamp_sec": round(timestamp_sec, 3),
        "wall_time_iso": wall_dt.isoformat(),
        "wall_time_hms": wall_dt.strftime("%H:%M:%S"),
        "hour_local": wall_dt.hour,
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "altitude_m": round(alt_m, 2),
        "yaw_deg": round(yaw_deg, 1),
        "gimbal_pitch_deg": round(gimbal_pitch_deg, 1),
        "battery_pct": round(battery_pct, 1),
        "gps_fix": "3D_FIX",
        "satellites": 14,
        "clock_skew_ms": round(clock_skew_ms, 1),
        "camera_zone_id": zone_id,
        "camera_zone_label": zone_label,
        "is_simulated": True,
    }


def is_night_hour(hour_local: int, night_window: dict[str, int]) -> bool:
    """Handle wrap-around windows like 22:00 -> 06:00."""
    start_h = int(night_window["start_hour"])
    end_h = int(night_window["end_hour"])
    if start_h <= end_h:
        return start_h <= hour_local < end_h
    return hour_local >= start_h or hour_local < end_h

