"""Telemetry-fused deterministic rule engine for security and drone safety alerts.

Rules operate on *tracks* (cross-frame memory) plus *telemetry* (zone, clock,
battery, altitude, video-telemetry skew), never raw isolated bounding boxes.
"""

from __future__ import annotations

from typing import Any

from src.telemetry import is_night_hour

VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle"}


def _zone_label_lookup(zones: list[dict[str, Any]]) -> dict[str, str]:
    return {z["id"]: z["label"] for z in zones}


def _hour_from_hms(hms: str) -> int:
    try:
        return int(hms.split(":")[0])
    except Exception:
        return 12


def evaluate_rules(
    scenario_id: str,
    tracks: list[dict[str, Any]],
    telemetry_rows: list[dict[str, Any]],
    rules: dict[str, Any],
    zones: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (events, alerts) derived strictly from tracked entities + telemetry."""
    events: list[dict[str, Any]] = []
    alerts: list[dict[str, Any]] = []
    zmap = _zone_label_lookup(zones)

    night_win = rules["night_window"]
    loiter_cfg = rules["loitering"]
    rz_cfg = rules["restricted_zone_entry"]
    re_cfg = rules["vehicle_reentry"]
    veh_cfg = rules["vehicle_log"]
    safe_cfg = rules["telemetry_safety"]

    # Map wall-time -> closest telemetry snapshot for alert evidence
    def closest_telem(ts_sec: float) -> dict[str, Any]:
        if not telemetry_rows:
            return {}
        return min(telemetry_rows, key=lambda t: abs(t["timestamp_sec"] - ts_sec))

    # --- 1. Entity-level logs & security rules ---
    for tr in tracks:
        primary_zone = tr["zones"][0] if tr["zones"] else "unassigned"
        primary_zone_label = zmap.get(primary_zone, primary_zone.replace("_", " ").title())
        attr = f"{tr['dominant_attr']} " if tr.get("dominant_attr") else ""
        pretty_name = f"{attr}{tr['label']}".strip().capitalize()
        first_hour = _hour_from_hms(tr["first_wall_time"])
        at_night = is_night_hour(first_hour, night_win)
        telem = closest_telem(tr["first_seen_sec"])

        # Unique visit event log (deduplicated per track — NOT per frame!)
        if tr["label"] in VEHICLE_LABELS and tr["max_confidence"] >= veh_cfg["min_confidence"]:
            events.append(
                {
                    "scenario_id": scenario_id,
                    "timestamp_sec": tr["first_seen_sec"],
                    "wall_time_hms": tr["first_wall_time"],
                    "event_type": "vehicle_visit",
                    "severity": veh_cfg["severity"],
                    "zone_id": primary_zone,
                    "zone_label": primary_zone_label,
                    "track_id": tr["track_id"],
                    "summary": (
                        f"{pretty_name} logged at {primary_zone_label} "
                        f"({tr['first_wall_time']}–{tr['last_wall_time']}, "
                        f"{tr['frame_count']} {'frame' if tr['frame_count'] == 1 else 'frames'}, dwell {tr['dwell_seconds']:.1f}s)."
                    ),
                    "frame_id": tr["representative_frame_id"],
                    "evidence_frames": tr["frame_ids"],
                }
            )
        else:
            events.append(
                {
                    "scenario_id": scenario_id,
                    "timestamp_sec": tr["first_seen_sec"],
                    "wall_time_hms": tr["first_wall_time"],
                    "event_type": f"{tr['label']}_activity",
                    "severity": "INFO",
                    "zone_id": primary_zone,
                    "zone_label": primary_zone_label,
                    "track_id": tr["track_id"],
                    "summary": (
                        f"{pretty_name} seen at {primary_zone_label} "
                        f"({tr['first_wall_time']}–{tr['last_wall_time']}, "
                        f"dwell {tr['dwell_seconds']:.1f}s, moved {tr['displacement_px']:.0f}px)."
                    ),
                    "frame_id": tr["representative_frame_id"],
                    "evidence_frames": tr["frame_ids"],
                }
            )

        # Rule: Loitering (person + long dwell + low net displacement)
        if tr["label"] == "person":
            if (
                tr["dwell_seconds"] >= loiter_cfg["min_dwell_seconds"]
                and tr["displacement_px"] <= loiter_cfg["max_displacement_px"]
            ):
                sev = loiter_cfg["night_severity"] if at_night else loiter_cfg["day_severity"]
                alerts.append(
                    {
                        "scenario_id": scenario_id,
                        "rule_id": "LOITERING_ALERT",
                        "severity": sev,
                        "title": f"Person loitering at {primary_zone_label}",
                        "explanation": (
                            f"Track {tr['track_id']} stayed in {primary_zone_label} for "
                            f"{tr['dwell_seconds']:.1f}s while moving only {tr['displacement_px']:.0f}px "
                            f"({'after-hours window' if at_night else 'daytime window'})."
                        ),
                        "recommendation": (
                            "Open live dock feed, sound/trigger spotlight or gate intercom warning, "
                            "and dispatch on-site security if identity is unverified."
                        ),
                        "timestamp_sec": tr["first_seen_sec"],
                        "wall_time_hms": tr["first_wall_time"],
                        "zone_id": primary_zone,
                        "zone_label": primary_zone_label,
                        "track_id": tr["track_id"],
                        "confidence": tr["avg_confidence"],
                        "frame_ids": tr["frame_ids"],
                        "is_injected": False,
                        "telemetry_snapshot": telem,
                    }
                )
            elif at_night and primary_zone in rz_cfg["restricted_zones_at_night"]:
                # Rule: After-hours presence (walk-by / pass-through — NOT labeled loitering!)
                alerts.append(
                    {
                        "scenario_id": scenario_id,
                        "rule_id": "RESTRICTED_ZONE_ENTRY",
                        "severity": rz_cfg["severity_night"],
                        "title": f"After-hours person crossing {primary_zone_label}",
                        "explanation": (
                            f"Track {tr['track_id']} entered {primary_zone_label} at {tr['first_wall_time']} "
                            f"(night window {night_win['start_hour']:02d}:00–{night_win['end_hour']:02d}:00). "
                            f"Dwell was {tr['dwell_seconds']:.1f}s with {tr['displacement_px']:.0f}px travel, "
                            f"so it is classified as transit rather than loitering."
                        ),
                        "recommendation": (
                            "Verify against authorized patrol/shift schedule. Keep track on watchlist "
                            "in case the subject returns or lingers."
                        ),
                        "timestamp_sec": tr["first_seen_sec"],
                        "wall_time_hms": tr["first_wall_time"],
                        "zone_id": primary_zone,
                        "zone_label": primary_zone_label,
                        "track_id": tr["track_id"],
                        "confidence": tr["avg_confidence"],
                        "frame_ids": tr["frame_ids"],
                        "is_injected": False,
                        "telemetry_snapshot": telem,
                    }
                )

        # Rule: Night-time vehicle entry in restricted zone
        if (
            tr["label"] in VEHICLE_LABELS
            and at_night
            and primary_zone in rz_cfg["restricted_zones_at_night"]
            and tr["max_confidence"] >= veh_cfg["min_confidence"]
        ):
            alerts.append(
                {
                    "scenario_id": scenario_id,
                    "rule_id": "NIGHT_VEHICLE_ENTRY",
                    "severity": rz_cfg["severity_night"],
                    "title": f"After-hours {tr['label']} detected at {primary_zone_label}",
                    "explanation": (
                        f"{pretty_name} (track {tr['track_id']}) moved through {primary_zone_label} at "
                        f"{tr['first_wall_time']} during the restricted night window "
                        f"(confidence {tr['avg_confidence']:.2f}, {tr['frame_count']} {'frame' if tr['frame_count'] == 1 else 'frames'})."
                    ),
                    "recommendation": (
                        "Check gate access log for matching vehicle authorization; save this clip "
                        "to the incident bucket before 7-day rolling purge."
                    ),
                    "timestamp_sec": tr["first_seen_sec"],
                    "wall_time_hms": tr["first_wall_time"],
                    "zone_id": primary_zone,
                    "zone_label": primary_zone_label,
                    "track_id": tr["track_id"],
                    "confidence": tr["avg_confidence"],
                    "frame_ids": tr["frame_ids"],
                    "is_injected": False,
                    "telemetry_snapshot": telem,
                }
            )

        # Rule: Possible vehicle re-entry via CLIP appearance similarity
        if (
            tr["label"] in VEHICLE_LABELS
            and tr.get("re_entry_of")
            and (tr.get("re_entry_similarity") or 0.0) >= re_cfg["similarity_threshold"]
        ):
            alerts.append(
                {
                    "scenario_id": scenario_id,
                    "rule_id": "VEHICLE_REENTRY_CANDIDATE",
                    "severity": re_cfg["severity"],
                    "title": f"Possible repeat {tr['dominant_attr'] or ''} {tr['label']} visit".replace("  ", " "),
                    "explanation": (
                        f"Track {tr['track_id']} at {tr['first_wall_time']} visually resembles earlier "
                        f"track {tr['re_entry_of']} (CLIP crop cosine similarity {tr['re_entry_similarity']:.3f}). "
                        f"Flagged as a candidate re-entry—overhead cameras without plate OCR cannot confirm identity with 100% certainty."
                    ),
                    "recommendation": (
                        "Review side-by-side keyframe thumbnails from both tracks before treating "
                        "as a repeat visitor or tailgating vehicle."
                    ),
                    "timestamp_sec": tr["first_seen_sec"],
                    "wall_time_hms": tr["first_wall_time"],
                    "zone_id": primary_zone,
                    "zone_label": primary_zone_label,
                    "track_id": tr["track_id"],
                    "confidence": tr["re_entry_similarity"],
                    "frame_ids": tr["frame_ids"],
                    "is_injected": False,
                    "telemetry_snapshot": telem,
                }
            )

    # --- 2. Drone telemetry health & safety rules (emit once per breach episode) ---
    low_bat_fired = False
    alt_fired = False
    skew_fired = False
    for row in sorted(telemetry_rows, key=lambda r: r["timestamp_sec"]):
        if not low_bat_fired and row["battery_pct"] < safe_cfg["min_battery_pct"]:
            low_bat_fired = True
            alerts.append(
                {
                    "scenario_id": scenario_id,
                    "rule_id": "LOW_BATTERY_RTH",
                    "severity": safe_cfg["severity_battery"],
                    "title": f"Drone battery below threshold ({row['battery_pct']:.1f}%)",
                    "explanation": (
                        f"{row.get('drone_id') or scenario_id} battery dropped below {safe_cfg['min_battery_pct']:.0f}% "
                        f"at {row['wall_time_hms']} (simulated telemetry packet at t={row['timestamp_sec']:.1f}s)."
                    ),
                    "recommendation": (
                        "Trigger Return-to-Dock (RTD) charging cycle and hand off sector watch "
                        "to the backup dock camera."
                    ),
                    "timestamp_sec": row["timestamp_sec"],
                    "wall_time_hms": row["wall_time_hms"],
                    "zone_id": row["camera_zone_id"],
                    "zone_label": row["camera_zone_label"],
                    "track_id": None,
                    "confidence": 1.0,
                    "frame_ids": [],
                    "is_injected": False,
                    "telemetry_snapshot": row,
                }
            )

        if not alt_fired and (
            row["altitude_m"] < safe_cfg["min_altitude_m"]
            or row["altitude_m"] > safe_cfg["max_altitude_m"]
        ):
            alt_fired = True
            alerts.append(
                {
                    "scenario_id": scenario_id,
                    "rule_id": "ALTITUDE_CORRIDOR_BREACH",
                    "severity": safe_cfg["severity_altitude"],
                    "title": f"Altitude outside safe corridor ({row['altitude_m']:.1f}m)",
                    "explanation": (
                        f"Reported altitude {row['altitude_m']:.1f}m at {row['wall_time_hms']} breached "
                        f"configured corridor [{safe_cfg['min_altitude_m']:.0f}m, {safe_cfg['max_altitude_m']:.0f}m]."
                    ),
                    "recommendation": (
                        "Hold automated patrol, inspect barometer/GPS health, and alert flight operator."
                    ),
                    "timestamp_sec": row["timestamp_sec"],
                    "wall_time_hms": row["wall_time_hms"],
                    "zone_id": row["camera_zone_id"],
                    "zone_label": row["camera_zone_label"],
                    "track_id": None,
                    "confidence": 1.0,
                    "frame_ids": [],
                    "is_injected": False,
                    "telemetry_snapshot": row,
                }
            )

        if not skew_fired and row["clock_skew_ms"] > safe_cfg["max_clock_skew_ms"]:
            skew_fired = True
            alerts.append(
                {
                    "scenario_id": scenario_id,
                    "rule_id": "TELEMETRY_CLOCK_SKEW",
                    "severity": safe_cfg["severity_skew"],
                    "title": f"Video-telemetry clock skew ({row['clock_skew_ms']:.0f} ms)",
                    "explanation": (
                        f"Frame and telemetry timestamps drifted by {row['clock_skew_ms']:.0f}ms at "
                        f"{row['wall_time_hms']} (limit {safe_cfg['max_clock_skew_ms']:.0f}ms). "
                        f"Zone attribution during this gap has lower reliability."
                    ),
                    "recommendation": (
                        "Resync dock NTP clock and mark alerts recorded during the skew window for manual check."
                    ),
                    "timestamp_sec": row["timestamp_sec"],
                    "wall_time_hms": row["wall_time_hms"],
                    "zone_id": row["camera_zone_id"],
                    "zone_label": row["camera_zone_label"],
                    "track_id": None,
                    "confidence": 0.95,
                    "frame_ids": [],
                    "is_injected": False,
                    "telemetry_snapshot": row,
                }
            )

    # Sort chronologically, highest severity first on ties
    sev_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "INFO": 4}
    alerts.sort(key=lambda a: (a["timestamp_sec"], sev_rank.get(a["severity"], 9)))
    events.sort(key=lambda e: e["timestamp_sec"])
    return events, alerts


def evaluate_injected_scenario(
    scenario_id: str,
    payload: dict[str, Any],
    rules: dict[str, Any],
    zones: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run the *exact same* rule engine on a user-injected synthetic event.

    Clearly flagged with `is_injected=True` so operators can test emergency
    cases (e.g., midnight loitering, low battery) without corrupting real video metrics.
    """
    zmap = _zone_label_lookup(zones)
    zone_id = payload.get("zone_id") or (zones[0]["id"] if zones else "main_gate")
    wall_time = payload.get("wall_time_hms", "00:01:00")
    track = {
        "track_id": payload.get("track_id", "INJ-TEST-01"),
        "label": payload.get("object_label", "person"),
        "dominant_attr": payload.get("attribute", ""),
        "first_seen_sec": float(payload.get("timestamp_sec", 99.0)),
        "last_seen_sec": float(payload.get("timestamp_sec", 99.0)) + float(payload.get("dwell_seconds", 8.0)),
        "first_wall_time": wall_time,
        "last_wall_time": wall_time,
        "dwell_seconds": float(payload.get("dwell_seconds", 8.0)),
        "displacement_px": float(payload.get("displacement_px", 18.0)),
        "frame_count": max(2, int(float(payload.get("dwell_seconds", 8.0)))),
        "avg_confidence": float(payload.get("confidence", 0.91)),
        "max_confidence": float(payload.get("confidence", 0.91)),
        "zones": [zone_id],
        "frame_ids": [],
        "representative_frame_id": None,
        "re_entry_of": payload.get("re_entry_of"),
        "re_entry_similarity": payload.get("re_entry_similarity"),
    }
    telem_row = {
        "drone_id": "SIM-INJECT",
        "timestamp_sec": float(payload.get("timestamp_sec", 99.0)),
        "wall_time_hms": wall_time,
        "altitude_m": float(payload.get("altitude_m", 18.0)),
        "battery_pct": float(payload.get("battery_pct", 80.0)),
        "clock_skew_ms": float(payload.get("clock_skew_ms", 45.0)),
        "camera_zone_id": zone_id,
        "camera_zone_label": zmap.get(zone_id, zone_id),
        "is_simulated": True,
    }
    _, alerts = evaluate_rules(scenario_id, [track], [telem_row], rules, zones)
    for a in alerts:
        a["is_injected"] = True
        a["title"] = f"[Simulated Test] {a['title']}"
    return alerts

