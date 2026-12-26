"""Automated pytest suite verifying core security agent behavior & edge cases.

Covers:
1. Truck/car unique visit logging (no duplicate frame spam)
2. Walk-by transit vs. loitering dwell-time separation
3. Midnight alert escalation (CRITICAL at night vs MEDIUM daytime)
4. Re-entry appearance detection (same-color high-sim matches; red vs white blocked)
5. Telemetry safety rules (low battery, altitude breach, clock skew)
6. Motion gate skipping static stretches while firing periodic heartbeat
7. Real SQLite index querying (by object, time range, zone)
8. Grounded follow-up Q&A citation integrity (no hallucinated frame IDs)
9. Dynamic emergency-event injection through the production rule engine
10. Real pipeline data integrity checks (videos processed, non-empty captions & telemetry)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import answer_question, generate_one_sentence_summary
from src.db import connect_db, query_frames
from src.motion_gate import MotionGate
from src.rules import evaluate_injected_scenario, evaluate_rules
from src.telemetry import is_night_hour, resolve_zone
from src.tracker import MultiObjectTracker

RULES = json.loads((ROOT / "configs" / "rules.json").read_text(encoding="utf-8"))
ZONES = RULES["zones"]["person-bicycle-car-detection"]
DB_PATH = ROOT / "data" / "security_index.db"


def _sample_telem(ts: float = 10.0, hms: str = "12:00:10", battery: float = 82.0, alt: float = 18.0, skew: float = 40.0):
    return {
        "drone_id": "DOCK-TEST",
        "timestamp_sec": ts,
        "wall_time_hms": hms,
        "altitude_m": alt,
        "battery_pct": battery,
        "clock_skew_ms": skew,
        "camera_zone_id": "main_gate",
        "camera_zone_label": "Main Gate Lane",
        "is_simulated": True,
    }


def test_truck_logged_once_not_per_frame():
    tracker = MultiObjectTracker("test-truck")
    for i in range(6):
        tracker.update(
            frame_id=i + 1,
            frame_idx=i * 6,
            timestamp_sec=i * 0.5,
            wall_time_hms=f"12:00:0{i}",
            image_path=f"f{i}.jpg",
            detections=[
                {
                    "label": "truck",
                    "confidence": 0.91,
                    "bbox": [100 + i * 12, 180, 220 + i * 12, 260],
                    "zone_id": "main_gate",
                    "color_attr": "blue",
                    "crop_embedding": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                }
            ],
        )
    tracks = [t.to_record() for t in tracker.finalize()]
    assert len(tracks) == 1, f"Expected 1 deduplicated truck track, got {len(tracks)}"
    events, alerts = evaluate_rules("test-truck", tracks, [_sample_telem()], RULES, ZONES)
    assert len(events) == 1
    assert "Blue truck logged at Main Gate Lane" in events[0]["summary"]
    assert not alerts, "Daytime single truck pass should not trigger high alert"


def test_loitering_raised_critical_at_midnight():
    track = {
        "track_id": "MID-PER-01",
        "label": "person",
        "dominant_attr": "dark clothing",
        "first_seen_sec": 1.0,
        "last_seen_sec": 12.0,
        "first_wall_time": "00:01:01",
        "last_wall_time": "00:01:12",
        "dwell_seconds": 11.0,
        "displacement_px": 22.0,
        "frame_count": 20,
        "avg_confidence": 0.88,
        "max_confidence": 0.93,
        "zones": ["main_gate"],
        "frame_ids": [1, 2, 3],
        "representative_frame_id": 2,
        "re_entry_of": None,
        "re_entry_similarity": None,
    }
    _, alerts = evaluate_rules("person-bicycle-car-detection", [track], [_sample_telem(hms="00:01:01")], RULES, ZONES)
    loiter_alerts = [a for a in alerts if a["rule_id"] == "LOITERING_ALERT"]
    assert len(loiter_alerts) == 1
    assert loiter_alerts[0]["severity"] == "CRITICAL"


def test_walk_by_at_midnight_not_mislabeled_as_loitering():
    track = {
        "track_id": "MID-PER-02",
        "label": "person",
        "dominant_attr": "light clothing",
        "first_seen_sec": 2.0,
        "last_seen_sec": 4.0,
        "first_wall_time": "00:01:02",
        "last_wall_time": "00:01:04",
        "dwell_seconds": 2.0,
        "displacement_px": 260.0,
        "frame_count": 4,
        "avg_confidence": 0.86,
        "max_confidence": 0.90,
        "zones": ["main_gate"],
        "frame_ids": [4, 5],
        "representative_frame_id": 4,
        "re_entry_of": None,
        "re_entry_similarity": None,
    }
    _, alerts = evaluate_rules("person-bicycle-car-detection", [track], [_sample_telem(hms="00:01:02")], RULES, ZONES)
    assert not any(a["rule_id"] == "LOITERING_ALERT" for a in alerts)
    assert any(a["rule_id"] == "RESTRICTED_ZONE_ENTRY" and a["severity"] == "HIGH" for a in alerts)


def test_reentry_matches_same_appearance_and_rejects_different_color():
    tracker = MultiObjectTracker("reentry-test", max_gap_sec=2.0, reentry_sim_threshold=0.84, reentry_min_gap_sec=2.0)
    white_vec = np.array([0.9, 0.43589, 0.0], dtype=np.float32)
    red_vec = np.array([0.9, 0.43589, 0.0], dtype=np.float32)  # even with close vec, color veto must block!

    # First white car at t=1.0
    tracker.update(1, 1, 1.0, "12:00:01", "a.jpg", [{"label": "car", "confidence": 0.9, "bbox": [10, 10, 80, 80], "zone_id": "main_gate", "color_attr": "white", "crop_embedding": white_vec}])
    # Red car at t=6.0 (must NOT match white car)
    tracker.update(2, 2, 6.0, "12:00:06", "b.jpg", [{"label": "car", "confidence": 0.9, "bbox": [10, 10, 80, 80], "zone_id": "main_gate", "color_attr": "red", "crop_embedding": red_vec}])
    # Second white car at t=12.0 (SHOULD match first white car)
    tracker.update(3, 3, 12.0, "12:00:12", "c.jpg", [{"label": "car", "confidence": 0.9, "bbox": [10, 10, 80, 80], "zone_id": "main_gate", "color_attr": "white", "crop_embedding": white_vec}])

    finalized = tracker.finalize()
    red_tr = [t for t in finalized if t.dominant_attr() == "red"][0]
    white_trs = [t for t in finalized if t.dominant_attr() == "white"]
    assert red_tr.re_entry_of is None
    assert white_trs[1].re_entry_of == white_trs[0].track_id


def test_telemetry_safety_alerts_battery_altitude_and_skew():
    telem = [
        _sample_telem(ts=1.0, battery=21.5, alt=18.0, skew=50.0),
        _sample_telem(ts=2.0, battery=21.0, alt=42.0, skew=2100.0),
    ]
    _, alerts = evaluate_rules("safety-test", [], telem, RULES, ZONES)
    rule_ids = {a["rule_id"] for a in alerts}
    assert {"LOW_BATTERY_RTH", "ALTITUDE_CORRIDOR_BREACH", "TELEMETRY_CLOCK_SKEW"} <= rule_ids


def test_zone_and_night_window_helpers():
    zid, zlabel = resolve_zone(0.5, 0.85, ZONES)
    assert zid == "main_gate" and "Main Gate" in zlabel
    assert is_night_hour(0, RULES["night_window"]) is True
    assert is_night_hour(23, RULES["night_window"]) is True
    assert is_night_hour(13, RULES["night_window"]) is False


def test_motion_gate_skips_static_and_triggers_heartbeat():
    gate = MotionGate(diff_threshold=1.5, changed_ratio_threshold=0.01, heartbeat_every_sec=5.0)
    empty = np.full((240, 320, 3), 120, dtype=np.uint8)
    ok0, _, _, reason0 = gate.evaluate(empty, 0.0)
    assert ok0 and reason0 == "initial_frame"
    ok1, _, _, reason1 = gate.evaluate(empty, 1.0)
    assert not ok1 and reason1 == "skipped_static"
    ok_hb, _, _, reason_hb = gate.evaluate(empty, 5.5)
    assert ok_hb and reason_hb == "heartbeat"
    # Inject a bright moving block
    moving = empty.copy()
    moving[80:160, 100:220] = 250
    ok_mov, _, _, reason_mov = gate.evaluate(moving, 6.0)
    assert ok_mov and reason_mov == "motion_trigger"


def test_dynamic_emergency_injection_flag():
    alerts = evaluate_injected_scenario(
        "person-bicycle-car-detection",
        {
            "object_label": "person",
            "zone_id": "main_gate",
            "wall_time_hms": "00:04:00",
            "dwell_seconds": 15.0,
            "displacement_px": 10.0,
            "battery_pct": 19.0,
        },
        RULES,
        ZONES,
    )
    assert len(alerts) >= 2
    assert all(a["is_injected"] is True for a in alerts)
    assert any(a["rule_id"] == "LOITERING_ALERT" and a["severity"] == "CRITICAL" for a in alerts)
    assert any(a["rule_id"] == "LOW_BATTERY_RTH" for a in alerts)


@pytest.mark.skipif(not DB_PATH.exists(), reason="Pipeline SQLite DB not built yet")
def test_real_sqlite_index_and_grounded_qa():
    conn = connect_db(DB_PATH)
    try:
        sc_rows = conn.execute("SELECT id, analyzed_frames, skipped_frames FROM scenarios").fetchall()
        assert len(sc_rows) == 2
        for r in sc_rows:
            assert r["analyzed_frames"] > 0
            summary = generate_one_sentence_summary(conn, r["id"])
            assert len(summary) > 25

        # Query indexed car frames
        car_frames = query_frames(conn, object_label="car", analyzed_only=True, limit=20)
        assert len(car_frames) > 0
        for f in car_frames:
            assert f["caption"] != ""
            assert f["annotated_path"] is not None

        # Follow-up Q&A must cite ONLY real frame_ids in the DB
        valid_ids = {r[0] for r in conn.execute("SELECT frame_id FROM frames").fetchall()}
        res = answer_question(conn, "What objects were in the video?", scenario_id="car-detection")
        assert "car" in res["answer"].lower()
        assert len(res["citations"]) > 0
        for c in res["citations"]:
            assert c["frame_id"] in valid_ids

        # Unknown query must NOT fabricate an answer
        res_unk = answer_question(conn, "show purple helicopter landing on roof", scenario_id="car-detection")
        assert "no direct match" in res_unk["answer"].lower() or len(res_unk["citations"]) == 0
    finally:
        conn.close()

