"""SQLite frame-by-frame index with hybrid metadata + vector retrieval."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scenarios (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT,
    drone_id TEXT,
    video_path TEXT,
    video_source_url TEXT,
    license TEXT,
    duration_sec REAL,
    fps REAL,
    width INTEGER,
    height INTEGER,
    total_video_frames INTEGER,
    sampled_frames INTEGER,
    analyzed_frames INTEGER,
    skipped_frames INTEGER,
    summary_sentence TEXT,
    zones_json TEXT,
    metadata_json TEXT
);

CREATE TABLE IF NOT EXISTS frames (
    frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    wall_time_iso TEXT,
    wall_time_hms TEXT,
    motion_score REAL DEFAULT 0.0,
    changed_ratio REAL DEFAULT 0.0,
    was_analyzed INTEGER DEFAULT 0,
    gate_reason TEXT,
    caption TEXT DEFAULT '',
    scene_tags_json TEXT DEFAULT '[]',
    detector_ms REAL DEFAULT 0.0,
    clip_ms REAL DEFAULT 0.0,
    blip_ms REAL DEFAULT 0.0,
    image_path TEXT,
    annotated_path TEXT,
    clip_embedding BLOB,
    UNIQUE(scenario_id, frame_idx)
);

CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    wall_time_iso TEXT,
    wall_time_hms TEXT,
    hour_local INTEGER,
    lat REAL,
    lon REAL,
    altitude_m REAL,
    yaw_deg REAL,
    gimbal_pitch_deg REAL,
    battery_pct REAL,
    gps_fix TEXT,
    satellites INTEGER,
    clock_skew_ms REAL,
    camera_zone_id TEXT,
    camera_zone_label TEXT,
    is_simulated INTEGER DEFAULT 1,
    UNIQUE(scenario_id, frame_idx)
);

CREATE TABLE IF NOT EXISTS detections (
    detection_id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    frame_id INTEGER NOT NULL,
    frame_idx INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    wall_time_hms TEXT,
    track_id TEXT,
    label TEXT NOT NULL,
    raw_label TEXT,
    confidence REAL NOT NULL,
    bbox_json TEXT NOT NULL,
    zone_id TEXT,
    zone_label TEXT,
    color_attr TEXT,
    activity_attr TEXT
);

CREATE TABLE IF NOT EXISTS tracks (
    track_id TEXT PRIMARY KEY,
    scenario_id TEXT NOT NULL,
    label TEXT NOT NULL,
    dominant_attr TEXT,
    first_frame_idx INTEGER,
    last_frame_idx INTEGER,
    first_seen_sec REAL,
    last_seen_sec REAL,
    first_wall_time TEXT,
    last_wall_time TEXT,
    dwell_seconds REAL,
    displacement_px REAL,
    frame_count INTEGER,
    avg_confidence REAL,
    max_confidence REAL,
    zones_json TEXT,
    frame_ids_json TEXT,
    representative_frame_id INTEGER,
    representative_image TEXT,
    re_entry_of TEXT,
    re_entry_similarity REAL,
    is_stationary INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    timestamp_sec REAL NOT NULL,
    wall_time_hms TEXT,
    event_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    zone_id TEXT,
    zone_label TEXT,
    track_id TEXT,
    summary TEXT NOT NULL,
    frame_id INTEGER,
    evidence_frames_json TEXT
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    title TEXT NOT NULL,
    explanation TEXT NOT NULL,
    recommendation TEXT NOT NULL,
    timestamp_sec REAL NOT NULL,
    wall_time_hms TEXT,
    zone_id TEXT,
    zone_label TEXT,
    track_id TEXT,
    confidence REAL,
    frame_ids_json TEXT,
    is_injected INTEGER DEFAULT 0,
    telemetry_snapshot_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_frames_scenario_ts ON frames(scenario_id, timestamp_sec);
CREATE INDEX IF NOT EXISTS idx_det_scenario_label ON detections(scenario_id, label);
CREATE INDEX IF NOT EXISTS idx_det_scenario_zone ON detections(scenario_id, zone_id);
CREATE INDEX IF NOT EXISTS idx_alerts_scenario_sev ON alerts(scenario_id, severity);
"""


def connect_db(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(db_path: str | Path) -> sqlite3.Connection:
    conn = connect_db(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def clear_scenario(conn: sqlite3.Connection, scenario_id: str) -> None:
    for table in ("alerts", "events", "tracks", "detections", "telemetry", "frames", "scenarios"):
        conn.execute(f"DELETE FROM {table} WHERE {'id' if table == 'scenarios' else 'scenario_id'} = ?", (scenario_id,))
    conn.commit()


def vec_to_blob(vec: np.ndarray | None) -> bytes | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    return arr.tobytes()


def blob_to_vec(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32)


def query_frames(
    conn: sqlite3.Connection,
    scenario_id: str | None = None,
    object_label: str | None = None,
    zone_id: str | None = None,
    time_start_sec: float | None = None,
    time_end_sec: float | None = None,
    analyzed_only: bool = False,
    text_query: str | None = None,
    text_embedding: np.ndarray | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Query the frame-by-frame index by time, object, zone, keyword, or CLIP vector."""
    sql = """
        SELECT DISTINCT f.frame_id, f.scenario_id, f.frame_idx, f.timestamp_sec,
               f.wall_time_hms, f.wall_time_iso, f.motion_score, f.changed_ratio,
               f.was_analyzed, f.gate_reason, f.caption, f.scene_tags_json,
               f.detector_ms, f.clip_ms, f.blip_ms,
               f.image_path, f.annotated_path, f.clip_embedding,
               t.altitude_m, t.battery_pct, t.lat, t.lon, t.clock_skew_ms,
               t.camera_zone_label
        FROM frames f
        LEFT JOIN telemetry t ON t.scenario_id = f.scenario_id AND t.frame_idx = f.frame_idx
        LEFT JOIN detections d ON d.frame_id = f.frame_id
        WHERE 1=1
    """
    params: list[Any] = []
    if scenario_id:
        sql += " AND f.scenario_id = ?"
        params.append(scenario_id)
    if analyzed_only:
        sql += " AND f.was_analyzed = 1"
    if time_start_sec is not None:
        sql += " AND f.timestamp_sec >= ?"
        params.append(time_start_sec)
    if time_end_sec is not None:
        sql += " AND f.timestamp_sec <= ?"
        params.append(time_end_sec)
    if object_label:
        sql += " AND (LOWER(d.label) LIKE ? OR LOWER(d.color_attr) LIKE ? OR LOWER(f.caption) LIKE ?)"
        pat = f"%{object_label.lower()}%"
        params.extend([pat, pat, pat])
    if zone_id:
        sql += " AND d.zone_id = ?"
        params.append(zone_id)

    sql += " ORDER BY f.scenario_id, f.timestamp_sec ASC"
    rows = conn.execute(sql, params).fetchall()

    results: list[dict[str, Any]] = []
    q_norm = None
    if text_embedding is not None:
        emb = np.asarray(text_embedding, dtype=np.float32)
        nrm = np.linalg.norm(emb) + 1e-12
        q_norm = emb / nrm

    tokens = [tok.strip().lower() for tok in (text_query or "").split() if len(tok.strip()) >= 2]

    for row in rows:
        dets = conn.execute(
            """SELECT label, raw_label, confidence, track_id, zone_id, zone_label,
                      color_attr, activity_attr, bbox_json
               FROM detections WHERE frame_id = ? ORDER BY confidence DESC""",
            (row["frame_id"],),
        ).fetchall()
        det_list = [
            {
                "label": d["label"],
                "raw_label": d["raw_label"],
                "confidence": round(float(d["confidence"]), 3),
                "track_id": d["track_id"],
                "zone_id": d["zone_id"],
                "zone_label": d["zone_label"],
                "color_attr": d["color_attr"],
                "activity_attr": d["activity_attr"],
                "bbox": json.loads(d["bbox_json"]),
            }
            for d in dets
        ]

        vec_sim = None
        if q_norm is not None and row["clip_embedding"]:
            f_vec = blob_to_vec(row["clip_embedding"])
            if f_vec is not None and f_vec.shape == q_norm.shape:
                vec_sim = float(np.dot(f_vec / (np.linalg.norm(f_vec) + 1e-12), q_norm))

        kw_score = 0.0
        if tokens:
            hay = " ".join(
                [
                    row["caption"] or "",
                    row["scene_tags_json"] or "",
                    " ".join(f"{d['color_attr'] or ''} {d['label']} {d['zone_label'] or ''} {d['activity_attr'] or ''}" for d in det_list),
                ]
            ).lower()
            hits = sum(1 for tok in tokens if tok in hay)
            kw_score = hits / len(tokens)

        item = {
            "frame_id": row["frame_id"],
            "scenario_id": row["scenario_id"],
            "frame_idx": row["frame_idx"],
            "timestamp_sec": row["timestamp_sec"],
            "wall_time_hms": row["wall_time_hms"],
            "wall_time_iso": row["wall_time_iso"],
            "motion_score": row["motion_score"],
            "changed_ratio": row["changed_ratio"],
            "was_analyzed": bool(row["was_analyzed"]),
            "gate_reason": row["gate_reason"],
            "caption": row["caption"],
            "scene_tags": json.loads(row["scene_tags_json"] or "[]"),
            "detector_ms": row["detector_ms"],
            "clip_ms": row["clip_ms"],
            "blip_ms": row["blip_ms"],
            "image_path": row["image_path"],
            "annotated_path": row["annotated_path"],
            "telemetry": {
                "altitude_m": row["altitude_m"],
                "battery_pct": row["battery_pct"],
                "lat": row["lat"],
                "lon": row["lon"],
                "clock_skew_ms": row["clock_skew_ms"],
                "camera_zone_label": row["camera_zone_label"],
            },
            "detections": det_list,
            "similarity": round(vec_sim, 4) if vec_sim is not None else None,
            "keyword_score": round(kw_score, 3) if tokens else None,
        }
        results.append(item)

    if q_norm is not None:
        # Calibrated floor: real in-domain hits scored 0.289-0.370; absent queries scored <= 0.263
        min_clip_sim = 0.28
        filtered = [
            x
            for x in results
            if ((x["similarity"] is not None and x["similarity"] >= min_clip_sim) or (x["keyword_score"] or 0.0) > 0)
        ]
        results = sorted(
            filtered,
            key=lambda x: ((x["similarity"] if x["similarity"] is not None else -1.0) + 0.08 * (x["keyword_score"] or 0.0)),
            reverse=True,
        )
    elif tokens:
        matched = [x for x in results if (x["keyword_score"] or 0.0) > 0]
        if matched:
            results = sorted(matched, key=lambda x: x["keyword_score"] or 0.0, reverse=True)
        else:
            return []

    return results[:limit]

