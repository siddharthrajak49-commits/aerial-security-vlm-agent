"""FastAPI backend for the Drone Security Analyst Agent dashboard.

Serves the web UI, real video/frame assets, live SQLite frame index queries,
grounded follow-up Q&A, live rule updates, synthetic emergency-event injection,
real experiment benchmarks, and real pytest test results.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.agent import answer_question, generate_one_sentence_summary
from src.db import connect_db, query_frames
from src.rules import evaluate_injected_scenario, evaluate_rules

DB_PATH = ROOT / "data" / "security_index.db"
EXPORT_DIR = ROOT / "data" / "export"
RULES_PATH = ROOT / "configs" / "rules.json"
WEB_DIR = ROOT / "web"

# Lazy CLIP text encoder cache for real semantic search in Live API mode
_clip_state: dict[str, Any] = {"tried": False, "model": None, "proc": None, "device": "cpu"}


def _encode_clip_text_lazy(text: str):
    """Lazily load CLIP text encoder once for real vector search; fail soft to None."""
    if not _clip_state["tried"]:
        _clip_state["tried"] = True
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            _clip_state["model"] = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
            _clip_state["proc"] = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            _clip_state["device"] = device
        except Exception:
            _clip_state["model"] = None
            _clip_state["proc"] = None

    model = _clip_state["model"]
    proc = _clip_state["proc"]
    if model is None or proc is None:
        return None
    try:
        import numpy as np
        import torch

        inputs = proc(text=[text], return_tensors="pt", padding=True, truncation=True).to(_clip_state["device"])
        with torch.no_grad():
            out = model.get_text_features(**inputs)
            if not isinstance(out, torch.Tensor):
                if getattr(out, "pooler_output", None) is not None:
                    out = out.pooler_output
                elif getattr(out, "text_embeds", None) is not None:
                    out = out.text_embeds
                else:
                    out = out[0]
            out = out / out.norm(dim=-1, keepdim=True)
        return out[0].detach().cpu().numpy().astype(np.float32)
    except Exception:
        return None

app = FastAPI(title="Drone Security Analyst Agent API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_conn():
    if not DB_PATH.exists():
        raise HTTPException(status_code=503, detail="Database not initialized. Run src/pipeline.py first.")
    return connect_db(DB_PATH)


def _load_rules() -> dict[str, Any]:
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))


class AskRequest(BaseModel):
    question: str
    scenario_id: str | None = None


class InjectRequest(BaseModel):
    scenario_id: str
    object_label: str = "person"
    attribute: str = ""
    zone_id: str = "main_gate"
    wall_time_hms: str = "00:01:15"
    timestamp_sec: float = 75.0
    dwell_seconds: float = 9.0
    displacement_px: float = 16.0
    confidence: float = 0.92
    battery_pct: float = 82.0
    altitude_m: float = 18.0
    clock_skew_ms: float = 40.0
    re_entry_of: str | None = None
    re_entry_similarity: float | None = None


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "mode": "live_api",
        "db_exists": DB_PATH.exists(),
        "experiments_exists": (EXPORT_DIR / "experiments.json").exists(),
        "test_report_exists": (EXPORT_DIR / "test_results.json").exists(),
    }


@app.get("/api/scenarios")
def list_scenarios() -> dict[str, Any]:
    conn = _get_conn()
    try:
        rows = conn.execute("SELECT * FROM scenarios ORDER BY id").fetchall()
        items = []
        for sc in rows:
            alert_counts = {
                r["severity"]: r["c"]
                for r in conn.execute(
                    "SELECT severity, COUNT(*) c FROM alerts WHERE scenario_id = ? GROUP BY severity",
                    (sc["id"],),
                ).fetchall()
            }
            track_count = conn.execute("SELECT COUNT(*) FROM tracks WHERE scenario_id = ?", (sc["id"],)).fetchone()[0]
            items.append(
                {
                    "id": sc["id"],
                    "title": sc["title"],
                    "description": sc["description"],
                    "drone_id": sc["drone_id"],
                    "video_path": sc["video_path"],
                    "video_source_url": sc["video_source_url"],
                    "license": sc["license"],
                    "duration_sec": sc["duration_sec"],
                    "fps": sc["fps"],
                    "width": sc["width"],
                    "height": sc["height"],
                    "total_video_frames": sc["total_video_frames"],
                    "sampled_frames": sc["sampled_frames"],
                    "analyzed_frames": sc["analyzed_frames"],
                    "skipped_frames": sc["skipped_frames"],
                    "summary_sentence": sc["summary_sentence"],
                    "zones": json.loads(sc["zones_json"] or "[]"),
                    "metadata": json.loads(sc["metadata_json"] or "{}"),
                    "track_count": track_count,
                    "alert_counts": alert_counts,
                }
            )
        return {"scenarios": items}
    finally:
        conn.close()


@app.get("/api/scenarios/{scenario_id}")
def get_scenario_detail(scenario_id: str) -> dict[str, Any]:
    """Read scenario, frames, tracks, events, and alerts directly from SQLite (single source of truth)."""
    conn = _get_conn()
    try:
        sc_row = conn.execute("SELECT * FROM scenarios WHERE id = ?", (scenario_id,)).fetchone()
        if not sc_row:
            raise HTTPException(status_code=404, detail="Scenario not found")

        frames = []
        for f in conn.execute(
            """SELECT f.frame_id, f.frame_idx, f.timestamp_sec, f.wall_time_hms,
                      f.motion_score, f.changed_ratio, f.was_analyzed, f.gate_reason,
                      f.caption, f.scene_tags_json, f.detector_ms, f.clip_ms, f.blip_ms,
                      f.image_path, f.annotated_path,
                      t.lat, t.lon, t.altitude_m, t.yaw_deg, t.battery_pct, t.clock_skew_ms,
                      t.camera_zone_label
               FROM frames f
               LEFT JOIN telemetry t ON t.scenario_id = f.scenario_id AND t.frame_idx = f.frame_idx
               WHERE f.scenario_id = ?
               ORDER BY f.timestamp_sec ASC""",
            (scenario_id,),
        ).fetchall():
            dets = [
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
                for d in conn.execute(
                    "SELECT * FROM detections WHERE frame_id = ? ORDER BY confidence DESC", (f["frame_id"],)
                ).fetchall()
            ]
            frames.append(
                {
                    "frame_id": f["frame_id"],
                    "frame_idx": f["frame_idx"],
                    "timestamp_sec": f["timestamp_sec"],
                    "wall_time_hms": f["wall_time_hms"],
                    "motion_score": f["motion_score"],
                    "changed_ratio": f["changed_ratio"],
                    "was_analyzed": bool(f["was_analyzed"]),
                    "gate_reason": f["gate_reason"],
                    "caption": f["caption"],
                    "scene_tags": json.loads(f["scene_tags_json"] or "[]"),
                    "detector_ms": f["detector_ms"],
                    "clip_ms": f["clip_ms"],
                    "blip_ms": f["blip_ms"],
                    "image_path": f["image_path"],
                    "annotated_path": f["annotated_path"],
                    "telemetry": {
                        "lat": f["lat"],
                        "lon": f["lon"],
                        "altitude_m": f["altitude_m"],
                        "yaw_deg": f["yaw_deg"],
                        "battery_pct": f["battery_pct"],
                        "clock_skew_ms": f["clock_skew_ms"],
                        "camera_zone_label": f["camera_zone_label"],
                    },
                    "detections": dets,
                }
            )

        tracks = [
            {
                "track_id": t["track_id"],
                "label": t["label"],
                "dominant_attr": t["dominant_attr"],
                "first_seen_sec": t["first_seen_sec"],
                "last_seen_sec": t["last_seen_sec"],
                "first_wall_time": t["first_wall_time"],
                "last_wall_time": t["last_wall_time"],
                "dwell_seconds": t["dwell_seconds"],
                "displacement_px": t["displacement_px"],
                "frame_count": t["frame_count"],
                "avg_confidence": t["avg_confidence"],
                "max_confidence": t["max_confidence"],
                "zones": json.loads(t["zones_json"] or "[]"),
                "frame_ids": json.loads(t["frame_ids_json"] or "[]"),
                "representative_frame_id": t["representative_frame_id"],
                "representative_image": t["representative_image"],
                "re_entry_of": t["re_entry_of"],
                "re_entry_similarity": t["re_entry_similarity"],
                "is_stationary": bool(t["is_stationary"]),
            }
            for t in conn.execute("SELECT * FROM tracks WHERE scenario_id = ? ORDER BY first_seen_sec ASC", (scenario_id,)).fetchall()
        ]

        events = [
            {
                "event_id": ev["event_id"],
                "timestamp_sec": ev["timestamp_sec"],
                "wall_time_hms": ev["wall_time_hms"],
                "event_type": ev["event_type"],
                "severity": ev["severity"],
                "zone_id": ev["zone_id"],
                "zone_label": ev["zone_label"],
                "track_id": ev["track_id"],
                "summary": ev["summary"],
                "frame_id": ev["frame_id"],
                "evidence_frames": json.loads(ev["evidence_frames_json"] or "[]"),
            }
            for ev in conn.execute("SELECT * FROM events WHERE scenario_id = ? ORDER BY timestamp_sec ASC", (scenario_id,)).fetchall()
        ]

        alerts = [
            {
                "alert_id": a["alert_id"],
                "rule_id": a["rule_id"],
                "severity": a["severity"],
                "title": a["title"],
                "explanation": a["explanation"],
                "recommendation": a["recommendation"],
                "timestamp_sec": a["timestamp_sec"],
                "wall_time_hms": a["wall_time_hms"],
                "zone_id": a["zone_id"],
                "zone_label": a["zone_label"],
                "track_id": a["track_id"],
                "confidence": a["confidence"],
                "frame_ids": json.loads(a["frame_ids_json"] or "[]"),
                "is_injected": bool(a["is_injected"]),
                "telemetry_snapshot": json.loads(a["telemetry_snapshot_json"] or "{}"),
            }
            for a in conn.execute("SELECT * FROM alerts WHERE scenario_id = ? ORDER BY timestamp_sec ASC", (scenario_id,)).fetchall()
        ]

        return {
            "id": sc_row["id"],
            "title": sc_row["title"],
            "description": sc_row["description"],
            "drone_id": sc_row["drone_id"],
            "video_path": sc_row["video_path"],
            "video_source_url": sc_row["video_source_url"],
            "license": sc_row["license"],
            "duration_sec": sc_row["duration_sec"],
            "fps": sc_row["fps"],
            "width": sc_row["width"],
            "height": sc_row["height"],
            "total_video_frames": sc_row["total_video_frames"],
            "sampled_frames": sc_row["sampled_frames"],
            "analyzed_frames": sc_row["analyzed_frames"],
            "skipped_frames": sc_row["skipped_frames"],
            "summary_sentence": generate_one_sentence_summary(conn, scenario_id),
            "zones": json.loads(sc_row["zones_json"] or "[]"),
            "metadata": json.loads(sc_row["metadata_json"] or "{}"),
            "frames": frames,
            "tracks": tracks,
            "events": events,
            "alerts": alerts,
        }
    finally:
        conn.close()


@app.get("/api/frames")
def search_frames(
    scenario_id: str | None = None,
    object_label: str | None = Query(None, alias="object"),
    zone_id: str | None = Query(None, alias="zone"),
    time_start: float | None = None,
    time_end: float | None = None,
    q: str | None = None,
    semantic: bool = False,
    analyzed_only: bool = True,
    limit: int = 48,
) -> dict[str, Any]:
    conn = _get_conn()
    try:
        q_emb = _encode_clip_text_lazy(q) if (semantic and q) else None
        items = query_frames(
            conn,
            scenario_id=scenario_id,
            object_label=object_label,
            zone_id=zone_id,
            time_start_sec=time_start,
            time_end_sec=time_end,
            analyzed_only=analyzed_only,
            text_query=q,
            text_embedding=q_emb,
            limit=limit,
        )
        return {"count": len(items), "mode": "clip_semantic" if q_emb is not None else "keyword_filter", "frames": items}
    finally:
        conn.close()


@app.post("/api/ask")
def ask_agent(req: AskRequest) -> dict[str, Any]:
    conn = _get_conn()
    try:
        enc = _encode_clip_text_lazy if os.environ.get("ENABLE_LIVE_CLIP", "1") == "1" else None
        return answer_question(conn, req.question, scenario_id=req.scenario_id, text_encoder=enc)
    finally:
        conn.close()


@app.get("/api/rules")
def get_rules() -> dict[str, Any]:
    return _load_rules()


@app.post("/api/rules")
def update_rules_and_reevaluate(new_rules: dict[str, Any]) -> dict[str, Any]:
    """Persist edited rule thresholds and re-run deterministic rules over real DB tracks."""
    required = {"night_window", "loitering", "restricted_zone_entry", "vehicle_reentry", "vehicle_log", "telemetry_safety", "zones"}
    missing = required - set(new_rules.keys())
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing rule sections: {sorted(missing)}")

    RULES_PATH.write_text(json.dumps(new_rules, indent=2), encoding="utf-8")

    conn = _get_conn()
    total_alerts = 0
    try:
        for sc in conn.execute("SELECT id, drone_id, zones_json FROM scenarios").fetchall():
            sid = sc["id"]
            zones = new_rules["zones"].get(sid, json.loads(sc["zones_json"] or "[]"))
            tracks = []
            for t in conn.execute("SELECT * FROM tracks WHERE scenario_id = ?", (sid,)).fetchall():
                tracks.append(
                    {
                        "track_id": t["track_id"],
                        "label": t["label"],
                        "dominant_attr": t["dominant_attr"],
                        "first_seen_sec": t["first_seen_sec"],
                        "last_seen_sec": t["last_seen_sec"],
                        "first_wall_time": t["first_wall_time"],
                        "last_wall_time": t["last_wall_time"],
                        "dwell_seconds": t["dwell_seconds"],
                        "displacement_px": t["displacement_px"],
                        "frame_count": t["frame_count"],
                        "avg_confidence": t["avg_confidence"],
                        "max_confidence": t["max_confidence"],
                        "zones": json.loads(t["zones_json"] or "[]"),
                        "frame_ids": json.loads(t["frame_ids_json"] or "[]"),
                        "representative_frame_id": t["representative_frame_id"],
                        "re_entry_of": t["re_entry_of"],
                        "re_entry_similarity": t["re_entry_similarity"],
                    }
                )
            telem_rows = [
                {**dict(r), "drone_id": sc["drone_id"]}
                for r in conn.execute("SELECT * FROM telemetry WHERE scenario_id = ?", (sid,)).fetchall()
            ]
            events, alerts = evaluate_rules(sid, tracks, telem_rows, new_rules, zones)
            conn.execute("DELETE FROM alerts WHERE scenario_id = ? AND is_injected = 0", (sid,))
            conn.execute("DELETE FROM events WHERE scenario_id = ?", (sid,))
            for ev in events:
                conn.execute(
                    """INSERT INTO events (
                        scenario_id, timestamp_sec, wall_time_hms, event_type, severity,
                        zone_id, zone_label, track_id, summary, frame_id, evidence_frames_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        ev["scenario_id"], ev["timestamp_sec"], ev["wall_time_hms"], ev["event_type"],
                        ev["severity"], ev["zone_id"], ev["zone_label"], ev["track_id"],
                        ev["summary"], ev["frame_id"], json.dumps(ev["evidence_frames"]),
                    ),
                )
            for al in alerts:
                conn.execute(
                    """INSERT INTO alerts (
                        scenario_id, rule_id, severity, title, explanation, recommendation,
                        timestamp_sec, wall_time_hms, zone_id, zone_label, track_id,
                        confidence, frame_ids_json, is_injected, telemetry_snapshot_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        al["scenario_id"], al["rule_id"], al["severity"], al["title"],
                        al["explanation"], al["recommendation"], al["timestamp_sec"], al["wall_time_hms"],
                        al["zone_id"], al["zone_label"], al["track_id"], al["confidence"],
                        json.dumps(al["frame_ids"]), 0, json.dumps(al["telemetry_snapshot"]),
                    ),
                )
            summary = generate_one_sentence_summary(conn, sid)
            conn.execute("UPDATE scenarios SET summary_sentence = ? WHERE id = ?", (summary, sid))
            total_alerts += len(alerts)
        conn.commit()
        return {"status": "updated", "total_alerts": total_alerts}
    finally:
        conn.close()


@app.post("/api/inject")
def inject_event(req: InjectRequest) -> dict[str, Any]:
    rules = _load_rules()
    zones = rules["zones"].get(req.scenario_id, [])
    alerts = evaluate_injected_scenario(req.scenario_id, req.model_dump(), rules, zones)
    conn = _get_conn()
    try:
        for al in alerts:
            conn.execute(
                """INSERT INTO alerts (
                    scenario_id, rule_id, severity, title, explanation, recommendation,
                    timestamp_sec, wall_time_hms, zone_id, zone_label, track_id,
                    confidence, frame_ids_json, is_injected, telemetry_snapshot_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    al["scenario_id"], al["rule_id"], al["severity"], al["title"],
                    al["explanation"], al["recommendation"], al["timestamp_sec"], al["wall_time_hms"],
                    al["zone_id"], al["zone_label"], al["track_id"], al["confidence"],
                    json.dumps(al["frame_ids"]), 1, json.dumps(al["telemetry_snapshot"]),
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return {"injected_alerts": alerts, "count": len(alerts)}


@app.delete("/api/inject/{scenario_id}")
def clear_injected_alerts(scenario_id: str) -> dict[str, Any]:
    conn = _get_conn()
    try:
        cur = conn.execute("DELETE FROM alerts WHERE scenario_id = ? AND is_injected = 1", (scenario_id,))
        conn.commit()
        return {"deleted": cur.rowcount}
    finally:
        conn.close()


@app.get("/api/experiments")
def get_experiments() -> dict[str, Any]:
    p = EXPORT_DIR / "experiments.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="experiments.json not found. Run src/experiments.py.")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/tests")
def get_tests() -> dict[str, Any]:
    p = EXPORT_DIR / "test_results.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="test_results.json not found. Run pytest suite.")
    return json.loads(p.read_text(encoding="utf-8"))


@app.post("/api/tests/run")
def run_tests_live() -> dict[str, Any]:
    """Run pytest live, rewrite test_results.json, and return the parsed payload."""
    import re
    import time

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "--tb=short", "tests/test_security_agent.py"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    duration = round(time.perf_counter() - t0, 2)
    tests = []
    for line in proc.stdout.splitlines():
        m = re.match(r"^(tests/[^\s]+::\S+)\s+(PASSED|FAILED|ERROR|SKIPPED)", line.strip())
        if m:
            tests.append({"name": m.group(1), "status": m.group(2)})
    payload = {
        "total": len(tests),
        "passed": sum(1 for t in tests if t["status"] == "PASSED"),
        "failed": sum(1 for t in tests if t["status"] in {"FAILED", "ERROR"}),
        "skipped": sum(1 for t in tests if t["status"] == "SKIPPED"),
        "duration_sec": duration,
        "returncode": proc.returncode,
        "tests": tests,
        "raw_output": proc.stdout[-4000:],
    }
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    (EXPORT_DIR / "test_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


# Static file mounts for video, frames, annotated overlays, reports, and UI
if (ROOT / "data").exists():
    app.mount("/data", StaticFiles(directory=str(ROOT / "data")), name="data")
if (ROOT / "reports").exists():
    app.mount("/reports", StaticFiles(directory=str(ROOT / "reports")), name="reports")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(WEB_DIR / "index.html"))


app.mount("/", StaticFiles(directory=str(WEB_DIR)), name="web")

