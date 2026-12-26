"""End-to-end Drone Security Analyst pipeline.

Processes real CC BY 4.0 overhead videos with synchronized (explicitly simulated)
MAVLink-style dock telemetry, runs OpenCV motion gating, real object detection,
CLIP embeddings/attributes/ReID, BLIP captions, temporal tracking, rule evaluation,
and persists everything into SQLite plus clean JSON snapshots for the UI and PDF report.
"""

from __future__ import annotations

import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys
import time
from pathlib import Path
from typing import Any

# Import torch (via src.vision) before OpenCV to avoid duplicate libomp crash on macOS.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vision import VisionStack
import cv2
import numpy as np

from src.agent import generate_one_sentence_summary
from src.db import clear_scenario, init_db, vec_to_blob
from src.motion_gate import MotionGate
from src.rules import evaluate_rules
from src.telemetry import generate_telemetry_packet, resolve_zone
from src.tracker import MultiObjectTracker

DB_PATH = ROOT / "data" / "security_index.db"
EXPORT_DIR = ROOT / "data" / "export"
FRAMES_DIR = ROOT / "data" / "frames"
ANNOTATED_DIR = ROOT / "data" / "annotated"

ZONE_COLORS = [
    (56, 189, 248),  # cyan/sky
    (251, 191, 36),  # amber
    (167, 139, 250), # violet
]


def draw_annotated_frame(
    frame_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    zones: list[dict[str, Any]],
    telem: dict[str, Any],
    frame_idx: int,
    gate_reason: str,
) -> np.ndarray:
    """Render clean zone borders, track boxes, and minimal telemetry HUD."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    # Subtle zone boundary lines
    for zi, z in enumerate(zones):
        pts = np.array(
            [[int(p[0] * w), int(p[1] * h)] for p in z["polygon_norm"]],
            dtype=np.int32,
        )
        color = ZONE_COLORS[zi % len(ZONE_COLORS)]
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)
        lx, ly = int(pts[0][0]) + 8, max(20, int(pts[0][1]) + 18)
        cv2.putText(canvas, z["label"].upper(), (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    # Detections
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        lbl = det["label"]
        color = (34, 197, 94) if lbl == "person" else (249, 115, 22) if lbl in {"car", "truck", "bus"} else (234, 179, 8)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        attr = f"{det.get('color_attr')} " if det.get("color_attr") else ""
        tag = f"{det.get('track_id', '')} {attr}{lbl} {det['confidence']:.2f}".strip()
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        ty = max(th + 6, y1 - 4)
        cv2.rectangle(canvas, (x1, ty - th - 5), (x1 + tw + 6, ty + 2), color, -1)
        cv2.putText(canvas, tag, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (10, 12, 16), 1, cv2.LINE_AA)

    # Top-right compact telemetry badge
    hud = f"{telem['wall_time_hms']} | ALT {telem['altitude_m']:.1f}m | BAT {telem['battery_pct']:.0f}% | F{frame_idx}"
    (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    cv2.rectangle(canvas, (w - hw - 16, 6), (w - 6, hh + 16), (12, 16, 23), -1)
    cv2.putText(canvas, hud, (w - hw - 11, hh + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (226, 232, 240), 1, cv2.LINE_AA)

    return canvas


def run_scenario(
    conn,
    vision: VisionStack,
    scenario: dict[str, Any],
    rules: dict[str, Any],
    sample_fps: float = 2.0,
    use_motion_gate: bool = True,
    conf_threshold: float = 0.45,
) -> dict[str, Any]:
    """Process one real video scenario end-to-end and persist to SQLite."""
    sid = scenario["id"]
    video_path = ROOT / scenario["video_path"]
    if not video_path.exists():
        raise FileNotFoundError(f"Video missing: {video_path}")

    zones = rules["zones"].get(sid, [])
    clear_scenario(conn, sid)

    out_raw = FRAMES_DIR / sid
    out_ann = ANNOTATED_DIR / sid
    out_raw.mkdir(parents=True, exist_ok=True)
    out_ann.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 12.0)
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = round(total_video_frames / fps, 2)
    step = max(1, int(round(fps / sample_fps)))

    gate = MotionGate(diff_threshold=1.15, changed_ratio_threshold=0.008, heartbeat_every_sec=10.0)
    tracker = MultiObjectTracker(
        scenario_id=sid,
        max_gap_sec=2.6,
        max_center_dist_px=210.0,
        min_iou=0.08,
        reentry_sim_threshold=rules["vehicle_reentry"]["similarity_threshold"],
        reentry_min_gap_sec=2.0,
        reentry_max_gap_sec=rules["vehicle_reentry"]["max_gap_seconds"],
    )

    t_start = time.perf_counter()
    sampled_frames = 0
    analyzed_frames = 0
    skipped_frames = 0
    telemetry_rows: list[dict[str, Any]] = []
    det_ms_list: list[float] = []
    clip_ms_list: list[float] = []
    blip_ms_list: list[float] = []

    frame_idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if frame_idx % step != 0:
            frame_idx += 1
            continue

        sampled_frames += 1
        ts_sec = frame_idx / fps
        telem = generate_telemetry_packet(scenario, frame_idx, ts_sec, zones)
        telemetry_rows.append(telem)

        conn.execute(
            """INSERT OR REPLACE INTO telemetry (
                scenario_id, frame_idx, timestamp_sec, wall_time_iso, wall_time_hms,
                hour_local, lat, lon, altitude_m, yaw_deg, gimbal_pitch_deg,
                battery_pct, gps_fix, satellites, clock_skew_ms,
                camera_zone_id, camera_zone_label, is_simulated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                sid, frame_idx, telem["timestamp_sec"], telem["wall_time_iso"], telem["wall_time_hms"],
                telem["hour_local"], telem["lat"], telem["lon"], telem["altitude_m"], telem["yaw_deg"],
                telem["gimbal_pitch_deg"], telem["battery_pct"], telem["gps_fix"], telem["satellites"],
                telem["clock_skew_ms"], telem["camera_zone_id"], telem["camera_zone_label"], 1,
            ),
        )

        if use_motion_gate:
            should_analyze, mean_diff, changed_ratio, gate_reason = gate.evaluate(frame_bgr, ts_sec)
        else:
            should_analyze, mean_diff, changed_ratio, gate_reason = True, 0.0, 0.0, "no_gate_baseline"

        raw_rel = f"data/frames/{sid}/frame_{frame_idx:05d}.jpg"
        ann_rel = f"data/annotated/{sid}/frame_{frame_idx:05d}.jpg"

        caption = ""
        scene_tags: list[dict[str, Any]] = []
        det_ms = clip_ms = blip_ms = 0.0
        clip_blob = None
        detections: list[dict[str, Any]] = []

        if should_analyze:
            analyzed_frames += 1
            cv2.imwrite(str(ROOT / raw_rel), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 84])

            detections, det_ms = vision.detect(frame_bgr, conf_threshold=conf_threshold)
            det_ms_list.append(det_ms)

            # Encode full frame with CLIP for semantic search & scene tagging
            from PIL import Image
            pil_rgb = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            frame_vec, clip_ms = vision.encode_image(pil_rgb)
            clip_ms_list.append(clip_ms)
            clip_blob = vec_to_blob(frame_vec)
            scene_tags = vision.classify_scene_tags(frame_vec, top_k=2)

            # Generate BLIP caption on analyzed keyframes
            caption, blip_ms = vision.caption_frame(frame_bgr, max_new_tokens=28)
            blip_ms_list.append(blip_ms)

            # Resolve zones & crop attributes/ReID embeddings
            for det in detections:
                z_id, z_label = resolve_zone(det["cx_norm"], det["cy_norm"], zones)
                det["zone_id"] = z_id
                det["zone_label"] = z_label
                attr, crop_vec = vision.describe_crop(frame_bgr, det["bbox"], det["label"])
                det["color_attr"] = attr
                det["activity_attr"] = "moving" if mean_diff > 2.0 else "present"
                det["crop_embedding"] = crop_vec
        else:
            skipped_frames += 1

        cur = conn.execute(
            """INSERT INTO frames (
                scenario_id, frame_idx, timestamp_sec, wall_time_iso, wall_time_hms,
                motion_score, changed_ratio, was_analyzed, gate_reason,
                caption, scene_tags_json, detector_ms, clip_ms, blip_ms,
                image_path, annotated_path, clip_embedding
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                sid, frame_idx, round(ts_sec, 3), telem["wall_time_iso"], telem["wall_time_hms"],
                mean_diff, changed_ratio, 1 if should_analyze else 0, gate_reason,
                caption, json.dumps(scene_tags), det_ms, clip_ms, blip_ms,
                raw_rel if should_analyze else None,
                ann_rel if should_analyze else None,
                clip_blob,
            ),
        )
        frame_id = int(cur.lastrowid)

        if should_analyze:
            tracker.update(frame_id, frame_idx, ts_sec, telem["wall_time_hms"], ann_rel, detections)
            for det in detections:
                conn.execute(
                    """INSERT INTO detections (
                        scenario_id, frame_id, frame_idx, timestamp_sec, wall_time_hms,
                        track_id, label, raw_label, confidence, bbox_json,
                        zone_id, zone_label, color_attr, activity_attr
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        sid, frame_id, frame_idx, round(ts_sec, 3), telem["wall_time_hms"],
                        det.get("track_id"), det["label"], det["raw_label"], det["confidence"],
                        json.dumps(det["bbox"]), det["zone_id"], det["zone_label"],
                        det.get("color_attr", ""), det.get("activity_attr", ""),
                    ),
                )
            ann_img = draw_annotated_frame(frame_bgr, detections, zones, telem, frame_idx, gate_reason)
            cv2.imwrite(str(ROOT / ann_rel), ann_img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])

        frame_idx += 1

    cap.release()

    # Finalize tracks + cross-track appearance ReID
    track_states = tracker.finalize()
    track_records = [t.to_record(max_stationary_disp_px=rules["loitering"]["max_displacement_px"]) for t in track_states]

    for tr in track_records:
        conn.execute(
            """INSERT INTO tracks (
                track_id, scenario_id, label, dominant_attr,
                first_frame_idx, last_frame_idx, first_seen_sec, last_seen_sec,
                first_wall_time, last_wall_time, dwell_seconds, displacement_px,
                frame_count, avg_confidence, max_confidence,
                zones_json, frame_ids_json, representative_frame_id, representative_image,
                re_entry_of, re_entry_similarity, is_stationary
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                tr["track_id"], sid, tr["label"], tr["dominant_attr"],
                tr["first_frame_idx"], tr["last_frame_idx"], tr["first_seen_sec"], tr["last_seen_sec"],
                tr["first_wall_time"], tr["last_wall_time"], tr["dwell_seconds"], tr["displacement_px"],
                tr["frame_count"], tr["avg_confidence"], tr["max_confidence"],
                json.dumps(tr["zones"]), json.dumps(tr["frame_ids"]),
                tr["representative_frame_id"], tr["representative_image"],
                tr["re_entry_of"], tr["re_entry_similarity"], 1 if tr["is_stationary"] else 0,
            ),
        )

    events, alerts = evaluate_rules(sid, track_records, telemetry_rows, rules, zones)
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
                json.dumps(al["frame_ids"]), 1 if al["is_injected"] else 0,
                json.dumps(al["telemetry_snapshot"]),
            ),
        )

    wall_elapsed_sec = round(time.perf_counter() - t_start, 2)
    meta = {
        "drone_id": scenario["drone_id"],
        "detector_model": vision.detector_name,
        "clip_model": "openai/clip-vit-base-patch32",
        "caption_model": "Salesforce/blip-image-captioning-base",
        "device": str(vision.device),
        "sample_fps": sample_fps,
        "conf_threshold": conf_threshold,
        "use_motion_gate": use_motion_gate,
        "wall_elapsed_sec": wall_elapsed_sec,
        "avg_detector_ms": round(float(np.mean(det_ms_list)), 1) if det_ms_list else 0.0,
        "avg_clip_ms": round(float(np.mean(clip_ms_list)), 1) if clip_ms_list else 0.0,
        "avg_blip_ms": round(float(np.mean(blip_ms_list)), 1) if blip_ms_list else 0.0,
        "skip_rate_pct": round((skipped_frames / max(1, sampled_frames)) * 100.0, 1),
        "simulated_clock_start_iso": scenario["simulated_clock_start_iso"],
        "inject_fault": scenario.get("inject_fault"),
    }

    conn.execute(
        """INSERT INTO scenarios (
            id, title, description, drone_id, video_path, video_source_url, license,
            duration_sec, fps, width, height, total_video_frames,
            sampled_frames, analyzed_frames, skipped_frames,
            summary_sentence, zones_json, metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            sid, scenario["title"], scenario["description"], scenario["drone_id"],
            scenario["video_path"], scenario["video_source_url"],
            "Creative Commons Attribution 4.0 International (CC BY 4.0)",
            duration_sec, round(fps, 2), width, height, total_video_frames,
            sampled_frames, analyzed_frames, skipped_frames,
            "", json.dumps(zones), json.dumps(meta),
        ),
    )
    conn.commit()

    summary = generate_one_sentence_summary(conn, sid)
    conn.execute("UPDATE scenarios SET summary_sentence = ? WHERE id = ?", (summary, sid))
    conn.commit()

    print(
        f"[{sid}] done in {wall_elapsed_sec:.1f}s | sampled={sampled_frames} "
        f"analyzed={analyzed_frames} skipped={skipped_frames} ({meta['skip_rate_pct']}%) | "
        f"tracks={len(track_records)} alerts={len(alerts)}"
    )
    return {
        "scenario_id": sid,
        "summary": summary,
        "meta": meta,
        "sampled": sampled_frames,
        "analyzed": analyzed_frames,
        "skipped": skipped_frames,
        "tracks": len(track_records),
        "alerts": len(alerts),
    }


def export_snapshot(conn, export_dir: Path = EXPORT_DIR) -> dict[str, Any]:
    """Export real SQLite contents (minus binary blobs) for static dashboard + PDF report."""
    export_dir.mkdir(parents=True, exist_ok=True)
    bundle: dict[str, Any] = {"scenarios": []}

    for sc_row in conn.execute("SELECT * FROM scenarios ORDER BY id").fetchall():
        sid = sc_row["id"]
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
            (sid,),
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

        tracks = []
        for t in conn.execute("SELECT * FROM tracks WHERE scenario_id = ? ORDER BY first_seen_sec", (sid,)).fetchall():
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
                    "representative_image": t["representative_image"],
                    "re_entry_of": t["re_entry_of"],
                    "re_entry_similarity": t["re_entry_similarity"],
                    "is_stationary": bool(t["is_stationary"]),
                }
            )

        events = []
        for ev in conn.execute("SELECT * FROM events WHERE scenario_id = ? ORDER BY timestamp_sec", (sid,)).fetchall():
            events.append(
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
            )

        alerts = []
        for al in conn.execute("SELECT * FROM alerts WHERE scenario_id = ? ORDER BY timestamp_sec", (sid,)).fetchall():
            alerts.append(
                {
                    "alert_id": al["alert_id"],
                    "rule_id": al["rule_id"],
                    "severity": al["severity"],
                    "title": al["title"],
                    "explanation": al["explanation"],
                    "recommendation": al["recommendation"],
                    "timestamp_sec": al["timestamp_sec"],
                    "wall_time_hms": al["wall_time_hms"],
                    "zone_id": al["zone_id"],
                    "zone_label": al["zone_label"],
                    "track_id": al["track_id"],
                    "confidence": al["confidence"],
                    "frame_ids": json.loads(al["frame_ids_json"] or "[]"),
                    "is_injected": bool(al["is_injected"]),
                    "telemetry_snapshot": json.loads(al["telemetry_snapshot_json"] or "{}"),
                }
            )

        bundle["scenarios"].append(
            {
                "id": sid,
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
                "summary_sentence": sc_row["summary_sentence"],
                "zones": json.loads(sc_row["zones_json"] or "[]"),
                "metadata": json.loads(sc_row["metadata_json"] or "{}"),
                "frames": frames,
                "tracks": tracks,
                "events": events,
                "alerts": alerts,
            }
        )

    out_path = export_dir / "snapshot.json"
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"Exported real snapshot to {out_path} ({out_path.stat().st_size // 1024} KB)")
    return bundle


def main() -> None:
    scenarios_cfg = json.loads((ROOT / "configs" / "scenarios.json").read_text(encoding="utf-8"))
    rules = json.loads((ROOT / "configs" / "rules.json").read_text(encoding="utf-8"))
    conn = init_db(DB_PATH)
    vision = VisionStack(detector_name="fasterrcnn_v2", load_blip=True, load_clip=True)

    run_summaries = []
    for scenario in scenarios_cfg["scenarios"]:
        res = run_scenario(
            conn,
            vision,
            scenario,
            rules,
            sample_fps=float(scenario.get("default_sample_fps", 2.0)),
            use_motion_gate=True,
            conf_threshold=0.45,
        )
        run_summaries.append(res)

    (EXPORT_DIR / "pipeline_summary.json").parent.mkdir(parents=True, exist_ok=True)
    (EXPORT_DIR / "pipeline_summary.json").write_text(json.dumps(run_summaries, indent=2), encoding="utf-8")
    export_snapshot(conn, EXPORT_DIR)
    conn.close()


if __name__ == "__main__":
    main()
