# Architecture: Drone Security Analyst Agent

## Design principles
1. **Cheap filters first, heavy models second.** On a real docked drone, 30 fps is 2.59 million frames/day per camera. Running a VLM on every empty asphalt frame wastes money and hides real incidents in noise.
2. **Keep telemetry honest and wired into decisions.** Telemetry isn't a decorative sidebar—it resolves the active zone, sets the day/night rule policy, checks clock skew between video and flight logs, and raises hardware safety alerts.
3. **Track entities before alerting.** Rules run on *tracks* (duration, displacement, re-entry), not raw per-frame bounding boxes.
4. **Never hallucinate answers.** Both the one-sentence summary and follow-up Q&A are grounded directly in SQLite queries and CLIP similarity retrieval with clickable frame citations.

## Data pipeline (prototype)

```mermaid
flowchart LR
    V["Real Video Stream (CC BY 4.0 MP4)"] --> S["Sampler (2 fps)"]
    T["Simulated Dock Telemetry (MAVLink-style JSON)"] --> SYNC["Timestamp Sync + Skew Check"]
    S --> SYNC
    SYNC --> GATE["OpenCV Motion Gate + Heartbeat"]
    GATE -- "skip (empty)" --> STORE_SKIP["Heartbeat / Skipped Stats"]
    GATE -- "keyframe" --> DET["Object Detector (Faster R-CNN v2 / SSDLite)"]
    DET --> TRK["Tracker (IoU + Centroid + CLIP Crop ReID)"]
    GATE -- "keyframe" --> VLM["CLIP ViT-B/32 (Embedding + Attributes) & BLIP (Caption)"]
    TRK --> RULES["Telemetry-Fused Rules Engine"]
    VLM --> RULES
    SYNC --> RULES
    RULES --> DB[("SQLite Index (Frames, Detections, Tracks, Alerts, Telemetry, CLIP Vectors)")]
    VLM --> DB
    DB --> QA["Grounded Summary & Hybrid Q&A (BM25 + CLIP + SQL)"]
    DB --> UI["Operations Dashboard (FastAPI / Static Export)"]
    QA --> UI
```

## Storage schema (SQLite)
- `scenarios` — source video metadata, license attribution, simulated dock clock parameters.
- `frames` — `frame_id`, `scenario_id`, `frame_idx`, `timestamp_sec`, `wall_time_iso`, `motion_score`, `was_analyzed`, `gate_reason`, `caption`, `image_path`, `annotated_path`, `clip_embedding` (float32 BLOB).
- `telemetry` — synchronized drone coordinates, altitude, yaw, gimbal pitch, battery %, GPS fix, clock skew (ms), resolved `zone_id`.
- `detections` — raw detector boxes, COCO class, confidence, assigned `track_id`, `zone_id`, crop color/attribute guess (from CLIP).
- `tracks` — entity-level memory: `track_id`, `label`, `first_seen_sec`, `last_seen_sec`, `dwell_seconds`, `displacement_px`, `frame_count`, `zone_history`, `re_entry_of`, `re_entry_similarity`, `dominant_attr`.
- `alerts` — rule ID, severity, title, human explanation, recommended action, `track_id`, supporting `frame_ids`, timestamp, confidence.
- `events` — deduplicated activity log (e.g. one row per unique vehicle visit, not one row per frame).

## Scaling path (1 dock -> 500 docks, 24/7)
At 30 fps, a single dock produces:
- `30 * 86,400 = 2,592,000 frames/day` (at 1080p, ~100–300 GB/day raw H.264/265 depending on bitrate).

Why naive frame-by-frame VLM analysis collapses:
- Sending 2.59M frames/day to a cloud VLM at \$0.001–\$0.003/image = **\$2,592–\$7,776 per dock per day**. Unusable.

Production architecture that actually fits the math:
1. **Edge sampling & gating on the dock:** Pull RTSP sub-stream at 2–5 fps, run frame-diff / optical-flow motion gating + cheap edge detector (ONNX/TensorRT YOLO/SSDLite). Empty hours drop **60–90%** of frames before leaving the site (exact measured skip rate for our clips is reported in the PDF & dashboard).
2. **Tiered inference:** Trigger cloud/server VLM captioning and heavy ReID **only on track start, periodic track updates (e.g. every 5–10s), or rule-candidate events**. Typical load falls from 2.59M calls/day to **~500–5,000 calls/day per dock** (99.8%+ reduction).
3. **Decoupled ingestion & storage:**
   - Video clips -> S3-compatible object storage (hot 7 days, cold archive 30–90 days, incident clips pinned).
   - Telemetry -> TimescaleDB / InfluxDB (1–5 Hz time-series with retention rollups).
   - Frame/track events -> Kafka / NATS partitioned by `dock_id` (idempotent keys: `(dock_id, mission_id, frame_idx)`).
   - Search index -> Postgres + `pgvector` (CLIP embeddings) + full-text index (GIN/BM25).
4. **Failure handling:** Local ring buffer at the dock for network drops (replay with original timestamps once back online), explicit `clock_skew_ms` alerts when NTP drifts, dead-letter queue for malformed telemetry packets, and circuit-breaker fallback to deterministic detector-only rules if the VLM endpoint slows down.

