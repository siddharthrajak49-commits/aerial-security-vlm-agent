# Feature Spec: Drone Security Analyst Agent

## Who this is for & why it matters
A property owner running a docked drone doesn't want to scrub through hours of quiet parking-lot footage every morning, and they definitely don't want 40 phone alerts every time a single delivery van pauses near the gate.

This agent turns a docked drone's video stream and telemetry into a quiet, searchable security log that speaks up *only* when something genuinely deserves attention—and remembers what happened across the whole patrol, not just in one frame.

## Core value to the property owner
- **Fewer missed incidents, fewer false alarms:** Combines *what the camera saw* with *where/when the drone was watching* (zone, patrol hour, dwell time, battery/altitude health).
- **One place to check yesterday (or midnight):** Every interesting frame is indexed by timestamp, zone, object class, visual appearance, and natural-language query so an operator can pull evidence in seconds.
- **Actionable alerts instead of raw labels:** Every alert explains *why* it fired, attaches the exact frame evidence, and suggests what the operator should do next.

## Key requirements (v1 prototype)
1. **Synchronized video + telemetry ingestion with cost control**
   - Ingest real video frames alongside synchronized MAVLink-style dock telemetry (GPS, altitude, yaw, gimbal pitch, battery, clock delta).
   - Gate expensive vision/VLM work using a lightweight OpenCV motion trigger plus periodic heartbeat keyframes so empty scenes don't burn GPU or API budget.
2. **Cross-frame memory & telemetry-grounded alerting**
   - Track detected objects across frames (IoU + centroid + CLIP crop appearance similarity) to avoid duplicate logs, measure real dwell time (walk-by vs. loitering), and spot possible vehicle re-entries.
   - Evaluate configurable security and drone-safety rules (night window escalation, restricted zone entry, re-entry threshold, low battery, altitude corridor breach, video–telemetry clock skew) and attach recommended actions.
3. **Searchable frame-by-frame index & grounded Q&A**
   - Persist frames, detections, tracks, telemetry, alerts, and normalized CLIP embeddings in SQLite so they can be queried by time range, object, zone, severity, or free text.
   - Generate a one-sentence video summary and answer follow-up questions strictly from indexed records, citing exact frame IDs and timestamps.

## Explicitly out of scope for v1
- Live RTSP/WebRTC streaming from physical DJI/MAVLink hardware (simulated dock telemetry stands in for flight logs, clearly labeled).
- License-plate OCR or facial recognition (avoided intentionally for scope, resolution, and privacy reasons).
- Multi-user RBAC, push notifications (SMS/PagerDuty), and multi-week cold-tier video archiving (covered in the scaling design).

