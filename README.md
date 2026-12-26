# Aerial Security VLM Agent

An end-to-end computer-vision and telemetry-fusion security analyst for docked drones monitoring a fixed property. Built with **real overhead video footage**, **local vision/VLM models**, **cross-frame object tracking**, **deterministic safety & security rules**, **SQLite hybrid indexing (BM25 + CLIP vectors)**, and a **light-theme FastAPI dashboard**.

---

## Why I Built This
Naive "send every frame to an LLM" security pipelines fail in three real ways on docked drones:
1. **Frame amnesia:** A single-frame captioner can't separate a 2-second walk-by from stationary loitering, and logs the same car 20 times.
2. **Cost explosion:** At 30 fps, one dock produces **2,592,000 frames/day**—running a cloud VLM on every empty asphalt frame costs thousands of dollars per dock per day.
3. **Hallucinated Q&A:** Unchecked prompts invent objects that aren't in the video.

This project solves all three with a two-stage pipeline, cross-frame entity memory, telemetry-grounded rules, and citation-backed retrieval.

---

## Architecture

```mermaid
flowchart LR
    V["Overhead Video (CC BY 4.0 MP4)"] --> S["Sampler (2 fps)"]
    T["Simulated Dock Telemetry (MAVLink-style JSON)"] --> SYNC["Timestamp Sync + Skew Check"]
    S --> SYNC
    SYNC --> GATE["OpenCV Motion Gate + Heartbeat"]
    GATE -- "skip (static)" --> STAT["Skip Telemetry Stats"]
    GATE -- "keyframe" --> DET["Faster R-CNN v2 / SSDLite320"]
    DET --> TRK["Tracker (IoU + Centroid + CLIP Crop ReID)"]
    GATE -- "keyframe" --> VLM["CLIP ViT-B/32 + BLIP-base"]
    TRK --> RULES["Telemetry-Fused Rules Engine"]
    VLM --> RULES
    SYNC --> RULES
    RULES --> DB[("SQLite Index (Frames, Tracks, Alerts, CLIP Vectors)")]
    DB --> QA["Grounded Summary & Hybrid Q&A (BM25 + CLIP)"]
    DB --> UI["Light-Theme Operations Dashboard (FastAPI / Static)"]
```

---

## Real vs. Simulated Data (Full Transparency)
- **Real:** Two CC BY 4.0 overhead parking-lot videos from [Intel IoT DevKit Sample Videos](https://github.com/intel-iot-devkit/sample-videos), `Faster R-CNN ResNet50-FPN v2`, `SSDLite320 MobileNetV3-Large`, `CLIP ViT-B/32`, `BLIP-base`, multi-object tracking, SQLite hybrid indexing, benchmark latencies, and `pytest` checks.
- **Simulated (explicitly labeled):** MAVLink-style dock telemetry (`lat`, `lon`, `altitude_m`, `yaw_deg`, `battery_pct`, `clock_skew_ms`, patrol clock overlay, and fault injection) because public clips do not carry raw flight logs.

---

## Measured Experiments & Real Findings

### 1. Edge Detector (`SSDLite320`) vs. Server Detector (`Faster R-CNN v2`)
Measured on **67 identical overhead frames** (CPU inference, confidence >= 0.45):

| Model | Avg Latency | P95 Latency | Detections | Avg Conf | Key Observation |
|---|---:|---:|---:|---:|---|
| **SSDLite320 MobileNetV3** | **37.4 ms** | 40.6 ms | 3 | 0.698 | 88x faster, but misclassified a white car on F#192 as a `suitcase` |
| **Faster R-CNN ResNet50-FPN v2** | 3276.8 ms | 3401.8 ms | **36** | **0.859** | Reliable overhead recall; too heavy for unfiltered 30 fps edge |

![Detector Comparison](reports/charts/detector_comparison.png)

### 2. Motion Gating & Temporal Tracking Ablation

| Scenario | Sampled | Analyzed | Skip Rate | Raw Boxes -> Tracks | Log Noise Reduction |
|---|---:|---:|---:|---:|---:|
| **Midday Garage & Driveway** (`30.2s`) | 63 | 46 | **27.0%** | `30 -> 7` | **76.7%** |
| **Midnight Gate & Apron** (`53.9s`) | 108 | 84 | **22.2%** | `69 -> 11` | **84.1%** |

In a motion-gate threshold sweep (`1.15 -> 4.00`), stabilized mounts achieved **60.2%–75.0%** frame skipping on the 53.9s clip.

![Gating and Deduplication](reports/charts/gating_dedup.png)

### 3. `CLIP ViT-B/32` vs. `BLIP-base` (130 Keyframes)
- **CLIP** averaged **44.6 ms/frame** vs. **BLIP** at **214.1 ms/frame** (**CLIP is 4.8x faster**).
- **Honest failure cases captured from real runs:**
  - `BLIP-base` captioned an empty overhead parking lot as *"a blackboard with white arrows on it"* and labeled a white Audi SUV (F#228) as *"a police car is parked in a parking lot"*.
  - `CLIP` crop ReID reached `0.969` cosine similarity across distinct light-colored vehicles because asphalt dominates rectangular overhead crops—so repeat-visit alerts are explicitly labeled as *candidates*.
  - Out-of-domain queries like *"purple helicopter landing on roof"* scored `0.2627` vs. real hits (`0.289–0.370`), so the live retrieval floor is calibrated to **`0.28`** to reject hallucinations.

### 4. 24/7 Fleet Cost Scaling Projection
![Fleet Scale Cost Projection](reports/charts/scale_cost.png)

---

## Features & Dashboard Tabs
- **Monitor & Alerts:** Synced video/annotated frame scrubber, telemetry HUD, BLIP captions, CLIP tags, one-sentence summary, actionable alerts with recommended next steps, and deduplicated activity log.
- **Frame Index:** Searchable SQLite index by object/color (dynamic dropdown), zone, time range, keyword, or live CLIP semantic vector search.
- **Tracks & Memory:** Entity cards with dwell time, pixel displacement, zone history, and candidate re-entry cosine similarity.
- **Follow-up Q&A:** Citation-grounded answers backed by SQL aggregations + BM25 + CLIP (rejects unknown queries with zero citations).
- **Experiments & Scale:** Real benchmark tables plus an interactive fleet cost estimator (editable VLM $/image and daily trigger assumptions).
- **Rules, Tests & Inject:** Live editable thresholds, dynamic emergency event injector (`[Simulated Test]` alerts), and live `pytest` runner (**9/9 passed**).

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download CC BY 4.0 sample videos (Intel IoT DevKit)
mkdir -p data/raw
curl -L -o data/raw/person-bicycle-car-detection.mp4 \
  https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4
curl -L -o data/raw/car-detection.mp4 \
  https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4

# 3. Run vision, tracking, telemetry-fusion & SQLite indexing pipeline
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE python3 src/pipeline.py

# 4. Run real head-to-head benchmarks
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE python3 src/experiments.py

# 5. Run automated tests
python3 scripts/run_pytest_export.py

# 6. Generate benchmark PDF report (optional)
python3 scripts/generate_report_pdf.py

# 7. Start live dashboard & FastAPI server
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

*(Note on macOS conda environments: importing PyTorch before OpenCV and pinning `OMP_NUM_THREADS=1` prevents a duplicate `libomp.dylib` OpenMP segfault.)*

---

## Project Structure
```text
├── api/app.py                    # FastAPI server (SQLite single source of truth + lazy CLIP search)
├── configs/
│   ├── rules.json                # Security/safety thresholds & zone polygons
│   └── scenarios.json            # Video sources, CC BY 4.0 attribution & sim telemetry params
├── data/export/                  # Real exported run artifacts (snapshot, experiments, pytest JSON)
├── docs/
│   ├── architecture.md           # Pipeline, schema & 24/7 fleet scaling design
│   └── feature_spec.md           # Product value & key requirements
├── reports/charts/               # Real matplotlib benchmark charts
├── scripts/
│   ├── generate_report_pdf.py    # ReportLab PDF generator reading JSON exports directly
│   └── run_pytest_export.py      # Runs pytest and exports structured results JSON
├── src/                          # Core ML, tracking, motion gate, telemetry, rules, DB & Q&A
├── tests/test_security_agent.py  # 9 automated unit & integration tests
├── web/                          # Clean light-theme dashboard (Live API or Static Snapshot mode)
├── Dockerfile
└── requirements.txt
```

---

## License & Attribution
- Code: **MIT License** ([LICENSE](LICENSE))
- Sample video dataset: [Intel IoT DevKit Sample Videos](https://github.com/intel-iot-devkit/sample-videos), **CC BY 4.0**
