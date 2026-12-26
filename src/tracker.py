"""Cross-frame multi-object tracker with CLIP crop appearance re-identification.

Solves frame-by-frame amnesia:
1. Matches live detections to active tracks via IoU + normalized centroid distance
   (so overhead moving cars between 2 fps keyframes stay linked cleanly).
2. Tracks real dwell time (`last_seen_sec - first_seen_sec`) and displacement in px
   so walk-by traffic is separated from loitering.
3. Compares finished tracks of the same class using mean CLIP crop cosine similarity
   to flag possible re-entries (e.g., same-looking white vehicle returning later).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def bbox_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def bbox_center(b: list[float]) -> tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


@dataclass
class TrackState:
    track_id: str
    scenario_id: str
    label: str
    first_frame_idx: int
    last_frame_idx: int
    first_seen_sec: float
    last_seen_sec: float
    first_wall_time: str
    last_wall_time: str
    last_bbox: list[float]
    first_center: tuple[float, float]
    last_center: tuple[float, float]
    confidences: list[float] = field(default_factory=list)
    attrs: list[str] = field(default_factory=list)
    zones: list[str] = field(default_factory=list)
    frame_ids: list[int] = field(default_factory=list)
    frame_images: list[tuple[float, int, str]] = field(default_factory=list)
    embeddings: list[np.ndarray] = field(default_factory=list)
    path_points: list[tuple[float, float]] = field(default_factory=list)
    re_entry_of: str | None = None
    re_entry_similarity: float | None = None

    def mean_embedding(self) -> np.ndarray | None:
        if not self.embeddings:
            return None
        mat = np.stack(self.embeddings, axis=0)
        mean = mat.mean(axis=0)
        norm = np.linalg.norm(mean)
        if norm < 1e-8:
            return None
        return (mean / norm).astype(np.float32)

    def net_displacement_px(self) -> float:
        return round(
            math.hypot(
                self.last_center[0] - self.first_center[0],
                self.last_center[1] - self.first_center[1],
            ),
            1,
        )

    def dwell_seconds(self) -> float:
        return round(max(0.0, self.last_seen_sec - self.first_seen_sec), 2)

    def dominant_attr(self) -> str:
        clean = [a for a in self.attrs if a]
        if not clean:
            return ""
        counts: dict[str, int] = {}
        for a in clean:
            counts[a] = counts.get(a, 0) + 1
        return max(counts.items(), key=lambda kv: kv[1])[0]

    def to_record(self, max_stationary_disp_px: float = 140.0) -> dict[str, Any]:
        best_img = None
        best_fid = self.frame_ids[0] if self.frame_ids else None
        if self.frame_images:
            _, best_fid, best_img = max(self.frame_images, key=lambda item: item[0])
        # Deduplicate zone history preserving order
        unique_zones: list[str] = []
        for z in self.zones:
            if z and z not in unique_zones:
                unique_zones.append(z)
        disp = self.net_displacement_px()
        return {
            "track_id": self.track_id,
            "scenario_id": self.scenario_id,
            "label": self.label,
            "dominant_attr": self.dominant_attr(),
            "first_frame_idx": self.first_frame_idx,
            "last_frame_idx": self.last_frame_idx,
            "first_seen_sec": round(self.first_seen_sec, 3),
            "last_seen_sec": round(self.last_seen_sec, 3),
            "first_wall_time": self.first_wall_time,
            "last_wall_time": self.last_wall_time,
            "dwell_seconds": self.dwell_seconds(),
            "displacement_px": disp,
            "frame_count": len(self.frame_ids),
            "avg_confidence": round(sum(self.confidences) / max(1, len(self.confidences)), 3),
            "max_confidence": round(max(self.confidences), 3) if self.confidences else 0.0,
            "zones": unique_zones,
            "frame_ids": list(dict.fromkeys(self.frame_ids)),
            "representative_frame_id": best_fid,
            "representative_image": best_img,
            "re_entry_of": self.re_entry_of,
            "re_entry_similarity": round(self.re_entry_similarity, 4) if self.re_entry_similarity is not None else None,
            "is_stationary": disp <= max_stationary_disp_px and self.dwell_seconds() >= 2.0,
        }


class MultiObjectTracker:
    def __init__(
        self,
        scenario_id: str,
        max_gap_sec: float = 2.6,
        max_center_dist_px: float = 210.0,
        min_iou: float = 0.08,
        reentry_sim_threshold: float = 0.84,
        reentry_min_gap_sec: float = 2.0,
        reentry_max_gap_sec: float = 600.0,
    ) -> None:
        self.scenario_id = scenario_id
        self.max_gap_sec = max_gap_sec
        self.max_center_dist_px = max_center_dist_px
        self.min_iou = min_iou
        self.reentry_sim_threshold = reentry_sim_threshold
        self.reentry_min_gap_sec = reentry_min_gap_sec
        self.reentry_max_gap_sec = reentry_max_gap_sec
        self._counter = 0
        self.tracks: list[TrackState] = []

    def _next_id(self, label: str) -> str:
        self._counter += 1
        prefix = self.scenario_id.split("-")[0][:3].upper()
        return f"{prefix}-{label[:3].upper()}-{self._counter:02d}"

    def update(
        self,
        frame_id: int,
        frame_idx: int,
        timestamp_sec: float,
        wall_time_hms: str,
        image_path: str,
        detections: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Assign track_id to each detection dict in place and return them."""
        active = [t for t in self.tracks if (timestamp_sec - t.last_seen_sec) <= self.max_gap_sec]
        used_tracks: set[str] = set()

        # Sort highest confidence first so strong boxes anchor tracks cleanly
        ordered = sorted(detections, key=lambda d: d["confidence"], reverse=True)
        for det in ordered:
            c_det = bbox_center(det["bbox"])
            best_track: TrackState | None = None
            best_score = -1.0

            for tr in active:
                if tr.track_id in used_tracks or tr.label != det["label"]:
                    continue
                iou = bbox_iou(tr.last_bbox, det["bbox"])
                dist = math.hypot(c_det[0] - tr.last_center[0], c_det[1] - tr.last_center[1])
                if iou < self.min_iou and dist > self.max_center_dist_px:
                    continue
                # Combined geometric + appearance similarity score
                geom_score = iou * 2.0 + max(0.0, 1.0 - dist / self.max_center_dist_px)
                app_bonus = 0.0
                emb = det.get("crop_embedding")
                tr_emb = tr.mean_embedding()
                if emb is not None and tr_emb is not None:
                    app_bonus = 0.45 * max(0.0, float(np.dot(emb, tr_emb)))
                total = geom_score + app_bonus
                if total > best_score:
                    best_score = total
                    best_track = tr

            if best_track is not None:
                used_tracks.add(best_track.track_id)
                best_track.last_frame_idx = frame_idx
                best_track.last_seen_sec = timestamp_sec
                best_track.last_wall_time = wall_time_hms
                best_track.last_bbox = det["bbox"]
                best_track.last_center = c_det
                best_track.confidences.append(det["confidence"])
                best_track.attrs.append(det.get("color_attr") or "")
                best_track.zones.append(det.get("zone_id") or "")
                best_track.frame_ids.append(frame_id)
                best_track.frame_images.append((det["confidence"], frame_id, image_path))
                best_track.path_points.append(c_det)
                if det.get("crop_embedding") is not None:
                    best_track.embeddings.append(det["crop_embedding"])
                det["track_id"] = best_track.track_id
            else:
                tid = self._next_id(det["label"])
                tr = TrackState(
                    track_id=tid,
                    scenario_id=self.scenario_id,
                    label=det["label"],
                    first_frame_idx=frame_idx,
                    last_frame_idx=frame_idx,
                    first_seen_sec=timestamp_sec,
                    last_seen_sec=timestamp_sec,
                    first_wall_time=wall_time_hms,
                    last_wall_time=wall_time_hms,
                    last_bbox=det["bbox"],
                    first_center=c_det,
                    last_center=c_det,
                    confidences=[det["confidence"]],
                    attrs=[det.get("color_attr") or ""],
                    zones=[det.get("zone_id") or ""],
                    frame_ids=[frame_id],
                    frame_images=[(det["confidence"], frame_id, image_path)],
                    embeddings=[det["crop_embedding"]] if det.get("crop_embedding") is not None else [],
                    path_points=[c_det],
                )
                self.tracks.append(tr)
                used_tracks.add(tid)
                det["track_id"] = tid

        return detections

    def finalize(self) -> list[TrackState]:
        """Run cross-track CLIP appearance check to flag likely re-entries."""
        sorted_tracks = sorted(self.tracks, key=lambda t: t.first_seen_sec)
        for i, cur in enumerate(sorted_tracks):
            cur_emb = cur.mean_embedding()
            if cur_emb is None:
                continue
            best_match: TrackState | None = None
            best_sim = -1.0
            for prev in sorted_tracks[:i]:
                if prev.label != cur.label:
                    continue
                gap = cur.first_seen_sec - prev.last_seen_sec
                if gap < self.reentry_min_gap_sec or gap > self.reentry_max_gap_sec:
                    continue
                prev_emb = prev.mean_embedding()
                if prev_emb is None:
                    continue
                sim = float(np.dot(cur_emb, prev_emb))
                # If both tracks have distinct strong color tags (e.g. red vs white), never match
                p_attr = prev.dominant_attr()
                c_attr = cur.dominant_attr()
                if cur.label in {"car", "truck", "bus", "motorcycle"} and p_attr and c_attr and p_attr != c_attr:
                    # allow white<->silver nuance only if visual similarity is very high
                    if not ({p_attr, c_attr} <= {"white", "silver"} and sim >= self.reentry_sim_threshold + 0.04):
                        continue
                if sim > best_sim:
                    best_sim = sim
                    best_match = prev
            if best_match is not None and best_sim >= self.reentry_sim_threshold:
                cur.re_entry_of = best_match.track_id
                cur.re_entry_similarity = best_sim
        return sorted_tracks

