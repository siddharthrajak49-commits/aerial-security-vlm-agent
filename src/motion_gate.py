"""Lightweight OpenCV motion gate for skipping empty overhead frames.

Why this exists: on a docked drone, most minutes are empty asphalt.
Running Faster R-CNN / CLIP / BLIP on every frame burns latency and cost.
This gate computes:
1. Mean absolute grayscale difference against the previous sampled frame.
2. Fraction of pixels whose difference exceeds a noise threshold.
3. Periodic heartbeat keyframes so silent drift/lighting changes never go unseen.
"""

from __future__ import annotations

import cv2
import numpy as np


class MotionGate:
    def __init__(
        self,
        diff_threshold: float = 1.15,
        changed_ratio_threshold: float = 0.008,
        pixel_delta_threshold: int = 18,
        heartbeat_every_sec: float = 10.0,
        resize_wh: tuple[int, int] = (256, 144),
    ) -> None:
        self.diff_threshold = diff_threshold
        self.changed_ratio_threshold = changed_ratio_threshold
        self.pixel_delta_threshold = pixel_delta_threshold
        self.heartbeat_every_sec = heartbeat_every_sec
        self.resize_wh = resize_wh
        self._prev_gray: np.ndarray | None = None
        self._last_heartbeat_sec: float = -1e9
        self._bg_gray: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None
        self._bg_gray = None
        self._last_heartbeat_sec = -1e9

    def evaluate(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: float,
    ) -> tuple[bool, float, float, str]:
        """Return (should_analyze, mean_diff, changed_ratio, reason)."""
        small = cv2.resize(frame_bgr, self.resize_wh, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if self._prev_gray is None:
            self._prev_gray = gray
            self._bg_gray = gray.astype(np.float32)
            self._last_heartbeat_sec = timestamp_sec
            return True, 0.0, 0.0, "initial_frame"

        abs_diff = cv2.absdiff(gray, self._prev_gray)
        bg_u8 = np.clip(self._bg_gray, 0, 255).astype(np.uint8)
        bg_diff = cv2.absdiff(gray, bg_u8)

        # Combine frame-to-frame motion with deviation from slow background model
        # so a parked/slow-moving object stays visible after initial arrival.
        combined = np.maximum(abs_diff, bg_diff)
        mean_diff = float(np.mean(abs_diff))
        bg_mean_diff = float(np.mean(bg_diff))
        changed_ratio = float(np.mean(combined > self.pixel_delta_threshold))

        self._prev_gray = gray
        # Very slow EMA update so static objects take time to fade into background
        if changed_ratio < self.changed_ratio_threshold * 0.6:
            cv2.accumulateWeighted(gray.astype(np.float32), self._bg_gray, 0.05)

        if mean_diff >= self.diff_threshold or changed_ratio >= self.changed_ratio_threshold:
            return True, round(max(mean_diff, bg_mean_diff), 3), round(changed_ratio, 4), "motion_trigger"

        if (timestamp_sec - self._last_heartbeat_sec) >= self.heartbeat_every_sec:
            self._last_heartbeat_sec = timestamp_sec
            return True, round(max(mean_diff, bg_mean_diff), 3), round(changed_ratio, 4), "heartbeat"

        return False, round(max(mean_diff, bg_mean_diff), 3), round(changed_ratio, 4), "skipped_static"

