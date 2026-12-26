"""Real vision inference wrappers:
- Object detectors: TorchVision Faster R-CNN ResNet50-FPN v2 (accurate) and
  SSDLite320 MobileNetV3-Large (lightweight edge baseline).
- Visual embeddings + zero-shot attributes: openai/clip-vit-base-patch32
- Frame captioning: Salesforce/blip-image-captioning-base

Every score, bbox, embedding, and caption comes strictly from model inference.
"""

from __future__ import annotations

import os
import time
from typing import Any

import torch
import cv2
import numpy as np
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    SSDLite320_MobileNet_V3_Large_Weights,
    fasterrcnn_resnet50_fpn_v2,
    ssdlite320_mobilenet_v3_large,
)
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    CLIPModel,
    CLIPProcessor,
)

# Restrict to security-relevant COCO classes (keeping raw_label for transparency)
SECURITY_CLASSES = {
    "person": "person",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    "backpack": "backpack",
    "handbag": "bag",
    "suitcase": "suitcase",
    "dog": "animal",
}

VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle"}

COLOR_PROMPTS = [
    ("white", "a photo of a white vehicle"),
    ("silver", "a photo of a silver or light gray vehicle"),
    ("black", "a photo of a black or dark vehicle"),
    ("red", "a photo of a red vehicle"),
    ("blue", "a photo of a blue vehicle"),
    ("green", "a photo of a green vehicle"),
]

PERSON_ATTR_PROMPTS = [
    ("dark clothing", "a person wearing dark black or navy clothes"),
    ("light clothing", "a person wearing light gray or white clothes"),
    ("high-vis vest", "a worker wearing a bright reflective safety vest"),
    ("carrying bag", "a person carrying a backpack or bag"),
]

SCENE_TAG_PROMPTS = [
    ("empty parking lot", "an empty gray asphalt parking lot with white lines"),
    ("vehicle driving", "a car driving across a parking lot viewed from above"),
    ("person walking", "a person walking across a parking lot viewed from above"),
    ("multiple vehicles", "multiple cars inside a parking lot viewed from above"),
    ("cyclist", "a person riding a bicycle on asphalt"),
]


def pick_device() -> torch.device:
    if torch.backends.mps.is_available() and os.environ.get("USE_CPU_ONLY") != "1":
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class VisionStack:
    def __init__(self, detector_name: str = "fasterrcnn_v2", load_blip: bool = True, load_clip: bool = True) -> None:
        self.device = pick_device()
        self.detector_name = detector_name
        self.load_blip = load_blip
        self.load_clip = load_clip

        self._det_model = None
        self._det_transforms = None
        self._det_categories: list[str] = []

        self._clip_model: CLIPModel | None = None
        self._clip_proc: CLIPProcessor | None = None
        self._text_cache: dict[str, np.ndarray] = {}

        self._blip_model: BlipForConditionalGeneration | None = None
        self._blip_proc: BlipProcessor | None = None

        self._load_models()

    def _load_models(self) -> None:
        if self.detector_name == "ssdlite":
            weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
            self._det_model = ssdlite320_mobilenet_v3_large(weights=weights)
            self._det_transforms = weights.transforms()
            self._det_categories = list(weights.meta["categories"])
        else:
            weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            self._det_model = fasterrcnn_resnet50_fpn_v2(weights=weights)
            self._det_transforms = weights.transforms()
            self._det_categories = list(weights.meta["categories"])

        # Note: torchvision NMS/ROI ops are rock-solid on CPU and avoid occasional MPS fallback quirks
        det_device = torch.device("cpu") if self.device.type == "mps" else self.device
        self._det_device = det_device
        self._det_model.to(det_device).eval()

        if self.load_clip:
            self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device).eval()
            self._clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

        if self.load_blip:
            self._blip_model = BlipForConditionalGeneration.from_pretrained(
                "Salesforce/blip-image-captioning-base"
            ).to(self.device).eval()
            self._blip_proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")

    @staticmethod
    def _extract_tensor(out: Any) -> torch.Tensor:
        """Handle transformers 5.x returning BaseModelOutputWithPooling or raw Tensor."""
        if isinstance(out, torch.Tensor):
            return out
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        if hasattr(out, "image_embeds") and out.image_embeds is not None:
            return out.image_embeds
        if hasattr(out, "text_embeds") and out.text_embeds is not None:
            return out.text_embeds
        return out[0]

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float = 0.45,
    ) -> tuple[list[dict[str, Any]], float]:
        """Run object detection and return (detections, elapsed_ms)."""
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = self._det_transforms(pil_img).to(self._det_device)

        with torch.no_grad():
            outputs = self._det_model([tensor])[0]

        h, w = frame_bgr.shape[:2]
        boxes = outputs["boxes"].detach().cpu().numpy()
        labels = outputs["labels"].detach().cpu().numpy()
        scores = outputs["scores"].detach().cpu().numpy()

        detections: list[dict[str, Any]] = []
        for box, lab_idx, score in zip(boxes, labels, scores):
            if float(score) < conf_threshold:
                continue
            raw_label = self._det_categories[int(lab_idx)] if int(lab_idx) < len(self._det_categories) else str(lab_idx)
            if raw_label not in SECURITY_CLASSES:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w - 1), x2), min(float(h - 1), y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 10 or bh < 10:
                continue
            # Ignore absurd full-frame false boxes
            if (bw * bh) / (w * h) > 0.72:
                continue
            detections.append(
                {
                    "label": SECURITY_CLASSES[raw_label],
                    "raw_label": raw_label,
                    "confidence": round(float(score), 4),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "cx_norm": round(((x1 + x2) / 2.0) / w, 4),
                    "cy_norm": round(y2 / h, 4),  # bottom-center ~= ground contact point
                }
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return detections, round(elapsed_ms, 2)

    def encode_image(self, pil_img: Image.Image) -> tuple[np.ndarray, float]:
        assert self._clip_model is not None and self._clip_proc is not None
        t0 = time.perf_counter()
        inputs = self._clip_proc(images=pil_img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            feat = self._extract_tensor(self._clip_model.get_image_features(**inputs))
            feat = feat / feat.norm(dim=-1, keepdim=True)
        vec = feat[0].detach().cpu().numpy().astype(np.float32)
        return vec, round((time.perf_counter() - t0) * 1000.0, 2)

    def encode_text(self, text: str) -> np.ndarray:
        assert self._clip_model is not None and self._clip_proc is not None
        if text in self._text_cache:
            return self._text_cache[text]
        inputs = self._clip_proc(text=[text], return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            feat = self._extract_tensor(self._clip_model.get_text_features(**inputs))
            feat = feat / feat.norm(dim=-1, keepdim=True)
        vec = feat[0].detach().cpu().numpy().astype(np.float32)
        self._text_cache[text] = vec
        return vec

    def zero_shot_best(
        self,
        img_vec: np.ndarray,
        prompts: list[tuple[str, str]],
    ) -> tuple[str, float]:
        best_label = prompts[0][0]
        best_score = -1.0
        for label, prompt in prompts:
            t_vec = self.encode_text(prompt)
            score = float(np.dot(img_vec, t_vec))
            if score > best_score:
                best_score = score
                best_label = label
        return best_label, round(best_score, 4)

    def classify_scene_tags(self, frame_vec: np.ndarray, top_k: int = 2) -> list[dict[str, Any]]:
        scored = []
        for tag, prompt in SCENE_TAG_PROMPTS:
            sim = float(np.dot(frame_vec, self.encode_text(prompt)))
            scored.append({"tag": tag, "score": round(sim, 4)})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def estimate_vehicle_color_hsv(self, crop_bgr: np.ndarray) -> str:
        """Simple HSV color backup combined with CLIP zero-shot for overhead cars."""
        if crop_bgr.size == 0:
            return "unknown"
        h, w = crop_bgr.shape[:2]
        inner = crop_bgr[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)]
        if inner.size == 0:
            inner = crop_bgr
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        hue = hsv[:, :, 0]

        colored_mask = sat > 55
        if float(np.mean(colored_mask)) > 0.28:
            med_hue = float(np.median(hue[colored_mask]))
            if med_hue < 12 or med_hue >= 165:
                return "red"
            if 12 <= med_hue < 32:
                return "yellow"
            if 32 <= med_hue < 85:
                return "green"
            if 85 <= med_hue < 135:
                return "blue"
            return "colored"

        med_val = float(np.median(val))
        if med_val >= 190:
            return "white"
        if med_val >= 120:
            return "silver"
        return "dark"

    def describe_crop(
        self,
        frame_bgr: np.ndarray,
        bbox: list[float],
        label: str,
    ) -> tuple[str, np.ndarray | None]:
        """Return (attribute_label, normalized_clip_crop_embedding)."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop_bgr = frame_bgr[y1:y2, x1:x2]
        if crop_bgr.size == 0:
            return "", None

        crop_vec = None
        attr = ""
        if self._clip_model is not None:
            crop_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
            crop_vec, _ = self.encode_image(crop_pil)

        if label in VEHICLE_LABELS:
            hsv_color = self.estimate_vehicle_color_hsv(crop_bgr)
            if crop_vec is not None:
                clip_color, clip_sc = self.zero_shot_best(crop_vec, COLOR_PROMPTS)
                # Prefer saturated HSV color if clearly chromatic (top-down red/blue roofs are super clean),
                # otherwise trust CLIP when confident
                if hsv_color in {"red", "blue", "green", "yellow"}:
                    attr = hsv_color
                else:
                    attr = clip_color if clip_sc >= 0.23 else hsv_color
            else:
                attr = hsv_color
        elif label == "person" and crop_vec is not None:
            attr, _ = self.zero_shot_best(crop_vec, PERSON_ATTR_PROMPTS)

        return attr, crop_vec

    def caption_frame(self, frame_bgr: np.ndarray, max_new_tokens: int = 32) -> tuple[str, float]:
        assert self._blip_model is not None and self._blip_proc is not None
        t0 = time.perf_counter()
        pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        inputs = self._blip_proc(images=pil_img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            ids = self._blip_model.generate(**inputs, max_new_tokens=max_new_tokens)
        caption = self._blip_proc.decode(ids[0], skip_special_tokens=True).strip()
        return caption, round((time.perf_counter() - t0) * 1000.0, 2)
