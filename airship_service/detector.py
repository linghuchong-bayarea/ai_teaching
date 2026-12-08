"""飞艇检测器：基于 Grounding DINO 的开放词汇目标检测（无需训练）。"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

# 在 example 样例上对比过多种提示词，这个区分度最好。
DEFAULT_PROMPT = "silver airship balloon"
# 干扰类别：一起送进模型和目标“抢”框，命中干扰类的框会被丢掉。
# 例如教室里手工涂色的飞艇模型，不加干扰类时会被误判为飞艇（得分最高到 0.50）。
DEFAULT_DECOYS = "colorful painted model,person"
DEFAULT_THRESHOLD = 0.4
DEFAULT_MODEL = "IDEA-Research/grounding-dino-base"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Detection:
    label: str
    score: float
    box: list[int]  # [x1, y1, x2, y2]，原图像素坐标


class AirshipDetector:
    def __init__(
        self,
        model_id: str = os.getenv("AIRSHIP_MODEL", DEFAULT_MODEL),
        prompt: str = os.getenv("AIRSHIP_PROMPT", DEFAULT_PROMPT),
        decoys: str = os.getenv("AIRSHIP_DECOYS", DEFAULT_DECOYS),
        threshold: float = float(os.getenv("AIRSHIP_THRESHOLD", DEFAULT_THRESHOLD)),
        device: str | None = os.getenv("AIRSHIP_DEVICE"),
    ):
        self.device = device or pick_device()
        self.target = prompt.strip().rstrip(".").lower()
        self.decoys = [d.strip().lower() for d in decoys.split(",") if d.strip()]
        self.prompt = " ".join(f"{p}." for p in [self.target, *self.decoys])
        self._target_words = set(self.target.split())
        self.threshold = threshold
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        # 模型在多个流之间共享，推理串行执行
        self._lock = threading.Lock()

    @torch.inference_mode()
    def detect(self, image: np.ndarray | Image.Image, rgb: bool = False) -> tuple[list[Detection], float]:
        """image: OpenCV 的 BGR ndarray（rgb=True 时为 RGB）或 PIL 图像。返回 (检测结果, 耗时秒)。"""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image if rgb else image[:, :, ::-1])
        image = image.convert("RGB")
        t0 = time.perf_counter()
        with self._lock:
            inputs = self.processor(images=image, text=self.prompt, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            result = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=min(0.3, self.threshold),
                text_threshold=min(0.3, self.threshold),
                target_sizes=[image.size[::-1]],
            )[0]
        dets = [
            Detection("airship", round(float(s), 3), [int(round(v)) for v in b.tolist()])
            for s, b, label in zip(result["scores"], result["boxes"], result["text_labels"])
            if float(s) >= self.threshold and self._is_target(label)
        ]
        dets = _nms(dets)
        return dets, time.perf_counter() - t0

    def _is_target(self, label: str) -> bool:
        # Grounding DINO 给出的标签是提示词里的片段，和目标词有交集即算飞艇
        return _is_target_label(label, self._target_words)


def _is_target_label(label: str, target_words: set[str]) -> bool:
    return bool(set(label.lower().split()) & target_words)


def _iou(a: list[int], b: list[int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _nms(dets: list[Detection], iou: float = 0.5) -> list[Detection]:
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda d: -d.score):
        if all(_iou(d.box, k.box) < iou for k in kept):
            kept.append(d)
    return kept


def to_dicts(dets: list[Detection]) -> list[dict]:
    return [asdict(d) for d in dets]


class Confirmer:
    """时序确认：最近 window 次检测里至少 min_hits 次命中才算“确认有飞艇”。
    用来过滤偶发的单帧误检（例如个别帧把涂色模型认成飞艇）。"""

    def __init__(
        self,
        window: int = int(os.getenv("AIRSHIP_CONFIRM_WINDOW", 3)),
        min_hits: int = int(os.getenv("AIRSHIP_CONFIRM_HITS", 2)),
    ):
        from collections import deque

        self.min_hits = min_hits
        self.history: "deque[bool]" = deque(maxlen=window)

    def update(self, hit: bool) -> bool:
        self.history.append(hit)
        return sum(self.history) >= self.min_hits
