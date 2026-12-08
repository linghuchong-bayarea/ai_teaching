import cv2
import numpy as np

from .detector import Detection


def draw(frame: np.ndarray, dets: list[Detection]) -> np.ndarray:
    out = frame.copy()
    t = max(2, round(min(out.shape[:2]) / 300))
    for d in dets:
        x1, y1, x2, y2 = d.box
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), t)
        text = f"airship {d.score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, t)
        y = max(y1, th + 6)
        cv2.rectangle(out, (x1, y - th - 6), (x1 + tw + 6, y), (0, 0, 255), -1)
        cv2.putText(out, text, (x1 + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (255, 255, 255), t)
    return out
