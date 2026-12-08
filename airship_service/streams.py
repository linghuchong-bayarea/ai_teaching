"""拉流任务：从 RTSP / RTMP / HTTP(HLS) / 本地文件 读取视频，持续检测最新帧。

读帧和检测分开在两个线程里：读帧线程一直取最新帧（避免缓冲越积越多、延迟越来越大），
检测线程每次只处理当前最新的一帧，处理不过来的帧会被丢掉。
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

import cv2
import numpy as np

from .detector import AirshipDetector, Confirmer, Detection, to_dicts
from .draw import draw


@dataclass
class StreamState:
    id: str
    url: str
    status: str = "starting"  # starting | running | ended | error | stopped
    error: str | None = None
    frames_read: int = 0
    frames_detected: int = 0
    last_detections: list[Detection] = field(default_factory=list)
    last_detect_time: float | None = None
    last_latency: float | None = None
    airship_seen_frames: int = 0
    airship_confirmed: bool = False

    def summary(self) -> dict:
        return {
            "id": self.id,
            "url": self.url,
            "status": self.status,
            "error": self.error,
            "frames_read": self.frames_read,
            "frames_detected": self.frames_detected,
            "airship_present": bool(self.last_detections),  # 最近一次检测是否命中
            "airship_confirmed": self.airship_confirmed,  # 经时序确认（推荐用这个做业务判断）
            "detections": to_dicts(self.last_detections),
            "last_detect_time": self.last_detect_time,
            "detect_latency_s": round(self.last_latency, 3) if self.last_latency else None,
            "airship_seen_frames": self.airship_seen_frames,
        }


class StreamWorker:
    def __init__(self, url: str, detector: AirshipDetector, realtime: bool = True):
        self.state = StreamState(id=uuid.uuid4().hex[:8], url=url)
        self.detector = detector
        self.realtime = realtime  # 本地文件按原速播放，模拟实时流
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._frame_seq = 0
        self._annotated_jpeg: bytes | None = None
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._worker = threading.Thread(target=self._detect_loop, daemon=True)

    def start(self) -> "StreamWorker":
        self._reader.start()
        self._worker.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self.state.status in ("starting", "running"):
            self.state.status = "stopped"

    @property
    def alive(self) -> bool:
        return self._reader.is_alive() or self._worker.is_alive()

    def _read_loop(self) -> None:
        s = self.state
        cap = cv2.VideoCapture(s.url)
        if not cap.isOpened():
            s.status, s.error = "error", f"无法打开视频源: {s.url}"
            self.stop()
            return
        is_file = "://" not in s.url
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        s.status = "running"
        t_start = time.monotonic()
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    s.status = "ended"
                    break
                s.frames_read += 1
                with self._cond:
                    self._frame = frame
                    self._frame_seq += 1
                    self._cond.notify_all()
                self._publish(frame, s.last_detections)
                if is_file and self.realtime:
                    delay = t_start + s.frames_read / fps - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
        finally:
            cap.release()
            with self._cond:
                self._cond.notify_all()

    def _detect_loop(self) -> None:
        s = self.state
        seen = 0
        confirmer = Confirmer()
        while not self._stop.is_set():
            with self._cond:
                while self._frame_seq == seen and not self._stop.is_set() and self._reader.is_alive():
                    self._cond.wait(timeout=1.0)
                if self._frame_seq == seen:
                    if not self._reader.is_alive():
                        return  # 流结束且最后一帧已处理
                    continue
                frame, seen = self._frame, self._frame_seq
            try:
                dets, latency = self.detector.detect(frame)
            except Exception as e:  # noqa: BLE001
                s.status, s.error = "error", f"检测失败: {e}"
                self.stop()
                return
            s.last_detections, s.last_latency = dets, latency
            s.last_detect_time = time.time()
            s.frames_detected += 1
            s.airship_confirmed = confirmer.update(bool(dets))
            if dets:
                s.airship_seen_frames += 1
            self._publish(frame, dets)

    def _publish(self, frame: np.ndarray, dets: list[Detection]) -> None:
        ok, buf = cv2.imencode(".jpg", draw(frame, dets), [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            self._annotated_jpeg = buf.tobytes()

    def mjpeg(self):
        """生成 multipart MJPEG 流，浏览器可直接打开查看标注结果。"""
        last = None
        while True:
            jpg = self._annotated_jpeg
            if jpg is not None and jpg is not last:
                last = jpg
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            elif not self.alive:
                return
            time.sleep(0.03)


class StreamManager:
    def __init__(self, detector: AirshipDetector):
        self.detector = detector
        self.workers: dict[str, StreamWorker] = {}

    def add(self, url: str, realtime: bool = True) -> StreamWorker:
        w = StreamWorker(url, self.detector, realtime).start()
        self.workers[w.state.id] = w
        return w

    def get(self, sid: str) -> StreamWorker | None:
        return self.workers.get(sid)

    def remove(self, sid: str) -> bool:
        w = self.workers.pop(sid, None)
        if w:
            w.stop()
        return w is not None

    def stop_all(self) -> None:
        for w in self.workers.values():
            w.stop()
