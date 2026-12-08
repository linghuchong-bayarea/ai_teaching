"""飞艇识别服务（FastAPI）。

视频进来的方式：
  1. WebSocket 推流   ws://host:8000/ws/detect      客户端逐帧发送 JPEG 二进制，服务端返回 JSON 结果
  2. 拉流             POST /streams {"url": ...}    服务端主动拉 RTSP/RTMP/HTTP/文件，浏览器看 /streams/{id}/view
  3. 上传视频文件     POST /detect/video            按采样频率逐帧检测，返回时间线
  4. 上传单张图片     POST /detect/image
"""
from __future__ import annotations

import asyncio
import os
import tempfile
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel

from .detector import AirshipDetector, Confirmer, to_dicts
from .draw import draw
from .streams import StreamManager

state: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    detector = await asyncio.to_thread(AirshipDetector)
    state["detector"] = detector
    state["streams"] = StreamManager(detector)
    yield
    state["streams"].stop_all()


app = FastAPI(title="Airship Detection Service", lifespan=lifespan)


def _decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解码图片")
    return img


@app.get("/health")
def health():
    d: AirshipDetector = state["detector"]
    return {"ok": True, "device": d.device, "prompt": d.prompt, "threshold": d.threshold}


# ---------- 单张图片 ----------
@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...), annotate: bool = Query(False)):
    try:
        img = _decode(await file.read())
    except ValueError as e:
        raise HTTPException(400, str(e))
    dets, latency = await asyncio.to_thread(state["detector"].detect, img)
    if annotate:
        ok, buf = cv2.imencode(".jpg", draw(img, dets))
        return Response(buf.tobytes(), media_type="image/jpeg")
    return {
        "airship_present": bool(dets),
        "detections": to_dicts(dets),
        "width": img.shape[1],
        "height": img.shape[0],
        "latency_s": round(latency, 3),
    }


# ---------- 上传视频文件 ----------
@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...), sample_fps: float = Query(2.0, gt=0, le=30)):
    suffix = os.path.splitext(file.filename or "")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    try:
        return await asyncio.to_thread(_scan_video, path, sample_fps)
    finally:
        os.unlink(path)


def _scan_video(path: str, sample_fps: float) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise HTTPException(400, "无法打开视频")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, round(fps / sample_fps))
    frames, idx = [], 0
    detector: AirshipDetector = state["detector"]
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            dets, _ = detector.detect(frame)
            frames.append({"frame": idx, "time_s": round(idx / fps, 2), "detections": to_dicts(dets)})
        idx += 1
    cap.release()
    hits = sum(1 for f in frames if f["detections"])
    return {
        "fps": fps,
        "total_frames": idx,
        "sampled_frames": len(frames),
        "frames_with_airship": hits,
        "airship_present": hits > 0,
        "frames": frames,
    }


# ---------- WebSocket 推流 ----------
@app.websocket("/ws/detect")
async def ws_detect(ws: WebSocket):
    """客户端连续发送 JPEG 帧（二进制消息）。服务端始终只检测最新收到的一帧，
    检测期间到达的旧帧会被丢弃（dropped 计数），保证结果不会越来越滞后。"""
    await ws.accept()
    detector: AirshipDetector = state["detector"]
    latest: dict = {"data": None, "index": -1}
    new_frame = asyncio.Event()
    closed = asyncio.Event()
    counters = {"received": 0, "processed": 0}
    confirmer = Confirmer()

    async def receiver():
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if data:
                    latest["data"], latest["index"] = data, counters["received"]
                    counters["received"] += 1
                    new_frame.set()
        except WebSocketDisconnect:
            pass
        finally:
            closed.set()
            new_frame.set()

    recv_task = asyncio.create_task(receiver())
    try:
        while True:
            await new_frame.wait()
            new_frame.clear()
            data, index = latest["data"], latest["index"]
            latest["data"] = None
            if data is None:
                if closed.is_set():
                    break
                continue
            try:
                img = _decode(data)
            except ValueError as e:
                await ws.send_json({"frame_index": index, "error": str(e)})
                continue
            dets, latency = await asyncio.to_thread(detector.detect, img)
            counters["processed"] += 1
            if not closed.is_set():
                await ws.send_json({
                    "frame_index": index,
                    "airship_present": bool(dets),
                    "airship_confirmed": confirmer.update(bool(dets)),
                    "detections": to_dicts(dets),
                    "latency_s": round(latency, 3),
                    "dropped": index + 1 - counters["processed"],  # 截至本帧被跳过的帧数
                })
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        recv_task.cancel()


# ---------- 拉流 ----------
class StreamRequest(BaseModel):
    url: str  # rtsp://... / rtmp://... / http://...m3u8 / 服务器本地文件路径
    realtime: bool = True  # 本地文件按原始帧率播放


@app.post("/streams")
def add_stream(req: StreamRequest):
    w = state["streams"].add(req.url, req.realtime)
    return {**w.state.summary(), "view": f"/streams/{w.state.id}/view"}


@app.get("/streams")
def list_streams():
    return [w.state.summary() for w in state["streams"].workers.values()]


@app.get("/streams/{sid}")
def get_stream(sid: str):
    w = state["streams"].get(sid)
    if not w:
        raise HTTPException(404, "stream not found")
    return w.state.summary()


@app.delete("/streams/{sid}")
def delete_stream(sid: str):
    if not state["streams"].remove(sid):
        raise HTTPException(404, "stream not found")
    return {"ok": True}


@app.get("/streams/{sid}/mjpeg")
def stream_mjpeg(sid: str):
    w = state["streams"].get(sid)
    if not w:
        raise HTTPException(404, "stream not found")
    return StreamingResponse(w.mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/streams/{sid}/view", response_class=HTMLResponse)
def stream_view(sid: str):
    if not state["streams"].get(sid):
        raise HTTPException(404, "stream not found")
    return f"""<!doctype html><meta charset="utf-8"><title>飞艇检测 {sid}</title>
<body style="margin:0;background:#111;color:#eee;font-family:sans-serif">
<img src="/streams/{sid}/mjpeg" style="max-width:100%;display:block;margin:auto">
<pre id="s" style="padding:8px"></pre>
<script>setInterval(async()=>{{const r=await fetch('/streams/{sid}');
document.getElementById('s').textContent=JSON.stringify(await r.json(),null,2)}},500)</script>"""
