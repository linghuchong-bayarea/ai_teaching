"""示例客户端：把视频文件或摄像头画面逐帧通过 WebSocket 推给服务，并打印检测结果。

用法:
  python client/ws_push.py example/xxx.mp4            # 推视频文件（按原速）
  python client/ws_push.py 0                          # 推本机摄像头
  python client/ws_push.py rtsp://...                 # 读取 RTSP 再转推
"""
import argparse
import asyncio
import json
import time

import cv2
import websockets


async def main(source: str, server: str, max_width: int):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频源 {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    async with websockets.connect(server, max_size=None) as ws:

        async def reader():
            async for msg in ws:
                r = json.loads(msg)
                boxes = ", ".join(f"{d['score']:.2f}@{d['box']}" for d in r.get("detections", []))
                print(f"frame {r['frame_index']:>4}  airship={r.get('airship_present')} confirmed={r.get('airship_confirmed')}  "
                      f"{r.get('latency_s')}s  dropped={r.get('dropped')}  {boxes}")

        rtask = asyncio.create_task(reader())
        t0, n = time.monotonic(), 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] > max_width:  # 缩小后再发，减少带宽；检测效果基本不受影响
                s = max_width / frame.shape[1]
                frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            await ws.send(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
            n += 1
            await asyncio.sleep(max(0, t0 + n / fps - time.monotonic()))
        await asyncio.sleep(3)  # 等最后一帧的结果
        rtask.cancel()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--server", default="ws://127.0.0.1:8000/ws/detect")
    p.add_argument("--max-width", type=int, default=1280)
    a = p.parse_args()
    asyncio.run(main(a.source, a.server, a.max_width))
