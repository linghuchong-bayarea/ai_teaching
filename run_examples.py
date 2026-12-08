"""对 example/input 里的图片和视频跑检测，把画好框的图片/视频写到 example/output。

用法: python run_examples.py [输入目录] [输出目录]

视频是离线处理（每一帧都检测），会去掉“孤立的单帧检测”——前后帧都没检测到、
只有这一帧检测到的情况基本是误检，不画框。
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

from airship_service.detector import AirshipDetector
from airship_service.draw import draw

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".flv", ".ts"}


def process_image(detector: AirshipDetector, path: Path, dst: Path) -> None:
    img = cv2.imread(str(path))
    if img is None:
        print(f"跳过（无法读取）: {path.name}")
        return
    dets, latency = detector.detect(img)
    cv2.imwrite(str(dst / f"{path.stem}_result.jpg"), draw(img, dets))
    scores = ", ".join(f"{d.score:.2f}" for d in dets) or "无"
    print(f"[图片] {path.name}: {len(dets)} 个飞艇 (置信度 {scores})  {latency:.2f}s")


def process_video(detector: AirshipDetector, path: Path, dst: Path) -> None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"跳过（无法读取）: {path.name}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    # 第一遍：逐帧检测（只存结果，不存帧，避免长视频占满内存）
    all_dets = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets, _ = detector.detect(frame)
        all_dets.append(dets)
        print(f"\r[视频] {path.name}: 检测 {len(all_dets)}/{total} 帧", end="", flush=True)
    print()

    # 去掉孤立单帧检测
    hits = [bool(d) for d in all_dets]
    n = len(hits)
    for i in range(n):
        if hits[i] and not (i > 0 and hits[i - 1]) and not (i + 1 < n and hits[i + 1]):
            all_dets[i] = []

    # 第二遍：画框写视频
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    tmp = Path(tempfile.mkdtemp())
    raw = tmp / "raw.mp4"
    writer = None
    for dets in all_dets:
        ok, frame = cap.read()
        if not ok:
            break
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(draw(frame, dets))
    cap.release()
    if writer is not None:
        writer.release()

    out = dst / f"{path.stem}_result.mp4"
    if shutil.which("ffmpeg"):
        # 转成 H.264，保证 QuickTime/浏览器/微信都能直接播放，并带上原视频的声音
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-i", str(path),
             "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-c:a", "copy", "-shortest", str(out)],
            check=True,
        )
    else:
        shutil.move(raw, out)
    shutil.rmtree(tmp, ignore_errors=True)
    found = sum(1 for d in all_dets if d)
    print(f"[视频] {path.name}: {found}/{n} 帧检测到飞艇 -> {out.name}")


def main(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    detector = AirshipDetector()
    for path in sorted(src.iterdir()):
        ext = path.suffix.lower()
        if ext in IMAGE_EXTS:
            process_image(detector, path, dst)
        elif ext in VIDEO_EXTS:
            process_video(detector, path, dst)
    print(f"完成，结果在 {dst}/")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "example/input"),
         Path(sys.argv[2] if len(sys.argv) > 2 else "example/output"))
