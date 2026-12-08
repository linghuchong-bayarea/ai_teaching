# ai_teaching — 飞艇识别服务

接收视频流，实时识别画面里的银色飞艇（铝膜气球飞艇），返回位置框和置信度。

模型用的是 [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base)（开放词汇检测，用文字描述目标），
**不需要训练**。首次启动会自动从 Hugging Face 下载约 900MB 权重。

## 在 example 样例上的效果

运行 `python run_examples.py`：检测 `example/input` 里的图片和视频，把画好框的图片（`*_result.jpg`）和视频（`*_result.mp4`）输出到 `example/output`。

| 样例 | 结果 |
|---|---|
| 6 张图片 | 6/6 检出，无误检，置信度 0.50–0.88 |
| 视频（116 帧） | 飞艇可见的 79 帧全部检出（含只露出一半的帧）；无飞艇的 37 帧中 1 帧误检（把涂色的飞艇模型认成飞艇，0.41），开启时序确认后被滤掉 |

速度：Apple M4 (MPS) 上约 1.1 秒/帧，NVIDIA GPU 上会快很多。视频流按“永远只处理最新一帧”的方式工作，
处理不过来的帧直接丢弃，所以结果不会越积越慢。

## 安装与启动

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
uvicorn airship_service.app:app --host 0.0.0.0 --port 8000
```

自动选择设备：CUDA > MPS (Apple 芯片) > CPU。

## 接口

### 1. WebSocket 推流（客户端把视频推给服务）

`ws://<host>:8000/ws/detect`：客户端每帧发送一条 **JPEG 二进制消息**，服务端返回 JSON：

```json
{"frame_index": 30, "airship_present": true, "airship_confirmed": true,
 "detections": [{"label": "airship", "score": 0.75, "box": [470, 1, 1070, 191]}],
 "latency_s": 1.21, "dropped": 29}
```

- `box` 是 `[x1, y1, x2, y2]`，坐标对应你发送的那张图
- `airship_present`：这一帧是否检测到
- `airship_confirmed`：最近 3 次检测中至少 2 次命中，可过滤偶发误检，**业务判断推荐用这个**
- `dropped`：截至本帧，因为处理不过来而跳过的帧数

示例客户端：

```bash
python client/ws_push.py example/input/0a1ca51110de917d150fff53e368e598.mp4   # 推视频文件
python client/ws_push.py 0                                              # 推本机摄像头
```

### 2. 拉流（服务端主动去拉 RTSP / RTMP / HLS / 文件）

```bash
curl -X POST localhost:8000/streams -H 'content-type: application/json' \
     -d '{"url": "rtsp://192.168.1.10:554/live"}'
# => {"id": "c9ab6cba", ..., "view": "/streams/c9ab6cba/view"}
```

- 浏览器打开 `http://localhost:8000/streams/<id>/view`：实时画面 + 检测框 + 状态
- `GET /streams/<id>`：最新检测结果 JSON
- `GET /streams/<id>/mjpeg`：带框的 MJPEG 视频流
- `GET /streams`：所有流；`DELETE /streams/<id>`：停止

### 3. 上传视频文件

```bash
curl -F file=@video.mp4 "localhost:8000/detect/video?sample_fps=2"
```

按每秒 `sample_fps` 帧采样检测，返回每个采样帧的结果。

### 4. 上传单张图片

```bash
curl -F file=@photo.jpg localhost:8000/detect/image              # 返回 JSON
curl -F file=@photo.jpg "localhost:8000/detect/image?annotate=true" -o out.jpg   # 返回画好框的图
```

## 配置（环境变量）

| 变量 | 默认 | 说明 |
|---|---|---|
| `AIRSHIP_PROMPT` | `silver airship balloon` | 目标描述（英文效果最好） |
| `AIRSHIP_DECOYS` | `colorful painted model,person` | 干扰类别，逗号分隔。容易被误认成飞艇的东西写在这里，命中它们的框会被丢弃 |
| `AIRSHIP_THRESHOLD` | `0.4` | 置信度阈值 |
| `AIRSHIP_CONFIRM_WINDOW` / `AIRSHIP_CONFIRM_HITS` | `3` / `2` | 时序确认：最近 N 次检测中至少 M 次命中 |
| `AIRSHIP_MODEL` | `IDEA-Research/grounding-dino-base` | 模型 |
| `AIRSHIP_DEVICE` | 自动 | `cuda` / `mps` / `cpu` |

## 已知局限

- 样例只有 6 张图 + 1 段视频，且都在教室场景。换到差别很大的场景（户外、远距离小目标）前，最好先用新素材测一下。
- 约 1 帧/秒的检测速度在 Mac 上够用来判断“有没有飞艇、在哪”，但跟踪不了快速运动。需要实时（每秒几十帧）的话，
  下一步可以用本服务自动标注收集到的视频，再训练一个轻量的 YOLO 模型替换。
