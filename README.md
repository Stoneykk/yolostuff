# YOLOv8、YOLO11 与 YOLO26 CPU 对比

在 Windows 或 Linux 的 x86-64 机器上，用 OpenVINO 运行目标检测。依赖使用 CPU 版 PyTorch，建议使用 **64 位 Python 3.12**。

先进入仓库根目录，再执行以下命令。

## Windows（PowerShell）

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

## Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

## 用同一组图比较三代模型

激活虚拟环境后，在仓库根目录运行。已配置好环境的话，无需重装依赖。

```bash
python compare.py
```

首次运行会下载 6 张带标注的 COCO `val2017` 图片（合计约 0.93 MB）和三个官方权重，再分别导出 OpenVINO 模型。图片缓存放在 `.cache/coco-val2017/`，之后复用。样例覆盖白天基线、堆叠行李、室内人员遮挡、远处小目标、夜间和车灯眩光。 [样例清单与来源](samples/README.md)

| 目录 | 模型 | 单独运行 |
|---|---|---|
| `yolov8/` | `yolov8n` | `python -m yolov8` |
| `yolo11/` | `yolo11n` | `python -m yolo11` |
| `yolo26/` | `yolo26n` | `python -m yolo26` |

默认把三代都设为 OpenVINO CPU、FP32 导出、`640×640`、`batch=1`、置信度 `0.25`，并使用常规 NMS（IoU `0.7`）。要看 YOLO26 的免 NMS 路径，另跑 `python compare.py --yolo26-nms-free`。两次运行会分别保存结果。可用 `--conf 0.15` 对三个模型使用同一个新阈值。

程序会打印本次 `runs/compare-*/` 的路径。里面有 `ground_truth/` 的人工标注图、各模型的预测图和 `summary.csv`。CSV 按图片记录检测数、TP／FP／FN 和预处理、推理、后处理耗时。框按类别一致、IoU ≥ 0.50 和置信度降序一对一匹配，每个模型先预热一张图，预热不计入耗时。这六张图适合看具体错误和初步延迟，量产准确率、稳定吞吐和缺陷漏检仍要用对应的现场数据测。

### 公司网络中下载权重失败

下载使用 Python 的系统证书验证。若报 `CERTIFICATE_VERIFY_FAILED`，可用已经信任公司证书的 Windows 浏览器下载官方 release 权重，并原样放到下列位置。脚本会校验 SHA-256 后读取本地文件。如果浏览器也无法访问，请使用公司批准的证书配置或文件传输渠道。 [Ultralytics 官方权重](https://github.com/ultralytics/assets/releases/tag/v8.4.0)

| 官方权重 | 本地路径 |
|---|---|
| `yolov8n.pt` | `models/yolov8n.pt` |
| `yolo11n.pt` | `models/yolo11n.pt` |
| `yolo26n.pt` | `models/yolo26n.pt` |

YOLO26 的常规 NMS 和免 NMS 共用同一份官方权重。常规 NMS 的导出产物仍保存在 `models/with-nms/`。

## 使用 YOLO26 检测自己的图片或视频

- `run.py` 默认使用 Ultralytics 包内的公交车示例图，并把标注后的图像保存到 `runs/predict/`。重复运行时会生成 `runs/predict-2/` 等目录。
- 第一次运行需要联网下载官方 `yolo26n.pt`，随后会自动导出免 NMS 的 OpenVINO 模型。权重和模型都保存在 `models/`，之后可以直接复用本地模型。
- 虚拟环境激活后，使用 `python run.py "path/to/image.jpg"` 或 `python run.py "path/to/video.mp4"` 检测自己的文件。
- 示例使用通用 COCO 类别。产线专用缺陷需要相应数据和训练权重。

上游项目和权重的许可见 [Ultralytics](https://github.com/ultralytics/ultralytics)。
