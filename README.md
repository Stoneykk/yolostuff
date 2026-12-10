# YOLO26 CPU 推理示例

在 Windows 或 Linux 的 x86-64 机器上，用 OpenVINO 和 YOLO26n 运行目标检测。依赖使用 CPU 版 PyTorch，建议使用 **64 位 Python 3.12**。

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

## 输入和结果

- `run.py` 默认使用 Ultralytics 包内的公交车示例图，并把标注后的图像保存到 `runs/predict/`。重复运行时会生成 `runs/predict-2/` 等目录。
- 第一次运行需要联网下载官方 `yolo26n.pt`，随后会自动导出免 NMS 的 OpenVINO 模型。权重和模型都保存在 `models/`，之后可以直接复用本地模型。
- 虚拟环境激活后，使用 `python run.py "path/to/image.jpg"` 或 `python run.py "path/to/video.mp4"` 检测自己的文件。
- 示例使用通用 COCO 类别。产线专用缺陷需要相应数据和训练权重。

上游项目和权重的许可见 [Ultralytics](https://github.com/ultralytics/ultralytics)。
