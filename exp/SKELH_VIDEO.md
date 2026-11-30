# 单视频 SKEL-H 骨架渲染

本目录保存 HSMR 服务器上使用的 native_hands_v1 代码。入口将单个视频归一化到 30 FPS，跟踪练习者，调用 HSMR、WholeBody 和 HaMeR，再用手部观测拟合前臂、腕部和每手 21 个指角。有 MediaPipe 手部模型和运行环境时，它还会从原始画面检测手点以校验投影。

## 运行

在已配好依赖的 Linux 服务器上，从 HSMR 仓库根目录执行：

```sh
python exp/render_skelh_video.py "/path/to/input.mp4"
```

程序打印独立的运行目录。其 `output/skel_h_native.mp4` 为带骨架的视频。输入有音轨时会重新编码第一条音轨。`output/skel_h_motion.npz` 保存可重放参数，`output/target_coverage.json` 记录目标有效帧数和双手覆盖。已完成输入归一化的任务可用同一输入再次指定 `--out-dir RUN --resume`，程序会核对已完成阶段的回执。

## 运行环境

这次提交保存入口、控制器、融合器、原生拟合与渲染模块，以及对应测试。全流程沿用服务器现有的模型与跟踪环境；把仓库部署到其他机器时，请先准备下列依赖。执行 `python exp/render_skelh_video.py --help` 可查看配置参数及默认路径。

- HSMR、WholeBody/MMPose、HaMeR 分别使用 `--hsmr-python`、`--wholebody-python`、`--hamer-python` 指定的解释器。`--project` 指向带有 HSMR 权重、项目侧 `exp/extract_hamer_hands.py` 和已配置 `thirdparty/hamer` 的工作树。
- `--tracking-code` 指向已部署的 ByteTrack 连续恢复代码。该目录需包含 `baduanjin_tracking/`、OSNet 实现、`exp/extract_all_bytetrack.py`、`exp/extract_wholebody_target.py` 和 `tools/run_budgeted_inference.py`。跟踪器使用 `supervision==0.27.0`。`--data-root` 下需有 `bytetrack_reid_20261102/osnet_x0_25_msmt17.pth`，提取器会核对权重摘要。
- 另需可导入的 `skel` 包和 `skel_h` 解剖定义。用 `--skel-h-code` 指定 SKEL-H 检出目录。服务器对照版本为 [SKEL-H 45bfee4](https://github.com/1747172480/SKEL-H/tree/45bfee438443c877aa5a821e26690b07759a3fa7)。
- 通过 `--model-assets`、`--asset-audit`、`--mano-right` 指定有使用权的 SKEL / SMPL-H 模型目录、与模型匹配的拓扑审计报告和 MANO 右手模型。审计报告由 SKEL-H 的 `tools/skel_h/audit_topology.py` 生成。
- 完整运行需要 NVIDIA GPU、可用的 EGL 渲染环境、FFmpeg（含 libx264）及 ffprobe。原片提取入口检查至少 26 GiB 空闲显存和 12 GiB 可用系统内存。
- 启用 MediaPipe 需在指定解释器内安装含 Tasks API 的 MediaPipe 与 OpenCV，并用 `--mediapipe-model /path/to/hand_landmarker.task` 提供模型。`--mediapipe-python` 默认为 HaMeR 解释器。未安装时会记录降级状态并继续；`--no-mediapipe` 可显式跳过。

`--observations-run` 可复用同源的 HSMR、WholeBody 和 HaMeR 结果。回执中包含原始路径与文件摘要，复用时应保留原运行目录结构。发布目录使用相对符号链接 `exp/skelh_video_runtime` 选择实际版本。

## 原生模块测试

在部署环境中，从 HSMR 根目录运行，替换 SKEL-H 路径和 Python 解释器：

```sh
PYTHONPATH="exp/skelh_video_runtime/native:/path/to/SKEL-H:." \
  /path/to/hsmr-python -m unittest \
  skel_hand_articulation.test_video_pipeline skel_hand_articulation.test_fit \
  skel_hand_articulation.test_motion skel_hand_articulation.test_retarget \
  skel_hand_articulation.test_wrist_alignment
```
