# euphon-vad-r.AXERA

**流式 VAD / 轮次检测 / barge-in / 附和检测，20 ms 帧，C++ RTF 0.35，Python RTF 0.39。**

![RTF](https://img.shields.io/badge/RTF-0.35%20cpp-brightgreen)
![Cos](https://img.shields.io/badge/cos%20vs%20FP32-%E2%89%A50.998-blue)
![Size](https://img.shields.io/badge/axmodel-15.50%20MiB-green)
![NPU](https://img.shields.io/badge/NPU-AX650N-orange)
![License](https://img.shields.io/badge/license-Apache--2.0-green)

- HuggingFace（预编译模型 + SDK）: https://huggingface.co/HY-2012/euphon-vad-r.AXERA
- GitHub（源码 + 转换脚本 + C++）: https://github.com/ZY-2012/euphon-vad-r.AXERA
- 上游模型: https://huggingface.co/tetiai/euphon-vad-r

## 目录

- [模型转换](#convert)
- [支持平台](#platform)
- [上板部署](#deploy)
- [工程结构](#tree)
- [Python 环境](#python)
- [快速开始](#quickstart)
- [结果](#results)
- [推理速度](#speed)
- [参考](#refs)
- [License](#license)

<a id="convert"></a>
## 模型转换

For those who are interested in model conversion, you can try to export axmodel through:

- [The repo of AXERA Platform](https://github.com/AXERA-TECH), where you can get the detailed guide.
- [Pulsar2 Link, How to Convert ONNX to axmodel](https://pulsar2-docs.readthedocs.io/en/latest/pulsar2/introduction.html)

完整转换脚本：[model_convert/README.md](model_convert/README.md)

<a id="platform"></a>
## 支持平台

- **AX650N/AX8850**
  - [M4N-Dock(爱芯派Pro)](https://wiki.sipeed.com/hardware/zh/maixIV/m4ndock/m4ndock.html)
  - [AI Pyramid](https://docs.m5stack.com/zh_CN/ai_hardware/AI_Pyramid-Pro)
  - [M.2 Accelerator card](https://docs.m5stack.com/en/ai_hardware/LLM-8850_Card)

<a id="deploy"></a>
## 上板部署

以 root 权限登录 AX650N 板卡设备。

已验证设备：AX650N DEMO Board

<a id="tree"></a>
## 工程结构

```text
euphon-vad-r.AXERA/
├── bin/euphon_ax650             # C++ 推理
├── models/euphon-vad-r.axmodel  # NPU3 默认模型（15.50 MiB）
├── models/euphon-vad-r_npu1.axmodel # NPU1 模型（15.17 MiB）
├── models/config.json           # 判定阈值 / 模型元信息
├── python/euphon_vadr_ax/       # Python SDK（numpy + pyaxengine）
├── python/demo.py               # CLI 示例
├── cpp/                         # C++ 源码 + build_ax650.sh
├── model_convert/               # ONNX 改写 / 校准 / Pulsar2 编译脚本
├── reports/                     # 精度与性能实测报告
├── samples/                     # 板端验证音频（16 kHz mono PCM16）
├── setup.sh / run_ax650.sh
└── LICENSE / NOTICE / THIRD_PARTY_NOTICES.md / VERSION
```

<a id="python"></a>
## Python 环境

```bash
conda create -n euphon-vad-r python=3.10
conda activate euphon-vad-r

# axengine: https://github.com/AXERA-TECH/pyaxengine/releases/latest
pip install axengine-x.x.x-py3-none-any.whl

pip install -r python/requirements.txt
```

仅 Python SDK（`--python`）需要 Python 环境；C++ 推理不依赖 Python / conda。

<a id="quickstart"></a>
## 快速开始

- 输入：16 kHz WAV（`user.wav`，可选 `--agent agent.wav`）；输出：事件 JSON lines。默认 NPU3 模型，`--npu1` 切换 NPU1。
- 步骤：
  1. **（可选）** `bash setup.sh`：检查模型、二进制与依赖。
  2. **C++ 推理（默认，无需 Python 环境）**：`bash run_ax650.sh <user.wav> [--agent agent.wav]`。
  3. **Python SDK 推理（可选）**：命令末尾加 `--python`。

```bash
bash setup.sh
bash run_ax650.sh samples/input_user.wav --summary
bash run_ax650.sh samples/conversation_user.wav --agent samples/conversation_agent.wav --summary
bash run_ax650.sh samples/input_user.wav --bench 10 --summary --python
bash run_ax650.sh samples/input_user.wav --npu1 --summary   # NPU1 模型
```

<a id="results"></a>
## 结果

板端实测（未做仿真）。NPU3 / NPU1 精度一致；相对 FP32 ONNX 主输出 cosine ≥ 0.988（用户单独场景 0.998–0.999），事件时刻一致。

![conversation timeline](samples/conversation_timeline.png)

| 用例 | 场景 | 输入音频 | 板端输出（事件 / 说明） |
|---|---|---|---|
| 用户说话结束 | 用户 3.5 s 语音后静音，agent 静音 | [▶](samples/input_user.wav) | `speech_start(0.66s)` → `speech_end(3.32s)` → `end_of_turn(3.36s, p=0.985)`；判定用户说完一轮 |
| 仅 agent 播放 | 用户静音 6 s，agent 持续说话 | [▶](samples/silence_6s.wav) / [▶](samples/input_agent.wav) | 无事件；不把 agent 声音误判为用户说话 |
| 双工对话 | 用户说话、agent 插话、用户打断、回答延迟 | [▶](samples/conversation_user.wav) / [▶](samples/conversation_agent.wav) | `speech_start/end` ×3；`end_of_turn` ×3；`barge_in(3.68s)`（用户打断 agent）；`filler(10.68s)`（等待回答超 700 ms） |


<a id="speed"></a>
## 推理速度

AX650N 板端实测；RTF = 耗时 / 音频时长。

| 场景 | 音频 | 模型大小 (NPU3/NPU1) | C++ NPU3 每帧 (RTF) | C++ NPU1 每帧 (RTF) | Python NPU3 每帧 (RTF) | Python NPU1 每帧 (RTF) |
|---|---:|---:|---:|---:|---:|---:|
| `input_user.wav` | 3.54 s | 15.50 / 15.17 MiB | 6.83 ms (0.342) | 7.88 ms (0.394) | 7.86 ms (0.393) | 8.81 ms (0.441) |
| `input_agent.wav` | 6.00 s | 15.50 / 15.17 MiB | 7.07 ms (0.354) | 7.91 ms (0.396) | 7.78 ms (0.389) | 8.86 ms (0.443) |
| `conversation` | 11.38 s | 15.50 / 15.17 MiB | 6.92 ms (0.346) | 7.54 ms (0.377) | 7.79 ms (0.389) | 8.80 ms (0.440) |

<a id="refs"></a>
## 参考

- 上游模型：https://huggingface.co/tetiai/euphon-vad-r
- [AXERA Platform](https://github.com/AXERA-TECH)
- [Pulsar2 文档](https://pulsar2-docs.readthedocs.io/en/latest/pulsar2/introduction.html)

<a id="license"></a>
## License

模型权重与运行时逻辑沿用上游 Apache-2.0；转换与部署代码 Apache-2.0。详见 `LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES.md`。
