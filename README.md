# euphon-vad-r.AXERA

**AX650N 流式语音活动检测 / 轮次检测 / barge-in / 附和检测，20 ms 帧输出 10 路概率与事件，Python SDK RTF 0.44。**

![RTF](https://img.shields.io/badge/RTF-0.44%20Python-brightgreen)
![Cos](https://img.shields.io/badge/cos%20vs%20FP32-%E2%89%A50.998-blue)
![Size](https://img.shields.io/badge/axmodel-15.17%20MiB-green)
![NPU](https://img.shields.io/badge/NPU-AX650N-orange)
![License](https://img.shields.io/badge/license-Apache--2.0-green)

- HuggingFace（预编译模型 + SDK）: https://huggingface.co/HY-2012/euphon-vad-r.AXERA
- GitHub（源码 + 转换脚本）: https://github.com/ZY-2012/euphon-vad-r.AXERA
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

- [The repo of AXera Platform](https://github.com/AXERA-TECH), where you can get the detailed guide.
- [Pulsar2 Link, How to Convert ONNX to axmodel](https://pulsar2-docs.readthedocs.io/en/latest/pulsar2/introduction.html)

完整转换脚本与环境配置（Einsum→Conv2d、log-mel 动态范围压缩、真实语音流式校准、Pulsar2 编译）：[model_convert/README.md](model_convert/README.md)

<a id="platform"></a>
## 支持平台

AX650N

- M4N-Dock（爱芯派 Pro）
- AI Pyramid
- M.2 Accelerator Card

<a id="deploy"></a>
## 上板部署

以 root 权限登录 AX650N 板卡设备。

已验证设备：AX650N DEMO Board

<a id="tree"></a>
## 工程结构

```text
euphon-vad-r.AXERA/
├── models/euphon-vad-r.axmodel  # AX650 / NPU1 编译产物（15.17 MiB）
├── models/config.json           # 判定阈值 / 模型元信息
├── python/euphon_vadr_ax/       # Python SDK（numpy + pyaxengine）
├── python/demo.py               # CLI 示例（事件 JSON lines / dump / bench）
├── samples/                     # 板端验证音频（16 kHz mono PCM16）
├── reports/                     # 精度与性能实测报告
├── model_convert/               # ONNX 改写 / 校准 / Pulsar2 编译脚本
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

本包推理只走 Python SDK（numpy + pyaxengine），无 onnxruntime / torch 依赖。

<a id="quickstart"></a>
## 快速开始

- 输入：16 kHz WAV（用户麦克风 `user.wav`，可选 agent 播放音频 `--agent agent.wav`；其他采样率自动线性重采样）；输出：每 20 ms 帧更新 10 路概率并打印事件 JSON lines。
- 步骤：
  1. **（可选）** `bash setup.sh`：检查模型、SDK 与板端依赖是否齐全。
  2. **运行推理**：`bash run_ax650.sh <user.wav> [--agent agent.wav] [--summary]`。
  3. **测速 / 导出概率**：追加 `--bench 10` 或 `--dump out.npz`。

```bash
# 可选：检查包完整性
bash setup.sh

# 用户单独说话：打印事件
bash run_ax650.sh samples/input_user.wav --summary

# 用户 + agent 对话（重叠 / barge-in / filler）
bash run_ax650.sh samples/conversation_user.wav --agent samples/conversation_agent.wav --summary

# 测速（10 次完整流式推理）
bash run_ax650.sh samples/input_user.wav --bench 10 --summary
```

Python API：

```python
import sys
sys.path.insert(0, "python")
from euphon_vadr_ax import Listener

listener = Listener("models/euphon-vad-r.axmodel", "models/config.json")
for event in listener.push(user_chunk_16k, agent_chunk_16k):  # float32, 任意长度
    print(event.to_json())
```

## 结果

板端实测事件（AX650N，Python SDK，未做仿真），对比 host FP32 ONNX：核心输出 cosine ≥ 0.998（user_only）/ ≥ 0.988（conversation 主输出），主事件时刻一致。

| 场景 | 用户输入 | Agent 输入 | 板端事件（20 ms 帧流式） | 关键输出 cosine（vad / eot / barge_in） |
|---|---|---|---|---|
| user_only | [▶](samples/input_user.wav) | — | `speech_start(0.66s)` → `speech_end(3.32s)` → `end_of_turn(3.36s, p=0.985)` | 0.9997 / 0.9987 / 0.9992 |
| agent_only | [▶](samples/silence_6s.wav) | [▶](samples/input_agent.wav) | 无事件（agent 仅出声不触发用户 VAD） | 0.971* / 0.9917 / 0.9877 |
| conversation（11.38 s） | [▶](samples/conversation_user.wav) | [▶](samples/conversation_agent.wav) | 3 × `speech_start`、3 × `speech_end`、3 × `end_of_turn`、`barge_in(3.68s)`、`filler(10.68s)` | 0.9998 / 0.9998 / 0.9992 |

\* agent_only 的 vad 概率接近 0（max 0.001），cosine 对近零序列不敏感，绝对误差 mae 0.0004。

> 全部样例事件与耗时由 AX650N 板端生成；重复运行 569 帧输出 max abs diff = 0，事件完全一致。

<a id="speed"></a>
## 推理速度

AX650N 板端实测（Python SDK，`AxEngineExecutionProvider`，模型位于 NFS 路径）；RTF = 耗时 / 音频时长。

| 场景 | 音频 | 帧数 | 模型大小 | 每帧（20 ms） | RTF（耗时/音频） | 加载（NFS 冷/热） |
|---|---:|---:|---:|---:|---:|---:|
| `input_user.wav` | 3.54 s | 177 | 15.17 MiB | 8.98 ms | 0.449 | 4.19 s / 0.65 s |
| `input_agent.wav` | 6.00 s | 300 | 15.17 MiB | 8.86 ms | 0.443 | 0.66 s |
| `conversation` | 11.38 s | 569 | 15.17 MiB | 8.84 ms | 0.442 | 0.58 s |

- 20 ms 帧预算内余量约 11 ms；`RunSyncV2` 约 3.1 ms + 状态回写约 2.7 ms + cache 维护约 1.9 ms + Python 逻辑约 1 ms。
- 量化配置：AX650 / NPU1，激活 U16、权重 S8、输出 U16，MinMax + SmoothQuant，前端 106 节点 FP32，`highest_mix_precision=false`，`compiler.check=0`。

<a id="refs"></a>
## 参考

- 上游模型：https://huggingface.co/tetiai/euphon-vad-r
- [AXERA Platform](https://github.com/AXERA-TECH)
- [Pulsar2 文档](https://pulsar2-docs.readthedocs.io/en/latest/pulsar2/introduction.html)

<a id="license"></a>
## License

模型权重与运行时事件逻辑沿用上游 Apache-2.0；本工程转换 / 部署代码 Apache-2.0。详见 `LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES.md`。
