# 性能报告

板端：`root@10.126.29.50`，AX650N（ChipType.MC50，Engine 2.12.0s，Pulsar2 compile 8.0），8 核 ARM，5.9 GB RAM；模型位于 NFS 挂载 `/root/huyuan/183_workspace/TTS_Train/vad_quant/euphon-vad-r.AXERA/models/`。

## 模型

| 项目 | 默认 NPU3 | NPU1 |
|---|---:|---:|
| 文件 | `models/euphon-vad-r.axmodel` | `models/euphon-vad-r_npu1.axmodel` |
| 大小 | 16,254,845 bytes（15.50 MiB） | 15,903,513 bytes（15.17 MiB） |
| sha256 | `ecdd395d...cf62599` | `9988e3b3...5520cd` |
| 编译 | Pulsar2 8.0，`npu_mode=NPU3` | Pulsar2 8.0，`npu_mode=NPU1` |
| 量化配置 | 激活 U16 / 权重 S8 / 输出 U16，MinMax + SmoothQuant，前端 106 节点 FP32，`highest_mix_precision=false`，`compiler.check=0` | 同左 |
| MACs / 帧 | 50,948,636 | 50,948,636 |

## 板端实测（20 ms/帧）

| 场景 | 音频 | 帧数 | C++ NPU3 | C++ NPU1 | Python NPU3 | Python NPU1 |
|---|---:|---:|---:|---:|---:|---:|
| `samples/input_user.wav` | 3.54 s | 177 | 6.83 ms / RTF 0.342 | 7.88 ms / RTF 0.394 | 7.86 ms / RTF 0.393 | 8.81 ms / RTF 0.441 |
| `samples/input_agent.wav` | 6.00 s | 300 | 7.07 ms / RTF 0.354 | 7.91 ms / RTF 0.396 | 7.78 ms / RTF 0.389 | 8.86 ms / RTF 0.443 |
| `conversation` | 11.38 s | 569 | 6.92 ms / RTF 0.346 | 7.54 ms / RTF 0.377 | 7.79 ms / RTF 0.389 | 8.80 ms / RTF 0.440 |

## 说明

- 默认模型为 **NPU3**；NPU3 相比 NPU1，C++ 每帧约快 0.7–1.1 ms（RTF 降低约 0.03–0.05），Python 约快 0.9–1.0 ms。
- C++ 直接使用 `ax_engine`/`ax_sys` 与预分配 I/O buffer；Python SDK 直接操作 `AX_ENGINE_IO_BUFFER_T`，44 个状态张量输出 buffer 直接 memmove 回灌输入 buffer，避免默认 `axengine.InferenceSession.run()` 每帧 20 MB numpy 拷贝开销。
- NPU3 与 NPU1 的输出精度一致（user_only 主输出 cosine ≥ 0.9987，conversation 主输出 cosine ≥ 0.999）。
- 确定性：conversation 重复运行 569 帧输出 max abs diff = 0。
- C++ 交叉编译：`cpp/build_ax650.sh`（g++ 9.2 aarch64，`-O3 -mcpu=cortex-a55`）。
