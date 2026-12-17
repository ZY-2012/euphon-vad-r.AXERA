# 性能报告

板端：`root@10.126.29.50`，AX650N（ChipType.MC50，Engine 2.12.0s，Pulsar2 compile 8.0），8 核 ARM，5.9 GB RAM；模型位于 NFS 挂载 `/root/huyuan/183_workspace/TTS_Train/vad_quant/euphon-vad-r.AXERA/models/euphon-vad-r.axmodel`。

## 单模型指标

| 项目 | 值 |
|---|---:|
| 输入 | 46：user_chunk[1,320] + agent_chunk[1,320] + 44 个状态张量 |
| 输出 | 54：10 个概率头 + 44 个状态张量 |
| 参数量（原始模型） | 6.52 M |
| 模型大小 | 15,903,513 bytes（15.17 MiB） |
| MACs / 帧 | 50,948,636（compile log） |
| NPU 调度 max_cycle | 3,333,116（compile log） |
| 量化配置 | AX650 / NPU1，U16 激活 + S8 权重 + U16 输出，MinMax + SmoothQuant，前端 106 节点 FP32，`highest_mix_precision=false`，`compiler.check=0` |

## 板端 Python SDK 耗时（`python/demo.py --bench`，输出 20 ms/帧）

| 场景 | 音频时长 | 帧数 | 加载（NFS） | 耗时/帧 | RTF |
|---|---:|---:|---:|---:|---:|
| `samples/input_user.wav` | 3.54 s | 177 | 4.19 s（首次/冷） | 8.98 ms | 0.449 |
| `samples/input_agent.wav` | 6.00 s | 300 | 0.66 s（热） | 8.86 ms | 0.443 |
| `conversation` | 11.38 s | 569 | 0.58 s（热） | 8.84 ms | 0.442 |

稳态拆分（板上 100 次循环微基准）：

| 阶段 | 耗时/帧 |
|---|---:|
| `AX_ENGINE_RunSyncV2`（NPU 计算） | ~3.1 ms |
| 状态输出 buffer → 状态输入 buffer memmove（~10 MB） | ~2.7 ms |
| 输入 flush + 输出 invalidate（46+54 buffer） | ~1.9 ms |
| Python 事件逻辑 + 音频/头输出拷贝 | ~1.0 ms |
| **合计** | **~8.7 ms** |

对比：直接用 `axengine.InferenceSession.run()` 每帧会为 54 个输出创建 numpy 拷贝、逐张量 cache 操作，实测 ~20 ms/帧（RTF 1.03）；自研直接 I/O buffer 引擎与标准 `session.run` 输出逐帧完全一致（max diff 0）。

20 ms 帧周期余量约 11 ms，满足实时流式（50 帧/秒）；Python SDK 即可实时运行。

## C++ SDK（`bin/euphon_ax650`）

| 场景 | 音频 | 帧数 | 每帧 | RTF |
|---|---:|---:|---:|---:|
| `samples/input_user.wav` | 3.54 s | 177 | 7.78 ms | 0.389 |
| `samples/input_agent.wav` | 6.00 s | 300 | 7.81 ms | 0.391 |
| `conversation` | 11.38 s | 569 | 8.04 ms | 0.402 |

C++（g++ 9.2 aarch64，`-O3`，`-mcpu=cortex-a55`）直接使用 `ax_engine`/`ax_sys` 与预分配 I/O buffer，事件输出与 Python SDK 完全一致；交叉编译脚本 `cpp/build_ax650.sh`。
