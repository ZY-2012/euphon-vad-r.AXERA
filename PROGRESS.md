# Euphon VAD-R AX650 量化进度（2026-12-17）

## 目标
Magnetar/Pulsar2 量化 Euphon VAD-R（6.52M 参数流式 VAD/轮次/附和模型），AX650N 板端真实推理（不做仿真）。

## 已完成

- **ONNX 改写**（`model_convert/make_onnx.py`）：
  - 2 个 `Einsum(bft,fm->btm)` → Conv2d 投影（F 维 201→pad 208，解决 NPU stride 32n bit 限制）；
  - 4 个 `Log` → `8·Log(Sqrt³(x))` 动态范围压缩，解决 log-mel 功率 U16 量化塌缩；
  - host FP32 ONNX 对分：概率 max abs diff 3e-7、状态 4.3e-6。
- **校准**（`make_calib.py`）：真实 AISHELL-3 16 kHz 语音，5 种用户/agent 场景流式状态回灌，采样 128 帧，46 个输入各自 tar.gz。
- **编译**（`compile.py --frontend-fp32`）：Pulsar2 8.0 / AX650 / NPU1，U16 激活 + S8 权重 + U16 输出，MinMax + SmoothQuant，前端 106 节点 FP32，`highest_mix_precision=false`，`compiler.check=0`；单 NPU subgraph，50.9 MMACs/帧，15.17 MiB axmodel。
- **Python SDK**（`python/euphon_vadr_ax`）：numpy + pyaxengine，直接操作 `AX_ENGINE_IO_BUFFER_T`，44 状态 buffer 直接 memmove 回灌，不复拷 numpy；8.8 ms/帧、RTF 0.44；与标准 `session.run` 逐帧输出一致。
- **板端验证**（`root@10.126.29.50`，NFS 挂载 `/root/huyuan/183_workspace/TTS_Train/vad_quant/euphon-vad-r.AXERA`）：
  - user_only：vad/eot/barge_in/vap cos 0.9997/0.9987/0.9992/0.9987，事件时刻一致；
  - agent_only：无事件，eot 0.9917、barge_in 0.9877；
  - conversation（11.4s，569 帧）：vad/eot/barge_in/vap cos ≥ 0.999，核心事件 11 个完全一致（仅 1 个边界 backchannel 差异）；
  - 确定性：重复运行 max abs diff 0。

## 关键结论（供后续模型复用）

1. Pulsar2 量化前端动态范围大的特征（功率谱）必须保持 FP32；仅设前端 op FP32 还不够，其下游 `Log` 若 U16，输入边界量化仍会清零弱频点 —— 需压缩 `Log` 输入动态范围（开根号）或改写。
2. AX650 NPU 不支持 FP32 `AxLog`（会拆出 ONNX 子图，axengine 加载失败）；用 `Log(x)=8·Log(x^(1/8))` 保留 U16 `Log` 并通过 U16 精度验证。
3. Pulsar2 `Einsum` 不支持、`MatMul`→`FullyConnected` 标量 bias 崩溃、Conv 宽度须 32n bit 对齐（201→208）均已在 `make_onnx.py` 绕过。
4. 多状态大模型（每帧 ~10 MB 状态输入+输出）不要用默认 `axengine.InferenceSession.run()`（54 输出逐张量拷贝 ~20 ms/帧，RTF 1.03）；直接操作 `_io` buffer + 状态 memmove 降到 8.8 ms/帧。
5. 校准 MinMax 需覆盖幅度峰值：最初 32 帧采样不足导致 6x 截断，扩到 128 帧并均匀跨 5 场景后解决。

## 产物路径

- 工程：`/ai_data/AX615/hy/workspace/TTS_Train/vad_quant/euphon-vad-r.AXERA`
- 板端 NFS：`/root/huyuan/183_workspace/TTS_Train/vad_quant/euphon-vad-r.AXERA`
- 模型：`models/euphon-vad-r.axmodel`（sha256 `9988e3b3...5520cd`）
- 板端运行：`bash run_ax650.sh samples/input_user.wav --summary`
