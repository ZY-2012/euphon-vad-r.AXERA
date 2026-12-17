# Model conversion — Euphon VAD-R → AX650 axmodel

上游：`tetiai/euphon-vad-r`（Apache-2.0，6.52M 参数，20 ms 流式 VAD / 轮次 / barge-in / 附和 / 副语言信号）。
原始 `euphon-vad-r.onnx` 为全静态 shape：46 输入 / 54 输出（`user_chunk`、`agent_chunk` + 44 个显式状态张量，状态输出每帧回灌状态输入）。

最终方案：**AX650 / NPU1，激活 U16、权重 S8、输出 U16，MinMax + SmoothQuant，`highest_mix_precision=false`，`compiler.check=0`（不做仿真，直接上板验证）**。前端 log-mel / pitch 分支强制 FP32，其余 Transformer/注意力 U16/S8。

## 复现

环境：PC 侧 `python3` + `onnx` + `onnxruntime` + `numpy` + `soundfile` + `scipy`；Pulsar2 8.0 独立包（Magnetar 默认 `~/.cache/magnetar/pulsar2/8.0`，不要用 Docker）。

```bash
cd euphon-vad-r.AXERA/model_convert
export PULSAR2_HOME=$HOME/.cache/magnetar/pulsar2/8.0

python3 make_calib.py --frames 128     # 5 场景、128 帧真实语音流式校准 -> build/export/{calib_data,model_meta.json}
python3 make_onnx.py                   # Einsum->Conv2d + Log 动态范围压缩 -> build/export/model.onnx + 对分校验
python3 compile.py --frontend-fp32     # 生成 build/compile/euphon-vad-r.axmodel
cp build/compile/euphon-vad-r.axmodel ../models/euphon-vad-r.axmodel
```

依赖文件：`origin/euphon-vad-r.onnx`（上游原图）、`calib_wavs/user0..5.wav`（6 条 AISHELL-3 16 kHz 说话人音频，训练/验证脚本只用其 128 帧做量化标定）、`frontend_fp32_layers.json`（Pulsar2 优化后前端 106 个节点名，用于精确指定 FP32 层）。

上板对比（板端先跑 `demo.py --dump/--events-out`，再在 host 跑）：

```bash
# 板端
cd /root/huyuan/183_workspace/TTS_Train/vad_quant/euphon-vad-r.AXERA
python3 python/demo.py samples/input_user.wav --dump reports/board.npz --events-out reports/board.json
# host
python3 model_convert/eval_board.py --user samples/input_user.wav \
    --dump reports/board.npz --events reports/board.json
```

## 关键改造与踩坑

### 1. Einsum 不支持 → 改为 Conv2d 投影，注意 NPU stride 对齐

Pulsar2 量化执行器不支持 ONNX `Einsum`：`/logmel/Einsum` 与 `/logmel_1/Einsum` 方程均为 `bft,fm->btm`（`f=201` FFT bin，`m=80` mel filter）。改用等价 Conv2d：输入 `[1,F,T]` → `Transpose(0,2,1)` → `Unsqueeze` 成 `[1,1,T,F]`，Conv 权重 `[M,1,1,F]=fb.T`，核 `1×F`，输出 `[1,M,T,1]` 再 `Squeeze+Transpose` 回 `[1,T,M]`。

- **踩坑 A**：`MatMul` 会被 Pulsar2 融合成 `FullyConnected` 并生成标量 shape `()` 的零 bias，触发 `PassiveParameterQuantizePass` 的 `bias.shape[-1]` `IndexError`。
- **踩坑 B**：曾用广播 `Mul + ReduceSum` 替代 Einsum，ONNX Runtime 对分正常，但 Pulsar2 编译出的前端特征塌缩，概率输出 cosine 仅 0.96–0.97。
- **踩坑 C**：Conv 核宽 201 触发 `AxQuantizedConv ... stride only support 32n bit`；把 F 维 pad 到 208（16 的倍数，Conv 权重尾部补 0）后正常编译。

### 2. log-mel / pitch 前端量化动态范围崩坏 → 前端 FP32 + Log 输入开根号压缩

原始 log-mel 功率谱（Conv 输出平方和）跨度约 `1e-12 ~ 300`，后续 `Add 1e-6 → Log`。直接用 U16 量化中间功率时，一个 scale 覆盖 12 个数量级，安静帧/弱频点全部量化为 0，`Log(0)` 之后 log-mel 特征塌缩，整网概率 eot/barge_in cosine 掉到 0.90–0.97，事件时刻偏移。

解决分两层：

1. `compile.py --frontend-fp32` 把 Pulsar2 优化图中所有 `/logmel*`、`/pitch*` 节点（`frontend_fp32_layers.json`，106 个）设为 `FP32`（含 Conv 权重 FP32）。注意 **Pulsar2 的操作名以优化后的图为准**：直接拿导出 ONNX 的节点名会报 `Op of name(/pitch_1/Concat) doesn't exist in model`（onnxsim 已折叠/重命名）。
2. 即使前端 FP32，`Log` 自身在 AX650 NPU 上只有量化实现（FP32 Log 会拆出 `GraphType.ONNX` 子图，axengine 报 `Failed to get model type` 无法加载）。因此在 `make_onnx.py` 对全部 4 个 `Log` 做恒等改写：

```text
Log(x) = 8 * Log(Sqrt(Sqrt(Sqrt(x))))          # x^(1/8)，x>0
```

将 Log 输入动态范围压缩到约 `0.18 ~ 2.0`（再经 U16 量化），Log 保持 U16 输出；`Mul 8` 放在 FP32 前端内恢复精确自然对数。ONNX Runtime 对分：概率 max abs diff `3e-7`，状态 max abs diff `4.3e-6`。

### 3. 校准集

`make_calib.py` 按官方 runtime 逐 20 ms 帧运行 FP32 ONNX 并回灌 44 个状态，构造 5 条真实语音轨迹（用户单独 / agent 单独 / 重叠 / 另一组重叠 / 轮流，共约 2500 帧），均匀采样 128 帧；输出 46 个 `calib_data/<tensor>.tar.gz`（含 batch 维 float32 `.npy`）。校准帧覆盖 `user_chunk`、`agent_chunk`、历史音频上下文、KV cache、memory 等全部输入。

其他尝试（均不如此方案，保留结论供参考）：

| 方案 | `input_user` 结果 |
|---|---|
| 默认全 U16 MinMax + SmoothQuant，32 帧、128 帧、KL、MSE、关闭 SmoothQuant、weight FP32 | eot/barge_in cosine 0.95–0.98，事件时刻偏移 |
| 上述任一 + 前端 FP32（无 Log 压缩） | 特征仍因 Log 输入量化崩坏，误差基本不变 |
| 前端 FP32 + Log 压缩（最终） | vad/eot/barge_in/vap cosine ≥ 0.998，事件时刻一致 |

### 4. 编译产物

- `target_hardware=AX650`，`npu_mode=NPU1`（试过 NPU2/NPU3，单帧 36–51 MMACs 小图无加速，18.9–19.7 ms/帧 vs 19.5 ms/帧；优化后均以 host I/O 为主）。
- `layer_configs`：`DEFAULT` → `data_type=U16, weight_data_type=S8, output_data_type=U16`；追加 `layer_names=frontend_fp32_layers.json` → `data_type/weight_data_type/output_data_type=FP32`。
- 编译日志 `build/compile/compile.log`：`macs: 50,948,636`，`max_cycle = 3,333,116`，单个 NPU subgraph。

## 板端运行时优化（不是仿真）

默认 `axengine.InferenceSession.run()` 每帧把 54 个输出都拷成新 numpy 数组并逐张量 flush/invalidate cache，实测 ~20 ms/帧（RTF 1.03），且输出行平均 54 次 `np.frombuffer(...).copy()`（10 MB）开销巨大。`python/euphon_vadr_ax/engine.py` 改为：

- 直接访问 `AXEngineSession` 预分配的 `AX_ENGINE_IO_T` 缓冲区地址；
- 音频只 memmove 2×1.28 KB；
- 44 个状态输出 buffer **直接 memmove 到对应状态输入 buffer**，状态永不进入 Python；
- 只把 10 个极小的概率输出拷回 numpy（其余状态用 `AX_ENGINE_RunSyncV2` + cache flush/invalidate 保证一致性）；
- 实测 `RunSyncV2` ~3.1 ms + 状态回写 ~2.7 ms + cache 维护 ~1.9 ms + Python ~1 ms = **8.6–8.9 ms/帧，RTF 0.44**；与标准 `session.run` 逐帧输出完全一致（max diff 0）。

## 文件说明

| 文件 | 作用 |
|---|---|
| `common.py` | 路径、16 kHz 音频加载 |
| `make_calib.py` | 真实语音流式校准采样 → `build/export/calib_data/*.tar.gz` |
| `make_onnx.py` | Einsum→Conv2d、Log 开根号压缩、ORT 对分 |
| `compile.py` | 生成 Pulsar2 配置并编译（`--frontend-fp32` 前端 FP32） |
| `frontend_fp32_layers.json` | Pulsar2 优化图前端节点名列表 |
| `eval_board.py` | 板端 dump vs host FP32 ONNX 精度/事件对比 |
| `origin/` | 上游原始 ONNX 与 config.json |
| `calib_wavs/` | 校准用 6 条 16 kHz 真实语音（AISHELL-3） |
| `build/compile/` | 最终 Pulsar2 配置、编译日志、axmodel 副本（`work/` 已清理，可复现重编） |
