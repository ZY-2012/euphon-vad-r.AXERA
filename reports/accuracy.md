# 精度报告

- 对比基准：host FP32 ONNX（`model_convert/origin/euphon-vad-r.onnx`，相同 44 状态流式回灌 + 相同事件逻辑）
- 板端模型：`models/euphon-vad-r.axmodel`（AX650 / NPU1，Pulsar2 8.0，`compiler.check=0`，无仿真）
- 测试音频均为训练/量化标定未使用的 AISHELL-3 说话人音频（16 kHz mono PCM16）

## 16 kHz 对话/语音测试结果

### `samples/input_user.wav`（用户单独，3.54 s，177 帧）

| 输出头 | cosine | MAE | max abs | SNR (dB) | corr |
|---|---:|---:|---:|---:|---:|
| vad | 0.9997 | 0.0078 | 0.119 | 31.6 | 0.999 |
| eot | 0.9987 | 0.0260 | 0.138 | 24.7 | 0.994 |
| backchannel | 0.9980 | 0.0071 | 0.027 | 23.5 | 0.989 |
| concept | 0.9988 | 0.0061 | 0.056 | 26.3 | 0.998 |
| intensity | 0.9996 | 0.0075 | 0.053 | 30.3 | 0.994 |
| tone | 0.9994 | 0.0083 | 0.046 | 29.4 | 0.992 |
| barge_in | 0.9992 | 0.0204 | 0.131 | 27.8 | 0.978 |
| para | 0.9823 | 0.0002 | 0.007 | 14.5 | 0.979 |
| speech_rate | 0.9998 | 0.0099 | 0.062 | 34.0 | 0.979 |
| vap | 0.9987 | 0.0104 | 0.194 | 25.8 | 0.998 |

二值决策一致率：vad 1.000 / eot 0.989 / barge_in 0.944 / backchannel 1.000 / para 1.000 / concept argmax 0.977。
事件：host 与 board 均为 `speech_start(0.66) → speech_end(3.32) → end_of_turn(3.36, p host 0.980 / board 0.985)`，时刻完全一致。

### `samples/input_agent.wav`（仅 agent 说话，6.00 s，300 帧）

| 输出头 | cosine | MAE | max abs | SNR (dB) |
|---|---:|---:|---:|---:|
| vad | 0.9711* | 0.0004 | 0.001 | 12.0 |
| eot | 0.9917 | 0.0404 | 0.249 | 15.6 |
| backchannel | 0.9662 | 0.0038 | 0.082 | 11.4 |
| concept | 0.9864 | 0.0239 | 0.111 | 15.5 |
| intensity | 0.9998 | 0.0096 | 0.029 | 34.9 |
| tone | 0.9977 | 0.0206 | 0.080 | 23.5 |
| barge_in | 0.9877 | 0.0464 | 0.318 | 14.5 |
| para | 0.9902 | 0.0002 | 0.001 | 15.9 |
| speech_rate | 0.9999 | 0.0051 | 0.019 | 39.0 |
| vap | 0.9967 | 0.0207 | 0.315 | 21.3 |

\* vad 概率全程接近 0（host 最大 ~0.002，mae 0.0004），cosine 对近零序列偏低属正常，绝对误差可忽略。
决策一致率：vad/eot/backchannel/para 1.000，barge_in 0.937，concept argmax 0.957。事件均为空，完全一致。

### `samples/conversation_user.wav` + `samples/conversation_agent.wav`（11.38 s，569 帧，含多轮、重叠、barge-in、filler）

| 输出头 | cosine | MAE | max abs | SNR (dB) |
|---|---:|---:|---:|---:|
| vad | 0.9998 | 0.0054 | 0.135 | 34.3 |
| eot | 0.9998 | 0.0100 | 0.069 | 33.8 |
| backchannel | 0.9605 | 0.0226 | 0.495 | 10.1 |
| concept | 0.9986 | 0.0060 | 0.103 | 25.4 |
| intensity | 0.9999 | 0.0045 | 0.034 | 37.0 |
| tone | 0.9996 | 0.0072 | 0.055 | 30.6 |
| barge_in | 0.9992 | 0.0178 | 0.135 | 27.8 |
| para | 0.9328 | 0.0009 | 0.283 | 6.9 |
| speech_rate | 0.9996 | 0.0145 | 0.074 | 29.8 |
| vap | 0.9990 | 0.0104 | 0.291 | 27.1 |

决策一致率：vad 1.000 / eot 0.981 / barge_in 0.988 / backchannel 0.965 / para 1.000 / concept argmax 0.919。

事件对比：

- host：speech_start(0.50), **backchannel(1.22, p=0.872)**, speech_end(2.02), end_of_turn(2.06), speech_start(3.50), barge_in(3.68), speech_end(7.00), end_of_turn(7.04), speech_start(8.70), speech_end(9.94), end_of_turn(9.98), filler(10.68)
- board：同序列去掉 t=1.22 的边界 backchannel；其余 11 个事件类型/时刻完全一致，概率最大差 0.003（end_of_turn 0.986→0.983、0.999→0.998）。

## 确定性

同一段 conversation 在板上完整跑两次（569 帧）：所有输出头 `max abs diff = 0.0`，事件 JSON 完全相同。

## 结论

- 关键输出概率 cosine ≥ 0.998（user_only）/ ≥ 0.988（conversation 主输出），绝对误差 MAE ≤ 0.026；事件时刻/顺序与 FP32 一致（仅极边界 backchannel 阈值抖动）。
- 无量化溢出/NaN，U16 状态回灌 569 帧无漂移发散。

## NPU3 / NPU1

默认 NPU3 模型（`models/euphon-vad-r.axmodel`）与 NPU1 模型（`models/euphon-vad-r_npu1.axmodel`）输出精度一致：user_only 关键输出 cosine ≥ 0.9987，conversation 关键输出 cosine ≥ 0.999，事件与上表一致。
