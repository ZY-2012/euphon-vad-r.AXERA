# RUNONBOARD 报告

- 板子：`root@10.126.29.50` / AX650N（MC50）/ Linux 5.15.73 aarch64 / 8 核 / 5.9 GB
- 挂载：板端 `/root/huyuan/183_workspace` = 宿主 `/ai_data/AX615/hy/workspace`（NFS，10.122.86.183）
- 板端工程路径：`/root/huyuan/183_workspace/TTS_Train/vad_quant/euphon-vad-r.AXERA`
- 运行时：板端 Python 3.10 + `numpy` + `pyaxengine`（`AxEngineExecutionProvider`）
- 编译：Magnetar Pulsar2 8.0 独立包，AX650 / NPU3（默认）与 NPU1，`compiler.check=0`，**未做仿真**
- 模型：单 NPU subgraph；默认 NPU3 `models/euphon-vad-r.axmodel`（15.50 MiB），NPU1 `models/euphon-vad-r_npu1.axmodel`（15.17 MiB）；无 ONNX/CPU fallback（C++ / Python 均端到端 NPU）

## 验证项

1. 模型上传/挂载：工程整体位于 NFS 共享路径，板端直接可见，无需 scp；axmodel MD5 `29304d5a65f23c85543b728cbf20bc99`，sha256 `9988e3b3ec38bddbab8c8167562f8d011aa0ba528ad9a49e18e7bcaeba5520cd`。
2. 板端推理：`python/demo.py` 在 3 个测试场景全部跑通，逐帧输出 10 个头概率，事件 JSON lines 正常。
3. 精度（vs host FP32 ONNX，同状态流式回灌）：
   - user_only：vad cos 0.9997、eot 0.9987、barge_in 0.9992、vap 0.9987；事件时刻一致。
   - agent_only：vad 概率接近 0（mae 0.0004），eot 0.9917、barge_in 0.9877；均无事件，一致。
   - conversation（569 帧）：vad/eot/barge_in/vap cos ≥ 0.999；核心事件（3 speech_start、3 speech_end、3 end_of_turn、1 barge_in、1 filler）时刻完全一致，仅边界 backchannel 1 个差异（host p=0.872 触发，board 略低于阈值）。
4. 速度：Python SDK 8.8 ms/帧，RTF 0.44（20 ms 帧预算内）；冷加载 4.2 s（NFS 首次）/ 热加载 0.6 s。
5. 确定性：conversation 重复两次，所有输出 max abs diff = 0，事件完全一致。

## 板端复现命令

```bash
cd /root/huyuan/183_workspace/TTS_Train/vad_quant/euphon-vad-r.AXERA
bash setup.sh
bash run_ax650.sh samples/input_user.wav --summary
bash run_ax650.sh samples/input_user.wav --bench 10 --summary
bash run_ax650.sh samples/conversation_user.wav --agent samples/conversation_agent.wav --summary
bash run_ax650.sh samples/silence_6s.wav --agent samples/input_agent.wav --summary
```

Host 精度对比（可选）：

```bash
cd model_convert
python3 eval_board.py --user ../samples/input_user.wav \
    --dump ../reports/board.npz --events ../reports/board.json
```

6. C++ 运行时：`bin/euphon_ax650` 在板端跑通 3 个场景，事件与 Python SDK 一致；`input_user` 7.78 ms/帧 RTF 0.389、`conversation` 8.04 ms/帧 RTF 0.402。

7. 默认 NPU3 模型精度与 NPU1 一致；速度：C++ 6.83–7.07 ms/帧（RTF 0.342–0.354），Python 7.78–7.86 ms/帧（RTF 0.389–0.393）。
