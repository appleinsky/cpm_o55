# Ascend 950DT 单路流式语音

这套[流式语音实现](../python/ascend950dt/streaming_speech/)让同一个模型在多次对话之间复用 Flow 和因果 HiFT。每次开始新一轮语音时，只重置与本轮有关的缓存。一个模型实例同时处理一路语音。

## 复测

在现有 950DT 环境中安装与 CANN 匹配的 PyTorch 和 torch_npu，准备 MiniCPM-o 5.5 的完整 assets 目录。测试使用 Python 3.12、PyTorch 2.10、`minicpmo-utils==2.0.7`（含 stepaudio2）、torchaudio、ONNX Runtime、HyperPyYAML、NumPy、SciPy 和 FastAPI。按主 README 准备支持 `setup_cache` 与 `inference_chunks` 的 sglang-omni，并让 `sglang_omni` 可导入。运行前将 MODEL_DIR 指向本地模型目录，在 ASCEND_RT_VISIBLE_DEVICES 里选一张可用卡。进程使用逻辑设备 0。

```bash
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
python -m unittest -v ascend950dt.streaming_speech.test_streaming
python -m ascend950dt.streaming_speech.check_hift "$MODEL_DIR/assets/token2wav_causal_vocoder"
python -m ascend950dt.streaming_speech.check_stream "$MODEL_DIR"
```

- `check_hift` 用同一组随机 mel 和同一份权重逐段比较 CPU 和 NPU。检查频谱正逆变换、长度、有限值和波形余弦相似度。连续跑两轮，中间重置缓存。
- `check_stream` 用真实 Flow 和 HiFT 权重，按 10、5、10 步依次合成。每轮 125 个合成语音 token，25 个一组，非末段附 3 个前瞻 token。每轮预期 123840 个采样点，包含开头的静音填充。该检查覆盖缓存裁剪、末尾刷新和重复初始化。
- 一次 950DT 复测中，固定随机种子的 12 段波形最低余弦相似度约 0.99999。第二轮每段 HiFT 约 9 ms。该耗时只覆盖声码器，用户实际等待还包括输入、推理、网络和播放缓冲。合成输入无法衡量真人听感或抢答率。

## 接入已有的单路服务

```python
from pathlib import Path
import torch
import torch_npu
from ascend950dt.streaming_speech import speech
from ascend950dt.streaming_speech.hift_npu import configure_fp32
from ascend950dt.streaming_speech.session import wrap_synthesis

torch.npu.set_device(0)
torch.npu.set_compile_mode(jit_compile=False)
torch.npu.config.allow_internal_format = False
configure_fp32()
# model 为已加载的 MiniCPM-o 5.5 实例，model_dir 为权重目录。
model.init_tts(model_dir=str(Path(model_dir) / "assets/token2wav_causal_vocoder"))
backend.voice_stats = speech.enable(model, model_dir)
# fc 指向该模型实现使用的 cap_fc_duplex 模块。
fc.synthesize_tts_unit = wrap_synthesis(fc.synthesize_tts_unit)
```

在进程启动阶段调用一次。为避免 HF32 舍入误差影响跨段相位，`configure_fp32()` 在进程范围关闭卷积和矩阵乘法的 HF32。它可能影响其他模型的性能，按需显式启用。Flow 使用 BF16 和融合 QKV，保留参考音色及最近 100 帧的历史。HiFT 使用 FP32，在 NPU 上完成 F0、连续激励、卷积和实数矩阵频谱变换。CPU 仍处理参考音频预处理和最终 PCM 封装。

`enable` 替换该实例的流式 Token2wav 组件并预热中文参考音色。后续双工初始化复用相同 tokenizer，避免普通会话初始化后加速组件丢失。每轮仍需通过原有 `set_stream_cache` 重置流状态。更换声码器或并发运行多路语音需要独立实例。末段生成上限从默认 26 放宽到 76，模型仍可提前结束。可观察 `voice_stats` 中的 `tts_reuses`、`chunks`、`flow_ms` 和 `hift_ms`。
