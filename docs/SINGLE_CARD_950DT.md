# MiniCPM-o 5.5 单卡服务

在一张 Ascend 950DT 上，可以一边语音对话，一边让模型处理一个后台文字请求。两个端口由同一个进程监听，模型权重只加载一次。两类请求各有独立的上下文。

如果你想了解对话变长后每轮推理要花多久，可以看[短上下文与 32K 的对照测试](BENCHMARK_32K_950DT.md)。这里的服务同时接收一路语音和一个文字任务。

## 运行条件

使用 96 GB Ascend 950DT 和 CANN 9.2.2，提前装好相互匹配的 PyTorch、torch_npu 与 torchaudio。验证环境为 Python 3.12 和 PyTorch 2.10。准备主 README 所述的 sglang-omni Token2Wav 组件，使 `sglang_omni` 在当前环境可导入。模型初始化会执行本地模型目录中的 Python 文件，请只使用可信的 MiniCPM-o 5.5 快照，保留模型实现、处理器、分片索引、全部权重、`chat_template.jinja` 和 `assets`。

服务依赖 `minicpmo-utils==2.0.7` 的内部接口。在现有 NPU 环境安装应用依赖前，检查解析结果，避免替换适配 CANN 的 PyTorch。以下是测试使用的主要版本。

| 组件 | 版本 |
| --- | --- |
| minicpmo-utils / transformers / accelerate | 2.0.7 / 5.27.1 / 1.16.0 |
| FastAPI / uvicorn / websockets | 0.170.3 / 0.58.0 / 17.4 |
| NumPy / SciPy / ONNX Runtime | 2.4.6 / 1.18.1 / 1.21.0 |

还需 safetensors、librosa、soundfile、onnx、hyperpyyaml 和 jsonschema。内核构建需要 bisheng 及 CANN 环境变量。

## 编译与启动

在仓库根目录运行。将 `MODEL_DIR` 改为本地快照目录，`ASCEND_RT_VISIBLE_DEVICES` 只填一张空闲卡的物理编号。进程内始终使用逻辑设备 0。

```bash
bash kernels/build_kernels.sh 950dt
export MODEL_DIR=/path/to/MiniCPM-o-5_5
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
python -m ascend950dt.single_card.serve --model-dir "$MODEL_DIR" \
  --kernel-dir "$PWD/build" --text-port 18000 --voice-port 18001
```

前台单进程运行，用 Ctrl+C 停止。不要额外启动多个 Uvicorn worker，否则会重复加载权重。服务仅绑定 IPv4 回环地址，未配置外部认证。远程使用时请用可信隧道，避免把端口直接暴露给公网。

## 验证

在同一 Python 环境的另一个终端切换至仓库根目录，等两个端口的 `/health` 都返回 `loaded=true`，并确认 PID、物理卡号相同。启动期间需要加载分片、转换权重并预热。

```bash
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
curl -fsS http://127.0.0.1:18000/health
curl -fsS http://127.0.0.1:18001/health
python -m unittest -v ascend950dt.single_card.test_single_card ascend950dt.streaming_speech.test_streaming
python -m ascend950dt.single_card.smoke --text-port 18000 --voice-port 18001
curl -fsS http://127.0.0.1:18001/omok
```

集成测试要求两路空闲。它向标准实时接口发送文字事件和静音帧，同时发起后台文字生成，检查两路占用重叠、音频和文字返回、加速组件仍在以及会话结束后两路释放。测试不使用麦克风或真实桌面内容。

| 接口 | 用途 |
| --- | --- |
| `/v1/realtime` | 标准全双工 WebSocket，支持语音及多模态输入 |
| `/v1/chat/completions` | 后台文字和函数调用，贪心解码。开启 stream 时在生成结束后以 SSE 格式返回完整结果 |
| `/health` | 进程、设备、加载状态和两类请求占用 |
| `/omok` | 当前上下文、累计 token、窗口滚动次数、文字统计及 Flow/HiFT 分段耗时 |

## 资源与行为

- Thinker 和 Talker 复用现有 OMOK 权重打包与内核调用。工作区保留 Cube 所需的填充，KV 和递归状态按单路分配。后台文字任务另有独立的 Thinker 工作区、KV、卷积、递归状态、旋转位置表和 tokenizer。
- 预填充会读取已有的注意力历史，延续卷积和递归状态。实时窗口为 32768 token，接近容量时尽量沿输入单元边界移出早期内容，保留系统前缀和近期数据。早期细节可能遗失。文字请求独立检查上下文长度。
- 标准实时连接连续 300 秒无输入会释放。第二个并发文字请求返回 HTTP 429。客户端断开后，文字槽保留至后台工作线程实际完成。两个任务仍共享算力，长文字请求可能增加语音延迟。
- 服务启用 [FP32 HiFT 与 BF16 Flow](STREAMING_SPEECH_950DT.md) 并复用预热后的声码器。原有批量性能基准测量不同的工作负载，不能据此推算服务的并发会话数。
