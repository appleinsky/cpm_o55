# MiniCPM-o 5.5 Full-Duplex Streaming Optimization on Ascend 950PR & 950DT

[![Platform](https://img.shields.io/badge/NPU-Ascend%20950PR%20%2F%20950DT-red)]()
[![ISA](https://img.shields.io/badge/ISA-DaVinci%20v5%20(dav--3510)-blue)]()
[![CANN](https://img.shields.io/badge/CANN-9.2.2-green)]()
[![Precision](https://img.shields.io/badge/Cube-Native%20HiF8%20%2F%20FP8-orange)]()

950DT 使用指南 · [单卡部署](docs/SINGLE_CARD_950DT.md) · [流式语音](docs/STREAMING_SPEECH_950DT.md) · [32K 上下文测试](docs/BENCHMARK_32K_950DT.md)

本仓库完整开源了 **MiniCPM-o 5.5**（VPM + APM + 40L 35B-A3B Hybrid GDN/FA MoE Thinker + 20L Llama Talker + Token2Wav Causal Flow/HiFT + DSpark 5L）在 **华为昇腾 950PR (`Ascend950PR_9579`)** 与 **昇腾 950DT (`Ascend950DT_9582`, 单卡 & 双卡 DP=2)** 平台上的**全双工实时流式推理（严格串行 `RTF < 1.0`）极限性能优化实现**。

通过手写 **`dav-3510` 原生 `16×32×16` Cube HiFloat8 OMOK 持久巨型核**、**单份零拷贝 HiF8 共享权重 + 原生 CANN 9.2 `npu_chunk_gated_delta_rule` (CGDR) Prefill**、**950PR / 950DT 差异化 Roofline 定制（`28→32 AIC`、`BM=64`、`HiF8 VPM`、`L2 友好 Flow 微批`）** 以及复用 **`sglang-omni` / `vllm-omni` / `llama.cpp-omni`** 的 0-Day Omni 流式缓存特性，实现：

- **1× Ascend 950PR (`128 GB HiBL 1.0`)**：全双工 `RTF < 1.0` 并发从 Eager 基线 **`0 → 64 路`**（官方 `Flow n=10`，`951.2 ms`）与 **`68 路`**（快速双工 `Flow n=5`，`970.5 ms`）；单流低至 **`144.1 ms` (`25.0×`)**；全模型+DSpark 常驻显存由 `66.5 GB → 44.4 GB`。
- **1× Ascend 950DT (`96 GB HiZQ 2.0 @ 4.22 TB/s`)**：全双工 `RTF < 1.0` 并发跃升至 **`92 路`**（官方 `Flow n=10`，`954.3 ms`）与 **`100 路`**（快速双工 `Flow n=5`，`966.9 ms`）；Thinker 单流解码 **`3.78 ms/tok` (`264.6 tok/s`, `115.0×` vs Eager)**，单卡非投机峰值 **`4,745.4 tok/s`**（`B=128`）。
- **2× Ascend 950DT (`DP=2` 双卡 NUMA 亲和并行)**：全双工 `RTF < 1.0` 并发突破 **`184 路`**（官方 `Flow n=10`，`954.3 ms`，**99.8% 线性扩展**）与 **`200 路`**（快速双工 `Flow n=5`，`966.9 ms`）；双卡 Thinker 非投机峰值 **`9,433.3 tok/s`**（`B=256`，**99.4% 线性扩展**）。

---

## 一、 全平台核心性能总览（100% 真权重实测）

| 核心指标 | Eager BF16 基线 (950PR / 950DT) | 1× 950PR Round 1 (W8A16 OMOK) | **1× 950PR Round 2 (Cube HiF8 + Omni)** | **1× 950DT (32-AIC BM=64 定制)** | **2× 950DT (`DP=2` 硬栅栏并行)** |
|---|---:|---:|---:|---:|---:|
| **硬件规格 (AIC/AIV, HBM, HiF8 峰)** | — | 28/56, 1.45TB/s, 757T | 28/56, 1.45TB/s, 757T | **32/64, 4.22TB/s, 865T** | **64/128, 8.45TB/s, 1,730T** |
| **官方 `Flow n=10` 最大并发 (`RTF<1`)** | `0` / `0` | `48` (`984.2 ms`) | **`64`** (`951.2 ms`, `RTF=0.951`) | **`92`** (`954.3 ms`, `RTF=0.954`) | **`184 路`** (`954.3 ms`, `RTF=0.954`) |
| **快速双工 `Flow n=5` 最大并发 (`RTF<1`)** | `0` / `0` | `48` (`908.3 ms`) | **`68`** (`970.5 ms`, `RTF=0.970`) | **`100`** (`966.9 ms`, `RTF=0.967`) | **`200 路`** (`966.9 ms`, `RTF=0.967`) |
| **`B=1` 单流 1s 轮延迟 (`n=10` / `n=5`)** | `3609` / `6666 ms` | `184.1 / 161.2 ms` | **`144.1 / 119.7 ms`** (`25.0×`) | **`163.0 / 120.8 ms`** (`40.9×`) | `B=2`: **`163.0 / 120.8 ms`** |
| **`B=64` 同并发延迟 (`n=10` / `n=5`)** | OOM / FAIL | `1281.0 / 1184.7 ms` | **`951.2 / 892.0 ms`** | **`712.6 / 649.6 ms`** (`1.34×` PR) | `B=128`: **`711.3 / 647.2 ms`** |
| **Thinker 40L 单流 TPOT (`B=1`)** | `265.9` / `434.6 ms` | `6.93 ms` (`144.3 t/s`) | **`4.89 ms`** (`204.5 tok/s`) | **`3.78 ms`** (`264.6 tok/s`, `115×`) | — |
| **Thinker 40L 非投机峰值吞吐** | — | — | `2,794.6 tok/s` (`B=80`) | **`4,745.4 tok/s`** (`B=128`) | **`9,433.3 tok/s`** (`B=256`) |
| **单工 DSpark 5L (`B=1` / `B=5`)** | — | `368–491 t/s` (`B=1`) | **`406–541` / `944–1,258 t/s`** | — | — |
| **常驻稳态显存（全模型 + 全 Cache）** | `>70 GB` | `66.48 GB` (`B≤64`) | **`44.44 GB`** (`B≤80`) | **`48.42 GB / 96 GB`** (`B≤144`) | **`48.42 GB / 卡`** |

---

## 二、 端到端全双工流水线架构

```mermaid
flowchart LR
    IN["1s 多模态输入<br/>Video 448×448 + Audio 1s Mel"] --> S1
    subgraph S1["Stage 1: Perception (VPM + APM)"]
        VPM["VPM 27L Batched SDPA<br/>950PR: BF16 无损<br/>950DT: Cube HiF8 (-15.7ms, cos=0.9999)"]
        APM["APM + Resampler + Pooler"]
    end
    S1 --> S2P
    subgraph S2["Stage 2: Thinker 40L (30 GDN + 10 FA + 40×256 MoE) — 单份 33.5 GB HiF8 零拷贝共享"]
        S2P["Prefill (T=88/流)<br/>Zero-Copy HiF8 Dense (789T) & MoE GMM (342T)<br/>+ 原生 CANN 9.2 npu_chunk_gated_delta_rule"]
        S2D["Decode (10 tok/流) — 1次持久 Kernel Launch!<br/>OMOK MegaKernel (__mix__(1,2))<br/>950PR: 28 AIC / 56 AIV | 950DT: 32 AIC / 64 AIV + BM=64"]
        S2P -->|"共享 GDN/KV Cache + 单份 HiF8 权重"| S2D
    end
    S2 --> S3
    subgraph S3["Stage 3: Talker 20L Llama (25 音频码/s)"]
        TK["OMOK 20L×25步 单次 Launch 无损 BF16<br/>950PR: 28 AIC | 950DT: 32 AIC (100/100 精确一致)"]
    end
    S3 --> S4
    subgraph S4["Stage 4: Token2Wav (sglang-omni 0-Day 流式复用)"]
        FL["Causal Flow DiT<br/>setup_cache + inference_chunks + 16× fused_qkv<br/>950DT: B>112 自动 L2 友好微批切分"]
        HF["Causal HiFT Vocoder -> 24 kHz 波形 (24,000 samples)"]
        FL --> HF
    end
```

---

## 三、 仓库目录结构

```text
cpm_o55/
├── README.md                                 # 项目总览、核心性能对比与快速上手指南
├── docs/
│   ├── ARCHITECTURE_AND_OPTIMIZATION.md      # 深度微架构解析、dav-3510 HiF8/FP8 编程指南与 0-Day Omni 复用详解
│   └── BENCHMARK_REPORT.md                   # 950PR / 950DT 完整端到端性能、Roofline 与全阶段真权重精度报告
├── kernels/
│   ├── build_kernels.sh                      # BiSheng (--npu-arch=dav-3510) 一键编译脚本
│   ├── common/
│   │   └── test_cube_hif8_fp8.cce            # dav-3510 Cube HiF8 / FP8_E4M3 & AIV SIMD PK4_B32 原语验证
│   ├── ascend950pr/                          # 28 AIC / 56 AIV (Ascend950PR_9579) 专属 OMOK 巨型核
│   │   ├── omok_thinker_40l_hif8.cce         # Round 2 生产版: Native Cube HiF8 Thinker 40L (B<=80)
│   │   ├── omok_thinker_40l_w8a16.cce        # Round 1 对照版: W8A16 C+2V 软件反量化 Thinker 40L
│   │   ├── omok_thinker_40l.cce              # BF16 无损对照版 Thinker 40L
│   │   ├── omok_talker_20l.cce               # 生产版: 无损 BF16 Talker 20L×25步 (100/100 精确)
│   │   └── omok_talker_20l_hif8.cce          # 实验版: Native Cube HiF8 Talker 20L
│   └── ascend950dt/                          # 32 AIC / 64 AIV (Ascend950DT_9582) 专属 OMOK 巨型核
│       ├── omok_thinker_40l_hif8_950dt.cce   # 32 AIC / 64 AIV + BM=64 + 虚拟专家切片 Thinker 40L (B<=256)
│       └── omok_talker_20l_950dt.cce         # 32 AIC / 64 AIV 无损 BF16 Talker 20L (W_o BN=16 满核)
├── python/
│   ├── t2w_loader.py                         # Token2Wav Flow/HiFT 模型加载器（对接 sglang-omni token2wav 组件）
│   ├── ascend950pr/
│   │   ├── bench_e2e_hif8_omni.py            # 950PR Round 2 全双工 E2E (B=1..80) + 精度验证 + DSpark 5L
│   │   ├── bench_e2e_clean.py                # 950PR Round 1 W8A16 OMOK 对照压测
│   │   ├── test_omok_thinker_hif8.py         # 950PR Thinker HiF8 OMOK 独立精度 & 吞吐扫描
│   │   ├── test_omok_talker_hif8.py          # 950PR Talker HiF8 OMOK 独立测试
│   │   └── test_stage3_hif8_omni.py          # VPM / Flow Chunk / HiF8 / FP8 消融实验
│   ├── ascend950dt/
│   │   ├── bench_950dt_dp2_and_1card.py      # 950DT 单卡 & 双卡 DP=2 统一生产引擎（NUMA 绑核 + L2 微批）
│   │   ├── bench_e2e_950dt_1card.py          # 950DT Eager 基线 + 全阶段精度套件 + OMOK B=1..144 扫描
│   │   ├── probe_950dt_roofline.py           # 950DT HiZQ 2.0 / HiF8 / FP8 / MoE GMM / CGDR Roofline 标定
│   │   └── test_stage3_950dt.py              # 950DT 32-AIC Talker + VPM BF16/HiF8/FP8 + Flow L2 拐点测试
│   └── tools/
│       ├── check_hif8_transpose.py           # 零拷贝 HiF8 Dense / MoE GMM 转置验证
│       ├── verify_prefill_cgdr_hif8.py       # Single-Copy HiF8 + 原生 CGDR Prefill 验证与拆解
│       └── test_cube_hif8_fp8.py             # Cube HiF8 / FP8_E4M3 硬件原语端到端校验
└── results/
    ├── ascend950pr/                          # 950PR 原始 JSON 实测归档
    └── ascend950dt/                          # 950DT 单卡 & 双卡 DP=2 原始 JSON 实测归档
```

---

## 四、 快速编译与运行指南

### 1. 环境依赖
- **硬件**：Ascend 950PR (`Ascend950PR_9579`) 或 Ascend 950DT (`Ascend950DT_9582`, 单卡/双卡)
- **软件栈**：CANN `9.2.2+`（含 `bisheng` 支持 `--npu-arch=dav-3510`）、PyTorch `2.x` + `torch_npu`（支持 `torch_npu.hifloat8` 与 `torch_npu.npu_chunk_gated_delta_rule`）、`transformers`、`safetensors`
- **模型权重**：`MiniCPM-o-5_5`（含 `assets/token2wav_causal_vocoder`）及可选 `MiniCPM-o-5_5-VL-only-DSpark`
- **Token2Wav 组件**：复用 [`sglang-omni`](https://github.com/sgl-project/sglang-omni) 中的 `sglang_omni.models.minicpm_o.components.token2wav`（支持 `setup_cache`、`inference_chunks` 与 DiT `enable_fused_qkv`）。

### 2. 一键编译 OMOK 巨型核

```bash
# 仅编译 950PR (28 AIC / 56 AIV)
bash kernels/build_kernels.sh 950pr

# 仅编译 950DT (32 AIC / 64 AIV)
bash kernels/build_kernels.sh 950dt

# 全部编译（产物输出至 build/）
bash kernels/build_kernels.sh all
```

### 3. 运行端到端基准测试

#### Ascend 950PR（单卡）
```bash
# 按需修改脚本顶部 MODEL_DIR / DSPARK_DIR / .so 路径
TASK_QUEUE_ENABLE=2 CPU_AFFINITY_CONF=1 OMP_NUM_THREADS=4 \
  python python/ascend950pr/bench_e2e_hif8_omni.py
```

#### Ascend 950DT（单卡 & 双卡 DP=2，Kunpeng 950 务必启用 NUMA 绑核！）
```bash
# 1× 950DT 单卡 B = 1..128 全双工压测（绑定 NPU0 本地 NUMA CPU 288-335）
TASK_QUEUE_ENABLE=2 CPU_AFFINITY_CONF=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  taskset -c 288-335 python python/ascend950dt/bench_950dt_dp2_and_1card.py --mode 1card

# 2× 950DT 双卡 DP=2 并行压测（进程内部自动分别绑定 NPU0->288-335, NPU1->336-383）
TASK_QUEUE_ENABLE=2 CPU_AFFINITY_CONF=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python python/ascend950dt/bench_950dt_dp2_and_1card.py --mode 2card
```

---

## 五、 深度技术文档导航

- **[架构设计与极致优化详解 (`docs/ARCHITECTURE_AND_OPTIMIZATION.md`)](docs/ARCHITECTURE_AND_OPTIMIZATION.md)**：深入剖析 950PR vs 950DT 微架构 Roofline 迁移、`dav-3510` 原生 Cube HiF8/FP8 与 AIV SIMD `PK4_B32` 指令写法、OMOK 持久核流水线、`BM=64` 与虚拟专家切片、原生 CGDR Prefill、0-Day Omni 流式缓存复用及 Kunpeng 950 NUMA 调优实战。
- **[完整性能与精度基准报告 (`docs/BENCHMARK_REPORT.md`)](docs/BENCHMARK_REPORT.md)**：收录 950PR（Round 1 / Round 2 / DSpark）与 950DT（单卡 / 双卡 DP=2 / 硬件 Roofline）的全部原始数据表格与全阶段真权重精度对齐结果。
