# nanochat-CANN · 华为 Ascend NPU 适配版

[English](#english) | [中文](#zhōng-wén)

---

<a name="english"></a>
## English

> **nanochat-CANN** is the Huawei Ascend NPU / CANN port of [nanochat](https://github.com/karpathy/nanochat) by [Andrej Karpathy](https://github.com/karpathy).
> Every `torch.cuda.*` call has been replaced with `torch_npu.npu.*`, DDP backend switched from NCCL to HCCL,
> and the entire training pipeline now runs natively on Huawei Ascend 910B3 NPUs.

|              |                                       |
|--------------|---------------------------------------|
| **Original** | [karpathy/nanochat](https://github.com/karpathy/nanochat) by Andrej Karpathy |
| **Port**     | CANN-Do-Nanochat by [KiLee](https://github.com/Yunle-Lee) |
| **Platform** | Huawei Ascend 910B3 (64GB HBM, 313 TFLOPS BF16), Ascend 910B, 910B2 |
| **License**  | MIT (same as upstream)               |

<img width="1774" height="887" alt="image" src="https://github.com/user-attachments/assets/f5b4af1d-f334-4012-81e0-bedd31b3875c" />


---

### What is nanochat?

nanochat is the simplest experimental harness for training LLMs end-to-end. It covers **tokenization → pretraining → finetuning → evaluation → inference → chat UI**, all in one minimal, hackable codebase. You can train your own GPT-2 grade LLM (which cost ~$43,000 in 2019) for only **~$48** (~2 hours on 8×H100), then talk to it in a ChatGPT-style web UI.

The entire model complexity is controlled by a single dial: `--depth` (number of transformer layers). All other hyperparameters are automatically computed to be compute-optimal.

---

### CANN Port — What Changed

| Area | Original (CUDA) | Ported (NPU/CANN) |
|------|-----------------|-------------------|
| Device backend | `torch.cuda.*` | `torch_npu.npu.*` |
| DDP collective | `nccl` | `hccl` |
| Mixed precision | CUDA bf16 tensor cores | NPU bf16 (auto-detected, Ascend 910B3) |
| Flash Attention | FA3 (Hopper GPUs) | PyTorch SDPA (native flash_sdp on NPU) |
| torch.compile | `@torch.compile` on optim/linear | Skipped on NPU (triton not required) |
| Optimizer | CUDA-compiled Muon/AdamW | Eager mode with device/dtype adaptation |
| CLI argument | `--device-type [cuda|cpu|mps]` | `--device-type [npu|cuda|cpu|mps]` |
| Model saving | bf16→fp32 only on CPU/MPS | NPU preserves bf16 |

**Files modified**: 15 python files + pyproject.toml + README.md + 2 shell scripts

---

### Quick Start

#### Prerequisites

- Huawei Ascend NPU (910B3, 910B, 910B2)
- CANN toolkit installed
- Python 3.10+ with `torch_npu` (≥2.7.0)

```bash
# Verify NPU is available
npu-smi info

# Clone and enter the repo
git clone https://github.com/Yunle-Lee/CANN-Do-Nanochat.git
cd CANN-Do-Nanochat

# Run smoke test (1 minute, validates NPU detection, forward, backward, inference)
bash runs/test_npu.sh
```

#### Train a small model (quick test, ~5 min)

```bash
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat-cann"
mkdir -p $NANOCHAT_BASE_DIR

# Download a few data shards
python -m nanochat.dataset -n 4

# Train tokenizer
python -m scripts.tok_train

# Train a tiny d4 model (depth=4, ~3M params)
python -m scripts.base_train \
    --depth=4 \
    --device-type=npu \
    --device-batch-size=4 \
    --max-seq-len=512 \
    --target-param-data-ratio=12 \
    --run=dummy
```

#### Full GPT-2 grade training

```bash
# Download full dataset (~170 shards, ~40GB)
python -m nanochat.dataset -n 170

# Train (expect ~16-24 hours on 1×910B3)
torchrun --standalone --nproc_per_node=1 -m scripts.base_train -- \
    --depth=24 \
    --device-type=npu \
    --device-batch-size=8 \
    --run=d24_npu

# Evaluate
torchrun --standalone --nproc_per_node=1 -m scripts.base_eval -- \
    --device-type=npu \
    --device-batch-size=8

# SFT
curl -L -o $NANOCHAT_BASE_DIR/identity_conversations.jsonl \
    https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl

torchrun --standalone --nproc_per_node=1 -m scripts.chat_sft -- \
    --device-type=npu --device-batch-size=8 --run=dummy

# Chat!
python -m scripts.chat_cli --device-type=npu -p "Why is the sky blue?"

# Or start the WebUI
python -m scripts.chat_web --device-type=npu
```

#### Multi-NPU (DDP)

```bash
# 4×NPU training
torchrun --standalone --nproc_per_node=4 -m scripts.base_train -- \
    --depth=24 --device-type=npu --device-batch-size=8
```

---

### Supported Hardware

| NPU Model | HBM | BF16 TFLOPS | Status |
|-----------|-----|-------------|--------|
| Ascend 910B3 | 64 GB | 313 | ✅ Verified |
| Ascend 910B2 | 56 GB | 313 | ✅ Should work |
| Ascend 910B | 64 GB | 313 | ✅ Should work |
| Ascend 910 | 32 GB | 256 | ⚠️ Untested |

Also fully backward-compatible with NVIDIA CUDA GPUs (A100, H100, etc.) and CPU/MPS.

---

### File Structure

```
.
├── nanochat/              # Core library (adapted for NPU)
│   ├── common.py          # Device detection, DDP, misc utilities
│   ├── gpt.py             # GPT Transformer model
│   ├── engine.py          # KV-cache inference engine
│   ├── optim.py           # Muon + AdamW combined optimizer
│   ├── dataloader.py      # Tokenizing distributed data loader
│   ├── dataset.py         # Pretraining dataset download/read
│   ├── tokenizer.py       # BPE tokenizer (GPT-4 style)
│   ├── checkpoint_manager.py
│   ├── flashattention.py  # FA3 / SDPA auto-switch
│   ├── fp8.py             # FP8 training support
│   ├── core_eval.py       # CORE metric evaluation
│   ├── loss_eval.py       # Bits-per-byte evaluation
│   ├── report.py          # Training report generation
│   └── execution.py       # Python sandbox for LLM tool-use
├── scripts/               # Training/eval/chat pipeline scripts
│   ├── base_train.py      # Pretraining
│   ├── base_eval.py       # Base model evaluation
│   ├── chat_sft.py        # Supervised fine-tuning
│   ├── chat_rl.py         # RL on GSM8K (GRPO)
│   ├── chat_eval.py       # Chat model evaluation
│   ├── chat_cli.py        # Interactive CLI chat
│   ├── chat_web.py        # ChatGPT-style WebUI
│   ├── tok_train.py       # Tokenizer training
│   └── tok_eval.py        # Tokenizer evaluation
├── tasks/                 # SFT/RL task datasets
├── tests/                 # Unit tests
├── runs/                  # Convenience shell scripts
│   ├── test_npu.sh        # NPU smoke test
│   ├── speedrun.sh        # Original CUDA speedrun
│   └── speedrun_npu.sh    # NPU speedrun (1×910B3)
├── pyproject.toml         # Project config (+torch_npu dep)
└── README.md
```

---

### Hardware Comparison

| Metric | 1× H100 (80GB) | 1× Ascend 910B3 (64GB) |
|--------|----------------|-------------------------|
| BF16 TFLOPS | 989 | 313 |
| HBM | 80 GB | 64 GB |
| Estimated d24 train time | ~2 hours (8×H100) | ~16-24 hours (1×NPU) |
| Max model size (NF4) | ~30B params | ~20B params |

Training on a single Ascend 910B3 is approximately **3× slower per FLOP** than an H100,
plus the speedrun assumes 8 GPUs versus 1 NPU, giving an 8× scaling factor.
Total throughput: ~24× slower. Plan accordingly.

---

### Acknowledgements

- **Original project**: [Andrej Karpathy](https://github.com/karpathy) — [karpathy/nanochat](https://github.com/karpathy/nanochat)
- **CANN port**: [KiLee](https://github.com/Yunle-Lee) — this repo
- nanochat is inspired by [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt)
- Thanks to [HuggingFace](https://huggingface.co/) for datasets (fineweb, smoltalk)
- Thanks to [Lambda](https://lambda.ai/service/gpu-cloud) for original GPU compute
- Huawei for the Ascend NPU hardware platform

### Cite

If you use nanochat-CANN in your research:

```bibtex
@misc{nanochat_cann,
  author = {Andrej Karpathy and KiLee},
  title = {nanochat-CANN: The best ChatGPT that \$100 can buy, on Huawei Ascend NPU},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/Yunle-Lee/CANN-Do-Nanochat}
}
```

---

<a name="zhōng-wén"></a>
## 中文

> **nanochat-CANN** 是 [Andrej Karpathy](https://github.com/karpathy) 的 [nanochat](https://github.com/karpathy/nanochat) 项目的华为 Ascend NPU / CANN 移植版。
> 所有 `torch.cuda.*` 调用已替换为 `torch_npu.npu.*`，DDP 后端从 NCCL 切换为 HCCL，
> 完整的训练流程可在华为 Ascend 910B3 等 NPU 上原生运行。

|         |                                       |
|---------|---------------------------------------|
| **原作** | [karpathy/nanochat](https://github.com/karpathy/nanochat)，作者 Andrej Karpathy |
| **移植** | CANN-Do-Nanochat，作者 [KiLee](https://github.com/Yunle-Lee) |
| **平台** | 华为 Ascend 910B3（64GB HBM, 313 TFLOPS BF16）、910B、910B2 |
| **协议** | MIT（与原项目一致） |

---

### 项目简介

nanochat 是极简的 LLM 全流程实验框架，覆盖 **分词 → 预训练 → 微调 → 评估 → 推理 → Chat UI** 所有阶段。
2019 年训练 GPT-2 成本约 $43,000 美元，现在只需 **~$48**（8×H100，约 2 小时）。整个模型由一个旋钮控制：
`--depth`（Transformer 层数），其他超参数自动计算为 compute-optimal。

---

### CANN 适配改动

| 领域 | 原始（CUDA） | 移植后（NPU/CANN） |
|------|------------|-------------------|
| 设备后端 | `torch.cuda.*` | `torch_npu.npu.*` |
| DDP 通信 | `nccl` | `hccl` |
| 混合精度 | CUDA bf16 Tensor Core | NPU bf16（自动检测，910B3 支持） |
| Flash Attention | FA3（Hopper GPU 专用） | PyTorch SDPA（NPU 原生 flash_sdp） |
| torch.compile | optimizer/linear 的 `@torch.compile` | NPU 上自动跳过（无需 triton） |
| 优化器 | CUDA 编译版本 Muon/AdamW | Eager 模式 + 设备/dtype 自适应 |
| 命令行参数 | `--device-type [cuda|cpu|mps]` | `--device-type [npu|cuda|cpu|mps]` |
| 模型保存 | CPU/MPS 上 bf16→fp32 转换 | NPU 保留 bf16 |

**涉及文件**：15 个 Python 文件 + pyproject.toml + README.md + 2 个 Shell 脚本

---

### 快速开始

#### 环境要求

- 华为 Ascend NPU（910B3 / 910B / 910B2）
- 已安装 CANN 工具链（`npu-smi` 可用）
- Python 3.10+，已安装 `torch_npu`（≥2.7.0）

```bash
# 检查 NPU 是否就绪
npu-smi info

# 克隆项目
git clone https://github.com/Yunle-Lee/CANN-Do-Nanochat.git
cd CANN-Do-Nanochat

# 运行冒烟测试（1 分钟，验证 NPU 检测、前向、反向、推理）
bash runs/test_npu.sh
```

#### 小模型训练（快速验证，约 5 分钟）

```bash
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat-cann"
mkdir -p $NANOCHAT_BASE_DIR

# 下载少量数据分片
python -m nanochat.dataset -n 4

# 训练分词器
python -m scripts.tok_train

# 训练一个微型 d4 模型（depth=4，约 3M 参数）
python -m scripts.base_train \
    --depth=4 \
    --device-type=npu \
    --device-batch-size=4 \
    --max-seq-len=512 \
    --target-param-data-ratio=12 \
    --run=dummy
```

#### 完整 GPT-2 级别训练

```bash
# 下载完整数据集（约 170 个分片，~40GB）
python -m nanochat.dataset -n 170

# 预训练（单张 910B3 预计 16-24 小时）
torchrun --standalone --nproc_per_node=1 -m scripts.base_train -- \
    --depth=24 \
    --device-type=npu \
    --device-batch-size=8 \
    --run=d24_npu

# 评估
torchrun --standalone --nproc_per_node=1 -m scripts.base_eval -- \
    --device-type=npu --device-batch-size=8

# 微调（SFT）
curl -L -o $NANOCHAT_BASE_DIR/identity_conversations.jsonl \
    https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl

torchrun --standalone --nproc_per_node=1 -m scripts.chat_sft -- \
    --device-type=npu --device-batch-size=8 --run=dummy

# 聊天！
python -m scripts.chat_cli --device-type=npu -p "天空为什么是蓝色的？"

# 或启动 WebUI
python -m scripts.chat_web --device-type=npu
```

---

### 支持的硬件

| NPU 型号 | HBM | BF16 TFLOPS | 状态 |
|----------|-----|-------------|------|
| Ascend 910B3 | 64 GB | 313 | ✅ 已验证 |
| Ascend 910B2 | 56 GB | 313 | ✅ 应可用 |
| Ascend 910B | 64 GB | 313 | ✅ 应可用 |
| Ascend 910 | 32 GB | 256 | ⚠️ 未测试 |

同时完全向后兼容 NVIDIA CUDA GPU（A100 / H100 等）和 CPU / MPS。

---

### 性能对比

| 指标 | 1× H100 (80GB) | 1× Ascend 910B3 (64GB) |
|------|----------------|-------------------------|
| BF16 TFLOPS | 989 | 313 |
| 显存 | 80 GB | 64 GB |
| d24 训练预计时间 | ~2 小时（8×H100） | ~16-24 小时（1×NPU） |
| 最大模型（NF4 量化） | ~30B 参数 | ~20B 参数 |

单张 Ascend 910B3 的 BF16 算力约为 H100 的 1/3，加上原始 speedrun 使用 8 卡而我们只有 1 卡，
总吞吐约为标杆的 **1/24**。训练时请合理规划时间。

---

### 致谢

- **原作**：[Andrej Karpathy](https://github.com/karpathy) — [karpathy/nanochat](https://github.com/karpathy/nanochat)
- **CANN 移植**：[KiLee](https://github.com/Yunle-Lee) — 本项目
- nanochat 灵感来源于 [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt)
- 感谢 [HuggingFace](https://huggingface.co/) 提供数据集（fineweb、smoltalk）
- 感谢 [Lambda](https://lambda.ai/service/gpu-cloud) 提供原始 GPU 算力
- 感谢华为提供 Ascend NPU 硬件平台

### 引用

如果在研究中使用了 nanochat-CANN：

```bibtex
@misc{nanochat_cann,
  author = {Andrej Karpathy and KiLee},
  title = {nanochat-CANN: The best ChatGPT that \$100 can buy, on Huawei Ascend NPU},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/Yunle-Lee/CANN-Do-Nanochat}
}
```

---

## License · 协议

MIT License — 与原项目一致。
