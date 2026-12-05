# DSW-GPU 免费实例 · GPU 证据采集 Runbook

**日期:** 2026-12-05 · **目标:** 用魔搭免费 GPU 实例补齐 AGENTS.md 中"GPU 必需"的单卡验收证据。
**约束:** 只 clone `Goinbit/OpenMythos`;**禁止 clone `Goinmax`**(历史含生产密钥)。

## 0. 实例事实(2026-12-05 截图实测)

| 项 | 值 |
|---|---|
| 规格 | 8 核 / 32GB 内存 / **显存 24G** |
| 镜像 | `ubuntu22.04-cuda13.0.3-py312-torch2.13.0-1.40.1` |
| 剩余 GPU 配额 | **35h57m**(本批次预算 ~5h) |
| 自动关机 | 空闲超 1 小时(截图截断处)→ 长任务一律 `tmux`/`nohup` |
| 磁盘 | `/mnt/workspace`(持久性待 step 0 核实) |

**坐标纪律(决策 14/20):** torch 2.13.0+cu13 是**新坐标**(闸门 canonical 2.12.0);
本批所有读数按新坐标记录,pytest 全量通过 = 版本矩阵扩展证据,不宣称版本等价。

## 1. 步骤(在 Terminal 里逐段粘贴)

### Step 0 · 环境坐标(~1 分钟)

```bash
nvidia-smi
df -h /mnt /root && free -h && nproc
mkdir -p /mnt/workspace/evidence && cd /mnt/workspace/evidence
git clone --depth 50 https://github.com/Goinbit/OpenMythos.git && cd OpenMythos
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python benchmarks/gpu_evidence.py env | tee /mnt/workspace/evidence/env.json
```

**记录:** GPU 型号/显存、磁盘是否跨会话保留(在 `/mnt/workspace` 放个 `touch PERSIST_TEST`,
下次开机看它还在不在)。

### Step 1 · 全量测试(新坐标证据,~10 分钟)

```bash
pip install -q pytest loguru
python -m pytest -q 2>&1 | tee /mnt/workspace/evidence/pytest_full.log
```

**验收映射:** 全绿 = 整个测试面在 torch 2.13.0+cu13 / py3.12 新坐标上通过(版本矩阵扩展)。
若个别失败,原样保留日志——真实差异比回避有价值。

### Step 2 · Stage 3 GPU 基准(~10 分钟)

```bash
python -m benchmarks.gate_bench --device cuda --seq-len 2048 --batch 4 --n-heads 16 --amp bfloat16 --repeat 5 \
  --json /mnt/workspace/evidence/gate_bench_gpu.json | tee /mnt/workspace/evidence/gate_bench_gpu.log
```

**验收映射:** `sdpa_attention` ratio ≥1.5×(P3.1)/ `vectorized_moe` ratio ≥3×(P3.2);
绝对值 prefill/backward/decode 作锚点。**判读纪律(决策 20):** 单 run 只作记录,
过线宣判需要同坐标多次 run 的分布;先在 step 0 核对 max_diff < 1e-4(等价守卫已内置)。

### Step 2.5 · Stage 3 整机孪生(关"整机出口",~5 分钟)

```bash
python benchmarks/model_twin.py --device cuda --preset mythos_3b --amp bfloat16 \
  --seq-len 256 --warmup 1 --repeat 5 \
  --json /mnt/workspace/evidence/model_twin_gpu.json | tee /mnt/workspace/evidence/model_twin_gpu.log
```

**验收映射:** `prefill_fwd.ratio` ≥ **1.8**(3B 前向吞吐出口)·
`peak_mem_fwd_bwd.ratio` ≥ **1.667**(= fast 峰值 ≤ 60% baseline;显存出口)。
等价守卫先于计时(fp32 logits max_diff,超出 1e-4 直接报错不计时)。
判读仍按决策 20:同坐标多次 run 的分布,单 run 不作宣判。

### Step 3 · P5.3/P5.5 显存阶梯(~20-40 分钟)

```bash
tmux new -s memsweep   # 或 nohup
python benchmarks/gpu_evidence.py mem-sweep --dtype float32 \
  --json /mnt/workspace/evidence/mem_sweep_fp32.json | tee /mnt/workspace/evidence/mem_sweep_fp32.log
python benchmarks/gpu_evidence.py mem-sweep --dtype bfloat16 \
  --json /mnt/workspace/evidence/mem_sweep_bf16.json | tee /mnt/workspace/evidence/mem_sweep_bf16.log
```

**验收映射:**
- **P5.3**:`summary.p53_pass`(ckpt 峰值 / 全量峰值 ≤ 0.5,取两种变体都测得的最大 seq)——
  "3B + loops=16 峰值显存降低 ≥50%" 的直接证据;grad 等价由测试套件守卫
- **P5.5**:`summary.p55_frontier_ckpt_on` = 前向+反向能容纳的最大 seq(→32K 的距离)
- OOM 会停在阶梯上并如实记录 frontier;**不要**跳过后继续

### Step 4 · P0.2 fp16 GradScaler CUDA 机制(~1 分钟)

```bash
python benchmarks/gpu_evidence.py scaler | tee /mnt/workspace/evidence/scaler.log
```

**验收映射:** scale→backward→unscale→clip→step→update 全链 + 溢出后 scale 减半 +
坏步被跳过 = P0.2 的 CUDA 机制证据(生产 Trainer 路径的 fp16 训练见 step 5)。

### Step 5 · 3B 训练 smoke(Stretch,视配额)

3B 全参 AdamW 的 fp32 优化器状态 ~24GB,**超出 24G 卡**——这是诚实边界,不是 bug。可选:

```bash
# (a) 推荐:1B 全参 100 步(真实 run_3b 生产路径 + scaler + checkpoint)
#     需先在 training/run_3b.py 里把 preset 换成 mythos_1b 并把 TARGET_TOKENS
#     换成 100*SEQ_LEN*MB —— 或等 run_3b 参数化后再跑
# (b) 3B + 8-bit Adam(bitsandbytes,若镜像可装)
# (c) LoRA 路径(冻结基座)—— 与 P5.3 组合可再压显存
```

**暂记为 stretch:** 若要做,先装 `bitsandbytes` 看是否可用;不可用就跳过并在报告中记
"3B 全参 smoke = 不可行(优化器状态 24G > 显存),需 8-bit Adam/LoRA/offload 三选一"。

### Step 6 · 产物回传

```bash
tar czf /mnt/workspace/evidence/evidence_$(date +%Y%m%d).tgz -C /mnt/workspace/evidence \
  env.json pytest_full.log gate_bench_gpu.* mem_sweep_*.log mem_sweep_*.json scaler.log
# 传回本地(任选):ModelScope 模型库上传 / scp / 网盘
```

## 2. 验收对照表(AGENTS.md → 本 runbook)

| AGENTS.md 门槛 | 步骤 | 判据 |
|---|---|---|
| P0.2 fp16 GradScaler CUDA 验证 | 4 (+5) | scale 减半 + 坏步跳过;生产路径 fp16 训练 |
| P5.3 激活 ckpt 显存 ≥50% + loss 等价 | 3 | `p53_pass`;grad 等价由 CI 测试守卫 |
| P5.5 32K 单卡可训练 | 3 | `p55_frontier` 距 32K 的真实距离(F+B;全训另计) |
| Stage 3 SDPA ≥1.5× / MoE ≥3× | 2 | GPU ratio(按坐标分布判读) |
| Stage 3 3B 前向 ≥1.8× / 显存 ≤60% | 2.5 | `model_twin`:`prefill_fwd.ratio` ≥1.8 且 `peak_mem_fwd_bwd.ratio` ≥1.667;等价守卫内置 |
| 版本矩阵扩展 | 1 | 434 tests @ torch 2.13.0+cu13 |

## 2.5 AMD 实例(192G 显存 · ROCm 7.2.3 · torch 2.12.0 · 100h 配额)——主力训练箱

第二台免费实例:**23核 / 200GB RAM / 显存 192G / AMD-GPU**(MI300X 级)。它改变边界:

| A10 24G 不解锁 | **AMD 192G 解锁** |
|---|---|
| 3B 全参 AdamW(36GB)溢出 | ✅ 轻松放下(fp32 master 全套 48GB 也有余量) |
| P5.5 32K 可训练(只能 F+B 探底) | ✅ **真实全训可测**(seq 32K / batch 1 / grad ckpt) |
| — | ✅ Q3b BitNet 3B QAT 兑现点(Stretch) |

**AMD 上的实验顺序**(同样的 clone/依赖;ROCm 的 torch.cuda API 由 HIP 转译,证据包直接可用):

```bash
# A0 · 环境 + 全量测试(第三个硬件坐标)
python benchmarks/gpu_evidence.py env | tee /mnt/workspace/amd_env.json
python -m pytest -q 2>&1 | tee /mnt/workspace/amd_pytest.log

# A1 · 3B 显存阶梯(现在有意义了:更大 ladder)
tmux new -s amd
python benchmarks/gpu_evidence.py mem-sweep --dtype bfloat16 --ladder 256,1024,4096,8192,16384,32768   --json /mnt/workspace/amd_mem_sweep.json | tee /mnt/workspace/amd_mem_sweep.log

# A2 · 3B 全参生产路径训练 smoke(NEW:P0.2 生产级 GPU 证据)
#     run_3b 无步数参数;tmux 里跑,看到 step>=100 (日志每 10 步) 即可 Ctrl-C,
#     step 1000 会落 checkpoint
pip install -q loguru datasets transformers
python training/run_3b.py 2>&1 | tee /mnt/workspace/amd_run3b_smoke.log

# A3 · P5.5 32K 验收(§AGENTS.md:seq_len=32K 下单卡可训练)
sed -i 's/SEQ_LEN, MB, TARGET_TOKENS, WARMUP, LR, WD = 42, 2048/SEQ_LEN, MB, TARGET_TOKENS, WARMUP, LR, WD = 42, 32768/' training/run_3b.py
python training/run_3b.py 2>&1 | tee /mnt/workspace/amd_32k.log
# 验收:能持续完成 step、loss 有限、无 OOM;"可训练"即达成;跑 ~20 步即可停
```

**分工:A10 保留 CUDA 专属项**(P0.2 的 CUDA 字面口径 + CUDA kernel ratio,ROCm≠CUDA
kernel 证据),AMD 跑容量/训练类。**决策 20 第三个硬件坐标**:arm64 / x86-A10 / x86-ROCm。

## 3. 诚实边界(预先声明)

1. **TP(P5.1)/EP(P5.2)/多卡 NCCL 仍不解锁** —— 免费档单卡,多卡验收需另找硬件
2. **24G 装不下 3B 全参 AdamW**(6+6+24GB)—— step 5 的 smoke 走 1B/8-bit/LoRA 三选一
3. **P5.5 的"32K 可训练"是 F+B frontier 的上限估计**;含优化器的全训另算
4. **torch 2.13.0 是新坐标** —— 读数不与 2.12.0 canonical 直接混比(决策 20)
5. 闲置 1h 自动关机 —— 长任务必须 tmux;checkpoint/产物每步落盘 `/mnt/workspace`
