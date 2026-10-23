# kv-tier-lab

单 GPU、多轮会话的 KV Cache 分层管理原型：会话之间闲置的历史 KV 可以留在 GPU、卸载到 pinned CPU 内存，或者丢弃后重算；CPU 与 GPU 之间的搬运用独立 CUDA stream 和 event 异步完成，并支持在上一个请求 decode 时预取下一个会话。

模型前向用 HuggingFace Transformers（Qwen3-0.6B），缓存索引、预算、淘汰、分层存储、传输和测量全部自己实现。

**主要结果**（RTX 5070，详见 [docs/REPORT.md](docs/REPORT.md)）：16 个会话交错、GPU 闲置缓存预算 512 MB 时，异步卸载加预取把复访请求的 TTFT 中位数从 51.2 ms 降到 27.0 ms，重算的历史 token 减少 76%；用普通 pageable 内存同步卸载反而让总耗时增加 13%。

![TTFT](docs/figures/ttft_revisit_p50.png)

## 它管理什么、不管理什么

- 管理单位是**整个会话**的历史 KV（每层的 k/v 张量），不是分页块；不实现 PagedAttention 或跨会话前缀共享。
- 执行器**串行**处理请求，靠多个会话交错到达制造缓存压力；结果不代表高并发在线服务的吞吐。
- 正在执行的请求所需的 KV 不会被淘汰（所有权移交协议，见 [DECISIONS.md](DECISIONS.md) D2）。

## 结构

```
kvtier/
  adapter.py        唯一接触 HF DynamicCache 的模块（transformers 固定 4.57.1）
  session_cache.py  会话索引、LRU、GPU/CPU 字节预算、状态机、token 前缀校验
  transfer.py       三种传输后端：sync_pageable / sync_pinned / async(+prefetch)
  pinned_pool.py    一次 cudaHostRegister 的 pinned arena，首次适配 + 合并
  runner.py         轨迹回放执行器，逐请求记录 TTFT、动作、搬运字节、显存
  workload.py       hot / interleaved / cold 三类确定性合成负载
  policies.py       6 个对照策略
scripts/            env_check, cost_curve, bench, profile_overlap, duplex_check, plot, demo, mutation_check
tests/              CPU 状态逻辑测试 + 真实 GPU 正确性测试
results/            原始数据（逐请求 jsonl、汇总、正确性、profiler）
docs/               性能报告与图表
```

条目状态：`GPU` → `D2H`（卸载中）→ `CPU` → `H2D`（恢复或预取中）→ `GPU`；被淘汰就从索引删除，执行器保留完整 token 历史，所以未命中只意味着重算，不会丢上下文。

## 快速开始

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install transformers==4.57.1 accelerate pytest matplotlib numpy pandas
.venv/bin/python scripts/env_check.py        # 环境、真实前向、前缀复用检查
.venv/bin/python -m pytest -q                # 30 个测试
.venv/bin/python scripts/demo.py --compare   # 3 个真实对话交错，对比不缓存和异步预取
```

演示输出（`results/logs/demo.txt`）：同样的 9 轮对话，复访轮次的 TTFT 从 50-82 ms 降到约 24 ms，每一轮都显示 KV 从哪一层来。

实际使用的依赖版本见 `requirements.lock.txt`，模型 revision 固定在 `kvtier/adapter.py`。

## 文档

- [docs/REPORT.md](docs/REPORT.md)：实验设置、代价曲线、三类负载对照、正确性、profiler、局限、复现命令
- [DECISIONS.md](DECISIONS.md)：关键设计取舍和原因
- [STATUS.md](STATUS.md)：当前进度与验证级别
- [PROJECT_BRIEF.md](PROJECT_BRIEF.md)：原始任务书
