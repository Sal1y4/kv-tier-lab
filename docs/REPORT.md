# 性能报告：多轮会话 KV Cache 分层管理

结论先行：在 RTX 5070 上用 Qwen3-0.6B（bf16）回放多会话交错负载，GPU 闲置缓存预算限制为 512 MB 时，**把被淘汰的 KV 卸载到 pinned CPU 内存、并在上一个请求 decode 期间异步预取，复访请求的 TTFT 中位数从 51.2 ms 降到 27.0 ms（-47%），需要重算的历史 token 从 14.9 万降到 3.6 万（-76%）**。整条轨迹的总耗时只差 2-3%，因为这个原型里 decode（约 18 ms/token）占了绝大部分时间。用普通 pageable 内存做同步卸载反而让总时间变长 13%。

所有数字来自 `results/`，图表由 `scripts/plot.py` 生成，表格全集见 [figures/tables.md](figures/tables.md)。

## 1. 实验设置

| 项 | 值 |
|---|---|
| GPU | RTX 5070 12 GB（sm_120），驱动 610.88，WSL2 |
| CPU / 内存 | Intel Core Ultra 5 225F，15 GB |
| 软件 | torch 2.11.0+cu128，transformers 4.57.1，SDPA attention，eager 模式 |
| 模型 | Qwen/Qwen3-0.6B @ `c1899de`，bf16，KV = 112 KB/token |
| 执行器 | 串行，一次一个请求，请求内正常使用 KV cache |
| 输出 | 每轮 32 个固定 token（强制输出），各策略工作量完全相同 |
| GPU 闲置缓存预算 | 512 MB、1536 MB 两档（人为限制，不是显存耗尽） |
| CPU 预算 | 3072 MB pinned arena（真实占用即预算） |
| 重复 | 每组 3 次，策略顺序按重复轮换，每次从空缓存开始 |

负载（`kvtier/workload.py`，固定种子）：

| 负载 | 会话 × 轮 | 每轮新输入 | 最长上下文 | 最终工作集 | 特点 |
|---|---|---|---|---|---|
| hot | 4 × 10，随机交错 | 128-256 token | 2.5k | 1.08 GB | 1536 MB 预算下全部放得下 |
| interleaved | 16 × 8，每轮洗牌后轮转 | 192-320 token | 2.7k | 4.6 GB | 超过 GPU 预算，CPU 能放下一部分 |
| cold | 48 × 1-3，随机 | 384-768 token | 2.2k | 7.8 GB | 大多数会话很少复访 |

TTFT = 执行器接收请求到首个 token 回到主机的墙钟时间，包含查找、恢复和 prefill。

## 2. 重算 vs 搬运

![cost curve](figures/cost_curve.png)

| 历史 token | KV | 重算 prefill | H2D pinned | H2D pageable | D2H pinned |
|---:|---:|---:|---:|---:|---:|
| 512 | 56 MB | 27.6 ms | 1.2 ms | 4.7 ms | 2.2 ms |
| 2048 | 224 MB | 59.1 ms | 4.4 ms | 18.9 ms | 7.7 ms |
| 8192 | 896 MB | 347.6 ms | 17.6 ms | 86.4 ms | 27.4 ms |

- pinned 内存 H2D 约 52 GB/s，pageable 只有约 10 GB/s，差 5 倍。
- 在所有长度上，从 CPU 恢复都比重算快 13-52 倍；重算随长度超线性增长（注意力是平方级）。
- 但历史在 1k token 以内时，“复用后 prefill 新一轮 256 token”（20-34 ms）和“整段重算”（20-38 ms）几乎一样，因为 HF eager 每次前向有约 17 ms 的固定开销。所以复用的收益要到较长历史才明显。

## 3. 三类负载对照

![revisit TTFT](figures/ttft_revisit_p50.png)

复访（第 2 轮及以后）TTFT 中位数，3 次重复的均值：

| 策略 | hot 512 | hot 1536 | interleaved 512 | interleaved 1536 | cold 512 | cold 1536 |
|---|---:|---:|---:|---:|---:|---:|
| full-prefill | 41.9 | 41.0 | 51.2 | 50.3 | 42.3 | 41.6 |
| gpu-lru-recompute | 28.8 | 24.1 | 50.7 | 43.5 | 41.4 | 40.0 |
| gpu-cpu-lru-sync（pageable） | 30.0 | 24.8 | 45.0 | 44.5 | 45.8 | 42.1 |
| gpu-cpu-lru-sync-pinned | 26.8 | 24.5 | 30.7 | 31.4 | 37.4 | 37.2 |
| gpu-cpu-lru-async | 25.4 | 25.8 | 34.0 | 33.0 | 38.9 | 36.9 |
| gpu-cpu-lru-async-prefetch | **24.7** | 25.4 | **27.0** | **27.9** | **35.2** | **35.3** |

interleaved / 512 MB 的其他指标：

| 策略 | 总耗时 s | 重算的历史 token | H2D GB | D2H GB | 主机阻塞在拷贝上 ms |
|---|---:|---:|---:|---:|---:|
| full-prefill | 81.2 ± 1.0 | 148,509 | 0 | 0 | 0 |
| gpu-lru-recompute | 81.3 ± 1.0 | 145,916 | 0 | 0 | 0 |
| gpu-cpu-lru-sync | 91.5 ± 0.3 | 30,014 | 12.4 | 19.6 | 11,455 |
| gpu-cpu-lru-sync-pinned | 80.3 ± 0.7 | 37,549 | 11.6 | 19.6 | 998 |
| gpu-cpu-lru-async | 79.0 ± 0.6 | 37,549 | 11.4 | 19.6 | 0 |
| gpu-cpu-lru-async-prefetch | 79.3 ± 0.1 | 35,526 | 11.8 | 19.6 | 41 |

逐条解读：

1. **hot**：工作集放得进 GPU 时，只用 GPU 缓存就够了（1536 MB 下所有缓存策略都在 24-26 ms），CPU 层没有额外收益。
2. **interleaved 下 GPU LRU 几乎无效**（512 MB：50.7 vs 51.2 ms）。16 个会话轮转访问，工作集远大于预算，LRU 每次都恰好淘汰下一个要用的会话，这是 LRU 在循环访问模式下的已知最坏情况。
3. **CPU 层把重算量降了 75-80%**，但用 pageable 内存同步搬运时，卸载每次阻塞主机（总计 11.5 s），总耗时反而 +13%，TTFT 只好一点。换成 pinned 内存，阻塞降到 1 s，TTFT 降到 30.7 ms。
4. **只异步、不预取，TTFT 比同步 pinned 还差 3 ms**（34.0 vs 30.7）。原因是这台机器上 H2D 和 D2H 不能同时进行（第 5 节）：上一个请求结束时发出的卸载还在传，下一个请求的恢复要排在它后面。异步把卸载从上一个请求的尾巴挪进了下一个请求的 TTFT 窗口。它的好处体现在总耗时（主机不再阻塞），不在 TTFT。
5. **预取才把恢复从关键路径上拿掉**：在当前请求 decode 时把下一个会话的 KV 搬上来，interleaved 下 TTFT 再降到 27.0 ms，p95 在 1536 MB 下从 75.1 降到 55.4 ms。
6. **cold**：复访少，收益小（42 → 35 ms），而且卸载了 8.7-11.2 GB 却只恢复了 2-3.7 GB，大部分卸载是白做的。同步 pageable 在这里比不缓存还慢（45.8 vs 42.3 ms，总耗时 +8%）。
7. 两档预算下，pinned arena 的命中比 pageable 少一些（interleaved 512：90 vs 94 次 CPU 命中），原因是 arena 有 64 KB 对齐和首次适配碎片，pageable 按精确字节计。
8. 所有 108 次运行 0 失败；同组 3 次重复的总耗时标准差在 0.1-3.6 s。

## 4. 正确性

| 检查 | 结果 | 位置 |
|---|---|---|
| 从 CPU 恢复（三种后端）vs 一直留在 GPU | 首 token logits **逐位相同** | `tests/test_gpu_model.py`，`results/correctness/restore_bitwise.json` |
| 复用前缀 vs 整段重算，fp32 模型 | 最大误差 7.6e-5 | `results/correctness/prefix_reuse_fp32.json` |
| 复用前缀 vs 整段重算，bf16 | 最大 0.70，平均 ≤ 0.15，argmax 全部一致 | `results/correctness/recompute_vs_cached_bf16.json` |
| 真实中文对话 3 轮，缓存 vs 不缓存 | 贪心输出 3/3 完全相同 | `results/correctness/chat_alignment.json` |
| 演示脚本 9 轮英文对话 | 8/9 相同，1 轮因 bf16 归约顺序不同而分叉 | `results/logs/demo.txt` |
| 三条异步流安全规则 | 删掉任意一条，测试都会失败 | `scripts/mutation_check.sh` |

fp32 下误差在 1e-4 量级，说明复用逻辑本身是对的；bf16 下的差异来自增量 prefill 和整段 prefill 的 kernel 形状和归约顺序不同，不是 bug。

## 5. profiler 和平台特性

`scripts/profile_overlap.py` 在 interleaved 稳态窗口录了 CUDA 时间线（`results/profile/overlap.json`）：

| 策略 | GPU kernel 忙碌占比 | H2D 与 kernel 重叠 | D2H 与 kernel 重叠 |
|---|---:|---:|---:|
| sync-pinned | 20.1% | 0% | 0% |
| async | 19.5% | 0% | 3.4% |
| async-prefetch | 17.2% | 3.8% | 11.9% |

- 同步版拷贝和计算完全不重叠，符合预期。
- 异步版重叠比例不高，原因是 HF eager 的 decode 让 GPU 80% 时间空闲（Python 和 kernel launch 开销），拷贝大多落在 kernel 之间的空隙里。对 TTFT 来说，重要的是拷贝不在关键路径上，而不是一定要和 kernel 重叠。
- `scripts/duplex_check.py`：150 MB 的 H2D（3.5-4.0 ms）和 D2H（约 5.0 ms）放在两个 stream 上同时发，总时间 8.2-8.8 ms，和串行之和几乎一样。这台 WSL2 机器上两个方向的拷贝不能并行，这解释了第 3 节第 4 条。
- 另一个 WSL2 现象：计算流上排队的 kernel 超过约 1000 个时，另一个 stream 上的拷贝会被推迟提交。本项目 decode 每步同步，队列很浅，不受影响。

## 6. 局限

- 串行执行器，没有批处理和排队延迟，数字不能当成在线服务吞吐。
- HF eager 前向有约 17 ms 固定开销，decode 约 18 ms/token，所以端到端时间主要由 decode 决定。换成 CUDA Graph 或更快的 kernel 后，搬运在 TTFT 里的占比会变大。
- GPU 预算是人为限制的闲置缓存预算，不包括活跃请求的 KV 和激活。峰值 allocated/reserved 逐请求记录在 `requests.jsonl`。
- 异步模式下，release 时发出的卸载在完成前会让 GPU 闲置字节短暂超出预算（`gpu_overshoot_max` 记录），下一次需要显存时会等待。
- 只在一台 WSL2 机器上测量；原生 Linux 上 pinned 带宽和双向拷贝并行可能不同。

## 复现

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.lock.txt  # torch 需从 cu128 index 安装，见 README
.venv/bin/python -m pytest -q                       # 30 个测试，GPU 测试需要 CUDA
scripts/mutation_check.sh                           # 异步流安全规则的变异测试
.venv/bin/python scripts/cost_curve.py              # 第 2 节
experiments/main.sh                                 # 第 3 节，约 2 小时
.venv/bin/python scripts/profile_overlap.py         # 第 5 节
.venv/bin/python scripts/duplex_check.py            # 第 5 节
.venv/bin/python scripts/plot.py                    # 图表和表格
```
