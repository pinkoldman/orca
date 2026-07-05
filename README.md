# Orca 核心技术最小实现

用约 400 行可运行的 PyTorch 代码，演示 **Orca: A Distributed Serving System for
Transformer-Based Generative Models**（OSDI '22）的两个核心技术。这两个技术是
后来 vLLM / TGI / TensorRT-LLM 中 **continuous batching** 的直接源头。

## 论文解决的问题（§3 Motivation）

传统服务系统（如当年的 FasterTransformer + Triton）以**整个请求**为调度粒度：
一个 batch 提交给引擎后，必须等 batch 内**所有**请求都生成完毕才返回。
由于生成式模型的输出长度事先未知且差异巨大，这导致：

1. **早完成的请求被困住**——生成 4 个 token 的请求要陪生成 96 个 token 的请求
   跑完全程，期间占着槽位做无效计算（padding），延迟被无谓拉长；
2. **晚到达的请求排长队**——必须等当前 batch 整体结束才能被服务。

## 论文的两个核心技术与代码对应

| 论文技术 | 论文章节 | 代码位置 |
|---|---|---|
| **Iteration-Level Scheduling** 迭代级调度：调度粒度细化为"生成一个 token"，每次迭代后完成的请求立即离开、等待的请求立即补位 | §4.2, Algorithm 1 | `scheduler.py` 中 `OrcaEngine` |
| **Selective Batching** 选择性批处理：把所有请求的 token 摊平成 `[Σtoken, H]`，Linear/LayerNorm/FFN 合并批算，只在 Attention 处按请求 Split→逐个计算→Merge，从而让 prefill 和 decode 请求（形状不规则）能同批执行 | §4.1, Figure 4 | `model.py` 中 `SelectiveBatchingBlock.forward` |

两者互为依赖：没有 selective batching，迭代级调度组出的"不规则 batch"
（有的请求输入 7 个 token、有的输入 1 个、KV Cache 长度各不相同）根本无法执行；
没有迭代级调度，selective batching 也没有用武之地。

## 文件结构

```
orca-demo/
├── model.py                      # TinyTransformer + Selective Batching（§4.1）
├── scheduler.py                  # OrcaEngine（迭代级调度, §4.2）+ 静态批处理基线
├── demo_selective_batching.py    # 演示 1: prefill/decode 混批 + 正确性校验
├── benchmark.py                  # 演示 2: 两种调度策略端到端对比（复现 Figure 2 现象）
└── README.md
```

## 运行

```bash
pip install torch

# 演示 1：一个 prefill 请求(7 token) + 两个 decode 请求(KV 长度 20 和 5)
#         在同一次前向中完成，并验证结果与逐请求单独计算完全一致
python demo_selective_batching.py

# 演示 2：16 个输出长度悬殊(4~96 token)的突发请求，对比两种调度
python benchmark.py
```

## 实测结果（CPU, 随机权重的 4 层小模型）

```
=== 基线: Request-Level (静态批处理, batch=4) ===
  平均请求延迟           :    369.8 ms
  模型前向迭代次数       :      272
  空转浪费的 token 步数  :      624   ← 已完成请求占坑陪跑

=== Orca: Iteration-Level (迭代级调度, max_bs=4) ===
  平均请求延迟           :    117.5 ms
  模型前向迭代次数       :      164

>>> 平均延迟提升: 3.15x
>>> 总耗时提升  : 2.11x
```

短请求不再被长请求拖尾（延迟明细里 45ms vs 基线的 176ms+），
无效计算（624 步空转）被完全消除——这正是论文 Figure 2 描述的收益，
只是论文在 GPU 集群 + GPT-3 级模型上测得的量级更大（吞吐最高 36.9×）。

## 为了聚焦而做的简化（论文中还有、本项目未实现的部分）

- **分布式执行**：论文 §4.3 的层内/层间并行（intra/inter-layer parallelism）
  与 §4.4 将控制消息与张量传输分离的通信优化，本项目为单进程单模型。
- **显存约束下的调度**：论文 Algorithm 1 中 Select() 会检查 KV Cache 槽位
  （`n_rsrv`）是否够用再决定是否接纳新请求；本项目只用 `max_batch_size` 限流。
- **Pipeline 并行下的多 batch 注入**：论文 §4.2 讨论了迭代级调度天然消除
  pipeline bubble 的特性，此处不涉及。
- 真实模型权重与采样策略（这里用随机权重 + 用 `max_new_tokens` 模拟 EOS，
  以保证对比实验可复现）。

## 与后续工作的关系

Orca 的迭代级调度被 vLLM（SOSP '23）继承并命名为 continuous batching；
vLLM 进一步用 PagedAttention 解决了 Orca 遗留的 KV Cache 显存碎片问题。
读懂本项目的 `OrcaEngine.run()` 循环，就理解了现代所有 LLM 推理引擎
调度器的基本骨架。
