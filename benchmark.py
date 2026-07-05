"""
benchmark.py —— 对比实验：Request-Level（静态批处理） vs Orca Iteration-Level 调度

复现论文 Figure 2 描述的现象：
  同样一批请求（输出长度差异大 + 到达时间错开），
  静态批处理下短请求被长请求"拖死"、新请求排长队；
  Orca 调度下完成即走、到达即入，平均延迟大幅下降。

运行:  python benchmark.py
"""

import copy
import random

import torch

from model import TinyTransformer
from scheduler import OrcaEngine, Request, StaticBatchingEngine


def make_workload(n_requests=16, seed=0):
    """构造一批输出长度差异大的突发请求（前 8 个同时到达，其余陆续到达）。"""
    rng = random.Random(seed)
    reqs = []
    for i in range(n_requests):
        prompt_len = rng.randint(4, 16)
        out_len = rng.choice([4, 8, 16, 64, 96])   # 长短悬殊 → 放大拖尾效应
        arrival = 0.0 if i < 8 else round((i - 7) * 0.02, 2)  # 突发 + 后续陆续到达
        reqs.append(Request(
            req_id=i,
            prompt=torch.randint(0, 999, (prompt_len,)),
            max_new_tokens=out_len,
            arrival_time=arrival,
        ))
    return reqs


def summarize(name, requests, engine, result):
    lats = [r.latency for r in requests]
    print(f"\n=== {name} ===")
    print(f"  总耗时 (makespan)      : {result['makespan']*1000:8.1f} ms")
    print(f"  平均请求延迟           : {sum(lats)/len(lats)*1000:8.1f} ms")
    print(f"  P99/最大请求延迟       : {max(lats)*1000:8.1f} ms")
    print(f"  模型前向迭代次数       : {engine.iterations:8d}")
    if hasattr(engine, "wasted_token_steps"):
        print(f"  空转浪费的 token 步数  : {engine.wasted_token_steps:8d}   ← 已完成请求占坑陪跑")
    print("  各请求延迟明细 (ms):",
          " ".join(f"{l*1000:.0f}" for l in lats))


def main():
    torch.manual_seed(0)
    model = TinyTransformer()
    model.eval()

    workload = make_workload()
    print("负载: 16 个请求, 输出长度 ∈ {4,8,16,64,96}, 前 8 个突发到达 + 其余每 20ms 一个")
    print("模型: 4 层 TinyTransformer (随机权重, 仅演示调度行为)")

    # 两个引擎使用完全相同的请求副本，保证公平
    reqs_static = copy.deepcopy(workload)
    reqs_orca = copy.deepcopy(workload)

    static = StaticBatchingEngine(model, batch_size=4)
    res_static = static.run(reqs_static)
    summarize("基线: Request-Level (静态批处理, batch=4)",
              reqs_static, static, res_static)

    orca = OrcaEngine(model, max_batch_size=4)
    res_orca = orca.run(reqs_orca)
    summarize("Orca: Iteration-Level (迭代级调度, max_bs=4)",
              reqs_orca, orca, res_orca)

    # 汇总对比
    avg_s = sum(r.latency for r in reqs_static) / len(reqs_static)
    avg_o = sum(r.latency for r in reqs_orca) / len(reqs_orca)
    print(f"\n>>> 平均延迟提升: {avg_s/avg_o:.2f}x")
    print(f">>> 总耗时提升  : {res_static['makespan']/res_orca['makespan']:.2f}x")


if __name__ == "__main__":
    main()
