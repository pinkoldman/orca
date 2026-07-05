"""
scheduler.py —— 实现 Orca 论文核心技术之一：Iteration-Level Scheduling（迭代级调度）

对应论文 §3 (Motivation) 与 §4.2 (Scheduling Algorithm)：

    【传统做法：Request-Level Scheduling（本文件中的 StaticBatchingEngine）】
    调度器一次把一整个 batch 交给执行引擎，直到 batch 内 *所有* 请求都
    生成完毕才返回。这带来两个问题（论文 Figure 2）：
      1. 早完成的请求被困在 batch 里，无法提前返回给用户（延迟被拖长）；
         它的槽位继续空转做无效计算（padding / 浪费算力）。
      2. 晚到达的请求必须等整个 batch 结束才能加入（排队延迟）。

    【Orca 的做法：Iteration-Level Scheduling（本文件中的 OrcaEngine）】
    调度粒度从"整个请求"细化为"一次迭代"（生成一个 token 为一次迭代）：
      - 每次迭代结束，调度器重新决策：完成的请求 *立即* 离开 batch 并返回；
      - 等待队列中的请求 *立即* 填补空位（FCFS，论文 Algorithm 1 第 5-14 行）；
      - 配合 Selective Batching，prefill 与 decode 请求可同批执行。
    这就是如今 vLLM / TGI / TensorRT-LLM 中 "continuous batching" 的雏形。
"""

import time
from dataclasses import dataclass, field
from enum import Enum

import torch

from model import BatchItem, KVCache, TinyTransformer


class State(Enum):
    WAITING = "waiting"     # 在请求池中排队（论文中的 request pool）
    PREFILL = "prefill"     # 尚未消化 prompt（initiation phase）
    DECODE = "decode"       # 逐 token 生成中（increment phase）
    FINISHED = "finished"


@dataclass
class Request:
    req_id: int
    prompt: torch.Tensor          # prompt token ids
    max_new_tokens: int           # 演示用：模拟该请求在第 N 个 token 处遇到 <EOS>
    arrival_time: float = 0.0     # 相对到达时间（秒）
    state: State = State.WAITING
    generated: list = field(default_factory=list)
    cache: KVCache = None
    # 统计
    t_arrive: float = 0.0
    t_finish: float = 0.0

    @property
    def latency(self) -> float:
        return self.t_finish - self.t_arrive


# ==========================================================================
# 基线：Request-Level Scheduling（静态批处理）
# ==========================================================================
class StaticBatchingEngine:
    """一个 batch 跑到所有成员全部结束，才换下一个 batch。"""

    def __init__(self, model: TinyTransformer, batch_size: int):
        self.model = model
        self.batch_size = batch_size
        self.iterations = 0
        self.wasted_token_steps = 0   # 已完成请求空转（padding）浪费的 token 步数

    def run(self, requests: list) -> dict:
        t0 = time.perf_counter()
        pending = sorted(requests, key=lambda r: r.arrival_time)

        while pending:
            # —— 组 batch：只能取"此刻已到达"的请求 ——
            now = time.perf_counter() - t0
            arrived = [r for r in pending if r.arrival_time <= now]
            if not arrived:                       # 干等下一个请求到达
                time.sleep(pending[0].arrival_time - now)
                continue
            batch = arrived[: self.batch_size]
            for r in batch:
                pending.remove(r)
                r.t_arrive = max(r.arrival_time, 0.0)
                r.cache = KVCache(self.model.n_layers)
                r.state = State.PREFILL

            # —— 关键缺陷：这个 batch 必须整体跑到底 ——
            while any(r.state != State.FINISHED for r in batch):
                items, members = [], []
                for r in batch:
                    if r.state == State.PREFILL:
                        items.append(BatchItem(r.prompt, 0, r.cache))
                    elif r.state == State.DECODE:
                        items.append(BatchItem(
                            torch.tensor([r.generated[-1]]), r.cache.seq_len, r.cache))
                    else:
                        # 已完成的请求仍占据槽位空转（模拟 padding 的无效计算）
                        items.append(BatchItem(
                            torch.tensor([0]), r.cache.seq_len, r.cache))
                        self.wasted_token_steps += 1
                    members.append(r)

                next_ids = self.model.forward_iteration(items)
                self.iterations += 1
                now = time.perf_counter() - t0

                for r, tok in zip(members, next_ids.tolist()):
                    if r.state == State.FINISHED:
                        continue
                    r.generated.append(tok)
                    r.state = State.DECODE
                    if len(r.generated) >= r.max_new_tokens:   # 模拟遇到 <EOS>
                        r.state = State.FINISHED
                        r.t_finish = now   # 注意：实际要等整个 batch 结束才返回
                # 真实系统中早完成的请求此刻还不能返回 —— 把返回时间推迟到 batch 结束
            batch_end = time.perf_counter() - t0
            for r in batch:
                r.t_finish = batch_end     # 全部请求在 batch 结束时才一起返回！

        return {"makespan": time.perf_counter() - t0}


# ==========================================================================
# Orca：Iteration-Level Scheduling（迭代级调度 / continuous batching）
# ==========================================================================
class OrcaEngine:
    """
    对应论文 Algorithm 1 的简化版：
      循环 { Select() 选出本次迭代的 batch → 执行一次迭代 → 回收完成的请求 }
    """

    def __init__(self, model: TinyTransformer, max_batch_size: int):
        self.model = model
        self.max_batch_size = max_batch_size   # 论文中的 max_bs
        self.iterations = 0

    def run(self, requests: list) -> dict:
        t0 = time.perf_counter()
        pool = sorted(requests, key=lambda r: r.arrival_time)  # request pool
        running: list = []

        while pool or running:
            now = time.perf_counter() - t0

            # ---- Select()：FCFS 从请求池补位（论文 Algorithm 1, line 5-14）----
            while (pool and pool[0].arrival_time <= now
                   and len(running) < self.max_batch_size):
                r = pool.pop(0)
                r.t_arrive = max(r.arrival_time, 0.0)
                r.cache = KVCache(self.model.n_layers)
                r.state = State.PREFILL
                running.append(r)          # ← 新请求"立刻"加入，无需等上个 batch

            if not running:                # 池子里的请求还没到达
                time.sleep(max(0.0, pool[0].arrival_time - now))
                continue

            # ---- 组装本次迭代的输入：prefill 与 decode 混批（靠 selective batching）----
            items = []
            for r in running:
                if r.state == State.PREFILL:
                    items.append(BatchItem(r.prompt, 0, r.cache))
                else:
                    items.append(BatchItem(
                        torch.tensor([r.generated[-1]]), r.cache.seq_len, r.cache))

            # ---- 执行一次迭代：每个请求恰好前进一个 token ----
            next_ids = self.model.forward_iteration(items)
            self.iterations += 1
            now = time.perf_counter() - t0

            # ---- 迭代结束立即结算：完成的请求马上离开并返回 ----
            still_running = []
            for r, tok in zip(running, next_ids.tolist()):
                r.generated.append(tok)
                r.state = State.DECODE
                if len(r.generated) >= r.max_new_tokens:       # 模拟 <EOS>
                    r.state = State.FINISHED
                    r.t_finish = now       # ← 立即返回用户，不等其他请求！
                else:
                    still_running.append(r)
            running = still_running

        return {"makespan": time.perf_counter() - t0}
