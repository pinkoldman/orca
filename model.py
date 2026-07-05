"""
model.py —— 实现 Orca 论文核心技术之二：Selective Batching（选择性批处理）

对应论文 §4.1 (Selective Batching)：

    传统 batching 要求 batch 内所有请求的输入张量形状一致 [B, L, H]，
    但在 iteration-level scheduling 下，一个 batch 里可能同时存在：
      - 处于 prefill（论文中叫 initiation phase）的请求，本次输入 L 个 token
      - 处于 decode（increment phase）的请求，本次输入 1 个 token
    且各请求的 KV Cache 长度互不相同，无法直接拼成规则张量。

    Orca 的观察：Transformer 中并非所有算子都需要"按请求区分"。
      - Linear（QKV 投影 / 输出投影 / FFN）、LayerNorm、GeLU 等算子
        是 token 级别的：把所有请求的 token 摊平成 [ΣL, H] 一个大矩阵
        即可一次性批量计算（论文 Figure 4 中的 flatten）。
      - 只有 Attention 算子必须区分请求（每个请求有自己的 KV Cache 和
        序列长度），因此对 Attention 做 Split，逐请求计算，再 Merge。

    这就是 "selective"（选择性）的含义：只对 Attention 拆分，其余算子合并批处理。
"""

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# 每个请求独立的 KV Cache（对应论文 §4.2 中由 Engine 按请求维护的 Attention K/V manager）
# --------------------------------------------------------------------------
class KVCache:
    """一个请求专属的 KV 缓存：每层保存 [n_heads, seq_len, head_dim] 的 K 和 V。"""

    def __init__(self, n_layers: int):
        self.k = [None] * n_layers  # type: list
        self.v = [None] * n_layers  # type: list

    def append(self, layer: int, k_new: torch.Tensor, v_new: torch.Tensor):
        """把本次迭代新算出的 K/V 追加到缓存尾部，并返回完整 K/V。"""
        if self.k[layer] is None:
            self.k[layer], self.v[layer] = k_new, v_new
        else:
            self.k[layer] = torch.cat([self.k[layer], k_new], dim=1)
            self.v[layer] = torch.cat([self.v[layer], v_new], dim=1)
        return self.k[layer], self.v[layer]

    @property
    def seq_len(self) -> int:
        return 0 if self.k[0] is None else self.k[0].shape[1]


# --------------------------------------------------------------------------
# 一次迭代中、batch 内单个请求的元信息
# --------------------------------------------------------------------------
@dataclass
class BatchItem:
    input_ids: torch.Tensor      # 本次迭代要处理的 token（prefill 时是整个 prompt，decode 时是 1 个）
    start_pos: int               # 这些 token 在序列中的起始位置（= 已缓存长度）
    cache: KVCache               # 该请求的 KV Cache


class SelectiveBatchingBlock(nn.Module):
    """一个 Transformer Decoder Block，按 Orca 的方式做选择性批处理。"""

    def __init__(self, d_model: int, n_heads: int, layer_idx: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.layer_idx = layer_idx

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)      # ← 可合并批处理
        self.proj = nn.Linear(d_model, d_model)          # ← 可合并批处理
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(                        # ← 可合并批处理
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, items: list) -> torch.Tensor:
        """
        x: [total_tokens, d_model] —— 所有请求的 token 摊平后拼接在一起。
        对应论文 Figure 4：
          Linear/LayerNorm 直接作用在摊平张量上（Batched）；
          Attention 先 Split → 逐请求 Attention → Merge。
        """
        # ===== ① 非 Attention 算子：整块批量计算（token 级，无需区分请求）=====
        h = self.ln1(x)
        qkv = self.qkv(h)  # [total_tokens, 3*d_model]，一次大矩阵乘搞定所有请求

        # ===== ② Attention：Split，逐请求计算（每个请求 KV 长度不同）=====
        attn_outputs = []
        offset = 0
        for item in items:
            n = item.input_ids.shape[0]           # 该请求本次贡献的 token 数
            q, k, v = qkv[offset:offset + n].chunk(3, dim=-1)
            offset += n

            # [n, d] -> [n_heads, n, head_dim]
            def to_heads(t):
                return t.view(n, self.n_heads, self.head_dim).transpose(0, 1)

            q, k, v = to_heads(q), to_heads(k), to_heads(v)

            # 追加进该请求自己的 KV Cache，拿到完整历史 K/V
            k_full, v_full = item.cache.append(self.layer_idx, k, v)
            past = k_full.shape[1] - n

            # 因果掩码：第 i 个新 token 只能看见位置 <= past + i 的 token
            scores = q @ k_full.transpose(-1, -2) / math.sqrt(self.head_dim)
            if n > 1:  # prefill 阶段才需要显式掩码；decode 单 token 可见全部历史
                mask = torch.arange(k_full.shape[1]) > (
                    past + torch.arange(n).unsqueeze(1)
                )
                scores = scores.masked_fill(mask, float("-inf"))
            attn = F.softmax(scores, dim=-1) @ v_full   # [n_heads, n, head_dim]
            attn = attn.transpose(0, 1).reshape(n, -1)  # Merge 回 [n, d_model]
            attn_outputs.append(attn)

        # ===== ③ Merge：重新拼回摊平张量，继续批量计算 =====
        a = torch.cat(attn_outputs, dim=0)               # [total_tokens, d_model]
        x = x + self.proj(a)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    """一个极小的 GPT 风格模型，仅用于演示调度与批处理逻辑（权重随机）。"""

    def __init__(self, vocab_size=1000, d_model=128, n_heads=4, n_layers=4, max_pos=2048):
        super().__init__()
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_pos, d_model)
        self.blocks = nn.ModuleList(
            SelectiveBatchingBlock(d_model, n_heads, i) for i in range(n_layers)
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    @torch.no_grad()
    def forward_iteration(self, items: list) -> torch.Tensor:
        """
        执行"一次迭代"（论文中的 one iteration）：
        batch 中每个请求前进一步 —— prefill 请求消化整个 prompt，
        decode 请求生成 1 个新 token。二者可以共存于同一个 batch！
        返回每个请求下一个 token 的 id，形状 [len(items)]。
        """
        tokens = torch.cat([it.input_ids for it in items])            # 摊平
        positions = torch.cat([
            torch.arange(it.start_pos, it.start_pos + it.input_ids.shape[0])
            for it in items
        ])
        x = self.tok_emb(tokens) + self.pos_emb(positions)            # [ΣL, d]

        for block in self.blocks:
            x = block(x, items)

        logits = self.head(self.ln_f(x))                              # [ΣL, vocab]

        # 每个请求只取其"最后一个 token"的 logits 来预测下一个 token
        next_ids, offset = [], 0
        for it in items:
            n = it.input_ids.shape[0]
            next_ids.append(logits[offset + n - 1].argmax())
            offset += n
        return torch.stack(next_ids)
