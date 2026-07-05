"""
demo_selective_batching.py —— 单独演示 Selective Batching 的关键能力：

  同一次前向迭代中，混合处理
    · 一个正在 prefill 的请求（本次输入 7 个 prompt token）
    · 两个正在 decode 的请求（各输入 1 个 token，且 KV Cache 长度不同）

  传统 [B, L, H] 张量批处理做不到这一点（形状不规则），
  而 Orca 把非 Attention 算子的输入摊平成 [Σtoken, H]，
  只在 Attention 处按请求拆分 —— 于是 7+1+1=9 个 token 一次前向搞定。

运行:  python demo_selective_batching.py
"""

import torch

from model import BatchItem, KVCache, TinyTransformer


def main():
    torch.manual_seed(0)
    model = TinyTransformer()
    model.eval()

    # --- 请求 A：刚到达，处于 prefill 阶段，prompt 有 7 个 token ---
    cache_a = KVCache(model.n_layers)
    item_a = BatchItem(input_ids=torch.randint(0, 999, (7,)), start_pos=0, cache=cache_a)

    # --- 请求 B：已生成到第 20 个位置，处于 decode 阶段 ---
    cache_b = KVCache(model.n_layers)
    warmup_b = BatchItem(torch.randint(0, 999, (20,)), 0, cache_b)
    model.forward_iteration([warmup_b])                     # 先填充 B 的 KV Cache
    item_b = BatchItem(torch.tensor([42]), start_pos=20, cache=cache_b)

    # --- 请求 C：已生成到第 5 个位置，也处于 decode 阶段 ---
    cache_c = KVCache(model.n_layers)
    warmup_c = BatchItem(torch.randint(0, 999, (5,)), 0, cache_c)
    model.forward_iteration([warmup_c])
    item_c = BatchItem(torch.tensor([7]), start_pos=5, cache=cache_c)

    print("本次迭代 batch 组成:")
    print(f"  请求 A: prefill, 输入 7 token, KV 长度 {cache_a.seq_len}")
    print(f"  请求 B: decode,  输入 1 token, KV 长度 {cache_b.seq_len}")
    print(f"  请求 C: decode,  输入 1 token, KV 长度 {cache_c.seq_len}")
    print("  → 三者形状完全不规则, 传统 [B,L,H] batching 无法同批\n")

    next_ids = model.forward_iteration([item_a, item_b, item_c])

    print("一次前向迭代完成 (Linear/FFN 摊平批算 9 个 token, Attention 逐请求拆分):")
    print(f"  请求 A 下一个 token: {next_ids[0].item()},  KV 长度 {cache_a.seq_len} (0→7)")
    print(f"  请求 B 下一个 token: {next_ids[1].item()},  KV 长度 {cache_b.seq_len} (20→21)")
    print(f"  请求 C 下一个 token: {next_ids[2].item()},  KV 长度 {cache_c.seq_len} (5→6)")

    # --- 正确性验证：混批结果应与逐个单独计算完全一致 ---
    torch.manual_seed(0)
    model2 = TinyTransformer(); model2.eval()
    ca, cb, cc = KVCache(4), KVCache(4), KVCache(4)
    ref_a = model2.forward_iteration([BatchItem(item_a.input_ids, 0, ca)])
    model2.forward_iteration([BatchItem(warmup_b.input_ids, 0, cb)])
    ref_b = model2.forward_iteration([BatchItem(torch.tensor([42]), 20, cb)])
    model2.forward_iteration([BatchItem(warmup_c.input_ids, 0, cc)])
    ref_c = model2.forward_iteration([BatchItem(torch.tensor([7]), 5, cc)])

    ok = (next_ids[0] == ref_a[0] and next_ids[1] == ref_b[0] and next_ids[2] == ref_c[0])
    print(f"\n正确性校验 (混批 vs 逐请求单算): {'一致 ✓' if ok else '不一致 ✗'}")


if __name__ == "__main__":
    main()
