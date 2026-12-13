import time
import torch
from src.attention import StructuredAttention


def compute_attention_flops(n: int, d: int, qk_mode: str, v_mode: str) -> dict:
    """
    Computes exact multiply-accumulate operations (MACs) and FLOPs (2 * MACs)
    for a single sample of sequence length n and dimension d.
    """
    # 1. Q & K projections
    if qk_mode == "dense":
        qk_proj_macs = 2 * n * (d ** 2)
    else:
        qk_proj_macs = 2 * n * d

    # 2. Score matrix Q K^T / sqrt(d)
    if qk_mode == "dense":
        score_macs = (n ** 2) * d
    else:
        score_macs = n ** 2  # outer product a b^T

    # 3. Value projection
    if v_mode == "dense":
        v_proj_macs = n * (d ** 2)
    else:
        v_proj_macs = n * d  # element-wise X * v

    # 4. Attention-Value aggregation A V
    av_macs = (n ** 2) * d

    total_macs = qk_proj_macs + score_macs + v_proj_macs + av_macs
    return {
        "projection_macs": qk_proj_macs + v_proj_macs,
        "interaction_macs": score_macs + av_macs,
        "total_macs": total_macs,
        "total_flops": 2 * total_macs,
    }


@torch.no_grad()
def benchmark_latency(
    attn: StructuredAttention,
    n: int,
    d: int,
    batch_size: int = 1,
    warmup_iters: int = 50,
    timed_iters: int = 200,
) -> dict:
    """
    Measures wall-clock forward latency after warmup_iters.
    """
    attn.eval()
    x = torch.randn(batch_size, n, d)

    for _ in range(warmup_iters):
        _ = attn(x)

    start = time.perf_counter()
    for _ in range(timed_iters):
        _ = attn(x)
    elapsed = time.perf_counter() - start

    ms_per_batch = (elapsed / timed_iters) * 1000.0
    ms_per_sample = ms_per_batch / batch_size
    return {
        "batch_size": batch_size,
        "ms_per_batch": round(ms_per_batch, 5),
        "ms_per_sample": round(ms_per_sample, 5),
    }