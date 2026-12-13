import time
import torch
import torch.nn as nn


def get_device_info() -> dict:
    if torch.cuda.is_available():
        return {
            "device": "cuda",
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_total_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1),
        }
    return {"device": "cpu", "gpu_name": "CPU", "vram_total_mb": 0.0}


def compute_attention_flops(
    n: int,
    d: int,
    qk_mode: str,
    v_mode: str,
    n_k: int = None,
    chebyshev_degree: int = None,
) -> dict:
    """
    Computes exact single-sample multiply-accumulate operations (MACs) and FLOPs (2 * MACs)
    for self-attention (n_k=None), cross-attention (n_k != n), and Chebyshev O(K n d) attention.
    """
    if n_k is None:
        n_k = n

    if chebyshev_degree is not None:
        # O(K n d) Chebyshev associative contraction
        proj_macs = (n + 2 * n_k) * d
        inter_macs = (chebyshev_degree + 1) * (n + n_k) * d
        total_macs = proj_macs + inter_macs
        return {
            "projection_macs": proj_macs,
            "interaction_macs": inter_macs,
            "total_macs": total_macs,
            "total_flops": 2 * total_macs,
        }

    # Q & K projections
    if qk_mode == "dense":
        qk_proj_macs = (n + n_k) * (d ** 2)
    elif qk_mode == "rank1_learned":
        qk_proj_macs = (n + n_k) * d + d  # projections + inner product of right factors
    else:
        qk_proj_macs = (n + n_k) * d

    # Score matrix S in R^{n x n_k}
    if qk_mode == "dense":
        score_macs = n * n_k * d
    else:
        score_macs = n * n_k  # outer product

    # Value projection on memory length n_k
    if v_mode == "dense":
        v_proj_macs = n_k * (d ** 2)
    else:
        v_proj_macs = n_k * d

    # Attention-Value aggregation A V
    av_macs = n * n_k * d

    total_macs = qk_proj_macs + score_macs + v_proj_macs + av_macs
    return {
        "projection_macs": qk_proj_macs + v_proj_macs,
        "interaction_macs": score_macs + av_macs,
        "total_macs": total_macs,
        "total_flops": 2 * total_macs,
    }


@torch.no_grad()
def benchmark_latency(
    attn: nn.Module,
    n: int,
    d: int,
    batch_size: int = 1,
    warmup_iters: int = 50,
    timed_iters: int = 200,
    device: str = None,
    is_cross: bool = False,
    n_k: int = None,
) -> dict:
    """
    Measures warm-up batched forward latency and peak GPU VRAM (when CUDA is active).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if n_k is None:
        n_k = n

    attn = attn.to(device).eval()
    x_q = torch.randn(batch_size, n, d, device=device)
    x_k = torch.randn(batch_size, n_k, d, device=device) if is_cross else None

    for _ in range(warmup_iters):
        _ = attn(x_q, x_k) if is_cross else attn(x_q)

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    for _ in range(timed_iters):
        _ = attn(x_q, x_k) if is_cross else attn(x_q)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 3) if device == "cuda" else 0.0
    )

    ms_per_batch = (elapsed / timed_iters) * 1000.0
    ms_per_sample = ms_per_batch / batch_size
    return {
        "device": device,
        "batch_size": batch_size,
        "ms_per_batch": round(ms_per_batch, 5),
        "ms_per_sample": round(ms_per_sample, 5),
        "peak_vram_mb": peak_vram_mb,
    }