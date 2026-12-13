import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from src.models import Seq2SeqCrossTransformer
from src.profiler import get_device_info, compute_attention_flops, benchmark_latency


CROSS_CONFIGS = [
    ("Dense Cross-Attn (h=4)", 4, "dense", "dense"),
    ("Rank-1 Cross-Attn (h=1)", 1, "rank1", "diag"),
    ("Rank-1 Cross-Attn (h=4)", 4, "rank1", "diag"),
    ("Rank-1 Cross-Attn (h=8)", 8, "rank1", "diag"),
    ("Rank-1 Learned-R Cross-Attn (h=4)", 4, "rank1_learned", "diag"),
]


def generate_mqar_batch(batch_size: int, n_k: int, n_q: int, vocab_size: int, device: str):
    """
    Multi-Query Associative Recall (MQAR):
      - Encoder input: n_k = 2 * num_pairs tokens [k_1, v_1, k_2, v_2, ..., k_m, v_m]
      - Decoder input: n_q query keys sampled without replacement from {k_1, ..., k_m}
      - Target output: corresponding values [v_{pi(1)}, ..., v_{pi(n_q)}]
    """
    assert n_k % 2 == 0, "n_k must be even (key-value pairs)"
    num_pairs = n_k // 2
    assert n_q <= num_pairs, "n_q cannot exceed number of key-value pairs"

    half_vocab = vocab_size // 2
    keys = torch.stack([torch.randperm(half_vocab, device=device)[:num_pairs] for _ in range(batch_size)])
    vals = torch.randint(half_vocab, vocab_size, (batch_size, num_pairs), device=device)

    src = torch.empty(batch_size, n_k, dtype=torch.long, device=device)
    src[:, 0::2] = keys
    src[:, 1::2] = vals

    query_idx = torch.stack([torch.randperm(num_pairs, device=device)[:n_q] for _ in range(batch_size)])
    tgt_in = torch.gather(keys, 1, query_idx)
    tgt_out = torch.gather(vals, 1, query_idx)
    return src, tgt_in, tgt_out


def train_and_eval_config(
    num_heads: int,
    qk_mode: str,
    v_mode: str,
    n_k: int,
    d_model: int,
    vocab_size: int,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: str,
) -> dict:
    torch.manual_seed(seed)
    n_q = n_k // 2

    model = Seq2SeqCrossTransformer(
        vocab_size=vocab_size,
        d=d_model,
        num_heads=num_heads,
        num_layers=2,
        max_len=max(n_k, n_q) + 16,
        cross_qk_mode=qk_mode,
        cross_v_mode=v_mode,
        dropout=0.0,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup_steps = max(1, int(0.05 * steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    model.train()
    for _ in range(steps):
        src, tgt_in, tgt_out = generate_mqar_batch(batch_size, n_k, n_q, vocab_size, device)
        logits = model(src, tgt_in)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), tgt_out.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    # Deterministic validation over 32 batches
    model.eval()
    correct, total = 0, 0
    val_gen = torch.Generator(device="cpu").manual_seed(999 + seed)
    with torch.no_grad():
        for _ in range(32):
            torch.manual_seed(int(torch.randint(0, 10**6, (1,), generator=val_gen).item()))
            src, tgt_in, tgt_out = generate_mqar_batch(batch_size, n_k, n_q, vocab_size, device)
            preds = model(src, tgt_in).argmax(dim=-1)
            correct += (preds == tgt_out).sum().item()
            total += tgt_out.numel()

    acc = correct / total
    param_info = model.parameter_breakdown()
    flops_info = compute_attention_flops(n=n_q, d=d_model, qk_mode=qk_mode, v_mode=v_mode, n_k=n_k)
    lat_info = benchmark_latency(
        model.decoder_layers[0].cross_attn,
        n=n_q,
        d=d_model,
        batch_size=32,
        warmup_iters=20 if device == "cpu" else 50,
        timed_iters=50 if device == "cpu" else 200,
        device=device,
        is_cross=True,
        n_k=n_k,
    )

    return {
        "accuracy": round(acc, 4),
        "param_breakdown": param_info,
        "flops_per_layer": flops_info,
        "latency_b32": lat_info,
    }


def main():
    parser = argparse.ArgumentParser(description="Experiment 2: Cross-Attention MQAR Benchmark")
    parser.add_argument("--smoke-test", action="store_true", help="Fast local CPU smoke test")
    args = parser.parse_args()

    hw = get_device_info()
    device = hw["device"]

    if args.smoke_test:
        nk_list = [32]
        d_model = 64
        vocab_size = 64
        steps = 40
        batch_size = 32
        seeds = [11]
    else:
        nk_list = [32, 64]
        d_model = 128
        vocab_size = 64
        steps = 4000
        batch_size = 64
        seeds = [11, 22, 33]

    output = {"hardware": hw, "smoke_test": args.smoke_test, "benchmarks": {}}

    for n_k in nk_list:
        n_q = n_k // 2
        key = f"nk_{n_k}_nq_{n_q}"
        output["benchmarks"][key] = {}

        print(f"\n=== Exp 2: Cross-Attention MQAR (n_k={n_k}, n_q={n_q}, d={d_model}, device={device}) ===")
        header = f"{'Configuration':<35} | {'Accuracy':<17} | {'QKV/Layer':>9} | {'Proj MACs':>9} | {'B=32 ms':>8}"
        print(header)
        print("-" * len(header))

        for label, num_heads, qk_mode, v_mode in CROSS_CONFIGS:
            runs = [
                train_and_eval_config(
                    num_heads=num_heads,
                    qk_mode=qk_mode,
                    v_mode=v_mode,
                    n_k=n_k,
                    d_model=d_model,
                    vocab_size=vocab_size,
                    steps=steps,
                    batch_size=batch_size,
                    lr=3e-3 if args.smoke_test else 2e-3,
                    seed=s,
                    device=device,
                )
                for s in seeds
            ]
            accs = [r["accuracy"] for r in runs]
            acc_mean, acc_std = float(np.mean(accs)), float(np.std(accs))
            ref = runs[0]

            output["benchmarks"][key][label] = {
                "accuracy_mean": round(acc_mean, 4),
                "accuracy_std": round(acc_std, 4),
                "per_seed_accuracy": accs,
                "param_breakdown": ref["param_breakdown"],
                "flops_per_layer": ref["flops_per_layer"],
                "latency_b32": ref["latency_b32"],
            }

            print(
                f"{label:<35} | {acc_mean:.4f} ± {acc_std:.4f} | "
                f"{ref['param_breakdown']['cross_qkv_params_per_layer']:>9,} | "
                f"{ref['flops_per_layer']['projection_macs']:>9,} | "
                f"{ref['latency_b32']['ms_per_sample']:>8.4f}"
            )

    out_path = Path("results/exp2_cross_attention.json")
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\nSaved Cross-Attention results to {out_path}")


if __name__ == "__main__":
    main()