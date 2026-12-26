import argparse
import json
import math
import urllib.request
from pathlib import Path
import numpy as np
import torch

from src.models import MiniGPT
from src.profiler import get_device_info, compute_attention_flops, benchmark_latency


LLM_CONFIGS = [
    ("1. Dense Q/K + Dense V (Exact)", "dense_dense", None, False),
    ("2. Rank-1 Q/K + Dense V (Exact)", "rank1_dense", None, False),
    ("3. Dense Q/K + Diag V (Exact)", "dense_diag", None, False),
    ("4. Rank-1 Q/K + Diag V (Exact)", "rank1_diag", None, False),
    ("5a. Rank-1 + Chebyshev (K=4)", "chebyshev_rank1", 4, False),
    ("5b. Rank-1 + Chebyshev (K=6)", "chebyshev_rank1", 6, False),
    ("5c. Rank-1 + Chebyshev (K=8)", "chebyshev_rank1", 8, False),
    ("6. Rank-1 Exact + Phi_{4,4} Act", "rank1_diag", None, True),
    ("Linear Transformer (ELU+1)", "linear_transformer", None, False),
    ("Performer (FAVOR+, M=64)",   "performer",          None, False),
    ("MQA (Shared KV Head)",       "mqa",                None, False),
]

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
WIKITEXT2_TRAIN_URL = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt"
WIKITEXT2_VALID_URL = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt"


def prepare_dataset(dataset_name: str, data_dir: Path = Path("data")) -> tuple:
    data_dir.mkdir(parents=True, exist_ok=True)

    if dataset_name == "shakespeare":
        txt_path = data_dir / "tinyshakespeare.txt"
        if not txt_path.exists():
            urllib.request.urlretrieve(SHAKESPEARE_URL, txt_path)
        text = txt_path.read_text(encoding="utf-8")
        chars = sorted(list(set(text)))
        stoi = {ch: i for i, ch in enumerate(chars)}
        ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        split = int(0.9 * len(ids))
        return ids[:split], ids[split:], len(chars)

    elif dataset_name == "wikitext2":
        tr_path = data_dir / "wikitext2_train.txt"
        va_path = data_dir / "wikitext2_valid.txt"
        if not tr_path.exists():
            urllib.request.urlretrieve(WIKITEXT2_TRAIN_URL, tr_path)
        if not va_path.exists():
            urllib.request.urlretrieve(WIKITEXT2_VALID_URL, va_path)

        train_text = tr_path.read_text(encoding="utf-8")
        valid_text = va_path.read_text(encoding="utf-8")

        # Use tiktoken GPT-2 BPE if installed; otherwise deterministic word-level vocabulary
        try:
            import tiktoken
            enc = tiktoken.get_encoding("gpt2")
            train_ids = torch.tensor(enc.encode(train_text), dtype=torch.long)
            valid_ids = torch.tensor(enc.encode(valid_text), dtype=torch.long)
            return train_ids, valid_ids, enc.n_vocab
        except ImportError:
            train_tokens = train_text.split()
            valid_tokens = valid_text.split()
            vocab = {"<unk>": 0}
            for tok in train_tokens:
                if tok not in vocab:
                    vocab[tok] = len(vocab)
            train_ids = torch.tensor([vocab[t] for t in train_tokens], dtype=torch.long)
            valid_ids = torch.tensor([vocab.get(t, 0) for t in valid_tokens], dtype=torch.long)
            return train_ids, valid_ids, len(vocab)

    raise ValueError(f"Unknown dataset: {dataset_name}")


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: str):
    if data.device.type != device:
        data = data.to(device)
    ix = torch.randint(len(data) - seq_len - 1, (batch_size,), device=device)
    offsets = torch.arange(seq_len, device=device).unsqueeze(0)
    idx = ix.unsqueeze(1) + offsets
    return data[idx], data[idx + 1]


@torch.no_grad()
def evaluate_ppl(
    model: MiniGPT,
    val_data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: str,
    eval_batches: int = 40,
) -> tuple:
    model.eval()
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    losses = []
    stride = max(1, (len(val_data) - seq_len - 1) // eval_batches)
    for b in range(eval_batches):
        start = (b * stride) % (len(val_data) - seq_len - 1)
        x = val_data[start : start + seq_len].unsqueeze(0).expand(batch_size, -1).to(device)
        y = val_data[start + 1 : start + 1 + seq_len].unsqueeze(0).expand(batch_size, -1).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _, loss = model(x, y)
        losses.append(loss.item())
    mean_loss = float(np.mean(losses))
    ppl = float(math.exp(min(mean_loss, 20.0)))
    return round(mean_loss, 4), round(ppl, 3)


def train_lm_variant(
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    vocab_size: int,
    attn_variant: str,
    chebyshev_degree: int,
    use_chebyshev_act: bool,
    d_model: int,
    num_heads: int,
    num_layers: int,
    seq_len: int,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: str,
    smoke_test: bool = False,
) -> dict:
    torch.manual_seed(seed)
    model = MiniGPT(
        vocab_size=vocab_size,
        d=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        max_seq_len=seq_len,
        attn_variant=attn_variant,
        chebyshev_degree=chebyshev_degree if chebyshev_degree is not None else 6,
        use_chebyshev_act=use_chebyshev_act,
        act_rank_R=4,
        act_degree_K=4,
        dropout=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    # bfloat16 avoids FP16 GradScaler overflow on 50k-vocab cross-entropy + Chebyshev polynomials
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    train_data_dev = train_data.to(device)

    model.train()
    for _ in range(steps):
        xb, yb = get_batch(train_data_dev, batch_size, seq_len, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _, loss = model(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    val_loss, val_ppl = evaluate_ppl(
        model,
        val_data,
        batch_size=min(batch_size, 16),
        seq_len=seq_len,
        device=device,
        eval_batches=10 if smoke_test else 40,
    )

    param_info = model.parameter_breakdown()
    qk_mode = "dense" if attn_variant.startswith("dense") else "rank1"
    v_mode = "dense" if attn_variant.endswith("dense") else "diag"
    flops_info = compute_attention_flops(
        n=seq_len, d=d_model, qk_mode=qk_mode, v_mode=v_mode, chebyshev_degree=chebyshev_degree
    )

    batch_sizes = [1, 16] if smoke_test else [1, 16, 64]
    latencies = {}
    for bs in batch_sizes:
        latencies[f"B={bs}"] = benchmark_latency(
            model.blocks[0].attn,
            n=seq_len,
            d=d_model,
            batch_size=bs,
            warmup_iters=15 if smoke_test else 50,
            timed_iters=40 if smoke_test else 200,
            device=device,
        )

    return {
        "val_loss": val_loss,
        "val_ppl": val_ppl,
        "param_breakdown": param_info,
        "attn_flops_per_layer": flops_info,
        "latencies": latencies,
    }


def main():
    parser = argparse.ArgumentParser(description="Experiment 3: Small Causal LLM Benchmark")
    parser.add_argument("--smoke-test", action="store_true", help="Fast local CPU smoke test")
    parser.add_argument("--datasets", nargs="+", default=["shakespeare", "wikitext2"])
    parser.add_argument(
        "--only-cheb",
        action="store_true",
        help="Run only configs 5a, 5b, 5c, and 6 (Chebyshev variants + Phi_{4,4} activation)",
    )
    parser.add_argument(
        "--only-sota",
        action="store_true",
        help="Run only Linear Transformer, Performer, and MQA baselines",
    )
    parser.add_argument("--out", type=str, default=None, help="Optional custom output JSON path")
    args = parser.parse_args()

    hw = get_device_info()
    device = hw["device"]

    if args.only_cheb:
        active_configs = [cfg for cfg in LLM_CONFIGS if cfg[0].startswith(("5a", "5b.", "5c.", "6."))]
    elif args.only_sota:
        active_configs = [
            cfg for cfg in LLM_CONFIGS
            if cfg[1] in ("performer", "mqa")
        ]
    else:
        active_configs = LLM_CONFIGS

    if args.smoke_test:
        datasets = ["shakespeare"]
        d_model, num_heads, num_layers, seq_len = 64, 4, 2, 64
        steps, batch_size, lr = 30, 16, 1e-3
        seeds = [11]
    else:
        datasets = args.datasets
        d_model, num_heads, num_layers, seq_len = 256, 8, 4, 256
        steps, batch_size, lr = 3000, 32, 6e-4
        seeds = [11, 22, 33]

    results = {"hardware": hw, "smoke_test": args.smoke_test, "datasets": {}}

    for ds_name in datasets:
        train_data, val_data, vocab_size = prepare_dataset(ds_name)
        results["datasets"][ds_name] = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "seq_len": seq_len,
            "configs": {},
        }

        print(f"\n=== Exp 3: Small Causal LLM on {ds_name} (vocab={vocab_size}, d={d_model}, h={num_heads}, L={num_layers}, n={seq_len}) ===")
        header = f"{'Model Variant':<33} | {'Val PPL':<17} | {'QKV/Layer':>9} | {'Act Params':>10} | {'Attn MACs':>10} | {'B=16 ms':>8}"
        print(header)
        print("-" * len(header))

        for label, variant, deg, use_act in active_configs:
            runs = [
                train_lm_variant(
                    train_data=train_data,
                    val_data=val_data,
                    vocab_size=vocab_size,
                    attn_variant=variant,
                    chebyshev_degree=deg,
                    use_chebyshev_act=use_act,
                    d_model=d_model,
                    num_heads=num_heads,
                    num_layers=num_layers,
                    seq_len=seq_len,
                    steps=steps,
                    batch_size=batch_size,
                    lr=lr,
                    seed=s,
                    device=device,
                    smoke_test=args.smoke_test,
                )
                for s in seeds
            ]

            ppls = [r["val_ppl"] for r in runs]
            ppl_mean, ppl_std = float(np.mean(ppls)), float(np.std(ppls))
            ref = runs[0]

            results["datasets"][ds_name]["configs"][label] = {
                "val_ppl_mean": round(ppl_mean, 3),
                "val_ppl_std": round(ppl_std, 3),
                "per_seed_ppl": ppls,
                "param_breakdown": ref["param_breakdown"],
                "attn_flops_per_layer": ref["attn_flops_per_layer"],
                "latencies": ref["latencies"],
            }

            print(
                f"{label:<33} | {ppl_mean:>7.2f} ± {ppl_std:<6.2f} | "
                f"{ref['param_breakdown']['qkv_params_per_layer']:>9,} | "
                f"{ref['param_breakdown']['cheb_activation_params_total']:>10,} | "
                f"{ref['attn_flops_per_layer']['total_macs']:>10,} | "
                f"{ref['latencies']['B=16']['ms_per_sample']:>8.4f}"
            )

        if args.only_cheb:
            default_out = "results/exp3_small_llm_cheb.json"
        elif args.only_sota:
            default_out = "results/exp3_small_llm_sota.json"
        else:
            default_out = "results/exp3_small_llm.json"

    out_path = Path(args.out if args.out else default_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Small Causal LLM results to {out_path}")


if __name__ == "__main__":
    main()


"""
=== Exp 3: Small Causal LLM on wikitext2 (vocab=50257, d=256, h=8, L=4, n=256) ===
Model Variant                     | Val PPL           | QKV/Layer | Act Params |  Attn MACs |  B=16 ms
------------------------------------------------------------------------------------------------------
1. Dense Q/K + Dense V (Exact)    |  236.64 ± 2.88   |   196,608 |          0 | 83,886,080 |   0.1169
2. Rank-1 Q/K + Dense V (Exact)   |  222.77 ± 1.50   |    66,048 |          0 | 33,751,040 |   0.1045
/content/rank1-attention/experiments/exp3_small_llm.py:153: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
  scheduler.step()
3. Dense Q/K + Diag V (Exact)     |  223.42 ± 2.58   |   131,328 |          0 | 67,174,400 |   0.1099
4. Rank-1 Q/K + Diag V (Exact)    |  221.74 ± 1.20   |       768 |          0 | 17,039,360 |   0.0958

=== Exp 3: Small Causal LLM on wikitext2 (vocab=50257, d=256, h=8, L=4, n=256) ===
Model Variant                     | Val PPL           | QKV/Layer | Act Params |  Attn MACs |  B=16 ms
------------------------------------------------------------------------------------------------------
5a. Rank-1 + Chebyshev (K=4)      |  318.88 ± 66.17  |       768 |          0 |    851,968 |   0.1043
5b. Rank-1 + Chebyshev (K=6)      |  228.06 ± 0.75   |       768 |          0 |  1,114,112 |   0.1529
5c. Rank-1 + Chebyshev (K=8)      |  222.42 ± 0.48   |       768 |          0 |  1,376,256 |   0.1890
6. Rank-1 Exact + Phi_{4,4} Act   |  222.93 ± 2.78   |       768 |     16,400 | 17,039,360 |   0.0979

=== Exp 3: Small Causal LLM on shakespeare (vocab=65, d=256, h=8, L=4, n=256) ===
Model Variant                     | Val PPL           | QKV/Layer | Act Params |  Attn MACs |  B=16 ms
------------------------------------------------------------------------------------------------------
Linear Transformer (ELU+1)        |   10.43 ± 0.13   |   196,608 |          0 | 17,039,360 |   0.2920
Performer (FAVOR+, M=64)          |    9.53 ± 0.05   |   196,608 |          0 | 17,039,360 |   0.5778
MQA (Shared KV Head)              |   10.31 ± 0.05   |    81,920 |          0 | 17,039,360 |   0.1305

=== Exp 3: Small Causal LLM on wikitext2 (vocab=50257, d=256, h=8, L=4, n=256) ===
Model Variant                     | Val PPL           | QKV/Layer | Act Params |  Attn MACs |  B=16 ms
------------------------------------------------------------------------------------------------------
Linear Transformer (ELU+1)        |  223.87 ± 2.05   |   196,608 |          0 | 17,039,360 |   0.2924
"""