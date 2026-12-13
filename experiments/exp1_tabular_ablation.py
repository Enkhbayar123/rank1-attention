import json
from pathlib import Path
import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, load_wine, load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.models import FrozenAttentionFeatureExtractor
from src.profiler import compute_attention_flops, benchmark_latency


CONFIGS = [
    ("Dense Q/K + Dense V (Baseline)", "dense", "dense"),
    ("Rank-1 Q/K + Dense V (Ablation 1)", "rank1", "dense"),
    ("Dense Q/K + Diag V (Ablation 2)", "dense", "diag"),
    ("Rank-1 Q/K + Diag V (Proposed)", "rank1", "diag"),
]

SEEDS = [11, 22, 33, 44, 55]
D_MODEL = 64


def load_datasets():
    return {
        "Breast Cancer": load_breast_cancer(return_X_y=True),
        "Wine": load_wine(return_X_y=True),
        "Digits": load_digits(return_X_y=True),
    }


def run_ablation():
    datasets = load_datasets()
    results = {}

    for ds_name, (X_raw, y_raw) in datasets.items():
        n_tokens = X_raw.shape[1]
        results[ds_name] = {"n_tokens": n_tokens, "d_model": D_MODEL, "configs": {}}

        print(f"\n==================== {ds_name} (n={n_tokens}, d={D_MODEL}) ====================")
        header = (
            f"{'Configuration':<34} | {'Accuracy':<17} | {'Macro-F1':<17} | "
            f"{'Params':>7} | {'Proj MACs':>9} | {'B=1 ms':>8} | {'B=32 ms':>8}"
        )
        print(header)
        print("-" * len(header))

        for label, qk_mode, v_mode in CONFIGS:
            accs, f1s = [], []

            for seed in SEEDS:
                # Stratified 75/25 split (4-fold CV first fold gives exact 75/25 stratified split per seed)
                skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
                train_idx, test_idx = next(skf.split(X_raw, y_raw))

                # Fit scaler strictly on training split
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_raw[train_idx])
                X_test = scaler.transform(X_raw[test_idx])
                y_train, y_test = y_raw[train_idx], y_raw[test_idx]

                # Seeded frozen attention extractor (unit-variance init)
                extractor = FrozenAttentionFeatureExtractor(
                    d=D_MODEL, qk_mode=qk_mode, v_mode=v_mode, seed=seed, init_std=1.0 / np.sqrt(D_MODEL)
                )

                Z_train = extractor(torch.tensor(X_train, dtype=torch.float32)).numpy().astype(np.float64)
                Z_test = extractor(torch.tensor(X_test, dtype=torch.float32)).numpy().astype(np.float64)

                clf = LogisticRegression(max_iter=2000, C=1.0, solver="saga", random_state=seed)
                clf.fit(Z_train, y_train)
                preds = clf.predict(Z_test)

                accs.append(accuracy_score(y_test, preds))
                f1s.append(f1_score(y_test, preds, average="macro"))

            # Profile parameters, MACs/FLOPs, and warm-up latency
            ref_extractor = FrozenAttentionFeatureExtractor(d=D_MODEL, qk_mode=qk_mode, v_mode=v_mode, seed=11)
            qkv_params = ref_extractor.attn.count_qkv_params()
            flops_info = compute_attention_flops(n=n_tokens, d=D_MODEL, qk_mode=qk_mode, v_mode=v_mode)
            lat_b1 = benchmark_latency(ref_extractor.attn, n=n_tokens, d=D_MODEL, batch_size=1)
            lat_b32 = benchmark_latency(ref_extractor.attn, n=n_tokens, d=D_MODEL, batch_size=32)

            acc_mean, acc_std = float(np.mean(accs)), float(np.std(accs))
            f1_mean, f1_std = float(np.mean(f1s)), float(np.std(f1s))

            results[ds_name]["configs"][label] = {
                "qk_mode": qk_mode,
                "v_mode": v_mode,
                "accuracy_mean": round(acc_mean, 4),
                "accuracy_std": round(acc_std, 4),
                "macro_f1_mean": round(f1_mean, 4),
                "macro_f1_std": round(f1_std, 4),
                "per_seed_accuracy": [round(float(a), 4) for a in accs],
                "per_seed_macro_f1": [round(float(f), 4) for f in f1s],
                "qkv_params": qkv_params,
                "flops": flops_info,
                "latency_b1": lat_b1,
                "latency_b32": lat_b32,
            }

            print(
                f"{label:<34} | {acc_mean:.4f} ± {acc_std:.4f} | {f1_mean:.4f} ± {f1_std:.4f} | "
                f"{qkv_params:>7,} | {flops_info['projection_macs']:>9,} | "
                f"{lat_b1['ms_per_sample']:>8.4f} | {lat_b32['ms_per_sample']:>8.4f}"
            )

    out_path = Path("results/raw_metrics.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved complete 2x2 ablation metrics to {out_path}")


if __name__ == "__main__":
    run_ablation()