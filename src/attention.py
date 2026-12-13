import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class StructuredAttention(nn.Module):
    """
    Unified self-attention module supporting the 2x2 component ablation:
      - qk_mode: 'dense' (W_Q, W_K in R^{d x d}) or 'rank1' (W_Q = q 1^T, W_K = k 1^T)
      - v_mode:  'dense' (W_V in R^{d x d}) or 'diag' (W_V = diag(v))
    """

    def __init__(self, d: int, qk_mode: str = "rank1", v_mode: str = "diag", init_std: float = 0.02):
        super().__init__()
        assert qk_mode in ("dense", "rank1"), f"Invalid qk_mode: {qk_mode}"
        assert v_mode in ("dense", "diag"), f"Invalid v_mode: {v_mode}"

        self.d = d
        self.qk_mode = qk_mode
        self.v_mode = v_mode
        self.scale = 1.0 / math.sqrt(d)

        # Query & Key projections
        if qk_mode == "dense":
            self.W_Q = nn.Parameter(torch.empty(d, d))
            self.W_K = nn.Parameter(torch.empty(d, d))
            nn.init.normal_(self.W_Q, mean=0.0, std=init_std)
            nn.init.normal_(self.W_K, mean=0.0, std=init_std)
        else:
            self.q = nn.Parameter(torch.empty(d))
            self.k = nn.Parameter(torch.empty(d))
            nn.init.normal_(self.q, mean=0.0, std=init_std)
            nn.init.normal_(self.k, mean=0.0, std=init_std)

        # Value projection
        if v_mode == "dense":
            self.W_V = nn.Parameter(torch.empty(d, d))
            nn.init.normal_(self.W_V, mean=0.0, std=init_std)
        else:
            self.v = nn.Parameter(torch.empty(d))
            nn.init.ones_(self.v)

    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        """
        x: (B, n, d) or (n, d)
        Returns: attention output Y with the same shape as x
        """
        single_sample = x.ndim == 2
        if single_sample:
            x = x.unsqueeze(0)

        B, n, d = x.shape

        # 1. Scaled attention scores S = Q K^T / sqrt(d)
        if self.qk_mode == "dense":
            Q = x @ self.W_Q                          # (B, n, d)
            K = x @ self.W_K                          # (B, n, d)
            S = torch.bmm(Q, K.transpose(1, 2)) * self.scale
        else:
            # Exact collapse: Q K^T / sqrt(d) = sqrt(d) (X q)(X k)^T
            a = torch.einsum("bnd,d->bn", x, self.q)  # (B, n)
            b = torch.einsum("bnd,d->bn", x, self.k)  # (B, n)
            S = math.sqrt(d) * torch.bmm(a.unsqueeze(2), b.unsqueeze(1))

        if causal:
            mask = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
            S = S.masked_fill(mask, float("-inf"))

        A = F.softmax(S, dim=-1)                      # (B, n, n)

        # 2. Value projection V
        if self.v_mode == "dense":
            V = x @ self.W_V                          # (B, n, d)
        else:
            V = x * self.v                            # (B, n, d) via broadcasting

        Y = torch.bmm(A, V)                           # (B, n, d)
        return Y.squeeze(0) if single_sample else Y

    def count_qkv_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def verify_algebraic_equivalence(d: int = 64, n: int = 16, batch_size: int = 4, tol: float = 1e-5) -> None:
    """
    Verifies:
      1. Exact equivalence between explicit matrix products (X q 1^T)(X k 1^T)^T / sqrt(d)
         and collapsed outer product sqrt(d) (X q)(X k)^T.
      2. Exact equivalence between X diag(v) and element-wise X * v.
      3. Exact QKV parameter counts for all four 2x2 configurations.
    """
    torch.manual_seed(42)
    x = torch.randn(batch_size, n, d)
    ones = torch.ones(d)

    # Instantiate rank1 + diag module
    attn = StructuredAttention(d=d, qk_mode="rank1", v_mode="diag")
    with torch.no_grad():
        nn.init.normal_(attn.v, mean=0.0, std=0.5)

    # Collapsed forward pass
    y_collapsed = attn(x)

    # Explicit d x d matrix construction
    W_Q_explicit = torch.outer(attn.q, ones)          # (d, d)
    W_K_explicit = torch.outer(attn.k, ones)          # (d, d)
    W_V_explicit = torch.diag(attn.v)                 # (d, d)

    Q_exp = x @ W_Q_explicit
    K_exp = x @ W_K_explicit
    V_exp = x @ W_V_explicit
    S_exp = torch.bmm(Q_exp, K_exp.transpose(1, 2)) / math.sqrt(d)
    y_explicit = torch.bmm(F.softmax(S_exp, dim=-1), V_exp)

    max_diff = (y_collapsed - y_explicit).abs().max().item()
    assert max_diff < tol, f"Algebraic mismatch: max_diff={max_diff} >= {tol}"

    # Parameter count assertions
    expected_counts = {
        ("dense", "dense"): 3 * (d ** 2),
        ("rank1", "dense"): 2 * d + (d ** 2),
        ("dense", "diag"):  2 * (d ** 2) + d,
        ("rank1", "diag"):  3 * d,
    }

    print(f"=== Step 2 Verification (d={d}, n={n}, B={batch_size}) ===")
    print(f"[PASS] Exact score & value collapse verified (max abs diff = {max_diff:.2e} < {tol:.0e})")
    for (qk_m, v_m), expected in expected_counts.items():
        m = StructuredAttention(d=d, qk_mode=qk_m, v_mode=v_m)
        actual = m.count_qkv_params()
        assert actual == expected, f"Param mismatch for ({qk_m}, {v_m}): {actual} != {expected}"
        print(f"[PASS] Config ({qk_m:5s}, {v_m:5s}): QKV params = {actual:,} (expected {expected:,})")


if __name__ == "__main__":
    verify_algebraic_equivalence(d=64)