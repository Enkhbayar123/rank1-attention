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

class StructuredCrossAttention(nn.Module):
    """
    Multi-head Cross-Attention supporting both Dense and Rank-1 + Diagonal parameterizations:
      - Dense: W_Q, W_K, W_V in R^{d x d} -> 3 d^2 QKV parameters
      - Rank-1 + Diag: per-head vectors q_r, k_r, v_r in R^{d_h} (d_h = d / h)
        -> total QKV parameters = 3 * h * d_h = 3d across all heads!
    """

    def __init__(
        self,
        d: int,
        num_heads: int = 1,
        qk_mode: str = "rank1",
        v_mode: str = "diag",
        init_std: float = 0.02,
    ):
        super().__init__()
        assert d % num_heads == 0, f"d ({d}) must be divisible by num_heads ({num_heads})"
        assert qk_mode in ("dense", "rank1"), f"Invalid qk_mode: {qk_mode}"
        assert v_mode in ("dense", "diag"), f"Invalid v_mode: {v_mode}"

        self.d = d
        self.num_heads = num_heads
        self.d_h = d // num_heads
        self.qk_mode = qk_mode
        self.v_mode = v_mode
        self.scale = 1.0 / math.sqrt(self.d_h)

        # Query & Key projections
        if qk_mode == "dense":
            self.W_Q = nn.Parameter(torch.empty(d, d))
            self.W_K = nn.Parameter(torch.empty(d, d))
            nn.init.normal_(self.W_Q, mean=0.0, std=init_std)
            nn.init.normal_(self.W_K, mean=0.0, std=init_std)
        else:
            # Shape: (h, d_h) -> total 2 * h * d_h = 2d parameters
            self.q = nn.Parameter(torch.empty(num_heads, self.d_h))
            self.k = nn.Parameter(torch.empty(num_heads, self.d_h))
            nn.init.normal_(self.q, mean=0.0, std=init_std)
            nn.init.normal_(self.k, mean=0.0, std=init_std)

        # Value projection
        if v_mode == "dense":
            self.W_V = nn.Parameter(torch.empty(d, d))
            nn.init.normal_(self.W_V, mean=0.0, std=init_std)
        else:
            # Shape: (h, d_h) -> total h * d_h = d parameters
            self.v = nn.Parameter(torch.empty(num_heads, self.d_h))
            nn.init.ones_(self.v)

    def forward(self, x_q: torch.Tensor, x_k: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        """
        x_q: (B, n_q, d) target query sequence
        x_k: (B, n_k, d) source key-value memory sequence
        attn_mask: optional boolean mask of shape (n_q, n_k) or (B, n_q, n_k) where True indicates masked positions
        Returns: Y in R^{B x n_q x d}
        """
        B, n_q, d = x_q.shape
        _, n_k, _ = x_k.shape
        h, d_h = self.num_heads, self.d_h

        # Reshape inputs into heads: (B, h, n, d_h)
        xq_heads = x_q.view(B, n_q, h, d_h).transpose(1, 2)
        xk_heads = x_k.view(B, n_k, h, d_h).transpose(1, 2)

        # 1. Compute per-head scaled scores S in R^{B x h x n_q x n_k}
        if self.qk_mode == "dense":
            Q = (x_q @ self.W_Q).view(B, n_q, h, d_h).transpose(1, 2)
            K = (x_k @ self.W_K).view(B, n_k, h, d_h).transpose(1, 2)
            S = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        else:
            # Exact per-head outer-product collapse: S_r = sqrt(d_h) (X_{q,r} q_r)(X_{k,r} k_r)^T
            a = torch.einsum("bhnd,hd->bhn", xq_heads, self.q)  # (B, h, n_q)
            b = torch.einsum("bhmd,hd->bhm", xk_heads, self.k)  # (B, h, n_k)
            S = math.sqrt(d_h) * torch.einsum("bhn,bhm->bhnm", a, b)

        if attn_mask is not None:
            if attn_mask.ndim == 2:
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.ndim == 3:
                attn_mask = attn_mask.unsqueeze(1)
            S = S.masked_fill(attn_mask, float("-inf"))

        A = F.softmax(S, dim=-1)  # (B, h, n_q, n_k)

        # 2. Compute per-head values V in R^{B x h x n_k x d_h}
        if self.v_mode == "dense":
            V = (x_k @ self.W_V).view(B, n_k, h, d_h).transpose(1, 2)
        else:
            V = xk_heads * self.v.view(1, h, 1, d_h)

        # 3. Aggregate and merge heads -> (B, n_q, d)
        Y = torch.matmul(A, V).transpose(1, 2).contiguous().view(B, n_q, d)
        return Y

    def count_qkv_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

def verify_cross_attention(d: int = 128, num_heads: int = 4, n_q: int = 12, n_k: int = 20, batch_size: int = 3, tol: float = 1e-5) -> None:
    """
    Verifies multi-head Cross-Attention exact algebraic equivalence against explicit
    block-diagonal/rank-one d x d projection matrices and confirms 3d parameter count.
    """
    torch.manual_seed(7)
    x_q = torch.randn(batch_size, n_q, d)
    x_k = torch.randn(batch_size, n_k, d)
    d_h = d // num_heads
    ones_h = torch.ones(d_h)

    cross_attn = StructuredCrossAttention(d=d, num_heads=num_heads, qk_mode="rank1", v_mode="diag")
    with torch.no_grad():
        nn.init.normal_(cross_attn.v, mean=0.0, std=0.5)

    y_collapsed = cross_attn(x_q, x_k)

    # Explicit head-by-head matrix multiplication
    y_heads_explicit = []
    for r in range(num_heads):
        sl = slice(r * d_h, (r + 1) * d_h)
        xq_r = x_q[:, :, sl]
        xk_r = x_k[:, :, sl]

        W_Q_r = torch.outer(cross_attn.q[r], ones_h)
        W_K_r = torch.outer(cross_attn.k[r], ones_h)
        W_V_r = torch.diag(cross_attn.v[r])

        Q_r = xq_r @ W_Q_r
        K_r = xk_r @ W_K_r
        V_r = xk_r @ W_V_r
        S_r = torch.bmm(Q_r, K_r.transpose(1, 2)) / math.sqrt(d_h)
        y_heads_explicit.append(torch.bmm(F.softmax(S_r, dim=-1), V_r))

    y_explicit = torch.cat(y_heads_explicit, dim=-1)
    max_diff = (y_collapsed - y_explicit).abs().max().item()
    assert max_diff < tol, f"Cross-attention mismatch: {max_diff} >= {tol}"

    params_rank1 = cross_attn.count_qkv_params()
    params_dense = StructuredCrossAttention(d=d, num_heads=num_heads, qk_mode="dense", v_mode="dense").count_qkv_params()
    assert params_rank1 == 3 * d, f"Expected {3*d} params, got {params_rank1}"

    print(f"\n=== Phase 2 Step 1: Multi-Head Cross-Attention Verification (d={d}, h={num_heads}, n_q={n_q}, n_k={n_k}) ===")
    print(f"[PASS] Exact multi-head cross-attention collapse verified (max abs diff = {max_diff:.2e} < {tol:.0e})")
    print(f"[PASS] Dense Cross-Attn QKV params = {params_dense:,} | Rank-1 Cross-Attn QKV params = {params_rank1:,} ({params_dense // params_rank1}x reduction)")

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
    verify_cross_attention(d=128, num_heads=4)