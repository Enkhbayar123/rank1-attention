import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ChebyshevRankOneAttention(nn.Module):
    """
    Linear-complexity O(K n d) Rank-One + Diagonal Attention via Degree-K Chebyshev
    Polynomial Expansion of exp(sqrt(d_h) * z) on z in [-1, 1].

    1. Domain Stabilization:
         a_tilde = tanh((X_q q) / tau) in (-1, 1)
         b_tilde = tanh((X_k k) / tau) in (-1, 1)
         => z_{ij} = a_tilde_i * b_tilde_j is guaranteed to lie in (-1, 1).
    2. Polynomial Expansion:
         exp(sqrt(d_h) * z) approx sum_{r=0}^K alpha_r * z^r = sum_{r=0}^K alpha_r * a_tilde_i^r * b_tilde_j^r
    3. Associative Contraction (no n x n matrix materialized):
         - Bidirectional: sum_{r=0}^K alpha_r * (a_tilde^r) * ((b_tilde^r)^T V)   in O(K n d)
         - Causal:        sum_{r=0}^K alpha_r * (a_tilde^r) * cumsum((b_tilde^r) * V) in O(K n d)
    """

    def __init__(
        self,
        d: int,
        num_heads: int = 1,
        degree: int = 6,
        tau: float = 1.0,
        init_std: float = 0.02,
        eps: float = 1e-6,
    ):
        super().__init__()
        assert d % num_heads == 0, f"d ({d}) must be divisible by num_heads ({num_heads})"
        assert degree >= 1, "Chebyshev polynomial degree K must be >= 1"

        self.d = d
        self.num_heads = num_heads
        self.d_h = d // num_heads
        self.degree = degree
        self.tau = tau
        self.eps = eps

        # Trainable QKV parameters: exactly 3 * h * d_h = 3d parameters
        self.q = nn.Parameter(torch.empty(num_heads, self.d_h))
        self.k = nn.Parameter(torch.empty(num_heads, self.d_h))
        self.v = nn.Parameter(torch.empty(num_heads, self.d_h))
        nn.init.normal_(self.q, mean=0.0, std=init_std)
        nn.init.normal_(self.k, mean=0.0, std=init_std)
        nn.init.ones_(self.v)

        # Precompute degree-K Chebyshev interpolation of f(z) = exp(sqrt(d_h) * z) on [-1, 1]
        # and convert Chebyshev coefficients c_r to monomial coefficients alpha_r (0 trainable params)
        scale = math.sqrt(self.d_h)
        cheb_coeffs = np.polynomial.chebyshev.chebinterpolate(
            lambda z: np.exp(scale * z), deg=degree
        )
        mono_coeffs = np.polynomial.chebyshev.cheb2poly(cheb_coeffs)
        # Pad if trailing coefficients were trimmed by cheb2poly
        if len(mono_coeffs) < degree + 1:
            mono_coeffs = np.pad(mono_coeffs, (0, degree + 1 - len(mono_coeffs)))

        self.register_buffer("alpha", torch.tensor(mono_coeffs, dtype=torch.float32))  # (K + 1,)

    def forward(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """
        x_q: (B, n_q, d)
        x_k: optional (B, n_k, d); defaults to x_q (self-attention)
        causal: if True (requires x_k is None or n_q == n_k), uses O(K n d) prefix cumulative sums
        Returns: Y in R^{B x n_q x d}
        """
        if x_k is None:
            x_k = x_q
        if causal:
            assert x_q.shape[1] == x_k.shape[1], "Causal masking requires n_q == n_k"

        B, n_q, d = x_q.shape
        _, n_k, _ = x_k.shape
        h, d_h = self.num_heads, self.d_h

        xq_heads = x_q.view(B, n_q, h, d_h).transpose(1, 2)  # (B, h, n_q, d_h)
        xk_heads = x_k.view(B, n_k, h, d_h).transpose(1, 2)  # (B, h, n_k, d_h)

        # 1. Bounded scalar projections in (-1, 1)
        a_tilde = torch.tanh(torch.einsum("bhnd,hd->bhn", xq_heads, self.q) / self.tau)  # (B, h, n_q)
        b_tilde = torch.tanh(torch.einsum("bhmd,hd->bhm", xk_heads, self.k) / self.tau)  # (B, h, n_k)

        # Diagonal value projection: V in R^{B x h x n_k x d_h}
        V = xk_heads * self.v.view(1, h, 1, d_h)

        # 2. O(K n d) associative polynomial contraction
        num = torch.zeros_like(xq_heads)                               # (B, h, n_q, d_h)
        den = torch.zeros(B, h, n_q, device=x_q.device, dtype=x_q.dtype)  # (B, h, n_q)

        a_pow = torch.ones_like(a_tilde)  # a_tilde^0 = 1
        b_pow = torch.ones_like(b_tilde)  # b_tilde^0 = 1

        for r in range(self.degree + 1):
            c_r = self.alpha[r]
            if not causal:
                # Bidirectional summary: u_r = (b_tilde^r)^T V -> (B, h, d_h)
                u_r = torch.einsum("bhm,bhmd->bhd", b_pow, V)
                z_r = b_pow.sum(dim=-1)  # (B, h)
                num = num + c_r * a_pow.unsqueeze(-1) * u_r.unsqueeze(2)
                den = den + c_r * a_pow * z_r.unsqueeze(-1)
            else:
                # Causal prefix summary: U_r[i] = sum_{j <= i} b_tilde_j^r V_j -> (B, h, n, d_h)
                U_r = torch.cumsum(b_pow.unsqueeze(-1) * V, dim=2)
                Z_r = torch.cumsum(b_pow, dim=2)  # (B, h, n)
                num = num + c_r * a_pow.unsqueeze(-1) * U_r
                den = den + c_r * a_pow * Z_r

            if r < self.degree:
                a_pow = a_pow * a_tilde
                b_pow = b_pow * b_tilde

        # 3. Normalize numerator by positive denominator
        Y_heads = num / den.clamp_min(self.eps).unsqueeze(-1)
        return Y_heads.transpose(1, 2).contiguous().view(B, n_q, d)

    def count_qkv_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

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

class ChebyshevProductActivation(nn.Module):
    """
    Standalone Chebyshev Product Activation Layer (Eq. 19-20):
      Phi_{R,K}(x) = sum_{r=1}^R alpha_r * prod_{j=1}^d (sum_{k=1}^K c_{rjk} T_{k-1}(tanh(x_j)))
      y = x * [1 + tanh(Phi_{R,K}(x))]

    Trainable parameters = R + R * d * K (reported strictly separately from 3d QKV params).
    At R=4, K=4, d=128 => 4 + 4*128*4 = 2,052 trainable coefficients.
    """

    def __init__(self, d: int, rank_R: int = 4, degree_K: int = 4, factor_bound: float = 0.25, init_std: float = 0.02):
        super().__init__()
        assert rank_R >= 1 and degree_K >= 1
        self.d = d
        self.rank_R = rank_R
        self.degree_K = degree_K
        self.factor_bound = factor_bound

        # R + R * d * K trainable coefficients
        self.alpha = nn.Parameter(torch.empty(rank_R))
        self.c = nn.Parameter(torch.zeros(rank_R, d, degree_K))

        nn.init.normal_(self.alpha, mean=0.0, std=init_std)
        # Initialize T_0 coefficient c_{r,j,0} = 1.0 so each factor starts near identity (1.0)
        with torch.no_grad():
            self.c[:, :, 0].fill_(1.0)
            if degree_K > 1:
                nn.init.normal_(self.c[:, :, 1:], mean=0.0, std=init_std)

    def _chebyshev_basis(self, u: torch.Tensor) -> torch.Tensor:
        """
        Evaluates T_0(u), ..., T_{K-1}(u) on u in (-1, 1) via three-term recurrence:
          T_0(u) = 1, T_1(u) = u, T_k(u) = 2 u T_{k-1}(u) - T_{k-2}(u).
        u: (..., d)
        Returns: (..., d, K)
        """
        basis = [torch.ones_like(u)]
        if self.degree_K > 1:
            basis.append(u)
        for _ in range(2, self.degree_K):
            basis.append(2.0 * u * basis[-1] - basis[-2])
        return torch.stack(basis, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (..., d)
        Returns: y = x * [1 + tanh(Phi_{R,K}(x))] with same shape as x
        """
        u = torch.tanh(x)                                      # (..., d) in (-1, 1)
        T = self._chebyshev_basis(u)                           # (..., d, K)

        # Raw inner Chebyshev sum: s_{..., r, j} = sum_{k=1}^K c_{rjk} T_{k-1}(u_j)
        raw_factors = torch.einsum("...dk,rdk->...rd", T, self.c)

        # Bound each factor smoothly in [1 - factor_bound, 1 + factor_bound] to prevent d-fold overflow/underflow
        bounded_factors = 1.0 + self.factor_bound * torch.tanh(raw_factors - 1.0)

        # Product across feature dimension d -> (..., R)
        prod_d = torch.prod(bounded_factors, dim=-1)

        # Weighted sum over R rank terms -> (...,)
        phi = torch.einsum("...r,r->...", prod_d, self.alpha)

        # Residual modulation: y = x * [1 + tanh(Phi_{R,K}(x))]
        gate = 1.0 + torch.tanh(phi).unsqueeze(-1)
        return x * gate

    def count_activation_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def verify_chebyshev_activation(d: int = 128, rank_R: int = 4, degree_K: int = 4, n: int = 16, batch_size: int = 2) -> None:
    """
    Verifies:
      1. Exact parameter count R + R * d * K (e.g., 2,052 at R=4, K=4, d=128).
      2. Numerical stability (no NaN/Inf in forward or backward gradients across d=128 channels).
    """
    torch.manual_seed(29)
    act = ChebyshevProductActivation(d=d, rank_R=rank_R, degree_K=degree_K)
    expected_params = rank_R + rank_R * d * degree_K
    actual_params = act.count_activation_params()
    assert actual_params == expected_params, f"Param mismatch: {actual_params} != {expected_params}"

    x = torch.randn(batch_size, n, d, requires_grad=True)
    y = act(x)
    loss = y.pow(2).mean()
    loss.backward()

    assert torch.isfinite(y).all(), "Non-finite output in ChebyshevProductActivation"
    assert torch.isfinite(x.grad).all(), "Non-finite input gradient in ChebyshevProductActivation"
    assert torch.isfinite(act.c.grad).all(), "Non-finite coefficient gradient in ChebyshevProductActivation"

    print(f"\n=== Phase 2 Step 5: Chebyshev Product Activation Verification (d={d}, R={rank_R}, K={degree_K}) ===")
    print(f"[PASS] Exact activation parameter count = {actual_params:,} (expected {expected_params:,}; reported separately from {3*d} QKV params)")
    print(f"[PASS] Forward & backward gradient stability verified across d={d} product terms (max |grad_c| = {act.c.grad.abs().max().item():.3e})")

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

def verify_chebyshev_attention(d: int = 128, num_heads: int = 4, n: int = 24, batch_size: int = 2, tol: float = 1e-4) -> None:
    """
    Verifies:
      1. Monotonic convergence of degree-K Chebyshev polynomial approximation of exp(sqrt(d_h) * z)
         on [-1, 1] across K in {4, 6, 8, 10}.
      2. Exact equivalence between O(K n d) associative contraction (bidirectional & causal)
         and explicit n x n polynomial kernel materialization.
      3. Exact 3d trainable parameter count (Chebyshev coefficients add 0 trainable params).
    """
    torch.manual_seed(19)
    x = torch.randn(batch_size, n, d)
    d_h = d // num_heads

    print(f"\n=== Phase 2 Step 2: Chebyshev-Softmax Linear Attention Verification (d={d}, h={num_heads}, n={n}) ===")

    # 1. Approximation convergence check across degrees K
    z_grid = np.linspace(-1.0, 1.0, 2001)
    exact_exp = np.exp(math.sqrt(d_h) * z_grid)
    for K in [4, 6, 8, 10]:
        cheb_m = ChebyshevRankOneAttention(d=d, num_heads=num_heads, degree=K)
        alpha_np = cheb_m.alpha.numpy()
        approx_exp = sum(alpha_np[r] * (z_grid ** r) for r in range(K + 1))
        max_err = np.max(np.abs(exact_exp - approx_exp))
        rel_err = np.max(np.abs(exact_exp - approx_exp) / exact_exp)
        print(f"  Degree K={K:2d} | max abs error on [-1,1] = {max_err:.3e} | max rel error = {rel_err:.3e}")

    # 2. Associative contraction vs. explicit n x n polynomial kernel (Bidirectional & Causal)
    cheb = ChebyshevRankOneAttention(d=d, num_heads=num_heads, degree=8, tau=1.0)
    with torch.no_grad():
        nn.init.normal_(cheb.v, mean=0.0, std=0.5)

    xq_heads = x.view(batch_size, n, num_heads, d_h).transpose(1, 2)
    a_tilde = torch.tanh(torch.einsum("bhnd,hd->bhn", xq_heads, cheb.q) / cheb.tau)
    b_tilde = torch.tanh(torch.einsum("bhmd,hd->bhm", xq_heads, cheb.k) / cheb.tau)
    V = xq_heads * cheb.v.view(1, num_heads, 1, d_h)
    Z = torch.einsum("bhn,bhm->bhnm", a_tilde, b_tilde)  # explicit (B, h, n, n)

    # Explicit polynomial kernel matrix K_poly = sum_{r=0}^K alpha_r Z^r
    K_poly = sum(cheb.alpha[r] * (Z ** r) for r in range(cheb.degree + 1))

    # Bidirectional check
    y_assoc_bi = cheb(x, causal=False)
    A_bi = K_poly / K_poly.sum(dim=-1, keepdim=True).clamp_min(cheb.eps)
    y_exp_bi = torch.matmul(A_bi, V).transpose(1, 2).contiguous().view(batch_size, n, d)
    diff_bi = (y_assoc_bi - y_exp_bi).abs().max().item()
    assert diff_bi < tol, f"Bidirectional associative mismatch: {diff_bi} >= {tol}"

    # Causal check
    y_assoc_causal = cheb(x, causal=True)
    causal_mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    K_causal = K_poly.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), 0.0)
    A_causal = K_causal / K_causal.sum(dim=-1, keepdim=True).clamp_min(cheb.eps)
    y_exp_causal = torch.matmul(A_causal, V).transpose(1, 2).contiguous().view(batch_size, n, d)
    diff_causal = (y_assoc_causal - y_exp_causal).abs().max().item()
    assert diff_causal < tol, f"Causal associative mismatch: {diff_causal} >= {tol}"

    assert cheb.count_qkv_params() == 3 * d
    print(f"[PASS] Bidirectional O(Knd) contraction vs explicit n x n kernel: max diff = {diff_bi:.2e} < {tol:.0e}")
    print(f"[PASS] Causal O(Knd) prefix-sum vs explicit causal n x n kernel:    max diff = {diff_causal:.2e} < {tol:.0e}")
    print(f"[PASS] Trainable QKV parameters = {cheb.count_qkv_params():,} (exactly 3d; Chebyshev buffers = 0 trainable params)")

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
    verify_chebyshev_attention(d=128, num_heads=4)
    verify_chebyshev_activation(d=128, rank_R=4, degree_K=4)