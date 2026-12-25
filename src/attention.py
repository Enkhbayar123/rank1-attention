import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class StructuredAttention(nn.Module):
    """
    Unified multi-head self-attention module supporting the 2x2 component ablation:
      - qk_mode: 'dense' (W_Q, W_K in R^{d x d}) or 'rank1' (per-head W_{Q,r} = q_r 1^T, W_{K,r} = k_r 1^T)
      - v_mode:  'dense' (W_V in R^{d x d}) or 'diag' (per-head W_{V,r} = diag(v_r))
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

        if qk_mode == "dense":
            self.W_Q = nn.Parameter(torch.empty(d, d))
            self.W_K = nn.Parameter(torch.empty(d, d))
            nn.init.normal_(self.W_Q, mean=0.0, std=init_std)
            nn.init.normal_(self.W_K, mean=0.0, std=init_std)
        else:
            self.q = nn.Parameter(torch.empty(num_heads, self.d_h))
            self.k = nn.Parameter(torch.empty(num_heads, self.d_h))
            nn.init.normal_(self.q, mean=0.0, std=init_std)
            nn.init.normal_(self.k, mean=0.0, std=init_std)

        if v_mode == "dense":
            self.W_V = nn.Parameter(torch.empty(d, d))
            nn.init.normal_(self.W_V, mean=0.0, std=init_std)
        else:
            self.v = nn.Parameter(torch.empty(num_heads, self.d_h))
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
        h, d_h = self.num_heads, self.d_h
        x_heads = x.view(B, n, h, d_h).transpose(1, 2)  # (B, h, n, d_h)

        if self.qk_mode == "dense":
            Q = (x @ self.W_Q).view(B, n, h, d_h).transpose(1, 2)
            K = (x @ self.W_K).view(B, n, h, d_h).transpose(1, 2)
            S = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        else:
            a = torch.einsum("bhnd,hd->bhn", x_heads, self.q)
            b = torch.einsum("bhnd,hd->bhn", x_heads, self.k)
            S = math.sqrt(d_h) * torch.einsum("bhn,bhm->bhnm", a, b)

        if causal:
            mask = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
            S = S.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        A = F.softmax(S, dim=-1)

        if self.v_mode == "dense":
            V = (x @ self.W_V).view(B, n, h, d_h).transpose(1, 2)
        else:
            V = x_heads * self.v.view(1, h, 1, d_h)

        Y = torch.matmul(A, V).transpose(1, 2).contiguous().view(B, n, d)
        return Y.squeeze(0) if single_sample else Y

    def count_qkv_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class StructuredCrossAttention(nn.Module):
    """
    Multi-head Cross-Attention supporting:
      - qk_mode='dense':         W_Q, W_K in R^{d x d}
      - qk_mode='rank1':         W_{Q,r} = q_r 1^T, W_{K,r} = k_r 1^T (2d QK params)
      - qk_mode='rank1_learned': W_{Q,r} = q_r r_{Q,r}^T, W_{K,r} = k_r r_{K,r}^T (4d QK params)
      - v_mode='dense':          W_V in R^{d x d}
      - v_mode='diag':           W_{V,r} = diag(v_r) (d V params)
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
        assert qk_mode in ("dense", "rank1", "rank1_learned"), f"Invalid qk_mode: {qk_mode}"
        assert v_mode in ("dense", "diag"), f"Invalid v_mode: {v_mode}"

        self.d = d
        self.num_heads = num_heads
        self.d_h = d // num_heads
        self.qk_mode = qk_mode
        self.v_mode = v_mode
        self.scale = 1.0 / math.sqrt(self.d_h)

        if qk_mode == "dense":
            self.W_Q = nn.Parameter(torch.empty(d, d))
            self.W_K = nn.Parameter(torch.empty(d, d))
            nn.init.normal_(self.W_Q, mean=0.0, std=init_std)
            nn.init.normal_(self.W_K, mean=0.0, std=init_std)
        elif qk_mode == "rank1":
            self.q = nn.Parameter(torch.empty(num_heads, self.d_h))
            self.k = nn.Parameter(torch.empty(num_heads, self.d_h))
            nn.init.normal_(self.q, mean=0.0, std=init_std)
            nn.init.normal_(self.k, mean=0.0, std=init_std)
        else:
            self.q = nn.Parameter(torch.empty(num_heads, self.d_h))
            self.k = nn.Parameter(torch.empty(num_heads, self.d_h))
            self.r_q = nn.Parameter(torch.empty(num_heads, self.d_h))
            self.r_k = nn.Parameter(torch.empty(num_heads, self.d_h))
            nn.init.normal_(self.q, mean=0.0, std=init_std)
            nn.init.normal_(self.k, mean=0.0, std=init_std)
            nn.init.ones_(self.r_q)
            nn.init.ones_(self.r_k)

        if v_mode == "dense":
            self.W_V = nn.Parameter(torch.empty(d, d))
            nn.init.normal_(self.W_V, mean=0.0, std=init_std)
        else:
            self.v = nn.Parameter(torch.empty(num_heads, self.d_h))
            nn.init.ones_(self.v)

    def forward(self, x_q: torch.Tensor, x_k: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        B, n_q, d = x_q.shape
        _, n_k, _ = x_k.shape
        h, d_h = self.num_heads, self.d_h

        xq_heads = x_q.view(B, n_q, h, d_h).transpose(1, 2)
        xk_heads = x_k.view(B, n_k, h, d_h).transpose(1, 2)

        if self.qk_mode == "dense":
            Q = (x_q @ self.W_Q).view(B, n_q, h, d_h).transpose(1, 2)
            K = (x_k @ self.W_K).view(B, n_k, h, d_h).transpose(1, 2)
            S = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        elif self.qk_mode == "rank1":
            a = torch.einsum("bhnd,hd->bhn", xq_heads, self.q)
            b = torch.einsum("bhmd,hd->bhm", xk_heads, self.k)
            S = math.sqrt(d_h) * torch.einsum("bhn,bhm->bhnm", a, b)
        else:
            a = torch.einsum("bhnd,hd->bhn", xq_heads, self.q)
            b = torch.einsum("bhmd,hd->bhm", xk_heads, self.k)
            gamma = (self.r_q * self.r_k).sum(dim=-1) * self.scale
            S = gamma.view(1, h, 1, 1) * torch.einsum("bhn,bhm->bhnm", a, b)

        if attn_mask is not None:
            if attn_mask.ndim == 2:
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.ndim == 3:
                attn_mask = attn_mask.unsqueeze(1)
            S = S.masked_fill(attn_mask, float("-inf"))

        A = F.softmax(S, dim=-1)

        if self.v_mode == "dense":
            V = (x_k @ self.W_V).view(B, n_k, h, d_h).transpose(1, 2)
        else:
            V = xk_heads * self.v.view(1, h, 1, d_h)

        return torch.matmul(A, V).transpose(1, 2).contiguous().view(B, n_q, d)

    def count_qkv_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ChebyshevRankOneAttention(nn.Module):
    """
    Linear-complexity O(K n d) Rank-One + Diagonal Attention via Degree-K Chebyshev
    Polynomial Expansion of exp(sqrt(d_h) * z) on z in [-1, 1].
    """

    def __init__(
        self,
        d: int,
        num_heads: int = 1,
        degree: int = 6,
        tau: float = 1.0,
        init_std: float = 0.02,
        eps: float = 1e-3,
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

        self.q = nn.Parameter(torch.empty(num_heads, self.d_h))
        self.k = nn.Parameter(torch.empty(num_heads, self.d_h))
        self.v = nn.Parameter(torch.empty(num_heads, self.d_h))
        nn.init.normal_(self.q, mean=0.0, std=init_std)
        nn.init.normal_(self.k, mean=0.0, std=init_std)
        nn.init.ones_(self.v)

        scale = math.sqrt(self.d_h)
        cheb_coeffs = np.polynomial.chebyshev.chebinterpolate(
            lambda z: np.exp(scale * z), deg=degree
        )
        mono_coeffs = np.polynomial.chebyshev.cheb2poly(cheb_coeffs)
        if len(mono_coeffs) < degree + 1:
            mono_coeffs = np.pad(mono_coeffs, (0, degree + 1 - len(mono_coeffs)))

        self.register_buffer("alpha", torch.tensor(mono_coeffs, dtype=torch.float32))

    def forward(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor = None,
        causal: bool = False,
    ) -> torch.Tensor:
        if x_k is None:
            x_k = x_q
        if causal:
            assert x_q.shape[1] == x_k.shape[1], "Causal masking requires n_q == n_k"

        B, n_q, d = x_q.shape
        _, n_k, _ = x_k.shape
        h, d_h = self.num_heads, self.d_h
        orig_dtype = x_q.dtype

        with torch.amp.autocast("cuda", enabled=False):
            xq_heads = x_q.view(B, n_q, h, d_h).transpose(1, 2).float()
            xk_heads = x_k.view(B, n_k, h, d_h).transpose(1, 2).float()

            a_tilde = torch.tanh(torch.einsum("bhnd,hd->bhn", xq_heads, self.q.float()) / self.tau)
            b_tilde = torch.tanh(torch.einsum("bhmd,hd->bhm", xk_heads, self.k.float()) / self.tau)
            V = xk_heads * self.v.float().view(1, h, 1, d_h)

            num = torch.zeros_like(xq_heads)
            den = torch.zeros(B, h, n_q, device=x_q.device, dtype=torch.float32)

            a_pow = torch.ones_like(a_tilde)
            b_pow = torch.ones_like(b_tilde)

            for r in range(self.degree + 1):
                c_r = self.alpha[r]
                if not causal:
                    u_r = torch.einsum("bhm,bhmd->bhd", b_pow, V)
                    z_r = b_pow.sum(dim=-1)
                    num = num + c_r * a_pow.unsqueeze(-1) * u_r.unsqueeze(2)
                    den = den + c_r * a_pow * z_r.unsqueeze(-1)
                else:
                    U_r = torch.cumsum(b_pow.unsqueeze(-1) * V, dim=2)
                    Z_r = torch.cumsum(b_pow, dim=2)
                    num = num + c_r * a_pow.unsqueeze(-1) * U_r
                    den = den + c_r * a_pow * Z_r

                if r < self.degree:
                    a_pow = a_pow * a_tilde
                    b_pow = b_pow * b_tilde

            Y_heads = num / den.clamp_min(self.eps).unsqueeze(-1)
            return Y_heads.transpose(1, 2).contiguous().view(B, n_q, d).to(orig_dtype)


    def count_qkv_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ChebyshevProductActivation(nn.Module):
    """
    Standalone Chebyshev Product Activation Layer (Eq. 19-20):
      Phi_{R,K}(x) = sum_{r=1}^R alpha_r * prod_{j=1}^d (sum_{k=1}^K c_{rjk} T_{k-1}(tanh(x_j)))
      y = x * [1 + tanh(Phi_{R,K}(x))]
    """

    def __init__(self, d: int, rank_R: int = 4, degree_K: int = 4, factor_bound: float = 0.25, init_std: float = 0.02):
        super().__init__()
        assert rank_R >= 1 and degree_K >= 1
        self.d = d
        self.rank_R = rank_R
        self.degree_K = degree_K
        self.factor_bound = factor_bound

        self.alpha = nn.Parameter(torch.empty(rank_R))
        self.c = nn.Parameter(torch.zeros(rank_R, d, degree_K))

        nn.init.normal_(self.alpha, mean=0.0, std=init_std)
        with torch.no_grad():
            self.c[:, :, 0].fill_(1.0)
            if degree_K > 1:
                nn.init.normal_(self.c[:, :, 1:], mean=0.0, std=init_std)

    def _chebyshev_basis(self, u: torch.Tensor) -> torch.Tensor:
        basis = [torch.ones_like(u)]
        if self.degree_K > 1:
            basis.append(u)
        for _ in range(2, self.degree_K):
            basis.append(2.0 * u * basis[-1] - basis[-2])
        return torch.stack(basis, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = torch.tanh(x)
        T = self._chebyshev_basis(u)
        raw_factors = torch.einsum("...dk,rdk->...rd", T, self.c)
        bounded_factors = 1.0 + self.factor_bound * torch.tanh(raw_factors - 1.0)
        prod_d = torch.prod(bounded_factors, dim=-1)
        phi = torch.einsum("...r,r->...", prod_d, self.alpha)
        gate = 1.0 + torch.tanh(phi).unsqueeze(-1)
        return x * gate

    def count_activation_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

class LinearTransformerAttention(nn.Module):
    """Causal Linear Transformer (Katharopoulos et al., 2020) using ELU(x) + 1 feature map."""
    def __init__(self, d: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        assert d % num_heads == 0
        self.d = d
        self.num_heads = num_heads
        self.head_dim = d // num_heads
        self.eps = eps

        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, d, bias=False)
        self.W_v = nn.Linear(d, d, bias=False)

    def count_qkv_params(self) -> int:
        return sum(p.numel() for p in (self.W_q.weight, self.W_k.weight, self.W_v.weight))

    def _phi(self, x: torch.Tensor) -> torch.Tensor:
        return F.elu(x) + 1.0

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        B, n, d = x.shape
        H, D = self.num_heads, self.head_dim

        q = self._phi(self.W_q(x).view(B, n, H, D).transpose(1, 2))  # (B, H, n, D)
        k = self._phi(self.W_k(x).view(B, n, H, D).transpose(1, 2))  # (B, H, n, D)
        v = self.W_v(x).view(B, n, H, D).transpose(1, 2)             # (B, H, n, D)

        if causal:
            kv = torch.einsum("bhnd,bhne->bhnde", k, v)              # (B, H, n, D, D)
            S = torch.cumsum(kv, dim=2)
            Z = torch.cumsum(k, dim=2)
            num = torch.einsum("bhnd,bhnde->bhne", q, S)
            den = torch.einsum("bhnd,bhnd->bhn", q, Z).unsqueeze(-1)
        else:
            S = torch.einsum("bhnd,bhne->bhde", k, v)
            Z = k.sum(dim=2)
            num = torch.einsum("bhnd,bhde->bhne", q, S)
            den = torch.einsum("bhnd,bhd->bhn", q, Z).unsqueeze(-1)

        out = num / (den + self.eps)
        return out.transpose(1, 2).contiguous().view(B, n, d)


class PerformerAttention(nn.Module):
    """Causal Performer (Choromanski et al., 2021) using FAVOR+ positive random features."""
    def __init__(self, d: int, num_heads: int, num_features: int = 64, eps: float = 1e-6):
        super().__init__()
        assert d % num_heads == 0
        self.d = d
        self.num_heads = num_heads
        self.head_dim = d // num_heads
        self.num_features = num_features
        self.eps = eps

        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, d, bias=False)
        self.W_v = nn.Linear(d, d, bias=False)

        proj = torch.randn(num_heads, num_features, self.head_dim)
        for h in range(num_heads):
            for start in range(0, num_features, self.head_dim):
                end = min(start + self.head_dim, num_features)
                q_mat, _ = torch.linalg.qr(torch.randn(self.head_dim, self.head_dim))
                proj[h, start:end] = q_mat[: end - start]
        self.register_buffer("omega", proj)

    def count_qkv_params(self) -> int:
        return sum(p.numel() for p in (self.W_q.weight, self.W_k.weight, self.W_v.weight))

    def _favor_plus(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.head_dim ** -0.25
        x_scaled = x * scale
        data_norm = (x_scaled ** 2).sum(dim=-1, keepdim=True) / 2.0
        xw = torch.einsum("bhnd,hmd->bhnm", x_scaled, self.omega)
        return torch.exp(xw - data_norm).clamp(max=1e4) / math.sqrt(self.num_features)

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        B, n, d = x.shape
        H, D = self.num_heads, self.head_dim

        q = self._favor_plus(self.W_q(x).view(B, n, H, D).transpose(1, 2))
        k = self._favor_plus(self.W_k(x).view(B, n, H, D).transpose(1, 2))
        v = self.W_v(x).view(B, n, H, D).transpose(1, 2)

        if causal:
            kv = torch.einsum("bhnm,bhnd->bhnmd", k, v)
            S = torch.cumsum(kv, dim=2)
            Z = torch.cumsum(k, dim=2)
            num = torch.einsum("bhnm,bhnmd->bhnd", q, S)
            den = torch.einsum("bhnm,bhnm->bhn", q, Z).unsqueeze(-1)
        else:
            S = torch.einsum("bhnm,bhnd->bhmd", k, v)
            Z = k.sum(dim=2)
            num = torch.einsum("bhnm,bhmd->bhnd", q, S)
            den = torch.einsum("bhnm,bhm->bhn", q, Z).unsqueeze(-1)

        out = num / (den + self.eps)
        return out.transpose(1, 2).contiguous().view(B, n, d)


class MultiQueryAttention(nn.Module):
    """Causal Multi-Query Attention (Shazeer, 2019): H query heads, 1 shared K/V head."""
    def __init__(self, d: int, num_heads: int):
        super().__init__()
        assert d % num_heads == 0
        self.d = d
        self.num_heads = num_heads
        self.head_dim = d // num_heads

        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, self.head_dim, bias=False)
        self.W_v = nn.Linear(d, self.head_dim, bias=False)

    def count_qkv_params(self) -> int:
        return sum(p.numel() for p in (self.W_q.weight, self.W_k.weight, self.W_v.weight))

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        B, n, d = x.shape
        H, D = self.num_heads, self.head_dim

        q = self.W_q(x).view(B, n, H, D).transpose(1, 2)
        k = self.W_k(x).view(B, n, 1, D).transpose(1, 2).expand(B, H, n, D)
        v = self.W_v(x).view(B, n, 1, D).transpose(1, 2).expand(B, H, n, D)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(D)
        if causal:
            mask = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
            attn = attn.masked_fill(mask, float("-inf"))
        attn = F.softmax(attn, dim=-1)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, n, d)
        return out


def verify_algebraic_equivalence(d: int = 64, n: int = 16, batch_size: int = 4, tol: float = 1e-5) -> None:
    torch.manual_seed(42)
    x = torch.randn(batch_size, n, d)
    ones = torch.ones(d)

    attn = StructuredAttention(d=d, num_heads=1, qk_mode="rank1", v_mode="diag")
    with torch.no_grad():
        nn.init.normal_(attn.v, mean=0.0, std=0.5)

    y_collapsed = attn(x)

    W_Q_explicit = torch.outer(attn.q[0], ones)
    W_K_explicit = torch.outer(attn.k[0], ones)
    W_V_explicit = torch.diag(attn.v[0])

    Q_exp = x @ W_Q_explicit
    K_exp = x @ W_K_explicit
    V_exp = x @ W_V_explicit
    S_exp = torch.bmm(Q_exp, K_exp.transpose(1, 2)) / math.sqrt(d)
    y_explicit = torch.bmm(F.softmax(S_exp, dim=-1), V_exp)

    max_diff = (y_collapsed - y_explicit).abs().max().item()
    assert max_diff < tol, f"Algebraic mismatch: max_diff={max_diff} >= {tol}"

    expected_counts = {
        ("dense", "dense"): 3 * (d ** 2),
        ("rank1", "dense"): 2 * d + (d ** 2),
        ("dense", "diag"):  2 * (d ** 2) + d,
        ("rank1", "diag"):  3 * d,
    }

    print(f"=== Self-Attention Verification (d={d}, n={n}, B={batch_size}) ===")
    print(f"[PASS] Exact score & value collapse verified (max abs diff = {max_diff:.2e} < {tol:.0e})")
    for (qk_m, v_m), expected in expected_counts.items():
        m = StructuredAttention(d=d, num_heads=4, qk_mode=qk_m, v_mode=v_m)
        actual = m.count_qkv_params()
        assert actual == expected, f"Param mismatch for ({qk_m}, {v_m}): {actual} != {expected}"
        print(f"[PASS] Multi-head ({qk_m:5s}, {v_m:5s}): QKV params = {actual:,} (expected {expected:,})")


def verify_cross_attention(d: int = 128, num_heads: int = 4, n_q: int = 12, n_k: int = 20, batch_size: int = 3, tol: float = 1e-5) -> None:
    torch.manual_seed(7)
    x_q = torch.randn(batch_size, n_q, d)
    x_k = torch.randn(batch_size, n_k, d)
    d_h = d // num_heads
    ones_h = torch.ones(d_h)

    cross_attn = StructuredCrossAttention(d=d, num_heads=num_heads, qk_mode="rank1", v_mode="diag")
    with torch.no_grad():
        nn.init.normal_(cross_attn.v, mean=0.0, std=0.5)

    y_collapsed = cross_attn(x_q, x_k)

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
    params_learned = StructuredCrossAttention(d=d, num_heads=num_heads, qk_mode="rank1_learned", v_mode="diag").count_qkv_params()
    params_dense = StructuredCrossAttention(d=d, num_heads=num_heads, qk_mode="dense", v_mode="dense").count_qkv_params()
    assert params_rank1 == 3 * d and params_learned == 5 * d

    print(f"\n=== Multi-Head Cross-Attention Verification (d={d}, h={num_heads}, n_q={n_q}, n_k={n_k}) ===")
    print(f"[PASS] Exact multi-head cross-attention collapse verified (max abs diff = {max_diff:.2e} < {tol:.0e})")
    print(f"[PASS] Dense = {params_dense:,} | Learned-R = {params_learned:,} | Fixed-1 = {params_rank1:,} params")


def verify_chebyshev_attention(d: int = 128, num_heads: int = 4, n: int = 24, batch_size: int = 2, tol: float = 1e-4) -> None:
    torch.manual_seed(19)
    x = torch.randn(batch_size, n, d)
    d_h = d // num_heads

    print(f"\n=== Chebyshev-Softmax Linear Attention Verification (d={d}, h={num_heads}, n={n}) ===")

    z_grid = np.linspace(-1.0, 1.0, 2001)
    exact_exp = np.exp(math.sqrt(d_h) * z_grid)
    for K in [4, 6, 8, 10]:
        cheb_m = ChebyshevRankOneAttention(d=d, num_heads=num_heads, degree=K)
        alpha_np = cheb_m.alpha.numpy()
        approx_exp = sum(alpha_np[r] * (z_grid ** r) for r in range(K + 1))
        max_err = np.max(np.abs(exact_exp - approx_exp))
        rel_err = np.max(np.abs(exact_exp - approx_exp) / exact_exp)
        print(f"  Degree K={K:2d} | max abs error on [-1,1] = {max_err:.3e} | max rel error = {rel_err:.3e}")

    cheb = ChebyshevRankOneAttention(d=d, num_heads=num_heads, degree=8, tau=1.0)
    with torch.no_grad():
        nn.init.normal_(cheb.v, mean=0.0, std=0.5)

    xq_heads = x.view(batch_size, n, num_heads, d_h).transpose(1, 2)
    a_tilde = torch.tanh(torch.einsum("bhnd,hd->bhn", xq_heads, cheb.q) / cheb.tau)
    b_tilde = torch.tanh(torch.einsum("bhmd,hd->bhm", xq_heads, cheb.k) / cheb.tau)
    V = xq_heads * cheb.v.view(1, num_heads, 1, d_h)
    Z = torch.einsum("bhn,bhm->bhnm", a_tilde, b_tilde)

    K_poly = sum(cheb.alpha[r] * (Z ** r) for r in range(cheb.degree + 1))

    y_assoc_bi = cheb(x, causal=False)
    A_bi = K_poly / K_poly.sum(dim=-1, keepdim=True).clamp_min(cheb.eps)
    y_exp_bi = torch.matmul(A_bi, V).transpose(1, 2).contiguous().view(batch_size, n, d)
    diff_bi = (y_assoc_bi - y_exp_bi).abs().max().item()
    assert diff_bi < tol

    y_assoc_causal = cheb(x, causal=True)
    causal_mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    K_causal = K_poly.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), 0.0)
    A_causal = K_causal / K_causal.sum(dim=-1, keepdim=True).clamp_min(cheb.eps)
    y_exp_causal = torch.matmul(A_causal, V).transpose(1, 2).contiguous().view(batch_size, n, d)
    diff_causal = (y_assoc_causal - y_exp_causal).abs().max().item()
    assert diff_causal < tol

    assert cheb.count_qkv_params() == 3 * d
    print(f"[PASS] Bidirectional O(Knd) contraction vs explicit kernel: max diff = {diff_bi:.2e} < {tol:.0e}")
    print(f"[PASS] Causal O(Knd) prefix-sum vs explicit causal kernel:    max diff = {diff_causal:.2e} < {tol:.0e}")
    print(f"[PASS] Trainable QKV parameters = {cheb.count_qkv_params():,} (exactly 3d; Chebyshev buffers = 0 trainable params)")


def verify_chebyshev_activation(d: int = 128, rank_R: int = 4, degree_K: int = 4, n: int = 16, batch_size: int = 2) -> None:
    torch.manual_seed(29)
    act = ChebyshevProductActivation(d=d, rank_R=rank_R, degree_K=degree_K)
    expected_params = rank_R + rank_R * d * degree_K
    actual_params = act.count_activation_params()
    assert actual_params == expected_params

    x = torch.randn(batch_size, n, d, requires_grad=True)
    y = act(x)
    loss = y.pow(2).mean()
    loss.backward()

    assert torch.isfinite(y).all()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(act.c.grad).all()

    print(f"\n=== Chebyshev Product Activation Verification (d={d}, R={rank_R}, K={degree_K}) ===")
    print(f"[PASS] Exact activation parameter count = {actual_params:,} (expected {expected_params:,}; separate from {3*d} QKV params)")
    print(f"[PASS] Forward & backward gradient stability verified across d={d} product terms")


if __name__ == "__main__":
    verify_algebraic_equivalence(d=64)
    verify_cross_attention(d=128, num_heads=4)
    verify_chebyshev_attention(d=128, num_heads=4)
    verify_chebyshev_activation(d=128, rank_R=4, degree_K=4)