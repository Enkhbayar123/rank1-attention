import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.attention import (
    StructuredAttention,
    StructuredCrossAttention,
    ChebyshevRankOneAttention,
    ChebyshevProductActivation,
    LinearTransformerAttention,
    PerformerAttention,
    MultiQueryAttention,
)


# ==============================================================================
# 1. Tabular Frozen-Feature Models (Phase 1 — Preserved for Backward Compatibility)
# ==============================================================================

class SinusoidalFeatureMapper(nn.Module):
    """
    Deterministically maps standardized scalar features z in R^{B x n}
    into n tokens of embedding dimension d using sinusoidal frequencies.
    """

    def __init__(self, d: int = 64, max_timescale: float = 100.0):
        super().__init__()
        assert d % 2 == 0, "Embedding dimension d must be even."
        self.d = d
        half_d = d // 2
        log_timescale = math.log(max_timescale) / max(half_d - 1, 1)
        freqs = torch.exp(-torch.arange(half_d, dtype=torch.float32) * log_timescale)
        self.register_buffer("freqs", freqs)

    @torch.no_grad()
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        angles = z.unsqueeze(-1) * self.freqs.view(1, 1, -1)
        emb = torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1)
        return emb.flatten(start_dim=2)


class FrozenAttentionFeatureExtractor(nn.Module):
    """
    Freezes all projection weights in StructuredAttention and outputs
    mean-pooled token representations in R^{B x d} for downstream classification.
    """

    def __init__(self, d: int = 64, qk_mode: str = "rank1", v_mode: str = "diag", seed: int = 11, init_std: float = 0.1):
        super().__init__()
        torch.manual_seed(seed)
        self.mapper = SinusoidalFeatureMapper(d=d)
        self.attn = StructuredAttention(d=d, num_heads=1, qk_mode=qk_mode, v_mode=v_mode, init_std=init_std)

        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    @torch.no_grad()
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.mapper(z)
        y = self.attn(x)
        return y.mean(dim=1)


# ==============================================================================
# 2. Encoder-Decoder Cross-Attention Model (Phase 3 — Experiment 2)
# ==============================================================================

class CrossDecoderBlock(nn.Module):
    """
    Pre-LN Transformer Decoder Block with:
      1. Standard causal/bidirectional self-attention over query tokens
      2. Swappable StructuredCrossAttention over encoder memory
      3. Standard 4d GELU MLP
    """

    def __init__(
        self,
        d: int,
        num_heads: int,
        cross_qk_mode: str = "rank1",
        cross_v_mode: str = "diag",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(embed_dim=d, num_heads=4, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d)
        self.cross_attn = StructuredCrossAttention(
            d=d, num_heads=num_heads, qk_mode=cross_qk_mode, v_mode=cross_v_mode
        )
        self.out_proj = nn.Linear(d, d, bias=False)
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d, d),
            nn.Dropout(dropout),
        )

    def forward(self, x_q: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        h1 = self.norm1(x_q)
        sa_out, _ = self.self_attn(h1, h1, h1, need_weights=False)
        x_q = x_q + self.drop1(sa_out)

        h2 = self.norm2(x_q)
        ca_out = self.out_proj(self.cross_attn(h2, memory))
        x_q = x_q + self.drop2(ca_out)

        x_q = x_q + self.mlp(self.norm3(x_q))
        return x_q


class Seq2SeqCrossTransformer(nn.Module):
    """
    Encoder-Decoder Transformer for Multi-Query Associative Recall (MQAR).
    - Encoder uses causal self-attention + sinusoidal PE so odd slots (2i+1) bind (key_i, val_i).
    - Decoder queries have NO positional bias (unordered query set), isolating cross-attention lookup.
    """

    def __init__(
        self,
        vocab_size: int,
        d: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        max_len: int = 256,
        cross_qk_mode: str = "rank1",
        cross_v_mode: str = "diag",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d = d
        self.tok_emb = nn.Embedding(vocab_size, d)

        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
        pe = torch.zeros(1, max_len, d)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pos_emb", pe)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=4,
            dim_feedforward=4 * d,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.decoder_layers = nn.ModuleList(
            [
                CrossDecoderBlock(
                    d=d,
                    num_heads=num_heads,
                    cross_qk_mode=cross_qk_mode,
                    cross_v_mode=cross_v_mode,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
     _, n_k = src_ids.shape
     src_emb = self.tok_emb(src_ids)
     mem = 0.5 * (src_emb[:, 0::2, :] + src_emb[:, 1::2, :]) + self.pos_emb[:, : n_k // 2, :]
     mem = self.encoder(mem)

     x_q = self.tok_emb(tgt_ids)
     for layer in self.decoder_layers:
         x_q = layer(x_q, mem)

     return self.head(self.norm_f(x_q))

    def parameter_breakdown(self) -> dict:
        cross_qkv = sum(layer.cross_attn.count_qkv_params() for layer in self.decoder_layers)
        total = sum(p.numel() for p in self.parameters())
        return {
            "cross_qkv_params_per_layer": self.decoder_layers[0].cross_attn.count_qkv_params(),
            "cross_qkv_params_total": cross_qkv,
            "total_model_params": total,
        }


# ==============================================================================
# 3. Causal Language Model — MiniGPT (Phase 3 — Experiment 3)
# ==============================================================================

class CausalTransformerBlock(nn.Module):
    """
    Pre-LN Causal Transformer Block supporting all 5 controlled attention variants:
      - 'dense_dense':     Dense Q/K + Dense V + Exact Softmax
      - 'rank1_dense':     Rank-1 Q/K + Dense V + Exact Softmax
      - 'dense_diag':      Dense Q/K + Diag V + Exact Softmax
      - 'rank1_diag':      Rank-1 Q/K + Diag V + Exact Softmax (Proposed Exact)
      - 'chebyshev_rank1': Rank-1 Q/K + Diag V + Degree-K Chebyshev Softmax (O(Knd))
    Optionally appends ChebyshevProductActivation (Eq. 19-20) with separate param tracking.
    """

    def __init__(
        self,
        d: int,
        num_heads: int = 8,
        attn_variant: str = "rank1_diag",
        chebyshev_degree: int = 6,
        use_chebyshev_act: bool = False,
        act_rank_R: int = 4,
        act_degree_K: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attn_variant = attn_variant
        self.norm1 = nn.LayerNorm(d)

        if attn_variant == "dense_dense":
            self.attn = StructuredAttention(d=d, num_heads=num_heads, qk_mode="dense", v_mode="dense")
        elif attn_variant == "rank1_dense":
            self.attn = StructuredAttention(d=d, num_heads=num_heads, qk_mode="rank1", v_mode="dense")
        elif attn_variant == "dense_diag":
            self.attn = StructuredAttention(d=d, num_heads=num_heads, qk_mode="dense", v_mode="diag")
        elif attn_variant == "rank1_diag":
            self.attn = StructuredAttention(d=d, num_heads=num_heads, qk_mode="rank1", v_mode="diag")
        elif attn_variant == "chebyshev_rank1":
            self.attn = ChebyshevRankOneAttention(d=d, num_heads=num_heads, degree=chebyshev_degree)
        elif attn_variant == "linear_transformer":
            self.attn = LinearTransformerAttention(d=d, num_heads=num_heads)
        elif attn_variant == "performer":
            self.attn = PerformerAttention(d=d, num_heads=num_heads, num_features=64)
        elif attn_variant == "mqa":
            self.attn = MultiQueryAttention(d=d, num_heads=num_heads)

        else:
            raise ValueError(f"Unknown attn_variant: {attn_variant}")

        self.out_proj = nn.Linear(d, d, bias=False)
        self.drop1 = nn.Dropout(dropout)

        self.cheb_act = (
            ChebyshevProductActivation(d=d, rank_R=act_rank_R, degree_K=act_degree_K)
            if use_chebyshev_act
            else None
        )

        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.attn(self.norm1(x), causal=True)
        h = self.out_proj(h)
        if self.cheb_act is not None:
            h = self.cheb_act(h)
        x = x + self.drop1(h)
        x = x + self.mlp(self.norm2(x))
        return x


class MiniGPT(nn.Module):
    """
    Compact GPT-style Causal Language Model for Tiny Shakespeare & WikiText-2 validation.
    """

    def __init__(
        self,
        vocab_size: int,
        d: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        max_seq_len: int = 256,
        attn_variant: str = "rank1_diag",
        chebyshev_degree: int = 6,
        use_chebyshev_act: bool = False,
        act_rank_R: int = 4,
        act_degree_K: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d = d
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.attn_variant = attn_variant

        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_seq_len, d))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(
                    d=d,
                    num_heads=num_heads,
                    attn_variant=attn_variant,
                    chebyshev_degree=chebyshev_degree,
                    use_chebyshev_act=use_chebyshev_act,
                    act_rank_R=act_rank_R,
                    act_degree_K=act_degree_K,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_f = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        # Weight tying between token embedding and LM output head
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, n = idx.shape
        assert n <= self.max_seq_len, f"Sequence length {n} exceeds max_seq_len {self.max_seq_len}"

        x = self.drop(self.tok_emb(idx) + self.pos_emb[:, :n, :])
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.norm_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def parameter_breakdown(self) -> dict:
        qkv_per_layer = self.blocks[0].attn.count_qkv_params()
        qkv_total = sum(b.attn.count_qkv_params() for b in self.blocks)
        act_total = sum(
            b.cheb_act.count_activation_params() for b in self.blocks if b.cheb_act is not None
        )
        total = sum(p.numel() for p in self.parameters())
        return {
            "qkv_params_per_layer": qkv_per_layer,
            "qkv_params_total": qkv_total,
            "cheb_activation_params_total": act_total,
            "total_model_params": total,
        }