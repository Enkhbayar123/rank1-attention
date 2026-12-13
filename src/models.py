import math
import torch
import torch.nn as nn
from src.attention import StructuredAttention


class SinusoidalFeatureMapper(nn.Module):
    """
    Deterministically maps standardized scalar features z in R^{B x n}
    into n tokens of embedding dimension d using sinusoidal frequencies:
      - Even channels (2k):   sin(z * freq_k)
      - Odd channels  (2k+1): cos(z * freq_k)
    """

    def __init__(self, d: int = 64, max_timescale: float = 100.0):
        super().__init__()
        assert d % 2 == 0, "Embedding dimension d must be even."
        self.d = d
        half_d = d // 2
        log_timescale = math.log(max_timescale) / max(half_d - 1, 1)
        freqs = torch.exp(-torch.arange(half_d, dtype=torch.float32) * log_timescale)
        self.register_buffer("freqs", freqs)  # (d/2,)

    @torch.no_grad()
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        z: (B, n) standardized scalar features
        Returns: X in R^{B x n x d}
        """
        angles = z.unsqueeze(-1) * self.freqs.view(1, 1, -1)  # (B, n, d/2)
        emb = torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1)
        return emb.flatten(start_dim=2)  # (B, n, d)


class FrozenAttentionFeatureExtractor(nn.Module):
    """
    Freezes all projection weights in StructuredAttention and outputs
    mean-pooled token representations in R^{B x d} for downstream classification.
    """

    def __init__(self, d: int = 64, qk_mode: str = "rank1", v_mode: str = "diag", seed: int = 11, init_std: float = 0.1):
        super().__init__()
        torch.manual_seed(seed)
        self.mapper = SinusoidalFeatureMapper(d=d)
        self.attn = StructuredAttention(d=d, qk_mode=qk_mode, v_mode=v_mode, init_std=init_std)

        # Freeze all parameters to isolate projection geometry
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    @torch.no_grad()
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.mapper(z)          # (B, n, d)
        y = self.attn(x)            # (B, n, d)
        return y.mean(dim=1)        # Mean-pool over tokens -> (B, d)