import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SirenLayer(nn.Module):
    """Single sinusoidal linear layer: sin(ω₀ · (Wx + b)).

    Weight initialisation follows Sitzmann et al. 2020 (SIREN) so that the
    distribution of activations stays consistent across layers at init.
    """

    def __init__(self, in_features: int, out_features: int, omega_0: float,
                 is_first: bool = False):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)
        if is_first:
            bound = 1.0 / in_features
        else:
            bound = math.sqrt(6.0 / in_features) / omega_0
        nn.init.uniform_(self.linear.weight, -bound, bound)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class SirenFiLMDecoder(nn.Module):
    """SIREN decoder with per-layer FiLM modulation from the latent code.

    Implements the Cinema-paper architecture (arxiv 2506.09668):
      - Sinusoidal activations throughout
      - For each modulated layer h, the latent code z is projected to
        scale α and shift β via a dedicated linear network:
            [α, β] = M^h z + μ^h
        and applied as:
            sin(ω₀ · α ⊙ (W^h x + b^h) + β)
        β is intentionally NOT scaled by ω₀ so the latent captures
        low-frequency subject-specific variation.

    Drop-in replacement for SdfDecoder — accepts the same concat_input
    format [latent | coords] and internally splits them.
    """

    def __init__(
        self,
        latent_size: int,
        dims: list,
        omega_0: float = 30.0,
        modulate_layers=(1, 3, 5, 7),
        dropout=None,
        dropout_prob: float = 0.0,
        time_encoding: bool = False,
        # kept for API compatibility with SdfDecoder, not used:
        norm_layers=(),
        latent_in=(),
        weight_norm: bool = False,
        xyz_in_all=None,
        use_tanh: bool = False,
        latent_dropout: bool = False,
    ):
        super().__init__()
        self.omega_0 = omega_0
        self.modulate_layers = set(modulate_layers)
        # Dropout is incompatible with SIREN: zeroed activations feed into
        # sin(ω₀ · 0) = 0 at downstream layers, collapsing the network.
        self.dropout = None
        self.dropout_prob = 0.0
        self.time_encoding = time_encoding
        self.coords_dim = 5 if time_encoding else 4

        dims = list(dims)
        self.num_hidden = len(dims)  # number of hidden layers

        # Layer 0: coords → first hidden dim (no latent, no FiLM)
        setattr(self, "lin0", SirenLayer(self.coords_dim, dims[0], omega_0, is_first=True))

        # Layers 1…num_hidden-1: hidden → hidden
        for h in range(1, self.num_hidden):
            setattr(self, f"lin{h}", SirenLayer(dims[h - 1], dims[h], omega_0))

        # Output layer: last hidden → 1 scalar
        self.output_layer = nn.Linear(dims[-1], 1)
        # Small init keeps early predictions inside ±clamp_value so gradients
        # flow through torch.clamp in the loss from step 1.
        nn.init.normal_(self.output_layer.weight, 0.0, 1e-3)
        nn.init.zeros_(self.output_layer.bias)

        # FiLM modulation networks — one per modulated layer
        for h in modulate_layers:
            mod = nn.Linear(latent_size, 2 * dims[h])
            # Small non-zero weight so gradient flows to latent from step 1.
            # Bias: α → 1, β → 0 so the network starts as a plain SIREN.
            nn.init.normal_(mod.weight, 0.0, 1e-3)
            # α bias = 0: 1 + tanh(0) = 1  →  identity-SIREN at init
            # β bias = 0: no shift at init
            mod.bias = nn.Parameter(torch.zeros(2 * dims[h]))
            setattr(self, f"modulation_{h}", mod)

    def forward(self, concat_input: torch.Tensor) -> torch.Tensor:
        concat_input = concat_input.to(dtype=torch.float32)
        latent = concat_input[:, :-self.coords_dim]   # (B, latent_size)
        coords = concat_input[:, -self.coords_dim:]   # (B, 4 or 5)

        # First hidden layer: coords only
        x = getattr(self, "lin0")(coords)

        # Remaining hidden layers
        for h in range(1, self.num_hidden):
            lin = getattr(self, f"lin{h}")
            if h in self.modulate_layers:
                mod = getattr(self, f"modulation_{h}")
                film = mod(latent)                               # (B, 2*hidden_dim)
                alpha_raw, beta = film.chunk(2, dim=-1)
                # Constrain α to (0, 2) so effective frequency ω₀·α stays
                # bounded regardless of condition-latent magnitude.
                # 1 + tanh(0) = 1 at init, matching the identity-SIREN start.
                alpha = 1.0 + torch.tanh(alpha_raw)
                pre = lin.linear(x)                              # raw pre-activation
                x = torch.sin(self.omega_0 * alpha * pre + beta)
            else:
                x = lin(x)

            if self.dropout is not None and h in self.dropout:
                x = F.dropout(x, p=self.dropout_prob, training=self.training)

        return self.output_layer(x)
