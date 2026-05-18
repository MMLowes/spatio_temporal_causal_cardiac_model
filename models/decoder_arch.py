#!/usr/bin/env python3
# Copyright 2004-present Facebook. All Rights Reserved.

import math

import torch.nn as nn
import torch
import torch.nn.functional as F


class HarmonicEncoding(nn.Module):
    """NeRF-style multi-frequency sinusoidal encoding.

    Maps (B, D) → (B, D * (1 + 2*L)) by appending sin/cos at octave frequencies
    2^0·π, 2^1·π, …, 2^(L-1)·π alongside the original values.
    """

    def __init__(self, num_frequencies: int, include_input: bool = True):
        super().__init__()
        self.L = num_frequencies
        self.include_input = include_input

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [x] if self.include_input else []
        for k in range(self.L):
            parts += [torch.sin(2.0 ** k * math.pi * x),
                      torch.cos(2.0 ** k * math.pi * x)]
        return torch.cat(parts, dim=-1)

    def out_dim(self, in_dim: int) -> int:
        base = in_dim if self.include_input else 0
        return base + in_dim * 2 * self.L


class SdfDecoderHarmonic(nn.Module):
    """SdfDecoder with harmonic coordinate encoding and expanding skip connections.

    Two differences from the standard SdfDecoder:

    1. Coordinates [x,y,z,(sin_t,cos_t)] are harmonically encoded before layer 0
       and at every skip layer, giving the network richer spatial/temporal features.

    2. Expanding skip: at each layer listed in `latent_in`, coord_enc is concatenated
       and the output dimension grows by coord_enc_dim (no compression back to
       hidden_dim). All subsequent layers operate on this wider representation.

    The external interface is identical to SdfDecoder — pass [latent | raw_coords].
    """

    def __init__(
        self,
        latent_size: int,
        dims: list,
        num_harmonics: int = 4,
        latent_in: tuple = (4,),
        dropout=None,
        dropout_prob: float = 0.0,
        norm_layers=(),
        weight_norm: bool = False,
        time_encoding: bool = False,
        # kept for API compatibility:
        xyz_in_all=None,
        use_tanh: bool = False,
        latent_dropout: bool = False,
    ):
        super().__init__()

        self.raw_coord_dim = 5 if time_encoding else 4
        self.harmonic      = HarmonicEncoding(num_frequencies=num_harmonics)
        self.coord_enc_dim = self.harmonic.out_dim(self.raw_coord_dim)
        self.latent_in     = set(latent_in)
        self.norm_layers   = set(norm_layers) if norm_layers else set()
        self.dropout       = dropout
        self.dropout_prob  = dropout_prob
        self.relu          = nn.ReLU()
        self.th            = nn.Tanh()

        dims       = list(dims)
        num_hidden = len(dims)

        def _make_lin(in_dim, out_dim):
            lin = nn.Linear(in_dim, out_dim)
            return nn.utils.weight_norm(lin) if weight_norm else lin

        # Layer 0: [latent | coord_enc] → dims[0]
        setattr(self, 'lin0', _make_lin(latent_size + self.coord_enc_dim, dims[0]))

        for i in range(1, num_hidden):
            # At skip layers: input is (prev_hidden + coord_enc), output is dims[i].
            # The layer sees a wider input but projects back to the standard hidden
            # size — subsequent layers are unchanged at dims[i].
            lin_in = (dims[i - 1] + self.coord_enc_dim
                      if i in self.latent_in else dims[i - 1])
            setattr(self, f'lin{i}', _make_lin(lin_in, dims[i]))

        # Output layer: last hidden → scalar
        setattr(self, f'lin{num_hidden}', nn.Linear(dims[-1], 1))
        self.num_layers = num_hidden + 1

    def forward(self, concat_input: torch.Tensor) -> torch.Tensor:
        concat_input = concat_input.to(torch.float32)
        coords_raw = concat_input[:, -self.raw_coord_dim:]
        latent     = concat_input[:, :-self.raw_coord_dim]
        coord_enc  = self.harmonic(coords_raw)

        x = torch.cat([latent, coord_enc], dim=1)

        for i in range(self.num_layers):
            if i > 0 and i in self.latent_in:
                x = torch.cat([x, coord_enc], dim=1)
            x = getattr(self, f'lin{i}')(x)
            if i < self.num_layers - 1:   # relu on all hidden layers; Tanh after last
                x = self.relu(x)
                if self.dropout is not None and i in self.dropout:
                    x = F.dropout(x, p=self.dropout_prob, training=self.training)

        return self.th(x)


class SdfDecoder(nn.Module):
    def __init__(
        self,
        latent_size,
        dims,
        dropout=None,
        dropout_prob=0.0,
        norm_layers=(),
        latent_in=(),
        weight_norm=False,
        xyz_in_all=None,
        use_tanh=False,
        latent_dropout=False,
        time_encoding=False
    ):
        super(SdfDecoder, self).__init__()

        self.time_encoding = time_encoding

        dims = [(latent_size + 5) if self.time_encoding else (latent_size + 4)] + dims + [1]
        self.num_layers = len(dims)
        self.norm_layers = norm_layers
        self.latent_in = latent_in
        self.latent_dropout = latent_dropout
        if self.latent_dropout:
            self.lat_dp = nn.Dropout(0.2)

        self.xyz_in_all = xyz_in_all
        self.weight_norm = weight_norm

        for layer in range(0, self.num_layers - 1):
            if layer + 1 in latent_in:
                out_dim = dims[layer + 1] - dims[0]
            else:
                out_dim = dims[layer + 1]
                if self.xyz_in_all and layer != self.num_layers - 2:
                    out_dim -= 4

            if weight_norm and layer in self.norm_layers:
                setattr(
                    self,
                    "lin" + str(layer),
                    nn.utils.weight_norm(nn.Linear(dims[layer], out_dim)),
                )
            else:
                setattr(self, "lin" + str(layer), nn.Linear(dims[layer], out_dim))

            if (
                (not weight_norm)
                and self.norm_layers is not None
                and layer in self.norm_layers
            ):
                setattr(self, "bn" + str(layer), nn.LayerNorm(out_dim))


        self.relu = nn.ReLU()
        #self.relu = nn.LeakyReLU(negative_slope=0.01)

        self.dropout_prob = dropout_prob
        self.dropout = dropout
        self.th = nn.Tanh()

    # input: N x (L+4)
    def forward(self, input):
        input = input.to(dtype=torch.float32)
        xyz = input[:, -5 if self.time_encoding else -4:]


        if input.shape[1] > 5 and self.latent_dropout:
            latent_vecs = input[:, :-5 if self.time_encoding else -4]
            latent_vecs = F.dropout(latent_vecs, p=0.2, training=self.training)
            x = torch.cat([latent_vecs, xyz], 1)
        else:
            x = input

        for layer in range(0, self.num_layers - 1):
            lin = getattr(self, "lin" + str(layer))
            if layer in self.latent_in:
                x = torch.cat([x, input], 1)
            elif layer != 0 and self.xyz_in_all:
                x = torch.cat([x, xyz], 1)
            x = lin(x)

            if layer < self.num_layers - 2:
                if (
                    self.norm_layers is not None
                    and layer in self.norm_layers
                    and not self.weight_norm
                ):
                    bn = getattr(self, "bn" + str(layer))
                    x = bn(x)
                x = self.relu(x)
                if self.dropout is not None and layer in self.dropout:
                    x = F.dropout(x, p=self.dropout_prob, training=self.training)


        x = self.th(x)

        return x