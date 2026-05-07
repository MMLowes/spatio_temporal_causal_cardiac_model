"""ClinicalSCM: JSON-driven structural causal model for clinical variables."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd
import torch
import torch.nn as nn

from .dag import DAGSpec, load_spec, validate_observations
from .mechanisms import Mechanism, build_mechanism


class ClinicalSCM(nn.Module):
    """
    Structural causal model built from a DAGSpec.

    Public API is in natural units (years, mmHg, 0/1). All internal
    computation uses z-score standardized values for continuous variables.
    Binary variables are always raw (0/1) internally.

    Only clinical variables are handled here. The image mechanism (INR
    auto-decoder) lives in models/inr/ and is NOT part of this module.
    """

    def __init__(self, spec: DAGSpec):
        super().__init__()
        self.spec = spec

        # Standardization buffers for continuous nodes (filled during fit)
        for node in spec.trained_nodes:
            if spec.nodes[node].type == "continuous":
                self.register_buffer(f"_mean_{node}", torch.zeros(1))
                self.register_buffer(f"_std_{node}", torch.ones(1))

        # Build one mechanism per trained node; parent_dim = #trained parents
        self.mechanisms = nn.ModuleDict()
        for node in spec.trained_nodes:
            trained_parents = self._trained_parents(node)
            self.mechanisms[node] = build_mechanism(spec.nodes[node], len(trained_parents))

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ClinicalSCM":
        """Convenience: load_spec(path) then construct."""
        return cls(load_spec(path))

    def _trained_parents(self, node: str) -> List[str]:
        """Return parents of node that are in spec.trained_nodes (excl. external_image)."""
        return [p for p in self.spec.nodes[node].parents if p in self.spec.trained_nodes]

    # ------------------------------------------------------------------
    # Standardization helpers
    # ------------------------------------------------------------------

    def _standardize(self, node: str, value: torch.Tensor) -> torch.Tensor:
        mean = getattr(self, f"_mean_{node}")
        std = getattr(self, f"_std_{node}")
        return (value - mean) / std

    def _unstandardize(self, node: str, value: torch.Tensor) -> torch.Tensor:
        mean = getattr(self, f"_mean_{node}")
        std = getattr(self, f"_std_{node}")
        return value * std + mean

    # ------------------------------------------------------------------
    # Parent tensor builders
    # ------------------------------------------------------------------

    def _pa_std_from_dict(self, values: Dict[str, torch.Tensor], parent_names: List[str], batch_size: int) -> torch.Tensor:
        """Concatenate parent values into a (B, D) tensor. Continuous parents are z-scored."""
        if not parent_names:
            return torch.zeros(batch_size, 0, device=self._device())
        parts = []
        for p in parent_names:
            v = values[p].float()
            if v.dim() == 0:
                v = v.unsqueeze(0).expand(batch_size)
            if self.spec.nodes[p].type == "continuous":
                v = self._standardize(p, v)
            parts.append(v.unsqueeze(-1))
        return torch.cat(parts, dim=-1)

    def _pa_std_from_df(self, df: pd.DataFrame, parent_names: List[str]) -> torch.Tensor:
        """Same as above, but reads values from a DataFrame."""
        n = len(df)
        if not parent_names:
            return torch.zeros(n, 0)
        parts = []
        for p in parent_names:
            v = torch.tensor(df[p].values, dtype=torch.float32)
            if self.spec.nodes[p].type == "continuous":
                v = self._standardize(p, v)
            parts.append(v.unsqueeze(-1))
        return torch.cat(parts, dim=-1)

    def _device(self) -> torch.device:
        try:
            p = next(self.parameters())
            return p.device
        except StopIteration:
            return torch.device("cpu")

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def fit(
        self,
        df: pd.DataFrame,
        epochs: int = 2000,
        lr: float = 1e-3,
        batch_size: int = 1024,
        val_frac: float = 0.1,
        verbose: bool = True,
    ) -> Dict:
        """
        (1) Compute and freeze standardization buffers from the training split.
        (2) Fit each mechanism independently by MLE in topological order.

        Returns per-node train/val NLL curves.
        """
        validate_observations(df, self.spec)

        n = len(df)
        if n<=10:
            print(f"Warning: small dataset (n={n}), using all for both train and val.")
            df_train = df
            df_val = df
        else:
            n_val = max(1, int(n * val_frac))
            rng = torch.Generator().manual_seed(0)
            perm = torch.randperm(n, generator=rng).numpy()
            df_val = df.iloc[perm[:n_val]].reset_index(drop=True)
            df_train = df.iloc[perm[n_val:]].reset_index(drop=True)

        # Step 1: compute all standardization buffers before fitting anything
        for node in self.spec.trained_nodes:
            if self.spec.nodes[node].type == "continuous":
                vals = torch.tensor(df_train[node].values, dtype=torch.float32)
                getattr(self, f"_mean_{node}").fill_(vals.mean().item())
                getattr(self, f"_std_{node}").fill_(vals.std().clamp(min=1e-6).item())

        # Step 2: fit each mechanism in topological order
        history: Dict[str, Dict] = {}
        for node in self.spec.trained_nodes:
            if verbose:
                print(f"\nFitting [{node}]  ({self.spec.nodes[node].type})")

            trained_parents = self._trained_parents(node)
            pa_train = self._pa_std_from_df(df_train, trained_parents)
            pa_val = self._pa_std_from_df(df_val, trained_parents)

            v_nat_train = torch.tensor(df_train[node].values, dtype=torch.float32)
            v_nat_val = torch.tensor(df_val[node].values, dtype=torch.float32)

            if self.spec.nodes[node].type == "continuous":
                v_train = self._standardize(node, v_nat_train)
                v_val = self._standardize(node, v_nat_val)
            else:
                v_train = v_nat_train
                v_val = v_nat_val

            history[node] = self.mechanisms[node].fit(
                v_train, pa_train, v_val, pa_val,
                epochs=epochs, lr=lr, batch_size=batch_size,
                verbose=verbose, node_name=node,
            )

        return history

    # ------------------------------------------------------------------
    # Inference: log_prob, abduct, counterfactual, sample
    # ------------------------------------------------------------------

    def log_prob(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Joint log p(observations) under the DAG factorization. Returns (B,) tensor."""
        B = self._batch_size(observations)
        device = self._device()
        total = torch.zeros(B, device=device)
        for node in self.spec.trained_nodes:
            pa = self._pa_std_from_dict(observations, self._trained_parents(node), B)
            v = observations[node].float()
            if self.spec.nodes[node].type == "continuous":
                v = self._standardize(node, v)
            lp = self.mechanisms[node].log_prob(v, pa)
            total = total + lp
        return total

    def abduct(self, observations: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Return exogenous noise ε for every trained node, keyed by node name."""
        B = self._batch_size(observations)
        eps: Dict[str, torch.Tensor] = {}
        for node in self.spec.trained_nodes:
            pa = self._pa_std_from_dict(observations, self._trained_parents(node), B)
            v = observations[node].float()
            if self.spec.nodes[node].type == "continuous":
                v = self._standardize(node, v)
            eps[node] = self.mechanisms[node].abduct(v, pa)
        return eps

    def counterfactual(
        self,
        observations: Dict[str, torch.Tensor],
        intervention: Dict[str, Union[float, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """
        Three-step counterfactual inference in topological order.

        For each node in topo order:
          - If node in intervention: use the intervened value (ε discarded).
          - Else: predict from the abducted ε and the COUNTERFACTUAL parents
            (not the observed ones). Using observed parents here is the classic
            do-calculus bug; we avoid it by propagating cf values forward.
        Intervening on external_image nodes raises ValueError.
        Returns natural-unit values for every trained node.
        """
        bad = set(intervention) & set(self.spec.external_nodes)
        if bad:
            raise ValueError(
                f"Cannot intervene on external_image node(s) {bad}. "
                "That is the image mechanism's (INR's) responsibility."
            )

        B = self._batch_size(observations)

        # Step 1: abduct exogenous noise from observations
        eps = self.abduct(observations)

        # Steps 2+3: forward pass with intervention, using CF parents
        cf: Dict[str, torch.Tensor] = {}
        for node in self.spec.trained_nodes:
            if node in intervention:
                v = intervention[node]
                if isinstance(v, (int, float)):
                    v = torch.full((B,), float(v), dtype=torch.float32, device=self._device())
                cf[node] = v.float()
            else:
                pa = self._pa_std_from_dict(cf, self._trained_parents(node), B)
                if self.spec.nodes[node].type == "continuous":
                    v_std = self.mechanisms[node].predict(eps[node], pa)
                    cf[node] = self._unstandardize(node, v_std)
                else:
                    cf[node] = self.mechanisms[node].predict(eps[node], pa)

        return cf

    def sample(self, n: int) -> Dict[str, torch.Tensor]:
        """
        Ancestral sampling from the joint distribution.
        Returns natural-unit values for every trained node.
        External_image nodes are not included.
        """
        values: Dict[str, torch.Tensor] = {}
        for node in self.spec.trained_nodes:
            pa = self._pa_std_from_dict(values, self._trained_parents(node), n)
            if self.spec.nodes[node].type == "continuous":
                v_std = self.mechanisms[node].sample(n, pa)
                values[node] = self._unstandardize(node, v_std)
            else:
                values[node] = self.mechanisms[node].sample(n, pa)
        return values

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _batch_size(self, observations: Dict[str, torch.Tensor]) -> int:
        for v in observations.values():
            if isinstance(v, torch.Tensor):
                return v.shape[0]
        raise ValueError("observations dict contains no tensors")
