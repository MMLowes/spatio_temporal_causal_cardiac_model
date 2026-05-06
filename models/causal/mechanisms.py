"""Per-node mechanism implementations for the clinical SCM."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import zuko.flows

from .dag import NodeSpec


class Mechanism(ABC, nn.Module):
    """Abstract base — every mechanism implements log_prob, sample, abduct, predict, fit."""

    node_type: str  # "continuous" or "binary"

    @abstractmethod
    def log_prob(self, value: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        """Return (B,) log-probability of value given parents (standardized inputs)."""

    @abstractmethod
    def sample(self, n: int, parents_tensor: torch.Tensor) -> torch.Tensor:
        """Return (n,) or (B,) samples given parents (standardized)."""

    @abstractmethod
    def abduct(self, value: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        """Return exogenous noise ε from observed value and parents (standardized)."""

    @abstractmethod
    def predict(self, eps: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        """Return value from noise ε and parents (standardized). Inverse of abduct."""

    @abstractmethod
    def fit(
        self,
        values: torch.Tensor,
        parents: torch.Tensor,
        val_values: torch.Tensor,
        val_parents: torch.Tensor,
        epochs: int,
        lr: float,
        batch_size: int,
        verbose: bool,
        node_name: str = "",
    ) -> Dict:
        """Fit mechanism by MLE. Returns dict with 'train_nll' and 'val_nll' lists."""


# ---------------------------------------------------------------------------
# Continuous mechanism: Neural Spline Flow
# ---------------------------------------------------------------------------

class NSFContinuous(Mechanism):
    """
    Conditional normalizing flow using zuko's Neural Spline Flow.
    Operates in standardized (z-score) space. Context dim = sum of parent dims.
    """

    node_type = "continuous"

    def __init__(self, context_dim: int, transforms: int, bins: int, hidden_features: List[int]):
        super().__init__()
        self.context_dim = context_dim
        self.flow = zuko.flows.NSF(
            features=1,
            context=context_dim,
            transforms=transforms,
            bins=bins,
            hidden_features=hidden_features,
        )

    def _get_dist(self, parents_tensor: torch.Tensor):
        if self.context_dim == 0:
            return self.flow()
        return self.flow(parents_tensor)

    def log_prob(self, value: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(parents_tensor)
        v = value.unsqueeze(-1) if value.dim() == 1 else value
        return dist.log_prob(v)

    def sample(self, n: int, parents_tensor: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(parents_tensor)
        if self.context_dim == 0:
            s = dist.sample((n,))  # (n, 1)
        else:
            s = dist.sample()  # (B, 1)
        return s.squeeze(-1)

    def abduct(self, value: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(parents_tensor)
        v = value.unsqueeze(-1) if value.dim() == 1 else value
        eps = dist.transform.inv(v)
        return eps.squeeze(-1)

    def predict(self, eps: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(parents_tensor)
        e = eps.unsqueeze(-1) if eps.dim() == 1 else eps
        x = dist.transform(e)
        return x.squeeze(-1)

    def fit(
        self,
        values: torch.Tensor,
        parents: torch.Tensor,
        val_values: torch.Tensor,
        val_parents: torch.Tensor,
        epochs: int,
        lr: float,
        batch_size: int,
        verbose: bool,
        node_name: str = "",
    ) -> Dict:
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        n = len(values)
        train_nll_curve: List[float] = []
        val_nll_curve: List[float] = []

        for epoch in range(epochs):
            self.train()
            perm = torch.randperm(n)
            epoch_loss = 0.0
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                loss = -self.log_prob(values[idx], parents[idx]).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(idx)
            train_nll_curve.append(epoch_loss / n)

            self.eval()
            with torch.no_grad():
                val_nll = -self.log_prob(val_values, val_parents).mean().item()
            val_nll_curve.append(val_nll)

            if verbose and (epoch + 1) % max(1, epochs // 5) == 0:
                print(f"  [{node_name}] epoch {epoch+1}/{epochs}  train_nll={train_nll_curve[-1]:.4f}  val_nll={val_nll:.4f}")

        return {"train_nll": train_nll_curve, "val_nll": val_nll_curve}


# ---------------------------------------------------------------------------
# Binary root mechanism: Empirical Bernoulli
# ---------------------------------------------------------------------------

class EmpiricalBernoulli(Mechanism):
    """
    Binary root node. Stores empirical P(Y=1) as a buffer.

    Abduction uses the Pawlowski midpoint convention for binary SCMs:
      Y=1 → U feasible set = [0, p)   → canonical ε = p/2
      Y=0 → U feasible set = [p, 1)   → canonical ε = (p + 1) / 2
    This is a point estimate of the unidentifiable true U.
    """

    node_type = "binary"

    def __init__(self):
        super().__init__()
        self.register_buffer("p", torch.tensor(0.5))

    def _bern_dist(self) -> torch.distributions.Bernoulli:
        return torch.distributions.Bernoulli(probs=self.p.clamp(1e-6, 1 - 1e-6))

    def log_prob(self, value: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        return self._bern_dist().log_prob(value)

    def sample(self, n: int, parents_tensor: torch.Tensor) -> torch.Tensor:
        return self._bern_dist().sample((n,))

    def abduct(self, value: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        p = self.p
        return torch.where(value > 0.5, p / 2, (p + 1.0) / 2)

    def predict(self, eps: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        return (eps < self.p).float()

    def fit(
        self,
        values: torch.Tensor,
        parents: torch.Tensor,
        val_values: torch.Tensor,
        val_parents: torch.Tensor,
        epochs: int,
        lr: float,
        batch_size: int,
        verbose: bool,
        node_name: str = "",
    ) -> Dict:
        self.p.fill_(values.float().mean().item())
        train_nll = -self._bern_dist().log_prob(values).mean().item()
        val_nll = -self._bern_dist().log_prob(val_values).mean().item()
        if verbose:
            print(f"  [{node_name}] empirical p={self.p.item():.4f}  train_nll={train_nll:.4f}  val_nll={val_nll:.4f}")
        return {"train_nll": [train_nll], "val_nll": [val_nll]}


# ---------------------------------------------------------------------------
# Binary conditional mechanism: MLP → Bernoulli
# ---------------------------------------------------------------------------

class ConditionalBernoulli(Mechanism):
    """
    Binary node with parents. MLP maps standardized parent features to a logit,
    which is passed through sigmoid to get P(Y=1 | pa).

    Abduction uses the Pawlowski midpoint convention:
      Y=1 → ε = p(pa) / 2
      Y=0 → ε = (p(pa) + 1) / 2
    See EmpiricalBernoulli for the rationale.
    """

    node_type = "binary"

    def __init__(self, parent_dim: int, hidden_features: List[int]):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = parent_dim
        for h in hidden_features:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def _prob(self, parents_tensor: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(parents_tensor)).squeeze(-1)

    def log_prob(self, value: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        p = self._prob(parents_tensor)
        return torch.distributions.Bernoulli(probs=p.clamp(1e-6, 1 - 1e-6)).log_prob(value)

    def sample(self, n: int, parents_tensor: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            p = self._prob(parents_tensor)
        return torch.distributions.Bernoulli(probs=p.clamp(1e-6, 1 - 1e-6)).sample()

    def abduct(self, value: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        # no no_grad here: gradient must flow through p when training jointly with the INR
        p = self._prob(parents_tensor)
        return torch.where(value > 0.5, p / 2, (p + 1.0) / 2)

    def predict(self, eps: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        # no no_grad here: gradient must flow through p when training jointly with the INR
        p = self._prob(parents_tensor)
        return (eps < p).float()

    def fit(
        self,
        values: torch.Tensor,
        parents: torch.Tensor,
        val_values: torch.Tensor,
        val_parents: torch.Tensor,
        epochs: int,
        lr: float,
        batch_size: int,
        verbose: bool,
        node_name: str = "",
    ) -> Dict:
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        n = len(values)
        train_nll_curve: List[float] = []
        val_nll_curve: List[float] = []

        for epoch in range(epochs):
            self.train()
            perm = torch.randperm(n)
            epoch_loss = 0.0
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                loss = -self.log_prob(values[idx], parents[idx]).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(idx)
            train_nll_curve.append(epoch_loss / n)

            self.eval()
            with torch.no_grad():
                val_nll = -self.log_prob(val_values, val_parents).mean().item()
            val_nll_curve.append(val_nll)

            if verbose and (epoch + 1) % max(1, epochs // 5) == 0:
                print(f"  [{node_name}] epoch {epoch+1}/{epochs}  train_nll={train_nll_curve[-1]:.4f}  val_nll={val_nll:.4f}")

        return {"train_nll": train_nll_curve, "val_nll": val_nll_curve}


# ---------------------------------------------------------------------------
# Continuous mechanism: Conditional Gaussian
# ---------------------------------------------------------------------------

class ConditionalGaussian(Mechanism):
    """
    Conditional Gaussian: V = μ(pa) + σ(pa) · ε,  ε ~ N(0, 1).

    An MLP maps parent features to (mean, log_std). Abduction is exact:
      ε = (V - μ(pa)) / σ(pa)
    so counterfactuals do NOT suffer from the bimodal-ε pathology that can
    affect NSF with discrete (binary) context at short training horizons.

    Use when the linear-Gaussian assumption for the residual is acceptable,
    e.g. for nodes whose only parent is binary. Production runs with complex
    continuous parents should use NSF.
    """

    node_type = "continuous"

    def __init__(self, parent_dim: int, hidden_features: List[int]):
        super().__init__()
        in_dim = max(parent_dim, 1)  # dummy dim when there are no parents
        layers: List[nn.Module] = []
        for h in hidden_features:
            layers += [nn.Linear(in_dim, h), nn.Tanh()]
            in_dim = h
        layers.append(nn.Linear(in_dim, 2))  # → (mean, log_std)
        self.net = nn.Sequential(*layers)
        self.parent_dim = parent_dim

    def _params(self, parents_tensor: torch.Tensor):
        B = parents_tensor.shape[0]
        inp = parents_tensor if self.parent_dim > 0 else torch.zeros(B, 1)
        out = self.net(inp)
        mean = out[:, 0]
        std = torch.exp(out[:, 1].clamp(-5.0, 5.0))
        return mean, std

    def log_prob(self, value: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        mean, std = self._params(parents_tensor)
        return torch.distributions.Normal(mean, std).log_prob(value)

    def sample(self, n: int, parents_tensor: torch.Tensor) -> torch.Tensor:
        mean, std = self._params(parents_tensor)
        return torch.distributions.Normal(mean, std).rsample()

    def abduct(self, value: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        mean, std = self._params(parents_tensor)
        return (value - mean) / std

    def predict(self, eps: torch.Tensor, parents_tensor: torch.Tensor) -> torch.Tensor:
        mean, std = self._params(parents_tensor)
        return eps * std + mean

    def fit(
        self,
        values: torch.Tensor,
        parents: torch.Tensor,
        val_values: torch.Tensor,
        val_parents: torch.Tensor,
        epochs: int,
        lr: float,
        batch_size: int,
        verbose: bool,
        node_name: str = "",
    ) -> Dict:
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        n = len(values)
        train_nll_curve: List[float] = []
        val_nll_curve: List[float] = []

        for epoch in range(epochs):
            self.train()
            perm = torch.randperm(n)
            epoch_loss = 0.0
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                loss = -self.log_prob(values[idx], parents[idx]).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(idx)
            train_nll_curve.append(epoch_loss / n)

            self.eval()
            with torch.no_grad():
                val_nll = -self.log_prob(val_values, val_parents).mean().item()
            val_nll_curve.append(val_nll)

            if verbose and (epoch + 1) % max(1, epochs // 5) == 0:
                print(f"  [{node_name}] epoch {epoch+1}/{epochs}  train_nll={train_nll_curve[-1]:.4f}  val_nll={val_nll:.4f}")

        return {"train_nll": train_nll_curve, "val_nll": val_nll_curve}


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_mechanism(node_spec: NodeSpec, parent_dim: int) -> Mechanism:
    """Dispatch to the correct Mechanism subclass based on node_spec.mechanism['kind']."""
    ntype = node_spec.type
    mspec = node_spec.mechanism  # already validated by load_spec

    if ntype == "continuous":
        kind = mspec["kind"]
        if kind == "nsf":
            return NSFContinuous(
                context_dim=parent_dim,
                transforms=mspec["transforms"],
                bins=mspec["bins"],
                hidden_features=mspec["hidden_features"],
            )
        if kind == "gaussian":
            return ConditionalGaussian(
                parent_dim=parent_dim,
                hidden_features=mspec["hidden_features"],
            )
        raise ValueError(f"Unknown continuous mechanism kind: {kind}")

    if ntype == "binary":
        kind = mspec["kind"]
        if kind == "empirical_bernoulli":
            return EmpiricalBernoulli()
        if kind == "conditional_bernoulli":
            return ConditionalBernoulli(
                parent_dim=parent_dim,
                hidden_features=mspec["hidden_features"],
            )
        raise ValueError(f"Unknown binary mechanism kind: {kind}")

    raise ValueError(f"build_mechanism called for unsupported node type: {ntype}")
