"""DAG parsing, validation, and topological sort for the clinical SCM."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional

import pandas as pd


@dataclass
class NodeSpec:
    name: str
    type: Literal["continuous", "binary", "external_image"]
    parents: List[str]
    unit: str
    mechanism: Optional[Dict]  # None for external_image


@dataclass
class DAGSpec:
    name: str
    description: str
    nodes: Dict[str, NodeSpec]
    topo_order: List[str]       # trained nodes only, topologically sorted
    trained_nodes: List[str]    # continuous + binary, topo-sorted
    external_nodes: List[str]   # external_image nodes


_REQUIRED_MECHANISM_KEYS = {
    "nsf": {"transforms", "bins", "hidden_features"},
    "gaussian": {"hidden_features"},
    "empirical_bernoulli": set(),
    "conditional_bernoulli": {"hidden_features"},
}

_VALID_NODE_TYPES = {"continuous", "binary", "external_image"}
_VALID_KINDS = set(_REQUIRED_MECHANISM_KEYS.keys())


def load_spec(path: str | Path) -> DAGSpec:
    """Parse JSON, validate schema, check for cycles, compute topo order."""
    path = Path(path)
    with open(path) as f:
        raw = json.load(f)

    name = raw.get("name", "")
    description = raw.get("description", "")
    raw_nodes = raw.get("nodes", {})

    # Build NodeSpec objects
    nodes: Dict[str, NodeSpec] = {}
    for node_name, nd in raw_nodes.items():
        ntype = nd.get("type")
        if ntype not in _VALID_NODE_TYPES:
            raise ValueError(f"Node '{node_name}' has unknown type '{ntype}'.")
        mechanism = nd.get("mechanism", None)
        if ntype != "external_image":
            if mechanism is None:
                raise ValueError(f"Node '{node_name}' (type={ntype}) missing 'mechanism' key.")
            kind = mechanism.get("kind")
            if kind not in _VALID_KINDS:
                raise ValueError(f"Node '{node_name}' has unknown mechanism kind '{kind}'.")
            missing = _REQUIRED_MECHANISM_KEYS[kind] - set(mechanism.keys())
            if missing:
                raise ValueError(f"Node '{node_name}' mechanism missing keys: {missing}.")
        nodes[node_name] = NodeSpec(
            name=node_name,
            type=ntype,
            parents=nd.get("parents", []),
            unit=nd.get("unit", ""),
            mechanism=mechanism,
        )

    # Validate all parent references
    for node_name, ns in nodes.items():
        for p in ns.parents:
            if p not in nodes:
                raise ValueError(
                    f"Node '{node_name}' references unknown parent '{p}'."
                )

    # At least one trained node required
    trained = [n for n, ns in nodes.items() if ns.type in ("continuous", "binary")]
    external = [n for n, ns in nodes.items() if ns.type == "external_image"]
    if not trained:
        raise ValueError("Spec must contain at least one continuous or binary node.")

    # Topological sort (Kahn's algorithm) on trained nodes only
    # Build in-degree and adjacency considering only trained nodes
    in_degree: Dict[str, int] = {n: 0 for n in trained}
    children: Dict[str, List[str]] = {n: [] for n in trained}
    for n in trained:
        for p in nodes[n].parents:
            if p in in_degree:  # parent is a trained node
                in_degree[n] += 1
                children[p].append(n)

    queue = deque(n for n in trained if in_degree[n] == 0)
    topo: List[str] = []
    while queue:
        n = queue.popleft()
        topo.append(n)
        for child in children[n]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)

    if len(topo) != len(trained):
        raise ValueError("Spec contains a cycle among trained nodes.")

    return DAGSpec(
        name=name,
        description=description,
        nodes=nodes,
        topo_order=topo,
        trained_nodes=topo,
        external_nodes=external,
    )


def validate_observations(df: pd.DataFrame, spec: DAGSpec) -> None:
    """Ensure df has columns for every trained node."""
    missing = [n for n in spec.trained_nodes if n not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing columns for trained nodes: {missing}")
