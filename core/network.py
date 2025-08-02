"""
Network.py

This module contains the functions for building the social graph of agents.
"""

import random
from typing import List

import core.utils as utils

import networkx as nx 


def build_neighbor_lists(
    num_agents: int,
    kind: str = "scale_free",       # "scale_free" or "log_normal"
    *,
    use_networkx: bool = False,     # eventually retire legacy
    seed: int | None = None,        # forwarded to random / networkx
    **nx_kwargs,                    # extra args to NetworkX (m, mu, sigma…)
) -> List[List[int]]:
    """
    Return adjacency lists for each agent (undirected, connected).

    * default  ▶ legacy edge-sampling heuristic (exactly what you used before)
    * use_networkx=True ▶ BA or log-normal degree via NetworkX
    """
    rng = random.Random(seed)

    # ------------------------------------------------------------------
    # 1.  NetworkX path
    # ------------------------------------------------------------------
    if use_networkx:

        if num_agents <= 1:
            return [[] for _ in range(num_agents)]

        if kind == "scale_free":
            m = nx_kwargs.pop("m", 1)
            G = nx.barabasi_albert_graph(num_agents, m, seed=seed)
        elif kind == "log_normal":
            mu  = nx_kwargs.pop("mu", 1.0)
            sigma = nx_kwargs.pop("sigma", 1.0)
            deg_seq = [max(1, round(rng.lognormvariate(mu, sigma))) for _ in range(num_agents)]
            G = nx.configuration_model(deg_seq, seed=seed)
            G = nx.Graph(G)
            G.remove_edges_from(nx.selfloop_edges(G))
        else:
            raise ValueError(f"Unknown kind: {kind!r}")

        if not nx.is_connected(G):
            comps = list(nx.connected_components(G))
            for a, b in zip(comps, comps[1:]):
                G.add_edge(rng.choice(tuple(a)), rng.choice(tuple(b)))

        return [list(G.neighbors(i)) for i in range(num_agents)]

    # ------------------------------------------------------------------
    # 2.  Legacy fallback
    # ------------------------------------------------------------------
    if num_agents <= 1:
        return [[] for _ in range(num_agents)]

    if kind == "scale_free":
        dist = utils.zipf(num_agents)
    elif kind == "log_normal":
        dist = utils.log_normal(num_agents)
    else:
        raise ValueError(f"Unknown kind: {kind!r}")

    neighbours: List[List[int]] = [[] for _ in range(num_agents)]

    while any(len(n) == 0 for n in neighbours):          # keep looping until connected
        for i, prob in enumerate(dist):
            if neighbours[i]:                             # node i already has a link
                continue
            for j in range(num_agents):
                if j == i:
                    continue
                if rng.random() < prob:
                    if j not in neighbours[i]:
                        neighbours[i].append(j)
                    if i not in neighbours[j]:
                        neighbours[j].append(i)

    return neighbours