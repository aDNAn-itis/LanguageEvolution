"""
Network.py

This module contains the functions for building the social graph of agents.
"""

import random
import networkx as nx 


def build_neighbor_lists(
    num_agents,
    kind="scale_free",       
    *,
    seed=None,        
    **nx_kwargs,                    
):
    """
    Return adjacency lists for each agent (undirected, connected).

    * default  ▶ legacy edge-sampling heuristic (exactly what you used before)
    * use_networkx=True ▶ BA or log-normal degree via NetworkX
    """
    rng = random.Random(seed)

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
    elif kind == "complete":
        G = nx.complete_graph(num_agents)
    else:
        raise ValueError(f"Unknown kind: {kind!r}")

    if not nx.is_connected(G):
        comps = list(nx.connected_components(G))
        for a, b in zip(comps, comps[1:]):
            G.add_edge(rng.choice(tuple(a)), rng.choice(tuple(b)))

    return [list(G.neighbors(i)) for i in range(num_agents)]

