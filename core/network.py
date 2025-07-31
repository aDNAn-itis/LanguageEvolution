import random
from typing import List

import core.utils as utils


def _generate_probability_distribution(num_agents: int, kind: str = "scale_free"):
    if kind == "scale_free":
        return utils.zipf(num_agents)
    elif kind == "log_normal":
        return utils.log_normal(num_agents)
    else:
        raise ValueError(f"Unknown network kind: {kind}")


def build_neighbor_lists(
    num_agents: int,
    kind: str = "scale_free",
) -> List[List[int]]:
    """Return lists of neighbours for each agent index.

    The algorithm mimics the heuristic in *preliminary/agent.py* that
    repeatedly samples edges until every node has at least one neighbour.
    """
    if num_agents <= 1:
        return [[] for _ in range(num_agents)]

    dist = _generate_probability_distribution(num_agents, kind)
    neighbors: List[List[int]] = [[] for _ in range(num_agents)]

    def _disconnected():
        return any(len(n) == 0 for n in neighbors)

    def _populate():
        for i in range(num_agents):
            prob = dist[i]
            if not neighbors[i]:
                for j in range(num_agents):
                    if j == i:
                        continue
                    if random.random() < prob:
                        if j not in neighbors[i]:
                            neighbors[i].append(j)
                        if i not in neighbors[j]:
                            neighbors[j].append(i)

    while _disconnected():
        _populate()

    return neighbors

