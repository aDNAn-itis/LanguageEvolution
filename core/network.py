import random
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

import networkx as nx


def build_graph(
    num_agents: int,
    network_params: Optional[Mapping[str, Any]] = None,
) -> nx.Graph:
    """Build a social graph with optional multiple disconnected components.

    Node attribute "component_id" is set for every node at construction.

    Parameters (in network_params):
    - kind: "scale_free" | "log_normal" | "erdos_renyi" | "complete"
    - seed: int | None
    - num_components: int (>=1). If >1, build that many disconnected components
      of the same kind.
    - component_sizes: optional sizes summing to num_agents
    - component_weights: optional fractional weights to derive sizes
    - kind_params: optional dict of generator-specific parameters
        - scale_free: {m}
        - log_normal: {mu, sigma}
        - erdos_renyi: {p}
    """
    params = dict(network_params or {})
    kind = str(params.get("kind", "scale_free"))
    seed = params.get("seed")
    num_components = max(1, int(params.get("num_components", 1) or 1))
    sizes = derive_component_sizes(num_agents, num_components, params)
    kind_params = dict(params.get("kind_params", {}) or {})

    # Build each component with local indices, then relabel to global ids
    G = nx.Graph()
    start = 0
    for comp_id, csize in enumerate(sizes):
        local_seed = (seed if seed is not None else 0) + comp_id
        H = generate_connected_component(
            csize, kind=kind, seed=local_seed, **kind_params
        )
        # Relabel nodes to global ids starting at `start`
        mapping = {i: start + i for i in range(csize)}
        H = nx.relabel_nodes(H, mapping)
        # Annotate component id
        nx.set_node_attributes(H, {n: comp_id for n in H.nodes()}, name="component_id")
        G = nx.compose(G, H)
        start += csize

    return G


def split(
    G: nx.Graph,
    num_components: int,
    within_kind: str = "keep",
    kind_params: Optional[Mapping[str, Any]] = None,
    partition_method: str = "preserve_structure",
    seed: Optional[int] = None,
) -> nx.Graph:
    """Split a graph into `num_components` disconnected components.

    - Partition nodes so nearby nodes stay together.

    - `within_kind` controls intra-group connectivity after the split:
        - "keep": keep existing intra-group edges (remove only cross edges)
        - "scale_free" | "log_normal" | "erdos_renyi" | "complete": rewire within each group
    - Node attribute "component_id" is updated to the new group ids [0..k-1].
    """
    rng = random.Random(seed)
    kind_params = dict(kind_params or {})

    k = max(1, int(num_components))
    if k <= 1:
        return G

    # Partition within each current connected component; distribute k proportionally by size.
    comps = [set(c) for c in nx.connected_components(G)]
    sizes = [len(c) for c in comps]
    total = sum(sizes) or 1
    per_cc = [max(1, round(k * (s / total))) for s in sizes]
    # Adjust rounding to sum exactly k.
    while sum(per_cc) < k:
        idx = max(range(len(per_cc)), key=lambda i: sizes[i] / max(1, per_cc[i]))
        per_cc[idx] += 1
    while sum(per_cc) > k:
        idx = max(range(len(per_cc)), key=lambda i: per_cc[i] / max(1, sizes[i]))
        per_cc[idx] = max(1, per_cc[idx] - 1)

    groups: List[Set[int]] = []
    for cc_nodes in nx.connected_components(G):
        if len(cc_nodes) <= 1:
            groups.append(set(cc_nodes))
        else:
            H = G.subgraph(cc_nodes).copy()
            groups.extend(partition_graph(H, k=k, method=partition_method, rng=rng))

    remove_cross_edges_and_rewire(G, groups, within_kind, kind_params, seed)
    assign_new_component_ids(G, groups)
    return G


def merge(
    G: nx.Graph,
    components: List[Set[int]] = None,
    strategy: str = "random_pairs",
    p_cross: float = 0.0,
    seed: Optional[int] = None,
) -> nx.Graph:
    """Merge disconnected components into a single connected graph.
    - components is a list components to merge
    """
    rng = random.Random(seed)

    if components:
        comp_to_nodes: Dict[int, List[int]] = {}
        for n, data in G.nodes(data=True):
            cid = data.get("component_id")
            comp_to_nodes.setdefault(cid, []).append(n)

        missing = [cid for cid in components if cid not in comp_to_nodes]
        if missing:
            raise ValueError(f"Unknown component_id(s): {missing}")

        groups = [comp_to_nodes[cid] for cid in components]
    else:
        groups = [list(c) for c in nx.connected_components(G)]

    if len(groups) <= 1:
        return G

    if strategy == "random_pairs":
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                a, b = groups[i], groups[j]
                if not a or not b:
                    continue
                u = rng.choice(a)
                v = rng.choice(b)
                if u != v:
                    G.add_edge(u, v)
    elif strategy == "chain":
        order = list(range(len(groups)))
        rng.shuffle(order)
        for i, j in zip(order, order[1:]):
            a, b = groups[i], groups[j]
            if a and b:
                G.add_edge(rng.choice(a), rng.choice(b))
    elif strategy == "sbm":
        p = max(0.0, min(1.0, float(p_cross)))
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                for u in groups[i]:
                    for v in groups[j]:
                        if rng.random() < p:
                            G.add_edge(u, v)
    elif strategy == "hub":
        hubs: List[int] = []
        for nodes in groups:
            if not nodes:
                continue
            hub = max(nodes, key=lambda n: G.degree(n))
            hubs.append(hub)
        if len(hubs) >= 2:
            center = hubs[0]
            for h in hubs[1:]:
                if center != h:
                    G.add_edge(center, h)
    else:
        raise ValueError(f"Unknown merge strategy: {strategy!r}")

    return G


def remove_cross_edges_and_rewire(
    G: nx.Graph,
    groups: Sequence[Set[int]],
    within_kind: str,
    kind_params: Mapping[str, Any],
    seed: Optional[int],
) -> None:
    """Remove cross-group edges, optionally rewire within groups, and ensure each group is connected."""
    group_of: Dict[int, int] = {}
    for gid, nodes in enumerate(groups):
        for n in nodes:
            group_of[n] = gid
    to_remove = [(u, v) for u, v in G.edges() if group_of.get(u) != group_of.get(v)]
    G.remove_edges_from(to_remove)

    if within_kind != "keep":
        for gid, nodes in enumerate(groups):
            nodes = list(nodes)
            if len(nodes) > 1:
                rewire_subgraph(
                    G,
                    nodes=nodes,
                    kind=within_kind,
                    seed=(None if seed is None else seed + gid),
                    **kind_params,
                )

    rng = random.Random(seed)
    for nodes in groups:
        ensure_connected_within(G, nodes, rng=rng)


def assign_new_component_ids(G: nx.Graph, groups: Sequence[Set[int]]) -> None:
    """Assign contiguous component_id labels 0..k-1 for the given groups."""
    for gid, nodes in enumerate(groups):
        for n in nodes:
            G.nodes[n]["component_id"] = gid


def derive_component_sizes(total: int, k: int, params: Mapping[str, Any]) -> List[int]:
    weights = params.get("component_weights", None)
    if weights:
        w = [float(x) for x in weights]
        if len(w) != k:
            raise ValueError("component_weights length must equal num_components")
        s = float(sum(w)) or 1.0
        counts = [int(round(float(x) / s * total)) for x in w]
        while sum(counts) < total:
            counts[counts.index(max(counts))] += 1
        while sum(counts) > total:
            counts[counts.index(max(counts))] -= 1
        return counts
    base = total // k
    rem = total % k
    return [base + (1 if i < rem else 0) for i in range(k)]


def generate_connected_component(
    n: int, kind: str, seed: Optional[int] = None, **kind_params: Any
) -> nx.Graph:
    if n <= 1:
        H = nx.Graph()
        H.add_nodes_from(range(n))
        return H
    rng = random.Random(seed)
    if kind == "scale_free":
        m = int(kind_params.get("m", 1))
        m = max(1, min(m, max(1, n - 1)))
        H = nx.barabasi_albert_graph(n, m, seed=seed)
    elif kind == "log_normal":
        mu = float(kind_params.get("mu", 1.0))
        sigma = float(kind_params.get("sigma", 1.0))
        deg_seq = [max(1, round(rng.lognormvariate(mu, sigma))) for _ in range(n)]
        # Ensure the degree sequence has an even sum (required by configuration_model)
        if sum(deg_seq) % 2 == 1:
            idx = rng.randrange(n)
            deg_seq[idx] += 1
        H = nx.configuration_model(deg_seq, seed=seed)
        H = nx.Graph(H)
        H.remove_edges_from(nx.selfloop_edges(H))
    elif kind == "erdos_renyi":
        p = float(kind_params.get("p", 2.0 / max(1, n - 1)))
        H = nx.fast_gnp_random_graph(n, p, seed=seed)
    elif kind == "complete":
        H = nx.complete_graph(n)
    else:
        raise ValueError(f"Unknown kind: {kind!r}")

    if not nx.is_connected(H):
        comps = [list(c) for c in nx.connected_components(H)]
        # stitch together disconnected components with a random edge
        for a, b in zip(comps, comps[1:]):
            H.add_edge(rng.choice(a), rng.choice(b))
    return H


def partition_graph(
    G: nx.Graph, k: int, method: str, rng: random.Random
) -> List[Set[int]]:
    """
    Returns up to k disjoint node-sets whose union is V(G).
    method="random" -> size-balanced random partition
    otherwise       -> modularity communities, then KL bisection of largest parts until k (fallback: random halving).
    If we overshoot, merge extras into the first part (original behavior).
    """
    nodes = list(G.nodes())
    n = len(nodes)
    if k <= 1 or n <= 1:
        return [set(nodes)]
    k = min(k, n)  # never try to create more parts than nodes
    method = str(method or "")

    if method == "random":
        return random_partition(nodes, k, rng)
    elif method == "preserve_structure":
        # structure-aware path
        parts = initial_communities(G, nodes)
        parts = grow_to_k_parts(G, parts, k, rng)
        merge_excess(parts, k)
    else:
        raise ValueError(f"Unknown partition method: {method!r}")
    return parts


def random_partition(nodes: List[int], k: int, rng: random.Random) -> List[Set[int]]:
    rng.shuffle(nodes)
    base, rem = divmod(len(nodes), k)
    groups = []
    start = 0
    for i in range(k):
        size = base + (1 if i < rem else 0)
        groups.append(set(nodes[start : start + size]))
        start += size
    return groups


def initial_communities(G: nx.Graph, nodes: List[int]) -> List[Set[int]]:
    comms = nx.algorithms.community.greedy_modularity_communities(G)
    comms = [set(c) for c in comms]
    return comms if comms else [set(nodes)]


def grow_to_k_parts(
    G: nx.Graph, parts: List[Set[int]], k: int, rng: random.Random
) -> List[Set[int]]:
    """Split the largest part until we have at least k parts or cannot split."""
    while len(parts) < k:
        # choose largest by size
        largest_idx = max(range(len(parts)), key=lambda i: len(parts[i]))
        S = parts.pop(largest_idx)
        if len(S) <= 1:
            parts.append(S)
            break  # no further splitting possible

        a, b = bisect_or_random(G, S, rng)
        parts.extend([a, b])
    return parts


def bisect_or_random(
    G: nx.Graph, S: Set[int], rng: random.Random
) -> (Set[int], Set[int]):
    """Try Kernighan–Lin on G[S]; if it errors, random split S into two halves."""
    try:
        a, b = nx.algorithms.community.kernighan_lin_bisection(G.subgraph(S))
        return set(a), set(b)
    except Exception:
        S_list = list(S)
        rng.shuffle(S_list)
        mid = len(S_list) // 2
        return set(S_list[:mid]), set(S_list[mid:])


def merge_excess(parts: List[Set[int]], k: int) -> None:
    """If we overshoot, merge surplus parts into parts[0] (maintains original behavior)."""
    while len(parts) > k:
        parts[0].update(parts.pop())


def rewire_subgraph(
    G: nx.Graph,
    nodes: Iterable[int],
    kind: str,
    seed: Optional[int] = None,
    **kind_params: Any,
) -> None:
    nodes = list(nodes)
    if len(nodes) <= 1:
        return
    H = generate_connected_component(len(nodes), kind=kind, seed=seed, **kind_params)
    mapping = {i: nodes[i] for i in range(len(nodes))}
    existing = [(u, v) for u, v in G.subgraph(nodes).edges()]
    G.remove_edges_from(existing)
    for u, v in H.edges():
        G.add_edge(mapping[u], mapping[v])


def ensure_connected_within(
    G: nx.Graph, nodes: Iterable[int], rng: random.Random
) -> None:
    nodes = list(nodes)
    if len(nodes) <= 1:
        return
    H = G.subgraph(nodes).copy()
    if H.number_of_edges() == 0:
        order = nodes[:]
        rng.shuffle(order)
        for a, b in zip(order, order[1:]):
            if a != b:
                G.add_edge(a, b)
        return
    if not nx.is_connected(H):
        comps = [list(c) for c in nx.connected_components(H)]
        for c1, c2 in zip(comps, comps[1:]):
            G.add_edge(rng.choice(c1), rng.choice(c2))


def component_nodes(G: nx.Graph) -> Dict[int, List[int]]:
    """Return mapping component_id -> sorted list of nodes.

    Prefers node attribute 'component_id' if present; otherwise derives from
    connected components.
    """
    comp_attr = node_to_component(G)
    comps: Dict[int, List[int]] = {}
    for n, cid in comp_attr.items():
        if isinstance(cid, int):
            comps.setdefault(cid, []).append(n)
    for k in list(comps.keys()):
        comps[k] = sorted(comps[k])
    return comps


def node_to_component(G: nx.Graph) -> Dict[int, int]:
    """Return mapping node -> component_id.

    Prefers node attribute 'component_id' if present; otherwise derives from
    connectivity and assigns contiguous ids.
    """
    comp_attr = nx.get_node_attributes(G, "component_id")
    assert comp_attr is not None, "component_id attribute is not present in the graph"
    return {int(n): int(cid) for n, cid in comp_attr.items() if isinstance(cid, int)}


def neighbors_within_component(G: nx.Graph, node: int) -> List[int]:
    """Neighbors of node that share its component_id (or connected component)."""
    comp_map = node_to_component(G)
    cid = comp_map.get(node)
    return [n for n in G.neighbors(node) if comp_map.get(n) == cid and n != node]


def preserve_node_attrs(src: nx.Graph, dst: nx.Graph, names: List[str]) -> None:
    """Copy listed node attributes from src to dst where nodes overlap."""
    for name in names:
        attrs = nx.get_node_attributes(src, name)
        if attrs:
            nx.set_node_attributes(dst, attrs, name=name)


def rebuild_within_components(
    G: nx.Graph,
    kind: str = "scale_free",
    seed: Optional[int] = None,
    kind_params: Optional[Mapping[str, Any]] = None,
    respect_component_ids: bool = False,
) -> nx.Graph:
    """Rewire edges inside each current connected component; keep components disjoint.

    - Node set is preserved exactly.
    - If respect_component_ids, rebuild within component_id groups when present.
    - Always preserves node attribute 'component_id' from the source graph.
    """
    kind_params = dict(kind_params or {})
    if respect_component_ids:
        comp_attr = nx.get_node_attributes(G, "component_id")
        if comp_attr and set(comp_attr.keys()) == set(G.nodes()):
            comp_map: Dict[int, List[int]] = {}
            for node, cid in comp_attr.items():
                comp_map.setdefault(int(cid), []).append(int(node))
            comps = [sorted(nodes) for _, nodes in sorted(comp_map.items())]
        else:
            comps = [sorted(list(c)) for c in nx.connected_components(G)]
    else:
        comps = [sorted(list(c)) for c in nx.connected_components(G)]
    G_new = nx.Graph()
    G_new.add_nodes_from(G.nodes())
    for comp_index, nodes in enumerate(comps):
        n = len(nodes)
        if n <= 1:
            continue
        local_seed = (seed if seed is not None else 0) + comp_index
        H = generate_connected_component(n, kind=kind, seed=local_seed, **kind_params)
        for u_local, v_local in H.edges():
            u = nodes[u_local]
            v = nodes[v_local]
            if u != v:
                G_new.add_edge(u, v)
    preserve_node_attrs(G, G_new, ["component_id"])
    return G_new


def node_distances_from(
    G: nx.Graph,
    focus_node: int,
) -> Dict[int, int]:
    """Return mapping node -> shortest path distance from focus_node.

    Only includes reachable nodes (same component). focus_node has distance 0.
    """
    try:
        lengths = nx.single_source_shortest_path_length(G, focus_node)
    except (nx.NetworkXError, nx.NodeNotFound):
        return {focus_node: 0}
    return dict(lengths)


def nodes_within_path_distance(
    G: nx.Graph,
    focus_node: int,
    max_distance: int,
) -> List[int]:
    """Return nodes within (inclusive) max_distance hops of focus_node.

    Uses shortest path length. Only includes reachable nodes (same component).
    """
    if max_distance < 0:
        return []
    try:
        lengths = nx.single_source_shortest_path_length(G, focus_node)
    except (nx.NetworkXError, nx.NodeNotFound):
        return [focus_node]
    return sorted([n for n, d in lengths.items() if d <= max_distance])


def sample_component_nodes(
    G: nx.Graph,
    focus_node_idx: int,
    k: int,
    mode: str,
    rng: random.Random,
    require_focus_node: bool = True,
) -> List[int]:
    """Sample up to k nodes for focus_node_idx within its component.

    - mode: 'connected' (neighbors), 'random' (uniform within component), 'one_to_one'.
    - Always includes focus_node_idx if require_anchor is True.
    """
    k = max(1, int(k))
    mode = str(mode or "one_to_one").lower()
    nodes: List[int] = []
    if require_focus_node:
        nodes.append(focus_node_idx)
    if mode == "one_to_one" or k <= len(nodes):
        return list(dict.fromkeys(nodes))[:k]
    if mode == "connected":
        nbrs = neighbors_within_component(G, focus_node_idx)
        rng.shuffle(nbrs)
        extra = nbrs[: k - len(nodes)]
    elif mode == "random":
        comp_map = node_to_component(G)
        cid = comp_map.get(focus_node_idx)
        comp_nodes = [
            n
            for n, c in comp_map.items()
            if c == cid and n != focus_node_idx and n not in nodes
        ]
        rng.shuffle(comp_nodes)
        extra = comp_nodes[: k - len(nodes)]
    else:
        extra = []
    nodes.extend(extra)
    # Deduplicate & cap to k
    return list(dict.fromkeys(nodes))[:k]
