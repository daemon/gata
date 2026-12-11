from enum import StrEnum
import copy
from typing import Self, Callable, Iterable, Any, Hashable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import networkx as nx


class GraphTopology(StrEnum):
    COMPLETE = "complete"
    STAR = "star"
    RING = "ring"
    TREE = "tree"
    MESH = "mesh"
    RANDOM = "random"
    SINGLE = "single"
    WHEEL = "wheel"
    CIRCULANT = "circulant"
    RAMANUJAN = "ramanujan"
    CLIQUE_DISTRIBUTED_LEAVES = "clique_distributed_leaves"
    CLIQUE_SINGLE_HUB_LEAVES = "clique_single_hub_leaves"
    HUB_FIRST = "hub_first"
    BIPARTITE_MULTIHUB = "bipartite_multihub"


class Graph[T]:
    def __init__(self, *, num_threads: int = 1) -> None:
        self.graph = nx.DiGraph()
        self.num_threads = num_threads
        self.executor = ThreadPoolExecutor(max_workers=num_threads)
    
    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        obj = type(self).__new__(type(self))
        memo[id(self)] = obj

        obj.graph = copy.deepcopy(self.graph, memo)
        obj.num_threads = self.num_threads
        obj.executor = self.executor   # executor is shared between graphs

        return obj

    def __enter__(self) -> Self:
        return self
    
    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.shutdown()
    
    def shutdown(self) -> None:
        self.executor.shutdown()

    def neighbors(self, node: T) -> list[T]:
        return list(self.graph.neighbors(node))

    def transform[U: Hashable](self, fn: Callable[[T, list[T]], U]) -> "Graph[U]":
        """
        Creates a new graph with the same topology but the nodes transformed by the given function.

        Args:
            fn: A function that takes a node and its neighbors and returns a new node.

        Returns:
            The new graph.
        """
        futures = []

        for node in self.nodes:
            futures.append(self.executor.submit(fn, node, self.neighbors(node)))

        mapping = {node: future.result() for node, future in zip(self.nodes, futures)}
        graph = Graph(num_threads=self.num_threads)

        for node in mapping.values():
            graph.add_node(node)

        for src, dst in self.edges:
            graph.add_edge(mapping[src], mapping[dst])

        return graph
    
    def propagate[U](self, fn: Callable[[T, list[T]], U]) -> dict[T, U]:
        futures = []

        for node in self.nodes:
            futures.append(self.executor.submit(fn, node, self.neighbors(node)))

        return {node: future.result() for node, future in zip(self.nodes, futures)}
    
    def map[U](self, fn: Callable[[T], U]) -> dict[T, U]:
        futures = []

        for agent in self.nodes:
            futures.append(self.executor.submit(fn, agent))

        return {agent: future.result() for agent, future in zip(self.nodes, futures)}
    
    def add_node(self, node: T) -> None:
        self.graph.add_node(node)
    
    def add_nodes(self, nodes: Iterable[T]) -> None:
        for node in nodes:
            self.add_node(node)
    
    def v(self, *nodes: T) -> Self:
        """Shorthand fluent method for adding nodes to the graph."""
        self.add_nodes(nodes)
        return self
    
    def e(self, node1: T, node2: T) -> Self:
        """Shorthand fluent method for adding an edge to the graph."""
        self.add_edge(node1, node2)
        return self
    
    def add_edge(self, node1: T, node2: T) -> None:
        self.graph.add_edge(node1, node2)
    
    @property
    def nodes(self) -> list[T]:
        return list(self.graph.nodes)
    
    @property
    def edges(self) -> list[tuple[T, T]]:
        return list(self.graph.edges)
    
    def to_adjacency_matrix(self) -> np.ndarray:
        return nx.to_numpy_array(self.graph)
    
    @classmethod
    def from_adjacency_matrix[T: Hashable](
        cls,
        matrix: np.ndarray,
        *,
        node_factory: Callable[[], T] | None = None,
        nodes: Iterable[T] | None = None,
        num_threads: int = 1,
    ) -> "Graph[T]":
        graph = cls(num_threads=num_threads)
        nodes = nodes or []

        if not nodes:
            nodes = [node_factory() for _ in range(matrix.shape[0])]
        
        graph.add_nodes(nodes)

        for i, node in enumerate(nodes):
            for j, other_node in enumerate(nodes):
                if matrix[i, j] > 0:
                    graph.add_edge(node, other_node)
        
        return graph

    @classmethod
    def construct[T: Hashable](
        cls,
        *,
        num_threads: int = 1,
        topology: GraphTopology | None = None,
        num_nodes: int | None = None,
        adjacency_matrix: np.ndarray | None = None,
        node_factory: Callable[[], T] | None = None,
        nodes: Iterable[T] | None = None,
        degree: int = 1,  # used for circulant, tree (branching factor), random, and Ramanujan graphs
        num_edges: int | None = None,  # used to upper-bound the total number of edges in the graph
    ) -> "Graph[T]":
        if topology is not None and adjacency_matrix is not None:
            raise ValueError("topology and adjacency matrix cannot be provided together")
        elif num_nodes is not None and nodes is not None:
            raise ValueError("num_nodes and nodes cannot be provided together")
        elif num_nodes is not None and adjacency_matrix is not None:
            raise ValueError("num_nodes and adjacency matrix cannot be provided together")
        elif topology is None and adjacency_matrix is None:
            raise ValueError("Either topology or adjacency matrix must be provided")
        elif num_nodes is None and nodes is None:
            raise ValueError("Either num_nodes or nodes must be provided")
        elif num_nodes is not None and node_factory is None:
            raise ValueError("node_factory must be provided if num_nodes is provided")

        edge_budget_topologies = {
            GraphTopology.CLIQUE_DISTRIBUTED_LEAVES,
            GraphTopology.CLIQUE_SINGLE_HUB_LEAVES,
            GraphTopology.HUB_FIRST,
            GraphTopology.BIPARTITE_MULTIHUB,
        }

        if topology in edge_budget_topologies:
            if num_nodes is None:
                raise ValueError("num_nodes must be provided")
            elif num_edges is None:
                raise ValueError("num_edges must be provided")

        match topology:
            case GraphTopology.COMPLETE:
                adjacency_matrix = nx.to_numpy_array(nx.complete_graph(num_nodes))
            case GraphTopology.STAR:
                adjacency_matrix = nx.to_numpy_array(nx.star_graph(num_nodes))
            case GraphTopology.RING:
                adjacency_matrix = nx.to_numpy_array(nx.cycle_graph(num_nodes))
            case GraphTopology.TREE:
                if degree < 1:
                    raise ValueError("degree must be >= 1 for tree topology (branching factor)")

                tree = nx.empty_graph(num_nodes)
                tree.add_edges_from(((i - 1) // degree, i) for i in range(1, num_nodes))
                adjacency_matrix = nx.to_numpy_array(tree)
            case GraphTopology.CIRCULANT:
                if degree < 1:
                    raise ValueError("degree must be >= 1 for circulant topology")
                circulant = nx.DiGraph()
                circulant.add_nodes_from(range(num_nodes))
                circulant.add_edges_from(
                    (i, (i - offset) % num_nodes)
                    for i in range(num_nodes)
                    for offset in range(1, degree + 1)
                )
                adjacency_matrix = nx.to_numpy_array(circulant)
            case GraphTopology.MESH:
                adjacency_matrix = nx.to_numpy_array(nx.grid_graph(dim=(int(np.sqrt(num_nodes)), int(np.sqrt(num_nodes)))))
            case GraphTopology.RANDOM:
                adjacency_matrix = nx.to_numpy_array(random_graph(num_nodes, degree))
            case GraphTopology.SINGLE:
                adjacency_matrix = nx.to_numpy_array(nx.empty_graph(num_nodes))
            case GraphTopology.WHEEL:
                adjacency_matrix = nx.to_numpy_array(nx.wheel_graph(num_nodes))
            case GraphTopology.RAMANUJAN:
                adjacency_matrix = nx.to_numpy_array(ramanujan_graph(num_nodes, degree))
            case GraphTopology.CLIQUE_DISTRIBUTED_LEAVES:
                adjacency_matrix = nx.to_numpy_array(clique_leaves_graph(num_nodes, num_edges, distributed=True))
            case GraphTopology.CLIQUE_SINGLE_HUB_LEAVES:
                adjacency_matrix = nx.to_numpy_array(clique_leaves_graph(num_nodes, num_edges, distributed=False))
            case GraphTopology.HUB_FIRST:
                adjacency_matrix = nx.to_numpy_array(hub_first_graph(num_nodes, num_edges))
            case GraphTopology.BIPARTITE_MULTIHUB:
                adjacency_matrix = nx.to_numpy_array(bipartite_multihub_graph(num_nodes, num_edges))
            case None:
                pass
            case _:
                raise ValueError(f"Invalid topology: {topology}")
        
        return cls.from_adjacency_matrix(
            adjacency_matrix,
            node_factory=node_factory,
            nodes=nodes,
            num_threads=num_threads,
        )


def validate_edge_budget(num_nodes: int, num_edges: int) -> None:
    if num_nodes < 1:
        raise ValueError("num_nodes must be >= 1")

    if not num_nodes - 1 <= num_edges <= num_nodes * (num_nodes - 1) // 2:
        raise ValueError("Invalid edge budget for a connected simple graph")


def clique_leaves_graph(num_nodes: int, num_edges: int, *, distributed: bool = True) -> nx.Graph:
    validate_edge_budget(num_nodes, num_edges)

    k = max(k for k in range(1, num_nodes + 1) if k * (k - 1) // 2 + num_nodes - k <= num_edges)

    graph = nx.complete_graph(k)
    graph.add_nodes_from(range(num_nodes))

    for i in range(k, num_nodes):
        hub = (i - k) % k if distributed else 0
        graph.add_edge(hub, i)

    remaining = num_edges - graph.number_of_edges()
    candidates = [(u, v) for u in range(k) for v in range(k, num_nodes) if not graph.has_edge(u, v)]

    if distributed:
        degrees = dict(graph.degree())
        candidates.sort(key=lambda edge: (degrees[edge[0]], degrees[edge[1]], edge))

    graph.add_edges_from(candidates[:remaining])

    return graph


def hub_first_graph(num_nodes: int, num_edges: int) -> nx.Graph:
    validate_edge_budget(num_nodes, num_edges)
    graph = nx.empty_graph(num_nodes)
    remaining = num_edges

    for u in range(num_nodes):
        for v in range(u + 1, num_nodes):
            if remaining == 0:
                return graph

            graph.add_edge(u, v)
            remaining -= 1

    return graph


def bipartite_multihub_graph(num_nodes: int, num_edges: int) -> nx.Graph:
    validate_edge_budget(num_nodes, num_edges)

    if num_nodes == 1:
        return nx.empty_graph(1)

    if num_edges > num_nodes**2 // 4:
        raise ValueError("Edge budget exceeds the maximum for a bipartite graph")

    k = next(k for k in range(1, num_nodes // 2 + 1) if k * (num_nodes - k) >= num_edges)

    graph = nx.empty_graph(num_nodes)
    nx.set_node_attributes(graph, {i: int(i >= k) for i in range(num_nodes)}, "bipartite")
    graph.add_edges_from((0, v) for v in range(k, num_nodes))
    graph.add_edges_from((u, k) for u in range(1, k))
    remaining = num_edges - graph.number_of_edges()

    candidates = [(u, v) for u in range(1, k) for v in range(k, num_nodes) if not graph.has_edge(u, v)]
    graph.add_edges_from(candidates[:remaining])

    return graph


def random_graph(
    n: int,
    d: int,  # degree of each node
    *,
    seed: int | None = None,
) -> nx.Graph:
    if not 0 <= d < n:
        raise ValueError("Require 0 <= d < n")
    
    if n * d % 2 != 0:
        raise ValueError("n * d must be even")

    return nx.random_regular_graph(d, n, seed=seed)


def ramanujan_graph(
    n: int,
    d: int,
    *,
    seed: int | None = None,
    max_attempts: int = 1000,
    tol: float = 1e-8,
) -> nx.Graph:
    """
    Generate a non-bipartite Ramanujan graph via rejection sampling.

    Args:
        n: Number of nodes.
        d: Regular degree.
        seed: Random seed.
        max_attempts: Maximum number of candidate graphs.
        tol: Numerical eigenvalue tolerance.

    Raises:
        ValueError: Invalid graph parameters.
        RuntimeError: No qualifying graph was found.
    """
    if not 3 <= d < n:
        raise ValueError("Require 3 <= d < n")

    if n * d % 2 != 0:
        raise ValueError("n * d must be even")

    rng = np.random.default_rng(seed)
    bound = 2 * np.sqrt(d - 1)

    best_slem = float("inf")

    for attempt in range(max_attempts):
        G = nx.random_regular_graph(
            d,
            n,
            seed=int(rng.integers(2**32)),
        )

        if not nx.is_connected(G):
            continue

        if nx.is_bipartite(G):
            continue

        A = nx.to_numpy_array(G, dtype=np.float64)
        eigenvalues = np.linalg.eigvalsh(A)

        slem = max(
            abs(eigenvalues[0]),
            abs(eigenvalues[-2]),
        )

        best_slem = min(best_slem, slem)

        if slem <= bound + tol:
            G.graph.update(
                ramanujan=True,
                degree=d,
                eigenvalues=eigenvalues,
                spectral_radius=slem / d,
                spectral_gap=1 - eigenvalues[-2] / d,
                absolute_spectral_gap=1 - slem / d,
                ramanujan_bound=bound / d,
                attempts=attempt + 1,
            )

            return G

    raise RuntimeError(
        f"No Ramanujan graph found after {max_attempts} "
        f"attempts. Best adjacency SLEM: {best_slem:.6f}; "
        f"required <= {bound:.6f}."
    )
