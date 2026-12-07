from dataclasses import dataclass, field
from typing import Any, Callable, Final, Iterable, Literal, Self
import uuid
import hashlib
from concurrent.futures import ThreadPoolExecutor

from litellm.chat_completions.dispatch import ChatResult
import numpy as np
import networkx as nx

from ._completion import Completion
from .message import string_content


@dataclass
class AgentInbox:
    messages: dict["Agent", str] = field(default_factory=dict)

    def format(
        self,
        format: str = "Agent {agent_hash} said {message}",
        delimiter: str = "\n",
        instruction: str = "",
    ) -> str:
        messages = []
        
        for agent, message in self.messages.items():
            messages.append(format.format(agent_hash=agent.short_hash, message=message))
        
        if instruction:
            messages.append(instruction)
        
        return delimiter.join(messages)
    
    def clear(self) -> None:
        self.messages.clear()
    
    def receive(self, message: str, sender: "Agent") -> None:
        self.messages[sender] = message


class Agent:
    def __init__(
        self,
        name: str | None = None,
        *,
        completion: Completion,
    ) -> None:
        self.name = name
        self._completion = completion
        self.uuid: Final[str] = str(uuid.uuid4())
        self.short_hash = hashlib.sha256(self.uuid.encode()).hexdigest()[:12]
        self.messages = []
        self.inbox: Final[AgentInbox] = AgentInbox()
    
    def last_message_content(self) -> str:
        return string_content(self.messages[-1])

    def send(self, message: str, other_agent: Self) -> None:
        other_agent.receive(message, self)
    
    def send_all(self, message: str, other_agents: Iterable[Self]) -> None:
        for other_agent in other_agents:
            self.send(message, other_agent)

    def receive(self, message: str, other_agent: Self) -> None:
        self.inbox.receive(message, other_agent)

    def reset(self) -> None:
        self.messages = []
        self.inbox.clear()
    
    def completion(self, messages: list[dict[str, Any]]) -> ChatResult:
        self.messages.extend(messages)
        chat_result = self._completion.completion(messages)
        self.messages.append(chat_result.choices[0].message)
        
        return chat_result
    
    async def acompletion(self, messages: list[dict[str, Any]]) -> ChatResult:
        self.messages.extend(messages)
        chat_result = await self._completion.acompletion(messages)
        self.messages.append(chat_result.choices[0].message)

        return chat_result
    
    def __repr__(self) -> str:
        return f"Agent(name={self.name}, short_hash={self.short_hash})"
    
    def __hash__(self) -> int:
        return hash(self.uuid)
    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Agent):
            return False

        return self.uuid == other.uuid


class AgentGraph:
    def __init__(self, *, num_threads: int = 1) -> None:
        self.graph = nx.DiGraph()
        self.num_threads = num_threads
        self.executor = ThreadPoolExecutor(max_workers=num_threads)
    
    def __enter__(self) -> Self:
        return self
    
    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.shutdown()
    
    def shutdown(self) -> None:
        self.executor.shutdown()
    
    def neighbors(self, agent: Agent) -> list[Agent]:
        return list(self.graph.neighbors(agent))
    
    def propagate[T](self, fn: Callable[[Agent, list[Agent]], T]) -> dict[Agent, T]:
        futures = []

        for agent in self.agents:
            futures.append(self.executor.submit(fn, agent, self.neighbors(agent)))

        return {agent: future.result() for agent, future in zip(self.agents, futures)}
    
    def visit[T](self, fn: Callable[[Agent], T]) -> dict[Agent, T]:
        futures = []

        for agent in self.agents:
            futures.append(self.executor.submit(fn, agent))

        return {agent: future.result() for agent, future in zip(self.agents, futures)}
    
    def add_agent(self, agent: Agent) -> None:
        self.graph.add_node(agent)
    
    def broadcast(self, messages: list[dict[str, Any]]) -> dict[Agent, ChatResult]:
        futures = []

        for agent in self.agents:
            futures.append(self.executor.submit(agent.completion, messages))

        return {agent: future.result() for agent, future in zip(self.agents, futures)}
    
    def reset(self) -> None:
        for agent in self.agents:
            agent.reset()
    
    def add_agents(self, agents: Iterable[Agent]) -> None:
        for agent in agents:
            self.add_agent(agent)
    
    def v(self, *agents: Agent) -> Self:
        """Shorthand fluent method for adding agents to the graph."""
        self.add_agents(agents)
        return self
    
    def e(self, agent1: Agent, agent2: Agent) -> Self:
        """Shorthand fluent method for adding an edge to the graph."""
        self.add_edge(agent1, agent2)
        return self
    
    def add_edge(self, agent1: Agent, agent2: Agent) -> None:
        self.graph.add_edge(agent1, agent2)
    
    @property
    def agents(self) -> list[Agent]:
        return list(self.graph.nodes)
    
    @property
    def edges(self) -> list[tuple[Agent, Agent]]:
        return list(self.graph.edges)
    
    def to_adjacency_matrix(self) -> np.ndarray:
        return nx.to_numpy_array(self.graph)
    
    @classmethod
    def from_adjacency_matrix(
        cls,
        matrix: np.ndarray,
        *,
        agent_factory: Callable[[], Agent] | None = None,
        agents: Iterable[Agent] | None = None,
        num_threads: int = 1,
    ) -> Self:
        graph = cls(num_threads=num_threads)
        agents = agents or []

        if not agents:
            agents = [agent_factory() for _ in range(matrix.shape[0])]
        
        graph.add_agents(agents)

        for i, agent in enumerate(agents):
            for j, other_agent in enumerate(agents):
                if matrix[i, j] > 0:
                    graph.add_edge(agent, other_agent)
        
        return graph


type GraphTopology = Literal[
    "complete", "star", "ring", "tree", "mesh", "random", "single", "wheel", "circulant", "ramanujan"
]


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
    """Generate a non-bipartite Ramanujan graph via rejection sampling.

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


def agent_graph(
    *,
    num_threads: int = 1,
    topology: GraphTopology | None = None,
    num_agents: int | None = None,
    adjacency_matrix: np.ndarray | None = None,
    agent_factory: Callable[[], Agent] | None = None,
    agents: Iterable[Agent] | None = None,
    degree: int = 1,  # used for circulant, tree (branching factor), random, and Ramanujan graphs
) -> AgentGraph:
    if topology is not None and adjacency_matrix is not None:
        raise ValueError("topology and adjacency matrix cannot be provided together")
    elif num_agents is not None and agents is not None:
        raise ValueError("num_agents and agents cannot be provided together")
    elif num_agents is not None and adjacency_matrix is not None:
        raise ValueError("num_agents and adjacency matrix cannot be provided together")
    elif topology is None and adjacency_matrix is None:
        raise ValueError("Either topology or adjacency matrix must be provided")
    elif num_agents is None and agents is None:
        raise ValueError("Either num_agents or agents must be provided")
    elif num_agents is not None and agent_factory is None:
        raise ValueError("agent_factory must be provided if num_agents is provided")

    match topology:
        case "complete":
            adjacency_matrix = nx.to_numpy_array(nx.complete_graph(num_agents))
        case "star":
            adjacency_matrix = nx.to_numpy_array(nx.star_graph(num_agents))
        case "ring":
            adjacency_matrix = nx.to_numpy_array(nx.cycle_graph(num_agents))
        case "tree":
            if degree < 1:
                raise ValueError("degree must be >= 1 for tree topology (branching factor)")

            tree = nx.empty_graph(num_agents)
            tree.add_edges_from(((i - 1) // degree, i) for i in range(1, num_agents))
            adjacency_matrix = nx.to_numpy_array(tree)
        case "circulant":
            if degree < 1:
                raise ValueError("degree must be >= 1 for circulant topology")
            circulant = nx.DiGraph()
            circulant.add_nodes_from(range(num_agents))
            circulant.add_edges_from(
                (i, (i - offset) % num_agents)
                for i in range(num_agents)
                for offset in range(1, degree + 1)
            )
            adjacency_matrix = nx.to_numpy_array(circulant)
        case "mesh":
            adjacency_matrix = nx.to_numpy_array(nx.grid_graph(dim=(int(np.sqrt(num_agents)), int(np.sqrt(num_agents)))))
        case "random":
            adjacency_matrix = nx.to_numpy_array(random_graph(num_agents, degree))
        case "single":
            adjacency_matrix = nx.to_numpy_array(nx.empty_graph(num_agents))
        case "wheel":
            adjacency_matrix = nx.to_numpy_array(nx.wheel_graph(num_agents))
        case "ramanujan":
            adjacency_matrix = nx.to_numpy_array(ramanujan_graph(num_agents, degree))
        case None:
            pass
        case _:
            raise ValueError(f"Invalid topology: {topology}")
    
    return AgentGraph.from_adjacency_matrix(
        adjacency_matrix,
        agent_factory=agent_factory,
        agents=agents,
        num_threads=num_threads,
    )
