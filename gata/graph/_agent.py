from typing import Any, Iterable

from litellm.chat_completions.dispatch import ChatResult

from ._base import Graph
from ..chat import Agent


class AgentGraph(Graph[Agent]):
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

    @property
    def agents(self) -> list[Agent]:
        return list(self.graph.nodes)
