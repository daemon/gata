from dataclasses import dataclass
from typing import Protocol, TYPE_CHECKING

from ..chat import Agent
from ._metric import Metric, MultiMetric
from ..chat.message import ChatHistory, string_content

if TYPE_CHECKING:
    from ..graph import AgentGraph, Graph


class Evaluator[InputType](Protocol):
    @property
    def name(self) -> str: ...

    def evaluate(self, input: InputType) -> Metric: ...


@dataclass(frozen=True)
class AgentResult:
    agent: Agent
    metric: MultiMetric


class AgentGraphEvaluatorExecutor:
    def __init__(self, evaluators: list[Evaluator[ChatHistory]]) -> None:
        self.evaluators = evaluators

    def submit(self, agent_graph: "AgentGraph", metric_name: str = "multimetric") -> "Graph[AgentResult]":
        return agent_graph.transform(
            lambda agent, _: AgentResult(
                agent=agent,
                metric=MultiMetric(
                    name=metric_name,
                    value=tuple(
                        evaluator.evaluate(agent.messages)
                        for evaluator in self.evaluators
                    )
                )
            )
        )


class StringLengthEvaluator:
    name = "string_length"

    def evaluate(self, history: ChatHistory) -> Metric[int]:
        return Metric(
            name=self.name,
            description="The string length of the last message in the chat history",
            value=len(string_content(history[-1])),
        )
