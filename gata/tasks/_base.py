from typing import Self, TYPE_CHECKING, Any

from ..chat.message import ChatHistory
from ..evaluate import Evaluator


if TYPE_CHECKING:
    from ..graph import AgentGraph


class Task:
    def __init__(self, **parameters: Any) -> None:
        self.parameters = parameters or {}

    @property
    def name(self) -> str:
        raise NotImplementedError

    @property
    def default_evaluators(self) -> list[Evaluator[ChatHistory]]:
        return []
    
    def on_task_start(self, agent_graph: "AgentGraph") -> None:
        pass

    def on_next_round(self, agent_graph: "AgentGraph") -> None:
        pass

    def on_task_end(self, agent_graph: "AgentGraph") -> None:
        pass

    @classmethod
    def generate(cls, **parameters: Any) -> Self:
        """Creates a new task with random parameters. Subclasses should override this method."""
        return cls(**parameters)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, parameters={self.parameters})"