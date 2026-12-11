from typing import override, Self, TYPE_CHECKING
import random

from ._base import Task


if TYPE_CHECKING:
    from ..graph import AgentGraph


TOPICS = [
    "a cat",
    "a house",
    "a plane",
    "a man and a dog",
    "a computer",
    "a shrub",
]


class ShortStoryTask(Task):
    name = "short_story"

    @override
    def on_task_start(self, agent_graph: "AgentGraph") -> None:
        agent_graph.broadcast([
            dict(role="user", content=f"Write a {self.parameters['num_words']}-word story about {self.parameters['topic']}.")
        ])
    
    @override
    def on_next_round(self, agent_graph: "AgentGraph") -> None:
        instruction = (
            "Pick the most interesting story that you have seen so far (including your own) and make it "
            f"even more interesting. Keep it at 100 words or less about {self.parameters['topic']}. Respond with the story only."
        )

        agent_graph.propagate(lambda agent, neighbors: agent.send_all(agent.last_message_content(), neighbors))
        agent_graph.map(lambda agent: agent.completion([
            dict(role="user", content=agent.inbox.format(instruction=instruction))
        ]))
    
    @override
    @classmethod
    def generate(cls, num_words: int = 50) -> Self:
        return cls(topic=random.choice(TOPICS), num_words=num_words)
