from dataclasses import dataclass, field
from typing import Any, Final, Iterable, Self
import copy
import uuid
import hashlib

from litellm.chat_completions.dispatch import ChatResult

from ._completion import Completion
from .message import string_content, ChatHistory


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
        self.messages: ChatHistory = []
        self.inbox: Final[AgentInbox] = AgentInbox()
  
    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        obj = type(self).__new__(type(self))
        obj.uuid = self.uuid
        memo[id(self)] = obj

        for key, value in vars(self).items():
            if key != "uuid":
                setattr(obj, key, copy.deepcopy(value, memo))

        return obj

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
