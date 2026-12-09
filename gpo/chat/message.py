from typing import Any

from litellm.chat_completions.dispatch import ModelResponse, CustomStreamWrapper, ChatResult
from litellm.types.utils import Message


__all__ = ["string_content", "ChatMessage", "ChatHistory"]


type ChatMessage = Message | str | ChatResult | dict[str, Any]
type ChatHistory = list[ChatMessage]


def string_content(chat_result: ChatMessage) -> str:
    match chat_result:
        case ModelResponse() | CustomStreamWrapper():
            return chat_result.choices[0].message.content
        case Message():
            return chat_result.content
        case dict():
            return chat_result["content"]
        case str():
            return chat_result
        case _:
            raise ValueError(f"Invalid chat result type: {type(chat_result)}")
