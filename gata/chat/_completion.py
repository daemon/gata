import asyncio
from collections import namedtuple, deque
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Coroutine, Literal, Protocol, Self
from threading import Lock
import copy
import time

from azure.identity import (
    AzureCliCredential,
    DefaultAzureCredential,
    ManagedIdentityCredential,
    get_bearer_token_provider,
)
from litellm import completion as ll_completion, acompletion as ll_acompletion
from litellm.chat_completions.dispatch import ChatResult


class CompletionInitializer:
    def __init__(self, **kwargs: Any) -> None:
        if "messages" in kwargs:
            raise ValueError("messages cannot be provided to the default init completion strategy")
            
        self.kwargs = kwargs
    
    def create_completion(self) -> Callable[..., ChatResult]:
        """
        This should return a partial of litellm.completion with the constructor arguments applied, with only the
        messages argument being strictly required. For example, if the constructor arguments are:
        {
            "model": "gpt-4o",
            "temperature": 0.5,
        },
        then the returned partial is partial(litellm.completion, model="gpt-4o", temperature=0.5)
        """
        return partial(ll_completion, **self.kwargs)
    
    async def create_async_completion(self) -> Callable[..., Coroutine[object, object, ChatResult]]:
        return partial(ll_acompletion, **self.kwargs)

    def __getstate__(self) -> dict[str, Any]:
        """This should be overridden by subclasses for custom serialization behavior."""
        return super().__getstate__()
    
    def __setstate__(self, state: dict[str, Any]) -> None:
        """This should be overridden by subclasses for custom deserialization behavior."""
        super().__setstate__(state)


type AzureBaseTokenCredential = AzureCliCredential | DefaultAzureCredential | ManagedIdentityCredential


def _get_credential_and_token_provider(
    credential_type: Literal["system_managed_identity", "user_managed_identity", "default", "cli"],
    scope: str = "https://cognitiveservices.azure.com/.default",
    client_id: str | None = None,
) -> tuple[AzureBaseTokenCredential, Callable[[], str]]:
    match credential_type:
        case "default":
            credential = DefaultAzureCredential()
        case "system_managed_identity":
            credential = ManagedIdentityCredential()
        case "user_managed_identity":
            credential = ManagedIdentityCredential(client_id=client_id)
        case "cli":
            credential = AzureCliCredential()
        case _:
            raise ValueError(f"invalid credential type: {credential_type}")
    
    return credential, get_bearer_token_provider(credential, scope)


TTLCacheKey = namedtuple("TTLCacheKey", ["credential_type", "scope", "client_id"])


@dataclass
class TTLCredentialCache:
    ttl: int
    credential_type: Literal["system_managed_identity", "user_managed_identity", "default", "cli"]
    scope: str
    client_id: str | None
    lock: Lock = field(default_factory=Lock)
    last_refresh_timestamp: float = -float("inf")
    _token_provider: Callable[[], str] | None = None

    def get_token_provider(self) -> Callable[[], str]:
        with self.lock:
            if time.monotonic() - self.last_refresh_timestamp > self.ttl:
                self._token_provider = _get_credential_and_token_provider(self.credential_type, self.scope, self.client_id)[1]
                self.last_refresh_timestamp = time.monotonic()
    
        return self._token_provider

    def update_min_ttl(self, ttl: int) -> None:
        with self.lock:
            self.ttl = min(self.ttl, ttl)


_TTL_CREDENTIAL_CACHE_LOCK: Lock = Lock()
_TTL_CREDENTIAL_CACHE_MAP: dict[TTLCacheKey, TTLCredentialCache] = {}


class AzureTokenCompletionInitializer(CompletionInitializer):
    def __init__(
        self,
        credential_type: Literal["system_managed_identity", "user_managed_identity", "default", "cli"] = "system_managed_identity",
        scope: str = "https://cognitiveservices.azure.com/.default",
        client_id: str | None = None,
        refresh_ttl_seconds: int = 3600,
        **kwargs: Any,
    ) -> None:
        if "messages" in kwargs:
            raise ValueError("messages cannot be provided to the Azure token completion initializer")
        
        if "azure_ad_token_provider" in kwargs:
            raise ValueError("azure_ad_token_provider cannot be provided to the Azure token completion initializer")

        self.kwargs = kwargs
        self.credential_type = credential_type
        self.scope = scope
        self.client_id = client_id      
        self.refresh_ttl_seconds = refresh_ttl_seconds
        self._credential_cache = self._init_ttl_cache()
    
    def _init_ttl_cache(self) -> TTLCredentialCache:
        with _TTL_CREDENTIAL_CACHE_LOCK:
            cache_key = TTLCacheKey(self.credential_type, self.scope, self.client_id)
            cache = _TTL_CREDENTIAL_CACHE_MAP.setdefault(cache_key, TTLCredentialCache(
                ttl=self.refresh_ttl_seconds,
                credential_type=self.credential_type,
                scope=self.scope,
                client_id=self.client_id,
            ))
            cache.update_min_ttl(self.refresh_ttl_seconds)
        
        return cache

    def __getstate__(self) -> dict[str, Any]:
        return {
            "credential_type": self.credential_type,
            "scope": self.scope,
            "client_id": self.client_id,
            "kwargs": self.kwargs,
            "refresh_ttl_seconds": self.refresh_ttl_seconds,
        }
    
    def __setstate__(self, state: dict[str, Any]) -> None:
        self.credential_type = state["credential_type"]
        self.scope = state["scope"]
        self.client_id = state["client_id"]
        self.kwargs = state["kwargs"]
        self.refresh_ttl_seconds = state["refresh_ttl_seconds"]
        self._credential_cache = self._init_ttl_cache()
    
    def create_completion(self) -> Callable[..., ChatResult | Coroutine[object, object, ChatResult]]:
        return partial(
            ll_completion,
            azure_ad_token_provider=self._credential_cache.get_token_provider(),
            **self.kwargs
        )

    async def create_async_completion(self) -> Callable[..., Coroutine[object, object, ChatResult]]:
        return partial(
            ll_acompletion,
            azure_ad_token_provider=self._credential_cache.get_token_provider(),
            **self.kwargs
        )


def azure_initializer(
    *,
    credential_type: Literal["system_managed_identity", "user_managed_identity", "default", "cli"] = "system_managed_identity",
    scope: str = "https://cognitiveservices.azure.com/.default",
    client_id: str | None = None,
    refresh_ttl_seconds: int = 3600,
    **kwargs: Any,
) -> CompletionInitializer:
    return AzureTokenCompletionInitializer(
        credential_type=credential_type,
        scope=scope,
        client_id=client_id,
        refresh_ttl_seconds=refresh_ttl_seconds,
        **kwargs,
    )


class RateLimiter:
    def __init__(
        self,
        *,
        max_requests: int,
        max_tokens: int,
        time_window_seconds: int = 60,
        token_safety_margin: int = 5000,
    ) -> None:
        self.lock = Lock()
        self.token_safety_margin = token_safety_margin
        self.max_requests = max_requests
        self.max_tokens = max_tokens
        self.time_window_seconds = time_window_seconds
        self.request_history: deque[int] = deque(
            [0] * time_window_seconds, maxlen=time_window_seconds
        )
        self.token_history: deque[int] = deque(
            [0] * time_window_seconds, maxlen=time_window_seconds
        )
        self._current_second = int(time.monotonic())
    
    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        obj = type(self).__new__(type(self))
        memo[id(self)] = obj

        obj.lock = Lock()
        memo[id(self.lock)] = obj.lock

        with self.lock:
            for key, value in vars(self).items():
                if key != "lock":
                    setattr(obj, key, copy.deepcopy(value, memo))

        return obj

    def _sync_window(self) -> None:
        now = int(time.monotonic())
        elapsed = now - self._current_second

        if elapsed <= 0:
            return

        for _ in range(min(elapsed, self.time_window_seconds)):
            self.request_history.append(0)
            self.token_history.append(0)

        self._current_second = now

    def _seconds_until_sum_at_most(self, history: deque[int], limit: int) -> float:
        total = sum(history)

        if total <= limit:
            return 0.0

        need_to_free = total - limit
        freed = 0
        elapsed_in_second = time.monotonic() - self._current_second

        for i, count in enumerate(history):
            freed += count

            if freed >= need_to_free:
                return max(0.0, i + 1 - elapsed_in_second)

        return float(self.time_window_seconds)

    def queue_new_request(self) -> float:
        """
        Inserts the request in the request_history (+=1) and returns the wait time in seconds before the request should be made.
        """
        with self.lock:
            self._sync_window()
            self.request_history[-1] += 1
            request_wait = self._seconds_until_sum_at_most(
                self.request_history, self.max_requests
            )
            token_limit = self.max_tokens - self.token_safety_margin
            token_wait = self._seconds_until_sum_at_most(
                self.token_history, max(token_limit - 1, 0)
            )
            
            return max(request_wait, token_wait)

    def log_request_tokens(self, request_tokens: int) -> None:
        with self.lock:
            self._sync_window()
            self.token_history[-1] += request_tokens

    def is_rate_limited(self) -> bool:
        with self.lock:
            self._sync_window()
            
            if sum(self.request_history) >= self.max_requests:
                return True
            
            if sum(self.token_history) + self.token_safety_margin >= self.max_tokens:
                return True
            
            return False


class Completion(Protocol):
    def completion(self, messages: list[dict[str, Any]]) -> ChatResult: ...
    
    async def acompletion(self, messages: list[dict[str, Any]]) -> ChatResult: ...


class RateLimiterDecorator:
    def __init__(self, completion: Completion, rate_limiter: RateLimiter) -> None:
        self._completion = completion
        self.rate_limiter = rate_limiter
    
    def completion(self, messages: list[dict[str, Any]]) -> ChatResult:
        wait_time = self.rate_limiter.queue_new_request()

        if wait_time:
            time.sleep(wait_time)
        
        chat_result = self._completion.completion(messages)

        if chat_result.usage is not None:
            self.rate_limiter.log_request_tokens(chat_result.usage.total_tokens)

        return chat_result
    
    async def acompletion(self, messages: list[dict[str, Any]]) -> ChatResult:
        wait_time = self.rate_limiter.queue_new_request()

        if wait_time:
            await asyncio.sleep(wait_time)
        
        chat_result = await self._completion.acompletion(messages)

        if chat_result.usage is not None:
            self.rate_limiter.log_request_tokens(chat_result.usage.total_tokens)

        return chat_result


class RetryDecorator:
    def __init__(self, completion: Completion, max_retries: int = 3, backoff_factor: float = 2.0) -> None:
        self._completion = completion
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
    
    def completion(self, messages: list[dict[str, Any]]) -> ChatResult:
        delay = 1.0
        last_exception: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                return self._completion.completion(messages)
            except Exception as e:
                last_exception = e
                if attempt >= self.max_retries:
                    raise
                time.sleep(delay)
                delay *= self.backoff_factor

        assert last_exception is not None
        raise last_exception
    
    async def acompletion(self, messages: list[dict[str, Any]]) -> ChatResult:
        delay = 1.0
        last_exception: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                return await self._completion.acompletion(messages)
            except Exception as e:
                last_exception = e
                if attempt >= self.max_retries:
                    raise
                await asyncio.sleep(delay)
                delay *= self.backoff_factor

        assert last_exception is not None
        raise last_exception


def rate_limit(
    completion: Completion,
    *,
    max_requests: int,
    max_tokens: int,
    time_window_seconds: int = 60,
    token_safety_margin: int = 5000,
) -> Completion:
    rate_limiter = RateLimiter(
        max_requests=max_requests,
        max_tokens=max_tokens,
        time_window_seconds=time_window_seconds,
        token_safety_margin=token_safety_margin,
    )
    return RateLimiterDecorator(completion, rate_limiter)


def retry(completion: Completion, *, max_retries: int = 3, backoff_factor: float = 2.0) -> Completion:
    return RetryDecorator(completion, max_retries, backoff_factor)


class CompletionImpl:
    def __init__(self, *, initializer: CompletionInitializer | dict[str, Any] | None = None) -> None:
        if not isinstance(initializer, dict):
            self.initializer = initializer or CompletionInitializer()
        else:
            self.initializer = CompletionInitializer(**initializer)
    
    def completion(self, messages: list[dict[str, Any]]) -> ChatResult:
        return self.initializer.create_completion()(messages=messages)

    async def acompletion(self, messages: list[dict[str, Any]]) -> ChatResult:
        return await self.initializer.create_async_completion()(messages=messages)


def completion(initializer: CompletionInitializer | dict[str, Any] | None = None) -> Completion:
    return CompletionImpl(initializer=initializer)
