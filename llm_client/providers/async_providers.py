"""Async support for LLM providers."""

import warnings
from collections.abc import AsyncIterator
from typing import Any

import requests

from ..exceptions import (
    APIKeyNotFoundError,
    ChatCompletionError,
    ProviderNotAvailableError,
    StreamingNotSupportedError,
)
from ..utils.file_utils import detect_file_type, prepare_files_for_provider
from .base_provider import BaseProvider

# Optional imports
try:
    from openai import AsyncOpenAI
except ImportError:
    AsyncOpenAI = None  # type: ignore

try:
    from anthropic import AsyncAnthropic
except ImportError:
    AsyncAnthropic = None  # type: ignore

try:
    from groq import APIStatusError, AsyncGroq
except ImportError:
    AsyncGroq = None  # type: ignore
    APIStatusError = None  # type: ignore


class AsyncProviderMixin:
    """Mixin for async provider functionality.

    This mixin adds async chat completion methods to providers.
    """

    async def achat_completion(self, messages: list[dict[str, str]]) -> str:
        """Execute an async chat completion request.

        Args:
            messages: List of message dictionaries.

        Returns:
            Generated text response.

        Raises:
            ChatCompletionError: If the API call fails.

        Examples:
            >>> messages = [{"role": "user", "content": "Hello"}]
            >>> response = await provider.achat_completion(messages)
        """
        try:
            return await self._achat_completion_impl(messages)
        except Exception as e:
            raise ChatCompletionError(self.__class__.__name__, e) from e

    async def _achat_completion_impl(self, messages: list[dict[str, str]]) -> str:
        """Internal implementation of async chat completion.

        Must be implemented by concrete providers.

        Args:
            messages: List of message dictionaries.

        Returns:
            Generated text response.
        """
        raise NotImplementedError("Async chat completion not implemented")

    async def achat_completion_with_tools(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        tool_choice: str | dict | None = None,
    ) -> dict:
        """Execute async chat completion with tools."""
        try:
            return await self._achat_completion_with_tools_impl(messages, tools, tool_choice)
        except NotImplementedError as err:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support tool calling"
            ) from err
        except Exception as e:
            raise ChatCompletionError(self.__class__.__name__, e) from e

    async def _achat_completion_with_tools_impl(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        tool_choice: str | dict | None = None,
    ) -> dict:
        """Internal async implementation of tool calling."""
        raise NotImplementedError("Async tool calling not implemented")

    async def achat_completion_with_files(
        self,
        messages: list[dict[str, str]],
        files: list[str] | None = None,
    ) -> str:
        """Execute async chat completion with files."""
        try:
            return await self._achat_completion_with_files_impl(messages, files)
        except NotImplementedError as err:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support file uploads"
            ) from err
        except Exception as e:
            raise ChatCompletionError(self.__class__.__name__, e) from e

    async def _achat_completion_with_files_impl(
        self,
        messages: list[dict[str, str]],
        files: list[str] | None = None,
    ) -> str:
        """Internal async implementation of file upload."""
        raise NotImplementedError("Async file upload not implemented")

    async def achat_completion_stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        """Stream response tokens asynchronously.

        Args:
            messages: List of message dictionaries.

        Yields:
            Individual tokens or chunks of response text.

        Raises:
            StreamingNotSupportedError: If streaming not supported.
            ChatCompletionError: If the streaming API call fails.

        Examples:
            >>> messages = [{"role": "user", "content": "Tell me a story"}]
            >>> async for chunk in provider.achat_completion_stream(messages):
            ...     print(chunk, end="", flush=True)
        """
        try:
            async for chunk in self._achat_completion_stream_impl(messages):
                yield chunk
        except NotImplementedError as err:
            raise StreamingNotSupportedError(
                self.__class__.__name__, "Provider does not implement async streaming"
            ) from err
        except Exception as e:
            raise ChatCompletionError(self.__class__.__name__, e) from e

    async def _achat_completion_stream_impl(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[str]:
        """Internal implementation of async streaming.

        Can be overridden by concrete providers.

        Args:
            messages: List of message dictionaries.

        Yields:
            Individual tokens or chunks.
        """
        raise NotImplementedError("Async streaming not implemented")
        # Make this a generator
        yield  # pragma: no cover


class AsyncOpenAIProvider(BaseProvider, AsyncProviderMixin):
    """Async OpenAI provider."""

    def _initialize_client(self, **kwargs: Any) -> None:
        """Initialize async OpenAI client."""
        if not self.is_available():
            raise ProviderNotAvailableError("openai", "openai")

        api_key = kwargs.get("api_key")
        if not api_key:
            raise APIKeyNotFoundError("openai", "OPENAI_API_KEY")

        self.client = AsyncOpenAI(api_key=api_key)
        self._validate_llm()

    def _chat_completion_impl(self, messages: list[dict[str, str]]) -> str:
        """Sync method raises error - use async version."""
        raise RuntimeError(
            "AsyncOpenAIProvider only supports async methods. " "Use achat_completion() instead."
        )

    async def _achat_completion_impl(self, messages: list[dict[str, str]]) -> str:
        """Execute async chat completion with OpenAI."""
        if not self.client:
            raise RuntimeError("OpenAI client not initialized")

        response = await self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        message = response.choices[0].message

        # Log thought signature if present (Gemini support)
        from .providers import logger

        extra_content = getattr(message, "extra_content", None)
        if extra_content:
            logger.debug(f"Received extra_content: {extra_content}")

        return message.content

    async def _achat_completion_with_tools_impl(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        tool_choice: str | dict | None = None,
    ) -> dict:
        """Execute async chat completion with tools using OpenAI."""
        if not self.client:
            raise RuntimeError("OpenAI client not initialized")

        kwargs = {
            "model": self.llm,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "tools": tools,
        }

        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        response = await self.client.chat.completions.create(**kwargs)

        choice = response.choices[0]
        return {
            "content": choice.message.content,
            "tool_calls": (
                [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        "extra_content": getattr(tc, "extra_content", None),
                    }
                    for tc in (choice.message.tool_calls or [])
                ]
                if choice.message.tool_calls
                else None
            ),
        }

    async def _achat_completion_with_files_impl(
        self,
        messages: list[dict[str, str]],
        files: list[str] | None = None,
    ) -> str:
        """Execute async chat completion with files using OpenAI."""
        if not self.client:
            raise RuntimeError("OpenAI client not initialized")

        enhanced_messages = messages.copy()

        if files:
            file_data = prepare_files_for_provider(files, "openai")

            if enhanced_messages and enhanced_messages[-1]["role"] == "user":
                last_msg = enhanced_messages[-1]
                if isinstance(last_msg["content"], str):
                    text_content = last_msg["content"]
                    last_msg["content"] = [{"type": "text", "text": text_content}]

                last_msg["content"].extend(file_data)
            else:
                enhanced_messages.append({"role": "user", "content": file_data})

        response = await self.client.chat.completions.create(
            model=self.llm,
            messages=enhanced_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        message = response.choices[0].message

        # Log thought signature if present (Gemini support)
        from .providers import logger

        extra_content = getattr(message, "extra_content", None)
        if extra_content:
            logger.debug(f"Received extra_content: {extra_content}")

        return message.content

    async def _achat_completion_stream_impl(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[str]:
        """Stream async chat completion with OpenAI."""
        if not self.client:
            raise RuntimeError("OpenAI client not initialized")

        stream = await self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )

        async for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content

    @staticmethod
    def get_default_model() -> str:
        """Get default OpenAI model."""
        return "gpt-4o-mini"

    @staticmethod
    def is_available() -> bool:
        """Check if AsyncOpenAI is available."""
        return AsyncOpenAI is not None

    def list_models(self) -> list[str]:
        """List available models for OpenAI (sync)."""
        if not self.client:
            return []
        api_key = self.client.api_key
        url = "https://api.openai.com/v1/models"
        headers = {"Authorization": f"Bearer {api_key}"}
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            return [m["id"] for m in response.json().get("data", [])]
        return []


class AsyncGroqProvider(BaseProvider, AsyncProviderMixin):
    """Async Groq provider."""

    def _initialize_client(self, **kwargs: Any) -> None:
        """Initialize async Groq client."""
        if not self.is_available():
            raise ProviderNotAvailableError("groq", "groq")

        api_key = kwargs.get("api_key")
        if not api_key:
            raise APIKeyNotFoundError("groq", "GROQ_API_KEY")

        self.client = AsyncGroq(api_key=api_key)
        self._validate_llm()

    def _chat_completion_impl(self, messages: list[dict[str, str]]) -> str:
        """Sync method raises error - use async version."""
        raise RuntimeError(
            "AsyncGroqProvider only supports async methods. " "Use achat_completion() instead."
        )

    async def _achat_completion_impl(self, messages: list[dict[str, str]]) -> str:
        """Execute async chat completion with Groq."""
        if not self.client:
            raise RuntimeError("Groq client not initialized")

        try:
            response = await self.client.chat.completions.create(
                model=self.llm,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except Exception as e:
            error_str = str(e)
            if ((hasattr(e, "status_code") and e.status_code == 413) or "413" in error_str) and (
                "rate_limit_exceeded" in error_str or "Rate limit exceeded" in error_str
            ):
                from .providers import GroqProvider

                # Reuse the fallback logic from the sync provider
                fallback_model = GroqProvider._find_fallback_model(None, error_str)
                if fallback_model:
                    self.llm = fallback_model
                    return await self._achat_completion_impl(messages)
            raise

        message = response.choices[0].message

        # Log thought signature if present (Gemini support)
        from .providers import logger

        extra_content = getattr(message, "extra_content", None)
        if extra_content:
            logger.debug(f"Received extra_content: {extra_content}")

        return message.content

    async def _achat_completion_with_tools_impl(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        tool_choice: str | dict | None = None,
    ) -> dict:
        """Execute async chat completion with tools using Groq."""
        if not self.client:
            raise RuntimeError("Groq client not initialized")

        kwargs = {
            "model": self.llm,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "tools": tools,
        }

        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        response = await self.client.chat.completions.create(**kwargs)

        choice = response.choices[0]
        return {
            "content": choice.message.content,
            "tool_calls": (
                [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        "extra_content": getattr(tc, "extra_content", None),
                    }
                    for tc in (choice.message.tool_calls or [])
                ]
                if choice.message.tool_calls
                else None
            ),
        }

    async def _achat_completion_with_files_impl(
        self,
        messages: list[dict[str, str]],
        files: list[str] | None = None,
    ) -> str:
        """Execute async chat completion with files using Groq."""
        if not self.client:
            raise RuntimeError("Groq client not initialized")

        if files:
            for file_path in files:
                if detect_file_type(file_path) != "image":
                    raise ValueError("Groq only supports image files for vision models")

        enhanced_messages = messages.copy()

        if files:
            file_data = prepare_files_for_provider(files, "groq")

            if enhanced_messages and enhanced_messages[-1]["role"] == "user":
                last_msg = enhanced_messages[-1]
                if isinstance(last_msg["content"], str):
                    text_content = last_msg["content"]
                    last_msg["content"] = [{"type": "text", "text": text_content}]

                last_msg["content"].extend(file_data)
            else:
                enhanced_messages.append({"role": "user", "content": file_data})

        response = await self.client.chat.completions.create(
            model=self.llm,
            messages=enhanced_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        message = response.choices[0].message

        # Log thought signature if present (Gemini support)
        from .providers import logger

        extra_content = getattr(message, "extra_content", None)
        if extra_content:
            logger.debug(f"Received extra_content: {extra_content}")

        return message.content

    async def _achat_completion_stream_impl(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[str]:
        """Stream async chat completion with Groq."""
        if not self.client:
            raise RuntimeError("Groq client not initialized")

        stream = await self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )

        async for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content

    @staticmethod
    def get_default_model() -> str:
        """Get default Groq model."""
        return "qwen/qwen3-32b"

    @staticmethod
    def is_available() -> bool:
        """Check if AsyncGroq is available."""
        return AsyncGroq is not None

    def list_models(self) -> list[str]:
        """List available models for Groq (sync)."""
        if not self.client:
            return []
        api_key = self.client.api_key
        url = "https://api.groq.com/openai/v1/models"
        headers = {"Authorization": f"Bearer {api_key}"}
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            return [m["id"] for m in response.json().get("data", [])]
        return []


class AsyncGeminiProvider(BaseProvider, AsyncProviderMixin):
    """Async Gemini provider via OpenAI compatibility."""

    def _initialize_client(self, **kwargs: Any) -> None:
        """Initialize async Gemini client."""
        if not self.is_available():
            raise ProviderNotAvailableError("gemini", "openai")

        api_key = kwargs.get("api_key")
        if not api_key:
            raise APIKeyNotFoundError("gemini", "GEMINI_API_KEY")

        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        self._validate_llm()

    def _chat_completion_impl(self, messages: list[dict[str, str]]) -> str:
        """Sync method raises error - use async version."""
        raise RuntimeError(
            "AsyncGeminiProvider only supports async methods. " "Use achat_completion() instead."
        )

    async def _achat_completion_impl(self, messages: list[dict[str, str]]) -> str:
        """Execute async chat completion with Gemini."""
        if not self.client:
            raise RuntimeError("Gemini client not initialized")

        response = await self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        message = response.choices[0].message

        # Log thought signature if present (Gemini support)
        from .providers import logger

        extra_content = getattr(message, "extra_content", None)
        if extra_content:
            logger.debug(f"Received extra_content: {extra_content}")

        return message.content

    async def _achat_completion_with_tools_impl(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        tool_choice: str | dict | None = None,
    ) -> dict:
        """Execute async chat completion with tools using Gemini."""
        if not self.client:
            raise RuntimeError("Gemini client not initialized")

        kwargs = {
            "model": self.llm,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "tools": tools,
        }

        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        response = await self.client.chat.completions.create(**kwargs)

        choice = response.choices[0]
        return {
            "content": choice.message.content,
            "tool_calls": (
                [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        "extra_content": getattr(tc, "extra_content", None),
                    }
                    for tc in (choice.message.tool_calls or [])
                ]
                if choice.message.tool_calls
                else None
            ),
        }

    async def _achat_completion_with_files_impl(
        self,
        messages: list[dict[str, str]],
        files: list[str] | None = None,
    ) -> str:
        """Execute async chat completion with files using Gemini."""
        if not self.client:
            raise RuntimeError("Gemini client not initialized")

        enhanced_messages = messages.copy()

        if files:
            file_data = prepare_files_for_provider(files, "gemini")

            if enhanced_messages and enhanced_messages[-1]["role"] == "user":
                last_msg = enhanced_messages[-1]
                if isinstance(last_msg["content"], str):
                    text_content = last_msg["content"]
                    last_msg["content"] = [{"type": "text", "text": text_content}]

                last_msg["content"].extend(file_data)
            else:
                enhanced_messages.append({"role": "user", "content": file_data})

        response = await self.client.chat.completions.create(
            model=self.llm,
            messages=enhanced_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        message = response.choices[0].message

        # Log thought signature if present (Gemini support)
        from .providers import logger

        extra_content = getattr(message, "extra_content", None)
        if extra_content:
            logger.debug(f"Received extra_content: {extra_content}")

        return message.content

    async def _achat_completion_stream_impl(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[str]:
        """Stream async chat completion with Gemini."""
        if not self.client:
            raise RuntimeError("Gemini client not initialized")

        stream = await self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )

        async for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content

    @staticmethod
    def get_default_model() -> str:
        """Get default Gemini model."""
        return "gemini-3.1-flash-lite"

    @staticmethod
    def is_available() -> bool:
        """Check if AsyncOpenAI (for Gemini) is available."""
        return AsyncOpenAI is not None

    def list_models(self) -> list[str]:
        """List available models for Gemini (sync)."""
        if not self.client:
            return []
        api_key = self.client.api_key
        url = "https://generativelanguage.googleapis.com/v1beta/openai/models"
        headers = {"Authorization": f"Bearer {api_key}"}
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            return [m["id"] for m in response.json().get("data", [])]
        return []


class AsyncAnthropicProvider(BaseProvider, AsyncProviderMixin):
    """Async Anthropic provider."""

    def _initialize_client(self, **kwargs: Any) -> None:
        """Initialize async Anthropic client."""
        if not self.is_available():
            raise ProviderNotAvailableError("anthropic", "anthropic")

        api_key = kwargs.get("api_key")
        if not api_key:
            raise APIKeyNotFoundError("anthropic", "ANTHROPIC_API_KEY")

        self.client = AsyncAnthropic(api_key=api_key)
        self._validate_llm()

    def _chat_completion_impl(self, messages: list[dict[str, str]]) -> str:
        """Sync method raises error - use async version."""
        raise RuntimeError(
            "AsyncAnthropicProvider only supports async methods. " "Use achat_completion() instead."
        )

    async def _achat_completion_impl(self, messages: list[dict[str, str]]) -> str:
        """Execute async chat completion with Anthropic."""
        if not self.client:
            raise RuntimeError("Anthropic client not initialized")

        from .providers import AnthropicProvider

        temp_provider = AnthropicProvider.__new__(AnthropicProvider)
        system_prompt, anthropic_messages = temp_provider._convert_messages_for_anthropic(messages)

        kwargs: dict[str, Any] = {
            "model": self.llm,
            "messages": anthropic_messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = await self.client.messages.create(**kwargs)

        text_parts = [b.text for b in response.content if getattr(b, "type", None) == "text"]
        return "".join(text_parts)

    async def _achat_completion_with_tools_impl(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        tool_choice: str | dict | None = None,
    ) -> dict:
        """Execute async chat completion with tools using Anthropic."""
        if not self.client:
            raise RuntimeError("Anthropic client not initialized")

        from .providers import AnthropicProvider

        temp_provider = AnthropicProvider.__new__(AnthropicProvider)
        system_prompt, anthropic_messages = temp_provider._convert_messages_for_anthropic(messages)
        anthropic_tools = temp_provider._convert_tools_for_anthropic(tools)

        kwargs: dict[str, Any] = {
            "model": self.llm,
            "messages": anthropic_messages,
            "tools": anthropic_tools,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        if tool_choice is not None:
            if isinstance(tool_choice, str):
                if tool_choice == "auto":
                    kwargs["tool_choice"] = {"type": "auto"}
                elif tool_choice == "any":
                    kwargs["tool_choice"] = {"type": "any"}
            elif isinstance(tool_choice, dict):
                kwargs["tool_choice"] = tool_choice

        response = await self.client.messages.create(**kwargs)

        content_str = None
        text_parts = [b.text for b in response.content if getattr(b, "type", None) == "text"]
        if text_parts:
            content_str = "".join(text_parts)

        tool_calls = []
        for block in response.content:
            if getattr(block, "type", None) == "tool_use":
                import json

                tool_calls.append(
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": (
                                json.dumps(block.input)
                                if isinstance(block.input, dict)
                                else str(block.input)
                            ),
                        },
                    }
                )

        return {
            "content": content_str,
            "tool_calls": tool_calls if tool_calls else None,
        }

    async def _achat_completion_with_files_impl(
        self,
        messages: list[dict[str, str]],
        files: list[str] | None = None,
    ) -> str:
        """Execute async chat completion with files using Anthropic."""
        if not self.client:
            raise RuntimeError("Anthropic client not initialized")

        from .providers import AnthropicProvider

        enhanced_messages = [msg.copy() for msg in messages]

        if files:
            file_blocks = prepare_files_for_provider(files, "anthropic")

            if enhanced_messages and enhanced_messages[-1]["role"] == "user":
                last_msg = enhanced_messages[-1]
                content = last_msg.get("content", "")
                blocks = []
                if isinstance(content, str):
                    if content:
                        blocks.append({"type": "text", "text": content})
                elif isinstance(content, list):
                    blocks.extend(content)
                blocks.extend(file_blocks)
                last_msg["content"] = blocks
            else:
                enhanced_messages.append({"role": "user", "content": file_blocks})

        temp_provider = AnthropicProvider.__new__(AnthropicProvider)
        system_prompt, anthropic_messages = temp_provider._convert_messages_for_anthropic(
            enhanced_messages
        )

        kwargs: dict[str, Any] = {
            "model": self.llm,
            "messages": anthropic_messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = await self.client.messages.create(**kwargs)

        text_parts = [b.text for b in response.content if getattr(b, "type", None) == "text"]
        return "".join(text_parts)

    async def _achat_completion_stream_impl(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[str]:
        """Stream async chat completion with Anthropic."""
        if not self.client:
            raise RuntimeError("Anthropic client not initialized")

        from .providers import AnthropicProvider

        temp_provider = AnthropicProvider.__new__(AnthropicProvider)
        system_prompt, anthropic_messages = temp_provider._convert_messages_for_anthropic(messages)

        kwargs: dict[str, Any] = {
            "model": self.llm,
            "messages": anthropic_messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        async with self.client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text

    @staticmethod
    def get_default_model() -> str:
        """Get default Anthropic model."""
        return "claude-3-5-sonnet-20241022"

    @staticmethod
    def is_available() -> bool:
        """Check if AsyncAnthropic is available."""
        return AsyncAnthropic is not None

    def list_models(self) -> list[str]:
        """List available models for Anthropic (sync fallback)."""
        if not self.client:
            return []
        try:
            api_key = self.client.api_key
            url = "https://api.anthropic.com/v1/models"
            headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
            response = requests.get(url, headers=headers)
            if response.status_code == 200:
                return [m["id"] for m in response.json().get("data", [])]
        except Exception:
            pass
        return [
            "claude-3-7-sonnet-20250219",
            "claude-3-5-sonnet-20241022",
            "claude-3-5-haiku-20241022",
            "claude-3-opus-20240229",
        ]


class AsyncKIConnectProvider(BaseProvider, AsyncProviderMixin):
    """Async KI Connect provider via OpenAI compatibility mode."""

    @staticmethod
    def _uses_max_completion_tokens(model: str | None) -> bool:
        """Return whether a KI Connect model expects max_completion_tokens."""
        if not model:
            return False
        normalized = model.lower()
        return normalized.startswith(("openai-gpt5", "openai-gpt-5", "openai-o"))

    def _completion_token_kwargs(self) -> dict[str, int]:
        """Build the provider-specific completion length argument."""
        key = (
            "max_completion_tokens"
            if self._uses_max_completion_tokens(self.llm)
            else "max_tokens"
        )
        return {key: self.max_tokens}

    def _normalize_temperature(self) -> None:
        """Normalize unsupported temperature values for constrained KI Connect models."""
        if self._uses_max_completion_tokens(self.llm) and self.temperature != 1:
            warnings.warn(
                f"KI Connect model '{self.llm}' only supports temperature=1. "
                f"Received temperature={self.temperature}; using temperature=1 instead.",
                UserWarning,
                stacklevel=3,
            )
            self.temperature = 1

    def _select_fallback_model(self, available_models: list[str]) -> str:
        """Select an OpenAI fallback model when the requested model is unavailable.

        Args:
            available_models: Non-empty list of model IDs returned by the API.

        Returns:
            Selected fallback model ID.
        """
        from .providers import KIConnectProvider

        return KIConnectProvider._select_openai_fallback_model(available_models)

    def _initialize_client(self, **kwargs: Any) -> None:
        """Initialize async KI Connect client using OpenAI compatibility."""
        if not self.is_available():
            raise ProviderNotAvailableError("kiconnect", "openai")

        api_key = kwargs.get("api_key")
        if not api_key:
            raise APIKeyNotFoundError("kiconnect", "KICONNECT_API_KEY")

        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url="https://chat.kiconnect.nrw/api/v1",
        )
        self._validate_llm()
        self._normalize_temperature()

    def _chat_completion_impl(self, messages: list[dict[str, str]]) -> str:
        """Sync method raises error - use async version."""
        raise RuntimeError(
            "AsyncKIConnectProvider only supports async methods. " "Use achat_completion() instead."
        )

    async def _achat_completion_impl(self, messages: list[dict[str, str]]) -> str:
        """Execute async chat completion with KI Connect."""
        if not self.client:
            raise RuntimeError("KI Connect client not initialized")

        response = await self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            **self._completion_token_kwargs(),
        )
        message = response.choices[0].message

        # Log thought signature if present (Gemini support)
        from .providers import logger

        extra_content = getattr(message, "extra_content", None)
        if extra_content:
            logger.debug(f"Received extra_content: {extra_content}")

        return message.content

    async def _achat_completion_stream_impl(
        self, messages: list[dict[str, str]]
    ) -> AsyncIterator[str]:
        """Stream async chat completion with KI Connect."""
        if not self.client:
            raise RuntimeError("KI Connect client not initialized")

        stream = await self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            stream=True,
            **self._completion_token_kwargs(),
        )

        async for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content

    @staticmethod
    def get_default_model() -> str:
        """Get default KI Connect model."""
        return "openai-gpt-5.6-sol"

    @staticmethod
    def is_available() -> bool:
        """Check if AsyncOpenAI (required for KI Connect) is available."""
        return AsyncOpenAI is not None

    def list_models(self) -> list[str]:
        """List available models for KI Connect (sync)."""
        if not self.client:
            return []
        try:
            api_key = self.client.api_key
            url = "https://chat.kiconnect.nrw/api/v1/models"
            headers = {"Authorization": f"Bearer {api_key}"}
            response = requests.get(url, headers=headers)
            if response.status_code == 200:
                return [m["id"] for m in response.json().get("data", [])]
        except Exception as e:
            from .providers import logger

            logger.debug(f"Error listing models for KI Connect: {e}")
        return []
