"""Concrete implementations of LLM providers with streaming support."""

import re
import warnings
from collections.abc import Iterator
from typing import Any

from ..exceptions import APIKeyNotFoundError, ProviderNotAvailableError
from ..utils.logging_config import get_logger
from .base_provider import BaseProvider

logger = get_logger(__name__)

# Optional imports
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None  # type: ignore

try:
    from groq import APIStatusError, Groq
except ImportError:
    Groq = None  # type: ignore
    APIStatusError = None  # type: ignore

try:
    from ollama import Client

    OLLAMA_AVAILABLE = True
except ImportError:
    Client = None  # type: ignore
    OLLAMA_AVAILABLE = False


class OpenAIProvider(BaseProvider):
    """Provider for OpenAI API with streaming support."""

    def _initialize_client(self, **kwargs: Any) -> None:
        """Initialize OpenAI client.

        Args:
            **kwargs: Must contain 'api_key' for OpenAI authentication.

        Raises:
            ProviderNotAvailableError: If OpenAI package is not installed.
            APIKeyNotFoundError: If API key is missing.
        """
        logger.debug("Initializing OpenAI provider")

        if not self.is_available():
            logger.error("OpenAI package not available")
            raise ProviderNotAvailableError("openai", "openai")

        api_key = kwargs.get("api_key")
        if not api_key:
            logger.error("OpenAI API key not found")
            raise APIKeyNotFoundError("openai", "OPENAI_API_KEY")

        self.client = OpenAI(api_key=api_key)
        logger.info(f"OpenAI client initialized with model {self.llm}")
        self._validate_llm()

    def _chat_completion_impl(self, messages: list[dict[str, str]]) -> str | None:
        """Execute chat completion with OpenAI.

        Args:
            messages: List of message dictionaries.

        Returns:
            Generated text response.

        Raises:
            RuntimeError: If client is not initialized.
        """
        if not self.client:
            logger.error("OpenAI client not initialized")
            raise RuntimeError("OpenAI client not initialized")

        logger.debug(f"Calling OpenAI API: model={self.llm}, messages={len(messages)}")

        response = self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        message = response.choices[0].message
        content = message.content

        # Log thought signature if present (Gemini support)
        extra_content = getattr(message, "extra_content", None)
        if extra_content:
            logger.debug(f"Received extra_content: {extra_content}")

        if content is None:
            logger.debug("OpenAI response content is None")
            return None

        logger.debug(f"OpenAI response received: {len(content)} characters")
        return content

    def _chat_completion_with_files_impl(
        self,
        messages: list[dict[str, str]],
        files: list[str] | None = None,
    ) -> str:
        """Execute chat completion with files using OpenAI.

        Args:
            messages: List of message dictionaries.
            files: List of file paths to upload.

        Returns:
            Generated text response.

        Raises:
            RuntimeError: If client is not initialized.
        """
        if not self.client:
            raise RuntimeError("OpenAI client not initialized")

        from ..utils.file_utils import prepare_files_for_provider

        logger.debug(f"Calling OpenAI API with {len(files or [])} files")

        # Prepare messages with files
        enhanced_messages = messages.copy()

        if files:
            # Prepare file data
            file_data = prepare_files_for_provider(files, "openai")

            # Add files to the last user message or create new message
            if enhanced_messages and enhanced_messages[-1]["role"] == "user":
                # Convert content to list format if it's a string
                last_msg = enhanced_messages[-1]
                if isinstance(last_msg["content"], str):
                    text_content = last_msg["content"]
                    last_msg["content"] = [{"type": "text", "text": text_content}]

                # Add files
                last_msg["content"].extend(file_data)
            else:
                # Create new user message with files
                enhanced_messages.append({"role": "user", "content": file_data})

        response = self.client.chat.completions.create(
            model=self.llm,
            messages=enhanced_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        content = response.choices[0].message.content
        if content:
            logger.debug(f"OpenAI response with files: {len(content)} characters")
        return content

    def _chat_completion_stream_impl(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Stream chat completion with OpenAI.

        Args:
            messages: List of message dictionaries.

        Yields:
            Response text chunks as they arrive.

        Raises:
            RuntimeError: If client is not initialized.
        """
        if not self.client:
            logger.error("OpenAI client not initialized")
            raise RuntimeError("OpenAI client not initialized")

        logger.debug(f"Starting OpenAI streaming: model={self.llm}")

        stream = self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )

        chunk_count = 0
        for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                chunk_count += 1
                yield chunk.choices[0].delta.content

        logger.debug(f"OpenAI streaming completed: {chunk_count} chunks")

    def _chat_completion_with_tools_impl(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        tool_choice: str | dict | None = None,
    ) -> dict:
        """Execute chat completion with tools."""
        if not self.client:
            raise RuntimeError("OpenAI client not initialized")

        logger.debug(f"Calling OpenAI with {len(tools)} tools")

        kwargs = {
            "model": self.llm,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "tools": tools,
        }

        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]

        result = {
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

        if result["tool_calls"]:
            logger.debug(f"Tools called: {[tc['function']['name'] for tc in result['tool_calls']]}")

        return result

    @staticmethod
    def get_default_model() -> str:
        """Get default OpenAI model.

        Returns:
            Default model name.
        """
        return "gpt-4o-mini"

    @staticmethod
    def is_available() -> bool:
        """Check if OpenAI package is available.

        Returns:
            True if openai package is installed.
        """
        available = OpenAI is not None
        if not available:
            logger.debug("OpenAI package not available")
        return available

    def list_models(self) -> list[str]:
        """List available models for OpenAI."""
        if not self.client:
            return []
        models = self.client.models.list()
        return [m.id for m in models.data]


class GroqProvider(BaseProvider):
    """Provider for Groq API with streaming support."""

    def _initialize_client(self, **kwargs: Any) -> None:
        """Initialize Groq client.

        Args:
            **kwargs: Must contain 'api_key' for Groq authentication.

        Raises:
            ProviderNotAvailableError: If Groq package is not installed.
            APIKeyNotFoundError: If API key is missing.
        """
        logger.debug("Initializing Groq provider")

        if not self.is_available():
            logger.error("Groq package not available")
            raise ProviderNotAvailableError("groq", "groq")

        api_key = kwargs.get("api_key")
        if not api_key:
            logger.error("Groq API key not found")
            raise APIKeyNotFoundError("groq", "GROQ_API_KEY")

        self.client = Groq(api_key=api_key)
        logger.info(f"Groq client initialized with model {self.llm}")
        self._validate_llm()

    def _chat_completion_impl(self, messages: list[dict[str, str]]) -> str | None:
        """Execute chat completion with Groq.

        Args:
            messages: List of message dictionaries.

        Returns:
            Generated text response.

        Raises:
            RuntimeError: If client is not initialized.
        """
        if not self.client:
            logger.error("Groq client not initialized")
            raise RuntimeError("Groq client not initialized")

        logger.debug(f"Calling Groq API: model={self.llm}, messages={len(messages)}")

        try:
            response = self.client.chat.completions.create(
                model=self.llm,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except Exception as e:
            error_str = str(e)
            logger.debug(f"Groq API error caught: {error_str}")
            if ((hasattr(e, "status_code") and e.status_code == 413) or "413" in error_str) and (
                "rate_limit_exceeded" in error_str or "Rate limit exceeded" in error_str
            ):
                logger.warning(
                    f"Groq TPM limit exceeded for model {self.llm}. Attempting fallback."
                )
                fallback_model = self._find_fallback_model(error_str)
                if fallback_model:
                    logger.info(f"Retrying with fallback model: {fallback_model}")
                    self.llm = fallback_model
                    return self._chat_completion_impl(messages)
            raise

        message = response.choices[0].message
        content = message.content

        # Log thought signature if present (Gemini support)
        extra_content = getattr(message, "extra_content", None)
        if extra_content:
            logger.debug(f"Received extra_content: {extra_content}")

        if content is None:
            logger.debug("Groq response content is None")
            return None

        logger.debug(f"Groq response received: {len(content)} characters")
        return content

    def _find_fallback_model(self, error_message: str) -> str | None:
        """Find a model with higher TPM limit from the saved rate limits.

        Args:
            error_message: The API error message containing requested tokens.

        Returns:
            Name of a suitable fallback model or None.
        """
        import re
        from pathlib import Path

        # Extract requested tokens from message e.g. "Requested 21142"
        match = re.search(r"Requested (\d+)", error_message)
        if not match:
            logger.debug("Could not parse requested tokens from error message")
            return None

        requested_tokens = int(match.group(1))
        logger.debug(f"Parsed requested tokens: {requested_tokens}")

        # Load rate limits from Markdown file
        limits_file = Path(__file__).parent / "groq_rate_limits.md"
        if not limits_file.exists():
            logger.warning(f"Rate limits file not found at {limits_file}")
            return None

        try:
            with open(limits_file) as f:
                lines = f.readlines()

            # Skip header lines
            data_lines = [
                line
                for line in lines
                if "|" in line and "---" not in line and "MODEL ID" not in line
            ]

            best_model = None
            highest_tpm = 0

            for line in data_lines:
                parts = [p.strip() for p in line.split("|") if p.strip()]
                if len(parts) >= 4:
                    model_id = parts[0]
                    # Skip "groq/compound" models as requested (they are specialized)
                    if "groq/compound" in model_id:
                        continue

                    tpm_str = parts[3]

                    # Convert TPM string (e.g. "30K", "1.2K", "6000") to integer
                    tpm = 0
                    if tpm_str != "-":
                        if "K" in tpm_str:
                            tpm = int(float(tpm_str.replace("K", "")) * 1000)
                        else:
                            tpm = int(tpm_str.replace(",", ""))

                    if tpm > requested_tokens and (best_model is None or tpm > highest_tpm):
                        # We found a model that can handle the request.
                        # Prefer models with higher TPM.
                        highest_tpm = tpm
                        best_model = model_id

            return best_model
        except Exception as e:
            logger.error(f"Error parsing rate limits file: {e}")
            return None

    def _chat_completion_with_tools_impl(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        tool_choice: str | dict | None = None,
    ) -> dict:
        """Execute chat completion with tools."""
        if not self.client:
            raise RuntimeError("Groq client not initialized")

        logger.debug(f"Calling Groq with {len(tools)} tools")

        kwargs = {
            "model": self.llm,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "tools": tools,
        }

        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        response = self.client.chat.completions.create(**kwargs)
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

    def _chat_completion_with_files_impl(
        self,
        messages: list[dict[str, str]],
        files: list[str] | None = None,
    ) -> str:
        """Execute chat completion with files using Groq.

        Note: Groq has limited vision support. Only certain models support images.

        Args:
            messages: List of message dictionaries.
            files: List of file paths (images only).

        Returns:
            Generated text response.

        Raises:
            RuntimeError: If client is not initialized.
            ValueError: If non-image files are provided.
        """
        if not self.client:
            raise RuntimeError("Groq client not initialized")

        from ..utils.file_utils import detect_file_type, prepare_files_for_provider

        logger.debug(f"Calling Groq API with {len(files or [])} files")

        # Validate files (Groq only supports images for vision models)
        if files:
            for file_path in files:
                if detect_file_type(file_path) != "image":
                    raise ValueError("Groq only supports image files for vision models")

        # Prepare messages with files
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

        response = self.client.chat.completions.create(
            model=self.llm,
            messages=enhanced_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        content = response.choices[0].message.content
        if content:
            logger.debug(f"Groq response with files: {len(content)} characters")
        return content

    def _chat_completion_stream_impl(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Stream chat completion with Groq.

        Args:
            messages: List of message dictionaries.

        Yields:
            Response text chunks as they arrive.

        Raises:
            RuntimeError: If client is not initialized.
        """
        if not self.client:
            raise RuntimeError("Groq client not initialized")

        logger.debug(f"Starting Groq streaming: model={self.llm}")

        stream = self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )

        for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content

    @staticmethod
    def get_default_model() -> str:
        """Get default Groq model.

        Returns:
            Default model name.
        """
        return "qwen/qwen3-32b"

    @staticmethod
    def is_available() -> bool:
        """Check if Groq package is available.

        Returns:
            True if groq package is installed.
        """
        available = Groq is not None
        if not available:
            logger.debug("Groq package not available")
        return available

    def list_models(self) -> list[str]:
        """List available models for Groq."""
        if not self.client:
            return []
        models = self.client.models.list()
        return [m.id for m in models.data]


class GeminiProvider(BaseProvider):
    """Provider for Google Gemini API via OpenAI compatibility mode."""

    def _initialize_client(self, **kwargs: Any) -> None:
        """Initialize Gemini client using OpenAI compatibility.

        Args:
            **kwargs: Must contain 'api_key' for Gemini authentication.

        Raises:
            ProviderNotAvailableError: If OpenAI package is not installed.
            APIKeyNotFoundError: If API key is missing.
        """
        logger.debug("Initializing Gemini provider")

        if not self.is_available():
            logger.error("OpenAI package not available (required for Gemini)")
            raise ProviderNotAvailableError("gemini", "openai")

        api_key = kwargs.get("api_key")
        if not api_key:
            logger.error("Gemini API key not found")
            raise APIKeyNotFoundError("gemini", "GEMINI_API_KEY")

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        logger.info(f"Gemini client initialized with model {self.llm}")
        self._validate_llm()

    def _chat_completion_impl(self, messages: list[dict[str, str]]) -> str | None:
        """Execute chat completion with Gemini.

        Args:
            messages: List of message dictionaries.

        Returns:
            Generated text response.

        Raises:
            RuntimeError: If client is not initialized.
        """
        if not self.client:
            raise RuntimeError("Gemini client not initialized")

        logger.debug(f"Calling Gemini API: model={self.llm}")

        response = self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        message = response.choices[0].message
        content = message.content

        # Log thought signature if present (Gemini support)
        extra_content = getattr(message, "extra_content", None)
        if extra_content:
            logger.debug(f"Received extra_content: {extra_content}")

        if content is None:
            logger.debug("Gemini response content is None")
            return None

        logger.debug(f"Gemini response received: {len(content)} characters")
        return content

    def _chat_completion_with_tools_impl(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        tool_choice: str | dict | None = None,
    ) -> dict:
        """Execute chat completion with tools."""
        if not self.client:
            raise RuntimeError("Gemini client not initialized")

        logger.debug(f"Calling Gemini with {len(tools)} tools")

        kwargs = {
            "model": self.llm,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "tools": tools,
        }

        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        response = self.client.chat.completions.create(**kwargs)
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

    def _chat_completion_with_files_impl(
        self,
        messages: list[dict[str, str]],
        files: list[str] | None = None,
    ) -> str:
        """Execute chat completion with files using Gemini.

        Args:
            messages: List of message dictionaries.
            files: List of file paths to upload.

        Returns:
            Generated text response.

        Raises:
            RuntimeError: If client is not initialized.
        """
        if not self.client:
            raise RuntimeError("Gemini client not initialized")

        from ..utils.file_utils import prepare_files_for_provider

        logger.debug(f"Calling Gemini API with {len(files or [])} files")

        # Prepare messages with files
        enhanced_messages = messages.copy()

        if files:
            # Prepare file data
            file_data = prepare_files_for_provider(files, "gemini")

            # Add files to the last user message
            if enhanced_messages and enhanced_messages[-1]["role"] == "user":
                last_msg = enhanced_messages[-1]
                if isinstance(last_msg["content"], str):
                    text_content = last_msg["content"]
                    last_msg["content"] = [{"type": "text", "text": text_content}]

                last_msg["content"].extend(file_data)
            else:
                enhanced_messages.append({"role": "user", "content": file_data})

        response = self.client.chat.completions.create(
            model=self.llm,
            messages=enhanced_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        content = response.choices[0].message.content
        if content:
            logger.debug(f"Gemini response with files: {len(content)} characters")
        return content

    def _chat_completion_stream_impl(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Stream chat completion with Gemini.

        Args:
            messages: List of message dictionaries.

        Yields:
            Response text chunks as they arrive.

        Raises:
            RuntimeError: If client is not initialized.
        """
        if not self.client:
            raise RuntimeError("Gemini client not initialized")

        logger.debug(f"Starting Gemini streaming: model={self.llm}")

        stream = self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )

        for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content

    @staticmethod
    def get_default_model() -> str:
        """Get default Gemini model.

        Returns:
            Default model name.
        """
        return "gemini-3.1-flash-lite"

    @staticmethod
    def is_available() -> bool:
        """Check if OpenAI package (needed for Gemini) is available.

        Returns:
            True if openai package is installed.
        """
        available = OpenAI is not None
        if not available:
            logger.debug("OpenAI package not available (required for Gemini)")
        return available

    def list_models(self) -> list[str]:
        """List available models for Gemini."""
        if not self.client:
            return []
        models = self.client.models.list()
        return [m.id for m in models.data]


class OllamaProvider(BaseProvider):
    """Provider for Ollama API with local and cloud support.

    Supports both:
    - Local Ollama instance (default)
    - Ollama Cloud API (requires API key)

    Examples:
        >>> # Local Ollama
        >>> provider = OllamaProvider(llm="llama3.2:1b")

        >>> # Ollama Cloud
        >>> provider = OllamaProvider(
        ...     llm="gpt-oss:120b-cloud",
        ...     api_key="your_api_key",
        ...     use_cloud=True
        ... )
    """

    def __init__(
        self,
        llm: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        keep_alive: str = "5m",
        use_cloud: bool = False,
        host: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize Ollama provider.

        Args:
            llm: Model name (use `-cloud` suffix for cloud models).
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            keep_alive: How long to keep model in memory (local only).
            use_cloud: If True, use Ollama Cloud API.
            host: Custom Ollama host URL. If None, uses default.
            **kwargs: Additional parameters including 'api_key' for cloud.
        """
        self.keep_alive = keep_alive
        self.use_cloud = use_cloud or llm.endswith("-cloud")
        self.host = host
        self._api_key = kwargs.get("api_key")

        if llm.endswith("-cloud") and not use_cloud:
            self.use_cloud = True
            logger.debug(f"Auto-detected cloud mode from model name: {llm}")

        super().__init__(llm, temperature, max_tokens, **kwargs)

    def _initialize_client(self, **kwargs: Any) -> None:
        """Initialize Ollama client (local or cloud).

        Args:
            **kwargs: May contain 'api_key' for Ollama Cloud.

        Raises:
            ProviderNotAvailableError: If ollama package is not installed.
            APIKeyNotFoundError: If cloud mode but API key is missing.
        """
        mode = "cloud" if self.use_cloud else "local"
        logger.debug(f"Initializing Ollama provider in {mode} mode")

        if not self.is_available():
            logger.error("Ollama package not available")
            raise ProviderNotAvailableError("ollama", "ollama")

        if self.use_cloud:
            # Ollama Cloud mode
            api_key = kwargs.get("api_key") or self._api_key
            if not api_key:
                logger.error("Ollama Cloud API key not found")
                raise APIKeyNotFoundError("ollama_cloud", "OLLAMA_API_KEY")

            # Create client with cloud settings
            self.client = Client(
                host=self.host or "https://ollama.com",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            logger.info(f"Ollama Cloud client initialized with model {self.llm}")
        else:
            # Local Ollama mode
            if self.host:
                self.client = Client(host=self.host)
                logger.info(f"Ollama local client initialized with custom host: {self.host}")
            else:
                # Use default local client
                self.client = Client()
                logger.info(f"Ollama local client initialized with model {self.llm}")
        self._validate_llm()

    def _chat_completion_impl(self, messages: list[dict[str, str]]) -> str:
        """Execute chat completion with Ollama (local or cloud).

        Args:
            messages: List of message dictionaries.

        Returns:
            Generated text response.

        Raises:
            ProviderNotAvailableError: If ollama package is not available.
        """
        if not self.is_available():
            raise ProviderNotAvailableError("ollama", "ollama")

        mode = "cloud" if self.use_cloud else "local"
        logger.debug(f"Calling Ollama ({mode}): model={self.llm}, messages={len(messages)}")

        options = {
            "temperature": self.temperature,
            "num_predict": self.max_tokens,
        }

        # Add local-specific options
        if not self.use_cloud:
            options.update(
                {
                    "repeat_penalty": 1.2,
                    "top_k": 10,
                    "top_p": 0.5,
                }
            )

        kwargs = {
            "model": self.llm,
            "messages": messages,
            "stream": False,
            "options": options,
        }

        # Add keep_alive for local mode only
        if not self.use_cloud:
            kwargs["keep_alive"] = self.keep_alive

        response = self.client.chat(**kwargs)
        content = response["message"]["content"]
        logger.debug(f"Ollama response received: {len(content)} characters")
        return content

    def _chat_completion_with_tools_impl(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        tool_choice: str | dict | None = None,
    ) -> dict:
        """Tool calling support for Ollama."""
        if not self.is_available():
            raise ProviderNotAvailableError("ollama", "ollama")

        logger.warning("Tool calling in Ollama is experimental")
        raise NotImplementedError(
            "Tool calling support in Ollama is experimental. "
            "Please check Ollama documentation for current status."
        )

    def _chat_completion_with_files_impl(
        self,
        messages: list[dict[str, str]],
        files: list[str] | None = None,
    ) -> str:
        """Execute chat completion with files using Ollama.

        Note: Requires a vision-capable model like llava or bakllava.

        Args:
            messages: List of message dictionaries.
            files: List of file paths (images only).

        Returns:
            Generated text response.

        Raises:
            ProviderNotAvailableError: If ollama package is not available.
            ValueError: If non-image files are provided.
        """
        if not self.is_available():
            raise ProviderNotAvailableError("ollama", "ollama")

        from ..utils.file_utils import detect_file_type, encode_file_base64

        logger.debug(f"Calling Ollama with {len(files or [])} files")

        # Validate files (Ollama vision models only support images)
        if files:
            for file_path in files:
                if detect_file_type(file_path) != "image":
                    raise ValueError("Ollama vision models only support image files")

        # Prepare messages with files
        enhanced_messages = messages.copy()

        if files:
            # Ollama uses base64 encoded images in a different format
            images = [encode_file_base64(f) for f in files]

            # Find last user message
            if enhanced_messages and enhanced_messages[-1]["role"] == "user":
                last_msg = enhanced_messages[-1]
                # Ollama expects images as a separate field
                last_msg["images"] = images
            else:
                enhanced_messages.append({"role": "user", "content": "", "images": images})

        options = {
            "temperature": self.temperature,
            "num_predict": self.max_tokens,
        }

        if not self.use_cloud:
            options.update({"repeat_penalty": 1.2, "top_k": 10, "top_p": 0.5})

        kwargs = {
            "model": self.llm,
            "messages": enhanced_messages,
            "stream": False,
            "options": options,
        }

        if not self.use_cloud:
            kwargs["keep_alive"] = self.keep_alive

        response = self.client.chat(**kwargs)
        content = response["message"]["content"]
        logger.debug(f"Ollama response with files: {len(content)} characters")
        return content

    def _chat_completion_stream_impl(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Stream chat completion with Ollama (local or cloud).

        Args:
            messages: List of message dictionaries.

        Yields:
            Response text chunks as they arrive.

        Raises:
            ProviderNotAvailableError: If ollama package is not available.
        """
        if not self.is_available():
            raise ProviderNotAvailableError("ollama", "ollama")

        mode = "cloud" if self.use_cloud else "local"
        logger.debug(f"Starting Ollama ({mode}) streaming: model={self.llm}")

        options = {
            "temperature": self.temperature,
            "num_predict": self.max_tokens,
        }

        # Add local-specific options
        if not self.use_cloud:
            options.update(
                {
                    "repeat_penalty": 1.2,
                    "top_k": 10,
                    "top_p": 0.5,
                }
            )

        kwargs = {
            "model": self.llm,
            "messages": messages,
            "stream": True,
            "options": options,
        }

        # Add keep_alive for local mode only
        if not self.use_cloud:
            kwargs["keep_alive"] = self.keep_alive

        stream = self.client.chat(**kwargs)

        for chunk in stream:
            if "message" in chunk and "content" in chunk["message"]:
                yield chunk["message"]["content"]

    @staticmethod
    def get_default_model() -> str:
        """Get default Ollama model.

        Returns:
            Default model name (local model).
        """
        return "llama3.2:1b"

    @staticmethod
    def is_available() -> bool:
        """Check if Ollama package is available.

        Returns:
            True if ollama package is installed.
        """
        available = OLLAMA_AVAILABLE
        if not available:
            logger.debug("Ollama package not available")
        return available

    def list_models(self) -> list[str]:
        """List available models for Ollama."""
        if not self.client:
            return []
        models = self.client.list()
        return [m["name"] for m in models.get("models", [])]

    def __repr__(self) -> str:
        """Return string representation of the provider.

        Returns:
            String with provider info.
        """
        mode = "cloud" if self.use_cloud else "local"
        return (
            f"OllamaProvider(model={self.llm}, " f"temperature={self.temperature}, " f"mode={mode})"
        )


class AnthropicProvider(BaseProvider):
    """Provider for Anthropic Claude API with streaming, tool calling, and file uploads."""

    def _initialize_client(self, **kwargs: Any) -> None:
        """Initialize Anthropic client.

        Args:
            **kwargs: Must contain 'api_key' for Anthropic authentication.

        Raises:
            ProviderNotAvailableError: If anthropic package is not installed.
            APIKeyNotFoundError: If API key is missing.
        """
        logger.debug("Initializing Anthropic provider")

        if not self.is_available():
            logger.error("Anthropic package not available")
            raise ProviderNotAvailableError("anthropic", "anthropic")

        api_key = kwargs.get("api_key")
        if not api_key:
            logger.error("Anthropic API key not found")
            raise APIKeyNotFoundError("anthropic", "ANTHROPIC_API_KEY")

        self.client = Anthropic(api_key=api_key)
        logger.info(f"Anthropic client initialized with model {self.llm}")
        self._validate_llm()

    def _convert_messages_for_anthropic(
        self, messages: list[dict[str, Any]]
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Separate system prompt from messages for Anthropic Messages API.

        Anthropic expects system prompt in the top-level 'system' parameter.

        Args:
            messages: List of message dictionaries.

        Returns:
            Tuple of (system_prompt, converted_messages).
        """
        system_prompt = None
        converted_messages = []

        for msg in messages:
            role = msg.get("role")
            content = msg.get("content")

            if role == "system":
                if system_prompt is None:
                    system_prompt = content if isinstance(content, str) else str(content)
                else:
                    system_prompt += "\n" + (content if isinstance(content, str) else str(content))
            else:
                converted_messages.append({"role": role, "content": content})

        return system_prompt, converted_messages

    def _chat_completion_impl(self, messages: list[dict[str, str]]) -> str | None:
        """Execute chat completion with Anthropic."""
        if not self.client:
            logger.error("Anthropic client not initialized")
            raise RuntimeError("Anthropic client not initialized")

        system_prompt, anthropic_messages = self._convert_messages_for_anthropic(messages)

        logger.debug(f"Calling Anthropic API: model={self.llm}, messages={len(anthropic_messages)}")

        kwargs: dict[str, Any] = {
            "model": self.llm,
            "messages": anthropic_messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = self.client.messages.create(**kwargs)

        text_parts = []
        for block in response.content:
            if getattr(block, "type", None) == "text":
                text_parts.append(block.text)

        if not text_parts:
            logger.debug("Anthropic response content is empty")
            return None

        result_text = "".join(text_parts)
        logger.debug(f"Anthropic response received: {len(result_text)} characters")
        return result_text

    def _chat_completion_with_files_impl(
        self,
        messages: list[dict[str, str]],
        files: list[str] | None = None,
    ) -> str:
        """Execute chat completion with files using Anthropic."""
        if not self.client:
            raise RuntimeError("Anthropic client not initialized")

        from ..utils.file_utils import prepare_files_for_provider

        logger.debug(f"Calling Anthropic API with {len(files or [])} files")

        enhanced_messages = [msg.copy() for msg in messages]

        if files:
            file_blocks = prepare_files_for_provider(files, "anthropic")

            # Find or append user message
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

        system_prompt, anthropic_messages = self._convert_messages_for_anthropic(enhanced_messages)

        kwargs: dict[str, Any] = {
            "model": self.llm,
            "messages": anthropic_messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = self.client.messages.create(**kwargs)

        text_parts = [b.text for b in response.content if getattr(b, "type", None) == "text"]
        return "".join(text_parts)

    def _chat_completion_stream_impl(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Stream chat completion with Anthropic."""
        if not self.client:
            logger.error("Anthropic client not initialized")
            raise RuntimeError("Anthropic client not initialized")

        system_prompt, anthropic_messages = self._convert_messages_for_anthropic(messages)

        kwargs: dict[str, Any] = {
            "model": self.llm,
            "messages": anthropic_messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        with self.client.messages.stream(**kwargs) as stream:
            yield from stream.text_stream

    def _convert_tools_for_anthropic(self, tools: list[dict]) -> list[dict]:
        """Convert OpenAI-formatted tools to Anthropic tool definitions."""
        anthropic_tools = []
        for tool in tools:
            if tool.get("type") == "function" and "function" in tool:
                func = tool["function"]
                anthropic_tools.append(
                    {
                        "name": func.get("name"),
                        "description": func.get("description", ""),
                        "input_schema": func.get(
                            "parameters", {"type": "object", "properties": {}}
                        ),
                    }
                )
            else:
                anthropic_tools.append(tool)
        return anthropic_tools

    def _chat_completion_with_tools_impl(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        tool_choice: str | dict | None = None,
    ) -> dict:
        """Execute chat completion with tools using Anthropic."""
        if not self.client:
            raise RuntimeError("Anthropic client not initialized")

        system_prompt, anthropic_messages = self._convert_messages_for_anthropic(messages)
        anthropic_tools = self._convert_tools_for_anthropic(tools)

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
                elif tool_choice == "none":
                    # Anthropic doesn't have "none", simply omit tools or set auto
                    pass
                elif tool_choice == "any":
                    kwargs["tool_choice"] = {"type": "any"}
            elif isinstance(tool_choice, dict):
                kwargs["tool_choice"] = tool_choice

        response = self.client.messages.create(**kwargs)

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

    @staticmethod
    def get_default_model() -> str:
        """Get default Anthropic model."""
        return "claude-3-5-sonnet-20241022"

    @staticmethod
    def is_available() -> bool:
        """Check if Anthropic package is available."""
        return Anthropic is not None

    def list_models(self) -> list[str]:
        """List available models for Anthropic."""
        if not self.client:
            return []
        try:
            models = self.client.models.list()
            return [m.id for m in models.data]
        except Exception as e:
            logger.debug(f"Error listing models for Anthropic: {e}")
            return [
                "claude-3-7-sonnet-20250219",
                "claude-3-5-sonnet-20241022",
                "claude-3-5-haiku-20241022",
                "claude-3-opus-20240229",
            ]


class KIConnectProvider(BaseProvider):
    """Provider for KI Connect (KI:edu.nrw) via OpenAI compatibility mode."""

    @staticmethod
    def _uses_max_completion_tokens(model: str | None) -> bool:
        """Return whether a KI Connect model expects max_completion_tokens.

        Newer OpenAI reasoning/chat models reject the legacy max_tokens parameter.
        Keep the public LLMClient argument as max_tokens, but translate it for
        affected OpenAI-compatible KI Connect models at request time.
        """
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
            logger.warning(
                "KI Connect model %s only supports temperature=1; overriding temperature=%s",
                self.llm,
                self.temperature,
            )
            self.temperature = 1

    @staticmethod
    def _openai_model_sort_key(model: str) -> tuple[Any, ...]:
        """Build a sort key preferring the newest standard OpenAI chat model.

        Args:
            model: Model identifier returned by the KI Connect API.

        Returns:
            Tuple suitable for selecting the preferred model with ``max()``.
        """
        normalized = model.lower()
        is_excluded = any(
            token in normalized
            for token in (
                "embedding",
                "embed",
                "whisper",
                "tts",
                "dall-e",
                "moderation",
                "transcribe",
                "audio",
                "realtime",
            )
        )
        is_oss = "gpt-oss" in normalized
        is_lightweight = any(token in normalized for token in ("mini", "nano", "lite"))
        is_gpt = "gpt" in normalized and not is_oss

        gpt_match = re.search(r"gpt[-_]?(\d+(?:\.\d+)*)", normalized)
        o_match = re.search(r"openai[-/]o(\d+(?:\.\d+)*)", normalized)
        if gpt_match:
            version = tuple(int(part) for part in gpt_match.group(1).split("."))
        elif o_match:
            version = tuple(int(part) for part in o_match.group(1).split("."))
        else:
            version = ()

        padded_version = version + (0,) * (3 - len(version)) if len(version) <= 3 else version[:3]

        return (
            not is_excluded,
            is_gpt,
            not is_oss,
            padded_version,
            not is_lightweight,
            normalized,
        )

    @classmethod
    def _select_openai_fallback_model(cls, available_models: list[str]) -> str:
        """Select the default or newest available OpenAI model from API models.

        Args:
            available_models: Non-empty list of model IDs returned by the API.

        Returns:
            The default model if available, otherwise the preferred OpenAI model,
            or the first available model if no OpenAI model is listed.
        """
        default_model = cls.get_default_model()
        if default_model in available_models:
            return default_model

        openai_models = [
            model for model in available_models if model.lower().startswith(("openai-", "openai/"))
        ]
        if openai_models:
            return max(openai_models, key=cls._openai_model_sort_key)

        return available_models[0]

    def _select_fallback_model(self, available_models: list[str]) -> str:
        """Select an OpenAI fallback model when the requested model is unavailable.

        Args:
            available_models: Non-empty list of model IDs returned by the API.

        Returns:
            Selected fallback model ID.
        """
        return self._select_openai_fallback_model(available_models)

    def _initialize_client(self, **kwargs: Any) -> None:
        """Initialize KI Connect client using OpenAI compatibility.

        Args:
            **kwargs: Must contain 'api_key' for KI Connect authentication.

        Raises:
            ProviderNotAvailableError: If OpenAI package is not installed.
            APIKeyNotFoundError: If API key is missing.
        """
        logger.debug("Initializing KI Connect provider")

        if not self.is_available():
            logger.error("OpenAI package not available (required for KI Connect)")
            raise ProviderNotAvailableError("kiconnect", "openai")

        api_key = kwargs.get("api_key")
        if not api_key:
            logger.error("KI Connect API key not found")
            raise APIKeyNotFoundError("kiconnect", "KICONNECT_API_KEY")

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://chat.kiconnect.nrw/api/v1",
        )
        self._validate_llm()
        self._normalize_temperature()
        logger.info(f"KI Connect client initialized with model {self.llm}")

    def _chat_completion_impl(self, messages: list[dict[str, str]]) -> str | None:
        """Execute chat completion with KI Connect.

        Args:
            messages: List of message dictionaries.

        Returns:
            Generated text response.

        Raises:
            RuntimeError: If client is not initialized.
        """
        if not self.client:
            raise RuntimeError("KI Connect client not initialized")

        logger.debug(f"Calling KI Connect API: model={self.llm}")

        response = self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            **self._completion_token_kwargs(),
        )

        message = response.choices[0].message
        content = message.content

        # Log thought signature if present (Gemini support)
        extra_content = getattr(message, "extra_content", None)
        if extra_content:
            logger.debug(f"Received extra_content: {extra_content}")

        if content is None:
            logger.debug("KI Connect response content is None")
            return None

        logger.debug(f"KI Connect response received: {len(content)} characters")
        return content

    def _chat_completion_stream_impl(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Stream response tokens from KI Connect.

        Args:
            messages: List of message dictionaries.

        Yields:
            str: Individual tokens.

        Raises:
            RuntimeError: If client is not initialized.
        """
        if not self.client:
            raise RuntimeError("KI Connect client not initialized")

        stream = self.client.chat.completions.create(
            model=self.llm,
            messages=messages,
            temperature=self.temperature,
            stream=True,
            **self._completion_token_kwargs(),
        )

        for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content

    @staticmethod
    def get_default_model() -> str:
        """Get default KI Connect model.

        Returns:
            Default model name.
        """
        return "openai-gpt-5.6-sol"

    @staticmethod
    def is_available() -> bool:
        """Check if OpenAI (required for KI Connect) is available.

        Returns:
            True if OpenAI is installed.
        """
        return OpenAI is not None

    def list_models(self) -> list[str]:
        """List available models for KI Connect."""
        if not self.client:
            return []
        try:
            import requests

            api_key = self.client.api_key
            url = "https://chat.kiconnect.nrw/api/v1/models"
            headers = {"Authorization": f"Bearer {api_key}"}
            response = requests.get(url, headers=headers)
            if response.status_code == 200:
                return [m["id"] for m in response.json().get("data", [])]
        except Exception as e:
            logger.debug(f"Error listing models for KI Connect: {e}")
        return []
