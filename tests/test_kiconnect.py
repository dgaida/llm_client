"""Unit tests for KI Connect provider implementation."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_client.exceptions import APIKeyNotFoundError
from llm_client.providers.async_providers import AsyncKIConnectProvider
from llm_client.providers.providers import KIConnectProvider


class TestKIConnectProvider:
    """Tests for KIConnectProvider."""

    def test_initialization_success(self):
        """Test: KI Connect provider initializes correctly with valid API key."""
        with patch("llm_client.providers.providers.OpenAI") as mock_openai:
            mock_client = MagicMock()
            mock_openai.return_value = mock_client

            provider = KIConnectProvider(
                llm="openai-gpt5.5", temperature=0.7, max_tokens=512, api_key="kiconnect-test"
            )

            assert provider.llm == "openai-gpt5.5"
            assert provider.client == mock_client
            mock_openai.assert_called_once_with(
                api_key="kiconnect-test", base_url="https://chat.kiconnect.nrw/api/v1"
            )

    def test_initialization_without_api_key_raises_error(self):
        """Test: APIKeyNotFoundError when API key is missing."""
        with pytest.raises(
            APIKeyNotFoundError,
            match="KICONNECT_API_KEY not found for kiconnect provider",
        ):
            KIConnectProvider(llm="openai-gpt5.5", temperature=0.7, max_tokens=512)

    @pytest.mark.parametrize("model", ["openai-gpt5.5", "openai-gpt-5.6-sol"])
    def test_chat_completion_success(self, model):
        """Test: Chat completion returns correct response."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Test response"
        # Mocking extra_content
        mock_response.choices[0].message.extra_content = None

        with patch("llm_client.providers.providers.OpenAI") as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_response
            mock_openai.return_value = mock_client

            provider = KIConnectProvider(llm=model, api_key="test")
            messages = [{"role": "user", "content": "Hello"}]
            response = provider.chat_completion(messages)

            assert response == "Test response"
            kwargs = mock_client.chat.completions.create.call_args.kwargs
            assert kwargs["max_completion_tokens"] == provider.max_tokens
            assert "max_tokens" not in kwargs

    def test_chat_completion_uses_legacy_max_tokens_for_other_models(self):
        """Test: Non-OpenAI KI Connect models still receive max_tokens."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Test response"
        mock_response.choices[0].message.extra_content = None

        with patch("llm_client.providers.providers.OpenAI") as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_response
            mock_openai.return_value = mock_client

            provider = KIConnectProvider(llm="mistralai-mistral-small-4-119b-2603", api_key="test")
            provider.chat_completion([{"role": "user", "content": "Hello"}])

            kwargs = mock_client.chat.completions.create.call_args.kwargs
            assert kwargs["max_tokens"] == provider.max_tokens
            assert "max_completion_tokens" not in kwargs

    @pytest.mark.parametrize("model", ["openai-gpt5.5", "openai-gpt-5.6-sol"])
    def test_temperature_is_normalized_for_openai_models(self, model):
        """Test: KI Connect OpenAI models warn and force temperature=1."""
        with patch("llm_client.providers.providers.OpenAI") as mock_openai:
            mock_openai.return_value = MagicMock()

            with pytest.warns(UserWarning, match="only supports temperature=1"):
                provider = KIConnectProvider(llm=model, temperature=0.7, api_key="test")

            assert provider.temperature == 1

    def test_temperature_is_preserved_when_supported(self):
        """Test: Other KI Connect models preserve custom temperatures."""
        with patch("llm_client.providers.providers.OpenAI") as mock_openai:
            mock_openai.return_value = MagicMock()
            provider = KIConnectProvider(
                llm="mistralai-mistral-small-4-119b-2603",
                temperature=0.7,
                api_key="test",
            )

            assert provider.temperature == 0.7

    def test_get_default_model(self):
        """Test: Default model is correct."""
        assert KIConnectProvider.get_default_model() == "openai-gpt-5.6-sol"

    def test_fallback_to_default_openai_model_when_requested_missing(self):
        """Test: Unavailable requested model falls back to default OpenAI model."""
        with (
            patch("llm_client.providers.providers.OpenAI", return_value=MagicMock()),
            patch.object(
                KIConnectProvider,
                "list_models",
                return_value=[
                    "mistralai-mistral-small-4-119b-2603",
                    "openai-gpt5.5",
                    "openai-gpt-5.6-sol",
                ],
            ),
            pytest.warns(UserWarning, match="only supports temperature=1"),
        ):
            provider = KIConnectProvider(llm="nonexistent-model", temperature=0.7, api_key="test")

        assert provider.llm == "openai-gpt-5.6-sol"
        assert provider.temperature == 1

    def test_fallback_to_newest_openai_model_when_default_missing(self):
        """Test: Missing default model falls back to newest available OpenAI model."""
        with (
            patch("llm_client.providers.providers.OpenAI", return_value=MagicMock()),
            patch.object(
                KIConnectProvider,
                "list_models",
                return_value=[
                    "mistralai-mistral-small-4-119b-2603",
                    "openai-gpt-oss-120b",
                    "openai-gpt5.4-mini",
                    "openai-gpt5.5",
                    "openai-gpt-5.7-sol",
                ],
            ),
        ):
            provider = KIConnectProvider(
                llm=KIConnectProvider.get_default_model(), temperature=1, api_key="test"
            )

        assert provider.llm == "openai-gpt-5.7-sol"

    def test_fallback_prefers_openai_over_first_available_and_excludes_non_chat(self):
        """Test: Fallback ignores embedding/utility OpenAI models when chat models exist."""
        with (
            patch("llm_client.providers.providers.OpenAI", return_value=MagicMock()),
            patch.object(
                KIConnectProvider,
                "list_models",
                return_value=[
                    "mistralai-mistral-small-4-119b-2603",
                    "openai-text-embedding-3-large",
                    "openai-gpt5.4-mini",
                    "openai-gpt-oss-120b",
                ],
            ),
        ):
            provider = KIConnectProvider(llm="removed-model", temperature=1, api_key="test")

        assert provider.llm == "openai-gpt5.4-mini"

    def test_fallback_handles_only_non_openai_models(self):
        """Test: Falls back to first available model if API lists no OpenAI models."""
        with (
            patch("llm_client.providers.providers.OpenAI", return_value=MagicMock()),
            patch.object(
                KIConnectProvider,
                "list_models",
                return_value=["mistralai-mistral-small-4-119b-2603", "qwen3.5-397b-a17b"],
            ),
        ):
            provider = KIConnectProvider(llm="openai-gpt-5.6-sol", temperature=0.7, api_key="test")

        assert provider.llm == "mistralai-mistral-small-4-119b-2603"
        assert provider.temperature == 0.7

    def test_fallback_uses_api_models_via_requests(self):
        """Test: Fallback fetches available models from the KI Connect API."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {"id": "qwen3.5-397b-a17b"},
                {"id": "openai-gpt5.5"},
                {"id": "openai-gpt-5.10"},
            ]
        }

        with (
            patch("llm_client.providers.providers.OpenAI") as mock_openai,
            patch("requests.get", return_value=mock_response) as mock_get,
        ):
            mock_client = MagicMock()
            mock_client.api_key = "kiconnect-test"
            mock_openai.return_value = mock_client

            provider = KIConnectProvider(
                llm="openai-gpt-5.6-sol", temperature=1, api_key="kiconnect-test"
            )

        assert provider.llm == "openai-gpt-5.10"
        mock_get.assert_called_once_with(
            "https://chat.kiconnect.nrw/api/v1/models",
            headers={"Authorization": "Bearer kiconnect-test"},
        )


@pytest.mark.asyncio
class TestAsyncKIConnectProvider:
    """Tests for AsyncKIConnectProvider."""

    async def test_async_initialization_success(self):
        """Test: Async KI Connect provider initializes correctly."""
        with patch("llm_client.providers.async_providers.AsyncOpenAI") as mock_async_openai:
            mock_client = MagicMock()
            mock_async_openai.return_value = mock_client

            provider = AsyncKIConnectProvider(llm="openai-gpt5.5", api_key="test")

            assert provider.client == mock_client
            mock_async_openai.assert_called_once_with(
                api_key="test", base_url="https://chat.kiconnect.nrw/api/v1"
            )

    @pytest.mark.parametrize("model", ["openai-gpt5.5", "openai-gpt-5.6-sol"])
    async def test_achat_completion_success(self, model):
        """Test: Async chat completion returns correct response."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Async test response"
        mock_response.choices[0].message.extra_content = None

        with patch("llm_client.providers.async_providers.AsyncOpenAI") as mock_async_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_async_openai.return_value = mock_client

            provider = AsyncKIConnectProvider(llm=model, api_key="test")
            messages = [{"role": "user", "content": "Hello"}]
            response = await provider.achat_completion(messages)

            assert response == "Async test response"
            kwargs = mock_client.chat.completions.create.call_args.kwargs
            assert kwargs["max_completion_tokens"] == provider.max_tokens
            assert "max_tokens" not in kwargs

    @pytest.mark.parametrize("model", ["openai-gpt5.5", "openai-gpt-5.6-sol"])
    async def test_async_temperature_is_normalized_for_openai_models(self, model):
        """Test: Async KI Connect OpenAI models warn and force temperature=1."""
        with patch("llm_client.providers.async_providers.AsyncOpenAI") as mock_async_openai:
            mock_async_openai.return_value = MagicMock()

            with pytest.warns(UserWarning, match="only supports temperature=1"):
                provider = AsyncKIConnectProvider(llm=model, temperature=0.7, api_key="test")

            assert provider.temperature == 1

    async def test_async_fallback_to_newest_openai_model_when_default_missing(self):
        """Test: Async provider falls back to newest OpenAI model from API when default is missing."""
        with (
            patch("llm_client.providers.async_providers.AsyncOpenAI", return_value=MagicMock()),
            patch.object(
                AsyncKIConnectProvider,
                "list_models",
                return_value=[
                    "qwen3.5-397b-a17b",
                    "openai-gpt-oss-120b",
                    "openai-gpt5.5",
                ],
            ),
            pytest.warns(UserWarning, match="only supports temperature=1"),
        ):
            provider = AsyncKIConnectProvider(
                llm="nonexistent-model", temperature=0.7, api_key="test"
            )

        assert provider.llm == "openai-gpt5.5"
        assert provider.temperature == 1
