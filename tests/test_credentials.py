import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

import openai
from pydantic import SecretStr

if int(openai.__version__.split(".")[0]) >= 3:
    import httpx2 as httpx
else:
    import httpx

from llm.config import Config
from llm.credentials import CredentialError, CredentialManager
from llm.models import Message
from llm.providers.deepseek import DeepSeekProvider
from llm.providers.openai import OpenAIProvider


class CredentialManagerTests(unittest.TestCase):
    def test_precedence_and_provider_isolation(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai-env", "DEEPSEEK_API_KEY": "deepseek-env"}, clear=True):
            credentials = CredentialManager()
            self.assertEqual(credentials.require("OpenAI").get_secret_value(), "openai-env")
            credentials.set("openai", "runtime")
            self.assertEqual(credentials.require("openai").get_secret_value(), "runtime")
            self.assertEqual(credentials.require("openai", api_key="explicit").get_secret_value(), "explicit")
            self.assertEqual(credentials.require("deepseek").get_secret_value(), "deepseek-env")
            self.assertTrue(credentials.remove("openai"))
            self.assertFalse(credentials.remove("openai"))
            self.assertEqual(credentials.require("openai").get_secret_value(), "openai-env")
            credentials.set("deepseek", "temporary")
            credentials.clear()
            self.assertEqual(credentials.require("deepseek").get_secret_value(), "deepseek-env")
            self.assertEqual(os.environ["OPENAI_API_KEY"], "openai-env")

    def test_custom_environment_and_redaction(self):
        with patch.dict(os.environ, {"CUSTOM_API_KEY": "custom-secret"}, clear=True):
            credentials = CredentialManager(env_vars={"custom": "CUSTOM_API_KEY"})
            secret = credentials.require("custom")
            self.assertIsInstance(secret, SecretStr)
            self.assertNotIn("custom-secret", repr(secret))
            self.assertNotIn("custom-secret", repr(credentials))
            credentials.set("custom", SecretStr("runtime-secret"))
            self.assertNotIn("runtime-secret", repr(credentials))
            self.assertEqual(credentials.resolve("custom").get_secret_value(), "runtime-secret")
            self.assertIsNone(credentials.resolve("other"))
            with self.assertRaises(CredentialError) as exc:
                credentials.require("other")
            self.assertNotIn("runtime-secret", str(exc.exception))

    def test_rejects_invalid_keys_without_fallback(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "env"}, clear=True):
            credentials = CredentialManager()
            for value in ("", "  ", SecretStr(""), 123):
                with self.subTest(value_type=type(value).__name__), self.assertRaises(CredentialError):
                    credentials.set("openai", value)
            with self.assertRaises(CredentialError):
                credentials.resolve("openai", api_key=" ")
            with self.assertRaises(ValueError):
                credentials.set(" ", "key")
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": " "}, clear=True):
            with self.assertRaises(CredentialError):
                CredentialManager().resolve("deepseek")

    def test_provider_config_and_injected_clients(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "env", "DEEPSEEK_API_KEY": "ds-env"}, clear=True):
            credentials = CredentialManager()
            credentials.set("openai", "runtime")
            provider = OpenAIProvider(Config(api_key="explicit"), credentials=credentials)
            deepseek = DeepSeekProvider(Config(), credentials=credentials)
            with patch("llm.providers.openai.OpenAI") as factory:
                provider._sync()
                self.assertEqual(factory.call_args.kwargs["api_key"], "explicit")
                deepseek._sync()
                self.assertEqual(factory.call_args.kwargs["api_key"], "ds-env")
            self.assertNotIn("explicit", repr(provider._client_options))
        with patch.dict(os.environ, {"OPENAI_API_KEY": "other-provider"}, clear=True):
            provider = DeepSeekProvider(Config(), client=Mock())
            self.assertIsNotNone(provider._sync())
            with self.assertRaises(CredentialError):
                DeepSeekProvider(Config())._sync()

    def test_environment_read_when_client_created(self):
        with patch.dict(os.environ, {}, clear=True):
            provider = DeepSeekProvider(Config())
            os.environ["DEEPSEEK_API_KEY"] = "late-key"
            with patch("llm.providers.openai.OpenAI") as factory:
                provider._sync()
                self.assertEqual(factory.call_args.kwargs["api_key"], "late-key")

    def test_sdk_receives_correct_provider_credentials(self):
        headers = []

        def handler(request):
            headers.append(request.headers["authorization"])
            return httpx.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 1, "model": "model",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": "ok"}}],
            })

        def make_client(**kwargs):
            return openai.OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(handler)), **kwargs)

        with patch.dict(os.environ, {}, clear=True), patch("llm.providers.openai.OpenAI", side_effect=make_client):
            credentials = CredentialManager()
            credentials.set("openai", "openai-token")
            credentials.set("deepseek", "deepseek-token")
            providers = [OpenAIProvider(Config(), credentials=credentials),
                         DeepSeekProvider(Config(), credentials=credentials)]
            for provider in providers:
                try:
                    response = provider.chat([Message(role="user", content="hello")], model="model")
                    self.assertEqual(response.content, "ok")
                finally:
                    provider.close()
            self.assertEqual(headers, ["Bearer openai-token", "Bearer deepseek-token"])

    def test_openai_can_still_delegate_other_auth_to_sdk(self):
        with patch.dict(os.environ, {}, clear=True), patch("llm.providers.openai.OpenAI") as factory:
            OpenAIProvider(Config())._sync()
            self.assertNotIn("api_key", factory.call_args.kwargs)

    def test_custom_openai_mapping_does_not_fall_back_to_sdk_environment(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "wrong-key"}, clear=True):
            credentials = CredentialManager(env_vars={"openai": "MY_OPENAI_KEY"})
            provider = OpenAIProvider(Config(), credentials=credentials)
            with patch("llm.providers.openai.OpenAI") as factory:
                with self.assertRaises(CredentialError):
                    provider._sync()
                factory.assert_not_called()


class CredentialRotationTests(unittest.IsolatedAsyncioTestCase):
    async def test_rotation_recreates_sync_and_async_clients(self):
        with patch.dict(os.environ, {}, clear=True):
            credentials = CredentialManager()
            credentials.set("deepseek", "first")
            sync_client = Mock()
            async_client = Mock()
            async_client.close = AsyncMock()
            with patch("llm.providers.openai.OpenAI", return_value=sync_client) as sync_factory, \
                 patch("llm.providers.openai.AsyncOpenAI", return_value=async_client) as async_factory:
                provider = DeepSeekProvider(Config(), credentials=credentials)
                provider._sync()
                provider._async()
                credentials.set("deepseek", "second")
                self.assertIs(provider._sync(), sync_client)
                self.assertEqual(sync_factory.call_count, 1)
                provider.close()
                await provider.aclose()
                provider._sync()
                provider._async()
                self.assertEqual(sync_factory.call_args.kwargs["api_key"], "second")
                self.assertEqual(async_factory.call_args.kwargs["api_key"], "second")
                sync_client.close.assert_called_once()
                async_client.close.assert_awaited_once()
