from __future__ import annotations

import os
from typing import Any, Mapping

from openai import AsyncOpenAI, OpenAI, OpenAIError

VERSION = "0.1.0"
BASE_URL = "https://api.tensorai.co/v1"


def _settings(api_key: Any, base_url: Any, options: dict[str, Any]) -> dict[str, Any]:
    api_key = api_key or os.environ.get("TENSORAI_API_KEY")
    if not api_key:
        raise OpenAIError("No API key. Set TENSORAI_API_KEY, or pass api_key to the client.")
    return {**options, "api_key": api_key, "base_url": base_url or os.environ.get("TENSORAI_BASE_URL") or BASE_URL}


def _forget_openai(client: Any, default_headers: Mapping[str, str] | None) -> None:
    """Drop what the parent class read from OPENAI_ settings, so none of it is sent to TensorAI."""
    client.organization = client.project = client.admin_api_key = client.webhook_secret = None
    client._custom_headers = dict(default_headers or {})
    client._ambient_authorizations = frozenset()


class TensorAI(OpenAI):
    """Calls the TensorAI API.

    The key comes from `api_key` or TENSORAI_API_KEY, and the address from `base_url` or TENSORAI_BASE_URL.
    Other options, such as `timeout`, `max_retries` and `http_client`, are the parent class's.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        default_headers: Mapping[str, str] | None = None,
        **options: Any,
    ) -> None:
        super().__init__(default_headers=default_headers, **_settings(api_key, base_url, options))
        _forget_openai(self, default_headers)

    @property
    def user_agent(self) -> str:
        return f"tensorai-python/{VERSION}"


class AsyncTensorAI(AsyncOpenAI):
    """The same as `TensorAI`, for async code."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        default_headers: Mapping[str, str] | None = None,
        **options: Any,
    ) -> None:
        super().__init__(default_headers=default_headers, **_settings(api_key, base_url, options))
        _forget_openai(self, default_headers)

    @property
    def user_agent(self) -> str:
        return f"tensorai-python/{VERSION}"
