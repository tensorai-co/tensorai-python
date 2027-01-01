"""What the two clients have in common: settings, errors, retries and reading events."""

import base64
import json
import os
import random
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

from ._spec import check
from ._types import ChatChunk, Model, Object, Response, ResponseEvent

__version__ = "0.2.0"
BASE_URL = "http://localhost:8000/v1"
"""Where oLLM listens on your own computer"""


class TensorAIError(Exception):
    """What every failed request raises."""

    def __init__(self, message: str, *, code: str | None = None, status: int | None = None, param: str | None = None) -> None:
        super().__init__(message if status is None else f"{message} (status {status})")
        self.message = message
        self.code = code
        """Such as "rate_limit_exceeded"."""
        self.status = status
        """The HTTP status, or None if the server didn't answer with an error."""
        self.param = param
        """The option at fault, if there is one."""


class Settings:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 600,
        max_retries: int = 2,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Without api_key and base_url, TENSORAI_API_KEY and TENSORAI_BASE_URL are used.

        `ollm key add` makes a key. base_url is the address of your server, such as
        https://gpu.example.com/v1, and the default is oLLM on this computer. Without a path, /v1 is
        added. The timeout, in seconds, is the longest the server may stay silent.
        """
        self._key = (api_key or os.environ.get("TENSORAI_API_KEY") or "").strip()
        self.base_url = (base_url or os.environ.get("TENSORAI_BASE_URL") or BASE_URL).strip().rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        url = urlsplit(self.base_url)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise TensorAIError(f"The base URL must look like http://localhost:8000/v1, not {self.base_url!r}.", code="invalid_base_url")
        if not url.path:
            self.base_url += "/v1"
        self._secure = url.scheme == "https"
        self._host = url.hostname
        self._port = url.port or (443 if self._secure else 80)
        self._path = url.path or "/v1"
        self._headers = {"Host": url.netloc.rpartition("@")[2], "User-Agent": f"tensorai-python/{__version__}", "Accept-Encoding": "identity", **(headers or {})}
        if self._key:
            self._headers["Authorization"] = f"Bearer {self._key}"
        if not all(part.isascii() and part.isprintable() for header in self._headers.items() for part in header):
            raise TensorAIError("API keys and headers can only have plain characters.", code="invalid_header")
        self._setup()

    def _setup(self) -> None:
        """Each client adds its own parts here."""

    def _retry(self, attempt: int, error: TensorAIError, retry_after: str | None) -> float:
        """Seconds to wait before trying again. Raises the error if that's no use."""
        temporary = error.code == "connection_failed" or error.status in (408, 429) or (error.status or 0) >= 500
        wait = min(0.5 * 2**attempt, 8) * random.uniform(0.75, 1.25)
        try:
            wait = max(float(retry_after or ""), 0)
        except ValueError:
            pass
        if attempt >= self.max_retries or not temporary or wait > 60:
            raise error
        return wait


def encode(params: dict[str, Any]) -> bytes:
    extra = params.pop("extra_body", None) or {}
    return json.dumps({**params, **extra}, default=_encode_object).encode()


def _encode_object(value: Any) -> Any:
    if isinstance(value, Object):
        return value.to_dict()
    raise TypeError(f"{type(value).__name__} can't be sent as JSON")


def decode(text: bytes | str, shape: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
        problem = check(data, shape)
    except ValueError:
        problem = "it isn't JSON"
    if problem:
        raise TensorAIError(f"The answer doesn't follow the API specification: {problem}.", code="invalid_response")
    return data  # type: ignore[no-any-return]


def from_error(error: Any, status: int | None = None) -> TensorAIError:
    fields = error if isinstance(error, dict) else {"message": str(error)}
    code, param = fields.get("code"), fields.get("param")
    return TensorAIError(
        str(fields.get("message") or "The request failed."),
        code=None if code is None else str(code),
        status=status,
        param=None if param is None else str(param),
    )


def from_status(status: int, body: bytes) -> TensorAIError:
    try:
        return from_error(json.loads(body)["error"], status)
    except (ValueError, KeyError, TypeError):
        return TensorAIError(body[:300].decode(errors="replace").strip() or "The request failed.", status=status)


def from_connection(error: BaseException) -> TensorAIError:
    if isinstance(error, TimeoutError):
        return TensorAIError("The server took too long.", code="timeout")
    return TensorAIError(f"The connection failed: {error or type(error).__name__}", code="connection_failed")


def finished(response: Response) -> Response:
    if response.status == "failed" or response.error:
        raise from_error(response.error.to_dict() if response.error else {"message": "The answer failed.", "code": "server_error"})
    return response


class Events:
    """Turns the lines of a stream into events."""

    def __init__(self, shape: str) -> None:
        self.shape = shape
        self.done = False
        self.failure: TensorAIError | None = None
        self._data: list[str] = []

    def read(self, line: bytes) -> Any:
        """Returns the event that this line completes, if any."""
        text = line.decode(errors="replace").rstrip("\r\n")
        if text.startswith("data:"):
            self._data.append(text[5:].removeprefix(" "))
        if text or not self._data:
            return None
        data, self._data = "\n".join(self._data), []
        if data == "[DONE]":
            self.done = True
            return None
        try:
            error = json.loads(data).get("error")
        except (ValueError, AttributeError):
            error = None
        if error:
            raise from_error(error)
        if self.shape == "chunk":
            return ChatChunk(decode(data, "chunk"))
        event = ResponseEvent(decode(data, "event"))
        if event.type == "error":
            raise from_error(event.to_dict())
        self.done = event.type in ("response.completed", "response.incomplete", "response.failed")
        if event.type == "response.failed" and event.response:
            try:
                finished(event.response)
            except TensorAIError as failure:
                self.failure = failure
        return event

    @staticmethod
    def cut() -> TensorAIError:
        return TensorAIError("The stream ended before the answer was complete.", code="stream_ended")


def image_url(picture: bytes) -> str:
    """Turns a picture, a PNG, JPEG, WebP or GIF file, into an address that has all of it.

    Use it for pictures of your own. oLLM only takes these, and never fetches one from the internet.
    """
    starts = {b"\x89PNG": "image/png", b"\xff\xd8\xff": "image/jpeg", b"GIF8": "image/gif", b"RIFF": "image/webp"}
    kind = next((kind for start, kind in starts.items() if picture.startswith(start)), "application/octet-stream")
    return f"data:{kind};base64,{base64.b64encode(picture).decode()}"


def model_path(id: str, action: str = "") -> str:
    return f"/models/{quote(id, safe='')}{action}"


def list_path(include_available: bool, capability: str | None) -> str:
    query = {"include_available": "true" if include_available else None, "capability": capability}
    query = {name: value for name, value in query.items() if value}
    return "/models" + (f"?{urlencode(query)}" if query else "")


class Progress:
    """Follows a download or a load."""

    every = 1.0
    """Seconds between two questions"""

    def __init__(self) -> None:
        self._last: Model | None = None
        self.done = False

    def read(self, model: Model) -> bool:
        """Returns whether something has changed."""
        last, self._last = self._last, model
        self.done = model.status not in ("queued", "downloading", "loading")
        self._was_stopped = self.done and last is not None and model.status == "available"
        return last is None or (last.status, last.downloaded_bytes) != (model.status, model.downloaded_bytes)

    def check(self) -> None:
        """Raises the reason if it ended badly."""
        model = self._last
        if model and self._was_stopped:
            raise TensorAIError(f"The download of {model.id} was stopped.", code="download_stopped")
        if model and model.error:
            raise TensorAIError(model.error, code="download_failed" if model.status == "failed" else "load_failed")
