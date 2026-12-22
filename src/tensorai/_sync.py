import http.client
import ssl
import time
from collections.abc import Iterator
from types import TracebackType
from typing import Any, Generic, Literal, Self, TypeVar, Unpack, overload
from urllib.parse import quote, urlsplit
from urllib.request import getproxies, proxy_bypass

from ._shared import Events, Settings, TensorAIError, decode, encode, finished, from_connection, from_status
from ._types import ChatChunk, ChatCompletion, ChatParams, Model, Response, ResponseEvent, ResponseParams

T = TypeVar("T")


class Stream(Generic[T]):
    """An answer as it's written. Loop over it, and use `with` if you may stop early."""

    def __init__(self, connection: http.client.HTTPConnection, lines: http.client.HTTPResponse, events: Events) -> None:
        self._connection = connection
        self._items = self._read(lines, events)

    def _read(self, lines: http.client.HTTPResponse, events: Events) -> Iterator[T]:
        try:
            for line in lines:
                if (event := events.read(line)) is not None:
                    yield event
                if events.failure:
                    raise events.failure
                if events.done:
                    return
        except (OSError, http.client.HTTPException) as error:
            raise from_connection(error) from error
        finally:
            self._connection.close()
        raise events.cut()

    def __iter__(self) -> Iterator[T]:
        return self._items

    def __next__(self) -> T:
        return next(self._items)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        self.close()


class TensorAI(Settings):
    """Calls the API. It's safe to share between threads."""

    def _setup(self) -> None:
        self._idle: list[http.client.HTTPConnection] = []
        self._ssl = ssl.create_default_context() if self._secure else None
        self.responses = Responses(self)
        self.chat = Chat(self)
        self.models = Models(self)

    def close(self) -> None:
        while self._idle:
            self._idle.pop().close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        self.close()

    def _connect(self) -> http.client.HTTPConnection:
        if not self._ssl:
            return http.client.HTTPConnection(self._host, self._port, timeout=self.timeout)
        proxy = getproxies().get("https")
        if not proxy or proxy_bypass(self._host):
            return http.client.HTTPSConnection(self._host, self._port, timeout=self.timeout, context=self._ssl)
        address = urlsplit(proxy if "://" in proxy else f"http://{proxy}")
        connection = http.client.HTTPSConnection(address.hostname or "", address.port or 80, timeout=self.timeout, context=self._ssl)
        connection.set_tunnel(self._host, self._port)
        return connection

    def _request(self, method: str, path: str, body: bytes | None) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        headers = {**self._headers, **({"Content-Type": "application/json"} if body else {})}
        while True:
            try:
                connection, reused = self._idle.pop(), True
            except IndexError:
                connection, reused = self._connect(), False
            try:
                connection.request(method, self._path + path, body, headers)
                return connection, connection.getresponse()
            except BaseException as error:
                connection.close()
                # The server may close a connection we kept. That says nothing about this request.
                if not (reused and isinstance(error, (ConnectionError, http.client.BadStatusLine))):
                    raise

    def _send(self, method: str, path: str, body: bytes | None = None) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        attempt = 0
        while True:
            retry_after = None
            try:
                connection, response = self._request(method, path, body)
                if response.status < 300:
                    return connection, response
                retry_after = response.headers.get("Retry-After")
                error = from_status(response.status, self._finish(connection, response))
            except (OSError, http.client.HTTPException) as cause:
                error = from_connection(cause)
            time.sleep(self._retry(attempt, error, retry_after))
            attempt += 1

    def _finish(self, connection: http.client.HTTPConnection, response: http.client.HTTPResponse) -> bytes:
        try:
            body = response.read()
        except BaseException:
            connection.close()
            raise
        if response.will_close:
            connection.close()
        else:
            self._idle.append(connection)
        return body

    def _get(self, method: str, path: str, shape: str, body: bytes | None = None) -> dict[str, Any]:
        connection, response = self._send(method, path, body)
        try:
            text = self._finish(connection, response)
        except (OSError, http.client.HTTPException) as error:
            raise from_connection(error) from error
        return decode(text, shape)

    def _stream(self, path: str, shape: str, params: dict[str, Any]) -> Stream[Any]:
        return Stream(*self._send("POST", path, encode({**params, "stream": True})), Events(shape))


class Responses:
    """The Responses API: answers, with thinking, tools and web search."""

    def __init__(self, client: TensorAI) -> None:
        self._client = client

    @overload
    def create(self, *, stream: Literal[False] = False, **params: Unpack[ResponseParams]) -> Response: ...
    @overload
    def create(self, *, stream: Literal[True], **params: Unpack[ResponseParams]) -> Stream[ResponseEvent]: ...
    def create(self, *, stream: bool = False, **params: Any) -> Response | Stream[ResponseEvent]:
        """Returns the whole answer, or its events as they come with stream=True."""
        if stream:
            return self._client._stream("/responses", "event", params)
        return finished(Response(self._client._get("POST", "/responses", "response", encode(params))))


class Completions:
    """The Chat Completions API."""

    def __init__(self, client: TensorAI) -> None:
        self._client = client

    @overload
    def create(self, *, stream: Literal[False] = False, **params: Unpack[ChatParams]) -> ChatCompletion: ...
    @overload
    def create(self, *, stream: Literal[True], **params: Unpack[ChatParams]) -> Stream[ChatChunk]: ...
    def create(self, *, stream: bool = False, **params: Any) -> ChatCompletion | Stream[ChatChunk]:
        """Returns the whole answer, or its parts as they come with stream=True."""
        if stream:
            return self._client._stream("/chat/completions", "chunk", params)
        return ChatCompletion(self._client._get("POST", "/chat/completions", "completion", encode(params)))


class Chat:
    def __init__(self, client: TensorAI) -> None:
        self.completions = Completions(client)


class Models:
    def __init__(self, client: TensorAI) -> None:
        self._client = client

    def list(self) -> list[Model]:
        """Every model the server can run."""
        return [Model(model) for model in self._client._get("GET", "/models", "models")["data"]]

    def get(self, id: str) -> Model:
        return Model(self._client._get("GET", f"/models/{quote(id, safe='')}", "model"))


__all__ = ["TensorAI", "Stream", "TensorAIError"]
