import asyncio
import ssl
from collections.abc import AsyncIterator
from types import TracebackType
from typing import Any, Generic, Literal, Self, TypeVar, Unpack, overload

from ._shared import Events, Progress, Settings, decode, encode, finished, from_connection, from_status, list_path, model_path
from ._types import ChatChunk, ChatCompletion, ChatParams, Model, Response, ResponseEvent, ResponseParams, Server

T = TypeVar("T")
BROKEN = (OSError, EOFError, ValueError)


class Connection:
    """One HTTP/1.1 connection."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, timeout: float) -> None:
        self.reader, self.writer, self.timeout = reader, writer, timeout
        self.loop = asyncio.get_running_loop()
        self.status = 0
        self.headers: dict[str, str] = {}

    async def request(self, method: str, path: str, headers: dict[str, str], body: bytes) -> None:
        """Sends a request and reads the status and headers of the answer."""
        head = [f"{method} {path} HTTP/1.1", *(f"{name}: {value}" for name, value in headers.items()), f"Content-Length: {len(body)}"]
        async with asyncio.timeout(self.timeout):
            self.writer.write("\r\n".join(head).encode("latin-1") + b"\r\n\r\n" + body)
            await self.writer.drain()
            status = 100
            while 100 <= status < 200:
                line = (await self.reader.readuntil(b"\n")).split(None, 2)
                status = int(line[1])
                self.headers = {}
                while (line_ := (await self.reader.readuntil(b"\n")).strip()) != b"":
                    name, _, value = line_.decode("latin-1").partition(":")
                    self.headers[name.strip().lower()] = value.strip()
        self.status = status

    async def _part(self, size: int, exact: bool = True) -> bytes:
        async with asyncio.timeout(self.timeout):
            return await (self.reader.readexactly(size) if exact else self.reader.read(size))

    async def _line(self) -> bytes:
        async with asyncio.timeout(self.timeout):
            return await self.reader.readuntil(b"\n")

    async def body(self) -> AsyncIterator[bytes]:
        if "chunked" in self.headers.get("transfer-encoding", "").lower():
            while size := int((await self._line()).split(b";")[0], 16):
                while size:
                    part = await self._part(min(size, 65536), exact=False)
                    if not part:
                        raise EOFError("the server hung up")
                    size -= len(part)
                    yield part
                await self._part(2)
            while (await self._line()).strip():
                pass
        elif "content-length" in self.headers:
            left = int(self.headers["content-length"])
            while left:
                part = await self._part(min(left, 65536), exact=False)
                if not part:
                    raise EOFError("the server hung up")
                left -= len(part)
                yield part
        else:
            self.headers["connection"] = "close"
            while part := await self._part(65536, exact=False):
                yield part

    async def lines(self) -> AsyncIterator[bytes]:
        rest = b""
        async for part in self.body():
            *lines, rest = (rest + part).split(b"\n")
            for line in lines:
                yield line + b"\n"

    @property
    def reusable(self) -> bool:
        return self.headers.get("connection", "").lower() != "close" and not self.reader.at_eof()

    def close(self) -> None:
        if not self.loop.is_closed():
            self.writer.close()


class AsyncStream(Generic[T]):
    """An answer as it's written. Loop over it with `async for`, and use `async with` if you may stop early."""

    def __init__(self, connection: Connection, events: Events) -> None:
        self._connection = connection
        self._items = self._read(events)

    async def _read(self, events: Events) -> AsyncIterator[T]:
        try:
            async for line in self._connection.lines():
                if (event := events.read(line)) is not None:
                    yield event
                if events.failure:
                    raise events.failure
                if events.done:
                    return
        except EOFError:
            pass
        except OSError as error:
            raise from_connection(error) from error
        finally:
            self._connection.close()
        raise events.cut()

    def __aiter__(self) -> AsyncIterator[T]:
        return self._items

    async def __anext__(self) -> T:
        return await anext(self._items)

    async def close(self) -> None:
        self._connection.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        await self.close()


class AsyncTensorAI(Settings):
    """Calls the API from asyncio code. It doesn't use proxy settings."""

    def _setup(self) -> None:
        self._idle: list[Connection] = []
        self._ssl = ssl.create_default_context() if self._secure else None
        self.responses = AsyncResponses(self)
        self.chat = AsyncChat(self)
        self.models = AsyncModels(self)

    async def server(self) -> Server:
        """oLLM's version, GPU and disk. This needs the scope server:read."""
        return Server(await self._get("GET", "/server", "server"))

    async def close(self) -> None:
        while self._idle:
            self._idle.pop().close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        await self.close()

    async def _request(self, method: str, path: str, body: bytes) -> Connection:
        headers = {**self._headers, **({"Content-Type": "application/json"} if body else {})}
        while True:
            reused = bool(self._idle)
            if reused:
                connection = self._idle.pop()
                if connection.loop is not asyncio.get_running_loop() or not connection.reusable:
                    connection.close()
                    continue
            else:
                async with asyncio.timeout(self.timeout):
                    connection = Connection(*await asyncio.open_connection(self._host, self._port, ssl=self._ssl), self.timeout)
            try:
                await connection.request(method, self._path + path, headers, body)
                return connection
            except BaseException as error:
                connection.close()
                # The server may close a connection we kept. That says nothing about this request.
                if not (reused and isinstance(error, (ConnectionError, EOFError))):
                    raise

    async def _send(self, method: str, path: str, body: bytes = b"") -> Connection:
        attempt = 0
        while True:
            retry_after = None
            try:
                connection = await self._request(method, path, body)
                if 200 <= connection.status < 300:
                    return connection
                retry_after = connection.headers.get("retry-after")
                error = from_status(connection.status, await self._finish(connection))
            except BROKEN as cause:
                error = from_connection(cause)
            await asyncio.sleep(self._retry(attempt, error, retry_after))
            attempt += 1

    async def _finish(self, connection: Connection) -> bytes:
        try:
            body = b"".join([part async for part in connection.body()])
        except BaseException:
            connection.close()
            raise
        if connection.reusable:
            self._idle.append(connection)
        else:
            connection.close()
        return body

    async def _get(self, method: str, path: str, shape: str, body: bytes = b"") -> dict[str, Any]:
        connection = await self._send(method, path, body)
        try:
            text = await self._finish(connection)
        except BROKEN as error:
            raise from_connection(error) from error
        return decode(text, shape)

    async def _stream(self, path: str, shape: str, params: dict[str, Any]) -> AsyncStream[Any]:
        return AsyncStream(await self._send("POST", path, encode({**params, "stream": True})), Events(shape))


class AsyncResponses:
    """The Responses API: answers, with thinking, tools and web search."""

    def __init__(self, client: AsyncTensorAI) -> None:
        self._client = client

    @overload
    async def create(self, *, stream: Literal[False] = False, **params: Unpack[ResponseParams]) -> Response: ...
    @overload
    async def create(self, *, stream: Literal[True], **params: Unpack[ResponseParams]) -> AsyncStream[ResponseEvent]: ...
    async def create(self, *, stream: bool = False, **params: Any) -> Response | AsyncStream[ResponseEvent]:
        """Returns the whole answer, or its events as they come with stream=True."""
        if stream:
            return await self._client._stream("/responses", "event", params)
        return finished(Response(await self._client._get("POST", "/responses", "response", encode(params))))


class AsyncCompletions:
    """The Chat Completions API."""

    def __init__(self, client: AsyncTensorAI) -> None:
        self._client = client

    @overload
    async def create(self, *, stream: Literal[False] = False, **params: Unpack[ChatParams]) -> ChatCompletion: ...
    @overload
    async def create(self, *, stream: Literal[True], **params: Unpack[ChatParams]) -> AsyncStream[ChatChunk]: ...
    async def create(self, *, stream: bool = False, **params: Any) -> ChatCompletion | AsyncStream[ChatChunk]:
        """Returns the whole answer, or its parts as they come with stream=True."""
        if stream:
            return await self._client._stream("/chat/completions", "chunk", params)
        return ChatCompletion(await self._client._get("POST", "/chat/completions", "completion", encode(params)))


class AsyncChat:
    def __init__(self, client: AsyncTensorAI) -> None:
        self.completions = AsyncCompletions(client)


class AsyncModels:
    """Lists and manages the server's models.

    list and get work with any server. The rest is oLLM's own, and needs a key with the scope
    models:write, or a server on your own computer that has no keys.
    """

    def __init__(self, client: AsyncTensorAI) -> None:
        self._client = client

    async def list(self, *, include_available: bool = False, capability: str | None = None) -> list[Model]:
        """The models that requests can use.

        include_available adds those that aren't downloaded, which needs the scope models:read.
        capability, such as "tools" or "image", leaves only the models that can do that.
        """
        answer = await self._client._get("GET", list_path(include_available, capability), "models")
        return [Model(model) for model in answer["data"]]

    async def get(self, id: str) -> Model:
        return Model(await self._client._get("GET", model_path(id), "model"))

    async def download(self, id: str) -> Model:
        """Starts a download and returns at once. It goes on without you. watch shows its progress."""
        return Model(await self._client._get("POST", "/models", "model", encode({"model": id})))

    async def watch(self, id: str) -> AsyncIterator[Model]:
        """Follows a download or a load until it's done.

        Yields the model at the start and after each change. Raises an error if it failed or somebody
        stopped it.
        """
        progress = Progress()
        while True:
            model = await self.get(id)
            if progress.read(model):
                yield model
            if progress.done:
                break
            await asyncio.sleep(progress.every)
        progress.check()

    async def load(self, id: str) -> Model:
        """Starts to put a model on the GPU, in place of the one that's there, and returns at once."""
        return Model(await self._client._get("POST", model_path(id, "/load"), "model"))

    async def unload(self, id: str) -> Model:
        """Frees the GPU, and returns when that's done. Running answers are finished first."""
        return Model(await self._client._get("POST", model_path(id, "/unload"), "model"))

    async def delete(self, id: str) -> None:
        """Deletes a model, or stops its download. A loaded model has to be unloaded first."""
        await self._client._get("DELETE", model_path(id), "deleted")
