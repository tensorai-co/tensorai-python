import asyncio
import inspect
import json

import pytest

import tensorai
from tensorai import AsyncTensorAI, TensorAI, TensorAIError

USAGE = {"input_tokens": 5, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 7, "output_tokens_details": {"reasoning_tokens": 3}, "total_tokens": 12}
TEXT = {"type": "output_text", "text": "Hello 🌊", "annotations": [], "logprobs": []}
MESSAGE = {"id": "msg_1", "type": "message", "status": "completed", "role": "assistant", "content": [TEXT]}
FAILED = {"id": "r", "object": "response", "created_at": 1, "status": "failed", "model": "m", "output": [], "error": {"code": "server_error", "message": "Broke."}}
CHAT = {"id": "chat_1", "created": 1, "model": "m"}


def response(*output, **changes):
    return {"id": "resp_1", "object": "response", "created_at": 1, "status": "completed", "model": "m", "error": None, "incomplete_details": None, "output": list(output), "usage": USAGE, **changes}


def event(kind, **fields):
    return "data: " + json.dumps({"type": kind, "sequence_number": 1, **fields}, ensure_ascii=False) + "\n\n"


def delta(text):
    return event("response.output_text.delta", item_id="msg_1", output_index=0, content_index=0, delta=text)


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("TENSORAI_API_KEY", "test-key")
    monkeypatch.delenv("TENSORAI_BASE_URL", raising=False)
    # Someone who also uses OpenAI has these set. None may ever be sent.
    for name in ("API_KEY", "ORG_ID", "PROJECT_ID", "CUSTOM_HEADERS"):
        monkeypatch.setenv(f"OPENAI_{name}", "X-Secret: theirs")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:1/theirs")


class Both:
    """Runs a call on one of the two clients and waits for the result, so every test covers both."""

    def __init__(self, kind, server):
        self.kind, self.server, self.runner = kind, server, asyncio.Runner()

    def client(self, **options):
        return self.kind(**{"base_url": self.server.url, **options})

    def wait(self, value):
        async def run():
            return await value

        return self.runner.run(run()) if inspect.isawaitable(value) else value

    def ask(self, client=None, **params):
        return self.wait((client or self.client()).responses.create(**{"model": "m", "input": "Hello", **params}))

    def all(self, stream):
        """The events, and the error that ended them if there was one."""
        events = []

        async def run():
            async for item in stream:
                events.append(item)

        try:
            if hasattr(stream, "__aiter__"):
                self.runner.run(run())
            else:
                events.extend(iter(lambda: next(stream), object()))
        except TensorAIError as error:
            return events, error
        except StopIteration:
            pass
        return events, None


@pytest.fixture(params=[TensorAI, AsyncTensorAI])
def both(request, server):
    both = Both(request.param, server)
    yield both
    both.runner.close()


def test_answer(both, server):
    server.reply(json.dumps(response({"id": "rs_1", "type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "Hmm"}]}, MESSAGE)))
    answer = both.ask(reasoning={"effort": "high"}, extra_body={"top_k": 5})
    assert answer.output_text == "Hello 🌊"
    assert answer.output[0].content[0].text == "Hmm"
    assert answer.usage.output_tokens_details.reasoning_tokens == 3

    method, path, headers, body = server.sent[0]
    assert (method, path) == ("POST", "/v1/responses")
    assert headers["authorization"] == "Bearer test-key"
    assert headers["user-agent"] == f"tensorai-python/{tensorai.__version__}"
    assert body == {"model": "m", "input": "Hello", "reasoning": {"effort": "high"}, "top_k": 5}
    assert not [name for name, value in headers.items() if name.startswith("openai") or "theirs" in value]


def test_stream(both, server):
    odd = event("response.new_kind", delta={"a": 1})
    server.reply(": keep-alive\n\nevent: x\r\n" + delta("Hello ") + delta("🌊") + odd + event("response.completed", response=response(MESSAGE)))
    events, error = both.all(both.ask(stream=True))
    assert error is None
    assert "".join(e.delta for e in events if e.type == "response.output_text.delta") == "Hello 🌊"
    assert events[-1].response.output_text == "Hello 🌊"
    assert server.sent[0][3]["stream"] is True


def test_local_engines(both, server):
    # Some servers leave these details out.
    text = {"type": "output_text", "text": "Hi", "annotations": [], "logprobs": None}
    usage = {"input_tokens": 5, "input_tokens_details": {}, "output_tokens": 7, "total_tokens": 12}
    end = response({**MESSAGE, "content": [text]}, usage=usage)
    start = {"type": "response.created", "response": {"id": "r", "object": "response", "status": "in_progress"}}
    server.reply("".join(f"data: {json.dumps(e)}\n\n" for e in (start, {"type": "response.completed", "response": end})))
    events, error = both.all(both.ask(stream=True))
    assert error is None
    assert events[0].response.output_text == ""
    assert events[1].response.output_text == "Hi"
    assert events[1].response.output[0].content[0].logprobs == []


def test_function_call(both, server):
    call = {"id": "fc_1", "type": "function_call", "status": "completed", "call_id": "call_1", "name": "get_weather", "arguments": '{"city":"Paris"}', "their_own": 1}
    server.reply(json.dumps(response(call)), json.dumps(response(MESSAGE)))
    question = {"role": "user", "content": "Weather?"}
    answer = both.ask(input=[question], tools=[{"type": "function", "name": "get_weather", "parameters": {}, "strict": True}])
    assert (answer.output[0].name, json.loads(answer.output[0].arguments)) == ("get_weather", {"city": "Paris"})
    result = {"type": "function_call_output", "call_id": "call_1", "output": "Sunny"}
    both.ask(input=[question, *answer.output, result])
    assert server.sent[1][3]["input"] == [question, call, result]


def test_web_search(both, server):
    source = {"type": "url_citation", "start_index": 0, "end_index": 4, "url": "https://nasa.gov", "title": "NASA"}
    search = {"id": "ws_1", "type": "web_search_call", "status": "completed", "action": {"type": "search"}}
    server.reply(json.dumps(response(search, {"type": "a_new_kind", "status": 7}, {**MESSAGE, "content": [{**TEXT, "annotations": [source]}]})))
    output = both.ask(tools=[{"type": "web_search"}]).output
    assert [item.type for item in output] == ["web_search_call", "a_new_kind", "message"]
    assert output[2].content[0].annotations[0].url == "https://nasa.gov"


def test_chat(both, server):
    call = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    chunks = [{"object": "chat.completion.chunk", **CHAT, "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]} for text in ("Hello", " 🌊")]
    server.reply(
        json.dumps({"object": "chat.completion", **CHAT, "choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": "tool_calls"}]}),
        "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n",
    )
    chat, messages = both.client().chat.completions, [{"role": "user", "content": "Hello"}]
    assert both.wait(chat.create(model="m", messages=messages)).choices[0].message.tool_calls[0].function.name == "f"
    assert server.sent[0][1] == "/v1/chat/completions"
    events, error = both.all(both.wait(chat.create(model="m", messages=messages, stream=True)))
    assert error is None and "".join(e.choices[0].delta.content for e in events) == "Hello 🌊"


def model(status, progress=0, error=None):
    """A model as oLLM describes it."""
    return json.dumps({
        "id": "qwen3.5:4b@fp8", "object": "model", "created": 1, "owned_by": "Alibaba", "status": status, "progress": progress, "error": error,
        "bytes": 200, "downloaded_bytes": progress * 2, "memory_bytes": 300, "versions": ["bf16", "fp8"],
        "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]}, "capabilities": ["tools"],
    })  # fmt: skip


def test_manage(both, server):
    client, name = both.client(), "qwen3.5:4b@fp8"
    about = {
        "object": "server", "version": "0.9.0", "started_at": 1, "model": None, "disk": {"free_bytes": 9, "models_bytes": 8},
        "devices": [{"id": "cuda:0", "name": "A40", "memory_bytes": 48, "free_memory_bytes": 47}],
    }  # fmt: skip
    deleted = json.dumps({"id": name, "object": "model", "deleted": True})
    server.reply(f'{{"object":"list","data":[{model("available")}]}}', model("downloading"), model("loading", 100), model("downloaded", 100), deleted, json.dumps(about))
    (first,) = both.wait(client.models.list(include_available=True, capability="tools"))
    assert (first.status, first.architecture.input_modalities, first.capabilities) == ("available", ["text", "image"], ["tools"])
    assert both.wait(client.models.download(name)).status == "downloading"
    assert both.wait(client.models.load(name)).status == "loading"
    assert both.wait(client.models.unload(name)).bytes == 200
    both.wait(client.models.delete(name))
    answer = both.wait(client.server())
    assert (answer.version, answer.model, answer.devices[0].free_memory_bytes, answer.disk.models_bytes) == ("0.9.0", None, 47, 8)
    assert server.sent[1][3] == {"model": name}
    path = "/v1/models/qwen3.5%3A4b%40fp8"
    assert [sent[:2] for sent in server.sent] == [
        ("GET", "/v1/models?include_available=true&capability=tools"), ("POST", "/v1/models"), ("POST", f"{path}/load"), ("POST", f"{path}/unload"), ("DELETE", path), ("GET", "/v1/server"),
    ]  # fmt: skip


@pytest.mark.parametrize(("last", "code"), [
    (model("downloaded", 100), None),
    (model("failed", 50, "no space"), "download_failed"),
    (model("downloaded", 100, "too large"), "load_failed"),
    (model("available"), "download_stopped"),
])  # fmt: skip
def test_watch(both, server, monkeypatch, last, code):
    monkeypatch.setattr("tensorai._shared.Progress.every", 0.001)
    half = model("downloading", 50)
    server.reply(model("queued"), half, half, last)
    seen, error = both.all(both.client().models.watch("qwen3.5:4b@fp8"))
    end = json.loads(last)
    assert [(m.status, m.progress) for m in seen] == [("queued", 0), ("downloading", 50), (end["status"], end["progress"])]
    assert (error and error.code) == code


def test_watch_on_other_servers(both, server):
    """They say nothing about the status, so there is nothing to wait for."""
    server.reply(json.dumps({"id": "m", "object": "model", "created": 1, "owned_by": "us"}))
    seen, error = both.all(both.client().models.watch("m"))
    assert len(seen) == 1 and error is None


def test_image_url():
    assert tensorai.image_url(b"\x89PNG\r\n\x1a\n") == "data:image/png;base64,iVBORw0KGgo="
    assert tensorai.image_url(b"\xff\xd8\xff").startswith("data:image/jpeg;")


def test_models(both, server):
    model = {"id": "a/b", "object": "model", "created": 1, "owned_by": "us"}
    server.reply(json.dumps({"object": "list", "data": [model]}), json.dumps(model))
    client = both.client()
    assert [m.id for m in both.wait(client.models.list())] == ["a/b"]
    assert both.wait(client.models.get("a/b")).owned_by == "us"
    assert server.sent[1][1] == "/v1/models/a%2Fb"


def test_retries(both, server):
    busy = (429, '{"error":{"message":"Slow down.","type":"x","code":"rate_limit_exceeded","param":null}}')
    server.reply(busy, (503, "oops"), json.dumps(response(MESSAGE)))
    assert both.ask().output_text == "Hello 🌊"
    assert len(server.sent) == 3
    server.reply(busy)
    with pytest.raises(TensorAIError, match="Slow down.") as error:
        both.ask()
    assert (error.value.status, error.value.code, len(server.sent)) == (429, "rate_limit_exceeded", 3)


def test_errors(both, server):
    server.reply((400, '{"error":{"message":"Bad.","type":"x","code":"invalid_value","param":"input"}}'))
    with pytest.raises(TensorAIError) as error:
        both.ask(stream=True)
    assert (error.value.status, error.value.code, error.value.param, len(server.sent)) == (400, "invalid_value", "input", 1)
    server.reply((404, "page not found"))
    with pytest.raises(TensorAIError, match="page not found"):
        both.ask()
    with pytest.raises(TensorAIError) as error:
        both.ask(both.client(base_url="http://127.0.0.1:1", max_retries=0))
    assert error.value.code == "connection_failed"


def test_timeout(both, server):
    server.reply(" " * 50 + "{}")
    server.http.RequestHandlerClass.answer, answer = (lambda self: asyncio.run(asyncio.sleep(1))), server.http.RequestHandlerClass.answer
    server.http.RequestHandlerClass.do_POST = server.http.RequestHandlerClass.answer
    with pytest.raises(TensorAIError) as error:
        both.ask(both.client(timeout=0.05))
    assert error.value.code == "timeout"


# Whatever breaks the spec is an error, and never an empty answer.
@pytest.mark.parametrize(
    ("reply", "problem"),
    [
        ("<html>", "it isn't JSON"),
        ("[]", "the answer should be an object"),
        (json.dumps(response({**MESSAGE, "content": [{"type": "output_text", "annotations": [], "logprobs": []}]})), r"output\[0\].content\[0\].text is missing"),
        (json.dumps(response({**MESSAGE, "content": [{**TEXT, "text": 7}]})), r"output\[0\].content\[0\].text should be text"),
        (json.dumps(response(usage={**USAGE, "total_tokens": "12"})), "usage.total_tokens should be a number"),
        ('{"id":"r","object":"response","created_at":1,"model":"m"}', "output is missing"),
    ],
)
def test_broken_answers(both, server, reply, problem):
    server.reply(reply)
    with pytest.raises(TensorAIError, match=problem) as error:
        both.ask()
    assert error.value.code == "invalid_response"


def test_failed_answer(both, server):
    server.reply(json.dumps(FAILED))
    with pytest.raises(TensorAIError, match="Broke.") as error:
        both.ask()
    assert error.value.code == "server_error"


@pytest.mark.parametrize(
    ("end", "code"),
    [
        ("", "stream_ended"),
        (event("response.failed", response=FAILED), "server_error"),
        (event("error", code="x", message="Broke.", param=None), "x"),
        ('data: {"error":{"message":"Broke.","code":"y"}}\n\n', "y"),
        (event("response.output_text.delta"), "invalid_response"),
    ],
)
def test_broken_streams(both, server, end, code):
    server.reply(delta("Hel") + end)
    events, error = both.all(both.ask(stream=True))
    assert events[0].delta == "Hel"
    assert error.code == code


def test_keeps_connections(both, server):
    server.reply(json.dumps(response(MESSAGE)))
    client = both.client()
    for _ in range(3):
        both.ask(client)
        assert len(client._idle) == 1
    both.wait(client.close())
    assert not client._idle


@pytest.mark.parametrize(("path", "want"), [("", "/v1/models"), ("/", "/v1/models"), ("/v1/", "/v1/models"), ("/my/api", "/my/api/models")])
def test_address(both, server, monkeypatch, path, want):
    monkeypatch.delenv("TENSORAI_API_KEY")
    monkeypatch.setenv("TENSORAI_BASE_URL", server.url + path)
    server.reply('{"object":"list","data":[]}')
    assert both.wait(both.kind().models.list()) == []
    assert server.sent[0][1] == want
    assert "authorization" not in server.sent[0][2]  # A local engine needs no key.


def test_settings(monkeypatch):
    with pytest.raises(TensorAIError, match="http://localhost:8000/v1"):
        TensorAI(base_url="localhost:8000")
    with pytest.raises(TensorAIError, match="plain characters"):
        TensorAI(headers={"X": "a\r\nb"})
    monkeypatch.delenv("TENSORAI_API_KEY")
    assert TensorAI().base_url == "http://localhost:8000/v1"
