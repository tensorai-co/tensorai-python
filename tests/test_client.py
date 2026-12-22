"""These tests talk to ../tensorai-test-server, which must be running."""

import asyncio
import json
import os
import urllib.request

import pytest
from pydantic import BaseModel

import tensorai
from tensorai import AsyncTensorAI, TensorAI

SERVER = os.environ.get("TEST_SERVER", "http://127.0.0.1:8787")
ANSWER = "Hello from TensorAI"
MODEL = "qwen3.5-9b"
WEATHER = {
    "type": "function",
    "name": "get_weather",
    "strict": True,
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": False},
}


class City(BaseModel):
    city: str
    population: int


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("TENSORAI_API_KEY", "test-key")
    monkeypatch.setenv("TENSORAI_BASE_URL", f"{SERVER}/v1")
    # Someone who also uses OpenAI has these set. The test server refuses a request that carries any of them.
    monkeypatch.setenv("OPENAI_API_KEY", "key-theirs")
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "admin-theirs")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-theirs")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "project-theirs")
    monkeypatch.setenv("OPENAI_WEBHOOK_SECRET", "secret-theirs")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Secret: header-theirs\nAuthorization: Bearer header-theirs")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:1/theirs")


def last():
    with urllib.request.urlopen(f"{SERVER}/_last") as response:
        return json.load(response)


def test_answer():
    assert TensorAI().responses.create(model=MODEL, input="Hello").output_text == ANSWER


def test_sends_only_our_settings():
    TensorAI().responses.create(model=MODEL, input="Hello")
    request = last()
    assert request["path"] == "/v1/responses"
    assert request["headers"]["authorization"] == "Bearer test-key"
    assert request["headers"]["user-agent"] == f"tensorai-python/{tensorai.__version__}"


def test_options_stay_ours():
    client = TensorAI(default_headers={"X-Mine": "yes"}).with_options(max_retries=5)
    client.responses.create(model=MODEL, input="Hello")
    assert client.max_retries == 5
    assert last()["headers"]["x-mine"] == "yes"


def test_stream():
    events = TensorAI().responses.create(model=MODEL, input="Hello", stream=True)
    assert "".join(e.delta for e in events if e.type == "response.output_text.delta") == ANSWER


def test_thinking():
    response = TensorAI().responses.create(model=MODEL, input="Hello", reasoning={"effort": "high"})
    assert [item.type for item in response.output] == ["reasoning", "message"]


def test_function_call():
    call = TensorAI().responses.create(model=MODEL, input="Weather?", tools=[WEATHER]).output[0]
    assert (call.name, json.loads(call.arguments)) == ("get_weather", {"city": "Paris"})


def test_json():
    assert TensorAI().responses.parse(model=MODEL, input="Paris", text_format=City).output_parsed == City(city="Paris", population=2100000)


def test_web_search():
    search, message = TensorAI().responses.create(model=MODEL, input="News?", tools=[{"type": "web_search"}]).output
    assert search.type == "web_search_call"
    assert message.content[0].annotations[0].url == "https://nasa.gov/news"


def test_chat():
    client, messages = TensorAI(), [{"role": "user", "content": "Hello"}]
    assert client.chat.completions.create(model=MODEL, messages=messages).choices[0].message.content == ANSWER
    chunks = client.chat.completions.create(model=MODEL, messages=messages, stream=True)
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == ANSWER


def test_models():
    assert MODEL in [m.id for m in TensorAI().models.list()]


def test_retries():
    assert TensorAI().responses.create(model=MODEL, input="busy").output_text == ANSWER


def test_errors(monkeypatch):
    with pytest.raises(tensorai.AuthenticationError) as error:
        TensorAI(api_key="wrong").models.list()
    assert error.value.code == "invalid_api_key"
    monkeypatch.delenv("TENSORAI_API_KEY")
    with pytest.raises(tensorai.TensorAIError, match="TENSORAI_API_KEY"):
        TensorAI()


def test_async():
    async def run():
        async with AsyncTensorAI() as client:
            text = (await client.responses.create(model=MODEL, input="Hello")).output_text
            events = await client.responses.create(model=MODEL, input="Hello", stream=True)
            return text, "".join([e.delta async for e in events if e.type == "response.output_text.delta"])

    assert asyncio.run(run()) == (ANSWER, ANSWER)
    assert last()["headers"]["authorization"] == "Bearer test-key"
