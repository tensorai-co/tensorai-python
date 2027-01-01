"""These talk to a real server, such as oLLM. The README shows how to start one:

TENSORAI_BASE_URL=http://localhost:8000/v1 pytest tests/test_e2e.py
"""

import asyncio
import base64
import json
import os

import pytest

from tensorai import AsyncTensorAI, TensorAI, TensorAIError, image_url

pytestmark = pytest.mark.skipif("TENSORAI_BASE_URL" not in os.environ, reason="set TENSORAI_BASE_URL to run these")
RED = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAT0lEQVR42u3PQQkAAAgEsItw/dMZxQi+hcEKLNO+FgEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQGBywLQTQDx3uY1cQAAAABJRU5ErkJggg==")
"""A red square, as a PNG file"""
CITY = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": False}


@pytest.fixture(scope="module")
def client():
    return TensorAI()


@pytest.fixture(scope="module")
def about(client):
    return client.models.list()[0]


@pytest.fixture(scope="module")
def model(about):
    return about.id


def test_answer(client, model):
    response = client.responses.create(model=model, input="Say hello.")
    assert response.output_text and response.usage.output_tokens


def test_stream(client, model):
    events = list(client.responses.create(model=model, input="Count to five.", stream=True))
    text = "".join(e.delta for e in events if e.type == "response.output_text.delta")
    assert text and text == events[-1].response.output_text


def test_thinking(client, about):
    if about.status and "reasoning" not in about.capabilities:
        pytest.skip("this model can't think")
    response = client.responses.create(model=about.id, input="How many times does the letter r appear in strawberry raspberry?", reasoning={"effort": "high"})
    assert response.output[0].type == "reasoning" and response.output[0].content[0].text
    assert response.output_text
    if about.status:  # Only oLLM's chat is sure to have it.
        messages = [{"role": "user", "content": "How many times does the letter r appear in strawberry raspberry?"}]
        assert client.chat.completions.create(model=about.id, messages=messages, reasoning_effort="high").choices[0].message.reasoning_content
        chunks = client.chat.completions.create(model=about.id, messages=messages, reasoning_effort="high", stream=True)
        assert "".join(choice.delta.reasoning_content or "" for chunk in chunks for choice in chunk.choices)


def test_picture(client, about):
    if not about.architecture or "image" not in about.architecture.input_modalities:
        pytest.skip("only for models on oLLM that can see")
    question, picture = "Which color is this? One word.", image_url(RED)
    content = [{"type": "input_text", "text": question}, {"type": "input_image", "image_url": picture}]
    assert "red" in client.responses.create(model=about.id, input=[{"role": "user", "content": content}]).output_text.lower()
    parts = [{"type": "text", "text": question}, {"type": "image_url", "image_url": {"url": picture}}]
    answer = client.chat.completions.create(model=about.id, messages=[{"role": "user", "content": parts}])
    assert "red" in answer.choices[0].message.content.lower()


def test_manage(client, about):
    if not about.status:
        pytest.skip("only oLLM can do this")
    server = client.server()
    assert server.version and server.disk.models_bytes
    assert len(client.models.list(include_available=True)) > len(client.models.list())
    client.models.load(about.id)
    assert list(client.models.watch(about.id))[-1].status == "loaded"
    with pytest.raises(TensorAIError) as error:
        client.models.delete(about.id)
    assert error.value.code == "model_in_use"
    assert client.models.unload(about.id).status == "downloaded"


def test_function_call(client, model):
    tools = [{"type": "function", "name": "get_weather", "description": "Gets the weather in a city.", "parameters": CITY, "strict": True}]
    question = {"role": "user", "content": "What's the weather in Paris? Use the tool."}
    response = client.responses.create(model=model, input=[question], tools=tools)
    call = next(item for item in response.output if item.type == "function_call")
    assert call.name == "get_weather" and json.loads(call.arguments)["city"]
    result = {"type": "function_call_output", "call_id": call.call_id, "output": "Sunny, 21 degrees"}
    assert client.responses.create(model=model, input=[question, *response.output, result], tools=tools).output_text


def test_json(client, model):
    text = {"format": {"type": "json_schema", "name": "city", "schema": CITY, "strict": True}}
    response = client.responses.create(model=model, input="What is the capital of France?", text=text)
    assert json.loads(response.output_text)["city"]


def test_chat(client, model):
    messages = [{"role": "user", "content": "Say hello."}]
    assert client.chat.completions.create(model=model, messages=messages).choices[0].message.content
    chunks = client.chat.completions.create(model=model, messages=messages, stream=True)
    assert "".join(choice.delta.content or "" for chunk in chunks for choice in chunk.choices)


def test_unknown_model(client):
    with pytest.raises(TensorAIError) as error:
        client.models.get("no-such-model")
    assert error.value.status == 404


def test_async(model):
    async def run():
        async with AsyncTensorAI() as client:
            answers = await asyncio.gather(*(client.responses.create(model=model, input="Say hello.") for _ in range(3)))
            events = [event async for event in await client.responses.create(model=model, input="Say hello.", stream=True)]
            return [*(answer.output_text for answer in answers), events[-1].response.output_text]

    assert all(asyncio.run(run()))
