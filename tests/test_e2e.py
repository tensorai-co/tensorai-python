"""These talk to a real server, such as vLLM. The README shows how to start one:

TENSORAI_BASE_URL=http://localhost:8000/v1 pytest tests/test_e2e.py
"""

import asyncio
import json
import os

import pytest

from tensorai import AsyncTensorAI, TensorAI, TensorAIError

pytestmark = pytest.mark.skipif("TENSORAI_BASE_URL" not in os.environ, reason="set TENSORAI_BASE_URL to run these")
CITY = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": False}


@pytest.fixture(scope="module")
def client():
    return TensorAI()


@pytest.fixture(scope="module")
def model(client):
    return client.models.list()[0].id


def test_answer(client, model):
    response = client.responses.create(model=model, input="Say hello.")
    assert response.output_text and response.usage.output_tokens


def test_stream(client, model):
    events = list(client.responses.create(model=model, input="Count to five.", stream=True))
    text = "".join(e.delta for e in events if e.type == "response.output_text.delta")
    assert text and text == events[-1].response.output_text


def test_thinking(client, model):
    # Qwen3.5's small models only think when asked to, with an option that isn't in the OpenAI spec.
    thinking = {"chat_template_kwargs": {"enable_thinking": True}}
    response = client.responses.create(model=model, input="What is 17 + 25?", extra_body=thinking)
    assert response.output[0].type == "reasoning" and response.output[0].content[0].text
    assert response.output_text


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
