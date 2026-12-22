# TensorAI Python

The Python library for the [TensorAI](https://tensorai.co) API: open models, paid by the token.

> **Coming soon.** The TensorAI API isn't open yet and this library isn't released, so the steps below don't work yet.

```bash
pip install tensorai
```

Set your key, which the library finds by itself:

```bash
export TENSORAI_API_KEY="your-key"
```

## Ask a question

```python
from tensorai import TensorAI

client = TensorAI()

response = client.responses.create(model="qwen3.5-9b", input="Write a haiku about the sea.")
print(response.output_text)
```

## Stream the answer

```python
for event in client.responses.create(model="qwen3.5-9b", input="Tell me a story.", stream=True):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
```

`AsyncTensorAI` does the same for async code. Errors, such as `tensorai.RateLimitError`, are in the same package.

## What works

- **Responses**, with streaming, thinking, function calling, JSON and web search
- **Chat completions**, with streaming, thinking, function calling and JSON
- **The model list**

Anything else in the OpenAI format, such as images or embeddings, gives a "not found" error.

The [docs](https://tensorai.co/docs) cover each of these.

## Settings

| Variable | What it does |
|---|---|
| `TENSORAI_API_KEY` | Your key |
| `TENSORAI_BASE_URL` | Another address, for testing |

If you use OpenAI too, your key and settings in `OPENAI_` variables aren't used, and are never sent to TensorAI.

## About the OpenAI format

This is TensorAI's own library. It isn't a fork of OpenAI's, and OpenAI doesn't make or endorse it. The TensorAI API uses the OpenAI format, which many companies share, and this library sends its requests with the open-source [`openai`](https://pypi.org/project/openai/) package.

## Test

The tests talk to [tensorai-test-server](https://github.com/tensorai-co/tensorai-test-server), so they don't use a real key. Start it with `go run .` in its folder, then:

```bash
pytest
```

## License

Apache 2.0
