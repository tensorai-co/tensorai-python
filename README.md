# TensorAI Python

The Python library for the [TensorAI](https://tensorai.co) API. It also works with your own server, or an engine on your computer.

```bash
pip install git+https://github.com/tensorai-co/tensorai-python
```

This installs it from GitHub, because it isn't on PyPI yet. With uv, use `uv add git+https://github.com/tensorai-co/tensorai-python`.

Get a key from your TensorAI dashboard, then set it:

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

`AsyncTensorAI` does the same for async code.

## Use any server

The API follows the OpenAI API specification, and so do engines such as [vLLM](https://docs.vllm.ai) and [llama.cpp](https://github.com/ggml-org/llama.cpp). Give the client an address, with any domain and port:

```python
client = TensorAI(base_url="http://localhost:8000/v1")
```

Or set `TENSORAI_BASE_URL`. A local engine needs no key. If you've set one, it's sent to that address, so only use servers you trust.

## What works

- **Responses**, with streaming, thinking, function calling, JSON and web search
- **Chat completions**, with streaming, thinking, function calling and JSON
- **The model list**

Failed requests give `TensorAIError`, with a `status` and a `code`. An answer that breaks the specification is an error too, so you never get half of one. You can also change `timeout`, `max_retries` and `headers`, and send options that only your server has with `extra_body`. The [docs](https://tensorai.co/docs) cover the rest.

It needs Python 3.11 or newer. It uses no other packages. It's TensorAI's own library, not a fork of OpenAI's, and it never reads your `OPENAI_` settings.

## Test

```bash
pip install -e . pytest
pytest
```

To test against a real model, start one with vLLM. This needs Linux and an NVIDIA GPU:

```bash
pip install vllm
vllm serve Qwen/Qwen3.5-2B --max-model-len 8192 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml
```

On other computers, use llama.cpp:

```bash
llama-server -hf unsloth/Qwen3.5-2B-GGUF --port 8000 --jinja --ctx-size 32768 --reasoning-budget 400
```

Then, in another terminal:

```bash
TENSORAI_BASE_URL=http://localhost:8000/v1 pytest tests/test_e2e.py
```

## License

MIT
