# TensorAI Python

The Python library for [oLLM](https://github.com/tensorai-co/ollm), TensorAI's server for open models. Ask models, and download, load and delete them, on your own server.

> **Coming soon:** the TensorAI platform, where we run the models for you, serverless or on dedicated GPUs. This library will work with it too. Today, it works with oLLM on your own server.

## What you need

- **A Linux server with at least one GPU.** More GPU memory means larger models. oLLM lists the [supported GPUs](https://github.com/tensorai-co/ollm#install).
- **Python 3.11 or newer**, on the computer that runs your code. That can be a different one.

## Get started

**1. Install oLLM** on the server, and download a model:

```bash
curl -fsSL https://tensorai-co.github.io/ollm/install.sh | sh
ollm add gemma4:e4b
```

This model takes 16 GB of GPU memory. For a smaller GPU, add `gemma4:e4b@q4_0`. The code below stays the same.

**2. Make an API key**, and start the server:

```bash
ollm key add my-app --scopes all
ollm serve
```

The key is shown once. With `all`, it can do everything in this README, and that includes deleting models. For an app that only asks questions, leave out `--scopes all`.

**3. Add the library** to your project, and set the key. It isn't on PyPI yet, so this installs it from GitHub:

```bash
pip install git+https://github.com/tensorai-co/tensorai-python
export TENSORAI_API_KEY="sk-ollm-..."
```

With uv, use `uv add git+https://github.com/tensorai-co/tensorai-python`.

**4. Ask a question:**

```python
from tensorai import TensorAI

client = TensorAI()

response = client.responses.create(model="gemma4:e4b", input="Write a haiku about the sea.")
print(response.output_text)
```

Some models, such as `qwen3.5:4b`, think before they answer, and that can take a minute. `reasoning={"effort": "none"}` turns it off for a quick answer, and `high` makes it think as long as it needs.

## Use a server somewhere else

The client looks for oLLM on the same computer, at `http://localhost:8000/v1`. For another one, set `TENSORAI_BASE_URL`, or give the client the address:

```python
client = TensorAI(base_url="https://gpu.example.com/v1")
```

The server has to listen on the network for that. oLLM's README shows how, [with HTTPS](https://github.com/tensorai-co/ollm#https), so that nobody can read your key on the way.

## Stream the answer

```python
for event in client.responses.create(model="gemma4:e4b", input="Tell me a story.", stream=True):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
```

`AsyncTensorAI` does the same, and everything else here, for async code.

## Show it a picture

Models that can read pictures take PNG, JPEG, WebP and GIF files:

```python
from pathlib import Path
from tensorai import image_url

picture = image_url(Path("cat.jpg").read_bytes())
response = client.responses.create(
    model="gemma4:e4b",
    input=[
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "What is this?"},
                {"type": "input_image", "image_url": picture},
            ],
        }
    ],
)
```

In a chat, the parts are `{"type": "text", "text": ...}` and `{"type": "image_url", "image_url": {"url": picture}}`.

## Manage models

Download a model, and follow the progress:

```python
client.models.download("qwen3.5:4b")
for model in client.models.watch("qwen3.5:4b"):
    print(model.status, model.progress, "%")
```

| | |
|---|---|
| `models.list()` | The models that requests can use |
| `models.list(include_available=True)` | All models that oLLM has. `capability="tools"` shows only those that can do something |
| `models.get(id)` | One model, with its status, size and what it can do |
| `models.download(id)` | Starts a download, which goes on without you |
| `models.watch(id)` | Follows a download or a load until it's done |
| `models.load(id)` | Puts a model on the GPU, in place of the one that's there. You don't have to: `ollm serve` loads what a request needs |
| `models.unload(id)` | Frees the GPU |
| `models.delete(id)` | Deletes a model, or stops its download |
| `server()` | oLLM's version, the GPU and the disk |

## What works

- **Responses**, with streaming, thinking, function calling, JSON and pictures
- **Chat completions**, with the same
- **Models**: list, download, watch, load, unload and delete

Responses, chat completions and the model list follow the OpenAI API specification, so they also work with any other server that does. Your key is sent to the address you set, so only use servers you trust. Web search is in the library as well, but oLLM can't search the web.

Failed requests give a `TensorAIError`, with a `status` and a `code`. If a key may not do something, the status is 403 and the message names the scope that's missing. An answer that breaks the specification is an error too, so you never get half of one. You can also change `timeout`, `max_retries` and `headers`, and send options that only your server has with `extra_body`.

It uses no other packages. It's TensorAI's own library, not a fork of OpenAI's, and it never reads your `OPENAI_` settings.

## Test

```bash
pip install -e . pytest
pytest
```

To test against a real model, start oLLM and set its address. A key needs the scope `all` here:

```bash
TENSORAI_BASE_URL=http://localhost:8000/v1 pytest tests/test_e2e.py
```

This loads and unloads the first model of the server, so don't use one that others need.

## License

MIT
