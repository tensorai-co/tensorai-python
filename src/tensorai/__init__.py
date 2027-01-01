"""The Python library for oLLM, TensorAI's server for open models.

It asks models, and it can also download, load and delete them. Asking follows the OpenAI API
specification, so that part works with any other server that does.
It uses only Python's standard library.

    from tensorai import TensorAI

    client = TensorAI()  # reads TENSORAI_API_KEY
    response = client.responses.create(model="gemma4:e4b", input="Hello")
    print(response.output_text)
"""

from ._async import AsyncStream, AsyncTensorAI
from ._shared import TensorAIError, __version__, image_url
from ._sync import Stream, TensorAI
from ._types import ChatChunk, ChatCompletion, Content, Item, Model, Response, ResponseEvent, Server, ToolCall

__all__ = [
    "AsyncStream",
    "AsyncTensorAI",
    "ChatChunk",
    "ChatCompletion",
    "Content",
    "Item",
    "Model",
    "Response",
    "ResponseEvent",
    "Server",
    "Stream",
    "TensorAI",
    "TensorAIError",
    "ToolCall",
    "__version__",
    "image_url",
]
