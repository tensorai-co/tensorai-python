"""The Python library for the TensorAI API.

The API follows the OpenAI API specification, so this library also works with any other server that
does, such as vLLM or llama.cpp. It uses only Python's standard library.

    from tensorai import TensorAI

    client = TensorAI()  # reads TENSORAI_API_KEY
    response = client.responses.create(model="qwen3.5-9b", input="Hello")
    print(response.output_text)
"""

from ._async import AsyncStream, AsyncTensorAI
from ._shared import TensorAIError, __version__
from ._sync import Stream, TensorAI
from ._types import ChatChunk, ChatCompletion, Content, Item, Model, Response, ResponseEvent, ToolCall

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
    "Stream",
    "TensorAI",
    "TensorAIError",
    "ToolCall",
    "__version__",
]
