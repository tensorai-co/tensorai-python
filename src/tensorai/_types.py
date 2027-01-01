"""What you send and what you get back, with the names the OpenAI API specification uses."""

from typing import Any, Literal, Required, TypedDict, get_args, get_origin, get_type_hints

Effort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class Reasoning(TypedDict, total=False):
    effort: Effort
    summary: Literal["auto", "concise", "detailed"]


class CommonParams(TypedDict, total=False):
    """The options both endpoints have."""

    model: Required[str]
    tools: list[Any]
    tool_choice: Any
    parallel_tool_calls: bool
    temperature: float
    top_p: float
    top_logprobs: int
    metadata: dict[str, str]
    store: bool
    extra_body: dict[str, Any]
    """Options that only your server has."""


class ResponseParams(CommonParams, total=False):
    input: Required[Any]
    """Text, or a list of items to continue a conversation or return a function's result."""
    instructions: str
    max_output_tokens: int
    max_tool_calls: int
    reasoning: Reasoning
    text: dict[str, Any]
    include: list[str]


class ChatParams(CommonParams, total=False):
    messages: Required[list[Any]]
    reasoning_effort: Effort
    max_completion_tokens: int
    response_format: dict[str, Any]
    web_search_options: dict[str, Any]
    presence_penalty: float
    frequency_penalty: float
    logit_bias: dict[str, float]
    logprobs: bool
    seed: int
    stop: str | list[str]
    stream_options: dict[str, bool]


class Object:
    """A part of an answer. Its fields are attributes, including any the spec doesn't have.

    A field the spec allows to be missing is None, "" or [].
    """

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data
        hints = _hints(type(self))
        for name, hint in hints.items():
            if name not in data and not hasattr(type(self), name):
                setattr(self, name, [] if get_origin(hint) is list else None)
        for name, value in data.items():
            if not hasattr(Object, name) and not isinstance(getattr(type(self), name, None), property):
                hint = hints.get(name)
                setattr(self, name, [] if value is None and get_origin(hint) is list else _wrap(value, hint))

    def to_dict(self) -> dict[str, Any]:
        """The JSON it came from."""
        return self._data

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._data})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Object) and self._data == other._data

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"{type(self).__name__} has no '{name}'")


_known: dict[type, dict[str, Any]] = {}


def _hints(kind: type) -> dict[str, Any]:
    if kind not in _known:
        _known[kind] = get_type_hints(kind)
    return _known[kind]


def _wrap(value: Any, hint: Any) -> Any:
    if isinstance(value, list):
        inner = next(iter(get_args(hint)), None) if get_origin(hint) is list else None
        return [_wrap(item, inner) for item in value]
    if isinstance(value, dict):
        kinds = [k for k in (hint, *get_args(hint)) if isinstance(k, type) and issubclass(k, Object)]
        return (kinds[0] if kinds else Object)(value)
    return value


class Annotation(Object):
    """A source for part of the text, when its type is url_citation."""

    type: str
    url: str = ""
    title: str = ""
    start_index: int = 0
    end_index: int = 0


class Logprob(Object):
    token: str
    logprob: float
    top_logprobs: "list[Logprob]"


class Content(Object):
    """A part of a message. Its type is output_text, refusal or reasoning_text."""

    type: str
    text: str = ""
    refusal: str = ""
    annotations: list[Annotation]
    logprobs: list[Logprob]


class Item(Object):
    """One step of an answer. Its type says which fields it has: message, reasoning, function_call or web_search_call."""

    type: str
    id: str = ""
    status: str = ""
    role: str = ""
    content: list[Content]
    summary: list[Content]
    call_id: str = ""
    name: str = ""
    arguments: str = ""


class InputTokensDetails(Object):
    cached_tokens: int = 0


class OutputTokensDetails(Object):
    reasoning_tokens: int = 0


class ResponseUsage(Object):
    input_tokens: int
    input_tokens_details: InputTokensDetails
    output_tokens: int
    output_tokens_details: OutputTokensDetails
    total_tokens: int


class ResponseError(Object):
    code: str
    message: str


class IncompleteDetails(Object):
    reason: str = ""


class Response(Object):
    id: str
    created_at: float
    status: str = ""
    model: str
    output: list[Item]
    usage: ResponseUsage | None
    error: ResponseError | None
    incomplete_details: IncompleteDetails | None

    @property
    def output_text(self) -> str:
        """The answer as plain text, without thinking or calls."""
        parts = [part for item in self.output if item.type == "message" for part in item.content]
        return "".join(part.text for part in parts if part.type == "output_text")


class ResponseEvent(Object):
    """One step of a streamed answer. The type with the answer's text is response.output_text.delta."""

    type: str
    sequence_number: int
    delta: str = ""
    text: str = ""
    arguments: str = ""
    item_id: str = ""
    output_index: int = 0
    content_index: int = 0
    item: Item | None
    response: Response | None


class Function(Object):
    name: str = ""
    arguments: str = ""


class ToolCall(Object):
    """A function the model wants called. In a stream, join the arguments of the parts that share an index."""

    index: int = 0
    id: str = ""
    type: str = ""
    function: Function


class Message(Object):
    role: str = ""
    content: str | None
    reasoning_content: str | None
    """What the model thought, from servers such as oLLM."""
    refusal: str | None
    tool_calls: list[ToolCall]
    annotations: list[Any]


class ChatLogprobs(Object):
    content: list[Logprob]


class Choice(Object):
    index: int
    message: Message
    finish_reason: str
    logprobs: ChatLogprobs | None


class CompletionTokensDetails(Object):
    reasoning_tokens: int = 0


class ChatUsage(Object):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    completion_tokens_details: CompletionTokensDetails | None


class ChatCompletion(Object):
    id: str
    created: int
    model: str
    choices: list[Choice]
    usage: ChatUsage | None


class ChunkChoice(Object):
    index: int
    delta: Message
    finish_reason: str | None
    logprobs: ChatLogprobs | None


class ChatChunk(Object):
    """One part of a streamed answer. choices is empty in the one that only has the usage."""

    id: str
    created: int
    model: str
    choices: list[ChunkChoice]
    usage: ChatUsage | None


class Architecture(Object):
    """What a model reads and writes, such as "text" and "image"."""

    input_modalities: list[str]
    output_modalities: list[str]


class Model(Object):
    """One model. Everything after owned_by is only there if the server is oLLM."""

    id: str
    """Such as "qwen3.5:4b@q4_k_m"."""
    created: int
    owned_by: str
    status: str = ""
    """available, queued, downloading, failed, downloaded, loading or loaded."""
    progress: int = 0
    """How much is downloaded, in percent."""
    error: str | None
    """Why the last download or loading failed."""
    bytes: int = 0
    """The size of the download."""
    downloaded_bytes: int = 0
    memory_bytes: int = 0
    """What its weights take on the GPU."""
    versions: list[str]
    capabilities: list[str]
    """Such as "tools" and "reasoning"."""
    architecture: Architecture | None


class Device(Object):
    """A GPU."""

    id: str
    """Such as "cuda:0"."""
    name: str
    memory_bytes: int = 0
    free_memory_bytes: int = 0


class Disk(Object):
    """The disk with the models."""

    free_bytes: int | None
    models_bytes: int


class Server(Object):
    """What oLLM says about itself and its computer."""

    version: str
    started_at: int
    model: str | None
    """The loaded model."""
    devices: list[Device]
    """The GPU, or nothing if models run on the CPU."""
    disk: Disk
