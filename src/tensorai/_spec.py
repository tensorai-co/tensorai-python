"""What an answer must contain, from the OpenAI API specification, and the check for it.

What oLLM adds is at the end.
"""

from typing import Any

# Each line is a shape and its fields:
#
#   name:kind     must be there
#   name:kind?    must be there, but may be null
#   name?:kind    may be missing or null
#
# A kind is string, number, any, or another shape. [kind] is a list. @ means the shape is named by
# the value's own type, and types that aren't listed here are let through.
#
# A few details that some servers leave out may be missing here, though the specification
# requires them. The answer is complete without them.
SHAPES = """
response id:string object:string created_at:number status?:string model:string output:[@] usage?:usage error?:failure incomplete_details?:any
message id:string role:string status:string content:[@]
output_text text:string annotations:[@] logprobs:[any]?
refusal refusal:string
reasoning id:string summary:[any] content?:[@]
function_call call_id:string name:string arguments:string
web_search_call id:string status:string action?:any
url_citation url:string title:string start_index:number end_index:number
usage input_tokens:number input_tokens_details:any output_tokens:number output_tokens_details?:any total_tokens:number
failure code:string message:string
event sequence_number?:number
start id:string object:string
response.created response:start
response.in_progress response:start
response.completed response:response
response.incomplete response:response
response.failed response:response
response.output_item.added output_index:number item:@
response.output_item.done output_index:number item:@
response.output_text.delta item_id:string output_index:number content_index:number delta:string
response.output_text.done item_id:string output_index:number content_index:number text:string
response.reasoning_text.delta item_id:string output_index:number content_index:number delta:string
response.function_call_arguments.delta item_id:string output_index:number delta:string
response.function_call_arguments.done item_id:string output_index:number arguments:string
error message:string code:string? param:string?
completion id:string object:string created:number model:string choices:[choice] usage?:chat_usage
choice index:number finish_reason:string message:chat_message
chat_message role:string content:string? reasoning_content?:string refusal?:string tool_calls?:[tool_call]
tool_call id:string type:string function:function
function name:string arguments:string
chat_usage prompt_tokens:number completion_tokens:number total_tokens:number
chunk id:string object:string created:number model:string choices:[chunk_choice] usage?:chat_usage
chunk_choice index:number delta:delta finish_reason?:string
delta content?:string reasoning_content?:string refusal?:string tool_calls?:[call_part]
call_part index:number id?:string function?:any
models object:string data:[model]
model id:string object:string created:number owned_by:string status?:string progress?:number error?:string bytes?:number downloaded_bytes?:number memory_bytes?:number versions?:[string] capabilities?:[string] architecture?:architecture
architecture input_modalities:[string] output_modalities:[string]
deleted id:string deleted:any
server version:string started_at:number model?:string devices:[device] disk:disk
device id:string name:string memory_bytes?:number free_memory_bytes?:number
disk free_bytes?:number models_bytes:number
"""

SPEC = {name: fields for name, *fields in map(str.split, SHAPES.strip().splitlines())}


def check(value: Any, kind: str, path: str = "") -> str:
    """Says what's wrong with a value, or "" if it has the right shape."""
    here = path or "the answer"
    if kind == "any":
        return ""
    if kind == "string":
        return "" if isinstance(value, str) else f"{here} should be text"
    if kind == "number":
        return "" if isinstance(value, (int, float)) and not isinstance(value, bool) else f"{here} should be a number"
    if kind.startswith("["):
        if not isinstance(value, list):
            return f"{here} should be a list"
        return next((p for i, item in enumerate(value) if (p := check(item, kind[1:-1], f"{path}[{i}]"))), "")
    if not isinstance(value, dict):
        return f"{here} should be an object"
    prefix = f"{path}." if path else ""
    fields = SPEC.get(kind, [])
    if kind in ("@", "event"):
        if not isinstance(value.get("type"), str):
            return f"{prefix}type should be text"
        fields = fields + SPEC.get(value["type"], [])
    for field in fields:
        name, inner = field.split(":")
        optional, nullable = name.endswith("?"), inner.endswith("?")
        name, inner = name.rstrip("?"), inner.rstrip("?")
        if name not in value and not optional:
            return f"{prefix}{name} is missing"
        if value.get(name) is None and (optional or nullable):
            continue
        if problem := check(value[name], inner, prefix + name):
            return problem
    return ""
