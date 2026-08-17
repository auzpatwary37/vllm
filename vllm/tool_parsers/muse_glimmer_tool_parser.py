# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Tool-call parser for the MuseGlimmer ATEM chat format.

The MuseGlimmer chat template emits assistant channels as

    to=self<|message|>...<|eom|>
    to=user<|message|>...<|eot|>
    to=<tool-name><|message|><atem:function_calls>...</atem:function_calls>

ATEM tool calls contain one or more ``<atem:invoke>`` blocks. Parameter
values use the type declared by the request's JSON schema: strings are kept
as-is, while structured and scalar values are converted to JSON values.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from typing import Any

import regex as re

from vllm.entrypoints.chat_utils import make_tool_call_id
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.engine.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import Tool, ToolParser

logger = init_logger(__name__)

MESSAGE_TOKEN = "<|message|>"
EOM_TOKEN = "<|eom|>"
EOT_TOKEN = "<|eot|>"

_ATEM_BLOCK_RE = re.compile(
    r"<atem:function_calls>(.*?)</atem:function_calls>",
    re.DOTALL,
)
_ATEM_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>',
    re.DOTALL,
)
_ATEM_PARAMETER_RE = re.compile(
    r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>',
    re.DOTALL,
)
_CHANNEL_HEADER_RE = re.compile(
    r"(?:<\|start\|>assistant)?[ \t]*"
    r"(?:to=(?P<recipient>[A-Za-z_][\w.\-]*))?<\|message\|>"
)
_CHANNEL_END_RE = re.compile(r"<\|eom\|>|<\|eot\|>")
_BARE_CHANNEL_RE = re.compile(
    r"^(?:<\|start\|>assistant)?[ \t]*"
    r"to=([A-Za-z_][A-Za-z0-9_.\-]*)"
    r"(?:<\|message\|>)?(.*)$",
    re.DOTALL,
)
_PARTIAL_CHANNEL_RE = re.compile(r"^[ \t]*(?:t|to(?:=(?:[A-Za-z_][\w.\-]*)?)?)$")
_STRUCTURAL_MARKERS = (
    EOM_TOKEN,
    EOT_TOKEN,
    "<|start|>",
    MESSAGE_TOKEN,
    "<atem:function_calls>",
)
_OPEN_TAIL_CHANNEL_RE = re.compile(r"[^\S\n]+(?:t|to|to=(?:[A-Za-z_][\w.\-]*)?)$")


def _is_partial_channel(text: str) -> bool:
    stripped = text.lstrip()
    assistant_prefix = "<|start|>assistant"
    if assistant_prefix.startswith(stripped):
        return True
    if stripped.startswith(assistant_prefix):
        stripped = stripped[len(assistant_prefix) :].lstrip()

    if not stripped or _PARTIAL_CHANNEL_RE.fullmatch(stripped):
        return True

    marker_index = stripped.find("<")
    if marker_index < 0:
        return False
    recipient = stripped[:marker_index]
    marker = stripped[marker_index:]
    return bool(
        re.fullmatch(r"to=[A-Za-z_][\w.\-]*", recipient)
        and MESSAGE_TOKEN.startswith(marker)
    )


def _append_responses_stop(request: ResponsesRequest) -> None:
    stop = request.stop
    stops = [stop] if isinstance(stop, str) else list(stop or [])
    if EOT_TOKEN not in stops:
        request.stop = [*stops, EOT_TOKEN]


def _iter_channels(text: str) -> Iterator[tuple[str | None, str, bool]]:
    position = 0
    while header := _CHANNEL_HEADER_RE.search(text, position):
        body_start = header.end()
        end = _CHANNEL_END_RE.search(text, body_start)
        next_header = _CHANNEL_HEADER_RE.search(text, body_start)
        body_end = end.start() if end is not None else len(text)
        closed = end is not None

        if next_header is not None and next_header.start() < body_end:
            body_end = next_header.start()
            closed = False
            next_position = next_header.start()
        else:
            next_position = end.end() if end is not None else len(text)

        body = text[body_start:body_end]
        partial_start = body.find("<|start|>")
        if partial_start >= 0:
            body = body[:partial_start]
            closed = False

        yield header.group("recipient"), body, closed
        position = next_position


def _trim_open_body(body: str) -> str:
    while True:
        trimmed = body
        for marker in _STRUCTURAL_MARKERS:
            for overlap in range(min(len(marker) - 1, len(trimmed)), 0, -1):
                if trimmed.endswith(marker[:overlap]):
                    trimmed = trimmed[:-overlap]
                    break
            else:
                continue
            break

        partial_channel = _OPEN_TAIL_CHANNEL_RE.search(trimmed)
        if partial_channel is not None:
            trimmed = trimmed[: partial_channel.start()]

        if trimmed == body:
            return body
        body = trimmed


def _schema_types(schema: Any) -> set[str]:
    if not isinstance(schema, dict):
        return {"string"}

    types: set[str] = set()
    value = schema.get("type")
    if isinstance(value, str):
        types.add(value)
    elif isinstance(value, list):
        types.update(item for item in value if isinstance(item, str))

    for key in ("anyOf", "oneOf", "allOf"):
        choices = schema.get(key)
        if isinstance(choices, list):
            for choice in choices:
                types.update(_schema_types(choice))

    if not types and isinstance(schema.get("enum"), list):
        for value in schema["enum"]:
            if value is None:
                types.add("null")
            elif isinstance(value, bool):
                types.add("boolean")
            elif isinstance(value, int):
                types.add("integer")
            elif isinstance(value, float):
                types.add("number")
            elif isinstance(value, list):
                types.add("array")
            elif isinstance(value, dict):
                types.add("object")
            elif isinstance(value, str):
                types.add("string")

    return types or {"string"}


def _tool_parameters(
    tools: list[Tool],
    function_name: str,
) -> dict[str, Any]:
    for tool in tools:
        function = getattr(tool, "function", None) or tool
        if getattr(function, "name", None) != function_name:
            continue
        parameters = getattr(function, "parameters", None)
        return parameters if isinstance(parameters, dict) else {}
    return {}


def _registered_tool_names(tools: list[Tool]) -> set[str]:
    names: set[str] = set()
    for tool in tools:
        function = getattr(tool, "function", None) or tool
        name = getattr(function, "name", None)
        if name is None and isinstance(function, dict):
            name = function.get("name")
        if name:
            names.add(name)
    return names


def _normalize_tool_name(function_name: str, tools: list[Tool]) -> str:
    registered_names = _registered_tool_names(tools)
    if function_name in registered_names:
        return function_name

    namespace, separator, leaf = function_name.partition(".")
    if separator and namespace == leaf and namespace in registered_names:
        return namespace
    return function_name


def _convert_parameter_value(raw_value: str, schema: Any) -> Any:
    types = _schema_types(schema)
    stripped = raw_value.strip()

    if types == {"string"}:
        return raw_value
    if stripped == "null" and "null" in types:
        return None
    if stripped.lower() in ("true", "false") and "boolean" in types:
        return stripped.lower() == "true"
    if "integer" in types:
        try:
            return int(stripped)
        except ValueError:
            pass
    if "number" in types:
        try:
            value = float(stripped)
            return int(value) if value.is_integer() else value
        except ValueError:
            pass
    if "object" in types or "array" in types:
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

    if "string" in types:
        return raw_value

    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return raw_value


def _parse_invoke(
    function_name: str,
    body: str,
    tools: list[Tool],
) -> ToolCall:
    function_name = _normalize_tool_name(function_name, tools)
    parameters = _tool_parameters(tools, function_name)
    properties = parameters.get("properties", {})
    if not isinstance(properties, dict):
        properties = {}

    arguments: dict[str, Any] = {}
    for parameter_name, raw_value in _ATEM_PARAMETER_RE.findall(body):
        arguments[parameter_name] = _convert_parameter_value(
            raw_value,
            properties.get(parameter_name),
        )

    return ToolCall(
        type="function",
        function=FunctionCall(
            name=function_name,
            arguments=json.dumps(arguments, ensure_ascii=False),
        ),
    )


def _extract_invocations(text: str, tools: list[Tool]) -> list[ToolCall]:
    tool_calls: list[ToolCall] = []
    tool_channels = "\n".join(
        body
        for recipient, body, _closed in _iter_channels(text)
        if recipient not in (None, "self", "user")
    )
    for function_name, body in _ATEM_INVOKE_RE.findall(tool_channels):
        tool_calls.append(_parse_invoke(function_name, body, tools))
    return tool_calls


def _visible_content(text: str, *, strip: bool = True) -> str:
    """Keep only ``to=user`` content and remove ATEM/tool channels."""
    if _is_partial_channel(text):
        return ""

    channels = list(_iter_channels(text))
    if not channels:
        bare_channel = _BARE_CHANNEL_RE.fullmatch(text)
        if bare_channel:
            if bare_channel.group(1) != "user":
                return ""
            content = _ATEM_BLOCK_RE.sub("", bare_channel.group(2))
            return content.strip() if strip else content
        content = _ATEM_BLOCK_RE.sub("", text)
        return content.strip() if strip else content

    parts: list[str] = []
    for recipient, body, closed in channels:
        recipient = recipient or ""
        if recipient not in ("", "user"):
            continue
        if not closed:
            body = _trim_open_body(body)
        body = _ATEM_BLOCK_RE.sub("", body)
        open_index = body.find("<atem:function_calls>")
        parts.append(body[:open_index] if open_index >= 0 else body)

    content = "".join(parts)
    return content.strip() if strip else content


class MuseGlimmerToolParser(ToolParser):
    """Tool-call parser for the MuseGlimmer ATEM chat template."""

    supports_required_and_named = False
    adjust_request_for_tool_choice_none = True
    clean_content_without_tool_calls = True

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)
        if not self.model_tokenizer:
            raise ValueError(
                "The model tokenizer must be passed to the ToolParser "
                "constructor during construction."
            )

        self.message_token = MESSAGE_TOKEN
        self.eom_token = EOM_TOKEN
        self.message_token_id = self.vocab.get(MESSAGE_TOKEN)
        self.eom_token_id = self.vocab.get(EOM_TOKEN)
        self.eot_token_id = self.vocab.get(EOT_TOKEN)
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self.prev_tool_call_arr: list[dict] = []
        self.streamed_args_for_tool: list[str] = []
        self._stream_emitted_invokes = 0
        self._stream_visible_text = ""

    def adjust_request(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> ChatCompletionRequest | ResponsesRequest:
        # ATEM and MuseGlimmer channel tokens are part of the parser protocol.
        # JSON guided decoding is not compatible with this format.
        request.skip_special_tokens = False

        # The model's generation config lists both <|eom|> and <|eot|> as
        # EOS. <|eom|> only ends an internal channel such as to=self, so
        # stopping there hides the subsequent user answer or ATEM tool call.
        # Ignore the model EOS set and restore <|eot|> as the sole turn stop.
        request.ignore_eos = True
        if isinstance(request, ResponsesRequest):
            _append_responses_stop(request)
        else:
            eot_token_id = getattr(self, "eot_token_id", None)
            if eot_token_id is None:
                eot_token_id = self.vocab.get(EOT_TOKEN)
            if eot_token_id is not None:
                stop_token_ids = request.stop_token_ids or []
                if eot_token_id not in stop_token_ids:
                    request.stop_token_ids = [*stop_token_ids, eot_token_id]

        return request

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        if "<atem:function_calls>" not in model_output:
            return ExtractedToolCallInformation(
                tools_called=False,
                tool_calls=[],
                content=_visible_content(model_output),
            )

        tool_calls = _extract_invocations(model_output, self.tools)
        return ExtractedToolCallInformation(
            tools_called=bool(tool_calls),
            tool_calls=tool_calls,
            content=_visible_content(model_output) or None,
        )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        if not previous_text:
            self._reset_streaming_state()

        visible = _visible_content(current_text, strip=False)
        content_delta = ""
        if visible.startswith(self._stream_visible_text):
            content_delta = visible[len(self._stream_visible_text) :]
            self._stream_visible_text = visible
        else:
            logger.warning(
                "MuseGlimmer visible content changed unexpectedly while streaming"
            )
            content_delta = ""

        if request.tool_choice == "none":
            return DeltaMessage(content=content_delta) if content_delta else None

        complete_calls = _extract_invocations(current_text, self.tools)
        tool_call_deltas: list[DeltaToolCall] = []
        for index, tool_call in enumerate(
            complete_calls[self._stream_emitted_invokes :],
            start=self._stream_emitted_invokes,
        ):
            tool_call_deltas.append(
                DeltaToolCall(
                    index=index,
                    id=make_tool_call_id(),
                    type="function",
                    function=DeltaFunctionCall(
                        name=tool_call.function.name,
                        arguments=tool_call.function.arguments,
                    ),
                )
            )
        self._stream_emitted_invokes = len(complete_calls)

        if content_delta or tool_call_deltas:
            return DeltaMessage(
                content=content_delta or None,
                tool_calls=tool_call_deltas,
            )

        # Ensure the streaming serving path observes the end of a tool turn
        # even when the final special token has no decoded text.
        if not delta_text and delta_token_ids and self._stream_emitted_invokes:
            return DeltaMessage(content="")
        return None
