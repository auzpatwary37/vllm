# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reasoning parser for MuseGlimmer channel-formatted responses."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import regex as re

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.engine.protocol import DeltaMessage
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.reasoning.abs_reasoning_parsers import ReasoningParser

_ASSISTANT_START = "<|start|>assistant"
_MESSAGE = "<|message|>"
_EOM = "<|eom|>"
_EOT = "<|eot|>"
_REASONING_OPEN = f"to=self{_MESSAGE}"
_USER_OPEN = f"to=user{_MESSAGE}"
_FUNCTION_CALLS_OPEN = "<atem:function_calls>"
_FUNCTION_CALLS_CLOSE = "</atem:function_calls>"
_CHANNEL_HEADER_PATTERN = (
    rf"(?:{re.escape(_ASSISTANT_START)}[ \t]*)?"
    rf"to=[A-Za-z_][\w.\-]*{re.escape(_MESSAGE)}"
)
_CHANNEL_HEADER_RE = re.compile(
    rf"(?:{re.escape(_ASSISTANT_START)}[ \t]*)?"
    rf"to=(?P<recipient>[A-Za-z_][\w.\-]*){re.escape(_MESSAGE)}"
)

_REASONING_RE = re.compile(
    rf"{re.escape(_REASONING_OPEN)}"
    rf"((?:(?!{re.escape(_EOM)})(?!{_CHANNEL_HEADER_PATTERN}).)*)"
    rf"{re.escape(_EOM)}",
    re.DOTALL,
)
_OPEN_REASONING_RE = re.compile(
    rf"{re.escape(_REASONING_OPEN)}"
    rf"((?:(?!{re.escape(_EOM)})(?!{_CHANNEL_HEADER_PATTERN}).)*)"
    rf"(?={_CHANNEL_HEADER_PATTERN}|$)",
    re.DOTALL,
)
_CONTENT_RE = re.compile(
    rf"{re.escape(_USER_OPEN)}"
    rf"(.*?)(?={re.escape(_EOT)}|{re.escape(_EOM)}|$)",
    re.DOTALL,
)
_STRIP_REASONING_RE = re.compile(
    rf"(?:{re.escape(_ASSISTANT_START)}\s*)?"
    rf"{re.escape(_REASONING_OPEN)}"
    rf"(?:(?!{re.escape(_EOM)})(?!{_CHANNEL_HEADER_PATTERN}).)*"
    rf"{re.escape(_EOM)}",
    re.DOTALL,
)
_STRIP_OPEN_REASONING_RE = re.compile(
    rf"(?:{re.escape(_ASSISTANT_START)}\s*)?"
    rf"{re.escape(_REASONING_OPEN)}"
    rf"(?:(?!{re.escape(_EOM)})(?!{_CHANNEL_HEADER_PATTERN}).)*"
    rf"(?={_CHANNEL_HEADER_PATTERN}|$)",
    re.DOTALL,
)
_ATEM_BLOCK_RE = re.compile(
    rf"{re.escape(_FUNCTION_CALLS_OPEN)}.*?"
    rf"{re.escape(_FUNCTION_CALLS_CLOSE)}",
    re.DOTALL,
)
_STRUCTURAL_MARKERS = (
    _EOM,
    _EOT,
    "<|start|>",
    _MESSAGE,
    _FUNCTION_CALLS_OPEN,
)
_OPEN_TAIL_HEADER_RE = re.compile(r"[\s](?:t|to|to=[^\s<]*)$")
_PARTIAL_CHANNEL_RE = re.compile(r"^[ \t]*(?:t|to(?:=(?:[A-Za-z_][\w.\-]*)?)?)$")


def _append_responses_stop(request: ResponsesRequest) -> None:
    stop = request.stop
    stops = [stop] if isinstance(stop, str) else list(stop or [])
    if _EOT not in stops:
        request.stop = [*stops, _EOT]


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

        partial_header = _OPEN_TAIL_HEADER_RE.search(trimmed)
        if partial_header is not None:
            trimmed = trimmed[: partial_header.start()]

        if trimmed == body:
            return body
        body = trimmed


def _is_partial_channel(text: str) -> bool:
    stripped = text.lstrip()
    if _ASSISTANT_START.startswith(stripped):
        return True
    if stripped.startswith(_ASSISTANT_START):
        stripped = stripped[len(_ASSISTANT_START) :].lstrip()

    if not stripped or _PARTIAL_CHANNEL_RE.fullmatch(stripped):
        return True

    marker_index = stripped.find("<")
    if marker_index < 0:
        return False
    recipient = stripped[:marker_index]
    marker = stripped[marker_index:]
    return bool(
        re.fullmatch(r"to=[A-Za-z_][\w.\-]*", recipient) and _MESSAGE.startswith(marker)
    )


def _visible_body(body: str) -> str:
    body = _ATEM_BLOCK_RE.sub("", body)
    open_index = body.find(_FUNCTION_CALLS_OPEN)
    return body[:open_index] if open_index >= 0 else body


class MuseGlimmerReasoningParser(ReasoningParser):
    """Split private ``to=self`` reasoning from the ``to=user`` answer.

    Reasoning is hidden unless the chat request explicitly opts in with
    ``include_reasoning=true``.
    """

    def __init__(self, tokenizer, *args, **kwargs) -> None:
        super().__init__(tokenizer, *args, **kwargs)
        self.eom_token_id = self.vocab.get(_EOM)
        self.eot_token_id = self.vocab.get(_EOT)
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self._emitted_reasoning = ""
        self._emitted_content = ""
        self._stream_reasoning_ended = False
        self._tool_handoff_done = False

    def adjust_request(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> ChatCompletionRequest | ResponsesRequest:
        if (
            isinstance(request, ChatCompletionRequest)
            and "include_reasoning" not in request.model_fields_set
        ):
            request.include_reasoning = False
        request.skip_special_tokens = False

        # <|eom|> closes an internal channel, not the assistant turn.
        request.ignore_eos = True
        if isinstance(request, ResponsesRequest):
            _append_responses_stop(request)
        elif self.eot_token_id is not None:
            stop_token_ids = request.stop_token_ids or []
            if self.eot_token_id not in stop_token_ids:
                request.stop_token_ids = [*stop_token_ids, self.eot_token_id]
        return request

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        if self._stream_reasoning_ended:
            return True

        text = self.model_tokenizer.decode(input_ids)

        # The generation prompt ends immediately before the model emits its
        # to=self opener. Historical turns may already contain <|eom|>.
        if text.rstrip().endswith(_ASSISTANT_START):
            return False

        tool_channel = self._tool_channel_remainder(text)
        return _FUNCTION_CALLS_OPEN in tool_channel or "<atem:invoke" in tool_channel

    def is_reasoning_end_streaming(
        self,
        input_ids: Sequence[int],
        delta_ids: Iterable[int],
    ) -> bool:
        return self.is_reasoning_end([*input_ids, *delta_ids])

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        if self.eom_token_id is None or self.eom_token_id not in input_ids:
            return []
        end_index = len(input_ids) - 1 - input_ids[::-1].index(self.eom_token_id)
        return input_ids[end_index + 1 :]

    def extract_reasoning(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> tuple[str | None, str | None]:
        reasoning_parts = _REASONING_RE.findall(model_output)
        open_match = _OPEN_REASONING_RE.search(model_output)
        if open_match and open_match.group(1):
            reasoning_parts.append(open_match.group(1))
        reasoning = "\n".join(reasoning_parts) if reasoning_parts else None

        remainder = _STRIP_REASONING_RE.sub("", model_output)
        remainder = _STRIP_OPEN_REASONING_RE.sub("", remainder)
        if "<atem:invoke" in remainder or _FUNCTION_CALLS_OPEN in remainder:
            return reasoning, remainder or None

        content_parts = _CONTENT_RE.findall(model_output)
        if content_parts:
            return reasoning, "".join(content_parts) or None
        if _REASONING_OPEN in model_output:
            return reasoning, None
        return None, model_output or None

    @staticmethod
    def _classify_stream_parts(text: str) -> tuple[str, str]:
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        position = 0
        found_channel = False

        while match := _CHANNEL_HEADER_RE.search(text, position):
            found_channel = True
            recipient = match.group("recipient")
            body_start = match.end()
            eom_index = text.find(_EOM, body_start)
            eot_index = text.find(_EOT, body_start)
            next_header = _CHANNEL_HEADER_RE.search(text, body_start)
            boundaries = [index for index in (eom_index, eot_index) if index >= 0]
            if next_header is not None:
                boundaries.append(next_header.start())

            body_end = min(boundaries) if boundaries else len(text)
            body = text[body_start:body_end]
            is_open = not boundaries
            if is_open:
                partial_start = body.find("<|start|>")
                if partial_start >= 0:
                    body = body[:partial_start]
                body = _trim_open_body(body)

            if recipient == "self":
                reasoning_parts.append(body)
            elif recipient == "user":
                content_parts.append(_visible_body(body))

            if body_end == eom_index:
                position = body_end + len(_EOM)
            elif body_end == eot_index:
                position = body_end + len(_EOT)
            elif next_header is not None:
                position = next_header.start()
            else:
                break

        if not found_channel and not _is_partial_channel(text):
            content_parts.append(text)

        return "".join(reasoning_parts), "".join(content_parts)

    @staticmethod
    def _tool_channel_remainder(text: str) -> str:
        remainder = _STRIP_REASONING_RE.sub("", text)
        remainder = _STRIP_OPEN_REASONING_RE.sub("", remainder)
        for match in _CHANNEL_HEADER_RE.finditer(remainder):
            if match.group("recipient") not in ("self", "user"):
                return remainder[match.start() :]
        return ""

    def _new_stream_suffix(self, current: str, attribute: str) -> str:
        emitted = getattr(self, attribute)
        if not current.startswith(emitted):
            return ""
        delta = current[len(emitted) :]
        setattr(self, attribute, current)
        return delta

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        if not previous_text:
            self._reset_streaming_state()

        current_reasoning, current_content = self._classify_stream_parts(current_text)
        reasoning_delta = self._new_stream_suffix(
            current_reasoning,
            "_emitted_reasoning",
        )
        content_delta = self._new_stream_suffix(
            current_content,
            "_emitted_content",
        )

        if not self._tool_handoff_done:
            candidate = self._tool_channel_remainder(current_text)
            if _FUNCTION_CALLS_OPEN in candidate or "<atem:invoke" in candidate:
                self._tool_handoff_done = True
                self._stream_reasoning_ended = True
                return DeltaMessage(
                    reasoning=reasoning_delta or None,
                    content=candidate,
                )

        if not reasoning_delta and not content_delta:
            return None
        return DeltaMessage(
            reasoning=reasoning_delta or None,
            content=content_delta or None,
        )
