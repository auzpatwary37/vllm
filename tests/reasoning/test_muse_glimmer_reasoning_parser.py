# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.serving import (
    _get_initial_reasoning_ended,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.abstract_parser import _WrappedParser
from vllm.reasoning.muse_glimmer_reasoning_parser import MuseGlimmerReasoningParser
from vllm.tool_parsers.muse_glimmer_tool_parser import MuseGlimmerToolParser

pytestmark = pytest.mark.cpu_test


class FakeTokenizer:
    def __init__(self):
        self._pieces: dict[int, str] = {}
        self._next_id = 1000
        self._vocab = {
            "<|start|>": 200022,
            "<|message|>": 200023,
            "<|eom|>": 200007,
            "<|eot|>": 200008,
        }
        self._pieces.update(
            {token_id: token for token, token_id in self._vocab.items()}
        )

    def add(self, text: str) -> int:
        token_id = self._next_id
        self._next_id += 1
        self._pieces[token_id] = text
        return token_id

    def decode(self, token_ids) -> str:
        return "".join(self._pieces.get(token_id, "") for token_id in token_ids)

    def get_vocab(self) -> dict[str, int]:
        return self._vocab


@pytest.fixture
def tokenizer():
    return FakeTokenizer()


@pytest.fixture
def request_obj():
    return ChatCompletionRequest(
        model="muse_glimmer",
        messages=[{"role": "user", "content": "Hello"}],
        tool_choice="none",
    )


def test_extracts_private_reasoning_and_visible_answer(tokenizer, request_obj):
    parser = MuseGlimmerReasoningParser(tokenizer)
    output = (
        "<|start|>assistant to=self<|message|>private analysis<|eom|>"
        "<|start|>assistant to=user<|message|>visible answer<|eot|>"
    )

    assert parser.extract_reasoning(output, request_obj) == (
        "private analysis",
        "visible answer",
    )


def test_recovers_truncated_private_reasoning(tokenizer, request_obj):
    parser = MuseGlimmerReasoningParser(tokenizer)
    output = " to=self<|message|>unfinished analysis"

    assert parser.extract_reasoning(output, request_obj) == (
        "unfinished analysis",
        None,
    )


def test_preserves_tool_channel_for_tool_parser(tokenizer, request_obj):
    parser = MuseGlimmerReasoningParser(tokenizer)
    output = (
        " to=self<|message|>use the calculator<|eom|>"
        "<|start|>assistant to=calculator<|message|>"
        '<atem:function_calls><atem:invoke name="calculator">'
        '<atem:parameter name="expression">2+2</atem:parameter>'
        "</atem:invoke></atem:function_calls><|eom|>"
    )

    reasoning, content = parser.extract_reasoning(output, request_obj)

    assert reasoning == "use the calculator"
    assert content is not None
    assert "to=calculator" in content
    assert "<atem:invoke" in content


def test_preserves_tool_channel_when_reasoning_eom_is_missing(
    tokenizer,
    request_obj,
):
    parser = MuseGlimmerReasoningParser(tokenizer)
    output = (
        " to=self<|message|>use the calculator"
        "<|start|>assistant to=calculator<|message|>"
        '<atem:function_calls><atem:invoke name="calculator">'
        '<atem:parameter name="expression">2+2</atem:parameter>'
        "</atem:invoke></atem:function_calls><|eom|>"
    )

    reasoning, content = parser.extract_reasoning(output, request_obj)

    assert reasoning == "use the calculator"
    assert content is not None
    assert "to=calculator" in content
    assert "<atem:invoke" in content


def test_plain_output_remains_content(tokenizer, request_obj):
    parser = MuseGlimmerReasoningParser(tokenizer)

    assert parser.extract_reasoning("plain answer", request_obj) == (
        None,
        "plain answer",
    )


def test_streaming_plain_output_remains_content(tokenizer, request_obj):
    parser = MuseGlimmerReasoningParser(tokenizer)
    previous_text = ""
    content = []

    for char in "plain answer":
        current_text = previous_text + char
        delta = parser.extract_reasoning_streaming(
            previous_text,
            current_text,
            char,
            [],
            [],
            [],
        )
        if delta and delta.content:
            content.append(delta.content)
        previous_text = current_text

    assert "".join(content) == "plain answer"


def test_request_stops_only_at_end_of_turn(tokenizer, request_obj):
    parser = MuseGlimmerReasoningParser(tokenizer)
    request_obj.stop_token_ids = [123]

    adjusted = parser.adjust_request(request_obj)

    assert adjusted.include_reasoning is False
    assert adjusted.skip_special_tokens is False
    assert adjusted.ignore_eos is True
    assert adjusted.stop_token_ids == [123, 200008]


def test_reasoning_visibility_does_not_end_engine_reasoning_phase(
    tokenizer,
):
    request = ChatCompletionRequest(
        model="muse_glimmer",
        messages=[{"role": "user", "content": "Hello"}],
        include_reasoning=False,
    )
    parser = MuseGlimmerReasoningParser(tokenizer)
    prompt_id = tokenizer.add("<|start|>assistant")

    reasoning_ended = _get_initial_reasoning_ended(
        request,
        parser,
        [prompt_id],
    )

    assert reasoning_ended is False


def test_non_reasoning_request_preserves_initial_engine_state():
    request = ChatCompletionRequest(
        model="other-model",
        messages=[{"role": "user", "content": "Hello"}],
        include_reasoning=False,
    )

    reasoning_ended = _get_initial_reasoning_ended(
        request,
        reasoning_parser=None,
        prompt_token_ids=None,
    )

    assert reasoning_ended is True


def test_responses_request_stops_only_at_end_of_turn(tokenizer):
    parser = MuseGlimmerReasoningParser(tokenizer)
    request = ResponsesRequest(
        model="muse_glimmer",
        input="Hello",
        stop=["custom-stop"],
    )

    adjusted = parser.adjust_request(request)

    assert adjusted.skip_special_tokens is False
    assert adjusted.ignore_eos is True
    assert adjusted.stop == ["custom-stop", "<|eot|>"]


@pytest.mark.parametrize("include_reasoning", [True, False])
def test_request_preserves_explicit_reasoning_choice(
    tokenizer,
    include_reasoning,
):
    parser = MuseGlimmerReasoningParser(tokenizer)
    request = ChatCompletionRequest(
        model="muse_glimmer",
        messages=[{"role": "user", "content": "Hello"}],
        include_reasoning=include_reasoning,
    )

    adjusted = parser.adjust_request(request)

    assert adjusted.include_reasoning is include_reasoning


@pytest.mark.parametrize(
    ("include_reasoning", "expected_reasoning"),
    [(True, "private analysis"), (False, "")],
)
def test_streaming_with_tool_parser_hides_channel_markers(
    tokenizer,
    request_obj,
    include_reasoning,
    expected_reasoning,
):
    request_obj.include_reasoning = include_reasoning
    _WrappedParser.reasoning_parser_cls = MuseGlimmerReasoningParser
    _WrappedParser.tool_parser_cls = MuseGlimmerToolParser
    parser = _WrappedParser(tokenizer)
    prompt_id = tokenizer.add("<|start|>user<|message|>Hello<|eot|><|start|>assistant")
    chunks = (
        " to=",
        "self<|message|>private ",
        "analysis",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to=user",
        "<|message|>visible ",
        "answer<|eot|>",
    )

    deltas = []
    for index, chunk in enumerate(chunks):
        token_id = tokenizer.add(chunk)
        deltas.append(
            parser.parse_delta(
                chunk,
                [token_id],
                request_obj,
                prompt_token_ids=[prompt_id] if index == 0 else None,
            )
        )

    reasoning = "".join(
        delta.reasoning for delta in deltas if delta and delta.reasoning
    )
    content = "".join(delta.content for delta in deltas if delta and delta.content)

    assert reasoning == expected_reasoning
    assert content == "visible answer"


def test_streaming_direct_tool_channel_is_buffered_for_tool_parser(
    tokenizer,
):
    tool = {
        "type": "function",
        "function": {
            "name": "calculator",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
            },
        },
    }
    request = ChatCompletionRequest(
        model="muse_glimmer",
        messages=[{"role": "user", "content": "Calculate 2+2."}],
        tools=[tool],
        tool_choice="auto",
    )
    _WrappedParser.reasoning_parser_cls = MuseGlimmerReasoningParser
    _WrappedParser.tool_parser_cls = MuseGlimmerToolParser
    parser = _WrappedParser(tokenizer)
    prompt_id = tokenizer.add("<|start|>user<|message|>Hello<|eot|><|start|>assistant")
    chunks = (
        " to=calcu",
        'lator<|message|><atem:function_calls><atem:invoke name="calculator">',
        '<atem:parameter name="expression">2+2</atem:parameter>',
        "</atem:invoke></atem:function_calls>",
        "<|eom|>",
    )

    deltas = []
    for index, chunk in enumerate(chunks):
        token_id = tokenizer.add(chunk)
        deltas.append(
            parser.parse_delta(
                chunk,
                [token_id],
                request,
                prompt_token_ids=[prompt_id] if index == 0 else None,
            )
        )

    content = "".join(delta.content for delta in deltas if delta and delta.content)
    tool_calls = [
        tool_call
        for delta in deltas
        if delta and delta.tool_calls
        for tool_call in delta.tool_calls
    ]

    assert content == ""
    assert len(tool_calls) == 1
    assert tool_calls[0].function.name == "calculator"
    assert tool_calls[0].function.arguments == '{"expression": "2+2"}'


@pytest.mark.parametrize("reasoning_end", ["<|eom|>", ""])
def test_character_streaming_does_not_leak_framing_or_drop_tool_call(
    tokenizer,
    reasoning_end,
):
    tool = {
        "type": "function",
        "function": {
            "name": "calculator",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
            },
        },
    }
    request = ChatCompletionRequest(
        model="muse_glimmer",
        messages=[{"role": "user", "content": "Calculate 2+2."}],
        tools=[tool],
        tool_choice="auto",
        include_reasoning=True,
    )
    _WrappedParser.reasoning_parser_cls = MuseGlimmerReasoningParser
    _WrappedParser.tool_parser_cls = MuseGlimmerToolParser
    parser = _WrappedParser(tokenizer)
    prompt_id = tokenizer.add("<|start|>user<|message|>Hello<|eot|><|start|>assistant")
    output = (
        f" to=self<|message|>think{reasoning_end}"
        "<|start|>assistant to=calculator<|message|>"
        '<atem:function_calls><atem:invoke name="calculator">'
        '<atem:parameter name="expression">2+2</atem:parameter>'
        "</atem:invoke></atem:function_calls><|eom|>"
    )

    deltas = []
    for index, char in enumerate(output):
        token_id = tokenizer.add(char)
        deltas.append(
            parser.parse_delta(
                char,
                [token_id],
                request,
                prompt_token_ids=[prompt_id] if index == 0 else None,
            )
        )

    reasoning = "".join(
        delta.reasoning for delta in deltas if delta and delta.reasoning
    )
    content = "".join(delta.content for delta in deltas if delta and delta.content)
    tool_calls = [
        tool_call
        for delta in deltas
        if delta and delta.tool_calls
        for tool_call in delta.tool_calls
    ]

    assert reasoning == "think"
    assert content == ""
    assert len(tool_calls) == 1
    assert tool_calls[0].function.name == "calculator"
    assert tool_calls[0].function.arguments == '{"expression": "2+2"}'


@pytest.mark.parametrize("chunk_size", range(2, 17))
def test_grouped_streaming_preserves_reasoning_and_tool_handoff(
    tokenizer,
    chunk_size,
):
    tool = {
        "type": "function",
        "function": {
            "name": "calculator",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
            },
        },
    }
    request = ChatCompletionRequest(
        model="muse_glimmer",
        messages=[{"role": "user", "content": "Calculate 2+2."}],
        tools=[tool],
        tool_choice="auto",
        include_reasoning=True,
    )
    _WrappedParser.reasoning_parser_cls = MuseGlimmerReasoningParser
    _WrappedParser.tool_parser_cls = MuseGlimmerToolParser
    parser = _WrappedParser(tokenizer, request.tools)
    prompt_id = tokenizer.add("<|start|>user<|message|>Hello<|eot|><|start|>assistant")
    output = (
        " to=self<|message|>think<|eom|>"
        "<|start|>assistant to=calculator<|message|>"
        '<atem:function_calls><atem:invoke name="calculator">'
        '<atem:parameter name="expression">2+2</atem:parameter>'
        "</atem:invoke></atem:function_calls><|eom|>"
    )

    deltas = []
    for index in range(0, len(output), chunk_size):
        chunk = output[index : index + chunk_size]
        token_id = tokenizer.add(chunk)
        deltas.append(
            parser.parse_delta(
                chunk,
                [token_id],
                request,
                prompt_token_ids=[prompt_id] if index == 0 else None,
            )
        )

    reasoning = "".join(
        delta.reasoning for delta in deltas if delta and delta.reasoning
    )
    content = "".join(delta.content for delta in deltas if delta and delta.content)
    tool_calls = [
        tool_call
        for delta in deltas
        if delta and delta.tool_calls
        for tool_call in delta.tool_calls
    ]

    assert reasoning == "think"
    assert content == ""
    assert len(tool_calls) == 1
    assert tool_calls[0].function.name == "calculator"
    assert tool_calls[0].function.arguments == '{"expression": "2+2"}'


@pytest.mark.parametrize("chunk_size", range(2, 17))
def test_grouped_streaming_preserves_reasoning_and_visible_answer(
    tokenizer,
    request_obj,
    chunk_size,
):
    request_obj.include_reasoning = True
    _WrappedParser.reasoning_parser_cls = MuseGlimmerReasoningParser
    _WrappedParser.tool_parser_cls = MuseGlimmerToolParser
    parser = _WrappedParser(tokenizer)
    prompt_id = tokenizer.add("<|start|>user<|message|>Hello<|eot|><|start|>assistant")
    output = (
        " to=self<|message|>think<|eom|>"
        "<|start|>assistant to=user<|message|>answer<|eot|>"
    )

    deltas = []
    for index in range(0, len(output), chunk_size):
        chunk = output[index : index + chunk_size]
        token_id = tokenizer.add(chunk)
        deltas.append(
            parser.parse_delta(
                chunk,
                [token_id],
                request_obj,
                prompt_token_ids=[prompt_id] if index == 0 else None,
            )
        )

    reasoning = "".join(
        delta.reasoning for delta in deltas if delta and delta.reasoning
    )
    content = "".join(delta.content for delta in deltas if delta and delta.content)
    tool_calls = [
        tool_call
        for delta in deltas
        if delta and delta.tool_calls
        for tool_call in delta.tool_calls
    ]

    assert reasoning == "think"
    assert content == "answer"
    assert tool_calls == []


def test_streaming_user_channel_strips_later_eot(
    tokenizer,
    request_obj,
):
    request_obj.include_reasoning = True
    _WrappedParser.reasoning_parser_cls = MuseGlimmerReasoningParser
    _WrappedParser.tool_parser_cls = MuseGlimmerToolParser
    parser = _WrappedParser(tokenizer)
    prompt_id = tokenizer.add("<|start|>user<|message|>Hello<|eot|><|start|>assistant")
    chunks = (
        " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>answer",
        "<|eot|>",
    )

    deltas = []
    for index, chunk in enumerate(chunks):
        token_id = tokenizer.add(chunk)
        deltas.append(
            parser.parse_delta(
                chunk,
                [token_id],
                request_obj,
                prompt_token_ids=[prompt_id] if index == 0 else None,
            )
        )

    reasoning = "".join(
        delta.reasoning for delta in deltas if delta and delta.reasoning
    )
    content = "".join(delta.content for delta in deltas if delta and delta.content)

    assert reasoning == "think"
    assert content == "answer"
    assert "<|eot|>" not in content
    assert not parser._stream_state.reasoning_ended


@pytest.mark.parametrize("with_reasoning", [True, False])
def test_streaming_user_channel_does_not_leak_atem_markup(
    tokenizer,
    request_obj,
    with_reasoning,
):
    request_obj.include_reasoning = True
    _WrappedParser.reasoning_parser_cls = MuseGlimmerReasoningParser
    _WrappedParser.tool_parser_cls = MuseGlimmerToolParser
    parser = _WrappedParser(tokenizer)
    prompt_id = tokenizer.add("<|start|>user<|message|>Hello<|eot|><|start|>assistant")
    prefix = (
        " to=self<|message|>think<|eom|><|start|>assistant" if with_reasoning else ""
    )
    output = (
        f"{prefix} to=user<|message|>Do not emit "
        '<atem:function_calls><atem:invoke name="calculator">'
        "</atem:invoke></atem:function_calls> here.<|eot|>"
    )

    deltas = []
    for index, char in enumerate(output):
        token_id = tokenizer.add(char)
        deltas.append(
            parser.parse_delta(
                char,
                [token_id],
                request_obj,
                prompt_token_ids=[prompt_id] if index == 0 else None,
            )
        )

    content = "".join(delta.content for delta in deltas if delta and delta.content)
    tool_calls = [
        tool_call
        for delta in deltas
        if delta and delta.tool_calls
        for tool_call in delta.tool_calls
    ]

    assert content == "Do not emit  here."
    assert "<atem:" not in content
    assert tool_calls == []
