# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.tool_parsers.muse_glimmer_tool_parser import MuseGlimmerToolParser

pytestmark = pytest.mark.cpu_test


def _request(tool_name: str = "calculator") -> ChatCompletionRequest:
    tool = ChatCompletionToolsParam(
        function=FunctionDefinition(
            name=tool_name,
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string"},
                    "retries": {"type": "integer"},
                    "enabled": {"type": "boolean"},
                    "options": {"type": "object"},
                },
                "required": ["expression"],
            },
        )
    )
    return ChatCompletionRequest(
        model="muse_glimmer",
        messages=[{"role": "user", "content": "Calculate 2+2."}],
        tools=[tool],
        tool_choice="auto",
    )


def _parser(
    request: ChatCompletionRequest | ResponsesRequest,
) -> MuseGlimmerToolParser:
    parser = object.__new__(MuseGlimmerToolParser)
    parser.tools = request.tools or []
    parser.eot_token_id = 200008
    parser._reset_streaming_state()
    return parser


def _atem_output() -> str:
    return (
        "<|start|>assistant to=self<|message|>private<|eom|>"
        "<|start|>assistant to=user<|message|>visible<|eot|>"
        "<|start|>assistant to=calculator<|message|>"
        "<atem:function_calls>\n"
        '<atem:invoke name="calculator">\n'
        '<atem:parameter name="expression">2 + 2</atem:parameter>\n'
        '<atem:parameter name="retries">2</atem:parameter>\n'
        '<atem:parameter name="enabled">true</atem:parameter>\n'
        '<atem:parameter name="options">{"mode": "fast"}</atem:parameter>\n'
        "</atem:invoke>\n"
        "</atem:function_calls><|eom|>"
    )


def test_extract_atem_tool_call_and_hide_private_channel():
    request = _request()
    extracted = _parser(request).extract_tool_calls(_atem_output(), request)

    assert extracted.tools_called
    assert extracted.content == "visible"
    assert len(extracted.tool_calls) == 1
    assert extracted.tool_calls[0].function.name == "calculator"
    assert json.loads(extracted.tool_calls[0].function.arguments) == {
        "expression": "2 + 2",
        "retries": 2,
        "enabled": True,
        "options": {"mode": "fast"},
    }


def test_ignores_atem_in_reasoning_channel():
    request = _request()
    output = (
        "<|start|>assistant to=self<|message|>"
        'I considered <atem:function_calls><atem:invoke name="calculator">'
        '<atem:parameter name="expression">2 + 2</atem:parameter>'
        "</atem:invoke></atem:function_calls> but did not call it.<|eom|>"
        "<|start|>assistant to=user<|message|>No tool is needed.<|eot|>"
    )

    extracted = _parser(request).extract_tool_calls(output, request)

    assert not extracted.tools_called
    assert extracted.tool_calls == []
    assert extracted.content == "No tool is needed."


def test_normalizes_duplicated_bare_tool_name():
    request = _request("calculator")
    output = (
        "<|start|>assistant to=calculator.calculator<|message|>"
        '<atem:function_calls><atem:invoke name="calculator.calculator">'
        '<atem:parameter name="expression">2 + 2</atem:parameter>'
        "</atem:invoke></atem:function_calls><|eom|>"
    )

    extracted = _parser(request).extract_tool_calls(output, request)

    assert extracted.tools_called
    assert len(extracted.tool_calls) == 1
    assert extracted.tool_calls[0].function.name == "calculator"
    assert json.loads(extracted.tool_calls[0].function.arguments) == {
        "expression": "2 + 2"
    }


def test_extracts_parallel_tool_channels():
    request = _request()
    output = (
        "<|start|>assistant to=calculator<|message|>"
        '<atem:function_calls><atem:invoke name="calculator">'
        '<atem:parameter name="expression">2 + 2</atem:parameter>'
        "</atem:invoke></atem:function_calls><|eom|>"
        "<|start|>assistant to=calculator<|message|>"
        '<atem:function_calls><atem:invoke name="calculator">'
        '<atem:parameter name="expression">3 + 3</atem:parameter>'
        "</atem:invoke></atem:function_calls><|eot|>"
    )

    extracted = _parser(request).extract_tool_calls(output, request)

    assert extracted.tools_called
    assert [call.function.name for call in extracted.tool_calls] == [
        "calculator",
        "calculator",
    ]
    assert [json.loads(call.function.arguments) for call in extracted.tool_calls] == [
        {"expression": "2 + 2"},
        {"expression": "3 + 3"},
    ]


def test_bare_private_channel_is_hidden():
    request = _request()
    extracted = _parser(request).extract_tool_calls(" to=self", request)

    assert not extracted.tools_called
    assert extracted.content == ""


def test_bare_user_channel_with_special_tokens_stripped_is_visible():
    request = _request()
    extracted = _parser(request).extract_tool_calls(
        " to=user法国巴黎有哪些著名景点？",
        request,
    )

    assert not extracted.tools_called
    assert extracted.content == "法国巴黎有哪些著名景点？"


def test_request_keeps_generating_past_internal_channel_eom():
    request = _request()
    request.stop_token_ids = [123]

    adjusted = _parser(request).adjust_request(request)

    assert adjusted.skip_special_tokens is False
    assert adjusted.ignore_eos is True
    assert adjusted.stop_token_ids == [123, 200008]


def test_responses_request_stops_only_at_end_of_turn():
    request = ResponsesRequest(
        model="muse_glimmer",
        input="Calculate 2+2.",
        stop="custom-stop",
    )

    adjusted = _parser(request).adjust_request(request)

    assert adjusted.skip_special_tokens is False
    assert adjusted.ignore_eos is True
    assert adjusted.stop == ["custom-stop", "<|eot|>"]


def test_partial_channel_prefix_is_buffered():
    request = _request()
    parser = _parser(request)

    for partial in (" to", " to="):
        delta = parser.extract_tool_calls_streaming(
            "",
            partial,
            partial,
            [],
            [],
            [],
            request,
        )
        assert delta is None


def test_streaming_emits_complete_atem_invoke():
    request = _request()
    parser = _parser(request)
    previous_text = ""
    deltas = []
    chunks = (
        " to=calculator<|message|><atem:function_calls>\n"
        '<atem:invoke name="calculator">\n',
        '<atem:parameter name="expression">2 + 2</atem:parameter>\n',
        "</atem:invoke>\n</atem:function_calls><|eom|>",
    )

    for chunk in chunks:
        current_text = previous_text + chunk
        deltas.append(
            parser.extract_tool_calls_streaming(
                previous_text,
                current_text,
                chunk,
                [],
                [],
                [],
                request,
            )
        )
        previous_text = current_text

    assert deltas[0] is None
    assert deltas[1] is None
    assert deltas[2] is not None
    assert deltas[2].tool_calls[0].function.name == "calculator"
    assert json.loads(deltas[2].tool_calls[0].function.arguments) == {
        "expression": "2 + 2"
    }


def test_old_muse_glimmer_json_channel_is_not_parsed():
    request = _request()
    output = ' to=functions.calculator<|message|>{"expression":"2 + 2"}<|eom|>'
    extracted = _parser(request).extract_tool_calls(output, request)

    assert not extracted.tools_called
    assert extracted.content == ""
