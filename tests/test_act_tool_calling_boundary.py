import pytest
from src.corpus import (
    format_motor_response,
    format_tool_action,
    clean_motor_response,
    parse_model_output,
    is_valid_tool_call,
)
from src.elastic_window import _normalize_3tier_response


def test_format_motor_response_normal_output_outside_act():
    # Normal factual answers and conversational prose must stay outside tool tags
    assert format_motor_response("Paris") == "Paris"
    assert format_motor_response("The capital of France is Paris.") == "The capital of France is Paris."
    assert format_motor_response("42") == "42"
    assert "<tool_call>" not in format_motor_response("def foo(x):\n    return x + 1")
    assert "<act>" not in format_motor_response("def foo(x):\n    return x + 1")


def test_format_tool_action_encloses_tool_invocations():
    # Explicit tool action format uses industry standard <tool_call>
    assert format_tool_action("calc(15 + 27)") == "<tool_call> calc(15 + 27) </tool_call>"
    assert format_tool_action("python(code='max(9.11, 9.9)')") == "<tool_call> python(code='max(9.11, 9.9)') </tool_call>"
    # format_motor_response should wrap explicit tool prefixes
    assert format_motor_response("calc: 15 + 27") == "<tool_call> calc: 15 + 27 </tool_call>"
    assert format_motor_response("calc(2 + 2)") == "<tool_call> calc(2 + 2) </tool_call>"
    # Legacy <act> strings are migrated to <tool_call>
    assert format_motor_response("<act> calc(5) </act>") == "<tool_call> calc(5) </tool_call>"


def test_clean_motor_response_prioritizes_answer_outside_act():
    # When both tool call and final answer exist, answer is outside tool tags
    text = "<tool_call> calc(15 + 27) </tool_call>\nAnswer: 42"
    assert clean_motor_response(text) == "Answer: 42"

    # Direct factual answers without tags
    assert clean_motor_response("Berlin") == "Berlin"

    # Thinking + tool call + answer
    complex_text = "<think>\nComputing sum\n</think>\n<tool_call> calc(10 + 20) </tool_call>\nAnswer: 30"
    assert clean_motor_response(complex_text) == "Answer: 30"

    # Pure tool action fallback when no answer text is produced
    assert clean_motor_response("<tool_call> calc(15 + 27) </tool_call>") == "calc(15 + 27)"

    # Backward compatibility with legacy <act>
    assert clean_motor_response("<act> calc(15 + 27) </act>") == "calc(15 + 27)"


def test_is_valid_tool_call():
    assert is_valid_tool_call("calc(15 + 27)") is True
    assert is_valid_tool_call("calc: 2 + 2") is True
    assert is_valid_tool_call("calculator: 42") is True
    assert is_valid_tool_call("python(code='2**16')") is True
    assert is_valid_tool_call("sql: SELECT * FROM table;") is True
    assert is_valid_tool_call("search('weather in paris')") is True

    # Prose or text should NOT be treated as tool calls
    assert is_valid_tool_call("The capital of France is Paris.") is False
    assert is_valid_tool_call("Pumping Systematic oxygenation.") is False
    assert is_valid_tool_call("Hello world!") is False


def test_parse_model_output_strictly_separates_tiers():
    raw = "<think>\nThinking step\n</think>\n<tool_call> calc(100 / 4) </tool_call>\nAnswer: 25"
    parsed = parse_model_output(raw)
    assert parsed["thinking"] == "Thinking step"
    assert parsed["tool_calls"] == ["calc(100 / 4)"]
    assert parsed["answer"] == "Answer: 25"

    # Backward compatibility with legacy <act>
    raw_legacy = "<think>\nThinking step\n</think>\n<act> calc(100 / 4) </act>\nAnswer: 25"
    parsed_legacy = parse_model_output(raw_legacy)
    assert parsed_legacy["tool_calls"] == ["calc(100 / 4)"]

    # Factual QA without tool calls
    raw_fact = "The capital of France is Paris."
    parsed_fact = parse_model_output(raw_fact)
    assert parsed_fact["thinking"] == ""
    assert parsed_fact["tool_calls"] == []
    assert parsed_fact["answer"] == "The capital of France is Paris."


def test_normalize_3tier_response_code_remains_outside_act():
    code = "def add(a: int, b: int) -> int:\n    return a + b"
    norm = _normalize_3tier_response(code)
    assert "<act>" not in norm
    assert "<tool_call>" not in norm
    assert "def add" in norm

    fenced = "```python\ndef solve():\n    return 42\n```"
    norm_fenced = _normalize_3tier_response(fenced)
    assert "<act>" not in norm_fenced
    assert "<tool_call>" not in norm_fenced
    assert "def solve" in norm_fenced


def test_normalize_3tier_response_gsm8k_derivation():
    gsm = "John has 2 apples and buys 3 more. #### 5"
    norm_gsm = _normalize_3tier_response(gsm)
    assert "<tool_call> calc(5) </tool_call>" in norm_gsm
    assert "<act>" not in norm_gsm
    assert "Answer: 5" in norm_gsm


def test_tokenizer_tool_delimiters_are_atomic_tokens():
    """Verifies that <tool_call> and <tool_response> are registered as atomic single tokens."""
    from src.corpus import build_tokenizer, get_special_token_ids

    tok = build_tokenizer()
    spec = get_special_token_ids(tok)

    assert spec.get("im_start") == 27
    assert spec.get("im_end") == 28
    assert spec.get("think") == 29
    assert spec.get("think_end") == 30
    assert spec.get("tool_call") == 31
    assert spec.get("tool_call_end") == 32
    assert spec.get("tool_response") == 33
    assert spec.get("tool_response_end") == 34

    # Each tag must encode to exactly one token ID, not multiple split subwords
    for tag, expected_id in [
        ("<|im_start|>", 27),
        ("<|im_end|>", 28),
        ("<think>", 29),
        ("</think>", 30),
        ("<tool_call>", 31),
        ("</tool_call>", 32),
        ("<tool_response>", 33),
        ("</tool_response>", 34),
    ]:
        enc = tok.encode(tag, add_special_tokens=False)
        assert enc == [expected_id], f"{tag} expected [{expected_id}], but got {enc}"
        assert tok.decode([expected_id]) == tag
