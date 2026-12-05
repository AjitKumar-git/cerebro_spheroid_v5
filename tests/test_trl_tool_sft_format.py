"""Tests for TRL-format (tools + messages) JSONL ingestion and assistant-only -100 masking."""

import json
from src.corpus import build_tokenizer
from src.elastic_window import build_trl_sft_jsonl_dataset, extract_prompt_response_pair


SAMPLE_TRL_ROW = {
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string", "description": "City name"}},
                    "required": ["location"],
                },
            },
        }
    ],
    "messages": [
        {"role": "system", "content": "You are a helpful assistant with access to tools."},
        {"role": "user", "content": "What is the weather in Tokyo right now?"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"location": "Tokyo"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": '{"temp": "18C", "condition": "Sunny"}'},
        {"role": "assistant", "content": "It is currently 18°C and sunny in Tokyo."},
    ],
}


def test_extract_qa_from_trl_tool_row():
    q, a = extract_prompt_response_pair(SAMPLE_TRL_ROW)
    assert "get_weather" in q
    assert "<tool_call>" in q
    assert "<tool_response>" in q
    assert "18°C and sunny in Tokyo" in a


def test_build_trl_sft_jsonl_dataset_assistant_only_masking(tmp_path):
    p = tmp_path / "train_data.jsonl"
    p.write_text(json.dumps(SAMPLE_TRL_ROW) + "\n", encoding="utf-8")
    tok = build_tokenizer("llama")
    samples = build_trl_sft_jsonl_dataset(str(p), tok, max_seq_len=512)
    assert len(samples) == 1
    prompts, targets, feedback = samples[0]
    assert len(prompts) == 1
    assert len(targets) == len(feedback)
    assert feedback[0] == -100
    assert all(x >= 0 for x in feedback[1:])

    # Assistant tokens (both <tool_call> and final answer) must be unmasked; system/user/tool masked
    unmasked_text = tok.decode([t for t in targets if t != -100])
    assert "<tool_call>" in unmasked_text
    assert "get_weather" in unmasked_text
    assert "18°C and sunny in Tokyo" in unmasked_text
    assert "What is the weather in Tokyo right now?" not in unmasked_text
    assert '{"temp": "18C"' not in unmasked_text


def test_build_trl_sft_jsonl_skips_malformed_and_all_masked_truncated(tmp_path):
    p = tmp_path / "edge_cases.jsonl"
    long_prompt_row = {
        "messages": [
            {"role": "user", "content": "word " * 80},
            {"role": "assistant", "content": "Short reply."},
        ]
    }
    valid_short_row = {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
    }
    p.write_text(
        "{bad json line\n"
        + json.dumps(long_prompt_row) + "\n"
        + json.dumps(valid_short_row) + "\n",
        encoding="utf-8",
    )
    tok = build_tokenizer("llama")
    samples = build_trl_sft_jsonl_dataset(str(p), tok, max_seq_len=32)
    assert len(samples) == 1
    _, targets, _ = samples[0]
    assert any(t != -100 for t in targets)
    assert "Hello!" in tok.decode([t for t in targets if t != -100])

