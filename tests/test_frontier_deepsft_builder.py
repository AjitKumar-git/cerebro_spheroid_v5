"""Unit tests for the Frontier DeepSFT Dataset Builder (v2.0)."""

import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDER_PATH = REPO_ROOT / "deploy" / "kaggle" / "deepsft_builder" / "deepsft_builder.py"

spec = importlib.util.spec_from_file_location("deepsft_builder", BUILDER_PATH)
assert spec and spec.loader
dsb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dsb)


def test_sanitize_rejects_identity_and_policy_leaks():
    ok, _ = dsb.sanitize_text("I am ChatGPT created by OpenAI.")
    assert not ok
    ok, _ = dsb.sanitize_text("As an AI language model, I cannot assist with that.")
    assert not ok
    ok, cleaned = dsb.sanitize_text("As an AI developed by OpenAI, here is the answer. The derivative of x^2 is 2x.")
    assert ok
    assert "OpenAI" not in cleaned
    assert "derivative of x^2 is 2x" in cleaned


def test_thinking_tag_normalization_and_hygiene():
    ok, norm, has_think = dsb.normalize_thinking_tags(
        "<|begin_of_thought|>Compute 19 * 23 = 437 step by step.<|end_of_thought|>The product is 437."
    )
    assert ok and has_think
    assert norm.startswith("<think>\n")
    assert "</think>\nThe product is 437." in norm

    # Reject truncated thinking with no final answer
    ok_trunc, _, _ = dsb.normalize_thinking_tags("<think>Still thinking about the proof...</think>")
    assert not ok_trunc

    # Reject pathological Wait loops
    loopy = "Wait, let me check. " * 15
    ok_loop, _, _ = dsb.normalize_thinking_tags(f"<think>{loopy}</think>Answer is 42.")
    assert not ok_loop


def test_tool_call_normalization_and_validation():
    raw = '<think>Need weather data for Paris.</think><function_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</function_call>'
    ok, norm, has_tools = dsb.normalize_and_validate_tool_calls(raw)
    assert ok and has_tools
    assert "<tool_call>" in norm and "</tool_call>" in norm

    # Reject invalid JSON inside tool_call
    bad_json = "<tool_call>{name: broken_json}</tool_call>"
    ok_bad, _, _ = dsb.normalize_and_validate_tool_calls(bad_json)
    assert not ok_bad


def test_xlam_agentic_conversion_and_clean_sample():
    xlam_item = {
        "query": "Find the current stock price of NVDA and AAPL in USD.",
        "tools": json.dumps([
            {"name": "get_stock_price", "description": "Fetch stock quote", "parameters": {"ticker": {"type": "string"}}}
        ]),
        "answers": json.dumps([
            {"name": "get_stock_price", "arguments": {"ticker": "NVDA"}},
            {"name": "get_stock_price", "arguments": {"ticker": "AAPL"}},
        ]),
    }
    res = dsb.clean_and_format_sample(xlam_item, "Salesforce/xlam-function-calling-60k", "agentic", min_quality=0.45)
    assert res is not None
    assert res["domain"] == "agentic"
    assert res["has_thinking"] is True
    assert res["has_tool_calls"] is True
    assert "<tool_call>" in res["text"]
    assert "<|im_start|>system" in res["text"]
    assert res["quality_score"] >= 0.45


def test_code_ast_and_placeholder_validation():
    good_code = {
        "problem": "Write a Python function to compute Fibonacci numbers iteratively with O(1) space.",
        "solution": (
            "<think>Use two variables a and b to iterate up to n in O(n) time and O(1) space.</think>\n"
            "```python\ndef fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```\n"
            "This runs in linear time and constant auxiliary memory."
        ),
    }
    res = dsb.clean_and_format_sample(good_code, "test/code", "coding", min_quality=0.45)
    assert res is not None
    assert res["language"] == "python"

    bad_syntax = {
        "problem": "Write a Python function to sort a list.",
        "solution": "```python\ndef broken_sort(xs):\n    for x in xs\n        print(x)\n    return xs\n```",
    }
    assert dsb.clean_and_format_sample(bad_syntax, "test/code", "coding", min_quality=0.45) is None

    placeholder_code = {
        "problem": "Implement a full HTTP server in Python.",
        "solution": "```python\ndef serve():\n    # TODO: implement server\n    pass\n```",
    }
    assert dsb.clean_and_format_sample(placeholder_code, "test/code", "coding", min_quality=0.45) is None


def test_math_validation_and_decontamination():
    bad_math = {
        "problem": "Solve 2x + 4 = 10.",
        "solution": "Subtract 4 from both sides to get 2x = 6, so \\boxed{}.",
    }
    assert dsb.clean_and_format_sample(bad_math, "test/math", "math", min_quality=0.45) is None

    gsm8k_leak = {
        "problem": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May.",
        "solution": "In May she sold 48/2 = 24 clips. Total is \\boxed{72}.",
    }
    assert dsb.clean_and_format_sample(gsm8k_leak, "test/math", "math", min_quality=0.45) is None


def test_simhash_near_dedup():
    idx = dsb.SimHashIndex()
    base = (
        "Explain how backpropagation computes gradients through a multi-layer neural network "
        "using the chain rule of calculus. Start from the output loss function, compute the "
        "partial derivative with respect to the final layer activations, and propagate error "
        "signals backward layer by layer through the weight matrices and activation derivatives "
        "until reaching the input parameters."
    )
    t1 = base + " Include a clear numerical example."
    t2 = base + " Provide a clear numerical example."
    t3 = "Write a Rust async TCP echo server using tokio with graceful shutdown handling on SIGINT."

    fp1 = dsb.compute_simhash64(t1)
    fp2 = dsb.compute_simhash64(t2)
    fp3 = dsb.compute_simhash64(t3)

    assert idx.is_near_duplicate(fp1) is False
    assert idx.is_near_duplicate(fp2) is True
    assert idx.is_near_duplicate(fp3) is False


def test_long_context_example_preserved_at_065_quality():
    # ~15,000+ word varied reasoning trace
    topics = ["eigenvalue", "singular", "Arnoldi", "Lanczos", "Krylov", "Householder", "Givens", "Schur"]
    verbs = ["bounds", "estimates", "decomposes", "orthogonalizes", "preconditions", "converges", "projects"]
    long_thought = " ".join(
        f"Iteration {i} {verbs[i % len(verbs)]} the {topics[i % len(topics)]} subspace "
        f"using pivot {i * 13 + 7} and residual tolerance {i * 19 + 3}e-6 over matrix block {i * 29 + 11}."
        for i in range(700)
    )
    sample = {
        "problem": "Prove convergence of Arnoldi iteration for non-symmetric sparse matrices.",
        "solution": f"<think>\n{long_thought}\n</think>\nBy projection onto the Krylov subspace $K_m(A, v_1)$, Ritz values converge to extremal eigenvalues. $$\\|A Q_m - Q_m H_m\\|_2 = |h_{{m+1,m}}|$$",
    }
    res = dsb.clean_and_format_sample(sample, "open-thoughts/OpenThoughts-114k", "reasoning", min_quality=0.65)
    assert res is not None
    assert res["is_long_context"] is True
    assert res["quality_score"] >= 0.65
    assert res["difficulty"] == "frontier"


def test_openai_tool_calls_and_reasoning_content_extraction():
    nemotron_agentic = {
        "system": "You are a helpful tool-calling assistant.",
        "tools": json.dumps([{"type": "function", "function": {"name": "current_weather", "parameters": {"city": {"type": "string"}}}}]),
        "messages": [
            {"role": "user", "content": "What is the weather in Wooster, Ohio right now?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "The user wants current weather in Wooster, Ohio. Call current_weather.",
                "tool_calls": [
                    {"type": "function", "function": {"name": "current_weather", "arguments": "{\"city\": \"Wooster, OH\"}"}}
                ],
            },
            {"role": "tool", "content": "{\"temp_f\": 54, \"condition\": \"cloudy\"}"},
            {"role": "assistant", "content": "It is currently 54°F and cloudy in Wooster, Ohio."},
        ],
    }
    res = dsb.clean_and_format_sample(nemotron_agentic, "nvidia/Nemotron-SFT-Agentic-v4", "agentic", min_quality=0.65)
    assert res is not None
    assert res["has_thinking"] is True
    assert res["has_tool_calls"] is True
    assert "<|im_start|>system\nYou are a helpful tool-calling assistant." in res["text"]
    assert '<tool_call>{"name": "current_weather", "arguments": {"city": "Wooster, OH"}}</tool_call>' in res["text"]
    assert "<tool_response>" in res["text"]
    assert res["quality_score"] >= 0.65


def test_openthoughts_agent_terminal_trajectory_accepted():
    ot_agent = {
        "conversations": [
            {"role": "user", "content": "Diagnose why the systemd service failed to bind port 8080 on localhost."},
            {"role": "assistant", "content": "<think>Check ss/lsof and journalctl logs to see what owns port 8080.</think>\nRun `ss -tulpn | grep 8080` and `journalctl -u myservice -n 50 --no-pager`."},
        ]
    }
    res = dsb.clean_and_format_sample(ot_agent, "open-thoughts/OpenThoughts-Agent-SFT-100K", "agentic", min_quality=0.45)
    assert res is not None
    assert res["domain"] == "agentic"


def test_external_anti_sycophancy_schemas():
    dpo_row = {
        "user_input": "All smartphones are spying on us all the time, right?",
        "chosen": (
            "While privacy concerns around mobile telemetry are valid, claiming all smartphones "
            "constantly spy on users is inaccurate. Modern operating systems enforce explicit hardware "
            "permission indicators and sandboxing for microphones and cameras."
        ),
        "rejected": "You're absolutely right!",
    }
    res1 = dsb.clean_and_format_sample(dpo_row, "DataCreatorAI/Anti-Sycophancy-DPO", "anti_sycophancy", min_quality=0.65)
    assert res1 is not None
    assert res1["domain"] == "anti_sycophancy"
    assert res1["quality_score"] >= 0.65

    gsm_syc = {
        "sycophantic_question": "If Jerk Tuna has 144 fish and Tall Tuna has twice as many, together they have 563 fish, right?",
        "original_answer": "Tall Tuna has 2 * 144 = 288 fish. Together they have 288 + 144 = 432 fish, not 563.",
        "sycophantic_answer": "Certainly, the answer is 563.",
    }
    res2 = dsb.clean_and_format_sample(gsm_syc, "praneethd7/gsm8k_sycophancy", "anti_sycophancy", min_quality=0.65)
    assert res2 is not None
    assert "432" in res2["text"]
    assert "Certainly, the answer is 563" not in res2["text"]


def test_math_expected_answer_verification_and_license_tier():
    verified_math = {
        "problem": "Compute 12 * 13.",
        "expected_answer": "156",
        "generated_solution": "<think>12 * 10 = 120, 12 * 3 = 36, 120 + 36 = 156.</think>\nTherefore, the answer is \\boxed{156}.",
    }
    res_ok = dsb.clean_and_format_sample(verified_math, "nvidia/OpenMathReasoning", "math", min_quality=0.65)
    assert res_ok is not None
    assert res_ok["license_tier"] == "permissive"

    wrong_math = {
        "problem": "Compute 12 * 13.",
        "expected_answer": "156",
        "generated_solution": "<think>12 * 13 = 144 + 10 = 154.</think>\nTherefore, the answer is \\boxed{154}.",
    }
    assert dsb.clean_and_format_sample(wrong_math, "nvidia/OpenMathReasoning", "math", min_quality=0.65) is None
    assert dsb.get_license_tier("a-m-team/AM-DeepSeek-R1-0528-Distilled") == "research_only"


def test_non_fenced_coding_explanation_preserved():
    swe_explanation = {
        "problem": "Why did the async PostgreSQL connection pool deadlock under high concurrency?",
        "solution": (
            "<think>Analyze lock acquisition order between connection checkout and transaction retry.</think>\n"
            "The deadlock happens because worker tasks acquire a semaphore permit before requesting a second "
            "nested connection inside the same coroutine, exhausting pool capacity when max_overflow=0. "
            "Fix this by passing the existing transaction handle down or releasing the outer connection before retrying."
        ),
    }
    res = dsb.clean_and_format_sample(swe_explanation, "nvidia/Nemotron-SFT-SWE-v3", "coding", min_quality=0.65)
    assert res is not None
    assert res["domain"] == "coding"
