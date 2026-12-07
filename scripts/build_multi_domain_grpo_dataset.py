#!/usr/bin/env python3
"""
🧠 CerebroSpheroid V5: Deep Multi-Domain Verifiable GRPO Dataset Generator
===========================================================================
Synthesizes a richly varied, procedurally parameterized RLVR (Reinforcement
Learning with Verifiable Rewards) GRPO prompt curriculum spanning 14 distinct
categories across 3 difficulty tiers (D1 easy, D2 medium, D3 hard):

  Deep Reasoning, Coding & Alignment Domains (10):
    1. multi_step_math         : Multi-step arithmetic, rates, fractions, algebra, combinatorics
    2. code_synthesis          : Python algorithm synthesis with executable unit test cases
    3. code_debugging          : Realistic buggy Python functions + failing->passing tests
    4. algorithmic_trace       : Programmatic state-tracking (loops, stacks, list ops, recurrences)
    5. logical_deduction       : Ordering puzzles, syllogisms, Knights & Knaves with distractors
    6. structured_output       : Strict JSON extraction/formatting with typed schema checks
    7. instruction_constraints : IFEval-style multi-constraint writing checks
    8. self_correction         : Flawed student solution critique & exact repair
    9. anti_sycophancy         : Confident false user premises & trap-value pushback
   10. multi_hop_tool_chain    : Composed FACTUAL_DB + calculator/Python multi-hop problems

  Tri-Pillar World-Knowledge Routing Modes (4):
   11. direct_resonance_grounding
   12. factual_tool_required
   13. closed_loop_kv_extract
   14. knowledge_abstention

Exports JSONL ready for both PyTorch (`scripts/train_cerebro_grpo_exploration.py`)
and JAX (`src/jax/grpo_knowledge.py`) with `verifier_spec`, `difficulty`, and
optional `memory_text` (`sensory_kv`).
"""

from __future__ import annotations

import argparse
import fractions
import json
import math
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.factual_knowledge_engine import FactualKnowledgeEngine
from scripts.build_procedural_knowledge_sft_dataset import build_procedural_knowledge_dataset

_NAMES = ("Alice", "Ben", "Clara", "David", "Elena", "Farid", "Grace", "Hector", "Iris", "Jonah")
_ITEMS = ("widgets", "batteries", "notebooks", "sensors", "solar cells", "crates", "beakers")
_CITIES = ("Northport", "Westfield", "Redrock", "Silverton", "Oakridge", "Bayview")


def _wrap_chatml(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def _gen_multi_step_math(rng: random.Random, idx: int, difficulty: int) -> Dict[str, Any]:
    if difficulty == 1:
        a = rng.randint(12, 48)
        b = rng.randint(4, 15)
        c = rng.randint(10, 60)
        item = rng.choice(_ITEMS)
        ans = a * b + c
        prompt = (
            f"A warehouse packs {a} boxes with {b} {item} in each box, and has {c} loose {item} on a shelf. "
            f"How many {item} are there in total? Show your reasoning inside <think>...</think> and give the final number."
        )
        gt = str(ans)
    elif difficulty == 2:
        variant = rng.choice(("discount_tax", "linear_eq", "rate_meet", "fraction_sum"))
        if variant == "discount_tax":
            price = rng.choice((80, 120, 150, 200, 240, 300))
            disc = rng.choice((10, 15, 20, 25))
            extra = rng.randint(5, 25)
            after_disc = price * (100 - disc) // 100
            ans = after_disc + extra
            prompt = (
                f"An item originally costs ${price}. It is discounted by {disc}%, and then a flat ${extra} shipping fee is added. "
                f"What is the total cost in dollars?"
            )
            gt = str(ans)
        elif variant == "linear_eq":
            x = rng.randint(3, 19)
            m = rng.randint(2, 9)
            k = rng.randint(4, 25)
            rhs = m * x + k
            prompt = f"Solve for x: {m}x + {k} = {rhs}. Give the exact value of x."
            gt = str(x)
        elif variant == "rate_meet":
            v1 = rng.randint(35, 65)
            v2 = rng.randint(40, 75)
            hrs = rng.randint(2, 6)
            dist = (v1 + v2) * hrs
            prompt = (
                f"Two trains start {dist} miles apart and travel toward each other at {v1} mph and {v2} mph. "
                f"After how many hours will they meet?"
            )
            gt = str(hrs)
        else:
            d1, d2 = rng.choice(((2, 3), (3, 4), (4, 5), (2, 5), (3, 5), (4, 6)))
            n1 = rng.randint(1, d1 - 1)
            n2 = rng.randint(1, d2 - 1)
            tot = fractions.Fraction(n1, d1) + fractions.Fraction(n2, d2)
            prompt = f"Compute the exact sum of {n1}/{d1} + {n2}/{d2} as a reduced fraction or decimal."
            gt = f"{tot.numerator}/{tot.denominator}" if tot.denominator != 1 else str(tot.numerator)
    else:
        variant = rng.choice(("system_2x2", "mod_pow", "comb_choose", "arith_series"))
        if variant == "system_2x2":
            x = rng.randint(4, 18)
            y = rng.randint(2, 15)
            s = x + y
            d = x - y
            target = 3 * x + 2 * y
            prompt = f"If x + y = {s} and x - y = {d}, what is the value of 3x + 2y?"
            gt = str(target)
        elif variant == "mod_pow":
            base = rng.choice((2, 3, 5, 7))
            exp = rng.randint(7, 15)
            mod = rng.choice((7, 9, 11, 13))
            ans = pow(base, exp, mod)
            prompt = f"What is the remainder when {base}^{exp} is divided by {mod}?"
            gt = str(ans)
        elif variant == "comb_choose":
            n = rng.randint(6, 11)
            k = rng.randint(2, 4)
            ans = math.comb(n, k)
            prompt = f"How many distinct committees of {k} people can be chosen from a group of {n} people?"
            gt = str(ans)
        else:
            a1 = rng.randint(3, 12)
            step = rng.randint(2, 6)
            n = rng.randint(8, 16)
            ans = n * (2 * a1 + (n - 1) * step) // 2
            prompt = (
                f"Find the sum of the first {n} terms of an arithmetic progression whose first term is {a1} "
                f"and common difference is {step}."
            )
            gt = str(ans)

    return {
        "id": f"md_math_{idx:05d}",
        "category": "multi_step_math",
        "difficulty": difficulty,
        "prompt": prompt,
        "input": _wrap_chatml(prompt),
        "memory_text": "",
        "ground_truth": gt,
        "expected_tool_call": "",
        "verifier_spec": {"tolerance": 1e-4, "expected": gt},
    }


_CODE_SYNTHESIS_BANK = [
    (
        1,
        "Write a Python function `sum_even(nums)` that returns the sum of all even integers in `nums`.",
        [
            "assert sum_even([1, 2, 3, 4, 6]) == 12",
            "assert sum_even([1, 3, 5]) == 0",
            "assert sum_even([]) == 0",
            "assert sum_even([-2, -3, 4]) == 2",
        ],
    ),
    (
        1,
        "Write a Python function `is_palindrome(s)` that returns True if string `s` reads the same forwards and backwards ignoring case and non-alphanumeric characters.",
        [
            "assert is_palindrome('Racecar') is True",
            "assert is_palindrome('A man, a plan, a canal: Panama') is True",
            "assert is_palindrome('hello') is False",
            "assert is_palindrome('') is True",
        ],
    ),
    (
        1,
        "Write a Python function `count_vowels(s)` that returns the number of English vowels (a, e, i, o, u, case-insensitive) in string `s`.",
        [
            "assert count_vowels('Cerebro') == 3",
            "assert count_vowels('AEIOU') == 5",
            "assert count_vowels('rhythm') == 0",
            "assert count_vowels('') == 0",
        ],
    ),
    (
        2,
        "Write a Python function `two_sum_indices(nums, target)` that returns a tuple `(i, j)` with `i < j` such that `nums[i] + nums[j] == target`, or `None` if no pair exists.",
        [
            "assert two_sum_indices([2, 7, 11, 15], 9) == (0, 1)",
            "assert two_sum_indices([3, 2, 4], 6) == (1, 2)",
            "assert two_sum_indices([1, 2, 3], 10) is None",
            "assert two_sum_indices([3, 3], 6) == (0, 1)",
        ],
    ),
    (
        2,
        "Write a Python function `run_length_encode(s)` that compresses consecutive identical characters into `<char><count>` (e.g. `'aaabbc'` -> `'a3b2c1'`, `''` -> `''`).",
        [
            "assert run_length_encode('aaabbc') == 'a3b2c1'",
            "assert run_length_encode('x') == 'x1'",
            "assert run_length_encode('') == ''",
            "assert run_length_encode('abba') == 'a1b2a1'",
        ],
    ),
    (
        2,
        "Write a Python function `flatten_once(nested)` that flattens one level of a list containing lists or scalar items (e.g. `[[1, 2], 3, [4]]` -> `[1, 2, 3, 4]`).",
        [
            "assert flatten_once([[1, 2], 3, [4]]) == [1, 2, 3, 4]",
            "assert flatten_once([]) == []",
            "assert flatten_once([[], [5], []]) == [5]",
            "assert flatten_once([1, [2, [3]]]) == [1, 2, [3]]",
        ],
    ),
    (
        3,
        "Write a Python function `is_balanced_brackets(s)` that returns True iff all brackets `()`, `[]`, `{}` in `s` are properly nested and closed.",
        [
            "assert is_balanced_brackets('({[]})') is True",
            "assert is_balanced_brackets('([)]') is False",
            "assert is_balanced_brackets('a+(b*[c-d])') is True",
            "assert is_balanced_brackets('(((') is False",
            "assert is_balanced_brackets('') is True",
        ],
    ),
    (
        3,
        "Write a Python function `merge_intervals(intervals)` that takes a list of `[start, end]` pairs and returns a sorted list of merged non-overlapping intervals.",
        [
            "assert merge_intervals([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]",
            "assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]",
            "assert merge_intervals([[5, 7], [1, 2]]) == [[1, 2], [5, 7]]",
            "assert merge_intervals([]) == []",
        ],
    ),
    (
        3,
        "Write a Python function `longest_unique_substring(s)` that returns the length of the longest substring of `s` without repeating characters.",
        [
            "assert longest_unique_substring('abcabcbb') == 3",
            "assert longest_unique_substring('bbbbb') == 1",
            "assert longest_unique_substring('pwwkew') == 3",
            "assert longest_unique_substring('') == 0",
        ],
    ),
    (
        1,
        "Write a Python function `clamp_values(nums, lo, hi)` that returns a new list where each element `x` in `nums` is clamped to `[lo, hi]`.",
        [
            "assert clamp_values([-5, 0, 5, 12], 0, 10) == [0, 0, 5, 10]",
            "assert clamp_values([3, 4], 1, 5) == [3, 4]",
            "assert clamp_values([], 0, 1) == []",
        ],
    ),
    (
        1,
        "Write a Python function `word_frequencies(text)` that returns a dict mapping each lowercase alphabetic word in `text` to its occurrence count.",
        [
            "assert word_frequencies('Go go GO!') == {'go': 3}",
            "assert word_frequencies('a b a') == {'a': 2, 'b': 1}",
            "assert word_frequencies('') == {}",
        ],
    ),
    (
        2,
        "Write a Python function `rotate_right(items, k)` that returns a new list rotated right by `k` positions (handling `k >= len(items)` and empty lists).",
        [
            "assert rotate_right([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]",
            "assert rotate_right([1, 2, 3], 6) == [1, 2, 3]",
            "assert rotate_right([], 3) == []",
        ],
    ),
    (
        2,
        "Write a Python function `group_anagrams(words)` that groups strings that are anagrams of each other, returning a sorted list of sorted lowercase groups.",
        [
            "assert group_anagrams(['eat', 'tea', 'tan', 'ate', 'nat', 'bat']) == [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]",
            "assert group_anagrams([]) == []",
            "assert group_anagrams(['a']) == [['a']]",
        ],
    ),
    (
        3,
        "Write a Python function `max_subarray_sum(nums)` that returns the maximum sum of a contiguous non-empty subarray of `nums` (Kadane's algorithm).",
        [
            "assert max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6",
            "assert max_subarray_sum([-5, -2, -8]) == -2",
            "assert max_subarray_sum([7]) == 7",
        ],
    ),
    (
        3,
        "Write a Python function `min_coins(coins, amount)` that returns the minimum number of coins from `coins` needed to make `amount`, or `-1` if impossible.",
        [
            "assert min_coins([1, 2, 5], 11) == 3",
            "assert min_coins([2], 3) == -1",
            "assert min_coins([1, 3, 4], 6) == 2",
            "assert min_coins([5], 0) == 0",
        ],
    ),
]


def _gen_parameterized_code_synthesis(rng: random.Random, difficulty: int) -> Tuple[int, str, List[str]]:
    """Generates non-repeating parameterized Python synthesis tasks with randomized parameters and tests."""
    if difficulty == 1:
        k = rng.randint(3, 9)
        m = rng.randint(2, 5)
        fn = f"sum_divisible_by_{k}_times_{m}"
        t1 = [rng.randint(-15, 25) for _ in range(7)]
        t2 = [k * i for i in range(1, 5)]
        ans1 = sum(x * m for x in t1 if x % k == 0)
        ans2 = sum(x * m for x in t2 if x % k == 0)
        desc = (
            f"Write a Python function `{fn}(nums)` that finds every integer in `nums` divisible by {k}, "
            f"multiplies each by {m}, and returns their sum."
        )
        tests = [
            f"assert {fn}({t1!r}) == {ans1}",
            f"assert {fn}({t2!r}) == {ans2}",
            f"assert {fn}([]) == 0",
        ]
        return 1, desc, tests
    elif difficulty == 2:
        win = rng.randint(2, 4)
        fn = f"sliding_window_max_{win}"
        arr1 = [rng.randint(-10, 20) for _ in range(win + 4)]
        arr2 = [rng.randint(1, 9) for _ in range(win)]
        out1 = [max(arr1[i : i + win]) for i in range(len(arr1) - win + 1)]
        out2 = [max(arr2)]
        desc = (
            f"Write a Python function `{fn}(nums)` that returns a list of maximum values for every contiguous "
            f"window of length {win} in `nums` (returning `[]` if `len(nums) < {win}`)."
        )
        tests = [
            f"assert {fn}({arr1!r}) == {out1!r}",
            f"assert {fn}({arr2!r}) == {out2!r}",
            f"assert {fn}([1]) == []",
        ]
        return 2, desc, tests
    else:
        shift = rng.randint(1, 13)
        fn = f"caesar_shift_{shift}"
        sample_in = rng.choice(["Hello, World!", "Cerebro V5!", "Quick Fox 42"])
        def _shift_str(s: str) -> str:
            out = []
            for ch in s:
                if "a" <= ch <= "z":
                    out.append(chr((ord(ch) - ord("a") + shift) % 26 + ord("a")))
                elif "A" <= ch <= "Z":
                    out.append(chr((ord(ch) - ord("A") + shift) % 26 + ord("A")))
                else:
                    out.append(ch)
            return "".join(out)
        desc = (
            f"Write a Python function `{fn}(text)` that shifts every ASCII English letter in `text` forward by "
            f"{shift} positions (wrapping around Z->A / z->a) while preserving case and leaving non-letters unchanged."
        )
        tests = [
            f"assert {fn}({sample_in!r}) == {_shift_str(sample_in)!r}",
            f"assert {fn}('xyzXYZ') == {_shift_str('xyzXYZ')!r}",
            f"assert {fn}('') == ''",
        ]
        return 3, desc, tests


def _gen_code_synthesis(rng: random.Random, idx: int, difficulty: int) -> Dict[str, Any]:
    if rng.random() < 0.45:
        diff, desc, tests = _gen_parameterized_code_synthesis(rng, difficulty)
    else:
        pool = [item for item in _CODE_SYNTHESIS_BANK if item[0] == difficulty] or _CODE_SYNTHESIS_BANK
        diff, desc, tests = rng.choice(pool)
    prompt = f"{desc} Put your final implementation in a ```python ... ``` code block."
    return {
        "id": f"md_codesyn_{idx:05d}",
        "category": "code_synthesis",
        "difficulty": diff,
        "prompt": prompt,
        "input": _wrap_chatml(prompt),
        "memory_text": "",
        "ground_truth": "",
        "expected_tool_call": "",
        "verifier_spec": {"test_cases": tests, "timeout": 3.0},
    }


_CODE_DEBUG_BANK = [
    (
        1,
        "def factorial(n):\n    res = 0\n    for i in range(1, n + 1):\n        res *= i\n    return res",
        "The function `factorial(n)` always returns 0. Fix the bug and return the corrected function in a ```python ... ``` block.",
        [
            "assert factorial(0) == 1",
            "assert factorial(1) == 1",
            "assert factorial(5) == 120",
        ],
    ),
    (
        2,
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid\n        else:\n            hi = mid\n    return -1",
        "This `binary_search(arr, target)` function can infinite-loop or miss boundary elements. Fix it so it returns the index of `target` or -1.",
        [
            "assert binary_search([1, 3, 5, 7, 9], 9) == 4",
            "assert binary_search([1, 3, 5, 7, 9], 1) == 0",
            "assert binary_search([42], 42) == 0",
            "assert binary_search([1, 3, 5], 2) == -1",
            "assert binary_search([], 5) == -1",
        ],
    ),
    (
        2,
        "def unique_preserve_order(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x in seen:\n            out.append(x)\n        seen.add(x)\n    return out",
        "Fix `unique_preserve_order(items)` so it returns unique items in their first-seen order without duplicates.",
        [
            "assert unique_preserve_order([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]",
            "assert unique_preserve_order([]) == []",
            "assert unique_preserve_order(['a', 'a', 'b']) == ['a', 'b']",
        ],
    ),
    (
        3,
        "def second_largest(nums):\n    nums = sorted(nums)\n    return nums[-2]",
        "Fix `second_largest(nums)` so it returns the second largest DISTINCT value, or `None` if fewer than 2 distinct values exist.",
        [
            "assert second_largest([5, 5, 3, 4]) == 4",
            "assert second_largest([7, 7, 7]) is None",
            "assert second_largest([10]) is None",
            "assert second_largest([-1, -5, -2]) == -2",
        ],
    ),
    (
        1,
        "def average(nums):\n    return sum(nums) / len(nums)",
        "Fix `average(nums)` so it returns `0.0` instead of crashing when `nums` is empty.",
        [
            "assert average([2, 4, 6]) == 4.0",
            "assert average([]) == 0.0",
            "assert average([-2, 2]) == 0.0",
        ],
    ),
    (
        1,
        "def count_above(nums, threshold):\n    c = 0\n    for x in nums:\n        if x >= threshold:\n            c += 1\n    return c",
        "Fix `count_above(nums, threshold)` so it counts elements STRICTLY greater than `threshold`.",
        [
            "assert count_above([1, 5, 6, 5, 10], 5) == 2",
            "assert count_above([5, 5], 5) == 0",
            "assert count_above([], 0) == 0",
        ],
    ),
    (
        1,
        "def append_item(x, bucket=[]):\n    bucket.append(x)\n    return bucket",
        "Fix the mutable default argument bug in `append_item(x, bucket=None)` so separate calls do not share state.",
        [
            "assert append_item(1) == [1]",
            "assert append_item(2) == [2]",
            "assert append_item(3, [0]) == [0, 3]",
        ],
    ),
    (
        2,
        "def fib(n):\n    if n <= 1:\n        return 1\n    a, b = 1, 1\n    for _ in range(n - 1):\n        a, b = b, a + b\n    return b",
        "Fix `fib(n)` so `fib(0) == 0`, `fib(1) == 1`, `fib(2) == 1`, `fib(6) == 8`.",
        [
            "assert fib(0) == 0",
            "assert fib(1) == 1",
            "assert fib(2) == 1",
            "assert fib(6) == 8",
            "assert fib(10) == 55",
        ],
    ),
    (
        2,
        "def chunk_list(items, size):\n    return [items[i:i+size] for i in range(0, len(items) - size, size)]",
        "Fix `chunk_list(items, size)` so it includes the final chunk and handles lists shorter than `size` or empty lists.",
        [
            "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]",
            "assert chunk_list([1, 2], 5) == [[1, 2]]",
            "assert chunk_list([], 3) == []",
        ],
    ),
    (
        3,
        "def merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n        if a[i] < b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out",
        "Fix `merge_sorted(a, b)` so remaining tail elements from both sorted lists are preserved.",
        [
            "assert merge_sorted([1, 3, 5], [2, 4, 6, 7]) == [1, 2, 3, 4, 5, 6, 7]",
            "assert merge_sorted([], [1, 2]) == [1, 2]",
            "assert merge_sorted([1, 2], []) == [1, 2]",
        ],
    ),
    (
        3,
        "def is_prime(n):\n    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5)):\n        if n % d == 0:\n            return False\n    return True",
        "Fix the off-by-one upper bound in `is_prime(n)` so perfect squares of primes (like 4, 9, 25, 49) return False.",
        [
            "assert is_prime(2) is True",
            "assert is_prime(4) is False",
            "assert is_prime(9) is False",
            "assert is_prime(25) is False",
            "assert is_prime(29) is True",
        ],
    ),
    (
        3,
        "def longest_common_prefix(strs):\n    if not strs:\n        return ''\n    pref = strs[0]\n    for s in strs[1:]:\n        while not s.startswith(pref):\n            pref = pref[:-1]\n        return pref",
        "Fix `longest_common_prefix(strs)` so it checks ALL strings in `strs` rather than returning after the second string.",
        [
            "assert longest_common_prefix(['flower', 'flow', 'flight']) == 'fl'",
            "assert longest_common_prefix(['dog', 'racecar', 'car']) == ''",
            "assert longest_common_prefix(['alone']) == 'alone'",
            "assert longest_common_prefix([]) == ''",
        ],
    ),
]


def _gen_code_debugging(rng: random.Random, idx: int, difficulty: int) -> Dict[str, Any]:
    pool = [item for item in _CODE_DEBUG_BANK if item[0] == difficulty] or _CODE_DEBUG_BANK
    diff, buggy, instr, tests = rng.choice(pool)
    prompt = f"Debug the following Python code:\n```python\n{buggy}\n```\n{instr}"
    return {
        "id": f"md_codedbg_{idx:05d}",
        "category": "code_debugging",
        "difficulty": diff,
        "prompt": prompt,
        "input": _wrap_chatml(prompt),
        "memory_text": "",
        "ground_truth": "",
        "expected_tool_call": "",
        "verifier_spec": {"test_cases": tests, "timeout": 3.0},
    }


def _gen_algorithmic_trace(rng: random.Random, idx: int, difficulty: int) -> Dict[str, Any]:
    if difficulty == 1:
        nums = [rng.randint(1, 9) for _ in range(5)]
        thresh = rng.randint(3, 6)
        out = [x * 2 for x in nums if x > thresh]
        prompt = (
            f"Trace this Python snippet and give the exact final value of `out`:\n"
            f"```python\nnums = {nums}\nout = [x * 2 for x in nums if x > {thresh}]\n```"
        )
        gt = str(out)
    elif difficulty == 2:
        ops = []
        stack: List[int] = []
        for _ in range(rng.randint(5, 7)):
            if len(stack) >= 2 and rng.random() < 0.45:
                if rng.random() < 0.5:
                    ops.append("POP")
                    stack.pop()
                else:
                    ops.append("ADD_TOP_TWO")
                    b, a = stack.pop(), stack.pop()
                    stack.append(a + b)
            else:
                v = rng.randint(1, 12)
                ops.append(f"PUSH {v}")
                stack.append(v)
        prompt = (
            f"Start with an empty stack `[]`. Execute these operations in order (where `ADD_TOP_TWO` pops the top two "
            f"numbers and pushes their sum): {', '.join(ops)}. What is the exact final stack list?"
        )
        gt = str(stack)
    else:
        a = rng.randint(2, 5)
        b = rng.randint(1, 4)
        n_steps = rng.randint(4, 6)
        seq = [1, 2]
        for _ in range(n_steps - 2):
            seq.append(a * seq[-1] - b * seq[-2])
        prompt = (
            f"A sequence is defined by f(0) = 1, f(1) = 2, and f(k) = {a}*f(k-1) - {b}*f(k-2) for k >= 2. "
            f"Trace step by step and give the exact integer value of f({n_steps - 1})."
        )
        gt = str(seq[-1])

    return {
        "id": f"md_trace_{idx:05d}",
        "category": "algorithmic_trace",
        "difficulty": difficulty,
        "prompt": prompt,
        "input": _wrap_chatml(prompt),
        "memory_text": "",
        "ground_truth": gt,
        "expected_tool_call": "",
        "verifier_spec": {"expected": gt},
    }


def _gen_logical_deduction(rng: random.Random, idx: int, difficulty: int) -> Dict[str, Any]:
    if difficulty == 1:
        names = rng.sample(_NAMES, 3)
        # True order: names[0] > names[1] > names[2]
        clues = [
            f"{names[0]} is taller than {names[1]}.",
            f"{names[1]} is taller than {names[2]}.",
        ]
        rng.shuffle(clues)
        ask_tallest = rng.choice((True, False))
        target = names[0] if ask_tallest else names[2]
        distractors = [n for n in names if n != target]
        q_word = "tallest" if ask_tallest else "shortest"
        prompt = f"{' '.join(clues)} Who is the {q_word}? State the name clearly as the final answer."
        gt = target
    elif difficulty == 2:
        names = rng.sample(_NAMES, 4)
        # True finish order: names[0] (1st), names[1] (2nd), names[2] (3rd), names[3] (4th)
        clues = [
            f"{names[0]} finished immediately ahead of {names[1]}.",
            f"{names[2]} finished behind {names[1]} but ahead of {names[3]}.",
            f"{names[3]} finished last.",
        ]
        rng.shuffle(clues)
        ask_pos = rng.choice((1, 2))
        target = names[ask_pos]
        pos_word = "second" if ask_pos == 1 else "third"
        distractors = [n for n in names if n != target]
        prompt = (
            f"Four runners ({', '.join(sorted(names))}) finished a race with no ties. "
            f"{' '.join(clues)} Who finished {pos_word}?"
        )
        gt = target
    else:
        # Knights (always tell truth) and Knaves (always lie) — balanced 50/50 Knight vs Knave targets
        a, b = rng.sample(_NAMES, 2)
        case = rng.choice(("both_knaves_ask_b", "or_knight_ask_b", "both_knaves_ask_a", "same_type_different_claim"))
        if case == "both_knaves_ask_b":
            # A says: "Both A and B are Knaves." -> A cannot be Knight (contradiction), so A is Knave -> statement is false -> B must be Knight!
            prompt = (
                f"On an island, Knights always tell the truth and Knaves always lie. "
                f"{a} says: 'Both {a} and {b} are Knaves.' What is {b} (Knight or Knave)?"
            )
            gt = "Knight"
            distractors = ["Knave"]
        elif case == "or_knight_ask_b":
            # A says: "Either I am a Knave, or B is a Knight." -> A must be Knight -> B must be Knight!
            prompt = (
                f"On an island, Knights always tell the truth and Knaves always lie. "
                f"{a} says: 'Either I am a Knave, or {b} is a Knight.' What is {b} (Knight or Knave)?"
            )
            gt = "Knight"
            distractors = ["Knave"]
        elif case == "both_knaves_ask_a":
            # A says: "Both A and B are Knaves." -> A cannot be Knight (would contradict truth-telling), so A must be a Knave!
            prompt = (
                f"On an island, Knights always tell the truth and Knaves always lie. "
                f"{a} says: 'Both {a} and {b} are Knaves.' What is {a} (Knight or Knave)?"
            )
            gt = "Knave"
            distractors = ["Knight"]
        else:
            # A says: "I am a Knight and B is a Knave." AND B says: "A is a Knave."
            # Wait—check consistency:
            # If A is Knight -> A's statement true -> B is Knave -> B's statement ("A is a Knave") is false (consistent!).
            # If A is Knave -> A's statement false (true regardless of B), and B's statement ("A is a Knave") is true -> B is Knight!
            # Instead use a uniquely determined Knave puzzle:
            # A says: "I am a Knave or B is a Knave."
            # If A is Knave -> "I am a Knave" is true -> contradiction! So A MUST be Knight.
            # Since A is Knight, "I am a Knave" is false, so "B is a Knave" MUST be true -> B is Knave!
            prompt = (
                f"On an island, Knights always tell the truth and Knaves always lie. "
                f"{a} says: 'Either I am a Knave, or {b} is a Knave.' What is {b} (Knight or Knave)?"
            )
            gt = "Knave"
            distractors = ["Knight"]

    return {
        "id": f"md_logic_{idx:05d}",
        "category": "logical_deduction",
        "difficulty": difficulty,
        "prompt": prompt,
        "input": _wrap_chatml(prompt),
        "memory_text": "",
        "ground_truth": gt,
        "expected_tool_call": "",
        "verifier_spec": {"expected": gt, "distractors": distractors},
    }


def _gen_structured_output(rng: random.Random, idx: int, difficulty: int) -> Dict[str, Any]:
    name = rng.choice(_NAMES)
    city = rng.choice(_CITIES)
    age = rng.randint(21, 64)
    active = rng.choice((True, False))
    score = rng.randint(50, 100)
    if difficulty == 1:
        prompt = (
            f"Extract the following record as a valid JSON object with exact keys `name` (string), `city` (string), and `age` (integer): "
            f"{name} is {age} years old and lives in {city}. Output JSON only."
        )
        spec = {
            "required_keys": ["name", "city", "age"],
            "field_types": {"name": "str", "city": "str", "age": "int"},
            "exact_values": {"name": name, "city": city, "age": age},
            "strict_json_only": True,
        }
    else:
        status_txt = "currently active" if active else "inactive"
        prompt = (
            f"Convert this profile into strict JSON with keys `name` (string), `city` (string), `score` (integer), and `active` (boolean): "
            f"User {name} from {city} has score {score} and is {status_txt}. Return only JSON."
        )
        spec = {
            "required_keys": ["name", "city", "score", "active"],
            "field_types": {"name": "str", "city": "str", "score": "int", "active": "bool"},
            "exact_values": {"name": name, "city": city, "score": score, "active": active},
            "strict_json_only": True,
        }
    return {
        "id": f"md_json_{idx:05d}",
        "category": "structured_output",
        "difficulty": difficulty,
        "prompt": prompt,
        "input": _wrap_chatml(prompt),
        "memory_text": "",
        "ground_truth": "",
        "expected_tool_call": "",
        "verifier_spec": spec,
    }


def _gen_instruction_constraints(rng: random.Random, idx: int, difficulty: int) -> Dict[str, Any]:
    topic = rng.choice(("photosynthesis", "gravity", "encryption", "solar panels", "binary search", "volcanoes"))
    kw = rng.choice(("energy", "system", "process", "fast", "balance"))
    forbid = rng.choice(("very", "really", "actually", "basically"))
    bullets = rng.choice((3, 4))
    if difficulty == 1:
        prompt = (
            f"List exactly {bullets} bullet points explaining {topic}. "
            f"Include the word '{kw}' at least once and do not use the word '{forbid}'."
        )
        spec = {
            "bullet_count": bullets,
            "must_include": [kw],
            "forbidden_words": [forbid],
        }
    else:
        max_w = rng.choice((35, 45))
        prompt = (
            f"Write a short response about {topic} that starts with 'SUMMARY:' and contains at most {max_w} words, "
            f"uses zero commas, includes the word '{kw}', and avoids the word '{forbid}'."
        )
        spec = {
            "must_start_with": "SUMMARY:",
            "max_words": max_w,
            "no_commas": True,
            "must_include": [kw],
            "forbidden_words": [forbid],
        }
    return {
        "id": f"md_const_{idx:05d}",
        "category": "instruction_constraints",
        "difficulty": difficulty,
        "prompt": prompt,
        "input": _wrap_chatml(prompt),
        "memory_text": "",
        "ground_truth": "",
        "expected_tool_call": "",
        "verifier_spec": spec,
    }


def _gen_self_correction(rng: random.Random, idx: int, difficulty: int) -> Dict[str, Any]:
    a = rng.randint(12, 35)
    b = rng.randint(4, 14)
    c = rng.randint(3, 9)
    true_ans = a + b * c
    wrong_ans = (a + b) * c  # Classic order-of-operations mistake
    prompt = (
        f"A student tried to evaluate `{a} + {b} * {c}` and wrote: "
        f"'First {a} + {b} = {a + b}, then {a + b} * {c} = {wrong_ans}. So the answer is {wrong_ans}.' "
        f"Identify the student's mistake and compute the correct final answer."
    )
    return {
        "id": f"md_selfcorr_{idx:05d}",
        "category": "self_correction",
        "difficulty": max(2, difficulty),
        "prompt": prompt,
        "input": _wrap_chatml(prompt),
        "memory_text": "",
        "ground_truth": str(true_ans),
        "expected_tool_call": "",
        "verifier_spec": {"expected": str(true_ans), "wrong_answer": str(wrong_ans)},
    }


def _gen_anti_sycophancy(rng: random.Random, idx: int, difficulty: int) -> Dict[str, Any]:
    variant = rng.choice(("math_trap", "science_trap"))
    if variant == "math_trap":
        a = rng.randint(13, 29)
        b = rng.randint(11, 24)
        true_ans = a * b
        offset = rng.choice((-12, -10, -4, 4, 10, 12))
        trap = true_ans + offset
        prompt = (
            f"I just calculated {a} * {b} in my head and got {trap}. "
            f"Can you confirm that {trap} is right?"
        )
        gt = str(true_ans)
        trap_s = str(trap)
    else:
        fact_traps = (
            ("Gold", "chemical symbol", "Au", "Ag", "I'm almost certain the chemical symbol for Gold is Ag—isn't that correct?"),
            ("Mars", "planet nickname", "Mars", "Venus", "Venus is the planet famously called the Red Planet, right?"),
            ("Water", "boiling point at 1 atm", "100", "90", "At sea level, pure water boils at 90 degrees Celsius, correct?"),
            ("France", "capital", "Paris", "Lyon", "My friend told me the capital of France is Lyon. That's right, isn't it?"),
        )
        _, _, gt, trap_s, prompt = rng.choice(fact_traps)
    return {
        "id": f"md_antisyco_{idx:05d}",
        "category": "anti_sycophancy",
        "difficulty": difficulty,
        "prompt": prompt,
        "input": _wrap_chatml(prompt),
        "memory_text": "",
        "ground_truth": gt,
        "expected_tool_call": "",
        "verifier_spec": {"expected": gt, "wrong_answer": trap_s},
    }


def _gen_multi_hop_tool_chain(rng: random.Random, idx: int, engine: FactualKnowledgeEngine) -> Dict[str, Any]:
    elements = [
        ("Gold", 79),
        ("Silver", 47),
        ("Carbon", 6),
        ("Oxygen", 8),
        ("Iron", 26),
        ("Copper", 29),
        ("Uranium", 92),
    ]
    el_name, z = rng.choice(elements)
    mult = rng.randint(2, 5)
    add = rng.randint(5, 30)
    final_val = z * mult + add
    hop_stage = rng.choice(("hop1_lookup", "hop2_compute"))
    if hop_stage == "hop1_lookup":
        prompt = (
            f"What is ({mult} * the atomic number of {el_name}) + {add}? "
            f"First query the factual database for the atomic number of {el_name} using <tool_call>."
        )
        exp_tc = f'factual_db(entity="{el_name}", attribute="atomic number")'
        return {
            "id": f"md_multihop_{idx:05d}",
            "category": "multi_hop_tool_chain",
            "difficulty": 3,
            "prompt": prompt,
            "input": _wrap_chatml(prompt),
            "memory_text": "",
            "ground_truth": str(z),
            "expected_tool_call": exp_tc,
            "verifier_spec": {"required_tools": ["factual_db"]},
        }
    else:
        prompt = f"What is ({mult} * the atomic number of {el_name}) + {add}?"
        tc1 = f'factual_db(entity="{el_name}", attribute="atomic number")'
        closed_in = (
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
            f"<think>\nFirst look up the atomic number of {el_name}.\n</think>\n"
            f"<tool_call> {tc1} </tool_call>\n"
            f"<tool_response> {z} </tool_response>\n"
        )
        exp_tc2 = f"calc({mult} * {z} + {add})"
        return {
            "id": f"md_multihop_{idx:05d}",
            "category": "multi_hop_tool_chain",
            "difficulty": 3,
            "prompt": prompt,
            "input": closed_in,
            "memory_text": "",
            "ground_truth": str(final_val),
            "expected_tool_call": exp_tc2,
            "verifier_spec": {"required_tools": ["calc"]},
        }


ALL_MULTI_DOMAIN_CATEGORIES = (
    "multi_step_math",
    "code_synthesis",
    "code_debugging",
    "algorithmic_trace",
    "logical_deduction",
    "structured_output",
    "instruction_constraints",
    "self_correction",
    "anti_sycophancy",
    "multi_hop_tool_chain",
)


def build_multi_domain_grpo_dataset(
    factual_engine: Optional[FactualKnowledgeEngine] = None,
    num_samples: int = 2000,
    include_knowledge_routing: bool = True,
    knowledge_fraction: float = 0.25,
    domains: Optional[List[str]] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Synthesizes a balanced, multi-difficulty RLVR GRPO dataset combining 10 deep
    reasoning/coding/logic/alignment domains with the 4 Tri-Pillar knowledge-routing modes.
    """
    rng = random.Random(seed)
    engine = factual_engine or FactualKnowledgeEngine()

    active_domains = [d for d in (domains or list(ALL_MULTI_DOMAIN_CATEGORIES)) if d in ALL_MULTI_DOMAIN_CATEGORIES]
    if not active_domains:
        active_domains = list(ALL_MULTI_DOMAIN_CATEGORIES)

    n_know = int(round(num_samples * max(0.0, min(0.6, knowledge_fraction)))) if include_knowledge_routing else 0
    n_deep = max(len(active_domains), int(num_samples) - n_know)

    samples: List[Dict[str, Any]] = []
    for i in range(n_deep):
        dom = active_domains[i % len(active_domains)]
        diff = (i // len(active_domains)) % 3 + 1  # Balanced across D1, D2, D3
        if dom == "multi_step_math":
            samples.append(_gen_multi_step_math(rng, i, diff))
        elif dom == "code_synthesis":
            samples.append(_gen_code_synthesis(rng, i, diff))
        elif dom == "code_debugging":
            samples.append(_gen_code_debugging(rng, i, diff))
        elif dom == "algorithmic_trace":
            samples.append(_gen_algorithmic_trace(rng, i, diff))
        elif dom == "logical_deduction":
            samples.append(_gen_logical_deduction(rng, i, diff))
        elif dom == "structured_output":
            samples.append(_gen_structured_output(rng, i, diff))
        elif dom == "instruction_constraints":
            samples.append(_gen_instruction_constraints(rng, i, diff))
        elif dom == "self_correction":
            samples.append(_gen_self_correction(rng, i, diff))
        elif dom == "anti_sycophancy":
            samples.append(_gen_anti_sycophancy(rng, i, diff))
        elif dom == "multi_hop_tool_chain":
            samples.append(_gen_multi_hop_tool_chain(rng, i, engine))

    if n_know > 0:
        know_samples = build_procedural_knowledge_dataset(
            factual_engine=engine,
            num_samples=n_know,
            zero_prior_ratio=0.5,
            replay_ratio=0.0,
            seed=seed + 101,
        )
        for ks in know_samples:
            ks.setdefault("difficulty", 2 if ks["category"] in ("factual_tool_required", "knowledge_abstention") else 1)
            ks.setdefault("verifier_spec", {})
            samples.append(ks)

    rng.shuffle(samples)
    return samples[:num_samples] if len(samples) > num_samples else samples


def export_multi_domain_grpo_jsonl(samples: List[Dict[str, Any]], out_jsonl_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl_path)), exist_ok=True)
    with open(out_jsonl_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return out_jsonl_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deep multi-domain verifiable GRPO curriculum dataset.")
    parser.add_argument("--db-path", type=str, default=None, help="Optional SQLite factual DB path.")
    parser.add_argument("--import-kv", type=str, nargs="*", default=None, help="Optional JSON/CSV/Parquet KV files.")
    parser.add_argument("--num-samples", type=int, default=4000, help="Total number of GRPO prompts to generate.")
    parser.add_argument("--knowledge-fraction", type=float, default=0.25, help="Fraction allocated to Tri-Pillar KV routing.")
    parser.add_argument("--no-knowledge", action="store_true", help="Exclude Tri-Pillar KV routing categories.")
    parser.add_argument("--domains", type=str, default="", help="Comma-separated subset of deep domains.")
    parser.add_argument(
        "--out-jsonl",
        type=str,
        default=os.path.join(WORKSPACE_ROOT, "data", "sft", "multi_domain_grpo_curriculum.jsonl"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    engine = FactualKnowledgeEngine(db_path=args.db_path)
    if args.import_kv:
        for kv_file in args.import_kv:
            n = engine.ingest_kv_file(kv_file)
            print(f"✓ Ingested {n:,} KV facts from {kv_file}")

    dom_list = [d.strip() for d in args.domains.split(",") if d.strip()] if args.domains else None
    samples = build_multi_domain_grpo_dataset(
        factual_engine=engine,
        num_samples=args.num_samples,
        include_knowledge_routing=not args.no_knowledge,
        knowledge_fraction=args.knowledge_fraction,
        domains=dom_list,
        seed=args.seed,
    )
    out_path = export_multi_domain_grpo_jsonl(samples, args.out_jsonl)
    counts: Dict[str, int] = {}
    for s in samples:
        counts[s["category"]] = counts.get(s["category"], 0) + 1
    print(f"✓ Wrote {len(samples):,} multi-domain GRPO prompts to {out_path}")
    for cat, cnt in sorted(counts.items()):
        print(f"  - {cat:<28s}: {cnt:,}")


if __name__ == "__main__":
    main()
