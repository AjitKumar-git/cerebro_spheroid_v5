"""
Unit test for CerebroSpheroid V5 Agentic Harness (Pure Python / JAX-compatible)
Tests:
1. ActionType enum & ACTION_NAMES mapping
2. SandboxedToolExecutor (bash, python, calculator, file_read)
3. execute_agentic_tool dispatch helper
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.agentic_harness import (
    ACTION_NAMES,
    ActionType,
    SandboxedToolExecutor,
    execute_agentic_tool,
)


def test_action_type_enum_and_names():
    for action in ActionType:
        assert action in ACTION_NAMES
        assert isinstance(ACTION_NAMES[action], str) and len(ACTION_NAMES[action]) > 0


def test_sandboxed_executor():
    with tempfile.TemporaryDirectory() as tmpdir:
        executor = SandboxedToolExecutor(workspace_root=tmpdir)

        # Calculator test
        calc_out = executor.execute_calculator("2 * (3 + 4)")
        assert calc_out == "14", f"Expected '14', got '{calc_out}'"

        # Python test
        py_out = executor.execute_python("print(7 * 6)")
        assert py_out == "42", f"Expected '42', got '{py_out}'"

        # Bash test
        bash_out = executor.execute_bash("echo 'cerebro'")
        assert bash_out == "cerebro", f"Expected 'cerebro', got '{bash_out}'"

        # File write and read test
        test_file = os.path.join(tmpdir, "test.txt")
        with open(test_file, "w") as f:
            f.write("cortical mantle active")
        read_out = executor.execute_file_read("test.txt")
        assert read_out == "cortical mantle active", f"Expected 'cortical mantle active', got '{read_out}'"


def test_execute_agentic_tool_dispatch():
    with tempfile.TemporaryDirectory() as tmpdir:
        out = execute_agentic_tool("calc(12 * 12)", workspace_root=tmpdir)
        assert out == "144", f"Expected '144', got '{out}'"
        py_out = execute_agentic_tool("python(print(21 + 21))", workspace_root=tmpdir)
        assert py_out == "42", f"Expected '42', got '{py_out}'"
        json_out = execute_agentic_tool(
            '{"name": "calculator", "arguments": {"expression": "12 * 12"}}',
            workspace_root=tmpdir,
        )
        assert json_out == "144", f"Expected '144', got '{json_out}'"


if __name__ == "__main__":
    test_action_type_enum_and_names()
    test_sandboxed_executor()
    test_execute_agentic_tool_dispatch()
    print("\nAll Agentic Harness tests PASSED successfully!")
