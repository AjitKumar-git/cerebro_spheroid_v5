#!/usr/bin/env python3
"""
Evaluation script to compare baseline vs latest CerebroSpheroid v5 model.
"""

import os
import sys
import torch

# Add parent directory to path for relative imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minimal_tool_mvp.dataset_generator import ToolTrace
from minimal_tool_mvp.model import MinimalToolModel
from minimal_tool_mvp.schema_validator import DeterministicToolExecutor
from minimal_tool_mvp.tokenizer import MinimalTokenizer
from minimal_tool_mvp.evaluate import evaluate_system, clean_text_for_comparison

def main():
    # Load checkpoint path configuration (repo-relative with optional env overrides)
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    checkpoints_dir = os.environ.get("CEREBRO_CHECKPOINTS_DIR", os.path.join(repo_root, "checkpoints"))
    test_traces_path = os.environ.get("CEREBRO_TEST_TRACES_PATH", os.path.join(repo_root, "data", "test_traces.json"))
    
    # Get list of available checkpoints
    checkpoint_files = [f for f in os.listdir(checkpoints_dir) if f.endswith('.pt')]
    
    # Sort by filename to get consistent ordering
    checkpoint_files.sort()
    
    baseline_file = "v5_small_best.pt"
    latest_file = "v5_small_latest.pt"
    
    # Verify these files exist
    if baseline_file not in checkpoint_files:
        print(f"Warning: Baseline file {baseline_file} not found, using first: {checkpoint_files[0]}")
        baseline_file = checkpoint_files[0]
    if latest_file not in checkpoint_files:
        print(f"Warning: Latest file {latest_file} not found, using last: {checkpoint_files[-1]}")
        latest_file = checkpoint_files[-1]
    
    print("=" * 80)
    print("CerebroSpheroid v5 Model Evaluation")
    print("=" * 80)
    print(f"Baseline: {baseline_file}")
    print(f"Latest: {latest_file}")
    print("=" * 80)
    
    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = MinimalTokenizer()
    
    # Load test traces
    print("\nLoading test traces...")
    test_traces = []
    with open(test_traces_path, 'r') as f:
        data = json.load(f)
        for trace in data['traces']:
            test_traces.append(ToolTrace(**trace))
    print(f"Loaded {len(test_traces)} test traces")
    
    # Evaluate baseline model
    print("\n" + "=" * 80)
    print("Evaluating Baseline Model...")
    print("=" * 80)
    baseline_model = MinimalToolModel.from_checkpoint(checkpoints_dir + "/" + baseline_file, tokenizer)
    baseline_report = evaluate_system("baseline", baseline_model, test_traces, tokenizer)
    
    # Evaluate latest model
    print("\n" + "=" * 80)
    print("Evaluating Latest Model...")
    print("=" * 80)
    latest_model = MinimalToolModel.from_checkpoint(checkpoints_dir + "/" + latest_file, tokenizer)
    latest_report = evaluate_system("latest", latest_model, test_traces, tokenizer)
    
    # Print comparison results
    print("\n" + "=" * 80)
    print("Evaluation Results Comparison")
    print("=" * 80)
    
    print("\nBaseline Model:")
    print(f"  Direct-answer accuracy: {baseline_report.direct_answer_accuracy:.2%}")
    print(f"  Overall accuracy: {baseline_report.overall_accuracy:.2%}")
    print(f"  Policy accuracy: {baseline_report.policy_correct / max(baseline_report.total_samples, 1):.2%}")
    print(f"  Unnecessary calls: {baseline_report.unnecessary_calls} ({baseline_report.unnecessary_calls/max(baseline_report.total_samples, 1):.2%} if called)")
    print(f"  Missed calls: {baseline_report.missed_calls} ({baseline_report.missed_calls/max(baseline_report.total_samples, 1):.2%} if should call)")
    
    print("\nLatest Model:")
    print(f"  Direct-answer accuracy: {latest_report.direct_answer_accuracy:.2%}")
    print(f"  Overall accuracy: {latest_report.overall_accuracy:.2%}")
    print(f"  Policy accuracy: {latest_report.policy_correct / max(latest_report.total_samples, 1):.2%}")
    print(f"  Unnecessary calls: {latest_report.unnecessary_calls} ({latest_report.unnecessary_calls/max(latest_report.total_samples, 1):.2%} if called)")
    print(f"  Missed calls: {latest_report.missed_calls} ({latest_report.missed_calls/max(latest_report.total_samples, 1):.2%} if should call)")
    
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    
    # Compare key metrics
    if latest_report.overall_accuracy > baseline_report.overall_accuracy:
        improvement = (latest_report.overall_accuracy - baseline_report.overall_accuracy) * 100
        print(f"✓ Overall accuracy improved by {improvement:.2f}%")
    elif latest_report.overall_accuracy < baseline_report.overall_accuracy:
        decrease = (baseline_report.overall_accuracy - latest_report.overall_accuracy) * 100
        print(f"✗ Overall accuracy decreased by {decrease:.2f}%")
    else:
        print("  Overall accuracy unchanged")
    
    if latest_report.direct_answer_accuracy > baseline_report.direct_answer_accuracy:
        improvement = (latest_report.direct_answer_accuracy - baseline_report.direct_answer_accuracy) * 100
        print(f"✓ Direct-answer accuracy improved by {improvement:.2f}%")
    elif latest_report.direct_answer_accuracy < baseline_report.direct_answer_accuracy:
        decrease = (baseline_report.direct_answer_accuracy - latest_report.direct_answer_accuracy) * 100
        print(f"✗ Direct-answer accuracy decreased by {decrease:.2f}%")
    else:
        print("  Direct-answer accuracy unchanged")
    
    # Check policy accuracy
    baseline_policy = baseline_report.policy_correct / max(baseline_report.total_samples, 1)
    latest_policy = latest_report.policy_correct / max(latest_report.total_samples, 1)
    
    if latest_policy > baseline_policy:
        improvement = (latest_policy - baseline_policy) * 100
        print(f"✓ Policy accuracy improved by {improvement:.2f}%")
    elif latest_policy < baseline_policy:
        decrease = (baseline_policy - latest_policy) * 100
        print(f"✗ Policy accuracy decreased by {decrease:.2f}%")
    else:
        print("  Policy accuracy unchanged")
    
    print("\n" + "=" * 80)
    print("Evaluation complete!")
    print("=" * 80)

if __name__ == "__main__":
    import json
    main()
