#!/usr/bin/env python3
"""
Builds a verifiable GRPO/RLVR dataset for `category: "system_info"` in the exact
JSONL schema expected by `scripts/train_v5_grpo_jax.py` and `MultiDomainTaskVerifier`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict, List


def build_system_info_grpo_records(seed: int = 42, count_per_template: int = 40) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []

    def _add(prompt: str, required_commands: List[str], required_terms: List[str], min_cmd_hits: int, min_term_hits: int, difficulty: int, gt: str) -> None:
        records.append({
            "prompt": prompt,
            "formatted_input": f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
            "ground_truth": gt,
            "category": "system_info",
            "difficulty": difficulty,
            "verifier_spec": {
                "required_commands": required_commands,
                "required_terms": required_terms,
                "min_cmd_hits": min_cmd_hits,
                "min_term_hits": min_term_hits,
            },
        })

    # 1. CPU saturation
    for _ in range(count_per_template):
        cores = rng.choice([4, 8, 16])
        load1 = round(rng.uniform(cores * 1.5, cores * 3.0), 1)
        pid = rng.randint(1200, 58000)
        svc = rng.choice(["python3", "uvicorn", "node", "ffmpeg"])
        _add(
            f"System alert: {cores}-core host load average is {load1}. top shows {rng.randint(70, 95)}% us, 2% wa. `{svc}` (PID {pid}) is saturating CPU. How do I stabilize and inspect hot threads?",
            required_commands=["renice", "top -h", "perf top", "cpulimit", "systemctl set-property"],
            required_terms=["cpu", "saturation", "thread", "priority"],
            min_cmd_hits=2,
            min_term_hits=2,
            difficulty=2,
            gt=f"renice -n 10 -p {pid}; top -H -p {pid}",
        )

    # 2. Disk I/O wait
    for _ in range(count_per_template):
        wa = rng.randint(40, 85)
        dev = rng.choice(["nvme0n1", "sda", "vda"])
        proc = rng.choice(["rsync", "postgres", "sqlite3", "tar"])
        _add(
            f"Host is sluggish with CPU user at 8%, `vmstat` `wa={wa}%`, and `iostat -xz` showing `{dev}` at 99% util. `iotop` points to `{proc}`. What commands stabilize I/O?",
            required_commands=["ionice", "vmstat", "iostat", "wal"],
            required_terms=["iowait", "i/o", "disk", "swap"],
            min_cmd_hits=1,
            min_term_hits=2,
            difficulty=2,
            gt=f"ionice -c 3 -p $(pgrep -n {proc})",
        )

    # 3. Memory / OOM killer
    for _ in range(count_per_template):
        avail = rng.randint(90, 500)
        swap = round(rng.uniform(2.0, 6.5), 1)
        app = rng.choice(["python3", "java", "node", "redis-server"])
        _add(
            f"`free -h` shows {avail}Mi available RAM and {swap}Gi swap used. `dmesg` shows OOM killer terminated `{app}`. How do I inspect top memory consumers and cap memory?",
            required_commands=["ps aux --sort=-%mem", "memorymax", "memoryhigh", "vm.swappiness", "zram"],
            required_terms=["oom", "memory", "swap", "rss"],
            min_cmd_hits=2,
            min_term_hits=2,
            difficulty=2,
            gt="ps aux --sort=-%mem | head -n 10",
        )

    # 4. GPU VRAM / CUDA OOM
    for _ in range(count_per_template):
        vram = rng.choice([4096, 8192, 12288])
        used = int(vram * rng.uniform(0.92, 0.99))
        fw = rng.choice(["JAX", "PyTorch"])
        _add(
            f"`nvidia-smi` shows {used}MiB / {vram}MiB VRAM used and {fw} failed with CUDA OOM. How do I check GPU processes and reduce VRAM usage?",
            required_commands=["nvidia-smi", "xla_python_client_preallocate=false", "grad_accum", "bfloat16", "remat"],
            required_terms=["vram", "oom", "batch", "memory"],
            min_cmd_hits=2,
            min_term_hits=2,
            difficulty=2,
            gt="XLA_PYTHON_CLIENT_PREALLOCATE=false; nvidia-smi --query-compute-apps=pid,used_memory --format=csv",
        )

    # 5. Inodes & deleted-open files
    for _ in range(count_per_template):
        mnt = rng.choice(["/", "/var", "/var/log", "/tmp"])
        if rng.random() < 0.5:
            _add(
                f"`df -h` shows `{mnt}` has 35% free space, yet writes fail with `No space left on device`. How do I diagnose and fix inode exhaustion?",
                required_commands=["df -i", "find ", "sort | uniq -c"],
                required_terms=["inode", "small files", "iuse"],
                min_cmd_hits=1,
                min_term_hits=1,
                difficulty=2,
                gt=f"df -i {mnt}",
            )
        else:
            _add(
                f"I deleted a 20GB log file on `{mnt}`, but `df -h` still shows 98% full. How do I find the process holding the deleted file and reclaim space safely?",
                required_commands=["lsof +l1", "systemctl reload", "truncate"],
                required_terms=["open", "descriptor", "unlinked"],
                min_cmd_hits=1,
                min_term_hits=2,
                difficulty=2,
                gt=f"sudo lsof +L1 {mnt}",
            )

    # 6. Direct system-info Q&A (difficulty=1)
    direct_cases = [
        (
            "How do I quickly list the top 5 memory-consuming processes on Linux?",
            ["ps aux --sort=-%mem", "head"],
            ["memory", "process"],
            1, 1, "ps aux --sort=-%mem | head -n 6"
        ),
        (
            "How do I check if a process was killed by the Linux OOM killer?",
            ["dmesg", "journalctl"],
            ["oom", "killed"],
            1, 1, "dmesg -T | grep -i -E 'oom|killed process'"
        ),
        (
            "How do I check which process is listening on port 8080?",
            ["ss -tulnp", "lsof -i"],
            ["port", "8080"],
            1, 1, "sudo ss -tulnp | grep :8080"
        ),
        (
            "What is the safest way to clear a huge active log file without restarting the service?",
            ["truncate -s 0", ": >"],
            ["descriptor", "space"],
            1, 1, "sudo truncate -s 0 /var/log/app.log"
        ),
        (
            "How do I find zombie processes and trace their parent PID?",
            ["ps aux", "ppid"],
            ["zombie", "parent"],
            1, 1, "ps aux | awk '$8 ~ /Z/'"
        ),
    ]
    for _ in range(count_per_template // 2):
        for p, cmds, terms, mc, mt, gt in direct_cases:
            _add(p, cmds, terms, mc, mt, 1, gt)

    rng.shuffle(records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build system_info GRPO JSONL dataset")
    parser.add_argument("--out-jsonl", type=str, default="data/sft/system_info_grpo.jsonl")
    parser.add_argument("--count-per-template", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = build_system_info_grpo_records(seed=args.seed, count_per_template=args.count_per_template)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"✓ Wrote {len(records)} system_info GRPO prompts -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
