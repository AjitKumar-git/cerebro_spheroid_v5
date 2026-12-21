#!/usr/bin/env python3
"""
Builds a narrow-domain SFT dataset for `v5_micro` as a custom System Monitor AI
and assistant for application optimization and system stability.

Outputs JSONL records with {"prompt": ..., "response": ...} in ChatML-ready format
to `data/sft/system_monitor_sft.jsonl` (and a held-out `system_monitor_val.jsonl`).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List


def _make_cpu_load_examples(rng: random.Random) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    services = ["python3", "uvicorn", "node", "java", "ffmpeg", "gcc", "dockerd", "postgres"]
    for _ in range(30):
        cores = rng.choice([4, 8, 12, 16])
        load1 = round(rng.uniform(cores * 1.6, cores * 3.5), 2)
        load5 = round(load1 * rng.uniform(0.75, 0.95), 2)
        load15 = round(load5 * rng.uniform(0.65, 0.9), 2)
        us = rng.randint(68, 95)
        sy = rng.randint(3, 18)
        wa = rng.randint(0, 8)
        svc = rng.choice(services)
        pid = rng.randint(1024, 64000)
        prompt = (
            f"System alert: {cores}-core host load average is {load1}, {load5}, {load15}. "
            f"top shows {us}% us, {sy}% sy, {wa}% wa. Process `{svc}` (PID {pid}) is at {rng.randint(250, cores*95)}% CPU. "
            f"How do I stabilize the system and optimize this app?"
        )
        think = (
            f"Load {load1} exceeds {cores} cores, indicating CPU saturation. "
            f"User-space {us}% dominates over iowait {wa}%, so `{svc}` (PID {pid}) is compute/thread bound."
        )
        resp = (
            f"<think>\n{think}\n</think>\n"
            f"**Diagnosis:** CPU saturation (`load1={load1}` on {cores} cores, `{us}% us`). `{svc}` (PID {pid}) is hogging threads.\n"
            f"**Immediate Stabilization:**\n"
            f"1. Lower priority so SSH/UI stays responsive: `sudo renice -n 10 -p {pid}`\n"
            f"2. Pin or cap CPU quota if needed: `cpulimit -p {pid} -l {cores * 40}` or `systemctl set-property <unit> CPUQuota=70%`\n"
            f"**App Optimization:**\n"
            f"- Inspect hot threads: `top -H -p {pid}` or `perf top -p {pid}`\n"
            f"- Cap worker/thread pools (e.g., `OMP_NUM_THREADS={max(2, cores//2)}`, `WEB_CONCURRENCY={cores}`) to stop context-switch thrashing."
        )
        items.append({"prompt": prompt, "response": resp})
    return items


def _make_iowait_examples(rng: random.Random) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    devs = ["nvme0n1", "sda", "vda", "mmcblk0"]
    for _ in range(25):
        wa = rng.randint(35, 88)
        await_ms = round(rng.uniform(45.0, 420.0), 1)
        util = rng.randint(92, 100)
        dev = rng.choice(devs)
        proc = rng.choice(["rsync", "postgres", "sqlite3", "journald", "docker", "tar", "python3"])
        prompt = (
            f"Host feels frozen even though CPU user% is only {rng.randint(4, 15)}%. "
            f"`vmstat` shows `wa={wa}%`, and `iostat -xz` reports `{dev}` at `{util}% util` with `await={await_ms}ms`. "
            f"`iotop` points to `{proc}`."
        )
        think = (
            f"High iowait ({wa}%) with {util}% disk utilization and {await_ms}ms await means storage I/O bottleneck, not CPU."
        )
        resp = (
            f"<think>\n{think}\n</think>\n"
            f"**Diagnosis:** Disk I/O saturation on `/dev/{dev}` (`{util}% util`, `await={await_ms}ms`, `{wa}% iowait`) driven by `{proc}`.\n"
            f"**Immediate Stabilization:**\n"
            f"1. Throttle `{proc}` I/O priority to idle class: `sudo ionice -c 3 -p $(pgrep -n {proc})`\n"
            f"2. Check if swap is thrashing: `vmstat 1 5` (watch `si`/`so`).\n"
            f"**Optimization:**\n"
            f"- Batch small sync writes / fsyncs (e.g., SQLite `PRAGMA synchronous=NORMAL; PRAGMA journal_mode=WAL;`).\n"
            f"- Increase `vm.dirty_background_ratio` / use async buffered writes for `{proc}`."
        )
        items.append({"prompt": prompt, "response": resp})
    return items


def _make_memory_oom_examples(rng: random.Random) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    apps = ["python3", "java", "node", "redis-server", "chrome", "gunicorn", "celery"]
    for _ in range(30):
        total_gb = rng.choice([8, 16, 32, 64])
        used_gb = round(total_gb * rng.uniform(0.89, 0.98), 1)
        avail_mb = rng.randint(120, 650)
        swap_used = round(rng.uniform(1.8, 7.5), 1)
        app = rng.choice(apps)
        pid = rng.randint(2000, 55000)
        prompt = (
            f"`free -h` shows {used_gb}Gi/{total_gb}Gi RAM used, only {avail_mb}Mi available, and {swap_used}Gi swap used. "
            f"`dmesg` logged `Out of memory: Killed process {pid} ({app})`. How do I prevent OOM crashes?"
        )
        think = (
            f"Only {avail_mb}Mi RAM left and {swap_used}Gi swap active; kernel OOM killer terminated `{app}` (PID {pid}). Need memory cap + swap/leak fix."
        )
        resp = (
            f"<think>\n{think}\n</think>\n"
            f"**Diagnosis:** Memory exhaustion (`{avail_mb}Mi` available, `{swap_used}Gi` swap) triggered kernel OOM killer on `{app}`.\n"
            f"**Immediate Stabilization:**\n"
            f"1. Inspect top RSS consumers: `ps aux --sort=-%mem | head -n 10`\n"
            f"2. Add systemd memory guard so one app cannot crash the host: `MemoryHigh={int(total_gb*0.7)}G` and `MemoryMax={int(total_gb*0.85)}G`.\n"
            f"**Long-Term Stability & App Fix:**\n"
            f"- Enable `zram` or tune `sudo sysctl vm.swappiness=10` to reduce swap thrashing.\n"
            f"- Cap `{app}` worker count / heap (or enable periodic worker recycling like `--max-requests 1000`) to contain leaks."
        )
        items.append({"prompt": prompt, "response": resp})
    return items


def _make_gpu_vram_examples(rng: random.Random) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    frameworks = ["JAX", "PyTorch", "vLLM", "TensorRT"]
    for _ in range(25):
        vram_gb = rng.choice([4, 6, 8, 12, 16, 24])
        used_mb = int(vram_gb * 1024 * rng.uniform(0.92, 0.99))
        temp = rng.randint(72, 88)
        fw = rng.choice(frameworks)
        prompt = (
            f"`nvidia-smi` shows {used_mb}MiB / {vram_gb*1024}MiB VRAM used at {temp}C, and my {fw} job crashed with CUDA OOM. "
            f"How do I optimize memory and keep it stable?"
        )
        think = (
            f"{fw} hit {used_mb}MiB/{vram_gb*1024}MiB VRAM limit. Need to cut activation/allocator overhead and watch {temp}C thermals."
        )
        extra = (
            "- Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_PYTHON_CLIENT_MEM_FRACTION=0.80`."
            if fw == "JAX"
            else "- Use `torch.cuda.empty_cache()` sparingly, enable `bfloat16`/`fp16` AMP, and `gradient_checkpointing`."
        )
        resp = (
            f"<think>\n{think}\n</think>\n"
            f"**Diagnosis:** GPU VRAM exhaustion ({used_mb}MiB / {vram_gb*1024}MiB) in {fw}; GPU temp is {temp}C.\n"
            f"**Immediate Checks:**\n"
            f"1. Kill stale GPU processes: `nvidia-smi --query-compute-apps=pid,used_memory --format=csv`\n"
            f"2. Reduce micro-batch size (`batch_size`) and increase `grad_accum` to preserve effective batch size.\n"
            f"**{fw} Optimization:**\n"
            f"{extra}\n"
            f"- Enable activation rematerialization (`remat=True`) and compact optimizer states (`bfloat16`)."
        )
        items.append({"prompt": prompt, "response": resp})
    return items


def _make_disk_inode_examples(rng: random.Random) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    mounts = ["/", "/var", "/var/log", "/home", "/tmp"]
    for _ in range(25):
        mnt = rng.choice(mounts)
        pct = rng.randint(94, 100)
        ipct = rng.randint(85, 100)
        mode = rng.choice(["space", "inode", "deleted_open"])
        if mode == "space":
            prompt = f"`df -h` shows `{mnt}` is at {pct}% capacity and apps are failing to write logs or checkpoints."
            think = f"Filesystem `{mnt}` is {pct}% full; must find largest directories/logs safely without breaking active services."
            resp = (
                f"<think>\n{think}\n</think>\n"
                f"**Diagnosis:** Disk space exhaustion on `{mnt}` ({pct}% used).\n"
                f"**Safe Cleanup:**\n"
                f"1. Locate top space hogs: `sudo du -xhd1 {mnt} | sort -hr | head -n 15`\n"
                f"2. Vacuum systemd journal: `sudo journalctl --vacuum-size=200M`\n"
                f"3. Prune unused Docker artifacts (if used): `docker system prune -af --volumes`.\n"
                f"**Prevention:** Configure `logrotate` with `maxsize` and `compress`, and alert at 85% usage."
            )
        elif mode == "inode":
            prompt = f"`df -h` says `{mnt}` has 40% free space, yet writes fail with `No space left on device`. `df -i` shows {ipct}% IUse%."
            think = f"Space exists, but inodes on `{mnt}` are at {ipct}% due to millions of tiny files."
            resp = (
                f"<think>\n{think}\n</think>\n"
                f"**Diagnosis:** Inode exhaustion on `{mnt}` (`IUse%={ipct}%`), caused by many small files (cache, sessions, temp).\n"
                f"**Fix:**\n"
                f"1. Find directories with the most files: `sudo find {mnt} -xdev -printf '%h\\n' | sort | uniq -c | sort -nr | head -n 10`\n"
                f"2. Clean stale temp/cache files older than 7 days: `find /tmp -type f -mtime +7 -delete`.\n"
                f"**Optimization:** Batch small objects into SQLite/tar/parquet instead of creating millions of individual files."
            )
        else:
            prompt = f"I deleted a huge 20GB log file on `{mnt}`, but `df -h` still shows {pct}% full. Why?"
            think = "A running process still holds an open file descriptor to the unlinked file, so kernel cannot reclaim blocks."
            resp = (
                f"<think>\n{think}\n</think>\n"
                f"**Diagnosis:** Unlinked-but-open file descriptor holding disk blocks on `{mnt}`.\n"
                f"**Fix:**\n"
                f"1. Find the process holding deleted files: `sudo lsof +L1 {mnt}`\n"
                f"2. Reload or restart that service gracefully (e.g., `sudo systemctl reload <service>`), or truncate instead of `rm`: `: > /path/to/file.log`."
            )
        items.append({"prompt": prompt, "response": resp})
    return items


def _make_app_stability_examples(rng: random.Random) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    scenarios = [
        (
            "My FastAPI / uvicorn service slows down under 200 concurrent users even though CPU is at 30%.",
            "Low CPU with slow concurrency points to blocking I/O inside async endpoints or exhausted DB/thread pools.",
            "**Diagnosis:** Event-loop blocking or connection-pool starvation (CPU idle at 30% while latency climbs).\n"
            "**Optimization:**\n"
            "1. Move blocking sync calls (`requests`, sync SQL, heavy CPU) out of `async def` into `asyncio.to_thread()` or async drivers (`httpx`, `asyncpg`).\n"
            "2. Tune worker & pool sizes: set `uvicorn --workers <cores>` and increase DB `pool_size` + `max_overflow`.\n"
            "3. Profile slow endpoints with `py-spy top --pid <PID>`."
        ),
        (
            "My systemd service keeps crash-looping every 2 seconds and flooding logs.",
            "Tight restart loop with no backoff wastes CPU and fills logs. Need RestartSec and StartLimitBurst.",
            "**Diagnosis:** Unthrottled `systemd` crash loop.\n"
            "**Stability Fix:**\n"
            "1. Inspect crash reason: `journalctl -u <service> -n 50 --no-pager`\n"
            "2. Add backoff in the unit file:\n"
            "```ini\nRestart=on-failure\nRestartSec=5s\nStartLimitIntervalSec=60\nStartLimitBurst=5\n```\n"
            "3. Reload daemon: `sudo systemctl daemon-reload && sudo systemctl restart <service>`."
        ),
        (
            "App logs show `Too many open files (EMFILE)` under load. Current `ulimit -n` is 1024.",
            "Default 1024 file descriptor limit is too low for concurrent sockets/files.",
            "**Diagnosis:** File descriptor exhaustion (`ulimit -n` = 1024).\n"
            "**Fix:**\n"
            "1. Check open FDs for the process: `ls /proc/<PID>/fd | wc -l`\n"
            "2. Raise limit in systemd unit: `LimitNOFILE=65536` (or `/etc/security/limits.conf`)\n"
            "3. Audit code for unclosed sockets/files (`with open(...)` context managers and HTTP session reuse)."
        ),
        (
            "My Python data pipeline memory grows by 200MB every hour until it crashes.",
            "Steady monotonic RSS growth indicates retained references, unbounded caches, or C-extension fragmentation.",
            "**Diagnosis:** Memory leak or unbounded in-memory cache.\n"
            "**Diagnostics & Fix:**\n"
            "1. Snapshot allocations with `tracemalloc` or `memray run script.py` to find the leaking object.\n"
            "2. Replace unbounded dicts/`@lru_cache(None)` with bounded `@lru_cache(maxsize=1024)`.\n"
            "3. Force periodic `gc.collect()` or recycle worker subprocesses every N tasks."
        ),
        (
            "How can I safely check which ports and processes are causing a bind conflict on port 8080?",
            "Port 8080 conflict; inspect listening sockets with ss or lsof.",
            "**Diagnosis:** Port `8080` already bound by another process.\n"
            "**Commands:**\n"
            "1. Identify owner: `sudo ss -tulnp | grep :8080` (or `sudo lsof -i :8080`)\n"
            "2. Stop the conflicting service cleanly (`sudo systemctl stop <unit>`) or set `SO_REUSEADDR` / move to a free port."
        ),
        (
            "CPU temperature hits 95C during builds and clock speed drops to 800MHz.",
            "95C triggers thermal throttling, cutting clock speed to 800MHz.",
            "**Diagnosis:** Thermal throttling (95C -> 800MHz clock drop).\n"
            "**Immediate Mitigation:**\n"
            "1. Check sensors & governor: `sensors` and `cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`\n"
            "2. Cap parallel build jobs: `make -j$(($(nproc)/2))` or `NINJA_JOBS=4`.\n"
            "3. Clear dust/vents, switch to `balanced` power profile (`powerprofilesctl set balanced`), and check `thermald`."
        ),
    ]
    for _ in range(15):
        for p, t, r in scenarios:
            items.append({"prompt": p, "response": f"<think>\n{t}\n</think>\n{r}"})
    return items


def _make_direct_qa_examples(rng: random.Random) -> List[Dict[str, str]]:
    """Short direct (no-think) Q&A for crisp system-monitoring queries."""
    qa_pairs = [
        (
            "What does a high `si`/`so` in `vmstat` mean?",
            "`si` (swap-in) and `so` (swap-out) measure memory pages moving between RAM and disk swap per second. Sustained non-zero `si`/`so` means active swap thrashing and severe RAM pressure; reduce memory usage or add RAM/zram."
        ),
        (
            "How do I quickly see the top 5 memory-consuming processes on Linux?",
            "Run: `ps aux --sort=-%mem | head -n 6` (or press `M` inside `top` / `F6` -> `PERCENT_MEM` in `htop`)."
        ),
        (
            "What is a healthy Linux load average?",
            "Compare load average to your CPU core count (`nproc`). Load <= `0.7 * nproc` is healthy; sustained load > `nproc` means tasks are queuing for CPU or uninterruptible disk I/O."
        ),
        (
            "How do I watch GPU utilization and VRAM in real time?",
            "Run `nvidia-smi -l 1` (or `watch -n 1 nvidia-smi`) to refresh GPU %, VRAM, power draw, and temperature every second."
        ),
        (
            "How do I find zombie processes and what causes them?",
            "Run `ps aux | awk '$8 ~ /Z/'`. Zombies are exited child processes whose parent hasn't called `wait()`. They use no CPU/RAM, only a PID; fix by signalling or restarting the parent PID (`ps -o ppid= -p <ZOMBIE_PID>`)."
        ),
        (
            "What is the safest way to clear a huge log file without restarting the app?",
            "Truncate it in place with `sudo truncate -s 0 /var/log/app.log` so the open file descriptor stays valid and disk space is freed immediately."
        ),
        (
            "How do I check if a service was killed by the OOM killer?",
            "Check kernel logs with `dmesg -T | grep -i -E 'oom|killed process'` or `journalctl -k | grep -i oom`."
        ),
        (
            "Why should I set `XLA_PYTHON_CLIENT_PREALLOCATE=false` for JAX on small GPUs?",
            "By default JAX preallocates 75% of GPU VRAM at startup. Setting `XLA_PYTHON_CLIENT_PREALLOCATE=false` allocates memory on demand, preventing OOMs when sharing a 4GB–8GB GPU with other processes."
        ),
    ]
    items: List[Dict[str, str]] = []
    for _ in range(30):
        for q, a in qa_pairs:
            items.append({"prompt": q, "response": a})
    return items


def _make_greeting_and_identity_examples(rng: random.Random) -> List[Dict[str, str]]:
    """Conversational greetings & capability queries so narrow SFT retains natural chat."""
    pairs = [
        ("hi", "Hello! I'm your System Monitor & Stability Assistant. Ask me about CPU load, memory/OOMs, disk I/O, GPU VRAM, or live system telemetry."),
        ("hello", "Hi! Ready to help monitor your system, diagnose bottlenecks, and keep your apps stable. What would you like to check?"),
        ("hey", "Hey! Share any system metrics, errors, or ask me to check live CPU temp, memory, or GPU status."),
        ("who are you?", "I'm CerebroSpheroid V5, fine-tuned as a System Monitor AI and assistant for application optimization and Linux system stability."),
        ("what can you do?", "I can diagnose CPU saturation, memory/OOM crashes, disk/inode exhaustion, GPU VRAM issues, and query live system metrics (CPU temp, RAM, load average, processes) via tool calls."),
        ("help", "Paste `top`, `free -h`, `nvidia-smi`, or `iostat` output for a diagnosis, or ask me to check live CPU temp, RAM, disk, or GPU usage."),
    ]
    items: List[Dict[str, str]] = []
    for _ in range(60):
        for q, a in pairs:
            items.append({"prompt": q, "response": a})
    return items


def _make_live_tool_examples(rng: random.Random) -> List[Dict[str, str]]:
    """Live telemetry & safe system management queries emitting <tool_call>sysmon: ...</tool_call>."""
    tool_pairs = [
        ("what is my cpu temp?", "<tool_call>sysmon: cpu_temp</tool_call>"),
        ("check cpu temperature", "<tool_call>sysmon: cpu_temp</tool_call>"),
        ("cpu temp?", "<tool_call>sysmon: cpu_temp</tool_call>"),
        ("how much ram is free right now?", "<tool_call>sysmon: ram</tool_call>"),
        ("check memory usage", "<tool_call>sysmon: ram</tool_call>"),
        ("check my gpu vram usage", "<tool_call>sysmon: gpu</tool_call>"),
        ("gpu status?", "<tool_call>sysmon: gpu</tool_call>"),
        ("what is my current load average?", "<tool_call>sysmon: load</tool_call>"),
        ("check cpu load", "<tool_call>sysmon: load</tool_call>"),
        ("check disk space", "<tool_call>sysmon: disk</tool_call>"),
        ("check disk and inodes", "<tool_call>sysmon: disk</tool_call>"),
        ("show top memory processes", "<tool_call>sysmon: top_mem</tool_call>"),
        ("what is using all my ram?", "<tool_call>sysmon: top_mem</tool_call>"),
        ("show top cpu processes", "<tool_call>sysmon: top_cpu</tool_call>"),
        ("what is hogging cpu right now?", "<tool_call>sysmon: top_cpu</tool_call>"),
        ("check listening ports", "<tool_call>sysmon: ports</tool_call>"),
        ("what ports are open?", "<tool_call>sysmon: ports</tool_call>"),
        ("check io wait and swap", "<tool_call>sysmon: io</tool_call>"),
        ("check vmstat", "<tool_call>sysmon: io</tool_call>"),
        ("check oom logs", "<tool_call>sysmon: oom</tool_call>"),
        ("was anything killed by oom?", "<tool_call>sysmon: oom</tool_call>"),
        ("check zombie processes", "<tool_call>sysmon: zombies</tool_call>"),
        ("check failed systemd services", "<tool_call>sysmon: services</tool_call>"),
        ("any failed services?", "<tool_call>sysmon: services</tool_call>"),
        ("show recent system errors", "<tool_call>sysmon: logs</tool_call>"),
        ("run a full system health check", "<tool_call>sysmon: health_check</tool_call>"),
        ("system health status", "<tool_call>sysmon: health_check</tool_call>"),
        ("vacuum journal logs", "<tool_call>sysmon: vacuum_logs</tool_call>"),
        ("clean up old tmp files", "<tool_call>sysmon: cleanup_tmp</tool_call>"),
        ("sync filesystem buffers", "<tool_call>sysmon: sync_fs</tool_call>"),
        ("throttle the top cpu process", "<tool_call>sysmon: renice_top</tool_call>"),
        ("renice top cpu hog", "<tool_call>sysmon: renice_top</tool_call>"),
        ("lower io priority of top process", "<tool_call>sysmon: ionice_top</tool_call>"),
    ]
    items: List[Dict[str, str]] = []
    for _ in range(60):
        for q, a in tool_pairs:
            items.append({"prompt": q, "response": a})
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Build narrow System Monitor & Stability SFT dataset")
    parser.add_argument("--out_train", type=str, default="data/sft/system_monitor_sft.jsonl")
    parser.add_argument("--out_val", type=str, default="data/sft/system_monitor_val.jsonl")
    parser.add_argument("--val_size", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    all_items: List[Dict[str, str]] = []
    all_items.extend(_make_cpu_load_examples(rng))
    all_items.extend(_make_iowait_examples(rng))
    all_items.extend(_make_memory_oom_examples(rng))
    all_items.extend(_make_gpu_vram_examples(rng))
    all_items.extend(_make_disk_inode_examples(rng))
    all_items.extend(_make_app_stability_examples(rng))
    all_items.extend(_make_direct_qa_examples(rng))
    all_items.extend(_make_greeting_and_identity_examples(rng))
    all_items.extend(_make_live_tool_examples(rng))

    rng.shuffle(all_items)
    val_items = all_items[: args.val_size]
    train_items = all_items[args.val_size :]

    os.makedirs(os.path.dirname(os.path.abspath(args.out_train)), exist_ok=True)
    with open(args.out_train, "w", encoding="utf-8") as f:
        for row in train_items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(args.out_val, "w", encoding="utf-8") as f:
        for row in val_items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"✓ Wrote {len(train_items)} train examples -> {args.out_train}")
    print(f"✓ Wrote {len(val_items)} val examples -> {args.out_val}")


if __name__ == "__main__":
    main()
