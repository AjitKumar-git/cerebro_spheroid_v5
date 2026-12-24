#!/usr/bin/env python3
"""
CerebroSpheroid V5: Autonomous Spot Cloud TPU Provisioner & Training Runner
===========================================================================

Hunts for Spot TPU capacity across Google Cloud zones, syncs the codebase +
tokenizer, installs JAX/TPU dependencies, launches `training/train_v5_tpu_jax.py`
resuming from `bioflo.in`, monitors for Spot preemption (auto-reprovisioning and
resuming on preemption), and deletes the TPU VM on completion or `--max-hours`
budget cap so credits are never over-spent.

Usage:
    python3 scripts/tpu_spot_runner.py --preset v5_small --target-tokens 25000000000 --max-hours 6
    python3 scripts/tpu_spot_runner.py --accelerator v6e-8 --preset v5_base --target-tokens 146000000000 --max-hours 30
"""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_ZONES_BY_ACCEL = {
    "v6e-8": ["us-east1-d", "us-east5-a", "europe-west4-a", "us-south1-a", "us-central1-b", "asia-east1-c"],
    "v6e-4": ["us-east1-d", "us-east5-a", "us-south1-a", "europe-west4-a", "us-central1-b", "asia-east1-c"],
    "v6e-1": ["us-central1-a", "us-east1-d", "us-east5-a", "europe-west4-a", "us-south1-a"],
    "v5litepod-8": ["us-south1-a", "us-east5-a", "europe-west4-b", "asia-east1-c", "us-central1-a"],
    "v5litepod-4": ["us-south1-a", "us-east5-a", "europe-west4-b", "asia-east1-c", "us-central1-a"],
    "v5litepod-1": ["us-south1-a", "us-east5-a", "europe-west4-b", "us-central1-a"],
}

DEFAULT_REPO_URL = "https://github.com/AjitKumar-git/cerebro_spheroid_v5.git"
EXCLUDE_TOP_LEVEL = {".git", "checkpoints", "data", "experiments", "tools", "backups", ".venv", "venv", "logs"}
EXCLUDE_SUBSTRINGS = (
    "__pycache__",
    ".pyc",
    ".egg-info",
    ".env",
    ".pem",
    ".key",
    "id_rsa",
    "id_ed25519",
    "kaggle.json",
    ".sync_token",
)


@dataclass
class RunnerConfig:
    name: str
    accelerator: str
    zones: List[str]
    version: str
    spot: bool
    repo_url: str
    branch: str
    sync_local: bool
    preset: str
    sync_model: Optional[str]
    midtrain: bool
    target_tokens: int
    per_chip_batch_size: int
    effective_batch_size: int
    dataset_source: str
    max_hours: float
    poll_interval: int
    retry_interval: int
    resume_target: str
    resume_warmup_steps: int
    require_resume: bool
    attach_running: bool
    delete_on_exit: bool
    dry_run: bool
    extra_train_args: List[str]


def chips_for_accelerator(accelerator: str) -> int:
    """Extracts chip count from accelerator type (e.g. v6e-8 -> 8, v6e-4 -> 4)."""
    try:
        return max(1, int(accelerator.rsplit("-", 1)[-1]))
    except (ValueError, IndexError):
        return 1


def runtime_version_for(accelerator: str) -> str:
    """Selects the default TPU VM runtime image for an accelerator family."""
    if accelerator.startswith("v6e"):
        return "v2-alpha-tpuv6e"
    if accelerator.startswith("v5litepod"):
        return "v2-alpha-tpuv5-lite"
    return "tpu-ubuntu2204-base"


def run_cmd(cmd: Sequence[str], capture: bool = True, timeout: Optional[int] = None) -> subprocess.CompletedProcess:
    """Executes a subprocess command and returns the CompletedProcess."""
    return subprocess.run(
        list(cmd),
        capture_output=capture,
        text=True,
        timeout=timeout,
    )


def get_tpu_state(name: str, zone: str) -> Optional[str]:
    """Returns the TPU VM state string (e.g. READY, CREATING, PREEMPTED) or None if absent."""
    res = run_cmd(
        ["gcloud", "compute", "tpus", "tpu-vm", "describe", name, f"--zone={zone}", "--format=value(state)"],
        timeout=30,
    )
    if res.returncode != 0:
        return None
    return res.stdout.strip() or None


def delete_tpu_vm(name: str, zone: str, dry_run: bool = False) -> bool:
    """Deletes a TPU VM in the specified zone."""
    print(f"🗑️  Deleting TPU VM '{name}' in {zone}...")
    if dry_run:
        return True
    try:
        res = run_cmd(
            ["gcloud", "compute", "tpus", "tpu-vm", "delete", name, f"--zone={zone}", "--quiet"],
            capture=False,
            timeout=600,
        )
        return res.returncode == 0
    except subprocess.TimeoutExpired:
        print(f"⚠️  Delete timed out for '{name}' in {zone}; GCP may still be deleting it in background.")
        return False


def create_tpu_vm(name: str, zone: str, accelerator: str, version: str, spot: bool, dry_run: bool = False) -> bool:
    """Attempts to create a TPU VM; returns True on success, False on capacity/transient error."""
    cmd = [
        "gcloud", "compute", "tpus", "tpu-vm", "create", name,
        f"--zone={zone}",
        f"--accelerator-type={accelerator}",
        f"--version={version}",
    ]
    if spot:
        cmd.append("--spot")
    print(f"🚀 Requesting {'Spot ' if spot else ''}{accelerator} '{name}' in {zone} ({version})...")
    if dry_run:
        print(f"   [dry-run] {' '.join(cmd)}")
        return True

    try:
        res = run_cmd(cmd, capture=True, timeout=900)
    except subprocess.TimeoutExpired:
        state = get_tpu_state(name, zone)
        if state == "READY":
            print(f"✅ Provisioned '{name}' in {zone} (after wait)!")
            return True
        print(f"⚠️  Create timed out in {zone} (state={state}); moving to next zone.")
        return False
    if res.returncode == 0:
        print(f"✅ Provisioned '{name}' in {zone}!")
        return True

    err = (res.stderr or "") + (res.stdout or "")
    if "Insufficient capacity" in err or "no more capacity" in err or "code\": 8" in err:
        print(f"⚠️  No capacity in {zone}; moving to next zone.")
    elif "LOCATION_POLICY_VIOLATED" in err:
        print(f"⚠️  Location policy restricts {zone}; skipping.")
    else:
        print(f"⚠️  Create failed in {zone}: {err.strip().splitlines()[-1] if err.strip() else 'unknown error'}")
    return False


def hunt_spot_tpu(cfg: RunnerConfig, stop_flag: List[bool]) -> Optional[str]:
    """Cycles through zones until a TPU VM is READY or stop_flag is set."""
    round_num = 0
    while not stop_flag[0]:
        round_num += 1
        print(f"\n🔎 Capacity Hunt Round #{round_num} ({cfg.accelerator}, zones={cfg.zones})")
        for zone in cfg.zones:
            if stop_flag[0]:
                return None
            state = get_tpu_state(cfg.name, zone)
            if state == "READY":
                print(f"✅ Reusing existing READY TPU '{cfg.name}' in {zone}.")
                return zone
            if state == "CREATING":
                print(f"⏳ '{cfg.name}' is CREATING in {zone}; waiting up to 180s...")
                for _ in range(18):
                    if stop_flag[0]:
                        return None
                    time.sleep(10)
                    state = get_tpu_state(cfg.name, zone)
                    if state == "READY":
                        print(f"✅ '{cfg.name}' in {zone} is now READY!")
                        return zone
                    if state != "CREATING":
                        break
            if state == "DELETING":
                print(f"⏳ '{cfg.name}' is still DELETING in {zone}; skipping for now.")
                continue
            if state in ("PREEMPTED", "TERMINATED", "STOPPED"):
                print(f"⚠️  Found stale TPU '{cfg.name}' ({state}) in {zone}; cleaning up...")
                delete_tpu_vm(cfg.name, zone, dry_run=cfg.dry_run)

            if create_tpu_vm(cfg.name, zone, cfg.accelerator, cfg.version, cfg.spot, dry_run=cfg.dry_run):
                return zone

        if cfg.dry_run:
            return cfg.zones[0]
        print(f"⏳ All zones exhausted in round #{round_num}. Sleeping {cfg.retry_interval}s before retrying...")
        for _ in range(cfg.retry_interval):
            if stop_flag[0]:
                return None
            time.sleep(1)
    return None


def build_code_archive(archive_path: Path) -> None:
    """Packages repository code and data/tokenizer into a compact tar.gz archive."""
    def _filter(tarinfo: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
        rel = tarinfo.name.lstrip("./")
        if not rel:
            return tarinfo
        top = rel.split("/", 1)[0]
        if top in EXCLUDE_TOP_LEVEL and not rel.startswith("data/tokenizer"):
            return None
        if any(s in rel for s in EXCLUDE_SUBSTRINGS):
            return None
        return tarinfo

    with tarfile.open(archive_path, "w:gz") as tf:
        for item in sorted(REPO_ROOT.iterdir()):
            if item.name in EXCLUDE_TOP_LEVEL:
                continue
            tf.add(item, arcname=item.name, filter=_filter)
        tok_dir = REPO_ROOT / "data" / "tokenizer"
        if tok_dir.exists():
            tf.add(tok_dir, arcname="data/tokenizer", filter=_filter)


def ssh_tpu(name: str, zone: str, command: str, timeout: int = 300) -> subprocess.CompletedProcess:
    """Runs a shell command on the TPU VM via gcloud ssh."""
    cmd = [
        "gcloud", "compute", "tpus", "tpu-vm", "ssh", name,
        f"--zone={zone}",
        f"--command={command}",
        "--", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
    ]
    try:
        return run_cmd(cmd, capture=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, returncode=124, stdout="", stderr=f"SSH timed out after {timeout}s")


def sync_and_setup_tpu(cfg: RunnerConfig, zone: str) -> bool:
    """Clones/pulls the GitHub repo (or SCPs local code if --sync-local) and verifies JAX/TPU."""
    if cfg.dry_run:
        mode = "SCP local workspace" if cfg.sync_local else f"git clone/pull {cfg.repo_url} ({cfg.branch})"
        print(f"📦 [dry-run] Would {mode} and verify JAX/TPU on {cfg.name} ({zone}).")
        return True

    if cfg.sync_local:
        with tempfile.TemporaryDirectory() as tmpdir:
            archive = Path(tmpdir) / "cerebro_v5_sync.tar.gz"
            print("📦 Packaging local codebase + data/tokenizer...")
            build_code_archive(archive)
            size_mb = archive.stat().st_size / (1024 * 1024)
            print(f"📤 Uploading {size_mb:.1f} MB to {cfg.name} ({zone})...")
            scp_res = run_cmd(
                [
                    "gcloud", "compute", "tpus", "tpu-vm", "scp",
                    str(archive), f"{cfg.name}:~/cerebro_v5_sync.tar.gz",
                    f"--zone={zone}",
                ],
                capture=True,
                timeout=300,
            )
            if scp_res.returncode != 0:
                print(f"❌ SCP failed: {scp_res.stderr}")
                return False
        code_cmd = (
            "mkdir -p ~/cerebro_spheroid_v5 && "
            "tar -xzf ~/cerebro_v5_sync.tar.gz -C ~/cerebro_spheroid_v5 && "
            "rm -f ~/cerebro_v5_sync.tar.gz"
        )
    else:
        repo_q = shlex.quote(cfg.repo_url)
        branch_q = shlex.quote(cfg.branch)
        code_cmd = (
            f"if [ -d ~/cerebro_spheroid_v5/.git ]; then "
            f"  cd ~/cerebro_spheroid_v5 && git fetch origin {branch_q} && git checkout {branch_q} && git reset --hard origin/{branch_q}; "
            f"else "
            f"  rm -rf ~/cerebro_spheroid_v5 && git clone --depth 1 --branch {branch_q} {repo_q} ~/cerebro_spheroid_v5; "
            f"fi"
        )

    setup_cmd = (
        f"{code_cmd} && "
        "mkdir -p ~/checkpoints/tpu_jax /tmp/cerebro_v5_ckpts && "
        "if ! python3 -c 'import jax; assert len(jax.devices()) > 0' 2>/dev/null; then "
        "  pip install -q --upgrade pip && "
        "  pip install -q 'jax[tpu]' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html && "
        "  pip install -q torch --index-url https://download.pytorch.org/whl/cpu; "
        "fi && "
        "python3 -c 'import transformers, datasets, optax, pyarrow, huggingface_hub' 2>/dev/null || "
        "  pip install -q transformers datasets sentencepiece optax pyarrow huggingface_hub && "
        "python3 -c 'import jax; print(\"JAX:\", jax.__version__, \"Devices:\", len(jax.devices()))'"
    )
    print("🔧 Waiting for SSH & syncing from GitHub + verifying JAX TPU environment...")
    res = None
    for attempt in range(1, 4):
        probe = ssh_tpu(cfg.name, zone, "echo SSH_READY", timeout=60)
        if probe.returncode == 0 and "SSH_READY" in (probe.stdout or ""):
            break
        if attempt < 3:
            print(f"⏳ SSH not ready yet (attempt {attempt}/3); waiting 15s for key propagation...")
            time.sleep(15)
    res = ssh_tpu(cfg.name, zone, setup_cmd, timeout=600)
    if res.returncode != 0:
        print(f"❌ Remote setup failed:\n{res.stderr}\n{res.stdout}")
        return False
    print(res.stdout.strip().splitlines()[-1] if res.stdout.strip() else "✅ Setup complete.")
    return True


def verify_cloud_checkpoint_ready(cfg: RunnerConfig) -> bool:
    """Checks bioflo.in before provisioning when --require-resume is enabled."""
    if not cfg.require_resume:
        return True
    from src.cloud_sync import check_remote_manifest, select_highest_step_slot

    cloud_model = cfg.sync_model or cfg.preset
    resp = check_remote_manifest(model=cloud_model)
    slot_model, step, loss = select_highest_step_slot(resp, cloud_model, cfg.resume_target)
    if step <= 0:
        print(
            f"❌ [require-resume] No existing '{cfg.resume_target}' checkpoint found on bioflo.in for '{cloud_model}' "
            f"(status={resp.get('status')}). Refusing to start silently from Step 0."
        )
        return False
    print(f"✅ [require-resume] Verified '{cloud_model}' {cfg.resume_target}.pt on bioflo.in (slot={slot_model}, step={step:,}, loss={loss}).")
    return True


def build_train_command(cfg: RunnerConfig, remaining_hours: float) -> str:
    """Constructs the remote training command string matching Colab TPU JAX recipe."""
    cloud_model = cfg.sync_model or cfg.preset
    window_flags = (
        [
            "--lr", "8.0e-5",
            "--min_lr", "3.0e-5",
            "--warmup_steps", "250",
            "--lr_schedule", "anneal",
            "--no-elastic_window",
            "--min-context-window", "2048",
            "--total_window", "4096",
            "--sensory-position-steps", "4096",
            "--max-phase-steps", "4096",
            "--max_seq_len", "8192",
            "--rope_theta", "500000.0",
            "--thinking_cycles", "4",
            "--no_adaptive_thinking",
            "--eval_interval", "1000",
        ]
        if cfg.midtrain
        else [
            "--no-elastic_window",
            "--min-context-window", "2048",
            "--total_window", "2048",
            "--sensory-position-steps", "2048",
            "--max-phase-steps", "2048",
            "--eval_interval", "5000",
        ]
    )
    args = [
        "python3", "-u", "training/train_v5_tpu_jax.py",
        "--preset", cfg.preset,
        "--sync_model", cloud_model,
        "--multi-tpu", "spmd",
        "--mp-size", "1",
        "--remat", ("true" if cfg.midtrain else "selective"),
        "--auto_tune",
        "--batch-size", str(cfg.per_chip_batch_size),
        "--max_batch_size", str(cfg.per_chip_batch_size),
        "--effective-batch-size", str(cfg.effective_batch_size),
        "--target-tokens", str(cfg.target_tokens),
        "--max_hours", f"{max(0.05, remaining_hours):.3f}",
        "--dataset_source", cfg.dataset_source,
        *window_flags,
        "--selective_loss",
        "--z_loss_weight", "1e-4",
        "--checkpoint-dir", f"checkpoints/{cloud_model}_scratch",
        "--scratch_dir", "/tmp/cerebro_v5_ckpts",
        "--cloud-sync",
        "--cloud_weights_only",
        "--save_optimizer_state",
        "--cloud_sync_interval", "500",
        "--resume_target", cfg.resume_target,
        "--resume_warmup_steps", str(cfg.resume_warmup_steps),
        "--save-interval", "250",
        "--log-every", "50",
    ] + cfg.extra_train_args
    quoted = " ".join(shlex.quote(a) for a in args)
    return (
        f"cd ~/cerebro_spheroid_v5 && "
        f"setsid -f env PYTHONUNBUFFERED=1 {quoted} > ~/train_{cfg.preset}.log 2>&1 < /dev/null && "
        f"sleep 3 && ps -eo pid,cmd | grep '[p]ython3.*train_v5_tpu_jax'"
    )


def monitor_remote_run(cfg: RunnerConfig, zone: str, deadline_ts: float, stop_flag: List[bool]) -> str:
    """
    Polls the remote TPU VM until training exits, budget deadline hits, or preemption occurs.
    Returns one of: 'finished', 'budget_reached', 'preempted', 'interrupted'.
    """
    if cfg.dry_run:
        return "finished"

    while not stop_flag[0]:
        if time.time() >= deadline_ts:
            print("⏰ Max-hours budget cap reached.")
            return "budget_reached"

        state = get_tpu_state(cfg.name, zone)
        if state in (None, "PREEMPTED", "TERMINATED", "STOPPED"):
            print(f"⚠️  TPU VM '{cfg.name}' state is now '{state}'!")
            return "preempted"

        res = ssh_tpu(
            cfg.name, zone,
            f"ps -eo pid,etime,%cpu,%mem,cmd | grep '[p]ython3.*train_v5_tpu_jax' || echo 'DONE'; "
            f"grep -q 'Resuming Step 0' ~/train_{cfg.preset}.log 2>/dev/null && echo 'SILENT_STEP0' || true; "
            f"tail -n 5 ~/train_{cfg.preset}.log 2>/dev/null || true",
            timeout=45,
        )
        out = res.stdout or ""
        if cfg.require_resume and "SILENT_STEP0" in out:
            print("❌ [require-resume] Remote trainer fell back to Step 0! Aborting to protect bioflo.in.")
            ssh_tpu(cfg.name, zone, "pkill -9 -f '[p]ython3.*train_v5_tpu_jax' || true", timeout=30)
            return "failed"
        if "DONE" in out and res.returncode == 0:
            print("🎉 Remote training process exited.")
            print("\n".join(out.splitlines()[-6:]))
            return "finished"

        last_lines = [ln for ln in out.strip().splitlines() if ln.strip()]
        if last_lines:
            print(f"[{time.strftime('%H:%M:%S')}] {last_lines[-1]}")

        for _ in range(cfg.poll_interval):
            if stop_flag[0] or time.time() >= deadline_ts:
                break
            time.sleep(1)

    return "interrupted"


def parse_args(argv: Optional[Sequence[str]] = None) -> RunnerConfig:
    parser = argparse.ArgumentParser(description="Autonomous Spot TPU Provisioner & Trainer for CerebroSpheroid V5")
    parser.add_argument("--name", type=str, default="cerebro-v5-tpu-spot", help="TPU VM name")
    parser.add_argument("--accelerator", type=str, default="v6e-4", help="TPU accelerator type (e.g. v6e-4, v6e-8, v5litepod-4)")
    parser.add_argument("--zones", type=str, default=None, help="Comma-separated list of GCP zones to hunt")
    parser.add_argument("--version", type=str, default=None, help="TPU runtime version override")
    parser.add_argument("--on-demand", action="store_true", default=False, help="Use on-demand instead of Spot")
    parser.add_argument("--repo-url", type=str, default=DEFAULT_REPO_URL, help="GitHub repo URL to clone on TPU VM")
    parser.add_argument("--branch", type=str, default="main", help="Git branch to clone/pull (default: main)")
    parser.add_argument("--sync-local", action="store_true", default=False, help="SCP local workspace instead of cloning GitHub")
    parser.add_argument("--preset", type=str, default="v5_small", choices=["v5_micro", "v5_small", "v5_compact", "v5_base"], help="Model preset")
    parser.add_argument("--sync-model", type=str, default=None, help="Cloud sync model namespace override (e.g. v5_small_midtrain)")
    parser.add_argument("--midtrain", action="store_true", default=False, help="Use 4B 4096-context midtraining recipe from Colab midtrain notebook")
    parser.add_argument("--target-tokens", type=int, default=25_000_000_000, help="Target token budget (default: 25B)")
    parser.add_argument("--per-chip-batch-size", type=int, default=16, help="Target micro-batch size per TPU chip (default: 16; 32 reserves 26.91G > 26.58G on v6e)")
    parser.add_argument("--effective-batch-size", type=int, default=None, help="Global effective batch size (default: 64 * num_chips via grad_accum)")
    parser.add_argument("--dataset-source", type=str, default="pretrain", help="Dataset stream (default: pretrain)")
    parser.add_argument("--max-hours", type=float, default=6.0, help="Hard wall-clock budget cap in hours (default: 6.0)")
    parser.add_argument("--poll-interval", type=int, default=60, help="Seconds between health/progress checks (default: 60)")
    parser.add_argument("--retry-interval", type=int, default=60, help="Seconds to sleep after all zones fail capacity (default: 60)")
    parser.add_argument("--resume-target", type=str, default="latest", choices=["latest", "best"], help="Cloud checkpoint slot to resume from (default: latest)")
    parser.add_argument("--resume-warmup-steps", type=int, default=500, help="Smooth LR warmup steps on weights-only resume (default: 500)")
    parser.add_argument("--require-resume", action=argparse.BooleanOptionalAction, default=True, help="Fail loudly instead of silently starting at Step 0 if cloud checkpoint is missing (default: True)")
    parser.add_argument("--attach-running", action="store_true", default=False, help="Attach to an already-running training process on an existing READY TPU VM without relaunching")
    parser.add_argument("--no-delete-on-exit", action="store_true", default=False, help="Keep TPU VM alive on exit (not recommended)")
    parser.add_argument("--dry-run", action="store_true", default=False, help="Print actions without provisioning or SSH")
    parsed, unknown = parser.parse_known_args(argv)

    zones = [z.strip() for z in parsed.zones.split(",") if z.strip()] if parsed.zones else list(
        DEFAULT_ZONES_BY_ACCEL.get(parsed.accelerator, ["us-east1-d", "us-east5-a", "europe-west4-a", "us-south1-a"])
    )
    num_chips = chips_for_accelerator(parsed.accelerator)
    eff_bs = parsed.effective_batch_size if parsed.effective_batch_size is not None else (64 * num_chips)
    return RunnerConfig(
        name=parsed.name,
        accelerator=parsed.accelerator,
        zones=zones,
        version=parsed.version or runtime_version_for(parsed.accelerator),
        spot=not parsed.on_demand,
        repo_url=parsed.repo_url,
        branch=parsed.branch,
        sync_local=parsed.sync_local,
        preset=parsed.preset,
        sync_model=parsed.sync_model or ("v5_small_midtrain" if parsed.midtrain and parsed.preset == "v5_small" else None),
        midtrain=parsed.midtrain,
        target_tokens=parsed.target_tokens,
        per_chip_batch_size=parsed.per_chip_batch_size,
        effective_batch_size=eff_bs,
        dataset_source=parsed.dataset_source,
        max_hours=parsed.max_hours,
        poll_interval=parsed.poll_interval,
        retry_interval=parsed.retry_interval,
        resume_target=parsed.resume_target,
        resume_warmup_steps=parsed.resume_warmup_steps,
        require_resume=parsed.require_resume,
        attach_running=parsed.attach_running,
        delete_on_exit=not parsed.no_delete_on_exit,
        dry_run=parsed.dry_run,
        extra_train_args=unknown,
    )


def main() -> int:
    cfg = parse_args()
    stop_flag = [False]

    def _handle_sig(_signum, _frame):
        print("\n🛑 Signal received; shutting down gracefully...")
        stop_flag[0] = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    deadline_ts = time.time() + cfg.max_hours * 3600.0
    active_zone: Optional[str] = None

    if not cfg.dry_run and not verify_cloud_checkpoint_ready(cfg):
        return 1

    try:
        while not stop_flag[0] and time.time() < deadline_ts:
            active_zone = hunt_spot_tpu(cfg, stop_flag)
            if not active_zone:
                break

            if cfg.attach_running and not cfg.dry_run:
                chk = ssh_tpu(cfg.name, active_zone, "ps -eo pid,cmd | grep '[p]ython3.*train_v5_tpu_jax' || echo 'NONE'", timeout=45)
                if "NONE" not in (chk.stdout or "") and chk.returncode == 0:
                    print(f"🔗 Attached to existing training process on {cfg.name} ({active_zone}).")
                    outcome = monitor_remote_run(cfg, active_zone, deadline_ts, stop_flag)
                    if outcome == "preempted":
                        delete_tpu_vm(cfg.name, active_zone, dry_run=cfg.dry_run)
                        active_zone = None
                        cfg.attach_running = False
                        print("🔄 Re-hunting capacity to resume from bioflo.in...")
                        continue
                    break

            if not sync_and_setup_tpu(cfg, active_zone):
                if cfg.delete_on_exit:
                    delete_tpu_vm(cfg.name, active_zone, dry_run=cfg.dry_run)
                    active_zone = None
                continue

            rem_hours = (deadline_ts - time.time()) / 3600.0
            launch_cmd = build_train_command(cfg, rem_hours)
            print(f"▶️  Launching {cfg.preset} on {cfg.name} ({active_zone}), remaining cap={rem_hours:.2f}h")
            if cfg.dry_run:
                print(f"   [dry-run] {launch_cmd}")
                break

            res = ssh_tpu(cfg.name, active_zone, launch_cmd, timeout=90)
            if res.returncode != 0:
                print(f"❌ Launch failed: {res.stderr}")
                if cfg.delete_on_exit:
                    delete_tpu_vm(cfg.name, active_zone, dry_run=cfg.dry_run)
                    active_zone = None
                continue

            outcome = monitor_remote_run(cfg, active_zone, deadline_ts, stop_flag)
            if outcome == "preempted":
                delete_tpu_vm(cfg.name, active_zone, dry_run=cfg.dry_run)
                active_zone = None
                print("🔄 Re-hunting capacity to resume from bioflo.in...")
                continue
            break
    finally:
        if active_zone and cfg.delete_on_exit:
            delete_tpu_vm(cfg.name, active_zone, dry_run=cfg.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
