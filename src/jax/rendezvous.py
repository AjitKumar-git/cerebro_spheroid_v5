"""
JAX Multi-Device Rendezvous & NCCL Clique Coordinator for CerebroSpheroid V5.

Prevents and recovers from XLA `rendezvous.cc` `Acquire clique` timeouts when
training on multi-GPU hosts (especially dual PCIe Tesla T4 nodes in Kaggle/Colab):
  1. Pre-JAX environment configuration (`configure_multidevice_nccl_env`):
     sets async NCCL error handling, generous timeouts, /dev/shm safety checks,
     and disables broken PCIe P2P/IB on non-NVLink GPUs before PJRT initializes.
  2. Lightweight isolated collective barrier (`run_device_rendezvous_barrier`):
     acquires and validates the XLA/NCCL clique using a tiny tensor all-reduce
     before heavy graph compilation or background HuggingFace streaming threads start.
  3. Automatic retry & deterministic single-accelerator fallback
     (`acquire_multidevice_clique_or_fallback`): retries transient stalls and
     safely demotes to single-device execution rather than hanging or crashing.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import Any, Dict, Optional, Sequence, Tuple


_RENDEZVOUS_ERROR_MARKERS = (
    "acquire clique",
    "rendezvous",
    "communication_id",
    "local_participants",
    "expected ",
    "did not arrive on time",
    "nccl",
    "deadline_exceeded",
    "aborted: timed out",
)


def is_rendezvous_error(exc: BaseException) -> bool:
    """Returns True if an exception indicates a JAX/XLA/NCCL clique or rendezvous stall."""
    msg = str(exc or "").lower()
    if any(marker in msg for marker in _RENDEZVOUS_ERROR_MARKERS):
        return True
    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if cause is not None and cause is not exc:
        return is_rendezvous_error(cause)
    return False


def _detect_gpu_topology() -> Dict[str, Any]:
    """Probes NVIDIA GPU count, names, and NVLink connectivity via nvidia-smi."""
    info: Dict[str, Any] = {
        "has_nvidia_smi": False,
        "gpu_count": 0,
        "gpu_names": [],
        "has_nvlink": False,
        "is_pcie_t4_cluster": False,
    }
    if not shutil.which("nvidia-smi"):
        return info
    info["has_nvidia_smi"] = True
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-L"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        names = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("GPU ")]
        info["gpu_names"] = names
        info["gpu_count"] = len(names)
        info["is_pcie_t4_cluster"] = (
            len(names) >= 2 and sum(1 for n in names if "t4" in n.lower()) >= 2
        )
    except Exception:
        return info

    if info["gpu_count"] >= 2:
        try:
            topo = subprocess.check_output(
                ["nvidia-smi", "topo", "-m"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            )
            # NVLink links show up as NV1, NV2, ... in the topology matrix
            has_nv = any(
                f"NV{i}" in line
                for line in topo.splitlines()
                for i in range(1, 19)
            )
            info["has_nvlink"] = has_nv
        except Exception:
            info["has_nvlink"] = False
    return info


def _get_shm_mb(shm_path: str = "/dev/shm") -> Optional[float]:
    """Returns available/total /dev/shm capacity in MB if present."""
    try:
        if os.path.exists(shm_path):
            st = os.statvfs(shm_path)
            return (float(st.f_blocks) * float(st.f_frsize)) / (1024.0 * 1024.0)
    except Exception:
        pass
    return None


def configure_multidevice_nccl_env(verbose: bool = False) -> Dict[str, Any]:
    """
    Configures NCCL & CUDA environment defaults BEFORE `import jax` so PJRT
    initializes with safe PCIe multi-GPU collective settings (e.g., dual Tesla T4).
    """
    applied: Dict[str, Any] = {}
    os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("NCCL_TIMEOUT", "1800")

    is_tpu_env = bool(
        os.environ.get("TPU_NAME")
        or os.environ.get("COLAB_TPU_ADDR")
        or os.environ.get("PJRT_DEVICE", "").upper() == "TPU"
    )
    if is_tpu_env:
        applied["backend_hint"] = "tpu"
        return applied

    topo = _detect_gpu_topology()
    applied.update(topo)
    if topo["gpu_count"] >= 2:
        if topo["is_pcie_t4_cluster"] or not topo["has_nvlink"]:
            os.environ.setdefault("NCCL_P2P_DISABLE", "1")
            os.environ.setdefault("NCCL_IB_DISABLE", "1")
            applied["pcie_p2p_disabled"] = True
        shm_mb = _get_shm_mb()
        applied["shm_mb"] = shm_mb
        if shm_mb is not None and shm_mb < 256.0:
            # Small container /dev/shm (e.g. 64 MB default Docker shm) can stall NCCL SHM channels
            os.environ.setdefault("NCCL_SHM_DISABLE", "1")
            applied["shm_disabled_due_to_limit"] = True
        if verbose:
            p2p_flag = os.environ.get("NCCL_P2P_DISABLE", "0")
            shm_flag = os.environ.get("NCCL_SHM_DISABLE", "0")
            print(
                f"🔧 [NCCL Env] GPUs={topo['gpu_count']} | NVLink={topo['has_nvlink']} | "
                f"NCCL_P2P_DISABLE={p2p_flag} | NCCL_SHM_DISABLE={shm_flag}"
            )
    return applied


def maybe_initialize_distributed(verbose: bool = True) -> bool:
    """
    Initializes `jax.distributed` ONLY when multi-host coordinator env vars are configured.
    Never forces single-host multi-GPU processes into multi-host coordinator mode.
    """
    coord = (
        os.environ.get("JAX_COORDINATOR_ADDRESS")
        or os.environ.get("COORDINATOR_ADDRESS")
        or ""
    ).strip()
    if not coord:
        return False
    try:
        import jax
        num_procs = int(os.environ.get("JAX_PROCESS_COUNT", os.environ.get("NUM_PROCESSES", "1")))
        proc_id = int(os.environ.get("JAX_PROCESS_ID", os.environ.get("PROCESS_INDEX", "0")))
        if num_procs > 1:
            jax.distributed.initialize(
                coordinator_address=coord,
                num_processes=num_procs,
                process_id=proc_id,
                initialization_timeout=300,
            )
            if verbose:
                print(f"🌐 [JAX Distributed] Initialized process {proc_id}/{num_procs} @ {coord}")
            return True
    except Exception as exc:
        if verbose:
            print(f"⚠️ [JAX Distributed] Initialization notice: {exc}")
    return False


def run_device_rendezvous_barrier(
    devices: Sequence[Any],
    mesh: Optional[Any] = None,
    mode: str = "spmd",
) -> float:
    """
    Executes a tiny collective all-reduce barrier across `devices` (isolated from
    heavy model graphs) so XLA acquires & caches its device clique cleanly.

    Returns barrier duration in milliseconds.
    """
    import jax
    import jax.numpy as jnp

    n_dev = len(devices)
    if n_dev <= 1:
        return 0.0

    # Sync multi-host ranks first if running across multiple hosts
    try:
        if jax.process_count() > 1:
            from jax.experimental import multihost_utils
            multihost_utils.sync_global_devices("cerebro_v5_pre_compile_rendezvous")
    except Exception:
        pass

    t0 = time.perf_counter()
    if mode in ("spmd", "fsdp") and mesh is not None:
        from jax.sharding import NamedSharding, PartitionSpec as P
        vec = jax.device_put(
            jnp.ones((n_dev,), dtype=jnp.float32),
            NamedSharding(mesh, P("fsdp")) if int(mesh.shape.get("fsdp", 1)) == n_dev else NamedSharding(mesh, P()),
        )

        @jax.jit
        def _spmd_barrier(x):
            return jnp.sum(x)

        out = _spmd_barrier(vec)
        jax.block_until_ready(out)
        # Second pass verifies steady-state cached collective execution
        out2 = _spmd_barrier(vec)
        jax.block_until_ready(out2)
        val = float(jax.device_get(out2))
    else:
        import numpy as np
        from jax.sharding import Mesh as _Mesh, NamedSharding, PartitionSpec as P

        pmap_fn = jax.pmap(lambda x: jax.lax.psum(x, axis_name="dev"), axis_name="dev", devices=list(devices))
        arr = np.ones((n_dev,), dtype=np.float32)
        # Place sharded input from main thread to avoid cross-thread CUDA context races
        try:
            sharding = NamedSharding(_Mesh(np.array(list(devices)), ("dev",)), P("dev"))
            arr_dev = jax.device_put(arr, sharding)
        except Exception:
            arr_dev = arr
        out = pmap_fn(arr_dev)
        jax.block_until_ready(out)
        out2 = pmap_fn(arr_dev)
        jax.block_until_ready(out2)
        val = float(jax.device_get(out2[0]))

    if abs(val - float(n_dev)) > 1e-3:
        raise RuntimeError(f"Device rendezvous checksum mismatch: expected {n_dev}, got {val}")
    return (time.perf_counter() - t0) * 1000.0


def acquire_multidevice_clique_or_fallback(
    devices: Sequence[Any],
    requested_mode: str = "spmd",
    mesh_factory: Optional[Any] = None,
    max_retries: int = 3,
    retry_delay_sec: float = 1.5,
    allow_single_device_fallback: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Coordinates multi-device rendezvous with exponential backoff retries.
    If clique acquisition persistently fails (e.g., broken NCCL P2P in a container),
    cleanly falls back to single-device execution on `devices[0]` instead of deadlocking.
    """
    n_dev = len(devices)
    if n_dev <= 1:
        return {
            "ok": True,
            "mode": "single",
            "active_devices": list(devices[:1]),
            "mesh": None,
            "attempts": 0,
            "barrier_ms": 0.0,
            "fallback_to_single": False,
            "error": None,
        }

    try:
        import jax
    except Exception as exc:
        return {
            "ok": False,
            "mode": "single",
            "active_devices": list(devices[:1]),
            "mesh": None,
            "attempts": 0,
            "barrier_ms": 0.0,
            "fallback_to_single": True,
            "error": str(exc),
        }

    last_err: Optional[BaseException] = None
    mesh = None
    for attempt in range(1, max(1, int(max_retries)) + 1):
        try:
            if requested_mode in ("spmd", "fsdp") and mesh_factory is not None:
                mesh = mesh_factory(devices)
            barrier_ms = run_device_rendezvous_barrier(
                devices=devices,
                mesh=mesh,
                mode=requested_mode,
            )
            if verbose:
                dev_kind = getattr(devices[0], "device_kind", "Accelerator")
                print(
                    f"🤝 [Rendezvous] Acquired {n_dev}-device clique ({n_dev} x {dev_kind}, "
                    f"mode={requested_mode}) in {barrier_ms:.1f} ms (attempt {attempt}/{max_retries})"
                )
            return {
                "ok": True,
                "mode": requested_mode,
                "active_devices": list(devices),
                "mesh": mesh,
                "attempts": attempt,
                "barrier_ms": barrier_ms,
                "fallback_to_single": False,
                "error": None,
            }
        except Exception as exc:
            last_err = exc
            if verbose:
                print(
                    f"⚠️ [Rendezvous] Clique barrier attempt {attempt}/{max_retries} "
                    f"failed ({type(exc).__name__}: {str(exc)[:140]})"
                )
            try:
                jax.clear_caches()
            except Exception:
                pass
            if attempt < max_retries:
                time.sleep(float(retry_delay_sec) * (1.5 ** (attempt - 1)))

    # If SPMD failed on 2+ GPUs, optionally degrade cleanly to single-device mode
    if allow_single_device_fallback:
        if verbose:
            print(
                f"🛡️ [Rendezvous Recovery] Multi-device clique acquisition failed after "
                f"{max_retries} attempt(s). Safely falling back to single-accelerator execution on {devices[0]}."
            )
        return {
            "ok": True,
            "mode": "single",
            "active_devices": [devices[0]],
            "mesh": None,
            "attempts": max_retries,
            "barrier_ms": 0.0,
            "fallback_to_single": True,
            "error": str(last_err) if last_err is not None else "Clique acquisition timeout",
        }

    raise RuntimeError(f"Multi-device rendezvous failed after {max_retries} attempts: {last_err}")
