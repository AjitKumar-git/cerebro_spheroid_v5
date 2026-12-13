"""
Core AutoTuner Engine & Execution Coordinator.
==============================================

Orchestrates accelerator discovery, architecture fingerprinting,
memory-ladder candidate exploration, safe OOM branch pruning, and
Pareto-optimal parameter selection with fast bisection & theoretical HBM bounds.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from .objectives import TuneObjective
from .hardware import HardwareInfo, get_hardware_info, resolve_jax_compute_dtype
from .architecture import (
    ArchitectureDetector,
    ArchitectureInfo,
    extract_architecture_signature,
)
from .scoring import score_benchmark_result
from .search import generate_vram_maximizing_candidates, CandidateLadder
from .cache import (
    HardwareConfigCache,
    load_local_hardware_config,
    save_local_hardware_config,
)
from .benchmark import BenchmarkRunner
from .memory import estimate_peak_hbm, estimate_v5_param_count, resolve_shell_splits


def _resolve_engine_split_by(
    split_by: str,
    *,
    is_tpu: bool,
    is_gpu: bool,
    eff_devs: int,
    total_gb: float,
    model_config: Optional[Any],
    dtype: str,
    mp_size: int = 1,
    opt_memory_mode: str = "compact",
) -> str:
    raw_split = str(split_by or "auto").lower()
    if raw_split != "auto":
        return raw_split
    if eff_devs <= 1:
        return "none"
    if is_tpu or is_gpu:
        try:
            from src.jax.sharding import should_auto_use_replicated_dp
            est_params = estimate_v5_param_count(model_config) if model_config is not None else 338_000_000
            use_eg = (
                bool(model_config.get("use_engram", False))
                if isinstance(model_config, dict)
                else bool(getattr(model_config, "use_engram", False))
            )
            engram_params = 0
            if use_eg:
                try:
                    from src.v5_config import resolve_engram_layout
                    engram_params = int(resolve_engram_layout(model_config)["total_params"])
                except Exception:
                    engram_params = 1
            dt_l = str(dtype or "auto").lower()
            if dt_l == "auto":
                eff_dt = "bfloat16" if is_tpu else "float16"
            else:
                eff_dt = dt_l
            if should_auto_use_replicated_dp(
                total_params=est_params,
                num_devices=eff_devs,
                device_hbm_gb=total_gb,
                backend=("tpu" if is_tpu else "gpu"),
                dtype_str=eff_dt,
                mp_size=mp_size,
                engram_params=engram_params,
                opt_memory_mode=opt_memory_mode,
            ):
                return "dp"
        except Exception:
            pass
        return "shells"
    return "none"


def extract_model_shape_hash(
    model_config: Optional[Any] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> str:
    """Computes a deterministic hash of model geometry to prevent cache collisions across model shapes."""
    d_shape = {}
    if model_config is not None:
        for k in ("surface_dim", "radial_dim", "num_shells", "num_shortcut_tracts", "num_heads", "vocab_size"):
            val = getattr(model_config, k, None) or (model_config.get(k) if isinstance(model_config, dict) else None)
            if val is not None:
                d_shape[k] = val
        use_eg = getattr(model_config, "use_engram", False) or (
            bool(model_config.get("use_engram", False)) if isinstance(model_config, dict) else False
        )
        if use_eg:
            d_shape["use_engram"] = True
            eg_p = (
                getattr(model_config, "engram_preset", None)
                or (model_config.get("engram_preset") if isinstance(model_config, dict) else None)
                or "balanced"
            )
            eg_hd = (
                getattr(model_config, "engram_head_dim", None)
                or (model_config.get("engram_head_dim") if isinstance(model_config, dict) else None)
                or 64
            )
            d_shape["engram_preset"] = str(eg_p)
            d_shape["engram_head_dim"] = int(eg_hd)
    if config_overrides:
        d_shape.update({k: v for k, v in config_overrides.items() if isinstance(v, (int, float, str, bool))})
    if d_shape:
        s_repr = json.dumps(d_shape, sort_keys=True)
        return f"_cfg{hashlib.sha256(s_repr.encode('utf-8')).hexdigest()[:8]}"
    return ""


def _resolve_eff_dp_size(
    eff_devs: int,
    eff_split_by: str,
    mp_size: int = 1,
    dp_size: Optional[int] = None,
) -> int:
    """Resolves effective data-parallel replica count across devices."""
    if dp_size is not None and int(dp_size) > 0:
        return max(1, int(dp_size))
    if eff_devs <= 1:
        return 1
    norm_split = str(eff_split_by or "none").lower()
    if norm_split in ("shells", "dp", "local_sgd"):
        return max(1, int(eff_devs) // max(1, int(mp_size or 1)))
    return 1


def _annotate_result_with_global_batch(
    res: Dict[str, Any],
    target_global_batch: Optional[int],
    dp_size: int,
) -> None:
    """Attaches data-parallel micro-batch, grad_accum, and global step rate metadata."""
    eff_dp = max(1, int(dp_size or 1))
    micro_bs = max(1, int(res.get("batch_size", 1) or 1))
    global_micro = micro_bs * eff_dp
    res["dp_size"] = eff_dp
    res["global_micro_batch"] = global_micro
    if target_global_batch is not None and int(target_global_batch) > 0:
        eff_bs = int(target_global_batch)
        ga = max(1, eff_bs // global_micro)
        steps_s = float(res.get("steps_per_sec", 0.0) or 0.0)
        res["effective_batch_size"] = eff_bs
        res["grad_accum"] = ga
        res["effective_steps_per_sec"] = steps_s / float(ga)


def build_cache_signature(
    hardware_sig: str,
    seq_len: int = 256,
    prompt_len: int = 256,
    max_batch_size: Optional[int] = None,
    num_devices: int = 1,
    require_remat: bool = False,
    worst_case_seq_len: Optional[int] = None,
    dtype: str = "auto",
    tune_objective: str = "balanced",
    model_config: Optional[Any] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
    split_by: str = "none",
    opt_memory_mode: str = "compact",
    effective_batch_size: Optional[int] = None,
    dp_size: Optional[int] = None,
) -> str:
    """Builds a deterministic unique cache signature capturing all architectural and hardware dimensions."""
    dev_suffix = f"_dev{num_devices}" if num_devices > 1 else ""
    norm_split = str(split_by or "none").lower()
    split_suffix = f"_split{norm_split}" if (num_devices > 1 and norm_split not in ("none", "auto", "")) else ""
    seq_suffix = f"_seq{seq_len}" if seq_len != 256 else ""
    cap_suffix = f"_cap{int(max_batch_size)}" if max_batch_size is not None else ""
    remat_suffix = "_remat1" if require_remat else ""
    prompt_suffix = f"_prompt{prompt_len}"
    worst_suffix = f"_wc{worst_case_seq_len}" if worst_case_seq_len else ""
    dtype_suffix = f"_dtype{str(dtype).lower().replace(' ', '')}"
    objective_suffix = f"_obj{tune_objective}"
    norm_opt_mode = str(opt_memory_mode or "compact").lower()
    opt_suffix = f"_opt{norm_opt_mode}" if norm_opt_mode != "compact" else ""
    model_hash = extract_model_shape_hash(model_config, config_overrides)
    gbs_suffix = (
        f"_gbs{int(effective_batch_size)}"
        if (effective_batch_size is not None and int(effective_batch_size) > 0)
        else ""
    )
    dp_suffix = f"_dp{int(dp_size)}" if (dp_size is not None and int(dp_size) > 1) else ""

    return (
        f"{hardware_sig}{seq_suffix}{cap_suffix}{dev_suffix}{split_suffix}{remat_suffix}"
        f"{prompt_suffix}{worst_suffix}{dtype_suffix}{objective_suffix}{opt_suffix}{model_hash}{dp_suffix}{gbs_suffix}"
    )


class AutoTuner:
    """
    High-Speed Modular Accelerator and Architecture Auto-Tuner.

    Features:
    - Zero-overhead cached retrieval (0ms) for previously analyzed architectures.
    - Automatic detection when a new model architecture or hardware topology is introduced.
    - Fast geometric bisection exploration with theoretical HBM OOM pre-check.
    - Memory-maximizing exploration across TPU and GPU tiers.
    - Multi-objective optimization: tokens/sec, steps/s, loss reduction/sec, balanced.
    """

    def __init__(
        self,
        objective: Union[str, TuneObjective] = TuneObjective.BALANCED,
        cache_manager: Optional[HardwareConfigCache] = None,
        benchmark_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        use_cached_config: bool = True,
        upload_winner: bool = True,
        cloud_url: Optional[str] = None,
        cloud_token: Optional[str] = None,
        verbose: bool = True,
        fast: bool = True,
        hardware_info: Optional[Union[HardwareInfo, Dict[str, Any]]] = None,
        get_hardware_info_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    ):
        self.objective = TuneObjective.from_str(objective)
        self.cache_manager = cache_manager or HardwareConfigCache()
        self.benchmark_runner = BenchmarkRunner(benchmark_fn)
        self.architecture_detector = ArchitectureDetector(self.cache_manager)
        self.use_cached_config = use_cached_config
        self.upload_winner = upload_winner
        self.cloud_url = cloud_url
        self.cloud_token = cloud_token
        self.verbose = verbose
        self.fast = fast
        self.hardware_info = hardware_info
        self.get_hardware_info_fn = get_hardware_info_fn or get_hardware_info

    def is_new_architecture(
        self,
        architecture: Any,
        hardware_sig: Optional[str] = None,
        seq_len: int = 256,
        max_batch_size: Optional[int] = None,
        device_signature: Optional[str] = None,
    ) -> bool:
        """Determines if the given architecture needs auto-tuning on this hardware."""
        arch_info = extract_architecture_signature(architecture, seq_len=seq_len)
        if hardware_sig is None:
            hw = self.hardware_info if self.hardware_info is not None else self.get_hardware_info_fn()
            hardware_sig = hw["hardware_signature"]
        return self.architecture_detector.is_new_architecture(
            arch_info=arch_info,
            hardware_sig=hardware_sig,
            seq_len=seq_len,
            max_batch_size=max_batch_size,
            tune_objective=self.objective.value,
            device_signature=device_signature,
        )

    def tune_if_new(
        self,
        architecture: Any,
        benchmark_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        seq_len: int = 256,
        prompt_len: int = 256,
        dtype: str = "auto",
        max_batch_size: Optional[int] = None,
        candidates: Optional[List[Dict[str, Any]]] = None,
        force_tune: bool = False,
        fast: Optional[bool] = None,
        num_devices: Optional[int] = None,
        require_remat: bool = False,
        worst_case_seq_len: Optional[int] = None,
        model_config: Optional[Any] = None,
        config_overrides: Optional[Dict[str, Any]] = None,
        split_by: str = "auto",
        effective_batch_size: Optional[int] = None,
        dp_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Executes auto-tuning ONLY when a new architecture or unknown accelerator
        is detected. If already benchmarked and cached, returns optimal config in 0ms.
        """
        arch_info = extract_architecture_signature(
            architecture, seq_len=seq_len, prompt_len=prompt_len
        )
        eff_model_cfg = model_config if model_config is not None else (
            architecture if not isinstance(architecture, str) else None
        )
        hw = self.hardware_info if self.hardware_info is not None else self.get_hardware_info_fn()
        sig = hw["hardware_signature"]
        eff_devs = int(num_devices) if num_devices and num_devices > 0 else int(hw.get("device_count", 1))
        is_tpu = hw.get("is_tpu", False)
        is_gpu = hw.get("is_gpu", False)
        eff_split_by = _resolve_engine_split_by(
            split_by,
            is_tpu=is_tpu,
            is_gpu=is_gpu,
            eff_devs=eff_devs,
            total_gb=float(hw.get("total_gb", 16.0)),
            model_config=eff_model_cfg,
            dtype=dtype,
        )
        target_global_batch = (
            int(effective_batch_size)
            if (effective_batch_size is not None and int(effective_batch_size) > 0)
            else None
        )
        eff_dp_size = _resolve_eff_dp_size(eff_devs, eff_split_by, dp_size=dp_size)

        cache_sig = build_cache_signature(
            hardware_sig=sig,
            seq_len=seq_len,
            prompt_len=prompt_len,
            max_batch_size=max_batch_size,
            num_devices=eff_devs,
            require_remat=require_remat,
            worst_case_seq_len=worst_case_seq_len,
            dtype=dtype,
            tune_objective=self.objective.value,
            model_config=eff_model_cfg,
            config_overrides=config_overrides,
            split_by=eff_split_by,
            effective_batch_size=target_global_batch,
            dp_size=(eff_dp_size if target_global_batch is not None else None),
        )

        is_new = force_tune or self.architecture_detector.is_new_architecture(
            arch_info=arch_info,
            hardware_sig=sig,
            seq_len=seq_len,
            max_batch_size=max_batch_size,
            tune_objective=self.objective.value,
            device_signature=cache_sig,
        )

        if not is_new and self.use_cached_config:
            cached = self.cache_manager.load(arch_info.architecture_name, cache_sig)
            if cached is None and cache_sig != sig and max_batch_size is None and eff_devs == 1 and target_global_batch is None:
                cached = self.cache_manager.load(arch_info.architecture_name, sig)

            if cached and cached.get("tok_per_sec", 0) > 0:
                if (
                    cached.get("num_devices", 1) == eff_devs
                    and (not require_remat or cached.get("remat", False))
                    and (cached.get("split_by") is None or str(cached.get("split_by")).lower() == eff_split_by)
                    and (target_global_batch is None or int(cached.get("effective_batch_size") or 0) == target_global_batch)
                    and (target_global_batch is None or int(cached.get("dp_size") or eff_dp_size) == eff_dp_size)
                    and (target_global_batch is None or int(cached.get("batch_size", 0)) * eff_dp_size <= target_global_batch)
                ):
                    if self.verbose:
                        print("=" * 80)
                        print(
                            f"⚡ [AutoTuner] Architecture [{arch_info.architecture_name}] already verified on [{cache_sig}]."
                        )
                        print(f"   • Batch Size   : {cached['batch_size']}")
                        print(f"   • Remat Scan   : {cached['remat']}")
                        print(f"   • Peak Speed   : {cached.get('tok_per_sec', 0):,.0f} tok/s")
                        print(
                            f"⏩ Skipping micro-benchmarks and adopting verified parameters!\n"
                            + "=" * 80
                        )
                    return cached

        if self.verbose:
            print(f"🔍 [AutoTuner] New architecture or altered configuration detected: [{arch_info.architecture_name}]")
            print(f"   Initiating smart memory and throughput auto-tuning...")

        return self.tune(
            preset=arch_info.architecture_name,
            candidates=candidates,
            seq_len=seq_len,
            dtype=dtype,
            use_cached_config=self.use_cached_config,
            force_tune=force_tune,
            tune_objective=self.objective.value,
            prompt_len=prompt_len,
            max_batch_size=max_batch_size,
            benchmark_fn=benchmark_fn,
            fast=self.fast if fast is None else fast,
            worst_case_seq_len=worst_case_seq_len,
            model_config=eff_model_cfg,
            config_overrides=config_overrides,
            num_devices=eff_devs,
            require_remat=require_remat,
            split_by=eff_split_by,
            effective_batch_size=effective_batch_size,
            dp_size=dp_size,
        )

    def _tune_bisection(
        self,
        preset: str,
        candidates: List[Dict[str, Any]],
        runner: BenchmarkRunner,
        ladder: CandidateLadder,
        dtype: str,
        seq_len: int,
        prompt_len: int,
        benchmark_steps: int,
        obj_name: str,
        verbose: bool,
        mem_type: str,
        required_remat: Optional[bool] = None,
        target_global_batch: Optional[int] = None,
        dp_size: int = 1,
        **runner_kwargs,
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """
        Executes fast logarithmic geometric bisection search across candidate batch sizes.
        Reduces exploration complexity from O(N) to O(log N), finishing in 3-5 runs.
        """
        unique_batches = sorted(list(set(c["batch_size"] for c in candidates)))
        allowed_remat = {
            b: {bool(c.get("remat", True)) for c in candidates if c["batch_size"] == b}
            for b in unique_batches
        }
        results: List[Dict[str, Any]] = []
        best_config: Optional[Dict[str, Any]] = None
        best_score = -1.0
        eval_cache: Dict[Tuple[int, bool], Dict[str, Any]] = {}

        def candidate_remat(b: int) -> bool:
            if required_remat is not None:
                return bool(required_remat)
            modes = allowed_remat.get(b, {False})
            return False if False in modes else True

        def eval_batch(b: int, remat: Optional[bool] = None) -> Dict[str, Any]:
            nonlocal best_config, best_score
            r = candidate_remat(b) if remat is None else remat
            key = (b, r)
            if key in eval_cache:
                return eval_cache[key]

            if r not in allowed_remat.get(b, set()):
                skip_res = {
                    "preset": preset, "batch_size": b, "remat": r,
                    "tok_per_sec": 0.0, "steps_per_sec": 0.0,
                    "step_ms": None, "compile_time": None,
                    "memory_gb": 0.0, "memory_utilization_pct": 0.0,
                    "status": "SKIPPED (Not in candidate set)",
                }
                eval_cache[key] = skip_res
                return skip_res

            if ladder.should_skip(b, r):
                skip_res = {
                    "preset": preset,
                    "batch_size": b,
                    "remat": r,
                    "tok_per_sec": 0.0,
                    "steps_per_sec": 0.0,
                    "step_ms": None,
                    "compile_time": None,
                    "memory_gb": 0.0,
                    "memory_utilization_pct": 0.0,
                    "status": "SKIPPED (Pruned by Ladder)",
                }
                eval_cache[key] = skip_res
                return skip_res

            if verbose:
                print(f"[Bisection Probe] Testing: Batch {b:3d} | Remat: {str(r):5s} ... ", end="", flush=True)

            res = runner.run(
                preset=preset,
                batch_size=b,
                remat=r,
                seq_len=seq_len,
                num_steps=benchmark_steps,
                dtype=dtype,
                prompt_len=prompt_len,
                **runner_kwargs,
            )
            results.append(res)
            eval_cache[key] = res
            ladder.record_result(b, r, res.get("status", "FAIL"), tok_per_sec=res.get("tok_per_sec", 0.0))

            if res.get("status") == "PASS":
                _annotate_result_with_global_batch(res, target_global_batch, dp_size)
                tok_s = res.get("tok_per_sec", 0.0)
                steps_s = res.get("steps_per_sec", 0.0)
                m_gb = res.get("memory_gb", res.get("vram_gb", 0))
                m_pct = res.get("memory_utilization_pct", res.get("vram_utilization_pct", 0))
                loss_v = res.get("loss_reduction_per_sec", 0.0)
                loss_str = f" | dLoss/s: {loss_v:6.4f}" if loss_v > 0 else ""
                ga_str = (
                    f" | GA={res['grad_accum']} ({res['effective_steps_per_sec']:.3f} gstep/s)"
                    if target_global_batch is not None
                    else ""
                )

                if verbose:
                    print(
                        f"✓ {steps_s:5.2f} steps/s{ga_str} | {tok_s:8,.0f} tok/s | "
                        f"{mem_type}: {m_gb:4.1f} GB ({m_pct:4.1f}%){loss_str} | Latency: {res.get('step_ms', 0):6.1f}ms"
                    )
                score = score_benchmark_result(
                    res,
                    obj_name,
                    target_global_batch=target_global_batch,
                    dp_size=dp_size,
                )
                if score > best_score:
                    best_score = score
                    best_config = res
            else:
                if verbose:
                    print(f"❌ {res.get('status')}")

            return res

        if not unique_batches:
            return results, best_config

        # 1. Anchor probe & bisection strictly across remat=False-capable batches first
        # (prevents a remat=True-only upper tail from skipping intermediate remat=False batches).
        best_pass_idx: Optional[int] = None
        if required_remat is not None:
            req_r = bool(required_remat)
            valid_indices = [i for i, b in enumerate(unique_batches) if req_r in allowed_remat.get(b, set())]
            if valid_indices:
                lo_pos = 0
                hi_pos = len(valid_indices) - 1
                mid_pos = (lo_pos + hi_pos) // 2
                res_anchor = eval_batch(unique_batches[valid_indices[mid_pos]], remat=req_r)
                if res_anchor.get("status") == "PASS":
                    best_pass_idx = valid_indices[mid_pos]
                    if obj_name != TuneObjective.TOKENS_PER_SEC.value and mid_pos > lo_pos:
                        lower_pos = (lo_pos + mid_pos) // 2
                        if lower_pos < mid_pos:
                            eval_batch(unique_batches[valid_indices[lower_pos]], remat=req_r)
                        if lo_pos < lower_pos:
                            eval_batch(unique_batches[valid_indices[lo_pos]], remat=req_r)
                    if hi_pos > mid_pos:
                        res_high = eval_batch(unique_batches[valid_indices[hi_pos]], remat=req_r)
                        if res_high.get("status") == "PASS":
                            best_pass_idx = valid_indices[hi_pos]
                        else:
                            l_p, r_p = mid_pos, hi_pos
                            while r_p - l_p > 1:
                                m_p = (l_p + r_p) // 2
                                res_m = eval_batch(unique_batches[valid_indices[m_p]], remat=req_r)
                                if res_m.get("status") == "PASS":
                                    l_p = m_p
                                    best_pass_idx = valid_indices[m_p]
                                else:
                                    r_p = m_p
                else:
                    l_p, r_p = lo_pos, mid_pos
                    while r_p - l_p > 1:
                        m_p = (l_p + r_p) // 2
                        res_m = eval_batch(unique_batches[valid_indices[m_p]], remat=req_r)
                        if res_m.get("status") == "PASS":
                            l_p = m_p
                            best_pass_idx = valid_indices[m_p]
                        else:
                            r_p = m_p
                    if best_pass_idx is None:
                        res_low = eval_batch(unique_batches[valid_indices[lo_pos]], remat=req_r)
                        if res_low.get("status") == "PASS":
                            best_pass_idx = valid_indices[lo_pos]
            return results, best_config

        non_remat_indices = [i for i, b in enumerate(unique_batches) if False in allowed_remat.get(b, set())]
        if non_remat_indices:
            lo_pos = 0
            hi_pos = len(non_remat_indices) - 1
            mid_pos = (lo_pos + hi_pos) // 2
            res_anchor = eval_batch(unique_batches[non_remat_indices[mid_pos]], remat=False)

            if res_anchor.get("status") == "PASS":
                best_pass_idx = non_remat_indices[mid_pos]
                # For non-monotonic objectives (steps/s, loss_reduction/s, balanced), smaller batches
                # below the median anchor can outperform larger ones—probe lower bracket too.
                if obj_name != TuneObjective.TOKENS_PER_SEC.value and mid_pos > lo_pos:
                    lower_pos = (lo_pos + mid_pos) // 2
                    if lower_pos < mid_pos:
                        eval_batch(unique_batches[non_remat_indices[lower_pos]], remat=False)
                    if lo_pos < lower_pos:
                        eval_batch(unique_batches[non_remat_indices[lo_pos]], remat=False)

                # Probe highest non-remat candidate to find upper bound cleanly
                if hi_pos > mid_pos:
                    res_high = eval_batch(unique_batches[non_remat_indices[hi_pos]], remat=False)
                    if res_high.get("status") == "PASS":
                        best_pass_idx = non_remat_indices[hi_pos]
                    else:
                        l_p, r_p = mid_pos, hi_pos
                        while r_p - l_p > 1:
                            m_p = (l_p + r_p) // 2
                            res_m = eval_batch(unique_batches[non_remat_indices[m_p]], remat=False)
                            if res_m.get("status") == "PASS":
                                l_p = m_p
                                best_pass_idx = non_remat_indices[m_p]
                            else:
                                r_p = m_p
            else:
                # Anchor OOMed! Bisect downward between lo_pos and mid_pos
                l_p, r_p = lo_pos, mid_pos
                while r_p - l_p > 1:
                    m_p = (l_p + r_p) // 2
                    res_m = eval_batch(unique_batches[non_remat_indices[m_p]], remat=False)
                    if res_m.get("status") == "PASS":
                        l_p = m_p
                        best_pass_idx = non_remat_indices[m_p]
                    else:
                        r_p = m_p
                if best_pass_idx is None:
                    res_low = eval_batch(unique_batches[non_remat_indices[lo_pos]], remat=False)
                    if res_low.get("status") == "PASS":
                        best_pass_idx = non_remat_indices[lo_pos]

        # 2. Check activation rematerialization (remat=True)
        # Test if larger batches fit with activation checkpointing and beat best score
        if best_pass_idx is not None and best_pass_idx + 1 < len(unique_batches):
            curr_idx = best_pass_idx + 1
            while curr_idx < len(unique_batches):
                higher_b = unique_batches[curr_idx]
                res_h = eval_batch(higher_b, remat=True)
                if res_h.get("status") == "PASS":
                    curr_idx += 1
                else:
                    break
        elif best_pass_idx is None:
            # If all remat=False OOMed (or none allowed), bisect with remat=True
            l, r = 0, len(unique_batches) - 1
            any_remat_pass = False
            while l <= r:
                m = (l + r) // 2
                res_m = eval_batch(unique_batches[m], remat=True)
                if res_m.get("status") == "PASS":
                    any_remat_pass = True
                    l = m + 1
                else:
                    r = m - 1
            if any_remat_pass and obj_name != TuneObjective.TOKENS_PER_SEC.value and unique_batches:
                eval_batch(unique_batches[0], remat=True)
        return results, best_config

    def tune(
        self,
        preset: str = "v5_small",
        candidates: Optional[List[Dict[str, Any]]] = None,
        seq_len: int = 256,
        dtype: str = "auto",
        use_cached_config: bool = True,
        force_tune: bool = False,
        upload_winner: Optional[bool] = None,
        cloud_url: Optional[str] = None,
        cloud_token: Optional[str] = None,
        verbose: Optional[bool] = None,
        tune_objective: Optional[str] = None,
        prompt_len: int = 256,
        max_batch_size: Optional[int] = None,
        benchmark_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        fast: Optional[bool] = None,
        num_steps: Optional[int] = None,
        strategy: Optional[str] = None,
        hardware_info: Optional[Union[HardwareInfo, Dict[str, Any]]] = None,
        worst_case_seq_len: Optional[int] = None,
        model_config: Optional[Any] = None,
        config_overrides: Optional[Dict[str, Any]] = None,
        num_devices: Optional[int] = None,
        require_remat: bool = False,
        split_by: str = "auto",
        effective_batch_size: Optional[int] = None,
        dp_size: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Explores candidate configurations and selects the optimal hyperparameter settings."""
        if verbose is None:
            verbose = self.verbose
        if upload_winner is None:
            upload_winner = self.upload_winner
        if cloud_url is None:
            cloud_url = self.cloud_url
        if cloud_token is None:
            cloud_token = self.cloud_token

        # Default strategy: bisection when fast=True and candidates is None
        is_custom_candidates = candidates is not None
        if fast is None:
            fast = self.fast if not is_custom_candidates else False
        if strategy is None:
            strategy = "bisection" if (fast and not is_custom_candidates) else "linear"

        obj_enum = TuneObjective.from_str(tune_objective or self.objective)
        obj_name = obj_enum.value

        hw = hardware_info or (self.hardware_info if self.hardware_info is not None else self.get_hardware_info_fn())
        dev_kind = hw["device_kind"]
        is_tpu = hw.get("is_tpu", False)
        is_gpu = hw.get("is_gpu", False)
        total_gb = hw["total_gb"]
        sig = hw["hardware_signature"]
        eff_devs = int(num_devices) if num_devices and num_devices > 0 else int(hw.get("device_count", 1))
        eff_opt_mode = str(kwargs.get("opt_memory_mode") or "compact").lower()
        eff_split_by = _resolve_engine_split_by(
            split_by,
            is_tpu=is_tpu,
            is_gpu=is_gpu,
            eff_devs=eff_devs,
            total_gb=float(total_gb),
            model_config=model_config,
            dtype=dtype,
            mp_size=int(kwargs.get("mp_size", 1) or 1),
            opt_memory_mode=eff_opt_mode,
        )
        num_shells_cfg = int(
            getattr(model_config, "num_shells", None)
            or (model_config.get("num_shells") if isinstance(model_config, dict) else None)
            or (config_overrides or {}).get("num_shells")
            or 16
        )
        eff_shell_splits = resolve_shell_splits(num_shells_cfg, eff_devs, eff_split_by)
        eff_mp_size = int(kwargs.get("mp_size", 1) or 1)
        target_global_batch = (
            int(effective_batch_size)
            if (effective_batch_size is not None and int(effective_batch_size) > 0)
            else None
        )
        eff_dp_size = _resolve_eff_dp_size(
            eff_devs,
            eff_split_by,
            mp_size=eff_mp_size,
            dp_size=dp_size,
        )
        max_micro_for_global = (
            max(1, target_global_batch // eff_dp_size)
            if target_global_batch is not None
            else None
        )
        ladder_max_batch = (
            min(int(max_batch_size), max_micro_for_global)
            if (max_batch_size is not None and max_micro_for_global is not None)
            else (int(max_batch_size) if max_batch_size is not None else max_micro_for_global)
        )
        model_hash = extract_model_shape_hash(model_config, config_overrides)
        runner_kwargs = {
            "worst_case_seq_len": worst_case_seq_len,
            "model_config": model_config,
            "config_overrides": config_overrides,
            "num_devices": eff_devs,
            "split_by": eff_split_by,
            **kwargs,
        }
        cache_sig = build_cache_signature(
            hardware_sig=sig,
            seq_len=seq_len,
            prompt_len=prompt_len,
            max_batch_size=max_batch_size,
            num_devices=eff_devs,
            require_remat=require_remat,
            worst_case_seq_len=worst_case_seq_len,
            dtype=dtype,
            tune_objective=obj_name,
            model_config=model_config,
            config_overrides=config_overrides,
            split_by=eff_split_by,
            opt_memory_mode=eff_opt_mode,
            effective_batch_size=target_global_batch,
            dp_size=(eff_dp_size if target_global_batch is not None else None),
        )
        mem_type = hw.get("memory_type", "HBM" if is_tpu else ("VRAM" if is_gpu else "RAM"))

        runner = BenchmarkRunner(benchmark_fn) if benchmark_fn else self.benchmark_runner

        def _is_cache_safe(cfg: Optional[Dict[str, Any]]) -> bool:
            if not cfg or cfg.get("tok_per_sec", 0) <= 0:
                return False
            if cfg.get("seq_len", 256) != seq_len:
                return False
            if max_batch_size is not None and int(cfg.get("batch_size", 0)) > int(max_batch_size):
                return False
            if cfg.get("num_devices", 1) != eff_devs:
                return False
            if require_remat and not cfg.get("remat", False):
                return False
            # Ensure prompt length matches if recorded in cache entry
            if cfg.get("prompt_len") is not None and int(cfg.get("prompt_len")) != int(prompt_len):
                return False
            # Ensure dtype matches if recorded in cache entry
            if cfg.get("dtype") is not None and str(cfg.get("dtype")).lower().replace(" ", "") != str(dtype).lower().replace(" ", ""):
                return False
            # Ensure model shape matches if recorded
            if model_hash and cfg.get("model_hash") is not None and cfg.get("model_hash") != model_hash:
                return False
            cfg_obj = cfg.get("tune_objective")
            if cfg_obj is not None and cfg_obj != obj_name:
                return False
            cfg_split = cfg.get("split_by")
            if cfg_split is not None and str(cfg_split).lower() != eff_split_by:
                return False
            cfg_opt_mode = cfg.get("opt_memory_mode")
            if cfg_opt_mode is not None and str(cfg_opt_mode).lower() != eff_opt_mode:
                return False
            if target_global_batch is not None:
                if int(cfg.get("effective_batch_size") or 0) != target_global_batch:
                    return False
                if int(cfg.get("dp_size") or eff_dp_size) != eff_dp_size:
                    return False
                if int(cfg.get("batch_size", 0)) * eff_dp_size > target_global_batch:
                    return False
            if worst_case_seq_len and worst_case_seq_len > seq_len:
                def _cfg_attr(name: str, default_val: int) -> int:
                    if model_config is not None:
                        val = getattr(model_config, name, None)
                        if val is None and isinstance(model_config, dict):
                            val = model_config.get(name)
                        if val is not None:
                            return int(val)
                    if config_overrides and name in config_overrides and config_overrides[name] is not None:
                        return int(config_overrides[name])
                    return default_val

                eff_surface_dim = _cfg_attr("surface_dim", _cfg_attr("hidden_dim", 768))
                eff_vocab = _cfg_attr("vocab_size", 32000)
                eff_sens_layers = _cfg_attr("num_sensory_layers", 4)
                dt_l = str(dtype).lower()
                is_bf16 = "bf16" in dt_l or "bfloat16" in dt_l
                is_fp16 = (not is_bf16) and ("fp16" in dt_l or "float16" in dt_l)
                eff_bpt = 4 if ("32" in dt_l or "fp32" in dt_l) else 2
                est_params = (
                    estimate_v5_param_count(model_config)
                    if model_config is not None
                    else ((eff_vocab * eff_surface_dim) + (num_shells_cfg * 9 * eff_surface_dim * eff_surface_dim))
                )
                est_param_bytes = int(est_params * eff_bpt)

                est = estimate_peak_hbm(
                    param_bytes=est_param_bytes,
                    batch_size=cfg["batch_size"],
                    seq_len=worst_case_seq_len,
                    prompt_len=prompt_len,
                    num_shells=num_shells_cfg,
                    surface_dim=eff_surface_dim,
                    remat=cfg.get("remat", True),
                    bytes_per_tok=eff_bpt,
                    total_memory_bytes=hw.get("total_memory_bytes"),
                    num_devices=eff_devs,
                    vocab_size=eff_vocab,
                    split_by=eff_split_by,
                    shell_splits=eff_shell_splits,
                    opt_memory_mode=eff_opt_mode,
                    num_sensory_layers=eff_sens_layers,
                    dtype_is_fp16=is_fp16,
                )
                if est.predicted_oom:
                    if verbose:
                        print(f"⚠️ [AutoTuner Cache Guard] Cached candidate (B={cfg['batch_size']}, remat={cfg.get('remat')}) predicts OOM at worst_case_seq_len={worst_case_seq_len}. Re-benchmarking safe ladder.")
                    return False
            return True

        # 1. First Priority: Check cached configs if caching is enabled
        if use_cached_config and not force_tune and candidates is None:
            cached_local = self.cache_manager.load(preset, cache_sig)
            if _is_cache_safe(cached_local):
                if verbose:
                    steps_s = cached_local.get("steps_per_sec") or (
                        1000.0 / cached_local["step_ms"] if cached_local.get("step_ms") else 0.0
                    )
                    print("=" * 80)
                    print(f"⚡ [AutoTuner] Loaded verified local config for [{preset}] on [{cache_sig}]:")
                    print(f"   • Batch Size  : {cached_local['batch_size']}")
                    print(f"   • Remat Scan  : {cached_local['remat']}")
                    print(f"   • Step Rate   : {steps_s:.2f} steps/s ({cached_local.get('step_ms', 0):.1f} ms)")
                    print(f"   • Peak Speed  : {cached_local.get('tok_per_sec', 0):,.0f} tok/s")
                    m_gb = cached_local.get("memory_gb", cached_local.get("vram_gb", 0))
                    m_pct = cached_local.get("memory_utilization_pct", cached_local.get("vram_utilization_pct", 0))
                    print(f"   • {mem_type} Util   : {m_gb:.1f} GB ({m_pct:.1f}%)")
                    print(f"⏩ Skipping micro-benchmarks and adopting verified parameters!\n" + "=" * 80)
                return cached_local

            # Optional remote sync (bioflo.in)
            try:
                import re as _re_sig
                from src.cloud_sync import fetch_remote_hardware_config

                def _parse_remote_bool(val: Any, default_b: bool = True) -> bool:
                    if isinstance(val, bool):
                        return val
                    if isinstance(val, (int, float)):
                        return bool(val)
                    if isinstance(val, str):
                        s = val.strip().lower()
                        if s in ("0", "false", "no", "off", ""):
                            return False
                        if s in ("1", "true", "yes", "on"):
                            return True
                    return default_b

                def _hydrate_remote_config(raw_cfg: Optional[Dict[str, Any]], queried_sig: str, is_exact_sig: bool) -> Optional[Dict[str, Any]]:
                    if not isinstance(raw_cfg, dict):
                        return None
                    sanitized_q = _re_sig.sub(r"[^a-zA-Z0-9_\-]", "_", str(queried_sig))
                    ret_dev = raw_cfg.get("device")
                    # Reject generic 'default' fallback when querying a specific signature
                    if ret_dev is not None and str(ret_dev) == "default" and str(queried_sig) != "default":
                        return None
                    hydrated = dict(raw_cfg)
                    # Normalize scalar types (PHP/JSON may serialize numeric or boolean fields as strings/ints)
                    for int_k in ("batch_size", "seq_len", "num_devices", "dp_size", "effective_batch_size", "prompt_len", "worst_case_seq_len"):
                        if hydrated.get(int_k) is not None:
                            try:
                                hydrated[int_k] = int(hydrated[int_k])
                            except (TypeError, ValueError):
                                pass
                    for flt_k in ("tok_per_sec", "step_ms", "steps_per_sec", "vram_gb", "vram_utilization_pct", "memory_gb", "memory_utilization_pct"):
                        if hydrated.get(flt_k) is not None:
                            try:
                                hydrated[flt_k] = float(hydrated[flt_k])
                            except (TypeError, ValueError):
                                pass
                    if "remat" in hydrated:
                        hydrated["remat"] = _parse_remote_bool(hydrated["remat"], default_b=True)
                    if hydrated.get("memory_gb") is None and hydrated.get("vram_gb") is not None:
                        hydrated["memory_gb"] = hydrated["vram_gb"]
                    if hydrated.get("memory_utilization_pct") is None and hydrated.get("vram_utilization_pct") is not None:
                        hydrated["memory_utilization_pct"] = hydrated["vram_utilization_pct"]
                    if not hydrated.get("steps_per_sec") and float(hydrated.get("step_ms") or 0.0) > 0.0:
                        hydrated["steps_per_sec"] = 1000.0 / float(hydrated["step_ms"])
                    # When bioflo.in returns an exact cache_sig match, hydrate fields stripped by sync.php's
                    # fixed schema (cache_sig already uniquely encodes num_devices, split_by, dp_size, gbs, etc.).
                    exact_dev_ok = (ret_dev is None) or (str(ret_dev) in (str(queried_sig), sanitized_q))
                    if is_exact_sig and exact_dev_ok:
                        if hydrated.get("num_devices") is None:
                            hydrated["num_devices"] = eff_devs
                        if hydrated.get("split_by") is None:
                            hydrated["split_by"] = eff_split_by
                        if hydrated.get("opt_memory_mode") is None:
                            hydrated["opt_memory_mode"] = eff_opt_mode
                        if hydrated.get("prompt_len") is None:
                            hydrated["prompt_len"] = prompt_len
                        if hydrated.get("tune_objective") is None:
                            hydrated["tune_objective"] = obj_name
                        if model_hash and hydrated.get("model_hash") is None:
                            hydrated["model_hash"] = model_hash
                        if worst_case_seq_len is not None and hydrated.get("worst_case_seq_len") is None:
                            hydrated["worst_case_seq_len"] = worst_case_seq_len
                        if target_global_batch is not None and hydrated.get("effective_batch_size") is None:
                            hydrated["effective_batch_size"] = target_global_batch
                        if hydrated.get("dp_size") is None:
                            hydrated["dp_size"] = eff_dp_size
                    return hydrated

                raw_remote = fetch_remote_hardware_config(
                    model=preset, device_signature=cache_sig, url=cloud_url, token=cloud_token
                )
                cached_remote = _hydrate_remote_config(raw_remote, cache_sig, is_exact_sig=True)
                if cached_remote is None and cache_sig != sig and eff_devs == 1 and target_global_batch is None:
                    fallback_raw = fetch_remote_hardware_config(
                        model=preset, device_signature=sig, url=cloud_url, token=cloud_token
                    )
                    fallback_remote = _hydrate_remote_config(fallback_raw, sig, is_exact_sig=False)
                    if fallback_remote and _is_cache_safe(fallback_remote):
                        cached_remote = fallback_remote
                if _is_cache_safe(cached_remote):
                    _annotate_result_with_global_batch(cached_remote, target_global_batch, eff_dp_size)
                    if verbose:
                        print("=" * 80)
                        print(f"🌐 [AutoTuner] Retrieved verified optimal config from bioflo.in for [{preset}] on [{cache_sig}]:")
                        print(f"   • Batch Size  : {cached_remote['batch_size']}")
                        print(f"   • Remat Scan  : {cached_remote['remat']}")
                        print(f"   • Peak Speed  : {cached_remote.get('tok_per_sec', 0):,.0f} tok/s")
                        m_gb = cached_remote.get("memory_gb", cached_remote.get("vram_gb", 0))
                        m_pct = cached_remote.get("memory_utilization_pct", cached_remote.get("vram_utilization_pct", 0))
                        print(f"   • {mem_type} Util   : {m_gb:.1f} GB ({m_pct:.1f}%)")
                        print(f"⏩ Skipping micro-benchmarks and adopting verified parameters from website!\n" + "=" * 80)
                    self.cache_manager.save(preset, cache_sig, cached_remote)
                    return cached_remote
                elif cached_remote is not None and verbose:
                    print(
                        f"ℹ️ [AutoTuner] Remote config from bioflo.in did not satisfy active constraints "
                        f"(B={cached_remote.get('batch_size')}, seq={cached_remote.get('seq_len')}, "
                        f"dev={cached_remote.get('num_devices')}, remat={cached_remote.get('remat')}); re-benchmarking."
                    )
            except Exception as e:
                if verbose:
                    print(f"ℹ️ [AutoTuner] Remote config check notice: {e}")

        # 2. Benchmarking execution
        speed_tag = " [GEOMETRIC BISECTION SEARCH]" if strategy == "bisection" else ""
        if verbose:
            print("=" * 80)
            print(f"🚀 AUTOTUNER: AUTOMATIC {obj_enum.label.upper()} & {mem_type} OPTIMIZATION{speed_tag}")
            print("=" * 80)
            print(f"Hardware Platform  : {hw.get('device_count', 1)} x {dev_kind} ({sig})")
            print(f"Detected Memory    : {total_gb:.1f} GB Available {mem_type}")
            cap_str = f", MaxBatch: {max_batch_size}" if max_batch_size is not None else ""
            print(f"Target Preset/Arch : {preset} (PromptLen: {prompt_len}, SeqLen: {seq_len}{cap_str})")
            if eff_devs > 1 and eff_split_by != "none":
                print(f"Split Strategy     : {eff_split_by} ({eff_shell_splits}-way across {eff_devs} devices)")
            if target_global_batch is not None:
                print(f"Global Batch Target: {target_global_batch} (DP Replicas: {eff_dp_size}, Max Micro: {max_micro_for_global}/replica)")
            print(f"Tune Objective     : {obj_enum.label}")
            print("-" * 80)

        target_ladder_seq = worst_case_seq_len if (worst_case_seq_len and worst_case_seq_len > seq_len) else seq_len

        # Smart candidate ladder generation: on >=16GB accelerators, start at 32 or 64 for short seqs,
        # while preserving small safe micro-batches (2, 4, 8) at long contexts (>=1024) on <=24GB devices.
        min_batch = None
        if total_gb >= 64.0 and ladder_max_batch is None:
            min_batch = 64
        elif total_gb >= 28.0 and ladder_max_batch is None:
            min_batch = 32
        elif total_gb >= 16.0 and ladder_max_batch is None:
            if target_ladder_seq >= 2048:
                min_batch = None  # Let search.py model-tier & seq-aware ladder include 2/4/8
            elif target_ladder_seq >= 1024:
                min_batch = 8
            else:
                min_batch = 32
        elif total_gb >= 12.0 and ladder_max_batch is None:
            min_batch = None if target_ladder_seq >= 1024 else 16

        if candidates is None:
            candidates = generate_vram_maximizing_candidates(
                preset=preset,
                total_gb=total_gb,
                seq_len=target_ladder_seq,
                max_batch_size=ladder_max_batch,
                min_batch_size=min_batch,
                fast=fast,
            )
        if require_remat:
            candidates = [dict(c, remat=True) for c in candidates]

        ladder = CandidateLadder(
            candidates,
            enable_plateau_pruning=fast,
            plateau_tolerance=2,
        )

        benchmark_steps = (
            num_steps if num_steps is not None else (2 if (is_tpu or is_gpu) else 1)
        )

        try:
            # Execution mode: Bisection vs Linear
            if strategy == "bisection" and not is_custom_candidates:
                results, best_config = self._tune_bisection(
                    preset=preset,
                    candidates=candidates,
                    runner=runner,
                    ladder=ladder,
                    dtype=dtype,
                    seq_len=seq_len,
                    prompt_len=prompt_len,
                    benchmark_steps=benchmark_steps,
                    obj_name=obj_name,
                    verbose=verbose,
                    mem_type=mem_type,
                    required_remat=True if require_remat else None,
                    target_global_batch=target_global_batch,
                    dp_size=eff_dp_size,
                    **runner_kwargs,
                )
            else:
                results = []
                best_config = None
                best_score = -1.0

                for idx, c in enumerate(candidates, 1):
                    b = c["batch_size"]
                    r = c.get("remat", True)

                    # Smart branch pruning & plateau early-stopping
                    if ladder.should_skip(b, r):
                        continue

                    if verbose:
                        print(f"[{idx}/{len(candidates)}] Testing: Batch {b:3d} | Remat: {str(r):5s} ... ", end="", flush=True)

                    res = runner.run(
                        preset=preset,
                        batch_size=b,
                        remat=r,
                        seq_len=seq_len,
                        num_steps=benchmark_steps,
                        dtype=dtype,
                        prompt_len=prompt_len,
                        **runner_kwargs,
                    )
                    results.append(res)
                    ladder.record_result(
                        b, r, res.get("status", "FAIL"), tok_per_sec=res.get("tok_per_sec", 0.0)
                    )

                    if res.get("status") == "PASS":
                        _annotate_result_with_global_batch(res, target_global_batch, eff_dp_size)
                        tok_s = res.get("tok_per_sec", 0.0)
                        steps_s = res.get("steps_per_sec", 0.0)
                        m_gb = res.get("memory_gb", res.get("vram_gb", 0))
                        m_pct = res.get("memory_utilization_pct", res.get("vram_utilization_pct", 0))
                        loss_v = res.get("loss_reduction_per_sec", 0.0)
                        loss_str = f" | dLoss/s: {loss_v:6.4f}" if loss_v > 0 else ""
                        ga_str = (
                            f" | GA={res['grad_accum']} ({res['effective_steps_per_sec']:.3f} gstep/s)"
                            if target_global_batch is not None
                            else ""
                        )

                        if verbose:
                            print(
                                f"✓ {steps_s:5.2f} steps/s{ga_str} | {tok_s:8,.0f} tok/s | "
                                f"{mem_type}: {m_gb:4.1f} GB ({m_pct:4.1f}%){loss_str} | Latency: {res.get('step_ms', 0):6.1f}ms"
                            )
                        score = score_benchmark_result(
                            res,
                            obj_name,
                            target_global_batch=target_global_batch,
                            dp_size=eff_dp_size,
                        )
                        if score > best_score:
                            best_score = score
                            best_config = res
                    else:
                        if verbose:
                            print(f"❌ {res.get('status')}")

                    if ladder.stopped_due_to_plateau and verbose:
                        print(
                            f"🛑 [AutoTuner] Peak throughput reached ({ladder.peak_throughput:,.0f} tok/s at Batch {ladder.peak_batch}). "
                            f"Early-stopping search ladder to save time."
                        )
                        break
        finally:
            try:
                from autotune.adapters.v5 import clear_v5_adapter_cache
                clear_v5_adapter_cache()
            except Exception:
                pass
            try:
                import jax
                if hasattr(jax, "clear_caches"):
                    jax.clear_caches()
            except Exception:
                pass
            try:
                import gc
                gc.collect()
            except Exception:
                pass

        if verbose:
            print("\n" + "=" * 92)
            print(f"📊 AUTO-TUNING {mem_type}, STEPS/S & THROUGHPUT BENCHMARK RESULTS")
            print("=" * 92)
            mem_hdr = f"{mem_type} Util"
            if target_global_batch is not None:
                print(f"{'Preset':<10} | {'Batch':<5} | {'Remat':<5} | {'GA':<3} | {'GStep/s':<8} | {'Step':<8} | {'Steps/s':<7} | {mem_hdr:<13} | {'Throughput':<14} | {'Status'}")
                print("-" * 106)
            else:
                print(f"{'Preset':<10} | {'Batch':<5} | {'Remat':<5} | {'Compile':<8} | {'Step':<8} | {'Steps/s':<7} | {mem_hdr:<13} | {'Throughput':<14} | {'Status'}")
                print("-" * 92)
            for r in results:
                c_str = f"{r['compile_time']:.1f}s" if r.get('compile_time') is not None else "-"
                s_str = f"{r['step_ms']:.1f}ms" if r.get('step_ms') is not None else "-"
                st_s = f"{r.get('steps_per_sec', 0.0):.2f}/s" if r.get('steps_per_sec', 0.0) > 0 else "-"
                m_g = r.get('memory_gb', r.get('vram_gb', 0))
                m_p = r.get('memory_utilization_pct', r.get('vram_utilization_pct', 0))
                v_str = f"{m_g:.1f}GB ({m_p:.0f}%)" if m_g > 0 else "-"
                t_str = f"{r.get('tok_per_sec', 0):,.0f} tok/s" if r.get('tok_per_sec', 0) > 0 else "-"
                winner_mark = " 🏆 (WINNER)" if (best_config and r == best_config) else ""
                if target_global_batch is not None:
                    ga_v = str(r['grad_accum']) if r.get('grad_accum') is not None else "-"
                    gst_s = f"{r.get('effective_steps_per_sec', 0.0):.3f}/s" if r.get('effective_steps_per_sec', 0.0) > 0 else "-"
                    print(f"{r['preset']:<10} | {r['batch_size']:<5} | {str(r['remat']):<5} | {ga_v:<3} | {gst_s:<8} | {s_str:<8} | {st_s:<7} | {v_str:<13} | {t_str:<14} | {r['status'] + winner_mark}")
                else:
                    print(f"{r['preset']:<10} | {r['batch_size']:<5} | {str(r['remat']):<5} | {c_str:<8} | {s_str:<8} | {st_s:<7} | {v_str:<13} | {t_str:<14} | {r['status'] + winner_mark}")
            print("=" * (106 if target_global_batch is not None else 92))

        if best_config is None:
            fb_dtype, _ = resolve_jax_compute_dtype(dtype)
            conservative_acc_bs = (
                (min_batch or 4)
                if (target_ladder_seq >= 2048 or num_shells_cfg >= 32)
                else (8 if target_ladder_seq >= 1024 else 16)
            )
            fb_bs = conservative_acc_bs if (is_tpu or is_gpu) else 2
            if ladder_max_batch is not None:
                fb_bs = max(1, min(fb_bs, int(ladder_max_batch)))
            best_config = {
                "preset": preset,
                "batch_size": fb_bs,
                "remat": True,
                "seq_len": seq_len,
                "prompt_len": prompt_len,
                "dtype": "bf16" if str(fb_dtype).endswith("bfloat16") else "fp32",
                "steps_per_sec": 0.0,
                "tok_per_sec": 0.0,
                "vram_gb": 0.0,
                "vram_utilization_pct": 0.0,
                "tune_objective": obj_name,
                "tuner_version": 2,
                "status": "DEFAULT_FALLBACK",
            }
            _annotate_result_with_global_batch(best_config, target_global_batch, eff_dp_size)
            if verbose:
                print("⚠️ All benchmark candidates failed. Falling back to conservative defaults.")
        else:
            _annotate_result_with_global_batch(best_config, target_global_batch, eff_dp_size)
            best_config["tune_objective"] = obj_name
            best_config["max_batch_size"] = max_batch_size
            if worst_case_seq_len is not None:
                best_config["worst_case_seq_len"] = worst_case_seq_len
            best_config["tuner_version"] = 2
            if verbose:
                print(f"🏆 OPTIMAL CONFIGURATION SELECTED ({obj_name.upper()}):")
                print(f"   • Batch Size  : {best_config['batch_size']}")
                if target_global_batch is not None:
                    ga_w = best_config.get("grad_accum", 1)
                    gsteps_w = best_config.get("effective_steps_per_sec", 0.0)
                    print(f"   • Global Batch: {target_global_batch} (Micro: {best_config['batch_size']} × DP: {eff_dp_size} × GradAccum: {ga_w})")
                    print(f"   • Global Step : {gsteps_w:.3f} global steps/second")
                print(f"   • Remat Scan  : {best_config['remat']}")
                print(f"   • Step Rate   : {best_config.get('steps_per_sec', 0.0):.2f} steps/second ({best_config.get('step_ms', 0):.1f} ms)")
                print(f"   • Peak Speed  : {best_config.get('tok_per_sec', 0):,.0f} tokens/second")
                m_gb = best_config.get("memory_gb", best_config.get("vram_gb", 0))
                m_pct = best_config.get("memory_utilization_pct", best_config.get("vram_utilization_pct", 0))
                print(f"   • {mem_type} Util   : {m_gb:.1f} GB ({m_pct:.1f}% of {total_gb:.1f} GB)")
                if best_config.get("loss_reduction_per_sec", 0) > 0:
                    print(f"   • dLoss/sec   : {best_config['loss_reduction_per_sec']:.6f}")
                print("=" * 92)

            # Save locally
            best_config["num_devices"] = eff_devs
            best_config["split_by"] = eff_split_by
            best_config["shell_splits"] = eff_shell_splits
            best_config["prompt_len"] = prompt_len
            best_config["dtype"] = str(dtype)
            best_config["tune_objective"] = obj_name
            best_config["require_remat"] = require_remat
            best_config["opt_memory_mode"] = eff_opt_mode
            if model_hash:
                best_config["model_hash"] = model_hash
            if worst_case_seq_len:
                best_config["worst_case_seq_len"] = worst_case_seq_len
            self.cache_manager.save(preset, cache_sig, best_config)

            # Push remote if configured
            if upload_winner:
                try:
                    from src.cloud_sync import push_remote_hardware_config
                    ok = push_remote_hardware_config(
                        model=preset,
                        device_signature=cache_sig,
                        config=best_config,
                        url=cloud_url,
                        token=cloud_token,
                    )
                    if ok and verbose:
                        print(f"🌐 [AutoTuner] Winning configuration saved to website bioflo.in!\n")
                except Exception as e:
                    if verbose:
                        print(f"ℹ️ [AutoTuner] Website sync notice: {e}\n")

        return best_config


def auto_tune_environment(
    preset: str = "v5_small",
    candidates: Optional[List[Dict[str, Any]]] = None,
    seq_len: int = 256,
    dtype: str = "auto",
    use_cached_config: bool = True,
    force_tune: bool = False,
    upload_winner: bool = True,
    cloud_url: Optional[str] = None,
    cloud_token: Optional[str] = None,
    verbose: bool = True,
    tune_objective: str = "balanced",
    prompt_len: int = 256,
    max_batch_size: Optional[int] = None,
    fast: bool = True,
    num_steps: Optional[int] = None,
    strategy: Optional[str] = None,
    hardware_info: Optional[Union[HardwareInfo, Dict[str, Any]]] = None,
    worst_case_seq_len: Optional[int] = None,
    model_config: Optional[Any] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
    num_devices: Optional[int] = None,
    require_remat: bool = False,
    split_by: str = "auto",
    effective_batch_size: Optional[int] = None,
    dp_size: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Functional convenience entrypoint matching legacy CerebroSpheroid auto_tune_environment."""
    tuner = AutoTuner(
        objective=tune_objective,
        use_cached_config=use_cached_config,
        upload_winner=upload_winner,
        cloud_url=cloud_url,
        cloud_token=cloud_token,
        verbose=verbose,
        fast=fast,
    )
    return tuner.tune(
        preset=preset,
        candidates=candidates,
        seq_len=seq_len,
        dtype=dtype,
        use_cached_config=use_cached_config,
        force_tune=force_tune,
        tune_objective=tune_objective,
        prompt_len=prompt_len,
        max_batch_size=max_batch_size,
        fast=fast,
        num_steps=num_steps,
        strategy=strategy,
        hardware_info=hardware_info,
        worst_case_seq_len=worst_case_seq_len,
        model_config=model_config,
        config_overrides=config_overrides,
        num_devices=num_devices,
        require_remat=require_remat,
        split_by=split_by,
        effective_batch_size=effective_batch_size,
        dp_size=dp_size,
        **kwargs,
    )


# Backward-compatible alias
run_auto_tuner = auto_tune_environment
