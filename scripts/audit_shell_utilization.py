#!/usr/bin/env python3
"""
CerebroSpheroid V5: Dynamic Shell Utilization, NS-5 Update & Readout-Path Auditor

Observational and counterfactual audit across concentric laminae (Shells 0..K-1):
1. Gradient & NS-5 Update Analysis:
   - Per-shell gradient norms ||dL/dw_down[k]||_2, relative R_k vs S0
   - Per-shell NS-5 slice_norm, slice_scale, preconditioned update ||O_k||_F,
     and relative parameter update (aspect_scale * ||O_k||_F / ||W_k||_F)
2. Multi-Cycle Jacobian Sensitivity:
   - Finite-perturbation sensitivity of S0, S15, shell_pool, and final logits
     to independent shell perturbations at init_state across full deliberation
   - Exact JAX JVP autodiff validation on S0, S7, and S15
3. Full 16-Shell Analysis:
   - Individual zero-ablation across all K=16 shells (+ Core-Only, Outer-Only)
   - Full 16x16 cross-shell cosine similarity matrix
4. Full Intra-Shell Transformation Ablation:
   - Bypassing nonlinear SwiGLU output per shell (preserving residual + transport)
5. Readout-Path Decomposition:
   - Learned motor.input_gate & softmax(motor.shell_score) weights
   - Counterfactual ablation of S15 surface, S0 core, Resonance, Shell Pool, and Plan

Supports single checkpoint (--checkpoint) or chronological multi-checkpoint
comparison (--checkpoints ...) with explicit per-checkpoint config reconstruction.
"""

import os
import sys
import math
import argparse
from typing import Dict, Tuple, List, Optional, Any
import numpy as np
from transformers import AutoTokenizer

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

import jax
import jax.numpy as jnp

from src.v5_config import infer_v5_config_from_state_dict
from src.jax.v5_model import (
    ModelConfigV5,
    training_rollout,
    deliberate_step,
    deliberate_cycles_jax,
    encode_sensory,
    emit_step,
)
from src.jax.checkpoint import load_jax_checkpoint, load_raw_checkpoint_dict
from src.jax.spheroid_optimizer import zeropower_via_newtonschulz5_jax


# Fixed multi-domain evaluation corpus (4 batches x 2 sequences = 8 sequences, 128+ tokens each)
FIXED_EVAL_BATCHES_TEXT: List[List[str]] = [
    [
        (
            "The fundamental equations of general relativity describe how spacetime curves in the presence of "
            "mass-energy and momentum. Einstein's field equations relate the Einstein tensor, which encodes local "
            "spacetime curvature, to the stress-energy tensor. Solutions such as the Schwarzschild and Kerr metrics "
            "predict black holes, gravitational lensing, and time dilation in strong gravitational fields."
        ),
        (
            "Quantum electrodynamics is the relativistic quantum field theory of electrodynamics. It describes how "
            "light and matter interact through the exchange of virtual photons. Perturbation theory using Feynman "
            "diagrams yields extraordinarily precise predictions for the anomalous magnetic moment of the electron "
            "and the Lamb shift in hydrogen atoms."
        ),
    ],
    [
        (
            "To implement a distributed key-value store with Raft consensus, one must establish leader election, "
            "log replication, and safety invariants. Each server operates in one of three states: leader, follower, "
            "or candidate. Randomized election timeouts prevent split votes, and log entries are committed only "
            "after a majority of nodes acknowledge persistence to stable storage."
        ),
        (
            "def binary_search_left(arr, target):\n"
            "    lo, hi = 0, len(arr)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid\n"
            "    return lo\n"
            "# Time complexity is O(log n) with O(1) auxiliary space across sorted sequences."
        ),
    ],
    [
        (
            "In molecular biology, ribosomal RNA facilitates peptide bond formation during protein synthesis in the "
            "cytoplasm. Messenger RNA codons are decoded by transfer RNA anticodons inside the ribosome's A, P, and E "
            "sites. GTP-dependent elongation factors ensure translational fidelity and directional translocation "
            "along the mRNA transcript from the 5-prime to the 3-prime end."
        ),
        (
            "Cellular respiration converts biochemical energy from nutrients into adenosine triphosphate through "
            "glycolysis, the citric acid cycle, and oxidative phosphorylation. Inside the inner mitochondrial "
            "membrane, the electron transport chain establishes a proton gradient that drives ATP synthase "
            "to phosphorylate ADP into ATP."
        ),
    ],
    [
        (
            "The United States is a country in North America bordered by Canada to the north and Mexico to the south. "
            "Over the nineteenth and twentieth centuries, industrialization, westward expansion, and scientific "
            "research transformed its economy and institutions. The Constitution establishes a federal republic "
            "with separation of powers across legislative, executive, and judicial branches."
        ),
        (
            "Deep learning architectures with residual connections preserve gradient propagation across hundreds of "
            "layers during backpropagation. By adding identity skip connections around nonlinear transformations, "
            "optimization avoids vanishing gradients and enables stable convergence on large-scale sequence "
            "modeling, computer vision, and scientific reasoning benchmarks."
        ),
    ],
]


def _extract_state_and_meta(ckpt: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if isinstance(ckpt.get("model_state"), dict):
        sd = ckpt["model_state"]
    elif isinstance(ckpt.get("model"), dict):
        sd = ckpt["model"]
    else:
        sd = ckpt
    meta = {k: v for k, v in ckpt.items() if k not in ("model_state", "opt_state", "optimizer") and not isinstance(v, dict)}
    return sd, meta


def reconstruct_checkpoint_config(checkpoint_path: str, preset: str = "v5_small") -> Tuple[ModelConfigV5, Dict[str, Any], Dict[str, Any]]:
    """Reconstructs the exact trained ModelConfigV5 from checkpoint metadata and tensor shapes."""
    from src.jax.checkpoint import infer_v5_config_from_checkpoint

    ckpt = load_raw_checkpoint_dict(checkpoint_path)
    sd, meta = _extract_state_and_meta(ckpt)

    cfg = infer_v5_config_from_checkpoint(ckpt, default_preset=preset)
    n_extra_sensory = sum(
        1 for k in sd
        if (k.startswith("sensory_dnn.extra_layers.") or k.startswith("sensory.extra_layers.") or k.startswith("sensory.layers."))
        and k.endswith(".norm1.weight")
    )
    cfg.num_sensory_layers = 1 + n_extra_sensory
    cfg.use_sensory_self_attn = "sensory.out_self.weight" in sd or "sensory_dnn.out_self.weight" in sd
    cfg.use_laminar_transport = "core.laminar_in_gate" in sd or "volumetric_core.laminar_in_gate" in sd
    cfg.use_spectral_core_readout = (
        "motor.spectral_band_gains" in sd
        or "motor.spectral_residual_gate" in sd
        or "core.spectral_band_gates" in sd
        or "volumetric_core.spectral_band_gates" in sd
    )
    cfg.use_deliberation_probe = "core.deliberation_probe.weight" in sd or "deliberation_probe.weight" in sd
    hg_w = sd.get("core.halting_gate.weight", sd.get("halting_gate.weight"))
    cfg.use_adaptive_thinking = bool(hg_w is not None and float(np.max(np.abs(np.asarray(hg_w, dtype=np.float32)))) > 0.0)

    if "use_centralized_readout" in meta:
        cfg.use_centralized_readout = bool(meta["use_centralized_readout"])
    else:
        ig = sd.get("motor.input_gate")
        sc = sd.get("motor.shell_score")
        if ig is not None and sc is not None:
            # In centralized readout, ig[0], ig[3], and motor.shell_score receive zero gradients and stay at init (1.0, 0.0)
            ig_vals = np.asarray(ig, dtype=np.float32).tolist()
            sc_std = float(np.std(np.asarray(sc, dtype=np.float32)))
            cfg.use_centralized_readout = (abs(ig_vals[0] - 1.0) < 1e-6 and abs(ig_vals[3] - 1.0) < 1e-6 and sc_std < 1e-6)

    cfg.use_rope = bool(meta.get("use_rope", True))
    cfg.top_k_resonance = int(meta.get("top_k_resonance", 0))
    cfg.preserve_shell_norm_clamp = bool(meta.get("preserve_shell_norm_clamp", True))
    return cfg, sd, meta


def build_fixed_eval_batches(tokenizer: AutoTokenizer, seq_len: int = 60) -> List[Tuple[jnp.ndarray, jnp.ndarray]]:
    """Builds fixed multi-domain (prompt_len=1, target_len=eff_len-1) evaluation batches without padding."""
    raw_pairs = [tokenizer(pair, add_special_tokens=True, truncation=True, max_length=seq_len)["input_ids"] for pair in FIXED_EVAL_BATCHES_TEXT]
    min_tok_len = min(len(seq) for pair in raw_pairs for seq in pair)
    eff_len = min(seq_len, min_tok_len)
    batches: List[Tuple[jnp.ndarray, jnp.ndarray]] = []
    for pair in raw_pairs:
        ids = jnp.asarray([seq[:eff_len] for seq in pair], dtype=jnp.int32)
        prompts = ids[:, :1]
        targets = ids[:, 1:]
        batches.append((prompts, targets))
    return batches


def run_audit(checkpoint_path: str, preset: str = "v5_small", seq_len: int = 96) -> Dict[str, Any]:
    tok_dir = os.path.join(WORKSPACE_ROOT, "data", "tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    cfg, sd, meta = reconstruct_checkpoint_config(checkpoint_path, preset=preset)
    K = cfg.num_shells
    D = cfg.surface_dim
    use_adapt = bool(getattr(cfg, "use_adaptive_thinking", False)) and ("core.halting_gate.weight" in sd)
    cycles = int(getattr(cfg, "max_thinking_cycles", getattr(cfg, "thinking_cycles", 4))) if use_adapt else int(getattr(cfg, "thinking_cycles", 4))
    step = int(meta.get("step", 0))
    ckpt_loss = meta.get("loss", float("nan"))
    ckpt_eval = meta.get("eval_loss", float("nan"))

    print("\n" + "=" * 92)
    print(f"CEREBRO-SPHEROID V5 SHELL AUDIT | Step {step:,} | {os.path.basename(checkpoint_path)}")
    print(
        f"Config: K={K}, D={D}, cycles={cycles}, centralized_readout={cfg.use_centralized_readout}, "
        f"laminar={cfg.use_laminar_transport}, rope={cfg.use_rope}, top_k_res={cfg.top_k_resonance}, "
        f"clamp={cfg.preserve_shell_norm_clamp}"
    )
    print(f"Checkpoint Metadata: train_loss={ckpt_loss} | eval_loss={ckpt_eval}")
    print("=" * 92)

    params, buffers, _, _ = load_jax_checkpoint(checkpoint_path, cfg, target_dtype=jnp.float32)
    eval_batches = build_fixed_eval_batches(tokenizer, seq_len=seq_len)

    # --------------------------------------------------------------------------
    # 1. GRADIENT & NS-5 UPDATE ANALYSIS (MULTI-BATCH AVERAGE)
    # --------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("1. PER-SHELL GRADIENT & NS-5 UPDATE ANALYSIS (Note: g used as single-step m proxy)")
    print("-" * 92)

    @jax.jit
    def batch_loss_and_grad(p, q_b, t_b):
        def _loss(pp):
            return training_rollout(
                pp, q_b, target_len=t_b.shape[1], buffers=buffers, config=cfg,
                targets=t_b, pad_id=pad_id, pure_teacher_forcing=True, repetition_penalty=1.0,
            )
        return jax.value_and_grad(_loss)(p)

    total_loss = 0.0
    acc_grads = None
    for q_b, t_b in eval_batches:
        b_loss, b_grad = batch_loss_and_grad(params, q_b, t_b)
        total_loss += float(b_loss)
        acc_grads = b_grad if acc_grads is None else jax.tree_util.tree_map(lambda a, b: a + b, acc_grads, b_grad)
    base_nll = total_loss / len(eval_batches)
    mean_grads = jax.tree_util.tree_map(lambda g: g / float(len(eval_batches)), acc_grads)

    grad_w_down = mean_grads["core.intra_swiglu.w_down"]  # [K, 2D, D]
    grad_w_gate = mean_grads["core.intra_swiglu.w_gate"]  # [K, D, 2D]
    w_down = params["core.intra_swiglu.w_down"]

    # NS-5 on w_down [K, 2D, D]
    slice_norms = jnp.sqrt(jnp.sum(jnp.square(grad_w_down.astype(jnp.float32)), axis=(-2, -1)) + 1e-7)
    max_sn = jnp.maximum(jnp.max(slice_norms), 1e-6)
    slice_scale = jnp.clip(slice_norms / (0.05 * max_sn + 1e-7), 0.0, 1.0)
    ns5_update = zeropower_via_newtonschulz5_jax(grad_w_down, steps=3).astype(jnp.float32)
    aspect_scale = math.sqrt(max(1.0, float(w_down.shape[-2]) / float(w_down.shape[-1])))

    g_d_0 = max(float(slice_norms[0]), 1e-12)
    print(f"Baseline Multi-Batch NLL: {base_nll:.4f} (PPL: {math.exp(min(base_nll, 20.0)):.2f})\n")
    print(f"{'Shell':<6} | {'||Grad w_down||':<15} | {'Rel R_k':<11} | {'NS5 SliceScale':<14} | {'||NS5 O_k||_F':<14} | {'RelUpd(unitLR)':<14} | {'||Grad w_gate||':<15}")
    print("-" * 102)
    grad_ratios = []
    slice_scales_np = []
    rel_updates = []
    for k in range(K):
        g_d = float(slice_norms[k])
        r_k = g_d / g_d_0
        sc_k = float(slice_scale[k])
        o_k = float(jnp.linalg.norm(ns5_update[k]))
        w_k = max(float(jnp.linalg.norm(w_down[k])), 1e-6)
        rel_u = aspect_scale * o_k / w_k
        g_g = float(jnp.linalg.norm(grad_w_gate[k]))
        grad_ratios.append(r_k)
        slice_scales_np.append(sc_k)
        rel_updates.append(rel_u)
        print(f"S{k:<5} | {g_d:<15.4e} | {r_k:<11.4e} | {sc_k:<14.4f} | {o_k:<14.4e} | {rel_u:<14.4e} | {g_g:<15.4e}")

    # --------------------------------------------------------------------------
    # 2. MULTI-CYCLE JACOBIAN SENSITIVITY (FINITE PERTURBATION + AUTODIFF JVP)
    # --------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("2. MULTI-CYCLE JACOBIAN SENSITIVITY (Full Deliberation + Step-0 Emit)")
    print("-" * 92)

    q0, _ = eval_batches[0]
    B_jac = q0.shape[0]
    s_flux, s_kv = encode_sensory(params, q0, config=cfg, pos_offset=0)
    p_flux = jnp.mean(s_flux, axis=1)
    r_prof = (jnp.arange(1, K + 1, dtype=jnp.float32) / float(K))[None, :, None]
    init_state = jnp.broadcast_to(p_flux[:, None, :], (B_jac, K, D)) * r_prof
    init_plan = jnp.zeros((B_jac, D), dtype=jnp.float32)

    @jax.jit
    def forward_from_init_state(s0_in):
        final_s, _ = deliberate_cycles_jax(params, s0_in, buffers, config=cfg, is_training=False, sensory_kv=s_kv)
        # Extract S0, S15, shell_pool, and logits at emit step 0
        logits, _, _, _ = emit_step(
            params, final_s, s_kv, init_plan, None, 0, buffers, config=cfg, query_position=q0.shape[1]
        )
        shell_weights = jax.nn.softmax(params["motor.shell_score"].astype(jnp.float32), axis=0)[None, :, None]
        shell_proj = jnp.matmul(final_s, params["motor.shell_proj.weight"].T)
        shell_pool = jnp.sum(shell_weights * shell_proj, axis=1) * (params["motor.shell_scale"] * math.sqrt(float(K)))
        return final_s[:, 0, :], final_s[:, K - 1, :], shell_pool, logits

    base_s0, base_s15, base_pool, base_logits = forward_from_init_state(init_state)

    eps = 1e-2
    jac_table = []
    outer_lbl = f"dS{K-1}/ds_k"
    print(f"{'Shell':<6} | {'dS0/ds_k':<12} | {outer_lbl:<12} | {'dPool/ds_k':<12} | {'dLogits/ds_k':<12}")
    print("-" * 64)
    for k in range(K):
        pert_np = np.zeros((B_jac, K, D), dtype=np.float32)
        pert_np[:, k, :] = 1.0 / math.sqrt(float(D))
        v_dir = jnp.asarray(pert_np)
        v_norm = float(jnp.linalg.norm(v_dir))

        p_s0, p_s15, p_pool, p_logits = forward_from_init_state(init_state + eps * v_dir)
        d_s0 = float(jnp.linalg.norm(p_s0 - base_s0)) / (eps * v_norm)
        d_s15 = float(jnp.linalg.norm(p_s15 - base_s15)) / (eps * v_norm)
        d_pool = float(jnp.linalg.norm(p_pool - base_pool)) / (eps * v_norm)
        d_log = float(jnp.linalg.norm(p_logits - base_logits)) / (eps * v_norm)
        jac_table.append((d_s0, d_s15, d_pool, d_log))
        print(f"S{k:<5} | {d_s0:<12.4f} | {d_s15:<12.4f} | {d_pool:<12.4f} | {d_log:<12.4f}")

    # Autodiff JVP validation on S0, mid, and outer shell
    print("\nAutodiff JVP Validation (Exact ||J * v_k||_2 vs Finite-Diff):")
    for k in sorted(set([0, min(7, K - 1), K - 1])):
        pert_np = np.zeros((B_jac, K, D), dtype=np.float32)
        pert_np[:, k, :] = 1.0 / math.sqrt(float(D))
        v_dir = jnp.asarray(pert_np)
        v_norm = float(jnp.linalg.norm(v_dir))
        _, tangents = jax.jvp(forward_from_init_state, (init_state,), (v_dir,))
        j_s0 = float(jnp.linalg.norm(tangents[0])) / v_norm
        j_s15 = float(jnp.linalg.norm(tangents[1])) / v_norm
        j_log = float(jnp.linalg.norm(tangents[3])) / v_norm
        fd_s0, fd_s15, _, fd_log = jac_table[k]
        print(f"  S{k:<2}: dS0 JVP={j_s0:.4f} (FD={fd_s0:.4f}) | dS{K-1} JVP={j_s15:.4f} (FD={fd_s15:.4f}) | dLogits JVP={j_log:.4f} (FD={fd_log:.4f})")

    # --------------------------------------------------------------------------
    # 3. FULL K-SHELL ZERO-ABLATION & KxK SIMILARITY
    # --------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print(f"3. FULL {K}-SHELL ZERO-ABLATION (Multi-Batch Baseline NLL = {base_nll:.4f})")
    print("-" * 92)

    @jax.jit
    def eval_masked_rollout(p_override, state_mask, q_b, t_b):
        # Replicate teacher-forced training_rollout with optional state_mask [1, K, 1]
        B_loc, L_p = q_b.shape
        T_loc = t_b.shape[1]
        s_fl, (p_k, p_v) = encode_sensory(p_override, q_b, config=cfg, pos_offset=0, is_causal=True)
        pr_fl = jnp.mean(s_fl, axis=1)
        r_pr = (jnp.arange(1, K + 1, dtype=jnp.float32) / float(K))[None, :, None]
        st = jnp.broadcast_to(pr_fl[:, None, :], (B_loc, K, D)) * r_pr
        if state_mask is not None:
            st = st * state_mask

        st, _ = deliberate_cycles_jax(p_override, st, buffers, config=cfg, is_training=False, sensory_kv=(p_k, p_v))
        if state_mask is not None:
            st = st * state_mask

        bos_pad = jnp.full((B_loc, 1), -100, dtype=t_b.dtype)
        prev_toks = jnp.concatenate([bos_pad, t_b[:, :T_loc - 1]], axis=1)
        safe_feed = jnp.maximum(prev_toks, 0)
        valid_feed = (prev_toks >= 0)[:, :, None].astype(jnp.float32)
        tf_fl, (tf_k, tf_v) = encode_sensory(p_override, safe_feed, config=cfg, pos_offset=L_p, is_causal=True)
        tf_fl = tf_fl * valid_feed
        all_k = jnp.concatenate([p_k, tf_k], axis=2)
        all_v = jnp.concatenate([p_v, tf_v], axis=2)
        p_val = (q_b != pad_id)[:, None, None, :]
        t_val = (prev_toks >= 0)[:, None, None, :]
        all_val = jnp.concatenate([p_val, t_val], axis=-1)
        pos = jnp.arange(all_k.shape[2])

        def _step(carry, s_idx):
            c_s, c_tr, c_pl = carry
            if state_mask is not None:
                c_s = c_s * state_mask
            s_mask = all_val & (pos <= (L_p + s_idx))[None, None, None, :]
            logits, n_s, n_tr, n_pl = emit_step(
                p_override, c_s, (all_k, all_v), c_pl, c_tr, s_idx, buffers,
                config=cfg, auditory_feedback=tf_fl[:, s_idx, :], attn_mask=s_mask,
                query_position=L_p + s_idx,
            )
            if state_mask is not None:
                n_s = n_s * state_mask
            tgt = t_b[:, s_idx]
            logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
            nll = -jnp.take_along_axis(logp, tgt[:, None], axis=-1).squeeze(-1)
            return (n_s, n_tr, n_pl), jnp.mean(nll)

        _, nlls = jax.lax.scan(_step, (st, None, jnp.zeros((B_loc, D), dtype=jnp.float32)), jnp.arange(T_loc))
        return jnp.mean(nlls)

    @jax.jit
    def eval_tf_rollout(p_override, q_b, t_b):
        return training_rollout(
            p_override, q_b, target_len=t_b.shape[1], buffers=buffers, config=cfg,
            targets=t_b, pad_id=pad_id, pure_teacher_forcing=True, repetition_penalty=1.0,
        )

    def eval_multi_batch(p_override, state_mask=None) -> float:
        if state_mask is None:
            return float(np.mean([float(eval_tf_rollout(p_override, q_b, t_b)) for q_b, t_b in eval_batches]))
        return float(np.mean([float(eval_masked_rollout(p_override, state_mask, q_b, t_b)) for q_b, t_b in eval_batches]))

    matched_base = eval_multi_batch(params, None)
    masked_base = float(np.mean([float(eval_masked_rollout(params, jnp.ones((1, K, 1), dtype=jnp.float32), q_b, t_b)) for q_b, t_b in eval_batches]))
    print(f"Matched Rollout Baseline NLL: {matched_base:.4f} (Sequential emit_step baseline: {masked_base:.4f})\n")
    print(f"{'Zero-Ablated Target':<26} | {'Ablated NLL':<12} | {'Delta NLL':<12}")
    print("-" * 56)
    shell_ablation_deltas = []
    for k in range(K):
        m_np = np.ones((1, K, 1), dtype=np.float32)
        m_np[:, k, :] = 0.0
        l_ab = eval_multi_batch(params, jnp.asarray(m_np))
        d_l = l_ab - masked_base
        shell_ablation_deltas.append(d_l)
        print(f"Shell {k:<20} | {l_ab:<12.4f} | {d_l:<+12.4f}")

    # Core-Only (ablate 1..K-1) & Outer-Only (ablate 0)
    m_core = np.ones((1, K, 1), dtype=np.float32)
    m_core[:, 1:, :] = 0.0
    l_core = eval_multi_batch(params, jnp.asarray(m_core))
    print(f"{'Core-Only (Ablate S1..K-1)':<26} | {l_core:<12.4f} | {l_core - masked_base:<+12.4f}")

    # 16x16 Cross-Shell Cosine Similarity at Final Deliberation Cycle
    delib_final, _ = deliberate_cycles_jax(params, init_state, buffers, config=cfg, is_training=False, sensory_kv=s_kv)
    normed_s = delib_final / (jnp.linalg.norm(delib_final, axis=-1, keepdims=True) + 1e-6)
    sim_mat = np.array(jnp.mean(jnp.einsum("bmd,bnd->bmn", normed_s, normed_s), axis=0))
    off_diag = sim_mat[np.triu_indices(K, k=1)]
    adj_sim = [float(sim_mat[k, k + 1]) for k in range(K - 1)]
    print(f"\n{K}x{K} Cross-Shell Cosine Similarity Summary:")
    print(f"  Mean off-diagonal sim: {float(np.mean(off_diag)):.4f} | Min: {float(np.min(off_diag)):.4f} | Max: {float(np.max(off_diag)):.4f}")
    print(f"  Adjacent-shell sim (k, k+1): " + ", ".join([f"{k}-{k+1}:{v:.2f}" for k, v in enumerate(adj_sim)]))

    # --------------------------------------------------------------------------
    # 4. FULL INTRA-SHELL SWIGLU ABLATION (PRESERVING RESIDUAL + TRANSPORT)
    # --------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("4. FULL INTRA-SHELL SWIGLU ABLATION (Zeroing nonlinear SwiGLU residual per shell)")
    print("-" * 92)
    print(f"{'SwiGLU-Bypassed Shell':<26} | {'Ablated NLL':<12} | {'Delta NLL':<12}")
    print("-" * 56)
    swiglu_deltas = []
    orig_gains = params["core.shell_gains"]
    for k in range(K):
        p_mod = dict(params)
        p_mod["core.shell_gains"] = orig_gains.at[k].set(0.0)
        l_sw = eval_multi_batch(p_mod, None)
        d_sw = l_sw - matched_base
        swiglu_deltas.append(d_sw)
        print(f"SwiGLU Shell {k:<13} | {l_sw:<12.4f} | {d_sw:<+12.4f}")

    # --------------------------------------------------------------------------
    # 5. READOUT-PATH DECOMPOSITION
    # --------------------------------------------------------------------------
    print("\n" + "-" * 92)
    print("5. READOUT-PATH DECOMPOSITION (motor.input_gate & counterfactual stream ablations)")
    print("-" * 92)
    ig_vals = np.array(params["motor.input_gate"], dtype=np.float32)
    sc_weights = np.array(jax.nn.softmax(params["motor.shell_score"].astype(jnp.float32), axis=0))
    stream_names = [f"S{K-1} motor_surface", "S0 eff_core", "Resonance", "Shell Pool", "Plan"]
    print("Learned motor.input_gate: " + ", ".join([f"{n}={v:.4f}" for n, v in zip(stream_names, ig_vals)]))
    print("Softmax(motor.shell_score): " + ", ".join([f"S{k}:{sc_weights[k]:.3f}" for k in range(K)]))

    print(f"\n{'Ablated Readout Stream':<26} | {'Gate Val':<10} | {'Ablated NLL':<12} | {'Delta NLL':<12}")
    print("-" * 68)
    readout_deltas = {}
    for idx, name in enumerate(stream_names):
        p_mod = dict(params)
        p_mod["motor.input_gate"] = params["motor.input_gate"].at[idx].set(0.0)
        l_ro = eval_multi_batch(p_mod, None)
        d_ro = l_ro - matched_base
        readout_deltas[name] = d_ro
        print(f"{name:<26} | {ig_vals[idx]:<10.4f} | {l_ro:<12.4f} | {d_ro:<+12.4f}")

    return {
        "path": checkpoint_path,
        "step": step,
        "centralized": cfg.use_centralized_readout,
        "laminar": cfg.use_laminar_transport,
        "base_nll": matched_base,
        "grad_ratios": grad_ratios,
        "slice_scales": slice_scales_np,
        "rel_updates": rel_updates,
        "jac_dS0": [x[0] for x in jac_table],
        "jac_dLogits": [x[3] for x in jac_table],
        "shell_ablation_deltas": shell_ablation_deltas,
        "swiglu_deltas": swiglu_deltas,
        "readout_deltas": readout_deltas,
        "mean_offdiag_sim": float(np.mean(off_diag)),
    }


def main():
    parser = argparse.ArgumentParser(description="Audit CerebroSpheroid V5 Dynamic Shell Utilization")
    parser.add_argument("--checkpoint", type=str, default=None, help="Single checkpoint path")
    parser.add_argument("--checkpoints", nargs="+", default=None, help="Multiple checkpoints (sorted chronologically by step)")
    parser.add_argument("--preset", type=str, default="v5_small", help="Model preset")
    parser.add_argument("--seq_len", type=int, default=60, help="Evaluation sequence length (capped to min unpadded sequence length)")
    args = parser.parse_args()

    paths = args.checkpoints if args.checkpoints else [args.checkpoint or "checkpoints/v5_small_bioflo_latest.safetensors"]

    # Sort chronologically by actual step from metadata
    indexed = []
    for p in paths:
        ck = load_raw_checkpoint_dict(p)
        indexed.append((int(ck.get("step", 0)), p))
    indexed.sort(key=lambda x: x[0])

    results = []
    for _, p in indexed:
        results.append(run_audit(p, preset=args.preset, seq_len=args.seq_len))

    if len(results) > 1:
        k_ref = len(results[0]["shell_ablation_deltas"])
        mid_lo = max(1, k_ref // 3)
        mid_hi = max(mid_lo + 1, k_ref - 2)
        mid_lbl = f"S{mid_lo}-{mid_hi - 1}"
        out_lbl = f"S{k_ref - 1} dNLL"
        print("\n" + "=" * 92)
        print("CHRONOLOGICAL CHECKPOINT COMPARISON SUMMARY")
        print("=" * 92)
        print(f"{'Step':<8} | {'Cent':<5} | {'Lam':<5} | {'BaseNLL':<8} | {'SimOff':<7} | {mid_lbl + ' MaxR':<10} | {mid_lbl + ' MaxdNLL':<13} | {'S0 dNLL':<9} | {out_lbl:<9}")
        print("-" * 92)
        for r in results:
            max_r_mid = max(r["grad_ratios"][mid_lo:mid_hi])
            max_dnll_mid = max(r["shell_ablation_deltas"][mid_lo:mid_hi])
            print(
                f"{r['step']:<8,} | {str(r['centralized']):<5} | {str(r['laminar']):<5} | "
                f"{r['base_nll']:<8.4f} | {r['mean_offdiag_sim']:<7.4f} | {max_r_mid:<10.2e} | "
                f"{max_dnll_mid:<+13.4f} | {r['shell_ablation_deltas'][0]:<+9.4f} | {r['shell_ablation_deltas'][-1]:<+9.4f}"
            )


if __name__ == "__main__":
    main()
