#!/usr/bin/env python3
"""
💬 CerebroSpheroid V5: Interactive Local Conversational Terminal (JAX-Native)
==============================================================================
Interactive CLI chat interface for CerebroSpheroid V5.
Features:
- Pure native JAX inference (TPU / GPU / CPU) with $O(1)$ pre-rotated KV cache
- Direct loading of `.safetensors`, compressed `.safetensors.zip`, and legacy `.pt`
- Full support for biological stimulus-action delimiters: <stim> ... </stim> <act> ... </act>
- Configurable subconscious deliberation cycles (1 -> 8 thinking passes per token)
- Multi-device Tensor Parallel inference (`--mp-size`)
- Generation speed (tokens/sec) and latency diagnostics

Usage:
  python3 scripts/chat_cerebro_v5.py
  python3 scripts/chat_cerebro_v5.py --checkpoint checkpoints/v5_micro_latest.safetensors
  python3 scripts/chat_cerebro_v5.py --cycles 4 --temp 0.6 --mp-size 2
"""

import argparse
import os
import readline  # For smooth arrow-key navigation in terminal
import sys
import time
from typing import Any, Dict, List, Optional

import jax

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.corpus import build_tokenizer
from src.jax.checkpoint import discover_latest_checkpoint
from src.jax.eval_runtime import JAXCerebroEngine


def load_chat_engine(
    checkpoint_path: str,
    device: Optional[Any] = None,
    dtype: str = "auto",
    mp_size: int = 1,
):
    """Loads CerebroSpheroid checkpoint into pure-JAX JAXCerebroEngine."""
    del device  # Retained for backward signature compatibility; JAX automatically targets TPU/GPU/CPU
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    print(f"\n🧠 Loading CerebroSpheroid V5 (JAX) from: {os.path.basename(checkpoint_path)}...")
    engine = JAXCerebroEngine.from_checkpoint(
        checkpoint_path,
        default_preset="v5_small",
        dtype=dtype,
        mp_size=mp_size,
    )
    cfg = engine.config
    meta = engine.meta or {}
    step = meta.get("step", meta.get("global_step", "unknown"))
    loss = float(meta.get("loss", meta.get("sft_val_loss", meta.get("eval_loss", 0.0))) or 0.0)
    eval_loss = float(meta.get("eval_loss", meta.get("sft_val_loss", 0.0)) or 0.0)

    return engine, cfg, step, loss, eval_loss


class CerebroChatSession:
    """Manages multi-turn conversation and pure-JAX token generation."""

    def __init__(
        self,
        model: JAXCerebroEngine,
        tokenizer: Any,
        device: Optional[Any] = None,
        thinking_cycles: int = 4,
        temperature: float = 0.6,
        top_p: float = 0.9,
        repetition_penalty: float = 1.25,
        max_new_tokens: int = 256,
        show_thinking: bool = True,
        raw_prompt: bool = False,
        best_of_n: int = 1,
        use_speculative: bool = True,
        draft_k: int = 3,
        draft_engine: Optional[JAXCerebroEngine] = None,
        early_exit: bool = True,
        consensus_k: Optional[int] = None,
        skeleton_mode: bool = False,
        skeleton_variants: int = 1,
    ):
        self.engine = model
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or jax.default_backend()
        self.thinking_cycles = thinking_cycles
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.max_new_tokens = max_new_tokens
        self.show_thinking = show_thinking
        self.raw_prompt = raw_prompt
        self.tri_head_mode = False
        self.best_of_n = max(1, int(best_of_n))
        self.use_speculative = bool(use_speculative)
        self.draft_k = max(1, int(draft_k))
        self.draft_engine = draft_engine
        self.early_exit = bool(early_exit)
        self.consensus_k = consensus_k
        self.skeleton_mode = bool(skeleton_mode)
        self.skeleton_variants = max(1, int(skeleton_variants))
        self.history: List[Dict[str, str]] = []

    def reset(self):
        self.history.clear()

    def generate_tri_reply(self, user_text: str):
        """Generates all three cognitive tiers simultaneously in parallel using pure JAX Tri-Head."""
        t0 = time.time()
        res = self.engine.generate_tri_stream(
            prompt=user_text,
            tokenizer=self.tokenizer,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            repetition_penalty=self.repetition_penalty,
        )
        elapsed = time.time() - t0
        all_text = res.get("thinking", "") + res.get("action", "") + res.get("answer", "")
        tok_count = max(1, len(self.tokenizer.encode(all_text, add_special_tokens=False)))
        speed = tok_count / max(elapsed, 1e-4)

        self.history.append({"user": user_text, "bot": res.get("answer", "")})
        parsed = {
            "thinking": res.get("thinking", ""),
            "tool_calls": [res["action"]] if res.get("action") else [],
            "answer": res.get("answer", ""),
            "temporal_decisions": res.get("temporal_decisions", {}),
            "raw": f"<think>\n{res.get('thinking', '')}\n</think>\n<act>\n{res.get('action', '')}\n</act>\n{res.get('answer', '')}",
        }

        if res.get("action"):
            from src.tools.tool_dispatcher import execute_action
            act = res["action"]
            obs = execute_action(act)
            if obs and not obs.startswith("[Tool Error"):
                parsed["tool_results"] = [obs]
                if not res.get("answer") or len(res.get("answer", "").strip()) < 3:
                    afferent_prompt = (
                        f"{user_text}\n"
                        f"<think>\n{res.get('thinking', '')}\n</think>\n"
                        f"<act>\n{act}\n</act>\n"
                        f"Observation: {obs}\n"
                    )
                    grounded = self.engine.generate_text(
                        prompt=afferent_prompt,
                        tokenizer=self.tokenizer,
                        max_new_tokens=self.max_new_tokens,
                        temperature=self.temperature,
                        return_parsed=True,
                    )
                    grounded_ans = grounded.get("answer") or grounded.get("raw") or ""
                    if grounded_ans:
                        parsed["answer"] = grounded_ans
        return parsed, elapsed, speed, tok_count

    def generate_reply(self, user_text: str):
        """Processes user input, runs subconscious deliberation in JAX, and emits parsed response."""
        t0 = time.time()
        formatted_prompt = user_text if self.raw_prompt else f"<|im_start|>user\n{user_text.strip()}<|im_end|>\n<|im_start|>assistant\n"
        inference_meta: Dict[str, Any] = {}

        use_fast_spec_or_bon = (
            self.best_of_n > 1
            or (self.use_speculative and (self.draft_engine is not None or self.engine.has_mtp_heads()))
        )

        if self.skeleton_mode:
            sot_res = self.engine.generate_skeleton(
                prompt=user_text,
                tokenizer=self.tokenizer,
                max_outline_tokens=min(96, max(48, self.max_new_tokens // 2)),
                max_section_tokens=min(160, max(64, self.max_new_tokens)),
                variants_per_section=self.skeleton_variants,
                temperature=self.temperature,
                repetition_penalty=self.repetition_penalty,
                use_speculative=self.use_speculative,
                draft_engine=self.draft_engine,
                thinking_cycles=self.thinking_cycles,
            )
            stitched = sot_res.get("text", "")
            parsed = {
                "thinking": "",
                "tool_calls": [],
                "answer": stitched,
                "raw": stitched,
            }
            inference_meta = {
                "mode": "skeleton_of_thought" if sot_res.get("used_skeleton") else "skeleton_fallback",
                "sections": len(sot_res.get("sections") or []),
                "speculative_mode": sot_res.get("speculative_mode", "none"),
            }
        elif use_fast_spec_or_bon:
            eff_consensus = self.consensus_k
            if eff_consensus is None and self.early_exit and self.best_of_n >= 3:
                eff_consensus = max(2, (self.best_of_n // 2) + 1)
            bon_res = self.engine.generate_best_of_n(
                prompt=formatted_prompt,
                tokenizer=self.tokenizer,
                max_new_tokens=self.max_new_tokens,
                n_samples=self.best_of_n,
                temperature=self.temperature,
                repetition_penalty=self.repetition_penalty,
                use_speculative=self.use_speculative,
                draft_k=self.draft_k,
                draft_engine=self.draft_engine,
                early_exit=self.early_exit,
                consensus_k=eff_consensus,
                thinking_cycles=self.thinking_cycles,
                raw_prompt=True,
                return_parsed=True,
            )
            parsed = bon_res.get("parsed") or {"thinking": "", "tool_calls": [], "answer": bon_res.get("winner_text", ""), "raw": bon_res.get("winner_text", "")}
            inference_meta = {
                "mode": "best_of_n_speculative",
                "n_samples": self.best_of_n,
                "winner_index": bon_res.get("winner_index", 0),
                "speculative_mode": bon_res.get("speculative_mode", "none"),
                "acceptance_rate": bon_res.get("acceptance_rate", 0.0),
                "early_exited": bon_res.get("early_exited", False),
                "early_exit_reason": bon_res.get("early_exit_reason"),
            }
        else:
            parsed = self.engine.generate_text(
                prompt=formatted_prompt,
                tokenizer=self.tokenizer,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                repetition_penalty=self.repetition_penalty,
                thinking_cycles=self.thinking_cycles,
                strict_act=False,
                return_parsed=True,
                raw_prompt=True,
            )

        if inference_meta:
            parsed["inference_meta"] = inference_meta

        raw_ans_check = (parsed.get("answer") or parsed.get("raw") or "").strip()
        if not parsed.get("tool_calls") and raw_ans_check.lower().startswith(("sysmon:", "sysinfo:", "system_info:")):
            parsed["tool_calls"] = [raw_ans_check.splitlines()[0].strip()]
            parsed["answer"] = ""

        if parsed.get("tool_calls"):
            from src.tools.tool_dispatcher import execute_action
            tool_results = []
            for act in parsed["tool_calls"]:
                tool_res = execute_action(act)
                if tool_res and not tool_res.startswith("[Tool Error"):
                    tool_results.append(tool_res)

            if tool_results:
                parsed["tool_results"] = tool_results
                if str(parsed["tool_calls"][0]).lower().startswith(("sysmon:", "sysinfo:", "system_info:")):
                    parsed["answer"] = tool_results[0]
                elif not parsed.get("answer") or len(parsed.get("answer", "").strip()) < 3:
                    afferent_prompt = (
                        f"{user_text}\n"
                        f"<think>\n{parsed.get('thinking', '')}\n</think>\n"
                        f"<act>\n{parsed['tool_calls'][0]}\n</act>\n"
                        f"Observation: {tool_results[0]}\n"
                    )
                    grounded = self.engine.generate_text(
                        prompt=afferent_prompt,
                        tokenizer=self.tokenizer,
                        max_new_tokens=self.max_new_tokens,
                        temperature=self.temperature,
                        top_p=self.top_p,
                        repetition_penalty=self.repetition_penalty,
                        thinking_cycles=1,
                        strict_act=False,
                        return_parsed=True,
                    )
                    grounded_ans = grounded.get("answer") or grounded.get("raw") or ""
                    if grounded_ans:
                        parsed["answer"] = grounded_ans

        elapsed = time.time() - t0
        raw_text = parsed.get("raw", "")
        tok_count = max(1, len(self.tokenizer.encode(raw_text, add_special_tokens=False)))
        speed = tok_count / max(elapsed, 1e-4)

        answer = parsed.get("answer") or raw_text
        self.history.append({"user": user_text, "bot": answer})

        return parsed, elapsed, speed, tok_count


def _format_inference_meta(meta: Dict[str, Any]) -> str:
    if not meta:
        return ""
    parts: List[str] = []
    mode = meta.get("mode")
    if mode == "skeleton_of_thought":
        parts.append(f"SoT({meta.get('sections', 0)} sections)")
    elif mode == "best_of_n_speculative":
        parts.append(f"Best-of-{meta.get('n_samples', 1)} (#{int(meta.get('winner_index', 0)) + 1})")
    spec_mode = meta.get("speculative_mode")
    if spec_mode and spec_mode != "none":
        parts.append(f"Spec:{spec_mode} ({float(meta.get('acceptance_rate', 0.0)) * 100:.0f}% acc)")
    if meta.get("early_exited"):
        parts.append(f"EarlyExit:{meta.get('early_exit_reason') or 'yes'}")
    return " | ".join(parts)


def interactive_chat_loop(
    checkpoint_path: str,
    thinking_cycles: int = 4,
    temperature: float = 0.6,
    raw_prompt: bool = False,
    dtype: str = "auto",
    mp_size: int = 1,
    best_of_n: int = 1,
    use_speculative: bool = True,
    draft_k: int = 3,
    draft_checkpoint: Optional[str] = None,
    early_exit: bool = True,
    consensus_k: Optional[int] = None,
    skeleton_mode: bool = False,
    skeleton_variants: int = 1,
):
    tok_dir = os.path.join(REPO_ROOT, "data", "tokenizer")
    tokenizer = build_tokenizer(tok_dir if os.path.exists(tok_dir) else "llama")

    engine, cfg, step, loss, eval_loss = load_chat_engine(checkpoint_path, dtype=dtype, mp_size=mp_size)
    draft_engine = None
    if draft_checkpoint:
        draft_engine, _, _, _, _ = load_chat_engine(draft_checkpoint, dtype=dtype, mp_size=1)
    session = CerebroChatSession(
        model=engine,
        tokenizer=tokenizer,
        thinking_cycles=thinking_cycles,
        temperature=temperature,
        raw_prompt=raw_prompt,
        best_of_n=best_of_n,
        use_speculative=use_speculative,
        draft_k=draft_k,
        draft_engine=draft_engine,
        early_exit=early_exit,
        consensus_k=consensus_k,
        skeleton_mode=skeleton_mode,
        skeleton_variants=skeleton_variants,
    )

    devs = jax.devices()
    dev_desc = f"{jax.default_backend().upper()} x{len(devs)} ({devs[0].device_kind})" if devs else jax.default_backend().upper()
    spec_label = (
        f"External Draft ({os.path.basename(draft_checkpoint)}, K={draft_k})"
        if draft_checkpoint
        else (f"Native MTP Heads ({int(getattr(cfg, 'num_mtp_heads', 1)) - 1} heads)" if engine.has_mtp_heads() else "Ready (enable MTP in SFT or pass --draft-checkpoint)")
    )

    print("\n" + "=" * 80)
    print("🧠 CEREBROSPHEROID V5: INTERACTIVE LOCAL CHAT TERMINAL (PURE JAX)")
    print("=" * 80)
    print(f"  • Model Checkpoint   : {os.path.basename(checkpoint_path)}")
    step_str = f"{step:,}" if isinstance(step, (int, float)) else str(step)
    print(f"  • Training Milestone : Step {step_str} | Loss: {loss:.4f} | Eval Loss: {eval_loss:.4f}")
    print(f"  • Spheroid Manifold  : {cfg.num_shells} concentric shells | Surface: {cfg.surface_dim}D | Radial: {cfg.radial_dim}D")
    print(f"  • Subconscious Passes: {session.thinking_cycles} cycles/token (Deliberation Engine)")
    print(f"  • Fast Inference     : Best-of-{session.best_of_n} | Spec: {spec_label} | EarlyExit: {session.early_exit} | SoT: {session.skeleton_mode}")
    print(f"  • JAX Device Mesh    : {dev_desc} (mp_size={mp_size})")
    print("-" * 80)
    print("Commands:")
    print("  /think [on|off]: Toggle deliberation scratchpad (<think>) display")
    print("  /tri [on|off]  : Toggle simultaneous 3-Head parallel generation")
    print("  /bestof <N>    : Set shared-prefix Best-of-N candidate streams (1-16)")
    print("  /spec [on|off] : Toggle speculative decoding (MTP heads / draft model)")
    print("  /sot [on|off]  : Toggle Skeleton-of-Thought parallel section expansion")
    print("  /cycles <1-8>  : Adjust subconscious thinking passes")
    print("  /temp <0.1-1.0>: Adjust sampling temperature")
    print("  /tokens <len>  : Adjust maximum output tokens")
    print("  /reset         : Clear conversational memory")
    print("  /exit or exit  : Quit chat session")
    print("=" * 80 + "\n")

    while True:
        try:
            user_input = input("\n👤 You > ").strip()
            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "/exit", "/quit"):
                print("👋 Ending session. Exiting CerebroSpheroid V5...")
                break

            if user_input.startswith("/think"):
                parts = user_input.split()
                if len(parts) > 1:
                    arg = parts[1].lower()
                    if arg.isdigit():
                        session.thinking_cycles = max(1, min(16, int(arg)))
                        session.show_thinking = True
                        print(f"⚙️ Deliberation scratchpad visibility: ENABLED | Thinking passes set to: {session.thinking_cycles} cycles/token")
                    elif arg in ("on", "true", "1", "show"):
                        session.show_thinking = True
                        print("⚙️ Deliberation scratchpad visibility: ENABLED (Visible)")
                    elif arg in ("off", "false", "0", "hide"):
                        session.show_thinking = False
                        print("⚙️ Deliberation scratchpad visibility: HIDDEN (Private scratchpad)")
                else:
                    session.show_thinking = not session.show_thinking
                    status_str = "ENABLED (Visible)" if session.show_thinking else "HIDDEN (Private scratchpad)"
                    print(f"⚙️ Deliberation scratchpad visibility: {status_str}")
                continue

            if user_input.startswith("/tri"):
                parts = user_input.split()
                if len(parts) > 1 and parts[1].lower() in ("off", "false", "0"):
                    session.tri_head_mode = False
                    print("⚙️ Simultaneous 3-Head Parallel Generation: DISABLED (Sequential Single-Stream)")
                else:
                    session.tri_head_mode = True
                    print("⚙️ Simultaneous 3-Head Parallel Generation: ENABLED (Simultaneous Thinking, Action & Talking)")
                continue

            if user_input.startswith("/bestof"):
                parts = user_input.split()
                if len(parts) > 1 and parts[1].isdigit():
                    session.best_of_n = max(1, min(16, int(parts[1])))
                    print(f"⚙️ Shared-Prefix Best-of-N set to: {session.best_of_n} parallel stream(s)")
                else:
                    print(f"⚙️ Shared-Prefix Best-of-N is currently: {session.best_of_n}")
                continue

            if user_input.startswith("/spec"):
                parts = user_input.split()
                if len(parts) > 1 and parts[1].lower() in ("off", "false", "0"):
                    session.use_speculative = False
                    print("⚙️ Speculative Decoding: DISABLED")
                elif len(parts) > 1 and parts[1].lower() in ("on", "true", "1"):
                    session.use_speculative = True
                    print("⚙️ Speculative Decoding: ENABLED")
                else:
                    session.use_speculative = not session.use_speculative
                    print(f"⚙️ Speculative Decoding: {'ENABLED' if session.use_speculative else 'DISABLED'}")
                continue

            if user_input.startswith("/sot"):
                parts = user_input.split()
                if len(parts) > 1 and parts[1].lower() in ("off", "false", "0"):
                    session.skeleton_mode = False
                    print("⚙️ Skeleton-of-Thought Parallel Expansion: DISABLED")
                elif len(parts) > 1 and parts[1].lower() in ("on", "true", "1"):
                    session.skeleton_mode = True
                    print("⚙️ Skeleton-of-Thought Parallel Expansion: ENABLED")
                else:
                    session.skeleton_mode = not session.skeleton_mode
                    print(f"⚙️ Skeleton-of-Thought Parallel Expansion: {'ENABLED' if session.skeleton_mode else 'DISABLED'}")
                continue

            if user_input.startswith("/cycles"):
                parts = user_input.split()
                if len(parts) > 1 and parts[1].isdigit():
                    session.thinking_cycles = max(1, min(8, int(parts[1])))
                    print(f"⚙️ Subconscious thinking cycles set to: {session.thinking_cycles}")
                continue

            if user_input.startswith("/temp"):
                parts = user_input.split()
                if len(parts) > 1:
                    try:
                        session.temperature = float(parts[1])
                        print(f"⚙️ Temperature set to: {session.temperature:.2f}")
                    except ValueError:
                        pass
                continue

            if user_input.startswith("/tokens"):
                parts = user_input.split()
                if len(parts) > 1 and parts[1].isdigit():
                    session.max_new_tokens = int(parts[1])
                    print(f"⚙️ Max new tokens set to: {session.max_new_tokens}")
                continue

            if user_input == "/reset":
                session.reset()
                print("🧹 Conversational memory reset.")
                continue

            if getattr(session, "tri_head_mode", False):
                parsed, elapsed_sec, tok_speed, num_toks = session.generate_tri_reply(user_input)
            else:
                parsed, elapsed_sec, tok_speed, num_toks = session.generate_reply(user_input)

            if session.show_thinking and parsed.get("thinking"):
                print(f"\n┌─ 💭 Deliberation Scratchpad (<think>) {'─' * 39}")
                for line in parsed["thinking"].splitlines():
                    print(f"│  {line}")
                print(f"└{'─' * 79}")

            act_category = "Action"
            if parsed.get("tool_calls"):
                for act_idx, act in enumerate(parsed["tool_calls"]):
                    act_lower = act.lower().strip()
                    if any(act_lower.startswith(p) for p in ("calculator:", "calc:", "math:")):
                        title = "Calculator Action (<act>)"
                        act_category = "Calculator"
                    elif act_lower.startswith("sql:") or any(act_lower.startswith(p) for p in ("select ", "insert ", "update ", "delete ")):
                        title = "SQL Query (<act>)"
                        act_category = "SQL"
                    elif any(act_lower.startswith(p) for p in ("tool:", "call:", "function:")) or (act.strip().startswith("{") and "tool" in act.lower()):
                        title = "Tool Invocation (<act>)"
                        act_category = "Tool Call"
                    elif any(act_lower.startswith(p) for p in ("mermaid:", "graph ", "flowchart ", "sequencediagram", "plot:")):
                        title = "Diagram & Visual Plot (<act>)"
                        act_category = "Diagram/Plot"
                    elif act_lower.startswith("regex:") or "re.search" in act_lower or "re.findall" in act_lower:
                        title = "Regular Expression (<act>)"
                        act_category = "Regex"
                    elif any(act_lower.startswith(p) for p in ("test:", "assert ")):
                        title = "Unit Test Assertion (<act>)"
                        act_category = "Unit Test"
                    elif any(act_lower.startswith(p) for p in ("datetime:", "time:", "clock:")):
                        title = "Datetime Service (<act>)"
                        act_category = "Datetime"
                    elif any(act_lower.startswith(p) for p in ("bash:", "sh:", "cmd:")):
                        title = "System Shell (<act>)"
                        act_category = "Shell"
                    elif any(act.strip().startswith(p) for p in ("def ", "class ", "import ", "from ", "```", "return ", "print(", "for ", "while ", "# ")) or ("\ndef " in act or "\nclass " in act or "=" in act):
                        title = "Code Synthesis (<act>)"
                        act_category = "Code"
                    else:
                        title = "Action Execution (<act>)"
                        act_category = "Action"
                    dash_count = max(5, 74 - len(title))
                    print(f"\n┌─ ⚡ {title} {'─' * dash_count}")
                    for line in act.splitlines():
                        print(f"│  {line}")
                    from src.tools.tool_dispatcher import execute_action
                    cached_results = parsed.get("tool_results") or []
                    tool_res = cached_results[act_idx] if act_idx < len(cached_results) else execute_action(act)
                    if tool_res and tool_res != act and not tool_res.startswith("[Tool Error"):
                        print(f"│  ↳ 🔬 Result: {tool_res}")
                    print(f"└{'─' * 79}")

            answer = (parsed.get("answer") or parsed.get("raw") or "...").split("<|im_end|>")[0].strip() or "..."
            print(f"\n🧠 CerebroSpheroid V5 > {answer}")
            meta_str = _format_inference_meta(parsed.get("inference_meta") or {})
            meta_suffix = f" | {meta_str}" if meta_str else ""
            print(f"   ⏱️  {elapsed_sec*1000:.1f}ms | {tok_speed:.1f} tok/s | {num_toks} tokens | {session.thinking_cycles} thinking cycles{meta_suffix}")

            temporal_info = parsed.get("temporal_decisions", {})
            if temporal_info:
                th_ok = temporal_info.get("think", False)
                ac_ok = temporal_info.get("act", False)
                an_ok = temporal_info.get("answer", True)

                th_str = "✓" if th_ok else "✗ (Suppressed)"
                ac_str = f"✓ ({act_category})" if (ac_ok and parsed.get("tool_calls")) else ("✓" if ac_ok else "✗ (Suppressed)")
                an_str = "✓" if an_ok else "✗ (Suppressed)"

                print(f"   🛣️  Temporal Route   : [Think: {th_str} | Act: {ac_str} | Answer: {an_str}]")

        except (KeyboardInterrupt, EOFError):
            print("\n👋 Session interrupted. Goodbye!")
            break


def _default_checkpoint_path() -> str:
    candidates = [
        os.path.join(REPO_ROOT, "checkpoints", "v5_micro_sft", "v5_micro_sft_best.safetensors"),
        os.path.join(REPO_ROOT, "checkpoints", "v5_micro_sft", "v5_micro_sft_latest.safetensors"),
        os.path.join(REPO_ROOT, "checkpoints", "v5_micro_latest.safetensors"),
        os.path.join(REPO_ROOT, "checkpoints", "v5_micro_sft", "v5_micro_sft_best.pt"),
        os.path.join(REPO_ROOT, "checkpoints", "v5_micro_bioflo_latest.pt"),
        os.path.join(REPO_ROOT, "checkpoints", "v5_small_sft_best.safetensors"),
        os.path.join(REPO_ROOT, "checkpoints", "v5_small_sft_best.pt"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return discover_latest_checkpoint(os.path.join(REPO_ROOT, "checkpoints"))[0] or candidates[0]


def main():
    parser = argparse.ArgumentParser(description="Chat with CerebroSpheroid V5 (Pure JAX).")
    parser.add_argument("--checkpoint", type=str, default=_default_checkpoint_path(), help="Path to .safetensors, .safetensors.zip, or .pt checkpoint")
    parser.add_argument("--cycles", type=int, default=4, help="Subconscious deliberation cycles (1-8)")
    parser.add_argument("--temp", type=float, default=0.6, help="Sampling temperature")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="JAX compute dtype")
    parser.add_argument("--mp-size", type=int, default=1, help="Tensor parallel shards across multiple TPUs/GPUs")
    parser.add_argument("--raw", action="store_true", help="Bypass ChatML formatting for base pretrained checkpoints")
    parser.add_argument("--best-of-n", "--best_of_n", dest="best_of_n", type=int, default=1, help="Shared-prefix Best-of-N parallel decode streams (default: 1)")
    parser.add_argument("--speculative", dest="speculative", action=argparse.BooleanOptionalAction, default=True, help="Enable speculative decoding via native MTP heads or --draft-checkpoint (default: True)")
    parser.add_argument("--draft-k", "--draft_k", dest="draft_k", type=int, default=3, help="Speculative draft tokens per step for external draft model (default: 3)")
    parser.add_argument("--draft-checkpoint", "--draft_checkpoint", dest="draft_checkpoint", type=str, default=None, help="Optional fast draft checkpoint (e.g. v5_micro drafting for v5_small/v5_base)")
    parser.add_argument("--early-exit", "--early_exit", dest="early_exit", action=argparse.BooleanOptionalAction, default=True, help="Stop Best-of-N early once consensus/verifier passes (default: True)")
    parser.add_argument("--consensus-k", "--consensus_k", dest="consensus_k", type=int, default=None, help="Majority consensus count to trigger early-exit in Best-of-N")
    parser.add_argument("--skeleton", action="store_true", default=False, help="Enable Skeleton-of-Thought + parallel batched section expansion")
    parser.add_argument("--skeleton-variants", "--skeleton_variants", dest="skeleton_variants", type=int, default=1, help="Candidate variants per section in Skeleton-of-Thought mode (default: 1)")
    parser.add_argument("--once", type=str, default=None, help="Run a single prompt and exit")
    args = parser.parse_args()

    if args.once is not None:
        engine, cfg, step, loss, eval_loss = load_chat_engine(args.checkpoint, dtype=args.dtype, mp_size=args.mp_size)
        draft_engine = None
        if args.draft_checkpoint:
            draft_engine, _, _, _, _ = load_chat_engine(args.draft_checkpoint, dtype=args.dtype, mp_size=1)
        tok_dir = os.path.join(REPO_ROOT, "data", "tokenizer")
        tokenizer = build_tokenizer(tok_dir if os.path.exists(tok_dir) else "llama")
        session = CerebroChatSession(
            model=engine,
            tokenizer=tokenizer,
            thinking_cycles=args.cycles,
            temperature=args.temp,
            raw_prompt=args.raw,
            best_of_n=args.best_of_n,
            use_speculative=args.speculative,
            draft_k=args.draft_k,
            draft_engine=draft_engine,
            early_exit=args.early_exit,
            consensus_k=args.consensus_k,
            skeleton_mode=args.skeleton,
            skeleton_variants=args.skeleton_variants,
        )
        parsed, elapsed_sec, tok_speed, num_toks = session.generate_reply(args.once)
        ans = (parsed.get("answer") or parsed.get("raw") or "").split("<|im_end|>")[0].strip()
        meta_str = _format_inference_meta(parsed.get("inference_meta") or {})
        meta_suffix = f" | {meta_str}" if meta_str else ""
        print(f"🧠 CerebroSpheroid V5 > {ans}")
        print(f"   ⏱️  {elapsed_sec*1000:.1f}ms | {tok_speed:.1f} tok/s | {num_toks} tokens{meta_suffix}")
        return

    interactive_chat_loop(
        args.checkpoint,
        thinking_cycles=args.cycles,
        temperature=args.temp,
        raw_prompt=args.raw,
        dtype=args.dtype,
        mp_size=args.mp_size,
        best_of_n=args.best_of_n,
        use_speculative=args.speculative,
        draft_k=args.draft_k,
        draft_checkpoint=args.draft_checkpoint,
        early_exit=args.early_exit,
        consensus_k=args.consensus_k,
        skeleton_mode=args.skeleton,
        skeleton_variants=args.skeleton_variants,
    )


if __name__ == "__main__":
    main()
