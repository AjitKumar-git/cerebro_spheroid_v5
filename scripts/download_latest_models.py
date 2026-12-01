#!/usr/bin/env python3
"""
Download the latest (or best) CerebroSpheroid V5 checkpoints from bioflo.in.

Usage:
    python3 scripts/download_latest_models.py
    python3 scripts/download_latest_models.py --models v5_small v5_compact --type best
"""

import argparse
import importlib.util
import os


WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load_cloud_sync():
    spec = importlib.util.spec_from_file_location(
        "cloud_sync", os.path.join(WORKSPACE, "src", "cloud_sync.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser(description="Download latest V5 models from bioflo.in.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["v5_small", "v5_compact"],
        help="Model tiers to download (default: v5_small v5_compact)",
    )
    parser.add_argument(
        "--type",
        choices=["latest", "best"],
        default="latest",
        help="Checkpoint slot to download (default: latest)",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(WORKSPACE, "checkpoints"),
        help="Destination directory (default: checkpoints/)",
    )
    args = parser.parse_args()

    cs = _load_cloud_sync()
    os.makedirs(args.out_dir, exist_ok=True)

    for model in args.models:
        resp = cs.check_remote_manifest(model)
        slot, step, loss = cs.select_highest_step_slot(resp, model, args.type)
        dest = os.path.join(args.out_dir, f"{model}_bioflo_{args.type}.pt")
        print(f"[{model}] Remote {args.type}: slot={slot}, step={step:,}, loss={loss:.4f} -> {dest}")
        ok = cs.pull_checkpoint(dest, target_type=args.type, model=slot or model, show_progress=True)
        print(f"[{model}] Download {'succeeded' if ok else 'FAILED'}: {dest}")


if __name__ == "__main__":
    main()
