"""
Download latest checkpoint from bioflo.in and verify integrity.

This script handles:
1. Checking if a checkpoint exists on bioflo.in
2. Downloading the latest checkpoint file
3. Verifying the downloaded file's integrity
4. Saving the checkpoint to local directory
"""

import os
import sys
import time
import zipfile
from typing import Optional

# Import from cloud_sync module
sys.path.insert(0, '/home/ajit/Documents/Startup/Active_Development/cerebro_spheroid_v5/src')
from cloud_sync import check_remote_manifest, pull_checkpoint, get_sync_token, normalize_model_name


def main(args=None):
    if args is None:
        args = parse_args([])

    # Ensure checkpoint directory exists
    checkpoint_dir = os.path.abspath(args.checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)
    print(f"\n💾 Checkpoint Storage & Cloud Hub:")
    print(f"   - Local Directory:           {checkpoint_dir}")

    # Normalize model name
    model = normalize_model_name(args.model)

    # Check if checkpoint exists on bioflo.in
    print(f"\n🔍 [Step 1/2] Checking bioflo.in for {model} checkpoint...")
    try:
        manifest_resp = check_remote_manifest(model, url=args.cloud_url, token=args.cloud_token)
    except Exception as e:
        print(f"❌ [Step 1/2] Failed to contact bioflo.in: {e}")
        return False

    # Check if latest checkpoint exists
    if not manifest_resp.get("has_latest", False):
        print("ℹ️  No latest checkpoint found on bioflo.in. Starting clean from scratch.")
        return False

    # Get latest checkpoint info
    latest_entry = manifest_resp.get("latest", {})
    if "manifest" in latest_entry:
        print("ℹ️  Latest checkpoint not saved locally. Downloading from bioflo.in...")
    else:
        print("ℹ️  Latest checkpoint exists locally.")

    # Determine target checkpoint type
    target_type = "latest"
    if "best" in latest_entry:
        latest_entry = latest_entry.get("best", {})
        if latest_entry:
            target_type = "best"

    # Create local checkpoint path
    local_dest = os.path.join(checkpoint_dir, f"{model}_{target_type}.pt")

    # Pull checkpoint from bioflo.in
    print(f"🔄 [Step 2/2] Pulling {target_type}.pt from bioflo.in...")
    try:
        success = pull_checkpoint(
            local_dest,
            target_type=target_type,
            model=model,
            url=args.cloud_url,
            token=args.cloud_token,
            show_progress=True,
            num_workers=4,
        )
    except Exception as e:
        print(f"❌ [Step 2/2] Failed to download checkpoint: {e}")
        return False

    # Verify downloaded file integrity
    if not os.path.exists(local_dest):
        print(f"❌ [Step 2/2] Checkpoint file not found locally.")
        return False

    try:
        with zipfile.ZipFile(local_dest, "r") as z:
            z_test = z.testzip()
        if not z_test:
            print(f"❌ [Step 2/2] Checkpoint file is corrupted or invalid ZIP archive.")
            os.remove(local_dest)
            return False

        print(f"✅ [Step 2/2] Checkpoint integrity verified: {os.path.getsize(local_dest):,} bytes")
    except Exception as e:
        print(f"⚠️ [Step 2/2] Warning: Could not verify ZIP integrity: {e}")

    # Save checkpoint to local directory
    print(f"\n💾 [Step 3/3] Saving checkpoint to {checkpoint_dir}...")
    try:
        # Remove old checkpoint if exists
        if os.path.exists(local_dest):
            os.remove(local_dest)

        # Save latest checkpoint
        save_jax_to_torch_pt(
            params,
            buffers,
            local_dest,
            meta=manifest_resp,
            opt_state=None,
        )

        # Save checkpoint metadata JSON
        checkpoint_path = os.path.join(checkpoint_dir, f"{model}_{target_type}.json")
        json_path = checkpoint_path.replace(".pt", ".json")
        with open(json_path, "w") as f:
            json.dump(manifest_resp, f, indent=2)

        # Save optimizer state separately if available
        opt_path = local_dest.replace(".pt", "_opt.pt")
        opt_json = json_path.replace(".json", ".json")
        opt_pt = os.path.join(checkpoint_dir, opt_path) if os.path.exists(opt_pt) else local_dest

        if os.path.exists(opt_pt):
            save_jax_to_torch_pt(
                params,
                buffers,
                opt_pt,
                meta=manifest_resp,
                opt_state=active_opt_state,
            )
            opt_json = opt_pt.replace(".pt", ".json")
            with open(opt_json, "w") as f:
                json.dump(manifest_resp, f, indent=2)

        print(f"✅ [Step 3/3] Checkpoint saved successfully.")
        print(f"   - Latest checkpoint:     {local_dest}")
        print(f"   - Metadata JSON:         {checkpoint_path}")
        print(f"   - Optimizer state:       {opt_pt}")

        return True

    except Exception as e:
        print(f"❌ [Step 3/3] Failed to save checkpoint: {e}")
        return False


def parse_args(args_list: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(
        description="Download latest checkpoint from bioflo.in with integrity verification"
    )
    parser.add_argument("--model", type=str, default="v5_small",
                       help="Model preset to download (default: v5_small)")
    parser.add_argument("--checkpoint-dir", type=str, default="/content/checkpoints",
                       help="Local checkpoint directory (default: /content/checkpoints)")
    parser.add_argument("--cloud-url", type=str, default="https://bioflo.in/api/cerebro/sync.php",
                       help="Remote sync hub endpoint (default: bioflo.in)")
    parser.add_argument("--cloud-token", type=str, default="",
                       help="Remote sync authentication token (default: from environment)")
    parser.add_argument("--dry-run", action="store_true", default=False,
                       help="Skip actual download, just verify metadata")
    return parser.parse_args(args_list)


def main():
    main()


if __name__ == "__main__":
    main()
