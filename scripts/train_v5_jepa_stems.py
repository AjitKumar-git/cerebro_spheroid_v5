#!/usr/bin/env python3
"""
V-JEPA 2.1-Style Self-Supervised Pretraining for CerebroSpheroid V5 Image & Audio Stems
=========================================================================================
Applies dense masked latent prediction (I-JEPA / Audio-JEPA with EMA target encoder)
using verified public streaming datasets on Hugging Face Hub:
  - Image Stem : pixparse/cc12m-wds, jackyhate/text-to-image-2M
  - Audio Stem : openslr/librispeech_asr, ashraq/esc50

Usage:
  python3 scripts/train_v5_jepa_stems.py --modality both --steps 1000 --batch-size 16
"""

from __future__ import annotations

import argparse
import copy
import io
import math
import os
import sys
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image


class PatchEncoder(nn.Module):
    """Lightweight ViT-style patch encoder for 2D images or 2D mel-spectrograms."""

    def __init__(self, in_chans: int, patch_size: int, dim: int = 384, depth: int = 4, heads: int = 6):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, dim, kernel_size=patch_size, stride=patch_size)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, C, H, W] -> tokens: [B, N, D]
        tok = self.proj(x).flatten(2).transpose(1, 2)
        if mask is not None:
            # Zero out masked context tokens (JEPA context masking)
            tok = tok * (~mask).unsqueeze(-1).to(tok.dtype)
        tok = self.blocks(tok)
        return self.norm(tok)


class JEPAPredictor(nn.Module):
    """Predicts EMA target-encoder latents at masked positions."""

    def __init__(self, dim: int = 384):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def update_ema(online: nn.Module, target: nn.Module, decay: float = 0.996) -> None:
    for p_o, p_t in zip(online.parameters(), target.parameters()):
        p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)


def stream_image_batches(batch_size: int, img_size: int = 512) -> Iterator[torch.Tensor]:
    sources = [
        ("pixparse/cc12m-wds", None, "train"),
        ("jackyhate/text-to-image-2M", None, "train"),
    ]
    buf = []
    for repo, cfg, spl in sources:
        try:
            ds = load_dataset(repo, name=cfg, split=spl, streaming=True)
            for row in ds:
                raw = row.get("jpg") or row.get("image")
                if raw is None:
                    continue
                if isinstance(raw, bytes):
                    img = Image.open(io.BytesIO(raw)).convert("RGB")
                elif isinstance(raw, Image.Image):
                    img = raw.convert("RGB")
                else:
                    continue
                img = img.resize((img_size, img_size), Image.BICUBIC)
                arr = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
                buf.append(arr)
                if len(buf) >= batch_size:
                    yield torch.stack(buf, dim=0)
                    buf.clear()
        except Exception as e:
            print(f"Warning: image source {repo} error: {e}")


def stream_audio_batches(batch_size: int, n_mels: int = 128, n_frames: int = 2048, hop_length: int = 160) -> Iterator[torch.Tensor]:
    import librosa
    sources = [
        ("openslr/librispeech_asr", "clean", "train.100"),
    ]
    buf = []
    for repo, cfg, spl in sources:
        try:
            ds = load_dataset(repo, name=cfg, split=spl, streaming=True)
            for row in ds:
                aud = row.get("audio")
                if aud is None:
                    continue
                if hasattr(aud, "get_all_samples"):
                    samples = aud.get_all_samples()
                    wav = samples.data.detach().cpu().numpy().astype(np.float32)
                    sr = int(samples.sample_rate)
                elif isinstance(aud, dict) and "array" in aud:
                    wav = np.asarray(aud["array"], dtype=np.float32)
                    sr = int(aud.get("sampling_rate", 16000))
                else:
                    continue
                if wav.ndim > 1:
                    wav = wav.mean(axis=0)
                if len(wav) < sr // 4:
                    continue
                mel = librosa.feature.melspectrogram(y=wav, sr=sr, n_fft=512, hop_length=hop_length, n_mels=n_mels)
                log_mel = librosa.power_to_db(mel + 1e-6)
                log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
                # Pad or crop to [n_mels, n_frames]
                if log_mel.shape[1] < n_frames:
                    pad = n_frames - log_mel.shape[1]
                    log_mel = np.pad(log_mel, ((0, 0), (0, pad)), mode="constant")
                else:
                    log_mel = log_mel[:, :n_frames]
                buf.append(torch.from_numpy(log_mel).unsqueeze(0))
                if len(buf) >= batch_size:
                    yield torch.stack(buf, dim=0)
                    buf.clear()
        except Exception as e:
            print(f"Warning: audio source {repo} error: {e}")


def jepa_step(
    batch: torch.Tensor,
    online: PatchEncoder,
    target: PatchEncoder,
    predictor: JEPAPredictor,
    opt: torch.optim.Optimizer,
    mask_ratio: float = 0.65,
) -> float:
    B, _, H, W = batch.shape
    num_patches = (H // online.patch_size) * (W // online.patch_size)
    mask = torch.rand(B, num_patches, device=batch.device) < mask_ratio

    with torch.no_grad():
        t_latents = F.layer_norm(target(batch), (target.norm.normalized_shape[0],))

    c_latents = online(batch, mask=mask)
    pred = predictor(c_latents)

    # Cosine + L1 latent prediction loss on masked patches
    mask_f = mask.unsqueeze(-1).to(pred.dtype)
    denom = mask_f.sum().clamp(min=1.0) * pred.shape[-1]
    l1 = (F.smooth_l1_loss(pred, t_latents, reduction="none") * mask_f).sum() / denom
    cos = (1.0 - F.cosine_similarity(pred, t_latents, dim=-1)) * mask.to(pred.dtype)
    loss = l1 + cos.sum() / mask.sum().clamp(min=1)

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(online.parameters()) + list(predictor.parameters()), 1.0)
    opt.step()
    update_ema(online, target)
    return float(loss.item())


def main():
    parser = argparse.ArgumentParser(description="Train CerebroSpheroid V5 Image & Audio Stems via V-JEPA 2.1")
    parser.add_argument("--preset", type=str, default="v5_small", help="Target V5 model preset (reads visual_dim/audio_dim/image_patch_size)")
    parser.add_argument("--modality", choices=["image", "audio", "both"], default="both")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=512, help="Image resolution (512 with patch-size=16 -> 1024 tok/image)")
    parser.add_argument("--n-mels", type=int, default=128, help="Audio mel bins (128x2048 with patch-size=16 -> 1024 tok/clip)")
    parser.add_argument("--n-frames", type=int, default=2048, help="Audio spectrogram frames (10ms hop -> ~20.5s)")
    parser.add_argument("--patch-size", type=int, default=0, help="ViT patch size (0 = use preset image_patch_size)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints/jepa_stems"))
    args = parser.parse_args()

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from src.v5_config import PRESETS_V5, ModelConfigV5

    preset_kwargs = PRESETS_V5.get(args.preset, {})
    model_cfg = ModelConfigV5(**preset_kwargs)
    img_dim = int(getattr(model_cfg, "visual_dim", 512))
    aud_dim = int(getattr(model_cfg, "audio_dim", img_dim))
    patch_size = args.patch_size if args.patch_size > 0 else int(getattr(model_cfg, "image_patch_size", 16))
    img_heads = model_cfg.num_heads if img_dim % model_cfg.num_heads == 0 else 8
    aud_heads = model_cfg.num_heads if aud_dim % model_cfg.num_heads == 0 else 8

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.save_dir.mkdir(parents=True, exist_ok=True)
    img_tokens = (args.img_size // patch_size) ** 2
    aud_tokens = (args.n_mels // patch_size) * (args.n_frames // patch_size)
    print(
        f"V-JEPA 2.1 Stem Trainer | preset={args.preset} (surface_dim={model_cfg.surface_dim}) | "
        f"visual_dim={img_dim} | audio_dim={aud_dim} | patch={patch_size} | "
        f"img={args.img_size}x{args.img_size} ({img_tokens} tok/image) | "
        f"audio={args.n_mels}x{args.n_frames} ({aud_tokens} tok/clip) | device={device}"
    )

    if args.modality in ("image", "both"):
        img_online = PatchEncoder(in_chans=3, patch_size=patch_size, dim=img_dim, heads=img_heads).to(device)
        img_target = copy.deepcopy(img_online).eval()
        img_pred = JEPAPredictor(dim=img_dim).to(device)
        img_opt = torch.optim.AdamW(list(img_online.parameters()) + list(img_pred.parameters()), lr=args.lr, weight_decay=0.05)

        img_stream = stream_image_batches(args.batch_size, img_size=args.img_size)
        for step in range(1, args.steps + 1):
            batch = next(img_stream).to(device)
            loss = jepa_step(batch, img_online, img_target, img_pred, img_opt)
            if step == 1 or step % 20 == 0 or step == args.steps:
                print(f"[Image-JEPA] step {step}/{args.steps} | loss={loss:.4f}")
        torch.save(img_online.state_dict(), args.save_dir / "image_stem_jepa.pt")
        print(f"Saved {args.save_dir / 'image_stem_jepa.pt'} (dim={img_dim}, patch={patch_size})")

    if args.modality in ("audio", "both"):
        aud_online = PatchEncoder(in_chans=1, patch_size=patch_size, dim=aud_dim, heads=aud_heads).to(device)
        aud_target = copy.deepcopy(aud_online).eval()
        aud_pred = JEPAPredictor(dim=aud_dim).to(device)
        aud_opt = torch.optim.AdamW(list(aud_online.parameters()) + list(aud_pred.parameters()), lr=args.lr, weight_decay=0.05)

        aud_stream = stream_audio_batches(args.batch_size, n_mels=args.n_mels, n_frames=args.n_frames)
        for step in range(1, args.steps + 1):
            batch = next(aud_stream).to(device)
            loss = jepa_step(batch, aud_online, aud_target, aud_pred, aud_opt)
            if step == 1 or step % 20 == 0 or step == args.steps:
                print(f"[Audio-JEPA] step {step}/{args.steps} | loss={loss:.4f}")
        torch.save(aud_online.state_dict(), args.save_dir / "audio_stem_jepa.pt")
        print(f"Saved {args.save_dir / 'audio_stem_jepa.pt'} (dim={aud_dim}, patch={patch_size})")
        del aud_stream

    # Flush cleanly and avoid torchcodec/datasets background thread teardown crash
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
