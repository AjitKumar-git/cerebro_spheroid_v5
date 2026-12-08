"""
CerebroSpheroid V5 Cloud Synchronization Client.
================================================
Enables transparent, continuous checkpoint and metrics synchronization between
Google Colab, Local Workstations, and the centralized dashboard endpoint:
https://bioflo.in/api/cerebro/sync.php

Key Features:
1. Two-way live sync: Resumes checkpoints seamlessly across Colab and Local.
2. Chunked Streaming: Bypasses Cloudflare 100 MB limits by streaming 10 MB chunks.
3. Strict storage safety: Mirrored slots strictly bounded to latest.pt and best.pt.
4. Auto-resumption: Downloads with HTTP Range chunk verification and zip integrity validation.
"""

from __future__ import annotations

import http.client
import json
import os
import queue
import shutil
import socket
import ssl
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

# Prefer IPv4 to avoid hangs on misconfigured DNS64/NAT64 transitions
_orig_getaddrinfo = socket.getaddrinfo
def _preferred_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    try:
        if family == 0 or family == socket.AF_UNSPEC:
            res = _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
            if res:
                return res
    except Exception:
        pass
    return _orig_getaddrinfo(host, port, family, type, proto, flags)
socket.getaddrinfo = _preferred_getaddrinfo

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/128.0.0.0 Safari/537.36 CerebroCloudSync/5.0"
)

def configure_ssl_resilience() -> None:
    """Configures CA certificate bundles for urllib/requests TLS verification."""
    try:
        import certifi
        ca = certifi.where()
        if os.path.exists(ca):
            os.environ.setdefault("SSL_CERT_FILE", ca)
            os.environ.setdefault("REQUESTS_CA_BUNDLE", ca)
            os.environ.setdefault("CURL_CA_BUNDLE", ca)
    except Exception:
        pass

configure_ssl_resilience()

def _get_resilient_ssl_context() -> ssl.SSLContext:
    """Creates a verified TLS SSLContext respecting SSL_CERT_FILE / REQUESTS_CA_BUNDLE or certifi."""
    for env_key in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        env_ca = os.environ.get(env_key, "").strip()
        if env_ca and os.path.exists(env_ca):
            try:
                return ssl.create_default_context(cafile=env_ca)
            except Exception:
                pass
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()

_RESILIENT_SSL_CTX = _get_resilient_ssl_context()
_ORIG_URLOPEN = urllib.request.urlopen
_RESILIENT_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler(),
    urllib.request.HTTPSHandler(context=_RESILIENT_SSL_CTX),
)

def _safe_urlopen(req: urllib.request.Request, timeout: int = 30):
    """Executes HTTP(S) requests with verified TLS context, proxy tunneling support, and transient retry."""
    use_patched_urlopen = urllib.request.urlopen is not _ORIG_URLOPEN
    for attempt in range(4):
        try:
            if use_patched_urlopen:
                return urllib.request.urlopen(req, timeout=timeout)
            return _RESILIENT_OPENER.open(req, timeout=timeout)
        except urllib.error.HTTPError:
            raise
        except (
            urllib.error.URLError,
            ssl.SSLError,
            ConnectionResetError,
            ssl.SSLEOFError,
            http.client.IncompleteRead,
            OSError,
        ) as e:
            err_msg = str(e).lower()
            if attempt == 3 or not any(
                k in err_msg
                for k in ("ssl", "handshake", "cert", "eof", "reset", "closed", "connection", "timed out", "timeout", "broken pipe", "incomplete")
            ):
                raise
            time.sleep(0.5 * (1.5 ** attempt))

DEFAULT_SYNC_TOKEN = os.environ.get("BIOFLO_SYNC_TOKEN", os.environ.get("CEREBRO_SYNC_TOKEN", ""))


_MISSING_TOKEN_WARNED = False


def _warn_missing_sync_token_once() -> None:
    global _MISSING_TOKEN_WARNED
    if not _MISSING_TOKEN_WARNED:
        _MISSING_TOKEN_WARNED = True
        print(
            "ℹ️ [cloud_sync] No sync token configured (BIOFLO_SYNC_TOKEN / .env / ~/.bioflo_token); "
            "skipping remote sync and continuing local training."
        )


def _read_token_from_dotenv(env_path: str) -> str:
    if not os.path.isfile(env_path):
        return ""
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                if key in ("BIOFLO_SYNC_TOKEN", "CEREBRO_SYNC_TOKEN"):
                    cleaned = val.strip().strip('"').strip("'")
                    if cleaned:
                        return cleaned
    except Exception:
        pass
    return ""


def bootstrap_tokens_from_website(
    pair_code: Optional[str] = None,
    url: Optional[str] = None,
    persist_local: bool = True,
) -> Dict[str, str]:
    """
    Exchanges a single-use short-lived pairing code minted by bioflo.in
    for a revocable session sync token and (if vaulted) Hugging Face token.
    Binds returned tokens into process environment variables automatically.
    """
    code = (pair_code or os.environ.get("BIOFLO_PAIR_CODE") or "").strip()
    if not code:
        return {}
    endpoint = url or os.environ.get("BIOFLO_SYNC_URL", "https://bioflo.in/api/cerebro/sync.php")
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        return {}

    body = json.dumps({"action": "exchange_pair_code", "code": code}).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint}?action=exchange_pair_code",
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": DEFAULT_USER_AGENT,
        },
        method="POST",
    )
    try:
        with _safe_urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"⚠️ [cloud_sync] Website token pairing failed: {e}")
        return {}

    if not isinstance(data, dict) or not data.get("success"):
        return {}

    result: Dict[str, str] = {}
    sync_tok = str(data.get("sync_token") or "").strip()
    hf_tok = str(data.get("hf_token") or "").strip()
    if sync_tok:
        os.environ["BIOFLO_SYNC_TOKEN"] = sync_tok
        os.environ["CEREBRO_SYNC_TOKEN"] = sync_tok
        os.environ.pop("BIOFLO_PAIR_CODE", None)
        result["sync_token"] = sync_tok
        if persist_local:
            try:
                tok_path = os.path.expanduser("~/.bioflo_token")
                fd = os.open(tok_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(sync_tok + "\n")
            except Exception:
                pass
    if hf_tok:
        os.environ["HF_TOKEN"] = hf_tok
        os.environ["HUGGINGFACE_HUB_TOKEN"] = hf_tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_tok
        result["hf_token"] = hf_tok
    return result


def get_sync_token(token: Optional[str] = None, fail_closed: bool = False) -> str:
    """Retrieves sync token from argument, env vars, website pairing code, local .env, or ~/.bioflo_token."""
    if token:
        return token
    tok = os.environ.get("BIOFLO_SYNC_TOKEN") or os.environ.get("CEREBRO_SYNC_TOKEN") or ""
    if tok:
        return tok

    # Exchange single-use website pairing code if provided
    pair_code = os.environ.get("BIOFLO_PAIR_CODE", "").strip()
    if pair_code:
        boot = bootstrap_tokens_from_website(pair_code=pair_code)
        if boot.get("sync_token"):
            return boot["sync_token"]

    # Check gitignored .env in repo root or current working directory
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for env_candidate in (os.path.join(repo_root, ".env"), os.path.join(os.getcwd(), ".env")):
        tok = _read_token_from_dotenv(env_candidate)
        if tok:
            return tok

    for p in (os.path.expanduser("~/.bioflo_token"), os.path.expanduser("~/.cerebro_token")):
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    t = f.read().strip()
                    if t:
                        return t
            except Exception:
                pass

    # Check Google Colab Secrets (userdata)
    try:
        from google.colab import userdata
        for key in ("BIOFLO_SYNC_TOKEN", "CEREBRO_SYNC_TOKEN"):
            try:
                val = (userdata.get(key) or "").strip()
                if val:
                    os.environ["BIOFLO_SYNC_TOKEN"] = val
                    os.environ["CEREBRO_SYNC_TOKEN"] = val
                    return val
            except Exception:
                pass
        try:
            colab_pair = (userdata.get("BIOFLO_PAIR_CODE") or "").strip()
            if colab_pair:
                boot = bootstrap_tokens_from_website(pair_code=colab_pair)
                if boot.get("sync_token"):
                    return boot["sync_token"]
        except Exception:
            pass
    except Exception:
        pass

    # Check Kaggle Secrets
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
        for key in ("BIOFLO_SYNC_TOKEN", "CEREBRO_SYNC_TOKEN"):
            try:
                val = (client.get_secret(key) or "").strip()
                if val:
                    os.environ["BIOFLO_SYNC_TOKEN"] = val
                    os.environ["CEREBRO_SYNC_TOKEN"] = val
                    return val
            except Exception:
                pass
    except Exception:
        pass

    if fail_closed:
        raise ValueError("Missing sync token: set BIOFLO_SYNC_TOKEN, BIOFLO_PAIR_CODE, .env, or ~/.bioflo_token.")
    return ""


DEFAULT_URL = os.environ.get("BIOFLO_SYNC_URL", "https://bioflo.in/api/cerebro/sync.php")
DEFAULT_TOKEN = get_sync_token()
TPU_PRESET_ALIASES = ("tpu_v5e_1", "tpu_v6e_1", "tpu_v6e", "tpu", "v5_tpu")


def normalize_model_name(model: Optional[str]) -> Optional[str]:
    """Normalizes base model preset names into canonical bioflo.in tiers while preserving suffixed namespaces (e.g. _sft)."""
    if not model:
        return model
    m = str(model).strip()
    low = m.lower()
    if m in TPU_PRESET_ALIASES or low in ("small", "v5_small"):
        return "v5_small"
    if low in ("micro", "v5_micro"):
        return "v5_micro"
    if low in ("compact", "v5_compact"):
        return "v5_compact"
    if low in ("base", "v5_base"):
        return "v5_base"
    return m

_IN_FLIGHT_UPLOADS: Dict[str, int] = {}
_IN_FLIGHT_UPLOAD_TIMES: Dict[str, float] = {}
_LAST_BEST_UPLOAD_TIME: float = 0.0
_LAST_BEST_UPLOAD_TIMES: Dict[str, float] = {}
_BEST_COOLDOWN_SECONDS: float = 300.0  # 5 minutes minimum between best.pt uploads per slot
_UPLOAD_LOCK = threading.Lock()
_ACTIVE_UPLOAD_THREADS: list = []


def detect_source_environment() -> str:
    """Detects whether current execution is in Google Colab, Kaggle, or Local."""
    if "COLAB_GPU" in os.environ or "COLAB_TPU_ADDR" in os.environ or os.path.exists("/content"):
        return "colab"
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ or os.path.exists("/kaggle"):
        return "kaggle"
    return "local"


def wait_for_in_flight_uploads(timeout: float = 60.0):
    """Waits for any background cloud upload threads to complete."""
    global _ACTIVE_UPLOAD_THREADS
    with _UPLOAD_LOCK:
        threads = [t for t in _ACTIVE_UPLOAD_THREADS if t.is_alive()]
    for t in threads:
        print(f"⏳ [cloud_sync] Waiting for in-flight cloud upload to finish ({t.name})...")
        t.join(timeout=timeout)
    with _UPLOAD_LOCK:
        _ACTIVE_UPLOAD_THREADS = [t for t in _ACTIVE_UPLOAD_THREADS if t.is_alive()]


def _build_sync_headers(sync_token: str, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    if sync_token:
        headers["Authorization"] = f"Bearer {sync_token}"
    if extra:
        headers.update(extra)
    return headers


def check_remote_manifest(
    model: Optional[str] = None,
    url: Optional[str] = None,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Queries bioflo.in to retrieve checkpoint status, step numbers, and loss metrics for model tier."""
    model = normalize_model_name(model)
    sync_url = url or DEFAULT_URL
    sync_token = get_sync_token(token)

    req_url = f"{sync_url}?action=status"
    if model:
        req_url += f"&model={urllib.parse.quote(str(model))}"

    req = urllib.request.Request(
        req_url,
        headers=_build_sync_headers(sync_token),
    )
    try:
        with _safe_urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"⚠️ [cloud_sync] Unable to reach sync hub ({sync_url}): {e}")
        return {"status": "offline", "has_latest": False, "has_best": False, "manifest": {}}


def select_highest_step_slot(
    manifest_resp: Dict[str, Any],
    model: Optional[str],
    target_type: str = "latest",
) -> Tuple[Optional[str], int, float]:
    """
    Pick whichever bioflo.in slot (named model vs root fallback) holds the highest step.
    Returns (slot_model_arg, step, loss).
    """
    norm_model = normalize_model_name(model)
    manifest = (manifest_resp or {}).get("manifest") or {}
    models_block = (manifest_resp or {}).get("models") or {}

    candidates = []
    lookup_models = [norm_model] if norm_model else []
    if norm_model and "compact" in norm_model and norm_model != "v5_compact":
        lookup_models.append("v5_compact")
    elif norm_model and "base" in norm_model and norm_model != "v5_base":
        lookup_models.append("v5_base")

    for m in lookup_models:
        named_entry = manifest.get(f"{m}_{target_type}")
        if not named_entry and m in models_block:
            named_entry = models_block[m].get(f"{target_type}_manifest")
        if isinstance(named_entry, dict) and int(named_entry.get("step", 0)) > 0:
            candidates.append((m, int(named_entry.get("step", 0)), float(named_entry.get("loss", float("inf")))))

    # Root slot fallback is strictly for v5_small or unassigned root models, never for compact/base tiers
    allow_root = (norm_model is None or norm_model in ("v5_small", "root", "") or norm_model in TPU_PRESET_ALIASES)
    if allow_root:
        root_entry = manifest.get(target_type)
        if isinstance(root_entry, dict) and int(root_entry.get("step", 0)) > 0:
            root_model = root_entry.get("model") or None
            candidates.append((root_model, int(root_entry.get("step", 0)), float(root_entry.get("loss", float("inf")))))

    if not candidates:
        return norm_model, 0, float("inf")
    return max(candidates, key=lambda item: item[1])


def _download_range_chunk(url: str, token: str, start: int, end: int, fd: int, chunk_idx: int) -> int:
    headers = _build_sync_headers(token, {"Range": f"bytes={start}-{end}"})
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(8):
        try:
            with _safe_urlopen(req, timeout=90) as resp:
                data = resp.read()
                expected = end - start + 1
                if len(data) != expected:
                    raise ValueError(f"Chunk {chunk_idx}: expected {expected} bytes, got {len(data)}")
                os.pwrite(fd, data, start)
                return len(data)
        except Exception as e:
            if attempt == 7:
                raise e
            time.sleep(min(10.0, 1.0 * (1.5 ** attempt)))
    return 0


def pull_checkpoint(
    local_dest: str,
    target_type: str = "latest",
    model: Optional[str] = None,
    url: Optional[str] = None,
    token: Optional[str] = None,
    show_progress: bool = True,
    num_workers: int = 4,
) -> bool:
    """
    Downloads latest.pt or best.pt for the specified model tier from bioflo.in.
    Returns True if successfully downloaded and integrity verified.
    """
    sync_url = url or DEFAULT_URL
    sync_token = get_sync_token(token)
    model = normalize_model_name(model)

    os.makedirs(os.path.dirname(os.path.abspath(local_dest)), exist_ok=True)
    download_url = f"{sync_url}?action=download&type={urllib.parse.quote(str(target_type))}"
    if model:
        download_url += f"&model={urllib.parse.quote(str(model))}"
    tmp_dest = local_dest + ".part"

    try:
        model_str = f"[{model}] " if model else ""
        print(f"🔄 [cloud_sync] Downloading {model_str}{target_type}.pt from {sync_url}...")
        t0 = time.time()

        # Probe total size
        total_bytes = 0
        try:
            probe_req = urllib.request.Request(
                download_url,
                headers=_build_sync_headers(sync_token, {"Range": "bytes=0-0"})
            )
            with _safe_urlopen(probe_req, timeout=15) as p_resp:
                cr = p_resp.headers.get("Content-Range", "")
                if "/" in cr:
                    total_bytes = int(cr.split("/")[-1])
        except Exception:
            pass

        threaded_success = False
        if total_bytes > 5 * 1024 * 1024:
            chunk_size = 8 * 1024 * 1024  # 8 MB chunks to minimize TLS connection churn & avoid SSL reset drops
            ranges = []
            start = 0
            while start < total_bytes:
                end = min(start + chunk_size - 1, total_bytes - 1)
                ranges.append((start, end))
                start = end + 1

            fd = os.open(tmp_dest, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
            try:
                os.ftruncate(fd, total_bytes)
                completed_bytes = 0
                with ThreadPoolExecutor(max_workers=num_workers) as executor:
                    futures = [
                        executor.submit(_download_range_chunk, download_url, sync_token, r[0], r[1], fd, idx)
                        for idx, r in enumerate(ranges)
                    ]
                    for fut in as_completed(futures):
                        completed_bytes += fut.result()
                        if show_progress:
                            pct = (completed_bytes / total_bytes) * 100
                            speed = (completed_bytes / 1e6) / max(time.time() - t0, 0.1)
                            print(f"\r  Downloading ({num_workers} threads): {completed_bytes / 1e6:.1f} / {total_bytes / 1e6:.1f} MB "
                                  f"({pct:.1f}%) | {speed:.1f} MB/s", end="", flush=True)
                threaded_success = True
            except Exception as e_th:
                print(f"\n⚠️ [cloud_sync] Parallel range download notice ({e_th}). Falling back to robust sequential stream...")
            finally:
                os.close(fd)

        if not threaded_success:
            downloaded = 0
            req = urllib.request.Request(download_url, headers=_build_sync_headers(sync_token))
            with _safe_urlopen(req, timeout=120) as resp, open(tmp_dest, "wb") as f:
                if total_bytes == 0:
                    total_bytes = int(resp.headers.get("Content-Length", 0))
                while True:
                    chunk = resp.read(2 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if show_progress and total_bytes > 0:
                        pct = (downloaded / total_bytes) * 100
                        speed = (downloaded / 1e6) / max(time.time() - t0, 0.1)
                        print(f"\r  Downloading: {downloaded / 1e6:.1f} / {total_bytes / 1e6:.1f} MB "
                              f"({pct:.1f}%) | {speed:.1f} MB/s", end="", flush=True)

        if os.path.exists(tmp_dest):
            actual_sz = os.path.getsize(tmp_dest)
            if total_bytes > 0 and actual_sz < total_bytes:
                print(f"\n❌ [cloud_sync] Incomplete download ({actual_sz:,} of {total_bytes:,} bytes).")
                if os.path.exists(tmp_dest):
                    os.remove(tmp_dest)
                return False

            # Always verify ZIP CRC integrity (not only when is_zipfile() returns False)
            try:
                if not zipfile.is_zipfile(tmp_dest):
                    raise zipfile.BadZipFile("Not a valid ZIP archive")
                with zipfile.ZipFile(tmp_dest, "r") as z_check:
                    bad_member = z_check.testzip()
                    if bad_member is not None:
                        raise zipfile.BadZipFile(f"Corrupted member CRC: {bad_member}")
            except Exception as z_ex:
                print(f"\n⚠️ [cloud_sync] Checkpoint failed ZIP CRC integrity check ({z_ex}). Discarding.")
                os.remove(tmp_dest)
                return False

            os.replace(tmp_dest, local_dest)
            dt = time.time() - t0
            sz_mb = os.path.getsize(local_dest) / 1e6
            print(f"\n✅ [cloud_sync] Restored {target_type}.pt ({sz_mb:.1f} MB) in {dt:.1f}s -> {local_dest}")
            return True
        return False
    except Exception as e:
        print(f"\n⚠️ [cloud_sync] Failed to pull {target_type} checkpoint: {e}")
        return False


def _ensure_bfloat16_checkpoint(file_path: str) -> bool:
    """Ensures any PyTorch .pt checkpoint uploaded to cloud contains ONLY bare bfloat16 weights,
    stripping optimizer state ('opt_state'), master weights, and non-essential fluff.

    Returns True if the checkpoint is verified/converted and safe to upload, False otherwise.
    """
    if not file_path.endswith(".pt") or not os.path.exists(file_path):
        return False
    try:
        import torch
    except ImportError:
        return zipfile.is_zipfile(file_path)

    try:
        try:
            ckpt = torch.load(file_path, map_location="cpu", weights_only=True)
        except Exception as e:
            print(f"⚠️ [cloud_sync] Rejected checkpoint with unsafe or unsupported serialization: {e}")
            return False
        if not isinstance(ckpt, dict):
            print(f"⚠️ [cloud_sync] Rejected non-dict checkpoint payload: {type(ckpt).__name__}")
            return False

        needs_rewrite = False

        # 1. Strip fluff: remove optimizer state if present
        if "opt_state" in ckpt:
            ckpt.pop("opt_state", None)
            needs_rewrite = True

        # 2. Strip any large non-essential objects in root
        allowed_root_keys = {
            "model_state", "state_dict", "params",
            "action_head_state", "action_head_state_dict", "buffers", "meta",
            "step", "loss", "eval_loss", "best_eval_loss",
            "model", "sync_model", "preset", "timestamp"
        }
        for k in list(ckpt.keys()):
            if k not in allowed_root_keys and not isinstance(ckpt[k], (int, float, str, bool)):
                if isinstance(ckpt[k], (dict, list)) and len(str(ckpt[k])) > 500:
                    ckpt.pop(k, None)
                    needs_rewrite = True

        # 3. Ensure all floating-point tensors are converted to bfloat16
        def _convert_dict_to_bf16(d: dict) -> Tuple[int, bool]:
            count = 0
            has_changes = False
            for k, v in list(d.items()):
                if isinstance(v, torch.Tensor):
                    if v.is_floating_point() and v.dtype != torch.bfloat16:
                        d[k] = v.to(torch.bfloat16)
                        count += 1
                        has_changes = True
                elif isinstance(v, dict):
                    c, ch = _convert_dict_to_bf16(v)
                    count += c
                    if ch:
                        has_changes = True
            return count, has_changes

        target_keys = ["model_state", "state_dict", "params", "action_head_state", "action_head_state_dict"]
        is_nested = any(k in ckpt for k in target_keys)
        converted_count = 0

        if is_nested:
            for tk in target_keys:
                sub = ckpt.get(tk)
                if isinstance(sub, dict):
                    c, ch = _convert_dict_to_bf16(sub)
                    converted_count += c
                    if ch:
                        needs_rewrite = True
        else:
            c, ch = _convert_dict_to_bf16(ckpt)
            converted_count += c
            if ch:
                needs_rewrite = True

        if not needs_rewrite:
            return True

        tmp_out = f"{file_path}.bare_bf16.{os.getpid()}"
        torch.save(ckpt, tmp_out)
        if zipfile.is_zipfile(tmp_out):
            os.replace(tmp_out, file_path)
            new_mb = os.path.getsize(file_path) / 1e6
            print(f"✅ [cloud_sync] Pruned fluff & converted {converted_count} tensors to bare bfloat16 ({new_mb:.1f} MB) in {os.path.basename(file_path)}")
            return True
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        print(f"⚠️ [cloud_sync] Bare bfloat16 conversion produced invalid zip archive; aborting upload of {file_path}")
        return False
    except Exception as e:
        print(f"⚠️ [cloud_sync] Error during bare bfloat16 check: {e}")
        return False


_ensure_bare_bf16_checkpoint = _ensure_bfloat16_checkpoint


def _canonicalize_pt_zip(file_path: str) -> bool:
    """Re-packs PyTorch 2.x .pt ZIP archives into strict RFC-compliant ZIP_STORED format.

    Strips non-standard Local File Header alignment padding ('FB' extra fields) that causes
    PHP libzip ZipArchive::CHECKCONS to reject valid PyTorch checkpoints with ZIP_ER_INCONS.
    """
    if not file_path or not os.path.exists(file_path) or not zipfile.is_zipfile(file_path):
        return False
    try:
        with zipfile.ZipFile(file_path, "r") as zin:
            infos = zin.infolist()
            if not infos:
                return False
            needs_repack = False
            expected_offset = 0
            for info in infos:
                if info.extra or (info.flag_bits & 0x08) or info.header_offset != expected_offset:
                    needs_repack = True
                    break
                expected_offset = info.header_offset + 30 + len(info.filename.encode("utf-8")) + info.compress_size
            if not needs_repack:
                with open(file_path, "rb") as fh:
                    for info in infos:
                        fh.seek(info.header_offset + 26)
                        hdr_lens = fh.read(4)
                        if len(hdr_lens) < 4:
                            needs_repack = True
                            break
                        fn_len, ex_len = struct.unpack("<HH", hdr_lens)
                        if ex_len != 0 or fn_len != len(info.filename.encode("utf-8")):
                            needs_repack = True
                            break
            if not needs_repack:
                return True

            tmp_zip = f"{file_path}.canon.{os.getpid()}.{time.time_ns()}"
            try:
                with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zout:
                    for info in infos:
                        clean_info = zipfile.ZipInfo(filename=info.filename, date_time=(1980, 1, 1, 0, 0, 0))
                        clean_info.compress_type = zipfile.ZIP_STORED
                        force_z64 = info.file_size >= 0x7FFFFFFF
                        with zin.open(info, "r") as src_f, zout.open(clean_info, "w", force_zip64=force_z64) as dst_f:
                            shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
                if zipfile.is_zipfile(tmp_zip):
                    os.replace(tmp_zip, file_path)
                    return True
            finally:
                if os.path.exists(tmp_zip):
                    try:
                        os.remove(tmp_zip)
                    except OSError:
                        pass
    except Exception:
        return False
    return False


def _upload_single_chunk(
    upload_url: str,
    sync_token: str,
    upload_id: str,
    target_type: str,
    chunk_idx: int,
    total_chunks: int,
    step: int,
    loss: float,
    node_name: str,
    model: Optional[str],
    file_path: str,
    offset: int,
    length: int,
) -> int:
    """Reads a chunk slice at offset and uploads via multipart/form-data with idempotent retry."""
    with open(file_path, "rb") as f:
        f.seek(offset)
        chunk_data = f.read(length)

    boundary = f"----WebKitFormBoundary{os.urandom(8).hex()}"
    body = []

    form_fields = [
        ("action", "upload_chunk"),
        ("upload_id", upload_id),
        ("type", target_type),
        ("chunk_index", str(chunk_idx)),
        ("total_chunks", str(total_chunks)),
        ("step", str(step)),
        ("loss", f"{loss:.6f}"),
        ("source", node_name),
    ]
    if model:
        form_fields.append(("model", str(model)))

    for k, v in form_fields:
        body.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))

    body.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"chunk\"; filename=\"chunk_{chunk_idx}.bin\"\r\n"
        f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
    )
    body.append(chunk_data)
    body.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    payload = b"".join(body)
    req = urllib.request.Request(
        upload_url,
        data=payload,
        headers=_build_sync_headers(sync_token, {"Content-Type": f"multipart/form-data; boundary={boundary}"}),
        method="POST",
    )

    for attempt in range(4):
        try:
            with _safe_urlopen(req, timeout=90) as resp:
                res_data = json.loads(resp.read().decode("utf-8"))
                status = res_data.get("status")
                if status not in ("chunk_saved", "complete", "completed", "already_completed", "in_progress"):
                    raise RuntimeError(f"Server rejected chunk {chunk_idx}: {res_data}")
                return len(chunk_data)
        except urllib.error.HTTPError as he:
            err_detail = ""
            try:
                err_detail = f": {he.read().decode('utf-8', errors='ignore')}"
            except Exception:
                pass
            if attempt == 3:
                raise RuntimeError(f"HTTP {he.code} {he.reason}{err_detail}") from he
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            if attempt == 3:
                raise e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to upload chunk {chunk_idx} after 4 attempts")


def push_checkpoint(
    file_path: str,
    step: int,
    loss: float,
    target_type: str = "latest",
    model: Optional[str] = None,
    source_node: Optional[str] = None,
    url: Optional[str] = None,
    token: Optional[str] = None,
    chunk_size_mb: int = 15,
    num_workers: int = 1,
) -> bool:
    """
    Uploads a checkpoint to bioflo.in using reliable sequential chunked streaming for a specific model tier.
    Sequential chunk delivery (0, 1, ..., N-1) eliminates out-of-order 400 race conditions on the server,
    bypasses Cloudflare payload limits, and ensures zero timeouts. Default chunk size is 15 MB to safely
    comply with PHP post_max_size (32MB) and upload_max_filesize (30MB) restrictions across all hosting environments.
    """
    if not os.path.exists(file_path):
        print(f"⚠️ [cloud_sync] Cannot push: {file_path} not found.")
        return False

    # Ensure any float32 tensors are converted to bare bfloat16 before chunking and uploading (fail closed)
    if file_path.endswith(".pt") and not _ensure_bfloat16_checkpoint(file_path):
        print(f"⚠️ [cloud_sync] Pre-upload bare bfloat16 check failed for {file_path}. Aborting push.")
        if ".upload." in file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        return False

    # Pre-upload archive verification & canonicalization:
    # Ensure strict RFC ZIP_STORED layout (no PyTorch LFH 'FB' extra-field mismatch with libzip CHECKCONS)
    if file_path.endswith(".pt") and zipfile.is_zipfile(file_path):
        _canonicalize_pt_zip(file_path)

    if not zipfile.is_zipfile(file_path):
        print(f"⚠️ [cloud_sync] Pre-upload verification failed: {file_path} is not a valid zip archive. Aborting push.")
        if ".upload." in file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass
        return False

    model = normalize_model_name(model)
    slot_key = f"{model}_{target_type}" if model else target_type

    global _LAST_BEST_UPLOAD_TIME

    def _discard_staged_upload() -> None:
        if ".upload." in file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass

    with _UPLOAD_LOCK:
        now = time.time()
        if target_type == "best":
            last_slot_best = _LAST_BEST_UPLOAD_TIMES.get(slot_key, 0.0)
            elapsed = now - last_slot_best
            if elapsed < _BEST_COOLDOWN_SECONDS and _IN_FLIGHT_UPLOADS.get(slot_key) != step:
                _discard_staged_upload()
                return False

        # The server assembles chunks by model/slot. Concurrent uploads to the
        # same slot (including duplicate saves of the same step) can interleave
        # their part files and produce "out-of-order chunk" failures.
        if slot_key in _IN_FLIGHT_UPLOADS:
            active_step = _IN_FLIGHT_UPLOADS[slot_key]
            print(f"⏭️ [cloud_sync] Skipping duplicate {slot_key} upload at Step {step:,}; Step {active_step:,} is still in flight.")
            _discard_staged_upload()
            return False

        _IN_FLIGHT_UPLOADS[slot_key] = step
        _IN_FLIGHT_UPLOAD_TIMES[slot_key] = now
        if target_type == "best":
            _LAST_BEST_UPLOAD_TIME = now
            _LAST_BEST_UPLOAD_TIMES[slot_key] = now

    sync_url = url or DEFAULT_URL
    sync_token = get_sync_token(token)
    model = normalize_model_name(model)
    node_name = source_node or detect_source_environment()

    file_size = os.path.getsize(file_path)
    chunk_size = chunk_size_mb * 1024 * 1024
    total_chunks = max(1, (file_size + chunk_size - 1) // chunk_size)

    model_label = f"[{model}] " if model else ""
    print(f"\n🌐 [cloud_sync] Mirroring {model_label}{target_type}.pt (Step {step:,}, Loss {loss:.4f}) "
          f"to {sync_url} across {total_chunks} chunk(s)...")

    upload_id = uuid.uuid4().hex[:12]
    t0 = time.time()
    try:
        chunk_ranges = []
        offset = 0
        for idx in range(total_chunks):
            length = min(chunk_size, file_size - offset)
            chunk_ranges.append((idx, offset, length))
            offset += length

        uploaded_bytes = 0
        for idx, off, lg in chunk_ranges:
            chunk_query = {
                "action": "upload_chunk",
                "upload_id": upload_id,
                "type": target_type,
                "chunk_index": str(idx),
                "total_chunks": str(total_chunks),
                "step": str(step),
                "loss": f"{loss:.6f}",
                "source": node_name,
            }
            if model:
                chunk_query["model"] = str(model)
            chunk_url = f"{sync_url}?{urllib.parse.urlencode(chunk_query)}"

            bytes_sent = _upload_single_chunk(
                chunk_url,
                sync_token,
                upload_id,
                target_type,
                idx,
                total_chunks,
                step,
                loss,
                node_name,
                model,
                file_path,
                off,
                lg,
            )
            uploaded_bytes += bytes_sent
            pct = (uploaded_bytes / max(file_size, 1)) * 100
            speed = (uploaded_bytes / 1e6) / max(time.time() - t0, 0.1)
            print(f"\r  Uploading: {uploaded_bytes / 1e6:.1f} / {file_size / 1e6:.1f} MB "
                  f"({pct:.1f}%) | {speed:.1f} MB/s", end="", flush=True)

        dt = time.time() - t0
        sz_mb = file_size / 1e6
        speed_mb_s = sz_mb / max(dt, 0.01)
        print(f"\n✅ [cloud_sync] Successfully mirrored {model_label}{target_type}.pt ({sz_mb:.1f} MB in {dt:.1f}s | {speed_mb_s:.1f} MB/s) to bioflo.in")
        return True
    except Exception as e:
        print(f"\n⚠️ [cloud_sync] Upload failed for {model_label}{target_type}.pt: {e}")
        return False
    finally:
        with _UPLOAD_LOCK:
            _IN_FLIGHT_UPLOADS.pop(slot_key, None)
            _IN_FLIGHT_UPLOAD_TIMES.pop(slot_key, None)
        if ".upload." in file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass


def push_checkpoint_async(
    file_path: str,
    step: int,
    loss: float,
    target_type: str = "latest",
    model: Optional[str] = None,
    source_node: Optional[str] = None,
    url: Optional[str] = None,
    token: Optional[str] = None,
    chunk_size_mb: int = 15,
) -> threading.Thread:
    """Non-blocking background thread upload so training compute never stalls."""
    thread = threading.Thread(
        target=push_checkpoint,
        kwargs={
            "file_path": file_path,
            "step": step,
            "loss": loss,
            "target_type": target_type,
            "model": model,
            "source_node": source_node,
            "url": url,
            "token": token,
            "chunk_size_mb": chunk_size_mb,
        },
        daemon=True,
        name=f"cloud_sync_upload_{model or 'default'}_{target_type}_{step}",
    )
    with _UPLOAD_LOCK:
        _ACTIVE_UPLOAD_THREADS.append(thread)
    thread.start()
    return thread


def notify_training_start(
    step: int = 0,
    model: Optional[str] = None,
    source_node: Optional[str] = None,
    hours: float = 8.5,
    message: Optional[str] = None,
    url: Optional[str] = None,
    token: Optional[str] = None,
) -> bool:
    """Notifies the central hub on bioflo.in that training has started."""
    sync_url = url or DEFAULT_URL
    sync_token = get_sync_token(token)
    model = normalize_model_name(model)
    node_name = source_node or detect_source_environment()
    model_name = model or "v5_small"
    msg = message or f"🚀 CerebroSpheroid {model_name} training active on {node_name}"

    form_body = urllib.parse.urlencode({
        "action": "notify",
        "model": model_name,
        "source": node_name,
        "step": str(step),
        "hours": str(hours),
        "message": msg,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{sync_url}?action=notify",
        data=form_body,
        headers=_build_sync_headers(sync_token, {"Content-Type": "application/x-www-form-urlencoded"}),
        method="POST",
    )
    try:
        with _safe_urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return bool(data.get("success", False))
    except Exception as e:
        print(f"⚠️ [cloud_sync] Could not send start notification: {e}")
        return False


def fetch_remote_hardware_config(
    model: str,
    device_signature: str,
    url: Optional[str] = None,
    token: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Retrieves cached optimal batch size, remat, and throughput config for hardware from bioflo.in."""
    sync_url = url or DEFAULT_URL
    sync_token = get_sync_token(token)
    clean_model = normalize_model_name(model) or model

    req_url = (
        f"{sync_url}?action=get_config"
        f"&model={urllib.parse.quote(str(clean_model))}"
        f"&device={urllib.parse.quote(device_signature)}"
    )
    req = urllib.request.Request(
        req_url,
        headers=_build_sync_headers(sync_token),
    )
    try:
        with _safe_urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("status") == "found" and "config" in data:
                return data["config"]
    except Exception as e:
        print(f"ℹ️ [cloud_sync] Could not retrieve cached hardware config from {sync_url}: {e}")
    return None


def push_remote_hardware_config(
    model: str,
    device_signature: str,
    config: Dict[str, Any],
    source_node: Optional[str] = None,
    url: Optional[str] = None,
    token: Optional[str] = None,
) -> bool:
    """Uploads benchmarked optimal hyperparameters to bioflo.in for zero-delay reuse."""
    sync_url = url or DEFAULT_URL
    sync_token = get_sync_token(token)
    clean_model = normalize_model_name(model) or model
    source = source_node or detect_source_environment()

    payload = {
        "action": "save_config",
        "model": clean_model,
        "device": device_signature,
        "batch_size": int(config.get("batch_size", 16)),
        "remat": bool(config.get("remat", True)),
        "seq_len": int(config.get("seq_len", 256)),
        "dtype": str(config.get("dtype", "auto")),
        "tok_per_sec": float(config.get("tok_per_sec", 0.0)),
        "step_ms": float(config.get("step_ms", 0.0)),
        "vram_gb": float(config.get("vram_gb", 0.0)),
        "vram_utilization_pct": float(config.get("vram_utilization_pct", 0.0)),
        "source": source,
    }

    try:
        req_data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{sync_url}?action=save_config",
            data=req_data,
            headers=_build_sync_headers(sync_token, {"Content-Type": "application/json"}),
            method="POST",
        )
        with _safe_urlopen(req, timeout=15) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            return bool(res.get("success", False))
    except Exception as e:
        print(f"⚠️ [cloud_sync] Failed to save hardware config to {sync_url}: {e}")
        return False


def push_remote_loss_history(
    model: str,
    records: List[Any],
    url: Optional[str] = None,
    token: Optional[str] = None,
) -> bool:
    """Uploads/syncs loss records over time to bioflo.in website data repository."""
    sync_url = url or DEFAULT_URL
    sync_token = get_sync_token(token)
    clean_model = normalize_model_name(model) or model

    serialized = []
    for r in records:
        if hasattr(r, "to_dict"):
            serialized.append(r.to_dict())
        elif isinstance(r, dict):
            serialized.append(r)

    payload = {
        "action": "save_loss_history",
        "model": clean_model,
        "records": serialized,
    }

    try:
        req_data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{sync_url}?action=save_loss_history",
            data=req_data,
            headers=_build_sync_headers(sync_token, {"Content-Type": "application/json"}),
            method="POST",
        )
        with _safe_urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return bool(data.get("success", False))
    except Exception as e:
        print(f"ℹ️ [cloud_sync] Could not sync loss history to {sync_url}: {e}")
        return False


def fetch_remote_loss_history(
    model: str,
    url: Optional[str] = None,
    token: Optional[str] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Retrieves recorded training loss progression over time from bioflo.in website data repository."""
    sync_url = url or DEFAULT_URL
    sync_token = get_sync_token(token)
    clean_model = normalize_model_name(model) or model

    req_url = f"{sync_url}?action=get_loss_history&model={urllib.parse.quote(str(clean_model))}"
    req = urllib.request.Request(
        req_url,
        headers=_build_sync_headers(sync_token),
    )
    try:
        with _safe_urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("status") == "found" and "records" in data:
                return data["records"]
    except Exception as e:
        print(f"ℹ️ [cloud_sync] Could not retrieve remote loss history from {sync_url}: {e}")
    return None


def push_remote_token_tracker(
    model: str,
    cumulative_tokens: int,
    target_tokens: int = 200_000_000_000,
    tokens_by_dataset: Optional[Dict[str, int]] = None,
    effective_batch_size: int = 256,
    step: int = 0,
    loss: float = 0.0,
    tok_per_sec: float = 0.0,
    run_id: Optional[str] = None,
    force_reset: bool = False,
    url: Optional[str] = None,
    token: Optional[str] = None,
) -> bool:
    """
    Pushes real-time token ingestion counters and per-dataset breakdowns to bioflo.in,
    strictly linking token telemetry to both model tier and unique run ID.
    """
    clean_model = normalize_model_name(model) or model
    sync_url = url or DEFAULT_URL
    sync_token = get_sync_token(token)

    payload = {
        "action": "save_tokens",
        "model": clean_model,
        "run_id": str(run_id) if run_id else "default",
        "cumulative_tokens": int(cumulative_tokens),
        "target_tokens": int(target_tokens),
        "tokens_by_dataset": tokens_by_dataset or {},
        "effective_batch_size": int(effective_batch_size),
        "step": int(step),
        "loss": float(loss),
        "tok_per_sec": float(tok_per_sec),
        "timestamp": time.time(),
        "source": detect_source_environment(),
        "force_reset": bool(force_reset),
    }

    try:
        req_data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{sync_url}?action=save_tokens",
            data=req_data,
            headers=_build_sync_headers(sync_token, {"Content-Type": "application/json"}),
            method="POST",
        )
        with _safe_urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return bool(data.get("success", False))
    except Exception:
        return False


_TELEMETRY_QUEUE: queue.Queue = queue.Queue(maxsize=64)
_TELEMETRY_WORKER_STARTED = False
_TELEMETRY_LOCK = threading.Lock()


def _telemetry_worker_loop() -> None:
    while True:
        fn, kwargs = _TELEMETRY_QUEUE.get()
        try:
            fn(**kwargs)
        except Exception:
            pass
        finally:
            _TELEMETRY_QUEUE.task_done()


def _enqueue_telemetry(fn, **kwargs) -> None:
    global _TELEMETRY_WORKER_STARTED
    with _TELEMETRY_LOCK:
        if not _TELEMETRY_WORKER_STARTED:
            t = threading.Thread(target=_telemetry_worker_loop, daemon=True, name="CerebroTelemetrySync")
            t.start()
            _TELEMETRY_WORKER_STARTED = True
    try:
        _TELEMETRY_QUEUE.put_nowait((fn, kwargs))
    except queue.Full:
        # Drop oldest stale telemetry item so training never blocks on slow network
        try:
            _TELEMETRY_QUEUE.get_nowait()
            _TELEMETRY_QUEUE.task_done()
        except queue.Empty:
            pass
        try:
            _TELEMETRY_QUEUE.put_nowait((fn, kwargs))
        except queue.Full:
            pass


def push_remote_loss_history_async(**kwargs) -> None:
    """Non-blocking background enqueue of push_remote_loss_history."""
    _enqueue_telemetry(push_remote_loss_history, **kwargs)


def push_remote_token_tracker_async(**kwargs) -> None:
    """Non-blocking background enqueue of push_remote_token_tracker."""
    _enqueue_telemetry(push_remote_token_tracker, **kwargs)


def wait_for_telemetry_uploads(timeout: float = 10.0) -> None:
    """Best-effort wait for queued background telemetry requests to finish on shutdown."""
    deadline = time.time() + max(0.0, float(timeout))
    while not _TELEMETRY_QUEUE.empty() and time.time() < deadline:
        time.sleep(0.05)


def fetch_remote_token_tracker(
    model: str,
    run_id: Optional[str] = None,
    url: Optional[str] = None,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Retrieves current token ingestion metrics and per-dataset counts from bioflo.in for a specific model and run.
    """
    clean_model = normalize_model_name(model) or model
    sync_url = url or DEFAULT_URL
    sync_token = get_sync_token(token)

    req_url = f"{sync_url}?action=get_tokens&model={urllib.parse.quote(str(clean_model))}"
    if run_id:
        req_url += f"&run_id={urllib.parse.quote(str(run_id))}"
    req = urllib.request.Request(
        req_url,
        headers=_build_sync_headers(sync_token),
    )
    try:
        with _safe_urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("data", {})
    except Exception:
        return {}


def clear_remote_tokens(
    model: Optional[str] = None,
    run_id: Optional[str] = None,
    clear_checkpoints: bool = False,
    url: Optional[str] = None,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Clears remote token counts, loss history, and optionally checkpoints for a model and run on bioflo.in."""
    clean_model = normalize_model_name(model) if model else ""
    sync_url = url or DEFAULT_URL
    sync_token = get_sync_token(token)

    params: Dict[str, str] = {"action": "clear"}
    if clean_model:
        params["model"] = clean_model
    else:
        params["all"] = "true"
    if run_id:
        params["run_id"] = str(run_id)
    if clear_checkpoints:
        params["checkpoints"] = "true"

    req = urllib.request.Request(
        f"{sync_url}?action=clear",
        data=urllib.parse.urlencode(params).encode("utf-8"),
        headers=_build_sync_headers(sync_token, {"Content-Type": "application/x-www-form-urlencoded"}),
        method="POST",
    )
    try:
        with _safe_urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"⚠️ [cloud_sync] Could not clear tokens on {sync_url}: {e}")
        return {"success": False, "error": str(e)}
