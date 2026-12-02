#!/usr/bin/env python3
"""Safely patch the pinned P3 Manager snapshot for Android Worker qualification.

This script is dry-run by default. It refuses to patch a source file whose
SHA256 differs from the exact 2026-12-01 handoff baseline.
"""
from __future__ import annotations
import argparse
import ast
import datetime as dt
import hashlib
import os
from pathlib import Path
import tempfile

EXPECTED_SOURCE_SHA256 = "53a034eb18e74b10127656b3afeed88cff4885c2633cc8a2ce93d502eac9506e"
EXPECTED_PATCHED_SHA256 = "e3817133501fc9408d64596e6e93b9e42981de003c7ddd6692d3a43865e2a7d6"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def apply_transform(source: str) -> str:
    replacements = [
        (
            "from voicestudio_sampling_profiles import validate_sampling_parameters, sampling_profile_hash\n",
            "from voicestudio_sampling_profiles import validate_sampling_parameters, sampling_profile_hash\n\n"
            "ANDROID_BACKEND = 'qwen3_tts_cpp'\n"
            "ANDROID_PLATFORM = 'android-arm64'\n"
            "ANDROID_SAMPLING_CONTRACT = 'voicestudio-qwen3-android-native-v1'\n"
            "ANDROID_MODEL_PREFIX = 'qwen3-tts-0.6b-base-'\n",
        ),
        (
            'if sum(bool(cfg.get(key)) for key in ("require_winhost", "require_mac", "require_huawei", "require_surface")) > 1:',
            'if sum(bool(cfg.get(key)) for key in ("require_winhost", "require_mac", "require_huawei", "require_surface", "require_android")) > 1:',
        ),
        (
            '''    surface_family = is_surface_worker(role, profile)
    surface = (surface_family and node_id == SURFACE_NODE_ID
               and profile.get("sampling_contract") == SURFACE_SAMPLING_CONTRACT)
    if config.get("require_winhost"):
''',
            '''    surface_family = is_surface_worker(role, profile)
    surface = (surface_family and node_id == SURFACE_NODE_ID
               and profile.get("sampling_contract") == SURFACE_SAMPLING_CONTRACT)
    fingerprint = str(profile.get("model_fingerprint", "")).lower()
    android = (
        role == "worker"
        and backend == ANDROID_BACKEND
        and profile.get("platform") == ANDROID_PLATFORM
        and profile.get("sampling_contract") == ANDROID_SAMPLING_CONTRACT
        and str(profile.get("model_id", "")).startswith(ANDROID_MODEL_PREFIX)
        and bool(profile.get("worker_version"))
        and len(fingerprint) == 64
        and all(ch in "0123456789abcdef" for ch in fingerprint)
    )
    if config.get("require_winhost"):
''',
        ),
        (
            '''    if config.get("require_surface"):
        return surface
    sampling_profile = config.get("sampling_profile")
''',
            '''    if config.get("require_surface"):
        return surface
    if config.get("require_android"):
        return android and bool(config.get("sampling_profile"))
    sampling_profile = config.get("sampling_profile")
''',
        ),
        (
            '''    if sampling_profile and backend == "mlx_audio":
        return mac
    return sampling_profile != "CUSTOM" or winhost
''',
            '''    if sampling_profile and backend == "mlx_audio":
        return mac
    if sampling_profile and android:
        return True
    return sampling_profile != "CUSTOM" or winhost
''',
        ),
        (
            '''    elif backend == "mlx_audio":
        validate_mlx_sampling_receipt(profile_id, requested, applied, unsupported,
                                      result.get("sampling_contract"))
    else:
''',
            '''    elif backend == "mlx_audio":
        validate_mlx_sampling_receipt(profile_id, requested, applied, unsupported,
                                      result.get("sampling_contract"))
    elif backend == ANDROID_BACKEND:
        if (result.get("sampling_contract") != ANDROID_SAMPLING_CONTRACT
                or applied != requested or unsupported):
            raise ValueError("Android Native Worker result does not certify all six sampling parameters")
    else:
''',
        ),
        (
            '''            if (existing is None and role=='worker' and
                    profile.get('backend')=='pytorch' and
                    profile.get('platform')=='linux-aarch64-wsl2' and
                    profile.get('model_id')=='surface-qwen3-tts-0.6b-cpu-arm64'):
                c.execute('INSERT OR IGNORE INTO p3_node_policy(node_id,enabled) VALUES(?,0)',(node_id,))
''',
            '''            if (existing is None and role=='worker' and
                    profile.get('backend')=='pytorch' and
                    profile.get('platform')=='linux-aarch64-wsl2' and
                    profile.get('model_id')=='surface-qwen3-tts-0.6b-cpu-arm64'):
                c.execute('INSERT OR IGNORE INTO p3_node_policy(node_id,enabled) VALUES(?,0)',(node_id,))
            # New Android nodes start disabled until explicit operator approval.
            if (existing is None and role=='worker' and
                    profile.get('backend')==ANDROID_BACKEND and
                    profile.get('platform')==ANDROID_PLATFORM and
                    profile.get('sampling_contract')==ANDROID_SAMPLING_CONTRACT):
                c.execute('INSERT OR IGNORE INTO p3_node_policy(node_id,enabled) VALUES(?,0)',(node_id,))
''',
        ),
    ]
    result = source
    for old, new in replacements:
        if old not in result:
            raise RuntimeError("Pinned source anchor not found; no file was changed")
        result = result.replace(old, new, 1)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, help="Path to p3_execution_control.py")
    parser.add_argument("--apply", action="store_true", help="Write changes; without this flag only verify/dry-run")
    args = parser.parse_args()
    target = Path(args.target).expanduser().resolve()
    if not target.is_file():
        raise SystemExit(f"Target not found: {target}")
    original_bytes = target.read_bytes()
    normalized_bytes = original_bytes.replace(b"\\r\\n", b"\\n")
    original_hash = sha256(normalized_bytes)
    if original_hash == EXPECTED_PATCHED_SHA256:
        print("Already patched; no change required.")
        return 0
    if original_hash != EXPECTED_SOURCE_SHA256:
        raise SystemExit(
            "Refusing to patch: source SHA256 does not match the pinned handoff baseline.\n"
            f"Expected: {EXPECTED_SOURCE_SHA256}\nActual:   {original_hash}\n"
            "Reconcile the Manager source version before applying this patch."
        )
    encoding = "utf-8-sig" if original_bytes.startswith(b"\xef\xbb\xbf") else "utf-8"
    source = normalized_bytes.decode(encoding)
    patched = apply_transform(source)
    ast.parse(patched, filename=str(target))
    patched_bytes = patched.encode(encoding)
    patched_hash = sha256(patched_bytes)
    if patched_hash != EXPECTED_PATCHED_SHA256:
        raise SystemExit(f"Patched source hash mismatch: {patched_hash}")
    print(f"Target: {target}")
    print(f"Original SHA256: {original_hash}")
    print(f"Patched SHA256:  {patched_hash}")
    print("Python syntax check: PASS")
    if not args.apply:
        print("DRY RUN ONLY. No file was changed. Add --apply after review.")
        return 0
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = target.with_name(target.name + ".backup-" + stamp)
    backup.write_bytes(original_bytes)
    fd, temp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(patched_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, target)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    print(f"Backup: {backup}")
    print("Manager source patched. Production service has NOT been restarted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
