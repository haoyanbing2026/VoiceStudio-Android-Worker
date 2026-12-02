"""Staged Android-specific P3 receipt validator; not installed on Manager.

Call only after canonical profile validation and explicit backend/model
qualification. Existing PyTorch and MLX validation remains unchanged.
"""
import math
import struct

BACKEND = "android_gguf"
SHARED = ("temperature", "top_k", "top_p", "repetition_penalty")

def f32(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Invalid sampling number")
    return struct.pack("!f", value)

def validate_android_receipt(cfg, attempt_no, result, *, expected_profile, expected_hash, text):
    """Validate diagnostic evidence without granting production qualification."""
    requested = cfg["sampling_parameters"]
    if (result.get("backend") != BACKEND
            or result.get("sampling_profile") != expected_profile
            or result.get("sampling_parameters_sha256") != expected_hash
            or result.get("sampling_parameters_requested") != requested
            or result.get("runtime_application_verified") is not True
            or result.get("seed_applied") is not True
            or result.get("termination") != "EOS"):
        raise ValueError("Android sampling identity mismatch")
    applied = result["sampling_parameters_applied"]
    evidence = result["native_sampling_evidence"]
    unsupported = result["sampling_parameters_unsupported"]
    if set(applied) != set(SHARED) | {"max_audio_frames"}:
        raise ValueError("Unexpected Android applied parameter fields")
    if set(unsupported) != {"do_sample", "max_new_tokens"}:
        raise ValueError("Unexpected Android parameter mapping")
    for key in SHARED:
        if applied[key] != requested[key] or f32(evidence[key]) != f32(requested[key]):
            raise ValueError("Android sampling parameter mismatch: " + key)
    expected_frames = min(8192, max(360, (len(text) + 15) * 12))
    if applied["max_audio_frames"] != expected_frames or evidence["max_audio_frames"] != expected_frames:
        raise ValueError("Android audio frame budget mismatch")
    seeds = cfg.get("attempt_seeds") or [cfg.get("seed")]
    if not 1 <= attempt_no <= len(seeds):
        raise ValueError("Invalid attempt number")
    seed = seeds[attempt_no - 1]
    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid attempt seed")
    if (result.get("seed") != seed or result.get("seed_requested") != seed
            or evidence.get("seed_requested") != str(seed)
            or evidence.get("seed_resolved") != str(seed)):
        raise ValueError("Android seed mismatch")
    languages = {"english": 2050, "german": 2053, "spanish": 2054,
                 "french": 2061, "chinese": 2055, "japanese": 2058,
                 "korean": 2064, "russian": 2069}
    language = languages.get(cfg["language"].strip().lower())
    if language is None or evidence.get("language_id") != language:
        raise ValueError("Android language mismatch")
    if (evidence.get("sampling_enabled") is not True
            or evidence.get("predictor_uses_shared_sampling") is not True
            or result.get("subtalker_policy_native_equivalent") is not False):
        raise ValueError("Android sampling semantics not certified")
    # This validator accepts evidence for qualification tests only.
    # A Manager production policy must separately approve the exact model/build.
    return True
