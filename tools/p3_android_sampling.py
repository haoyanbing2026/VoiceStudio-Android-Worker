"""Manager-side diagnostic validator for A2.31.10 native execution receipts.

Run after canonical profile and task/lease/model identity validation.
Never use this function alone to enable Android production scheduling.
"""
import hashlib
import json
import math
import struct

BACKEND = "android_gguf"
CONTRACT = "qwen3-android-gguf-icl-v1"
POLICY = "backend_default_unmodified"
SHARED = ("temperature", "top_k", "top_p", "repetition_penalty")
KEYS = set(SHARED) | {"do_sample", "max_new_tokens"}
LANGUAGES = {"english": 2050, "german": 2053, "spanish": 2054,
             "french": 2061, "chinese": 2055, "japanese": 2058,
             "korean": 2064, "russian": 2069}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def number(value):
    require(type(value) in (int, float) and math.isfinite(value), "Invalid sampling number")
    return value

def f32(value):
    return struct.pack("!f", number(value))

def exact(actual, expected):
    return type(actual) is type(expected) and actual == expected

def same_parameters(actual, expected):
    return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
        (type(actual[k]) in (int, float) and actual[k] == v)
        if k in ("temperature", "top_p", "repetition_penalty") else exact(actual[k], v)
        for k, v in expected.items())

def validate_android_receipt(cfg, attempt_no, result, *, expected_profile, expected_hash, text):
    """Validate the native execution contract; success is diagnostic only."""
    requested = cfg["sampling_parameters"]
    require(isinstance(requested, dict) and set(requested) == KEYS, "Invalid requested fields")
    require(type(requested["do_sample"]) is bool, "Invalid do_sample")
    require(0 < number(requested["temperature"]) <= 2, "Invalid temperature")
    require(0 < number(requested["top_p"]) <= 1, "Invalid top_p")
    require(0.5 <= number(requested["repetition_penalty"]) <= 2, "Invalid repetition penalty")
    for key, low, high in (("top_k", 0, 500), ("max_new_tokens", 1, 32768)):
        require(type(requested[key]) is int and low <= requested[key] <= high, "Invalid " + key)
    require(expected_profile in ("D1", "D4", "CUSTOM"), "Invalid profile")
    if expected_profile != "CUSTOM":
        require(requested == dict(do_sample=True, temperature=1.10 if expected_profile == "D1" else 1.05,
            top_k=50, top_p=1.0, repetition_penalty=1.05 if expected_profile == "D1" else 1.0,
            max_new_tokens=8192), "Fixed profile mismatch")
    canonical = json.dumps(dict(parameters=requested, profile_id=expected_profile,
        schema="voicestudio-qwen3-sampling-v1", subtalker_policy=POLICY),
        sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(hashlib.sha256(canonical.encode("utf-8")).hexdigest() == expected_hash, "Canonical hash mismatch")
    require(isinstance(text, str) and bool(text.strip()), "Empty task text")
    require(result.get("backend") == BACKEND and result.get("sampling_profile") == expected_profile
        and result.get("sampling_parameters_sha256") == expected_hash
        and same_parameters(result.get("sampling_parameters_requested"), requested)
        and result.get("sampling_execution_contract") == CONTRACT
        and result.get("sampling_execution_budget_unit") == "audio_frames"
        and result.get("subtalker_policy") == POLICY
        and result.get("runtime_application_verified") is True
        and result.get("seed_applied") is True and result.get("termination") == "EOS"
        and result.get("production_qualified") is False
        and result.get("subtalker_policy_native_equivalent") is False
        and result.get("sampling_parameters_unsupported") == {}, "Android execution identity mismatch")
    applied = result.get("sampling_parameters_applied")
    evidence = result.get("native_sampling_evidence")
    jni = result.get("sampling_parameters_submitted_jni")
    predictor = result.get("sampling_execution_predictor")
    require(all(isinstance(x, dict) for x in (applied, evidence, jni, predictor)), "Missing native evidence")
    effective = dict(requested)
    if not requested["do_sample"]:
        effective["temperature"] = 0.0
    require(same_parameters(applied, effective), "Applied parameters mismatch")
    for key in ("temperature", "top_p", "repetition_penalty"):
        require(f32(evidence.get(key)) == f32(effective[key]) == f32(jni.get(key)), "Native mismatch: " + key)
    require(exact(evidence.get("top_k"), effective["top_k"]) and exact(jni.get("top_k"), effective["top_k"]), "Native top_k mismatch")
    budget = requested["max_new_tokens"]
    require(exact(evidence.get("max_audio_frames"), budget) and exact(jni.get("max_audio_tokens"), budget), "Frame budget mismatch")
    require(evidence.get("sampling_enabled") is requested["do_sample"]
        and evidence.get("predictor_uses_shared_sampling") is False, "Sampling mode mismatch")
    require(set(predictor) == {"temperature", "top_k", "top_p"}, "Predictor fields mismatch")
    for key, expected in (("temperature", 0.9), ("top_k", 50), ("top_p", 1.0)):
        native = evidence.get("predictor_" + key)
        reported = predictor.get(key)
        require((exact(native, expected) and exact(reported, expected)) if key == "top_k"
            else f32(native) == f32(expected) == f32(reported), "Predictor mismatch: " + key)
    seeds = cfg.get("attempt_seeds")
    if seeds is None:
        seeds = [cfg.get("seed")]
    require(isinstance(seeds, list) and type(attempt_no) is int and 1 <= attempt_no <= len(seeds), "Invalid attempt number")
    seed = seeds[attempt_no - 1]
    require(type(seed) is int and 0 <= seed <= 2**63 - 1, "Invalid attempt seed")
    require(all(exact(x, seed) for x in (result.get("seed"), result.get("seed_requested"), jni.get("seed")))
        and evidence.get("seed_requested") == str(seed)
        and evidence.get("seed_resolved") == str(seed), "Android seed mismatch")
    language = LANGUAGES.get(cfg["language"].strip().lower())
    require(language is not None and exact(evidence.get("language_id"), language)
        and exact(jni.get("language_id"), language), "Android language mismatch")
    return True
