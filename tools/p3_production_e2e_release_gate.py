#!/usr/bin/env python3
"""Validate real Android -> Manager -> Windows import -> voiceover release evidence."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import wave
from pathlib import Path

SCHEMA = "voicestudio.p3.android.production-e2e.v1"
CONTRACT = "qwen3-android-gguf-icl-v1"
CASES = {
    "default_language_chinese": "accepted",
    "explicit_language": "accepted",
    "retry_seed": "accepted",
    "diagnostic_receipt_isolation": "rejected",
    "production_mode_disabled": "rejected",
    "abnormal_termination": "rejected",
    "seed_mismatch": "rejected",
    "language_mismatch": "rejected",
    "wav_hash_mismatch": "rejected",
}

class GateError(ValueError):
    pass

def need(ok, message):
    if not ok:
        raise GateError(message)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def file_at(root, value, label):
    need(isinstance(value, str) and value.strip(), label + ": missing path")
    p = Path(value)
    if not p.is_absolute():
        p = root / p
    p = p.resolve()
    need(p.is_file(), label + ": file not found: " + str(p))
    return p

def wav_info(path, label):
    try:
        with wave.open(str(path), "rb") as w:
            info = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
    except (wave.Error, EOFError) as e:
        raise GateError(label + ": invalid/truncated WAV: " + str(e)) from e
    channels, width, rate, frames = info
    need(channels >= 1 and width in (1, 2, 3, 4) and rate > 0 and frames > 0,
         label + ": invalid WAV stream metadata")
    return {"channels": channels, "sample_width_bytes": width, "sample_rate": rate,
            "frames": frames, "duration_seconds": frames / rate}

def validate_evidence(path):
    path = path.resolve()
    try:
        e = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as ex:
        raise GateError("Cannot read evidence JSON: " + str(ex)) from ex
    need(isinstance(e, dict) and e.get("schema") == SCHEMA, "Unsupported evidence schema")
    need(isinstance(e.get("run_id"), str) and e["run_id"].strip(), "Missing run_id")
    need(e.get("environment") in ("isolated_staging", "production"), "Invalid environment")
    need(e.get("receipt_origin") == "android-worker", "Receipt must originate from Android Worker")

    worker, manager = e.get("worker"), e.get("manager")
    need(isinstance(worker, dict) and isinstance(manager, dict), "Missing Worker/Manager identity")
    need(worker.get("node_id") == "android-worker-01", "Unexpected Worker node")
    need(worker.get("backend") == "android_gguf", "Unexpected Worker backend")
    need(worker.get("execution_contract") == CONTRACT, "Android execution contract mismatch")
    need(worker.get("production_qualified") is True, "Diagnostic-only Worker is not production qualified")
    need(manager.get("android_production_enabled") is True, "Manager Android production mode is disabled")

    tasks = e.get("tasks")
    need(isinstance(tasks, list) and tasks, "At least one real Android production task is required")
    ids, root = [], path.parent
    for i, t in enumerate(tasks):
        pfx = f"tasks[{i}]"
        need(isinstance(t, dict), pfx + ": invalid task record")
        tid = t.get("task_id")
        need(isinstance(tid, str) and tid.strip() and tid not in ids, pfx + ": missing/duplicate task_id")
        ids.append(tid)
        need(isinstance(t.get("attempt_id"), str) and t["attempt_id"], pfx + ": missing attempt_id")
        attempt, seeds = t.get("attempt_no"), t.get("attempt_seeds")
        need(type(attempt) is int and isinstance(seeds, list) and 1 <= attempt <= len(seeds),
             pfx + ": invalid attempt seed history")
        selected = seeds[attempt - 1]
        need(type(selected) is int and selected >= 0 and t.get("selected_seed") == selected,
             pfx + ": selected retry seed differs from attempt history")
        need(t.get("manager_status") == "completed", pfx + ": Manager task not completed: " + tid)
        need(t.get("manager_receipt_status") == "accepted", pfx + ": Manager did not accept receipt: " + tid)
        need(t.get("receipt_mode") == "production", pfx + ": diagnostic receipt cannot qualify: " + tid)
        text_hash, profile_hash = t.get("task_text_sha256"), t.get("sampling_parameters_sha256")
        for label, value in (("task_text_sha256", text_hash), ("sampling_parameters_sha256", profile_hash)):
            need(isinstance(value, str) and len(value) == 64 and
                 all(c in "0123456789abcdef" for c in value.lower()), pfx + ": invalid " + label)
        requested, resolved = t.get("requested_language"), t.get("resolved_language")
        if requested is None or requested == "":
            need(resolved == "Chinese", pfx + ": omitted language must default to Chinese")
        else:
            need(isinstance(requested, str) and isinstance(resolved, str) and
                 requested.strip().casefold() == resolved.strip().casefold(),
                 pfx + ": explicit language was not preserved")

        wav = file_at(root, t.get("wav_path"), pfx + " Android WAV")
        wav_hash = sha256(wav)
        need(wav_hash == t.get("wav_sha256"), pfx + ": Android WAV SHA-256 mismatch: " + tid)
        info = wav_info(wav, pfx + " Android WAV")
        if "sample_rate" in t:
            need(t["sample_rate"] == info["sample_rate"], pfx + ": WAV sample rate mismatch")
        if "frames" in t:
            need(t["frames"] == info["frames"], pfx + ": WAV frame count mismatch")

        imp = t.get("windows_engine_import")
        need(isinstance(imp, dict) and imp.get("status") == "passed",
             pfx + ": Windows engine import failed: " + tid)
        need(imp.get("task_id") == tid, pfx + ": engine import task_id mismatch")
        need(imp.get("task_text_sha256") == text_hash, pfx + ": original task text identity lost")
        need(imp.get("language") == resolved, pfx + ": engine import language mismatch")
        need(imp.get("seed") == selected, pfx + ": engine import retry seed mismatch")
        need(imp.get("sampling_parameters_sha256") == profile_hash, pfx + ": engine sampling profile mismatch")
        need(imp.get("wav_sha256") == wav_hash, pfx + ": engine imported different WAV")
        need(imp.get("sampling_validation") == "passed", pfx + ": engine sampling validation did not pass")

    merged = e.get("merged_output")
    need(isinstance(merged, dict) and merged.get("status") == "merged", "Windows merge did not complete")
    voiceover = file_at(root, merged.get("path"), "Merged voiceover.wav")
    need(voiceover.name.casefold() == "voiceover.wav", "Final output must be voiceover.wav")
    merged_hash = sha256(voiceover)
    need(merged_hash == merged.get("sha256"), "voiceover.wav SHA-256 mismatch")
    merged_info = wav_info(voiceover, "Merged voiceover.wav")
    need(merged.get("source_task_ids") == ids, "Merged source task provenance/order mismatch")

    cases = e.get("protocol_cases")
    need(isinstance(cases, list), "Missing protocol_cases")
    by_name = {}
    for case in cases:
        need(isinstance(case, dict) and isinstance(case.get("name"), str), "Invalid protocol case")
        need(case["name"] not in by_name, "Duplicate protocol case: " + case["name"])
        by_name[case["name"]] = case
    missing, extra = set(CASES) - set(by_name), set(by_name) - set(CASES)
    need(not missing, "Missing protocol cases: " + ", ".join(sorted(missing)))
    need(not extra, "Unknown protocol cases: " + ", ".join(sorted(extra)))
    for name, expected in CASES.items():
        c = by_name[name]
        need(c.get("status") == "passed" and c.get("observed_decision") == expected,
             "Protocol regression failed: " + name)
        need(isinstance(c.get("task_id"), str) and c["task_id"].strip(),
             "Protocol case missing task_id: " + name)
        if expected == "rejected":
            for field in ("stage", "error_code", "error_message"):
                need(isinstance(c.get(field), str) and c[field].strip(),
                     "Rejected case missing " + field + ": " + name)

    return {"run_id": e["run_id"], "task_ids": ids, "merged_path": str(voiceover),
            "merged_sha256": merged_hash,
            "merged_duration_seconds": round(merged_info["duration_seconds"], 3),
            "protocol_cases": len(by_name)}

def main():
    ap = argparse.ArgumentParser(description="Validate real Android receipt -> Manager -> Windows import -> voiceover.wav evidence")
    ap.add_argument("evidence_json", type=Path)
    args = ap.parse_args()
    try:
        result = validate_evidence(args.evidence_json)
    except GateError as ex:
        print("P3 ANDROID PRODUCTION RELEASE GATE: FAIL")
        print("Reason:", ex)
        return 1
    print("P3 ANDROID PRODUCTION RELEASE GATE: PASS")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
