#!/usr/bin/env python3
"""Validate mixed Android/Windows candidate registration -> human approval -> adoption evidence."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import wave
from pathlib import Path

SCHEMA = "voicestudio.p3.android.candidate-adoption-e2e.v1"
ANDROID_CONTRACT = "qwen3-android-gguf-icl-v1"
ENTRYPOINTS = (
    "manager_receive",
    "one_click_generation_import",
    "regenerate_candidate_registration",
    "manual_review_adoption",
)
REQUIRED_INPUTS = {
    "android_production",
    "original_task_text",
    "language",
    "seed",
    "sampling_parameters",
    "wav_sha256",
    "worker_receipt",
}
ENTRYPOINT_FLAGS = {
    "manager_receive": (
        "records_production_mode",
        "binds_original_task_text",
        "retains_worker_receipt",
    ),
    "one_click_generation_import": (
        "forwards_manager_production_mode",
        "forwards_original_task_text",
        "forwards_worker_receipt",
    ),
    "regenerate_candidate_registration": (
        "forwards_manager_production_mode",
        "forwards_original_task_text",
        "forwards_worker_receipt",
        "isolates_segment_failures",
        "retains_native_android_receipt",
    ),
    "manual_review_adoption": (
        "supports_android_gguf",
        "revalidates_sampling_receipt",
        "requires_human_approval",
        "retains_native_android_receipt",
    ),
}
CASES = {
    "android_production_disabled_rejected": "rejected",
    "android_seed_mismatch_rejected": "rejected",
    "android_diagnostic_receipt_rejected": "rejected",
    "windows_candidate_continues_after_android_rejection": "accepted",
    "duplicate_candidate_registration_deduplicated": "deduplicated",
}

class GateError(ValueError):
    pass

def need(ok, message):
    if not ok:
        raise GateError(message)

def is_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value.lower()
    )

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def file_at(root, value, label):
    need(isinstance(value, str) and value.strip(), label + ": missing path")
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    need(path.is_file(), label + ": file not found: " + str(path))
    return path

def inspect_wav(path, label):
    try:
        with wave.open(str(path), "rb") as wav:
            channels, width, rate, frames = (
                wav.getnchannels(), wav.getsampwidth(),
                wav.getframerate(), wav.getnframes()
            )
    except (wave.Error, EOFError) as exc:
        raise GateError(label + ": invalid/truncated WAV: " + str(exc)) from exc
    need(channels >= 1 and width in (1, 2, 3, 4) and rate > 0 and frames > 0,
         label + ": invalid WAV stream metadata")
    return {"sample_rate": rate, "frames": frames, "duration_seconds": frames / rate}

def validate_evidence(evidence_path):
    evidence_path = evidence_path.resolve()
    try:
        evidence = json.loads(evidence_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError("Cannot read evidence JSON: " + str(exc)) from exc

    need(isinstance(evidence, dict) and evidence.get("schema") == SCHEMA,
         "Unsupported candidate/adoption evidence schema")
    need(isinstance(evidence.get("run_id"), str) and evidence["run_id"].strip(),
         "Missing run_id")
    need(isinstance(evidence.get("batch_id"), str) and evidence["batch_id"].strip(),
         "Missing mixed batch_id")
    need(evidence.get("environment") in ("isolated_staging", "production"),
         "Invalid environment")
    root = evidence_path.parent

    entrypoints = evidence.get("entrypoints")
    need(isinstance(entrypoints, dict), "Missing four-entrypoint audit")
    validator_hashes = set()
    for name in ENTRYPOINTS:
        item = entrypoints.get(name)
        need(isinstance(item, dict), "Missing entrypoint: " + name)
        need(item.get("reviewed") is True, "Entrypoint not reviewed: " + name)
        validator_hash = item.get("shared_validator_sha256")
        need(is_hash(validator_hash), "Invalid shared validator hash: " + name)
        validator_hashes.add(validator_hash)
        supplied = item.get("required_inputs")
        need(isinstance(supplied, list) and REQUIRED_INPUTS.issubset(set(supplied)),
             "Required sampling/receipt inputs missing at entrypoint: " + name)
        expected_source = {
            "manager_receive": "manager_policy",
            "one_click_generation_import": "manager_confirmed",
            "regenerate_candidate_registration": "manager_confirmed",
            "manual_review_adoption": "candidate_receipt",
        }[name]
        need(item.get("android_production_source") == expected_source,
             "Android production-mode source is incorrect at entrypoint: " + name)
        for flag in ENTRYPOINT_FLAGS[name]:
            need(item.get(flag) is True,
                 "Required entrypoint behavior is not verified: " + name + "." + flag)
    need(len(validator_hashes) == 1,
         "The four entrypoints do not identify the same reviewed shared validator")

    allowlist = evidence.get("backend_allowlist")
    need(isinstance(allowlist, list), "Missing backend allowlist")
    need("android_gguf" in allowlist, "Formal-adoption backend allowlist omits android_gguf")
    need("windows_host" in allowlist, "Mixed-batch backend allowlist omits windows_host")

    segments = evidence.get("segments")
    need(isinstance(segments, list) and len(segments) >= 2,
         "At least one Android and one Windows segment are required")
    seen_numbers, seen_tasks, backends = [], [], set()
    adopted_records = []
    for index, segment in enumerate(segments):
        prefix = "segments[" + str(index) + "]"
        need(isinstance(segment, dict), prefix + ": invalid segment record")
        number, task_id = segment.get("segment_no"), segment.get("task_id")
        need(type(number) is int and number > 0 and number not in seen_numbers,
             prefix + ": missing/duplicate segment_no")
        need(isinstance(task_id, str) and task_id.strip() and task_id not in seen_tasks,
             prefix + ": missing/duplicate task_id")
        seen_numbers.append(number)
        seen_tasks.append(task_id)
        backend = segment.get("backend")
        need(backend in allowlist, prefix + ": backend is not allowed: " + str(backend))
        backends.add(backend)
        need(isinstance(segment.get("attempt_id"), str) and segment["attempt_id"],
             prefix + ": missing attempt_id")
        need(segment.get("manager_status") == "completed",
             prefix + ": Manager task is not completed: " + task_id)
        need(segment.get("manager_receipt_status") == "accepted",
             prefix + ": Manager did not accept worker receipt: " + task_id)

        text_hash = segment.get("original_task_text_sha256")
        sampling_hash = segment.get("sampling_parameters_sha256")
        need(is_hash(text_hash), prefix + ": invalid original task text SHA-256")
        need(is_hash(sampling_hash), prefix + ": invalid sampling parameters SHA-256")
        language = segment.get("language")
        need(isinstance(language, str) and language.strip(), prefix + ": missing language")
        attempt_no, seeds = segment.get("attempt_no"), segment.get("attempt_seeds")
        need(type(attempt_no) is int and isinstance(seeds, list) and 1 <= attempt_no <= len(seeds),
             prefix + ": invalid attempt seed history")
        selected_seed = seeds[attempt_no - 1]
        need(type(selected_seed) is int and selected_seed >= 0 and
             segment.get("selected_seed") == selected_seed,
             prefix + ": selected seed differs from attempt history")

        wav_path = file_at(root, segment.get("wav_path"), prefix + " worker WAV")
        wav_hash = sha256(wav_path)
        need(is_hash(segment.get("wav_sha256")) and wav_hash == segment["wav_sha256"],
             prefix + ": worker WAV SHA-256 mismatch: " + task_id)
        inspect_wav(wav_path, prefix + " worker WAV")

        receipt_path = file_at(root, segment.get("worker_receipt_path"), prefix + " worker receipt")
        receipt_hash = sha256(receipt_path)
        need(is_hash(segment.get("worker_receipt_sha256")) and
             receipt_hash == segment["worker_receipt_sha256"],
             prefix + ": worker receipt SHA-256 mismatch: " + task_id)
        receipt = segment.get("receipt_identity")
        need(isinstance(receipt, dict), prefix + ": missing extracted receipt identity")
        expected_receipt = {
            "task_id": task_id,
            "attempt_id": segment["attempt_id"],
            "backend": backend,
            "original_task_text_sha256": text_hash,
            "language": language,
            "seed": selected_seed,
            "sampling_parameters_sha256": sampling_hash,
            "wav_sha256": wav_hash,
        }
        for key, value in expected_receipt.items():
            need(receipt.get(key) == value, prefix + ": receipt identity mismatch: " + key)
        need(receipt.get("worker_node_id") == segment.get("worker_node_id"),
             prefix + ": worker node identity mismatch")

        if backend == "android_gguf":
            need(segment.get("worker_node_id") == "android-worker-01",
                 prefix + ": unexpected Android Worker node")
            need(segment.get("android_production") is True,
                 prefix + ": Android production mode is not enabled")
            need(segment.get("receipt_mode") == "production",
                 prefix + ": diagnostic receipt cannot register a candidate")
            need(segment.get("execution_contract") == ANDROID_CONTRACT,
                 prefix + ": Android execution contract mismatch")
            need(receipt.get("android_production") is True,
                 prefix + ": native Android receipt does not prove production mode")
            need(receipt.get("execution_contract") == ANDROID_CONTRACT,
                 prefix + ": native Android receipt contract mismatch")
            native_path = file_at(root, segment.get("native_receipt_path"),
                                  prefix + " native Android receipt")
            native_hash = sha256(native_path)
            need(is_hash(segment.get("native_receipt_sha256")) and
                 native_hash == segment["native_receipt_sha256"],
                 prefix + ": native Android receipt hash mismatch")
            need(segment.get("native_receipt_sha256") == segment.get("worker_receipt_sha256"),
                 prefix + ": complete native Android receipt was not retained")
        elif backend == "windows_host":
            need(segment.get("worker_node_id") == "windows-host",
                 prefix + ": unexpected Windows host identity")
        else:
            raise GateError(prefix + ": unsupported mixed-batch backend " + str(backend))

        candidate = segment.get("candidate_registration")
        need(isinstance(candidate, dict) and candidate.get("status") == "registered",
             prefix + ": candidate registration failed: " + task_id)
        candidate_id = candidate.get("candidate_id")
        need(isinstance(candidate_id, str) and candidate_id.strip(),
             prefix + ": missing candidate_id")
        candidate_identity = {
            "segment_no": number,
            "task_id": task_id,
            "original_task_text_sha256": text_hash,
            "language": language,
            "seed": selected_seed,
            "sampling_parameters_sha256": sampling_hash,
            "wav_sha256": wav_hash,
            "worker_receipt_sha256": receipt_hash,
        }
        for key, value in candidate_identity.items():
            need(candidate.get(key) == value,
                 prefix + ": candidate registration identity mismatch: " + key)
        if backend == "android_gguf":
            need(candidate.get("native_receipt_sha256") == segment.get("native_receipt_sha256"),
                 prefix + ": candidate record did not retain native Android receipt")

        queue = segment.get("audition_queue")
        need(isinstance(queue, dict) and queue.get("status") == "queued",
             prefix + ": candidate is not in audition queue")
        need(queue.get("candidate_id") == candidate_id and
             queue.get("segment_no") == number and queue.get("task_id") == task_id,
             prefix + ": audition queue identity mismatch")

        duplicate = segment.get("duplicate_registration")
        need(isinstance(duplicate, dict) and duplicate.get("status") == "deduplicated",
             prefix + ": duplicate candidate registration was not deduplicated")
        need(duplicate.get("candidate_id") == candidate_id and
             duplicate.get("queue_count_after_duplicate") == 1,
             prefix + ": duplicate registration created another audition item")

        review = segment.get("human_review")
        need(isinstance(review, dict) and review.get("status") == "approved",
             prefix + ": candidate lacks successful human approval")
        review_id = review.get("review_id")
        need(isinstance(review_id, str) and review_id.strip(),
             prefix + ": missing human review event ID")
        need(review.get("candidate_id") == candidate_id,
             prefix + ": human review candidate identity mismatch")

        adoption = segment.get("formal_adoption")
        need(isinstance(adoption, dict) and adoption.get("status") == "adopted",
             prefix + ": candidate was not formally adopted")
        need(adoption.get("candidate_id") == candidate_id and
             adoption.get("review_id") == review_id and
             adoption.get("segment_no") == number and adoption.get("task_id") == task_id,
             prefix + ": formal adoption identity/review mismatch")
        need(adoption.get("source_wav_sha256") == wav_hash and
             adoption.get("worker_receipt_sha256") == receipt_hash,
             prefix + ": formal adoption lost source WAV/receipt provenance")
        if backend == "android_gguf":
            need(adoption.get("native_receipt_sha256") == segment.get("native_receipt_sha256"),
                 prefix + ": formal adoption lost complete native Android receipt")
        adopted_path = file_at(root, adoption.get("adopted_output_path"),
                               prefix + " adopted segment output")
        adopted_hash = sha256(adopted_path)
        need(is_hash(adoption.get("adopted_output_sha256")) and
             adopted_hash == adoption["adopted_output_sha256"],
             prefix + ": adopted segment output SHA-256 mismatch")
        inspect_wav(adopted_path, prefix + " adopted segment output")
        adopted_records.append({
            "segment_no": number,
            "backend": backend,
            "task_id": task_id,
            "candidate_id": candidate_id,
            "adopted_output_sha256": adopted_hash,
        })

    need({"android_gguf", "windows_host"}.issubset(backends),
         "The positive acceptance batch must contain both Android and Windows results")

    final_output = evidence.get("final_output")
    need(isinstance(final_output, dict) and final_output.get("status") == "merged",
         "Final merged voiceover was not produced")
    final_path = file_at(root, final_output.get("path"), "Final voiceover.wav")
    need(final_path.name.casefold() == "voiceover.wav",
         "Final merged output must be voiceover.wav")
    final_hash = sha256(final_path)
    need(is_hash(final_output.get("sha256")) and final_hash == final_output["sha256"],
         "Final voiceover.wav SHA-256 mismatch")
    final_info = inspect_wav(final_path, "Final voiceover.wav")
    source_segments = final_output.get("source_segments")
    need(isinstance(source_segments, list), "Final voiceover lacks segment source records")
    expected_sources = sorted(adopted_records, key=lambda item: item["segment_no"])
    need(source_segments == expected_sources,
         "Final voiceover segment provenance/order does not match adopted candidates")

    cases = evidence.get("protocol_cases")
    need(isinstance(cases, list), "Missing mixed-batch protocol regression cases")
    by_name = {}
    for case in cases:
        need(isinstance(case, dict) and isinstance(case.get("name"), str),
             "Invalid protocol case record")
        need(case["name"] not in by_name, "Duplicate protocol case: " + case["name"])
        by_name[case["name"]] = case
    missing, extra = set(CASES) - set(by_name), set(by_name) - set(CASES)
    need(not missing, "Missing protocol cases: " + ", ".join(sorted(missing)))
    need(not extra, "Unknown protocol cases: " + ", ".join(sorted(extra)))
    for name, expected in CASES.items():
        case = by_name[name]
        need(case.get("status") == "passed" and case.get("observed_decision") == expected,
             "Protocol regression failed: " + name)
        need(type(case.get("segment_no")) is int and case["segment_no"] > 0,
             "Protocol case missing failed/affected segment number: " + name)
        need(isinstance(case.get("task_id"), str) and case["task_id"].strip(),
             "Protocol case missing task_id: " + name)
        if expected == "rejected":
            for field in ("stage", "error_code", "error_message"):
                need(isinstance(case.get(field), str) and case[field].strip(),
                     "Rejected case missing " + field + ": " + name)
        elif name == "windows_candidate_continues_after_android_rejection":
            need(case.get("queue_status") == "queued" and
                 case.get("batch_continued") is True and
                 case.get("other_segment_failure_isolated") is True,
                 "Windows candidate did not continue independently after Android rejection")
        elif name == "duplicate_candidate_registration_deduplicated":
            need(isinstance(case.get("candidate_id"), str) and
                 case.get("queue_count_after_duplicate") == 1,
                 "Duplicate registration did not remain idempotent")

    return {
        "run_id": evidence["run_id"],
        "batch_id": evidence["batch_id"],
        "segments": sorted(seen_numbers),
        "backends": sorted(backends),
        "final_voiceover": str(final_path),
        "final_sha256": final_hash,
        "final_duration_seconds": round(final_info["duration_seconds"], 3),
        "protocol_cases": len(by_name),
    }

def main():
    parser = argparse.ArgumentParser(
        description="Validate mixed Android/Windows regenerate -> audition -> human review -> adoption evidence"
    )
    parser.add_argument("evidence_json", type=Path)
    args = parser.parse_args()
    try:
        result = validate_evidence(args.evidence_json)
    except GateError as exc:
        print("P3 ANDROID CANDIDATE/ADOPTION RELEASE GATE: FAIL")
        print("Reason:", exc)
        return 1
    print("P3 ANDROID CANDIDATE/ADOPTION RELEASE GATE: PASS")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
