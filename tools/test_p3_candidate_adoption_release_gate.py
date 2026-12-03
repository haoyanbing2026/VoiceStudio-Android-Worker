"""Offline tests for mixed Android/Windows candidate registration and formal adoption."""
import hashlib
import json
import tempfile
import unittest
import wave
from pathlib import Path
from p3_candidate_adoption_release_gate import SCHEMA, GateError, validate_evidence

def write_wav(path, frames=2400):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(b"\x00\x00" * frames)
    return hashlib.sha256(path.read_bytes()).hexdigest()

def digest_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

class CandidateAdoptionGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.segments = []
        for number, backend, node in (
            (14, "android_gguf", "android-worker-01"),
            (32, "windows_host", "windows-host"),
        ):
            task_id = f"task-{number}"
            attempt_id = f"attempt-{number}-2"
            language = "Chinese"
            text_hash = digest_text(f"original text {number}")
            sampling_hash = digest_text(f"sampling profile {number}")
            seeds = [10000 + number, 20000 + number]
            seed = seeds[1]
            wav_path = self.root / f"worker-{number}.wav"
            wav_hash = write_wav(wav_path)
            receipt = {
                "task_id": task_id, "attempt_id": attempt_id, "backend": backend,
                "worker_node_id": node, "original_task_text_sha256": text_hash,
                "language": language, "seed": seed,
                "sampling_parameters_sha256": sampling_hash, "wav_sha256": wav_hash,
            }
            if backend == "android_gguf":
                receipt.update(android_production=True,
                               execution_contract="qwen3-android-gguf-icl-v1")
            receipt_path = self.root / f"receipt-{number}.json"
            receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
            receipt_hash = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
            adopted_path = self.root / f"adopted-{number}.wav"
            adopted_hash = write_wav(adopted_path, 2600 + number)
            candidate_id = f"candidate-{number}"
            review_id = f"review-{number}"
            segment = {
                "segment_no": number, "task_id": task_id, "attempt_id": attempt_id,
                "backend": backend, "worker_node_id": node,
                "manager_status": "completed", "manager_receipt_status": "accepted",
                "original_task_text_sha256": text_hash, "language": language,
                "attempt_no": 2, "attempt_seeds": seeds, "selected_seed": seed,
                "sampling_parameters_sha256": sampling_hash,
                "wav_path": wav_path.name, "wav_sha256": wav_hash,
                "worker_receipt_path": receipt_path.name,
                "worker_receipt_sha256": receipt_hash, "receipt_identity": receipt,
                "candidate_registration": {
                    "status": "registered", "candidate_id": candidate_id,
                    "segment_no": number, "task_id": task_id,
                    "original_task_text_sha256": text_hash, "language": language,
                    "seed": seed, "sampling_parameters_sha256": sampling_hash,
                    "wav_sha256": wav_hash, "worker_receipt_sha256": receipt_hash,
                },
                "audition_queue": {"status": "queued", "candidate_id": candidate_id,
                                   "segment_no": number, "task_id": task_id},
                "duplicate_registration": {"status": "deduplicated",
                    "candidate_id": candidate_id, "queue_count_after_duplicate": 1},
                "human_review": {"status": "approved", "candidate_id": candidate_id,
                                 "review_id": review_id},
                "formal_adoption": {"status": "adopted", "candidate_id": candidate_id,
                    "review_id": review_id, "segment_no": number, "task_id": task_id,
                    "source_wav_sha256": wav_hash, "worker_receipt_sha256": receipt_hash,
                    "adopted_output_path": adopted_path.name,
                    "adopted_output_sha256": adopted_hash},
            }
            if backend == "android_gguf":
                segment.update({
                    "android_production": True, "receipt_mode": "production",
                    "execution_contract": "qwen3-android-gguf-icl-v1",
                    "native_receipt_path": receipt_path.name,
                    "native_receipt_sha256": receipt_hash,
                })
                segment["candidate_registration"]["native_receipt_sha256"] = receipt_hash
                segment["formal_adoption"]["native_receipt_sha256"] = receipt_hash
            else:
                segment["android_production"] = False
            self.segments.append(segment)

        validator_hash = digest_text("shared sampling validator version")
        required = ["android_production", "original_task_text", "language", "seed",
                    "sampling_parameters", "wav_sha256", "worker_receipt"]
        self.entrypoints = {
            "manager_receive": {
                "reviewed": True, "shared_validator_sha256": validator_hash,
                "required_inputs": list(required), "android_production_source": "manager_policy",
                "records_production_mode": True, "binds_original_task_text": True,
                "retains_worker_receipt": True,
            },
            "one_click_generation_import": {
                "reviewed": True, "shared_validator_sha256": validator_hash,
                "required_inputs": list(required), "android_production_source": "manager_confirmed",
                "forwards_manager_production_mode": True, "forwards_original_task_text": True,
                "forwards_worker_receipt": True,
            },
            "regenerate_candidate_registration": {
                "reviewed": True, "shared_validator_sha256": validator_hash,
                "required_inputs": list(required), "android_production_source": "manager_confirmed",
                "forwards_manager_production_mode": True, "forwards_original_task_text": True,
                "forwards_worker_receipt": True, "isolates_segment_failures": True,
                "retains_native_android_receipt": True,
            },
            "manual_review_adoption": {
                "reviewed": True, "shared_validator_sha256": validator_hash,
                "required_inputs": list(required), "android_production_source": "candidate_receipt",
                "supports_android_gguf": True, "revalidates_sampling_receipt": True,
                "requires_human_approval": True, "retains_native_android_receipt": True,
            },
        }
        cases = [
            {"name": "android_production_disabled_rejected", "status": "passed",
             "observed_decision": "rejected", "segment_no": 14, "task_id": "bad-mode-task",
             "stage": "candidate_registration", "error_code": "ANDROID_PRODUCTION_DISABLED",
             "error_message": "Manager production mode was not propagated"},
            {"name": "android_seed_mismatch_rejected", "status": "passed",
             "observed_decision": "rejected", "segment_no": 14, "task_id": "bad-seed-task",
             "stage": "sampling_validation", "error_code": "SEED_MISMATCH",
             "error_message": "Selected retry seed differs from receipt"},
            {"name": "android_diagnostic_receipt_rejected", "status": "passed",
             "observed_decision": "rejected", "segment_no": 14, "task_id": "diagnostic-task",
             "stage": "candidate_registration", "error_code": "DIAGNOSTIC_RECEIPT",
             "error_message": "Diagnostic receipt cannot be registered as production"},
            {"name": "windows_candidate_continues_after_android_rejection", "status": "passed",
             "observed_decision": "accepted", "segment_no": 32, "task_id": "task-32",
             "queue_status": "queued", "batch_continued": True,
             "other_segment_failure_isolated": True},
            {"name": "duplicate_candidate_registration_deduplicated", "status": "passed",
             "observed_decision": "deduplicated", "segment_no": 14, "task_id": "task-14",
             "candidate_id": "candidate-14", "queue_count_after_duplicate": 1},
        ]
        final_path = self.root / "voiceover.wav"
        final_hash = write_wav(final_path, 9000)
        source_segments = []
        for segment in self.segments:
            source_segments.append({
                "segment_no": segment["segment_no"], "backend": segment["backend"],
                "task_id": segment["task_id"],
                "candidate_id": segment["candidate_registration"]["candidate_id"],
                "adopted_output_sha256": segment["formal_adoption"]["adopted_output_sha256"],
            })
        self.evidence = {
            "schema": SCHEMA, "run_id": "fixture-run", "batch_id": "fixture-batch",
            "environment": "isolated_staging", "entrypoints": self.entrypoints,
            "backend_allowlist": ["android_gguf", "windows_host"],
            "segments": self.segments,
            "final_output": {"status": "merged", "path": final_path.name,
                             "sha256": final_hash, "source_segments": source_segments},
            "protocol_cases": cases,
        }
        self.evidence_path = self.root / "evidence.json"
        self.save()

    def tearDown(self):
        self.temp.cleanup()

    def save(self):
        self.evidence_path.write_text(
            json.dumps(self.evidence, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def assert_rejected(self):
        self.save()
        with self.assertRaises(GateError):
            validate_evidence(self.evidence_path)

    def test_complete_mixed_batch_regenerate_review_adopt_passes(self):
        result = validate_evidence(self.evidence_path)
        self.assertEqual(result["segments"], [14, 32])
        self.assertEqual(result["backends"], ["android_gguf", "windows_host"])
        self.assertEqual(result["protocol_cases"], 5)

    def test_android_backend_must_be_in_adoption_allowlist(self):
        self.evidence["backend_allowlist"].remove("android_gguf")
        self.assert_rejected()

    def test_all_four_entrypoints_must_share_validator_and_inputs(self):
        self.evidence["entrypoints"]["regenerate_candidate_registration"]["required_inputs"].remove("android_production")
        self.assert_rejected()

    def test_validator_hash_must_match_across_entrypoints(self):
        self.evidence["entrypoints"]["manual_review_adoption"]["shared_validator_sha256"] = digest_text("different")
        self.assert_rejected()

    def test_manager_entrypoint_must_record_production_mode_and_text(self):
        self.evidence["entrypoints"]["manager_receive"]["records_production_mode"] = False
        self.assert_rejected()

    def test_one_click_import_must_forward_manager_mode_and_original_text(self):
        self.evidence["entrypoints"]["one_click_generation_import"]["forwards_original_task_text"] = False
        self.assert_rejected()

    def test_candidate_registration_must_isolate_segment_failures(self):
        self.evidence["entrypoints"]["regenerate_candidate_registration"]["isolates_segment_failures"] = False
        self.assert_rejected()

    def test_formal_adoption_must_support_android_gguf_and_require_review(self):
        self.evidence["entrypoints"]["manual_review_adoption"]["supports_android_gguf"] = False
        self.assert_rejected()

    def test_android_native_receipt_must_be_preserved_and_hashed(self):
        self.evidence["segments"][0]["native_receipt_sha256"] = "0" * 64
        self.assert_rejected()

    def test_android_receipt_identity_seed_must_match(self):
        self.evidence["segments"][0]["receipt_identity"]["seed"] = 123
        self.assert_rejected()

    def test_candidate_must_reach_audition_queue(self):
        self.evidence["segments"][0]["audition_queue"]["status"] = "missing"
        self.assert_rejected()

    def test_duplicate_registration_must_be_idempotent(self):
        self.evidence["segments"][0]["duplicate_registration"]["queue_count_after_duplicate"] = 2
        self.assert_rejected()

    def test_formal_adoption_requires_human_approval(self):
        self.evidence["segments"][0]["human_review"]["status"] = "pending"
        self.assert_rejected()

    def test_adoption_must_preserve_android_receipt_provenance(self):
        self.evidence["segments"][0]["formal_adoption"]["native_receipt_sha256"] = "f" * 64
        self.assert_rejected()

    def test_final_voiceover_must_map_to_adopted_segment_sources(self):
        self.evidence["final_output"]["source_segments"].pop()
        self.assert_rejected()

    def test_android_failure_must_not_block_windows_candidate(self):
        case = next(c for c in self.evidence["protocol_cases"]
                    if c["name"] == "windows_candidate_continues_after_android_rejection")
        case["batch_continued"] = False
        self.assert_rejected()

    def test_rejected_android_case_requires_segment_and_reason(self):
        case = next(c for c in self.evidence["protocol_cases"]
                    if c["name"] == "android_seed_mismatch_rejected")
        case["error_message"] = ""
        self.assert_rejected()

if __name__ == "__main__":
    unittest.main()
