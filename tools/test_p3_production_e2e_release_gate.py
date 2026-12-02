"""Offline unit tests for the production E2E evidence gate; no E2E is simulated."""
import hashlib
import json
import tempfile
import unittest
import wave
from pathlib import Path
from p3_production_e2e_release_gate import SCHEMA, GateError, validate_evidence

def write_wav(path, frames=2400):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes(b"\x00\x00" * frames)
    return hashlib.sha256(path.read_bytes()).hexdigest()

class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        tasks = []
        for i, lang in enumerate(("Chinese", "English", "Chinese"), 1):
            wav = self.root / f"part-{i}.wav"
            digest = write_wav(wav)
            th = hashlib.sha256(f"text-{i}".encode()).hexdigest()
            ph = hashlib.sha256(f"profile-{i}".encode()).hexdigest()
            seeds = [100 + i, 200 + i]
            tasks.append({
                "task_id": f"task-{i}", "attempt_id": f"attempt-{i}-2",
                "attempt_no": 2, "attempt_seeds": seeds, "selected_seed": seeds[1],
                "manager_status": "completed", "manager_receipt_status": "accepted",
                "receipt_mode": "production", "task_text_sha256": th,
                "requested_language": None if i == 1 else lang, "resolved_language": lang,
                "sampling_parameters_sha256": ph, "wav_path": wav.name, "wav_sha256": digest,
                "sample_rate": 24000, "frames": 2400,
                "windows_engine_import": {"status": "passed", "task_id": f"task-{i}",
                    "task_text_sha256": th, "language": lang, "seed": seeds[1],
                    "sampling_parameters_sha256": ph, "wav_sha256": digest,
                    "sampling_validation": "passed"}
            })
        out = self.root / "voiceover.wav"
        write_wav(out, 7200)
        expected = {
            "default_language_chinese": "accepted", "explicit_language": "accepted",
            "retry_seed": "accepted", "diagnostic_receipt_isolation": "rejected",
            "production_mode_disabled": "rejected", "abnormal_termination": "rejected",
            "seed_mismatch": "rejected", "language_mismatch": "rejected",
            "wav_hash_mismatch": "rejected"
        }
        cases = []
        for i, (name, decision) in enumerate(expected.items(), 1):
            c = {"name": name, "status": "passed", "observed_decision": decision,
                 "task_id": f"case-{i}"}
            if decision == "rejected":
                c.update(stage="windows_engine_import", error_code=name.upper(),
                         error_message=f"Expected rejection observed for {name}")
            cases.append(c)
        self.evidence = {"schema": SCHEMA, "run_id": "fixture", "environment": "isolated_staging",
            "receipt_origin": "android-worker",
            "worker": {"node_id": "android-worker-01", "backend": "android_gguf",
                "execution_contract": "qwen3-android-gguf-icl-v1", "production_qualified": True},
            "manager": {"android_production_enabled": True}, "tasks": tasks,
            "merged_output": {"status": "merged", "path": out.name,
                "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                "source_task_ids": [t["task_id"] for t in tasks]},
            "protocol_cases": cases}
        self.path = self.root / "evidence.json"
        self.save()

    def tearDown(self):
        self.tmp.cleanup()

    def save(self):
        self.path.write_text(json.dumps(self.evidence), encoding="utf-8")

    def reject(self):
        self.save()
        with self.assertRaises(GateError):
            validate_evidence(self.path)

    def test_complete_three_task_merge_passes(self):
        result = validate_evidence(self.path)
        self.assertEqual(result["task_ids"], ["task-1", "task-2", "task-3"])
        self.assertEqual(result["protocol_cases"], 9)
        self.assertEqual(result["merged_duration_seconds"], 0.3)

    def test_diagnostic_worker_rejected(self):
        self.evidence["worker"]["production_qualified"] = False
        self.reject()

    def test_manager_production_disabled_rejected(self):
        self.evidence["manager"]["android_production_enabled"] = False
        self.reject()

    def test_diagnostic_receipt_rejected(self):
        self.evidence["tasks"][0]["receipt_mode"] = "diagnostic"
        self.reject()

    def test_task_or_original_text_identity_mismatch_rejected(self):
        self.evidence["tasks"][0]["windows_engine_import"]["task_id"] = "wrong-task"
        self.reject()

    def test_retry_seed_mismatch_rejected(self):
        self.evidence["tasks"][0]["windows_engine_import"]["seed"] = 101
        self.reject()

    def test_language_mismatch_rejected(self):
        self.evidence["tasks"][1]["windows_engine_import"]["language"] = "Chinese"
        self.reject()

    def test_wav_hash_mismatch_rejected(self):
        (self.root / "part-1.wav").write_bytes(b"tampered")
        self.reject()

    def test_merge_provenance_mismatch_rejected(self):
        self.evidence["merged_output"]["source_task_ids"] = ["task-1", "task-3"]
        self.reject()

    def test_missing_protocol_case_rejected(self):
        self.evidence["protocol_cases"] = [c for c in self.evidence["protocol_cases"]
            if c["name"] != "wav_hash_mismatch"]
        self.reject()

    def test_negative_case_requires_detailed_error_and_task_id(self):
        c = next(c for c in self.evidence["protocol_cases"] if c["name"] == "seed_mismatch")
        c["error_message"] = ""
        self.reject()

if __name__ == "__main__":
    unittest.main()
