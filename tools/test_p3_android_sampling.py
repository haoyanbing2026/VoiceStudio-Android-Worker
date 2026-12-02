"""Offline regression tests for A2.31.11 Manager diagnostic receipts."""
import copy
import hashlib
import json
import unittest
from p3_android_sampling import validate_android_receipt, CONTRACT, POLICY

class AndroidSamplingTests(unittest.TestCase):
    def fixture(self, profile="D1", greedy=False):
        text = "中文语音测试。" * 20
        requested = dict(temperature=1.10 if profile == "D1" else 1.05,
                         repetition_penalty=1.05 if profile == "D1" else 1.0,
                         top_k=50, top_p=1.0, do_sample=True, max_new_tokens=8192)
        if profile == "CUSTOM":
            requested.update(temperature=1.15, top_k=60, top_p=0.95,
                             max_new_tokens=4096, do_sample=not greedy)
        canonical = json.dumps(dict(parameters=requested, profile_id=profile,
            schema="voicestudio-qwen3-sampling-v1", subtalker_policy=POLICY),
            sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        cfg = dict(sampling_parameters=requested, attempt_seeds=[123, 456], language="Chinese")
        applied = dict(requested)
        if greedy:
            applied["temperature"] = 0.0
        shared = {k: applied[k] for k in ("temperature", "top_k", "top_p", "repetition_penalty")}
        predictor = dict(temperature=0.9, top_k=50, top_p=1.0)
        evidence = dict(shared, max_audio_frames=requested["max_new_tokens"],
                        seed_requested="456", seed_resolved="456", language_id=2055,
                        sampling_enabled=not greedy, predictor_uses_shared_sampling=False,
                        predictor_temperature=0.9, predictor_top_k=50, predictor_top_p=1.0)
        jni = dict(shared, max_audio_tokens=requested["max_new_tokens"], language_id=2055, seed=456)
        result = dict(backend="android_gguf", sampling_profile=profile,
                      sampling_parameters_sha256=digest, sampling_parameters_requested=copy.deepcopy(requested),
                      runtime_application_verified=True, seed_applied=True, termination="EOS",
                      sampling_parameters_applied=applied, native_sampling_evidence=evidence,
                      sampling_parameters_submitted_jni=jni, sampling_parameters_unsupported={},
                      sampling_execution_contract=CONTRACT, sampling_execution_budget_unit="audio_frames",
                      sampling_execution_predictor=predictor, subtalker_policy=POLICY,
                      seed=456, seed_requested=456, subtalker_policy_native_equivalent=False,
                      production_qualified=False)
        def validate(r):
            return validate_android_receipt(cfg, 2, r, expected_profile=profile, expected_hash=digest, text=text)
        return result, validate

    def test_profiles(self):
        for profile, greedy in (("D1", False), ("D4", False), ("CUSTOM", False), ("CUSTOM", True)):
            with self.subTest(profile=profile, greedy=greedy):
                result, validate = self.fixture(profile, greedy)
                self.assertTrue(validate(result))

    def test_reject_identity(self):
        for key, value in [
            ("backend", "pytorch"), ("sampling_parameters_sha256", "bad"),
            ("seed", 123), ("termination", "TOKEN_LIMIT"), ("runtime_application_verified", False),
            ("seed_applied", False), ("subtalker_policy_native_equivalent", True),
            ("native_sampling_evidence", None), ("production_qualified", True),
            ("sampling_execution_contract", "legacy"), ("sampling_execution_budget_unit", "tokens"),
            ("sampling_parameters_unsupported", {"do_sample": "implicit"}),
        ]:
            result, validate = self.fixture()
            result[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(result)

    def test_reject_native_differences(self):
        for key, value in [("temperature", 0.9), ("top_k", 40), ("top_p", 0.9),
            ("repetition_penalty", 1.3), ("seed_resolved", "123"), ("language_id", 2050),
            ("max_audio_frames", 999), ("sampling_enabled", False),
            ("predictor_uses_shared_sampling", True), ("predictor_temperature", 1.1),
            ("predictor_top_k", 49), ("predictor_top_p", 0.95)]:
            result, validate = self.fixture()
            result["native_sampling_evidence"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(result)

    def test_reject_greedy_mismatch(self):
        result, validate = self.fixture("CUSTOM", True)
        result["sampling_parameters_applied"]["temperature"] = 1.15
        with self.assertRaises(ValueError):
            validate(result)

    def test_reject_jni_and_predictor_mismatch(self):
        for group, key, value in [
            ("sampling_parameters_submitted_jni", "max_audio_tokens", 360),
            ("sampling_parameters_submitted_jni", "seed", 123),
            ("sampling_execution_predictor", "temperature", 1.1),
            ("sampling_parameters_applied", "do_sample", 1),
        ]:
            result, validate = self.fixture()
            result[group][key] = value
            with self.subTest(group=group, key=key), self.assertRaises(ValueError):
                validate(result)

if __name__ == "__main__":
    unittest.main()
