"""Offline regression tests for Android diagnostic sampling receipts."""
import copy
import unittest
from p3_android_sampling import validate_android_receipt

class AndroidSamplingTests(unittest.TestCase):
    def fixture(self, profile="D1"):
        text = "中文语音测试。" * 20
        requested = dict(temperature=1.10 if profile == "D1" else 1.05,
                         repetition_penalty=1.05 if profile == "D1" else 1.0,
                         top_k=50, top_p=1.0, do_sample=True, max_new_tokens=8192)
        digest = {"D1": "4fce2499c98051616cf369ba4c71d8d18ad1175aa1c44bc7681aab43648c4562",
                  "D4": "5b2258170b742375286b3a6bba0bf73b89ffede2538c109fe6b2763054713860"}[profile]
        cfg = dict(sampling_parameters=requested, attempt_seeds=[123, 456], language="Chinese")
        frames = min(8192, max(360, (len(text)+15)*12))
        applied = {k:requested[k] for k in ("temperature","top_k","top_p","repetition_penalty")}
        applied["max_audio_frames"] = frames
        evidence = dict(applied, seed_requested="456", seed_resolved="456", language_id=2055,
                        sampling_enabled=True, predictor_uses_shared_sampling=True)
        result = dict(backend="android_gguf", sampling_profile=profile,
                      sampling_parameters_sha256=digest, sampling_parameters_requested=copy.deepcopy(requested),
                      runtime_application_verified=True, seed_applied=True, termination="EOS",
                      sampling_parameters_applied=applied, native_sampling_evidence=evidence,
                      sampling_parameters_unsupported={"do_sample":"implicit","max_new_tokens":"audio frames"},
                      seed=456, seed_requested=456, subtalker_policy_native_equivalent=False,
                      production_qualified=False)
        def validate(r):
            return validate_android_receipt(cfg,2,r,expected_profile=profile,expected_hash=digest,text=text)
        return result, validate

    def test_d1(self):
        result, validate = self.fixture()
        self.assertTrue(validate(result))

    def test_d4(self):
        result, validate = self.fixture("D4")
        self.assertTrue(validate(result))

    def test_reject_bad_receipts(self):
        mutations = [
            ("backend","pytorch"), ("sampling_parameters_sha256","bad"),
            ("seed",123), ("termination","TOKEN_LIMIT"),
            ("runtime_application_verified",False), ("seed_applied",False),
            ("subtalker_policy_native_equivalent",True),
            ("native_sampling_evidence",None),
        ]
        for key,value in mutations:
            result, validate = self.fixture()
            result[key] = value
            with self.subTest(key=key):
                with self.assertRaises((ValueError,TypeError,KeyError)):
                    validate(result)

    def test_reject_native_differences(self):
        for key,value in [("temperature",0.9),("top_k",40),("top_p",0.9),
                          ("repetition_penalty",1.3),("seed_resolved","123"),
                          ("language_id",2050),("max_audio_frames",999),
                          ("sampling_enabled",False),("predictor_uses_shared_sampling",False)]:
            result, validate = self.fixture()
            result["native_sampling_evidence"][key] = value
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    validate(result)

if __name__ == "__main__":
    unittest.main()
