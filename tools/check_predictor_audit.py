#!/usr/bin/env python3
"""Compare A2.30.5 predictor audit exports. No device or model needed for parser tests."""
import argparse
import json
import math
import re
import unittest
from pathlib import Path

PREFIX = "A2304_PREDICTOR_NUMERIC "
FIELDS = {"groups", "values", "tokens", "logits_hash", "token_hash"}


def parse_trace(trace):
    records = [line[len(PREFIX):] for line in trace.splitlines() if line.startswith(PREFIX)]
    if len(records) != 1:
        raise ValueError("expected exactly one complete predictor numeric record")
    pairs = [part.split("=", 1) for part in records[0].split()]
    raw = dict(pairs)
    if len(raw) != len(pairs):
        raise ValueError("duplicate audit field")
    if set(raw) != FIELDS:
        raise ValueError("missing or unexpected audit fields")
    for key in ("groups", "values", "tokens"):
        if not re.fullmatch(r"[0-9]+", raw[key]):
            raise ValueError("invalid counter: " + key)
        raw[key] = int(raw[key])
    if raw["groups"] <= 0 or raw["groups"] % 15 or raw["tokens"] != raw["groups"]:
        raise ValueError("incomplete predictor groups or tokens")
    if raw["values"] <= 0 or raw["values"] % raw["groups"]:
        raise ValueError("incomplete logits")
    for key in ("logits_hash", "token_hash"):
        if not re.fullmatch(r"[0-9a-fA-F]{16}", raw[key]):
            raise ValueError("invalid hash: " + key)
        raw[key] = raw[key].lower()
    return raw


def load(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    attempt = report.get("last_icl_attempt")
    if not isinstance(attempt, dict) or attempt.get("status") not in ("native_success", "success", "completed"):
        raise ValueError("audit does not contain a successful attempt")
    if attempt.get("application_status") != "saved":
        raise ValueError("audio has not passed application save and duration checks")
    if report.get("apk_build_commit") != attempt.get("audit_build_commit"):
        raise ValueError("export build differs from generation build")
    return parse_trace(report.get("native_transformer_stages", "")), attempt


def identity(attempt):
    def digest(key, value):
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("invalid or missing SHA-256: " + key)
        return value
    out = {key: digest(key, attempt.get(key)) for key in
           ("text_sha256", "reference_sha256", "audit_prompt_sha256", "prompt_cache_key")}
    models = attempt.get("audit_model_hashes")
    if not isinstance(models, dict) or len(models) < 2:
        raise ValueError("missing generation-time model hashes")
    out["models"] = {key: digest(key, value) for key, value in models.items()}
    for key in ("audit_build_commit", "audit_model_id"):
        value = attempt.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError("missing " + key)
        out[key] = value
    for key in ("language_id", "seed", "top_k", "effective_max_audio_tokens"):
        value = attempt.get(key)
        if type(value) is not int:
            raise ValueError("missing or invalid " + key)
        out[key] = value
    if out["seed"] < 0:
        raise ValueError("random seed is not reproducible")
    for key in ("temperature", "top_p", "repetition_penalty"):
        value = attempt.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("missing or invalid " + key)
        out[key] = value
    runtime = attempt.get("runtime_cpu")
    if not isinstance(runtime, dict) or not runtime.get("backend"):
        raise ValueError("missing runtime backend")
    out["backend"] = runtime["backend"]
    return out


def performance(attempt):
    stages = attempt.get("transformer_stages_ms", {})
    perf = attempt.get("performance", {})
    def positive(source, key):
        value = source.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("invalid timing: " + key)
        return value
    return {
        "predictor_ms": positive(stages, "code_predictor"),
        "generation_ms": positive(perf, "generation_ms"),
        "native_wall_ms": positive(perf, "native_wall_ms"),
        "audio_seconds": positive(perf, "audio_seconds"),
    }


def performance_compare(a, b):
    pa, pb = performance(a), performance(b)
    if pa["audio_seconds"] != pb["audio_seconds"]:
        raise ValueError("audio duration differs")
    return {key: {"baseline_ms": pa[key], "candidate_ms": pb[key],
                  "speedup": pa[key] / pb[key],
                  "reduction_pct": 100 * (1 - pb[key] / pa[key])}
            for key in ("predictor_ms", "generation_ms", "native_wall_ms")}


def compare(a, b):
    return {"exact_match": a == b, "token_match": a["tokens"] == b["tokens"] and a["token_hash"] == b["token_hash"],
            "logits_match": a["groups"] == b["groups"] and a["values"] == b["values"] and a["logits_hash"] == b["logits_hash"]}


class Tests(unittest.TestCase):
    good = PREFIX + "groups=30 values=61440 tokens=30 logits_hash=0123456789abcdef token_hash=fedcba9876543210"
    def test_exact(self):
        a = parse_trace(self.good)
        self.assertTrue(compare(a, a)["exact_match"])
    def test_incomplete(self):
        for line in ("", self.good.replace("tokens=30", "tokens=29"), self.good + "\n" + self.good,
                     self.good.replace("groups=30", "groups=0")):
            with self.assertRaises(ValueError):
                parse_trace(line)
    def test_identity(self):
        sha = "a" * 64
        a = dict(text_sha256=sha, reference_sha256=sha, audit_prompt_sha256=sha,
                 prompt_cache_key=sha, audit_model_hashes={"talker": sha, "tokenizer": sha},
                 audit_build_commit="build", audit_model_id="fp16", language_id=2050,
                 seed=42, top_k=50, effective_max_audio_tokens=8192, temperature=1.0,
                 top_p=1.0, repetition_penalty=1.0, runtime_cpu={"backend": "CPU"})
        self.assertEqual(identity(a), identity(dict(a)))
        self.assertNotEqual(identity(a), identity(dict(a, seed=43)))
        for bad in (dict(a, seed=-1), dict(a, audit_model_hashes={}), dict(a, reference_sha256="")):
            with self.assertRaises(ValueError):
                identity(bad)
    def test_performance(self):
        a = {"transformer_stages_ms": {"code_predictor": 100},
             "performance": {"generation_ms": 200, "native_wall_ms": 400, "audio_seconds": 5}}
        b = {"transformer_stages_ms": {"code_predictor": 50},
             "performance": {"generation_ms": 150, "native_wall_ms": 350, "audio_seconds": 5}}
        self.assertEqual(performance_compare(a, b)["predictor_ms"]["speedup"], 2)
        with self.assertRaises(ValueError):
            performance_compare(a, {})
    def test_difference(self):
        a = parse_trace(self.good)
        b = parse_trace(self.good.replace("0123456789abcdef", "1123456789abcdef"))
        self.assertFalse(compare(a, b)["exact_match"])
        self.assertTrue(compare(a, b)["token_match"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", nargs="?")
    p.add_argument("candidate", nargs="?")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful() else 1
    if not args.baseline or not args.candidate:
        p.error("baseline and candidate exports required")
    try:
        a, aa = load(args.baseline)
        b, bb = load(args.candidate)
        ia, ib = identity(aa), identity(bb)
        changed = [key for key in ia if ia[key] != ib[key]]
        if changed:
            raise ValueError("comparison identity differs: " + ", ".join(changed))
        result = compare(a, b)
        if result["exact_match"]:
            result["performance"] = performance_compare(aa, bb)
        print(json.dumps(result, indent=2))
        return 0 if result["exact_match"] else 1
    except (ValueError, OSError, TypeError) as exc:
        p.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
