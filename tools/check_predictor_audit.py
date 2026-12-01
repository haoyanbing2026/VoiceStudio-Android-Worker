#!/usr/bin/env python3
"""Compare A2.30.5 predictor audit exports. No device or model needed for parser tests."""
import argparse
import json
import re
import unittest
from pathlib import Path

PREFIX = "A2304_PREDICTOR_NUMERIC "
FIELDS = {"groups", "values", "tokens", "logits_hash", "token_hash"}


def parse_trace(trace):
    records = [line[len(PREFIX):] for line in trace.splitlines() if line.startswith(PREFIX)]
    if len(records) != 1:
        raise ValueError("expected exactly one complete predictor numeric record")
    raw = dict(part.split("=", 1) for part in records[0].split())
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
    return parse_trace(report.get("native_transformer_stages", "")), attempt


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
        if not aa.get("text_sha256") or aa["text_sha256"] != bb.get("text_sha256"):
            raise ValueError("different or missing input text identity")
        result = compare(a, b)
        print(json.dumps(result, indent=2))
        return 0 if result["exact_match"] else 1
    except (ValueError, OSError, TypeError) as exc:
        p.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
