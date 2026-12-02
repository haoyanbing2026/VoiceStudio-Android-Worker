package com.qwen.tts.studio.p3

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test

class P3SamplingContractTest {
    @Test
    fun d1MatchesProductionGoldenVector() {
        assertEquals(
            """{"parameters":{"do_sample":true,"max_new_tokens":8192,"repetition_penalty":1.05,"temperature":1.1,"top_k":50,"top_p":1.0},"profile_id":"D1","schema":"voicestudio-qwen3-sampling-v1","subtalker_policy":"backend_default_unmodified"}""",
            P3SamplingContract.canonicalJson("D1", P3SamplingContract.D1),
        )
        assertEquals(
            "4fce2499c98051616cf369ba4c71d8d18ad1175aa1c44bc7681aab43648c4562",
            P3SamplingContract.sha256("D1", P3SamplingContract.D1),
        )
    }

    @Test
    fun d4MatchesProductionGoldenVector() {
        assertEquals(
            "5b2258170b742375286b3a6bba0bf73b89ffede2538c109fe6b2763054713860",
            P3SamplingContract.sha256("D4", P3SamplingContract.D4),
        )
    }

    @Test
    fun customSamplingAndGreedyVectorsMatchProductionHashes() {
        val sampled = P3SamplingParameters(true, 1.15, 60, 0.95, 1.0, 4096)
        val greedy = P3SamplingParameters(false, 1.0, 0, 1.0, 1.0, 2048)
        assertEquals(
            "1d2b105e63e2962a2d7047b463cfd3f1f1e63f9f25b7b65c6e3fc2480282eb6c",
            P3SamplingContract.sha256("CUSTOM", sampled),
        )
        assertEquals(
            "141a560d05a7bedc52e039a1626a6714567de46a0de47c442afced6684056760",
            P3SamplingContract.sha256("CUSTOM", greedy),
        )
    }

    @Test
    fun fixedProfilesCannotBeSilentlyEdited() {
        try {
            P3SamplingContract.validate("D1", P3SamplingContract.D1.copy(temperature = 1.2))
            throw AssertionError("D1 edits must be rejected")
        } catch (_: IllegalArgumentException) {
            // Expected: edits must use CUSTOM.
        }
        assertNotEquals(P3SamplingContract.D1, P3SamplingContract.D4)
    }
}
