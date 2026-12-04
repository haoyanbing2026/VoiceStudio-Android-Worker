package com.qwen.tts.studio.p3

import org.junit.Assert.*
import org.junit.Test

class P3RecoveryPolicyTest {
    @Test fun boundedBackoffAcrossProcessRestarts() {
        val now = 2_000_000L
        val first = P3RecoveryPolicy.decide(now, emptyList())
        assertEquals(5000L, first.delayMs)
        val second = P3RecoveryPolicy.decide(now + 5000, first.timestamps)
        assertEquals(10000L, second.delayMs)
        val third = P3RecoveryPolicy.decide(now + 15000, second.timestamps)
        assertEquals(20000L, third.delayMs)
        assertNull(P3RecoveryPolicy.decide(now + 35000, third.timestamps).delayMs)
    }
    @Test fun expiredEntriesReleaseBudget() {
        val now = 4_000_000L
        val decision = P3RecoveryPolicy.decide(now, listOf(now - P3RecoveryPolicy.WINDOW_MS))
        assertEquals(listOf(now), decision.timestamps)
        assertEquals(5000L, decision.delayMs)
    }
    @Test fun clockRollbackCannotBypassBudget() {
        assertNull(P3RecoveryPolicy.decide(1000L, listOf(2000L, 3000L, 4000L)).delayMs)
    }
}
