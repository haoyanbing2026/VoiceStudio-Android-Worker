package com.qwen.tts.studio.p3

/** Bounded restart policy; timestamps survive process death in service preferences. */
internal object P3RecoveryPolicy {
    const val WINDOW_MS = 30 * 60 * 1000L
    const val MAX_RESTARTS = 3
    data class Decision(val timestamps: List<Long>, val delayMs: Long?)
    fun decide(now: Long, previous: List<Long>): Decision {
        // Retain future timestamps too: a wall-clock rollback must not reset the budget.
        val recent = previous.filter { it > now || now - it < WINDOW_MS }.sorted()
        if (recent.size >= MAX_RESTARTS) return Decision(recent, null)
        return Decision(recent + now, 5_000L shl recent.size)
    }
}
