package com.qwen.tts.studio.p3

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow

/** Process-local, credential-free view of the foreground service state. */
object P3WorkerStatus {
    data class Snapshot(
        val phase: P3WorkerLifecycle.Phase = P3WorkerLifecycle.Phase.STOPPED,
        val nodeId: String = "",
        val consecutiveFailures: Int = 0,
        val lastSuccessEpochMs: Long? = null,
        val detail: String = "STOPPED",
        val production: Boolean = false,
        val frames: Int = 0,
        val frameBudget: Int = 0,
        val elapsedSeconds: Long = 0,
        val completed: Int = 0,
        val failed: Int = 0,
        val lastError: String = "",
    )
    private val mutable = MutableStateFlow(Snapshot())
    val state = mutable.asStateFlow()
    internal fun update(value: Snapshot) { mutable.value = value }
    internal fun clear() { mutable.value = Snapshot() }
}
