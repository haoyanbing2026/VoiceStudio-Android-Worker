package com.qwen.tts.studio.p3

import android.content.Context
import android.os.PowerManager

/**
 * Keeps CPU available during one active attempt, including reference transfer
 * and result acknowledgement. Never held while idle. The timeout bounds a
 * leaked lock; it does not extend the coordinator lease.
 */
class P3TaskWakeLock(context: Context, private val timeoutMs: Long) : AutoCloseable {
    private val lock = context.applicationContext.getSystemService(PowerManager::class.java)
        .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "VoiceStudio:P3ActiveTask")
        .apply { setReferenceCounted(false) }
    init { require(timeoutMs > 0) }
    @Synchronized fun acquire() {
        check(!lock.isHeld) { "Task wake lock already held" }
        lock.acquire(timeoutMs)
    }
    @Synchronized override fun close() {
        if (lock.isHeld) lock.release()
    }
}
