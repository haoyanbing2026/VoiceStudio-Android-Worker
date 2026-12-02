package com.qwen.tts.studio.p3

import android.os.SystemClock

/**
 * One in-flight synthesis attempt per Android worker.
 * The Manager owns retries and lease expiry; this slot prevents local
 * cross-task mixups and duplicate concurrent execution, not server replay.
 */
class P3TaskSlot(private val profile: P3NodeProfile) {
    class Ticket internal constructor(
        val task: P3ClaimedTask,
        val referenceId: String,
        val audioSha256: String,
        val textSha256: String,
        internal val expiresElapsedMs: Long,
    )

    private var active: Ticket? = null
    private val finishedAttempts = LinkedHashSet<Pair<String, String>>()

    @Synchronized
    fun reserve(task: P3ClaimedTask): Ticket {
        check(active == null) { "Worker already has an active attempt" }
        require(task.taskId.isNotBlank() && task.attemptId.isNotBlank() &&
            task.leaseToken.isNotBlank() && task.attemptNo > 0) { "Missing attempt identity" }
        require(task.backend == profile.backend && task.modelId == profile.modelId &&
            task.modelFingerprint == profile.modelFingerprint) { "Task model identity mismatch" }
        require((task.taskId to task.attemptId) !in finishedAttempts) { "Repeated completed attempt" }
        // Android JSONObject.toString() can collapse 1.0 into 1, breaking Python canonical hashes.
        val payload = copyObject(task.payload)
        if (profile.backend == "android_gguf") {
            val cfg = payload.getJSONObject("generation_config")
            require((cfg.opt("android_diagnostic") == true) != profile.production) { "Android task mode mismatch" }
        }
        val referenceId = payload.getString("reference_id")
        val audioHash = payload.getString("reference_audio_sha256")
        val textHash = payload.getString("reference_text_sha256")
        require(referenceId.isNotBlank() && audioHash.matches(Regex("[0-9a-f]{64}")) &&
            textHash.matches(Regex("[0-9a-f]{64}"))) { "Invalid reference identity" }
        require(task.deadlineEpochSeconds.isFinite() && task.timeoutSeconds > 0) { "Invalid task deadline" }
        val remaining = task.deadlineEpochSeconds * 1000.0 - System.currentTimeMillis()
        require(remaining > 0) { "Task lease expired" }
        val budget = minOf(remaining, task.timeoutSeconds * 1000.0).toLong()
        val ticket = Ticket(task.copy(payload = payload), referenceId, audioHash, textHash,
            SystemClock.elapsedRealtime() + budget)
        active = ticket
        return ticket
    }

    private fun copyObject(source: org.json.JSONObject): org.json.JSONObject =
        org.json.JSONObject().also { target ->
            val keys = source.keys()
            while (keys.hasNext()) {
                val key = keys.next()
                target.put(key, copyValue(source.get(key)))
            }
        }

    private fun copyValue(value: Any): Any = when (value) {
        is org.json.JSONObject -> copyObject(value)
        is org.json.JSONArray -> org.json.JSONArray().also { array ->
            for (i in 0 until value.length()) array.put(copyValue(value.get(i)))
        }
        else -> value
    }

    @Synchronized
    fun requireCurrent(ticket: Ticket) {
        check(active === ticket) { "Attempt no longer owns the worker slot" }
        check(SystemClock.elapsedRealtime() < ticket.expiresElapsedMs) { "Task lease expired" }
    }

    /** Release only the exact reservation, even after timeout or failure. */
    @Synchronized
    fun release(ticket: Ticket, acknowledged: Boolean) {
        check(active === ticket) { "Cannot release another attempt" }
        if (acknowledged) {
            finishedAttempts.add(ticket.task.taskId to ticket.task.attemptId)
            if (finishedAttempts.size > 256) finishedAttempts.remove(finishedAttempts.first())
        }
        active = null
    }

    @Synchronized
    fun isBusy(): Boolean = active != null
}
