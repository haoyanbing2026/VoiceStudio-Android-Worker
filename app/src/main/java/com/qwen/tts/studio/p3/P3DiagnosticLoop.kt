package com.qwen.tts.studio.p3

import com.qwen.tts.android.P3ResidentRuntime
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.CountDownLatch

/**
 * Persistent Android Worker loop shared by the production coordinator and the
 * previously validated isolated harness. Registration, heartbeat, claim,
 * synthesis and idempotent result return use one execution path.
 */
internal class P3WorkerLoop(
    private val client: P3WorkerClient,
    private val profile: P3NodeProfile,
    private val runner: P3TaskRunner,
    private val onEvent: (String) -> Unit,
    private val acceptReceipt: (org.json.JSONObject) -> Boolean,
) {
    private val running = AtomicBoolean(false)
    private val stopRequested = AtomicBoolean(false)

    private val stopSignal = CountDownLatch(1)

    fun requestStop() {
        stopRequested.set(true)
        stopSignal.countDown()
    }

    private fun pause(ms: Long): Boolean = !stopSignal.await(ms, TimeUnit.MILLISECONDS)

    /** Run on an owned background thread; stop is graceful, not JNI interruption. */
    fun run() {
        check(running.compareAndSet(false, true)) { "Diagnostic loop already running" }
        val heartbeat = Executors.newSingleThreadScheduledExecutor()
        val online = AtomicBoolean(false)
        try {
            var retryMs = 2000L
            while (!stopRequested.get()) {
                try {
                    client.register(profile)
                    if (stopRequested.get()) return
                    client.heartbeat()
                    online.set(true)
                    event("REGISTERED")
                    break
                } catch (e: Exception) {
                    event("heartbeat_failed:" + e.javaClass.simpleName)
                    if (!pause(retryMs)) return
                    retryMs = (retryMs * 2).coerceAtMost(60_000L)
                }
            }
            if (stopRequested.get()) return
            heartbeat.scheduleWithFixedDelay({
                if (!stopRequested.get()) {
                    try {
                        val status = client.heartbeatOrRegister(profile)
                        if (!stopRequested.get()) {
                            val wasOnline = online.getAndSet(true)
                            if (!wasOnline || status == "registered") event("REGISTERED")
                        }
                    } catch (e: Exception) {
                        online.set(false)
                        if (!stopRequested.get()) event("heartbeat_failed:" + e.javaClass.simpleName)
                    }
                }
            }, 10L, 10L, TimeUnit.SECONDS)
            while (!stopRequested.get() && !Thread.currentThread().isInterrupted) {
                if (!online.get()) {
                    if (!pause(2000L)) break
                    continue
                }
                val claimed = try {
                    client.requireAndroidCoordinator(profile.production)
                    if (stopRequested.get() || !online.get()) break
                    client.claim()
                } catch (e: Exception) {
                    event("claim_failed:" + e.javaClass.simpleName)
                    online.set(false)
                    if (!pause(3000L)) break
                    continue
                }
                if (claimed == null) {
                    if (!pause(2000L)) break
                    continue
                }
                val task = try {
                    P3ClaimedTask.fromJson(claimed)
                } catch (e: Exception) {
                    event("invalid_claim:" + e.javaClass.simpleName)
                    // Cannot reliably report a malformed lease; let Manager expire it.
                    break
                }
                if (stopRequested.get()) {
                    try { client.reportFailure(task, "WorkerStopping", "Worker stopped before synthesis") }
                    catch (_: Exception) { event("failure_report_failed:WorkerStopping") }
                    break
                }
                var uploadStarted = false
                try {
                    runner.executeAndReturn(task) { current, result ->
                        uploadStarted = true
                        val response = client.uploadResult(current, result.wav, result.identity)
                        check(acceptReceipt(response)) { "Worker receipt not accepted" }
                    }
                    event("worker_result_acknowledged")
                } catch (e: Exception) {
                    val deviceLost = P3ResidentRuntime.requiresProcessRestart()
                    if (deviceLost) requestStop()
                    event("attempt_failed:" + if (deviceLost) "VulkanDeviceLost" else e.javaClass.simpleName)
                    if (uploadStarted) {
                        // Ambiguous POST: never resubmit or issue a conflicting fail.
                        break
                    }
                    try {
                        client.reportFailure(task, if (deviceLost) "VulkanDeviceLost" else e.javaClass.simpleName,
                            // Only expose known fixed validation messages; never arbitrary server text or credentials.
                            if (deviceLost) "Vulkan DeviceLost; process restart required" else when (e.message) {
                                "Sampling parameter hash mismatch", "Task lease expired",
                                "Task model identity mismatch", "Android task mode mismatch",
                                "Invalid reference identity", "Unsupported task language",
                                "Unsupported subtalker policy", "Reference SHA-256 mismatch",
                                "Empty task text", "Missing attempt seed", "Invalid deterministic seed" -> e.message!!
                                else -> "Worker execution failed at " + (e.stackTrace.firstOrNull()?.let {
                                    it.className.substringAfterLast('.') + "." + it.methodName + ":" + it.lineNumber
                                } ?: "unknown")
                            })
                    } catch (report: Exception) {
                        event("failure_report_failed:" + report.javaClass.simpleName)
                        break
                    }
                    // Do not keep invoking a potentially poisoned native runtime.
                    break
                }
            }
        } finally {
            requestStop()
            online.set(false)
            heartbeat.shutdownNow()
            // Keep process ownership until all outstanding heartbeat requests have returned.
            var interrupted = false
            while (!heartbeat.isTerminated) {
                try { heartbeat.awaitTermination(1L, TimeUnit.SECONDS) }
                catch (_: InterruptedException) { interrupted = true }
            }
            running.set(false)
            if (interrupted) Thread.currentThread().interrupt()
        }
    }

    private fun event(message: String) {
        try { onEvent(message) } catch (_: Exception) { }
    }
}
