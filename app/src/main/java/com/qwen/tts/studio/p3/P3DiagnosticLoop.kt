package com.qwen.tts.studio.p3

import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Explicit, isolated integration harness. The owner must use a dedicated test
 * coordinator and an exclusively owned runtime. Not wired to the UI/service.
 * Registration and claims are intentionally absent from the health service.
 */
internal class P3DiagnosticLoop(
    private val client: P3WorkerClient,
    private val profile: P3NodeProfile,
    private val runner: P3TaskRunner,
    private val onEvent: (String) -> Unit,
    private val acceptDiagnosticReceipt: (org.json.JSONObject) -> Boolean,
) {
    private val running = AtomicBoolean(false)
    private val stopRequested = AtomicBoolean(false)

    fun requestStop() { stopRequested.set(true) }

    /** Run on an owned background thread; stop is graceful, not JNI interruption. */
    fun run() {
        check(running.compareAndSet(false, true)) { "Diagnostic loop already running" }
        val heartbeat = Executors.newSingleThreadScheduledExecutor()
        val online = AtomicBoolean(false)
        try {
            if (stopRequested.get()) return
            client.requireAndroidDiagnosticCoordinator()
            client.register(profile)
            client.heartbeat()
            online.set(true)
            heartbeat.scheduleWithFixedDelay({
                try {
                    client.heartbeatOrRegister(profile)
                    online.set(true)
                } catch (e: Exception) {
                    online.set(false)
                    event("heartbeat_failed:" + e.javaClass.simpleName)
                }
            }, 10L, 10L, TimeUnit.SECONDS)
            while (!stopRequested.get() && !Thread.currentThread().isInterrupted) {
                if (!online.get()) {
                    Thread.sleep(2000L)
                    continue
                }
                val claimed = try {
                    client.requireAndroidDiagnosticCoordinator()
                    client.claim()
                } catch (e: Exception) {
                    event("claim_failed:" + e.javaClass.simpleName)
                    Thread.sleep(3000L)
                    continue
                }
                if (claimed == null) {
                    Thread.sleep(2000L)
                    continue
                }
                val task = try {
                    P3ClaimedTask.fromJson(claimed)
                } catch (e: Exception) {
                    event("invalid_claim:" + e.javaClass.simpleName)
                    // Cannot reliably report a malformed lease; let Manager expire it.
                    break
                }
                var uploadStarted = false
                try {
                    runner.executeAndReturnDiagnostic(task) { current, result ->
                        uploadStarted = true
                        val response = client.uploadResult(current, result.wav, result.identity)
                        check(acceptDiagnosticReceipt(response)) { "Diagnostic receipt not accepted" }
                    }
                    event("diagnostic_result_acknowledged")
                } catch (e: Exception) {
                    event("attempt_failed:" + e.javaClass.simpleName)
                    if (uploadStarted) {
                        // Ambiguous POST: never resubmit or issue a conflicting fail.
                        break
                    }
                    try {
                        client.reportFailure(task, e.javaClass.simpleName, "Diagnostic execution failed")
                    } catch (report: Exception) {
                        event("failure_report_failed:" + report.javaClass.simpleName)
                        break
                    }
                    // Do not keep invoking a potentially poisoned native runtime.
                    break
                }
            }
        } finally {
            heartbeat.shutdownNow()
            running.set(false)
        }
    }

    private fun event(message: String) {
        try { onEvent(message) } catch (_: Exception) { }
    }
}
