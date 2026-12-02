package com.qwen.tts.studio.p3

import android.content.Context
import com.qwen.tts.android.P3ResidentRuntime
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Owns the isolated diagnostic loop and JNI runtime independently of Activity.
 * A single process-wide reservation prevents overlapping service instances.
 * Production registration must remain disabled until Manager qualification.
 */
internal class P3ResidentSession(
    context: Context,
    private val client: P3WorkerClient,
    private val profile: P3NodeProfile,
    private val modelDir: File,
    private val talkerName: String,
    private val tokenizerName: String,
    private val onEvent: (String) -> Unit,
    private val onFinished: () -> Unit,
    private val acceptDiagnosticReceipt: (org.json.JSONObject) -> Boolean,
) {
    private val app = context.applicationContext
    private val executor = Executors.newSingleThreadExecutor()
    private val started = AtomicBoolean(false)
    private val stop = AtomicBoolean(false)
    @Volatile private var loop: P3DiagnosticLoop? = null

    fun start() {
        check(started.compareAndSet(false, true)) { "Session already started" }
        check(processOwner.compareAndSet(false, true)) { "Resident engine already owned" }
        try {
            executor.execute {
                var runtime: P3ResidentRuntime? = null
                try {
                    if (stop.get()) return@execute
                    require(profile.backend == "android_gguf") { "Invalid Android backend" }
                    val owned = P3ResidentRuntime(app, modelDir, talkerName, tokenizerName,
                        profile.modelFingerprint, onProgress = { frames, max -> onEvent("progress:$frames:$max") })
                    runtime = owned
                    owned.verifyModelIdentity()
                    val cache = P3ReferenceCache(File(app.filesDir, "p3-reference-cache"))
                    val runner = P3TaskRunner(client, cache, P3TaskSlot(profile), owned,
                        P3TaskWakeLock(app, 30 * 60 * 1000L), onPhase = onEvent, production = profile.production)
                    val diagnostic = P3DiagnosticLoop(client, profile, runner, onEvent, acceptDiagnosticReceipt)
                    loop = diagnostic
                    if (stop.get()) diagnostic.requestStop()
                    diagnostic.run()
                } catch (e: Exception) {
                    onEvent("session_failed:" + e.javaClass.simpleName)
                } finally {
                    loop = null
                    try { runtime?.close() }
                    finally {
                        processOwner.set(false)
                        executor.shutdown()
                        onFinished()
                    }
                }
            }
        } catch (e: Exception) {
            processOwner.set(false)
            executor.shutdown()
            throw e
        }
    }

    /** Do not interrupt native inference or destroy JNI from the main thread. */
    fun requestStop() {
        stop.set(true)
        loop?.requestStop()
    }

    companion object {
        private val processOwner = AtomicBoolean(false)
    }
}
