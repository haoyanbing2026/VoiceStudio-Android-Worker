package com.qwen.tts.studio.p3

import android.os.Looper
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** One task execution shared by the Android Worker and isolated acceptance harness. */
class P3TaskRunner(
    private val client: P3WorkerClient,
    private val cache: P3ReferenceCache,
    private val slot: P3TaskSlot,
    private val runtime: Runtime,
    private val taskWakeLock: P3TaskWakeLock? = null,
    private val onPhase: (String) -> Unit = {},
    private val production: Boolean = false,
    private val onDiagnostic: (JSONObject) -> Unit = {},
) {
    interface Runtime {
        fun synthesize(request: Request): Output
    }

    data class Request(
        val text: String,
        val reference: P3ReferenceFiles,
        val params: com.qwen.tts.studio.engine.QwenEngine.NativeParams,
    )

    data class Output(
        val result: com.qwen.tts.studio.engine.QwenEngine.NativeResult,
        val termination: String,
        val samplingEvidence: String = "",
    )

    data class DiagnosticResult(val wav: ByteArray, val identity: JSONObject)

    /** Run a supplied isolated claim without registering, polling or uploading. */
    fun executeDiagnostic(task: P3ClaimedTask): DiagnosticResult =
        execute(task, null)

    /** Execute a claimed task and return its verified WAV receipt to the coordinator. */
    internal fun executeAndReturn(task: P3ClaimedTask,
        upload: (P3ClaimedTask, DiagnosticResult) -> Unit): DiagnosticResult =
        execute(task, upload)

    @Deprecated("Use executeAndReturn")
    internal fun executeAndReturnDiagnostic(task: P3ClaimedTask,
        upload: (P3ClaimedTask, DiagnosticResult) -> Unit): DiagnosticResult =
        executeAndReturn(task, upload)

    private fun execute(task: P3ClaimedTask,
        upload: ((P3ClaimedTask, DiagnosticResult) -> Unit)?): DiagnosticResult {
        check(Looper.myLooper() != Looper.getMainLooper()) { "Synthesis must run off main thread" }
        val ticket = slot.reserve(task)
        var acknowledged = false
        try {
            taskWakeLock?.acquire()
            val current = ticket.task
            val profile = P3SamplingProfile.fromTask(current)
            phase("TASK_CLAIMED", current, ticket)
            val params = profile.paramsForTask(current)
            phase("REFERENCE", current, ticket)
            val reference = client.ensureReference(ticket.referenceId, ticket.audioSha256,
                ticket.textSha256, cache) { slot.requireCurrent(ticket) }
            slot.requireCurrent(ticket)
            phase("SYNTHESIZING", current, ticket)
            val output = runtime.synthesize(Request(current.payload.getString("text"), reference, params))
            slot.requireCurrent(ticket)
            val receipt = P3SamplingReceipt.build(current, profile, params, output.result, output.termination, output.samplingEvidence, production)
            require(receipt.opt("runtime_application_verified") == true &&
                receipt.opt("seed_applied") == true && receipt.optString("termination") == "EOS" &&
                receipt.optString("sampling_execution_contract") == P3WorkerClient.ANDROID_EXECUTION_CONTRACT &&
                receipt.opt("production_qualified") == production) { "Unverified Worker synthesis result" }
            val samples = requireNotNull(output.result.audio) { "Missing synthesized audio" }
            val wav = pcm16Wav(samples, output.result.sampleRate)
            val payload = current.payload
            val textHash = java.security.MessageDigest.getInstance("SHA-256")
                .digest(payload.getString("text").toByteArray(Charsets.UTF_8))
                .joinToString("") { "%02x".format(it.toInt() and 255) }
            receipt.put("project_id", payload.getString("project_id"))
                .put("reference_id", ticket.referenceId)
                .put("text_sha256", textHash)
                .put("backend", current.backend)
                .put("model_id", current.modelId)
                .put("model_fingerprint", current.modelFingerprint)
                .put("sample_rate", output.result.sampleRate)
                .put("frames", samples.size)
                .put("timeout_seconds", current.timeoutSeconds)
                .put("engine_reference_text_sha256",
                    payload.getJSONObject("generation_config").optString("engine_reference_text_sha256"))
                .put("task_id", current.taskId)
                .put("attempt_id", current.attemptId)
                .put("attempt_no", current.attemptNo)
                .put("reference_audio_sha256", ticket.audioSha256)
                .put("reference_text_sha256", ticket.textSha256)
            val result = DiagnosticResult(wav, receipt)
            if (upload != null) {
                slot.requireCurrent(ticket)
                phase("UPLOADING", current, ticket)
                upload(current, result)
                acknowledged = true
            }
            phase(if (acknowledged) "COMPLETED" else "DIAGNOSTIC_COMPLETE", ticket.task, ticket)
            return result
        } catch (error: Exception) {
            phase("FAILED", ticket.task, ticket, error)
            throw error
        } finally {
            try { taskWakeLock?.close() }
            finally { slot.release(ticket, acknowledged = acknowledged) }
        }
    }

    private fun phase(
        value: String,
        task: P3ClaimedTask? = null,
        ticket: P3TaskSlot.Ticket? = null,
        error: Exception? = null,
    ) {
        try { onPhase(value) } catch (_: Exception) { }
        if (task == null || ticket == null) return
        val record = JSONObject()
            .put("timestamp_epoch_ms", System.currentTimeMillis())
            .put("event", value)
            .put("task_id", task.taskId)
            .put("attempt_id", task.attemptId)
            .put("attempt_no", task.attemptNo)
            .put("reference_id", ticket.referenceId)
            .put("reference_audio_sha256", ticket.audioSha256)
            .put("reference_text_sha256", ticket.textSha256)
            .put("backend", task.backend)
            .put("model_id", task.modelId)
            .put("model_fingerprint", task.modelFingerprint)
        if (error != null) {
            record.put("error_type", error.javaClass.simpleName)
                .put("error_message", sanitizeDiagnosticMessage(error.message.orEmpty()))
                .put("error_origin", error.stackTrace.firstOrNull()?.let {
                    it.className.substringAfterLast('.') + "." + it.methodName + ":" + it.lineNumber
                } ?: "unknown")
        }
        try { onDiagnostic(record) } catch (_: Exception) { }
    }

    private fun sanitizeDiagnosticMessage(value: String): String = value
        .replace(Regex("(?i)bearer\\s+[^\\s,;]+"), "Bearer [REDACTED]")
        .replace(Regex("(?i)(token|authorization|password|secret)(\\s*[=:]\\s*)[^\\s,;]+"), "$1$2[REDACTED]")
        .replace(Regex("https?://[^\\s]+"), "[URL REDACTED]")
        .take(1200)

    companion object {
        internal fun pcm16Wav(samples: FloatArray, sampleRate: Int): ByteArray {
            require(samples.isNotEmpty() && sampleRate in 1..192000)
            val size = Math.multiplyExact(samples.size, 2)
            val buffer = ByteBuffer.allocate(Math.addExact(44, size)).order(ByteOrder.LITTLE_ENDIAN)
            buffer.put("RIFF".toByteArray(Charsets.US_ASCII)).putInt(36 + size)
            buffer.put("WAVEfmt ".toByteArray(Charsets.US_ASCII)).putInt(16)
            buffer.putShort(1.toShort()).putShort(1.toShort())
            buffer.putInt(sampleRate).putInt(sampleRate * 2)
            buffer.putShort(2.toShort()).putShort(16.toShort())
            buffer.put("data".toByteArray(Charsets.US_ASCII)).putInt(size)
            for (sample in samples) {
                require(sample.isFinite()) { "Invalid PCM sample" }
                val clipped = sample.coerceIn(-1.0f, 1.0f)
                buffer.putShort((clipped * 32767.0f).toInt().toShort())
            }
            return buffer.array()
        }
    }
}
