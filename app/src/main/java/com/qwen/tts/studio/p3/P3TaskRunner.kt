package com.qwen.tts.studio.p3

import android.os.Looper
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * One isolated task execution. The injected runtime must exclusively own
 * the existing Studio engine and its process-global native policy.
 * No production service calls this runner until Manager qualification.
 */
class P3TaskRunner(
    private val client: P3WorkerClient,
    private val cache: P3ReferenceCache,
    private val slot: P3TaskSlot,
    private val runtime: Runtime,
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
    )

    data class DiagnosticResult(val wav: ByteArray, val identity: JSONObject)

    /** Run a supplied isolated claim without registering, polling or uploading. */
    fun executeDiagnostic(task: P3ClaimedTask): DiagnosticResult {
        check(Looper.myLooper() != Looper.getMainLooper()) { "Synthesis must run off main thread" }
        val ticket = slot.reserve(task)
        try {
            val current = ticket.task
            val profile = P3SamplingProfile.fromTask(current)
            val params = profile.paramsForTask(current)
            val reference = client.ensureReference(ticket.referenceId, ticket.audioSha256,
                ticket.textSha256, cache)
            slot.requireCurrent(ticket)
            val output = runtime.synthesize(Request(current.payload.getString("text"), reference, params))
            slot.requireCurrent(ticket)
            val receipt = P3SamplingReceipt.build(current, profile, params, output.result, output.termination)
            val samples = requireNotNull(output.result.audio) { "Missing synthesized audio" }
            val wav = pcm16Wav(samples, output.result.sampleRate)
            receipt.put("task_id", current.taskId)
                .put("attempt_id", current.attemptId)
                .put("attempt_no", current.attemptNo)
                .put("reference_audio_sha256", ticket.audioSha256)
                .put("reference_text_sha256", ticket.textSha256)
            return DiagnosticResult(wav, receipt)
        } finally {
            // No acknowledgement: a diagnostic must never mark a production task completed.
            slot.release(ticket, acknowledged = false)
        }
    }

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
