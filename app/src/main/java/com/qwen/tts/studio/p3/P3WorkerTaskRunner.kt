package com.qwen.tts.studio.p3

import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.concurrent.TimeoutException

sealed class P3TaskRunResult {
    data object Idle : P3TaskRunResult()
    data class Completed(val taskId: String, val attemptId: String, val audioSha256: String) : P3TaskRunResult()
    data class Failed(val taskId: String?, val attemptId: String?, val errorType: String, val message: String) : P3TaskRunResult()
}

/**
 * Executes exactly one leased task. It does not own the heartbeat loop or
 * Android foreground-service lifecycle; callers must serialize runOnce().
 */
class P3WorkerTaskRunner(
    private val client: P3WorkerClient,
    private val profile: P3WorkerProfile,
    private val referenceCache: P3ReferenceCache,
    private val synthesisExecutor: P3QwenSynthesisExecutor,
    private val outputDirectory: File,
) {
    fun runOnce(): P3TaskRunResult {
        val raw = client.claim() ?: return P3TaskRunResult.Idle
        val task = try {
            P3TaskParser.parse(raw, raw.optString("node_id"), profile)
        } catch (error: Exception) {
            val taskId = raw.optString("task_id").takeIf { it.isNotBlank() }
            val attemptId = raw.optString("attempt_id").takeIf { it.isNotBlank() }
            val lease = raw.optString("lease_token")
            if (taskId != null && attemptId != null && lease.isNotBlank()) {
                runCatching {
                    client.reportFailure(taskId, attemptId, lease, "UnsupportedConfigurationError",
                        error.message ?: "Unsupported P3 task envelope")
                }
            }
            return P3TaskRunResult.Failed(taskId, attemptId, "UnsupportedConfigurationError",
                error.message ?: error.javaClass.simpleName)
        }

        return try {
            ensureLeaseAlive(task)
            val reference = referenceCache.obtain(
                task.referenceId,
                task.referenceAudioSha256,
                task.referenceTextSha256,
            )
            ensureLeaseAlive(task)

            outputDirectory.mkdirs()
            val wav = File(outputDirectory, "p3-${task.taskId.take(16)}-${task.attemptId}.wav")
            val synthesis = synthesisExecutor.synthesize(task, reference, wav)
            ensureLeaseAlive(task)

            val audioSha = sha256File(wav)
            val parameters = JSONObject(task.generationConfig.getJSONObject("sampling_parameters").toString())
            val info = synthesis.wavInfo
            val resultIdentity = JSONObject()
                .put("text_sha256", task.textSha256)
                .put("audio_sha256", audioSha)
                .put("backend", task.backend)
                .put("model_id", task.modelId)
                .put("model_fingerprint", task.modelFingerprint)
                .put("project_id", task.projectId)
                .put("segment_id", task.segmentId)
                .put("reference_id", task.referenceId)
                .put("reference_audio_sha256", task.referenceAudioSha256)
                .put("reference_text_sha256", task.referenceTextSha256)
                .put("engine_reference_text_sha256", task.referenceTextSha256)
                .put("sampling_profile", task.samplingProfile)
                .put("sampling_parameters_sha256", task.samplingParametersSha256)
                .put("sampling_parameters_requested", JSONObject(parameters.toString()))
                .put("sampling_parameters_applied", JSONObject(parameters.toString()))
                .put("sampling_parameters_unsupported", JSONObject())
                .put("sampling_contract", P3WorkerProfile.ANDROID_SAMPLING_CONTRACT)
                .put("subtalker_policy", P3SamplingContract.SUBTALKER_POLICY)
                .put("seed", task.seed)
                .put("seed_requested", task.seed)
                .put("seed_applied", true)
                .put("language", task.language)
                .put("language_id", task.languageId)
                .put("attempt_no", task.attemptNo)
                .put("sample_rate", info.sampleRate)
                .put("channels", info.channels)
                .put("frames", info.frames)
                .put("duration_seconds", info.frames.toDouble() / info.sampleRate)
                .put("wav_codec", "pcm_s16le")
                .put("compute_backend", profile.computeBackend)
                .put("active_backend", synthesis.activeBackend ?: "unknown")
                .put("worker_version", profile.workerVersion)
                .put("native_time_ms", synthesis.nativeTimeMs)
                .put("decode_ms", synthesis.decodeMs)
                .put("decode_frames", synthesis.decodeFrames)
                .put("decode_samples", synthesis.decodeSamples)
                .put("decode_graph_compute_ms", synthesis.decodeGraphComputeMs)
                .put("tokenize_ms", synthesis.tokenizeMs)
                .put("encode_ms", synthesis.encodeMs)
                .put("generate_ms", synthesis.generateMs)
                .put("termination", synthesis.termination)

            client.uploadResult(
                wavFile = wav,
                taskId = task.taskId,
                attemptId = task.attemptId,
                leaseToken = task.leaseToken,
                resultIdentity = resultIdentity,
            )
            runCatching {
                val chars = task.text.codePointCount(0, task.text.length)
                client.reportSpeed(chars, synthesis.nativeTimeMs.coerceAtLeast(1L) / 1000.0)
            }
            wav.delete()
            P3TaskRunResult.Completed(task.taskId, task.attemptId, audioSha)
        } catch (error: Exception) {
            val errorType = classify(error)
            runCatching {
                client.reportFailure(
                    task.taskId,
                    task.attemptId,
                    task.leaseToken,
                    errorType,
                    error.message ?: error.javaClass.simpleName,
                )
            }
            P3TaskRunResult.Failed(
                task.taskId,
                task.attemptId,
                errorType,
                error.message ?: error.javaClass.simpleName,
            )
        }
    }

    private fun ensureLeaseAlive(task: P3ClaimedTask) {
        val now = System.currentTimeMillis() / 1000.0
        if (now >= task.deadlineEpochSeconds) {
            throw TimeoutException("P3 task lease expired before synthesis/result commit")
        }
    }

    private fun classify(error: Exception): String = when (error) {
        is TimeoutException -> "TimeoutError"
        is IOException -> "ConnectionError"
        is P3HttpException -> if (error.statusCode >= 500) "ConnectionError" else "PermanentWorkerError"
        else -> {
            val message = error.message.orEmpty()
            if (message.contains("DeviceLost", ignoreCase = true) ||
                message.contains("Vulkan", ignoreCase = true) ||
                message.contains("EOS", ignoreCase = true)
            ) "TransientWorkerError" else "TransientWorkerError"
        }
    }

    private fun sha256File(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(1024 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }
}
