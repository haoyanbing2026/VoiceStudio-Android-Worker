package com.qwen.tts.android

import android.content.Context
import android.system.Os
import com.qwen.tts.studio.engine.QwenEngine
import com.qwen.tts.studio.p3.P3TaskRunner
import com.qwen.tts.studio.p3.P3DiagnosticJournal
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest

/**
 * Service-owned engine for Worker-only builds. All methods must be called on
 * the same serial executor; never instantiate alongside an active Studio.
 * Native device loss quarantines the engine until process restart.
 */
internal class P3ResidentRuntime(
    context: Context,
    private val modelDir: File,
    private val talkerName: String,
    private val tokenizerName: String,
    private val expectedModelFingerprint: String,
    private val onProgress: (Int, Int) -> Unit = { _, _ -> },
) : P3TaskRunner.Runtime, AutoCloseable {
    private val files = context.applicationContext.filesDir
    private val diagnosticJournal by lazy { P3DiagnosticJournal(File(files, "p3-diagnostics")) }
    private var engine: QwenEngine? = null
    private var modelDigests: List<Pair<String, ByteArray>>? = null
    private var owner: Thread? = null
    private var poisoned = false
    private var closed = false
    private fun recordLifecycle(event: String) {
        runCatching {
            diagnosticJournal.append(JSONObject()
                .put("timestamp_epoch_ms", System.currentTimeMillis())
                .put("event", event)
                .put("process_id", android.os.Process.myPid()))
        }
    }

    private fun requireOwner() {
        val current = Thread.currentThread()
        if (owner == null) owner = current
        check(owner === current) { "Resident engine requires serial owner thread" }
    }

    private fun digests(): List<Pair<String, ByteArray>> =
        modelDigests ?: listOf(tokenizerName, talkerName).map { name ->
            val file = File(modelDir, name)
            require(file.isFile && file.length() > 0) { "Missing model: $name" }
            val size = file.length()
            val modified = file.lastModified()
            val digest = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buffer = ByteArray(1024 * 1024)
                while (true) {
                    val n = input.read(buffer)
                    if (n < 0) break
                    digest.update(buffer, 0, n)
                }
            }
            check(file.length() == size && file.lastModified() == modified)
            name to digest.digest()
        }.also { modelDigests = it }

    /** Canonical Android GGUF fingerprint, independent of filesystem paths. */
    fun verifyModelIdentity(): String {
        requireOwner()
        val digest = MessageDigest.getInstance("SHA-256")
        digest.update("voicestudio-android-gguf-v1".toByteArray(Charsets.UTF_8))
        for ((name, hash) in digests()) {
            digest.update(0.toByte())
            digest.update(name.toByteArray(Charsets.UTF_8))
            digest.update(0.toByte())
            digest.update(hash)
        }
        val actual = digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
        require(actual == expectedModelFingerprint) { "Android model fingerprint mismatch" }
        return actual
    }

    /** Called on the resident owner thread before registration, once per process. */
    fun verifyGpuBeforeRegistration() {
        requireOwner()
        check(!processPoisoned) { "Native environment quarantined" }
        if (gpuPreflightPassed) return
        val dir = File(files, "p3-diagnostics").apply { mkdirs() }
        val trace = File.createTempFile("preflight-", ".stages", dir)
        val key = "VOICESTUDIO_DECODER_TRACE"
        val previous = Os.getenv(key)
        recordLifecycle("GPU_PREFLIGHT_BEGIN")
        try {
            Os.setenv(key, trace.absolutePath, true)
            nativeEnvironmentUsed = true
            val status = QwenEngine().use { it.probeVulkan() }
            trace.useLines { lines -> lines.forEach { markLost(it) } }
            recordLifecycle(status)
            if (status != "GPU_PREFLIGHT_OK" || processPoisoned) {
                processPoisoned = true
                poisoned = true
                error("GPU preflight rejected: " + status)
            }
            gpuPreflightPassed = true
        } catch (e: Exception) {
            processPoisoned = true
            poisoned = true
            recordLifecycle("GPU_PREFLIGHT_REJECTED")
            throw e
        } finally {
            if (previous == null) Os.unsetenv(key) else Os.setenv(key, previous, true)
        }
    }

    private fun load(): QwenEngine {
        engine?.let { return it }
        verifyModelIdentity()
        recordLifecycle("NATIVE_ENGINE_LOAD_BEGIN")
        val native = QwenEngine()
        engine = native
        try {
            check(native.setBackendPreference(QwenEngine.BACKEND_AUTO))
            val cores = Runtime.getRuntime().availableProcessors()
            native.setCpuThreads(if (cores >= 8) 6 else if (cores >= 4) 4 else cores.coerceAtLeast(1))
            Os.setenv("VOICESTUDIO_GENERATION_THREADS", "0", true)
            Os.setenv("VOICESTUDIO_PREDICTOR_THREADS", "4", true)
            Os.setenv("VOICESTUDIO_DECODER_THREADS", "0", true)
            for (key in listOf("CPU_QKV", "CPU_FFN", "GRAPH_REUSE", "CPU_VIEW_ELISION", "NUMERIC_AUDIT"))
                Os.setenv("VOICESTUDIO_PREDICTOR_" + key,
                    if (key == "CPU_QKV" || key == "CPU_FFN") "1" else "0", true)
            for (key in listOf("QKV", "FFN", "SOFTMAX"))
                Os.setenv("VOICESTUDIO_PREDICTOR_FUSED_" + key, "0", true)
            check(native.loadModels(modelDir.absolutePath, talkerName)) {
                native.getLastError() ?: "Native model load failed"
            }
            native.setProgressCallback { frames, max -> runCatching { onProgress(frames, max) }; Unit }
            nativeEnvironmentUsed = true
            recordLifecycle("NATIVE_ENGINE_LOAD_COMPLETE")
            return native
        } catch (e: Exception) {
            markLost(e.message.orEmpty())
            if (!poisoned) native.close()
            engine = null
            throw e
        }
    }

    private fun markLost(value: String) {
        if (value.contains("DeviceLost", true) || value.contains("VK_ERROR_DEVICE_LOST", true)) {
            val firstLoss = !processPoisoned
            poisoned = true
            processPoisoned = true
            if (firstLoss) runCatching {
                diagnosticJournal.append(JSONObject()
                    .put("timestamp_epoch_ms", System.currentTimeMillis())
                    .put("event", "VULKAN_DEVICE_LOST_QUARANTINE")
                    .put("process_id", android.os.Process.myPid()))
            }
        }
    }

    private fun prompt(native: QwenEngine, request: P3TaskRunner.Request): File {
        val transcript = request.reference.text.readText(Charsets.UTF_8).trim()
        require(transcript.isNotBlank())
        val digest = MessageDigest.getInstance("SHA-256")
        request.reference.audio.inputStream().use { input ->
            val buffer = ByteArray(65536)
            while (true) {
                val n = input.read(buffer)
                if (n < 0) break
                digest.update(buffer, 0, n)
            }
        }
        digest.update(0.toByte())
        digest.update(transcript.toByteArray(Charsets.UTF_8))
        digest.update(0.toByte())
        digest.update("4562731:icl-cache-v6-pcm24-reference-normalization".toByteArray(Charsets.UTF_8))
        for ((name, hash) in digests()) {
            digest.update(0.toByte())
            digest.update(name.toByteArray(Charsets.UTF_8))
            digest.update(0.toByte())
            digest.update(hash)
        }
        val key = digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
        val dir = File(files, "a1-prompts").apply { mkdirs() }
        val target = File(dir, "$key.json")
        val referenceHash = sha256(request.reference.audio)
        if (target.isFile && target.length() > 0) {
            recordPromptStage("PROMPT_CACHE_HIT", referenceHash, request.reference.audio.length())
            return target
        }
        recordPromptStage("PROMPT_CACHE_MISS", referenceHash, request.reference.audio.length())
        val temp = File.createTempFile("p3-prompt-", ".json", dir)
        try {
            // The bundled native WAV reader accepts PCM16/PCM32/Float32, but
            // not PCM24. Normalize only PCM24 references; preserve the
            // Manager-verified source file and its SHA-256 identity.
            recordPromptStage("PCM24_NORMALIZATION_START", referenceHash, request.reference.audio.length())
            val normalizedReference = try {
                P3ReferenceWavNormalizer.normalizeIfRequired(request.reference.audio, dir)
            } catch (error: Exception) {
                recordPromptStage("PCM24_NORMALIZATION_FAILED", referenceHash,
                    request.reference.audio.length(), error)
                throw error
            }
            if (normalizedReference != null) {
                recordPromptStage("PCM24_NORMALIZATION_COMPLETE", referenceHash, normalizedReference.length())
            } else {
                recordPromptStage("REFERENCE_NATIVE_FORMAT_PASSTHROUGH", referenceHash, request.reference.audio.length())
            }
            try {
                val referenceForNative = normalizedReference ?: request.reference.audio
                recordPromptStage("ICL_PROMPT_EXTRACTION_START", referenceHash, referenceForNative.length())
                val extracted = native.extractIclPrompt(
                    referenceForNative.absolutePath, transcript, temp.absolutePath
                )
                if (!extracted) {
                    val message = native.getLastError() ?: "native extractor returned false"
                    recordPromptStage("ICL_PROMPT_EXTRACTION_FAILED", referenceHash, referenceForNative.length(),
                        IllegalStateException(message))
                    error("ICL prompt extraction failed: $message")
                }
                check(temp.length() > 0) { "ICL prompt extraction returned success but produced an empty file" }
                recordPromptStage("ICL_PROMPT_EXTRACTION_COMPLETE", referenceHash, referenceForNative.length())
            } finally {
                normalizedReference?.delete()
            }
            check(temp.length() > 0 && temp.renameTo(target)) {
                "ICL prompt extraction produced an empty or unpublishable cache file"
            }
            recordPromptStage("PROMPT_CACHE_PUBLISHED", referenceHash, target.length())
            return target
        } catch (error: Exception) {
            recordPromptStage("PROMPT_PREPARATION_FAILED", referenceHash, request.reference.audio.length(), error)
            throw error
        } finally { temp.delete() }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                if (count > 0) digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
    }

    private fun recordPromptStage(stage: String, referenceHash: String, bytes: Long, error: Exception? = null) {
        val record = JSONObject()
            .put("timestamp_epoch_ms", System.currentTimeMillis())
            .put("event", stage)
            .put("reference_audio_sha256", referenceHash)
            .put("reference_bytes", bytes)
        if (error != null) {
            record.put("error_type", error.javaClass.simpleName)
                .put("error_message", error.message.orEmpty().take(1200))
                .put("error_origin", error.stackTrace.firstOrNull()?.let {
                    it.className.substringAfterLast('.') + "." + it.methodName + ":" + it.lineNumber
                } ?: "unknown")
        }
        diagnosticJournal.append(record)
    }

    override fun synthesize(request: P3TaskRunner.Request): P3TaskRunner.Output {
        requireOwner()
        check(!closed && !poisoned && !processPoisoned) { "Resident runtime unavailable; restart after DeviceLost" }
        val dir = File(files, "p3-diagnostics").apply { mkdirs() }
        val trace = File.createTempFile("resident-", ".stages", dir)
        val policy = stagedDecoderPolicy() + mapOf(
            "VOICESTUDIO_DECODER_TRACE" to trace.absolutePath,
            "VOICESTUDIO_P3_INDEPENDENT_PREDICTOR" to "1")
        val previous = policy.keys.associateWith { Os.getenv(it) }
        try {
            // Capture native warnings during model loading and prompt extraction too.
            Os.setenv("VOICESTUDIO_DECODER_TRACE", trace.absolutePath, true)
            val native = load()
            val prompt = prompt(native, request)
            policy.forEach { (key, value) -> Os.setenv(key, value, true) }
            val result = native.synthesizeIcl(request.text, prompt.absolutePath, request.params)
            markLost(result.errorMsg.orEmpty())
            trace.useLines { lines -> lines.forEach { markLost(it) } }
            check(!poisoned) { "Vulkan DeviceLost; restart app" }
            return P3TaskRunner.Output(result, native.getIclTermination(), native.getP3SamplingEvidence())
        } catch (e: Exception) {
            markLost(e.message.orEmpty())
            // Native exceptions may report device loss only in the stage trace.
            runCatching { trace.useLines { lines -> lines.forEach { markLost(it) } } }
            throw e
        } finally {
            previous.forEach { (key, value) ->
                if (value == null) Os.unsetenv(key) else Os.setenv(key, value, true)
            }
        }
    }

    override fun close() {
        requireOwner()
        if (closed) return
        closed = true
        val native = engine
        if (native != null) {
            if (!poisoned && !processPoisoned) {
                recordLifecycle("NATIVE_ENGINE_CLOSE_BEGIN")
                try {
                    native.close()
                    recordLifecycle("NATIVE_ENGINE_CLOSE_COMPLETE")
                } catch (e: Exception) {
                    processPoisoned = true
                    recordLifecycle("NATIVE_ENGINE_CLOSE_FAILED")
                    throw e
                } finally { engine = null }
            } else {
                recordLifecycle("NATIVE_ENGINE_CLOSE_QUARANTINED")
                engine = null
            }
        }
    }

    companion object {
        @Volatile private var processPoisoned = false
        @Volatile private var gpuPreflightPassed = false
        @Volatile private var nativeEnvironmentUsed = false
        fun requiresProcessRestart(): Boolean = processPoisoned
        // A clean native close does not necessarily discard driver-level process caches.
        fun hasUsedNativeEnvironment(): Boolean = nativeEnvironmentUsed
    }
}
