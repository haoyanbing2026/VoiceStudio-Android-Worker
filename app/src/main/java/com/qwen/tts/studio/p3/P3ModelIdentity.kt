package com.qwen.tts.studio.p3

import java.io.File
import java.nio.charset.StandardCharsets
import java.security.MessageDigest

/**
 * Stable Android model identity based on the actual model files, not paths or
 * timestamps. The digest provider can reuse the app's verified SHA256 cache.
 */
object P3ModelIdentity {
    private const val SCHEMA = "voicestudio-p3-android-model-v1"

    fun fingerprint(
        modelId: String,
        files: List<File>,
        digestProvider: (File) -> ByteArray,
    ): String {
        require(modelId.isNotBlank()) { "Android model_id is required" }
        require(files.isNotEmpty()) { "At least one model file is required" }
        val ordered = files.sortedBy { it.name }
        require(ordered.map { it.name }.distinct().size == ordered.size) {
            "Android model file names must be unique"
        }
        val digest = MessageDigest.getInstance("SHA-256")
        fun addText(value: String) {
            digest.update(value.toByteArray(StandardCharsets.UTF_8))
            digest.update(0.toByte())
        }
        addText(SCHEMA)
        addText(modelId)
        addText(ordered.size.toString())
        for (file in ordered) {
            require(file.isFile && file.length() > 0L) { "Missing or empty model file: ${file.name}" }
            val fileDigest = digestProvider(file)
            require(fileDigest.size == 32) { "Model SHA256 provider returned an invalid digest" }
            addText(file.name)
            addText(file.length().toString())
            digest.update(fileDigest)
            digest.update(0.toByte())
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }

    fun createProfile(
        variantId: String,
        files: List<File>,
        computeBackend: String,
        workerVersion: String,
        digestProvider: (File) -> ByteArray,
    ): P3WorkerProfile {
        require(variantId.isNotBlank()) { "Android model variant is required" }
        val modelId = "qwen3-tts-0.6b-base-" + variantId.trim()
        return P3WorkerProfile(
            backend = P3WorkerProfile.ANDROID_BACKEND,
            modelId = modelId,
            modelFingerprint = fingerprint(modelId, files, digestProvider),
            workerVersion = workerVersion,
            computeBackend = computeBackend,
        )
    }
}
