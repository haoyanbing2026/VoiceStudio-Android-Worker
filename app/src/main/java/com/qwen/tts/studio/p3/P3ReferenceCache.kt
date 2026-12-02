package com.qwen.tts.studio.p3

import java.io.File
import java.nio.charset.StandardCharsets
import java.security.MessageDigest

data class P3ReferenceAssets(
    val referenceId: String,
    val audioSha256: String,
    val textSha256: String,
    val audioFile: File,
    val textFile: File,
    val transcript: String,
)

/**
 * Content-addressed cache for P3 reference assets. Reference IDs are never
 * used as path components; both files are re-hashed before every cache hit.
 */
class P3ReferenceCache(
    private val client: P3WorkerClient,
    private val cacheDirectory: File,
) {
    fun obtain(
        referenceId: String,
        audioSha256: String,
        textSha256: String,
    ): P3ReferenceAssets {
        require(referenceId.isNotBlank())
        require(audioSha256.matches(Regex("(?i)[0-9a-f]{64}")))
        require(textSha256.matches(Regex("(?i)[0-9a-f]{64}")))
        cacheDirectory.mkdirs()
        val key = sha256("$referenceId\u0000${audioSha256.lowercase()}\u0000${textSha256.lowercase()}")
        val audio = File(cacheDirectory, "$key.wav")
        val text = File(cacheDirectory, "$key.txt")
        client.downloadReference(referenceId, "audio", audioSha256, textSha256, audio)
        client.downloadReference(referenceId, "text", audioSha256, textSha256, text)
        val transcript = text.readText(StandardCharsets.UTF_8)
        require(transcript.isNotBlank()) { "P3 reference transcript is empty" }
        return P3ReferenceAssets(
            referenceId = referenceId,
            audioSha256 = audioSha256.lowercase(),
            textSha256 = textSha256.lowercase(),
            audioFile = audio,
            textFile = text,
            transcript = transcript,
        )
    }

    private fun sha256(value: String): String =
        MessageDigest.getInstance("SHA-256")
            .digest(value.toByteArray(StandardCharsets.UTF_8))
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
}
