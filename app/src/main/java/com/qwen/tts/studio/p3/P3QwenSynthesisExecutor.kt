package com.qwen.tts.studio.p3

import com.qwen.tts.studio.engine.QwenEngine
import java.io.File
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

data class P3SynthesisReport(
    val wavFile: File,
    val wavInfo: P3WavInfo,
    val nativeTimeMs: Long,
    val decodeMs: Long,
    val decodeFrames: Int,
    val decodeSamples: Long,
    val decodeGraphComputeMs: Long,
    val tokenizeMs: Long,
    val encodeMs: Long,
    val generateMs: Long,
    val termination: String,
    val activeBackend: String?,
)

/**
 * Adapter over the existing, already-loaded A2 QwenEngine. It owns only the
 * Full-ICL prompt cache and WAV conversion; it does not load a second model.
 */
class P3QwenSynthesisExecutor(
    private val engine: QwenEngine,
    private val modelFingerprint: String,
    private val promptCacheDirectory: File,
) {
    init {
        require(modelFingerprint.matches(Regex("(?i)[0-9a-f]{64}"))) {
            "P3 synthesis executor requires a verified model fingerprint"
        }
    }

    fun synthesize(
        task: P3ClaimedTask,
        reference: P3ReferenceAssets,
        outputWav: File,
    ): P3SynthesisReport {
        require(task.modelFingerprint == modelFingerprint) { "P3 task model differs from the loaded model" }
        require(reference.referenceId == task.referenceId &&
            reference.audioSha256 == task.referenceAudioSha256 &&
            reference.textSha256 == task.referenceTextSha256
        ) { "P3 reference cache identity differs from the task" }
        promptCacheDirectory.mkdirs()
        val prompt = promptFile(task, reference)
        if (!prompt.isFile || prompt.length() <= 0L) {
            createPrompt(task, reference, prompt)
        }

        val result = engine.synthesizeIcl(task.text, prompt.absolutePath, task.nativeParams())
        if (!result.success) {
            throw IllegalStateException(result.errorMsg ?: "Android Native synthesis failed")
        }
        val termination = engine.getIclTermination()
        if (termination != "EOS") {
            throw IllegalStateException("P3 audio rejected: Native termination was $termination, not EOS")
        }
        val audio = result.audio ?: throw IllegalStateException("P3 Native synthesis returned no audio")
        require(result.sampleRate == 24000) { "P3 Native output sample rate was ${result.sampleRate}, expected 24000" }
        val wavInfo = P3WavWriter.writePcm16Mono24k(outputWav, audio)
        return P3SynthesisReport(
            wavFile = outputWav,
            wavInfo = wavInfo,
            nativeTimeMs = result.timeMs,
            decodeMs = result.decodeMs,
            decodeFrames = result.decodeFrames,
            decodeSamples = result.decodeSamples,
            decodeGraphComputeMs = result.decodeGraphComputeMs,
            tokenizeMs = result.tokenizeMs,
            encodeMs = result.encodeMs,
            generateMs = result.generateMs,
            termination = termination,
            activeBackend = engine.getActiveBackendName(),
        )
    }

    private fun promptFile(task: P3ClaimedTask, reference: P3ReferenceAssets): File {
        val identity = listOf(
            "voicestudio-p3-icl-prompt-v1",
            modelFingerprint,
            reference.referenceId,
            reference.audioSha256,
            reference.textSha256,
        ).joinToString("\u0000")
        val key = MessageDigest.getInstance("SHA-256")
            .digest(identity.toByteArray(StandardCharsets.UTF_8))
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
        return File(promptCacheDirectory, "$key.icl.json")
    }

    private fun createPrompt(task: P3ClaimedTask, reference: P3ReferenceAssets, target: File) {
        val temp = File(target.parentFile, target.name + ".part")
        try {
            if (!engine.extractIclPrompt(reference.audioFile.absolutePath, reference.transcript, temp.absolutePath)) {
                throw IllegalStateException("Native Full-ICL reference encoding failed")
            }
            require(temp.isFile && temp.length() > 0L) { "Native Full-ICL prompt file is missing" }
            try {
                Files.move(temp.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
            } catch (_: java.nio.file.AtomicMoveNotSupportedException) {
                Files.move(temp.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
        } finally {
            temp.delete()
        }
    }
}
