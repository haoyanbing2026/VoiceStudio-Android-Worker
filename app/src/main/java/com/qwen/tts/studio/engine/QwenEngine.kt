package com.qwen.tts.studio.engine

class QwenEngine : AutoCloseable {
    private var nativePtr: Long = 0

    companion object {
        const val BACKEND_AUTO: Int = 0
        const val BACKEND_CPU: Int = 1
        const val BACKEND_GPU: Int = 2
    }

    class NativeParams(
        val languageId: Int = 2050,
        val instruction: String? = null,
        val speaker: String? = null,
        val maxAudioTokens: Int = 512,
        val temperature: Float = 0.9f,
        val topP: Float = 1.0f,
        val topK: Int = 50,
        val repetitionPenalty: Float = 1.05f,
        val seed: Long = -1L,
    )

    class NativeResult(
        val audio: FloatArray?,
        val sampleRate: Int,
        val success: Boolean,
        val errorMsg: String?,
        val timeMs: Long,
        val decodeMs: Long,
        val decodeFrames: Int,
        val decodeSamples: Long,
        val decodeGraphComputeMs: Long,
        val tokenizeMs: Long,
        val encodeMs: Long,
        val generateMs: Long,
    )

    class NativeCapabilities(
        val loaded: Boolean,
        val supportsCloning: Boolean,
        val supportsNamedSpeakers: Boolean,
        val supportsInstruction: Boolean,
        val speakerEmbeddingDim: Int,
        val modelKind: Int,
        val speakerCount: Int,
    )

    fun interface ProgressCallback {
        fun onProgress(tokensGenerated: Int, maxTokens: Int)
    }

    init {
        System.loadLibrary("qwen3_tts_jni")
        nativePtr = nativeInit()
    }

    fun loadModels(modelDir: String, modelName: String? = null): Boolean =
        nativeLoadModels(nativePtr, modelDir, modelName)

    fun synthesize(
        text: String,
        referenceWav: String? = null,
        speakerEmbeddingPath: String? = null,
        params: NativeParams = NativeParams(),
    ): NativeResult =
        nativeSynthesize(nativePtr, text, referenceWav, speakerEmbeddingPath, params)

    fun extractIclPrompt(wav: String, transcript: String, output: String): Boolean =
        nativeExtractIclPrompt(nativePtr, wav, transcript, output)

    fun synthesizeIcl(text: String, prompt: String, params: NativeParams): NativeResult =
        nativeSynthesizeWithIclPrompt(nativePtr, text, prompt, params)
            ?: error("Native ICL returned no result")

    private external fun nativeExtractIclPrompt(ptr: Long, wav: String, transcript: String, output: String): Boolean
    private external fun nativeSynthesizeWithIclPrompt(ptr: Long, text: String, prompt: String, params: NativeParams): NativeResult?

    fun getIclTermination(): String = when (nativeGetIclTermination()) {
        1 -> "GENERATION_ERROR"
        2 -> "TOKEN_LIMIT"
        3 -> "EOS"
        else -> "NOT_STARTED"
    }
    private external fun nativeGetIclTermination(): Int
    fun getEosTrace(): String = nativeGetEosTrace()
    /** Same-thread generator evidence; empty if no successful EOS generation. */
    fun getP3SamplingEvidence(): String = nativeGetP3SamplingEvidence()
    private external fun nativeGetP3SamplingEvidence(): String
    private external fun nativeRecoverCodec(checkpoint: String, tokenizer: String): FloatArray?
    fun recoverCodec(checkpoint: String, tokenizer: String): FloatArray? =
        nativeRecoverCodec(checkpoint, tokenizer)

    private external fun nativeGetEosTrace(): String
    fun getTransformerStageMs(): DoubleArray = nativeGetTransformerStageMs()
    private external fun nativeGetTransformerStageMs(): DoubleArray

    fun getLastError(): String? = nativeGetLastError(nativePtr)

    fun getActiveBackendName(): String? = nativeGetActiveBackendName()

    fun setBackendPreference(preference: Int): Boolean = nativeSetBackendPreference(preference)

    fun getCompiledBackendMask(): Int = nativeGetCompiledBackendMask()

    fun probeVulkan(): String = nativeProbeVulkan()
    private external fun nativeProbeVulkan(): String

    fun setCpuThreads(nThreads: Int): Boolean = nativeSetCpuThreads(nThreads)

    fun getCpuThreads(): Int = nativeGetCpuThreads()

    fun setProgressCallback(callback: ProgressCallback?): Boolean =
        nativeSetProgressCallback(nativePtr, callback)

    fun getModelCapabilities(): NativeCapabilities? =
        nativeGetModelCapabilities(nativePtr)

    fun extractSpeakerEmbedding(referenceWav: String, outputPath: String): Boolean =
        nativeExtractSpeakerEmbedding(nativePtr, referenceWav, outputPath)

    fun getAvailableSpeakers(): List<String> {
        val raw = nativeGetAvailableSpeakers(nativePtr).orEmpty()
        return raw.lineSequence()
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .toList()
    }

    override fun close() {
        if (nativePtr != 0L) {
            nativeFree(nativePtr)
            nativePtr = 0
        }
    }

    private external fun nativeInit(): Long
    private external fun nativeFree(ptr: Long)
    private external fun nativeSetBackendPreference(preference: Int): Boolean
    private external fun nativeGetCompiledBackendMask(): Int
    private external fun nativeSetCpuThreads(nThreads: Int): Boolean
    private external fun nativeGetCpuThreads(): Int
    private external fun nativeSetProgressCallback(ptr: Long, callback: ProgressCallback?): Boolean
    private external fun nativeGetActiveBackendName(): String?
    private external fun nativeLoadModels(ptr: Long, modelDir: String, modelName: String?): Boolean
    private external fun nativeSynthesize(
        ptr: Long,
        text: String,
        referenceWav: String?,
        speakerEmbeddingPath: String?,
        params: NativeParams?,
    ): NativeResult
    private external fun nativeGetLastError(ptr: Long): String?
    private external fun nativeGetModelCapabilities(ptr: Long): NativeCapabilities?
    private external fun nativeExtractSpeakerEmbedding(ptr: Long, referenceWav: String, outputPath: String): Boolean
    private external fun nativeGetAvailableSpeakers(ptr: Long): String?
}
