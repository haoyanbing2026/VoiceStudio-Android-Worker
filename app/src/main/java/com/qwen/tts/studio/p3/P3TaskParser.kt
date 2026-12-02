package com.qwen.tts.studio.p3

import com.qwen.tts.studio.engine.QwenEngine
import org.json.JSONObject
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.Locale

data class P3ClaimedTask(
    val taskId: String,
    val attemptId: String,
    val attemptNo: Int,
    val leaseToken: String,
    val deadlineEpochSeconds: Double,
    val timeoutSeconds: Int,
    val nodeId: String,
    val backend: String,
    val modelId: String,
    val modelFingerprint: String,
    val projectId: String,
    val segmentId: String,
    val text: String,
    val textSha256: String,
    val referenceId: String,
    val referenceAudioSha256: String,
    val referenceTextSha256: String,
    val language: String,
    val languageId: Int,
    val samplingProfile: String,
    val samplingParameters: P3SamplingParameters,
    val samplingParametersSha256: String,
    val seed: Long,
    val generationConfig: JSONObject,
) {
    fun nativeParams(): QwenEngine.NativeParams = QwenEngine.NativeParams(
        languageId = languageId,
        maxAudioTokens = samplingParameters.maxNewTokens,
        temperature = samplingParameters.temperature.toFloat(),
        topP = samplingParameters.topP.toFloat(),
        topK = samplingParameters.topK,
        repetitionPenalty = samplingParameters.repetitionPenalty.toFloat(),
        seed = seed,
        doSample = samplingParameters.doSample,
    )
}

/** Strict parser for the production P3 claim envelope; lab-only tasks are not executable. */
object P3TaskParser {
    private val languageIds = mapOf(
        "english" to 2050, "en" to 2050, "en-us" to 2050,
        "german" to 2053, "de" to 2053,
        "spanish" to 2054, "es" to 2054,
        "chinese" to 2055, "zh" to 2055, "zh-cn" to 2055, "mandarin" to 2055,
        "french" to 2061, "fr" to 2061,
        "japanese" to 2058, "ja" to 2058,
        "korean" to 2064, "ko" to 2064,
        "russian" to 2069, "ru" to 2069,
    )

    fun parse(raw: JSONObject, expectedNodeId: String, profile: P3WorkerProfile): P3ClaimedTask {
        profile.validate()
        val taskId = raw.getString("task_id")
        val attemptId = raw.getString("attempt_id")
        val attemptNo = raw.getInt("attempt_no")
        val leaseToken = raw.getString("lease_token")
        val deadline = raw.getDouble("deadline")
        val timeout = raw.getInt("timeout_seconds")
        val nodeId = raw.getString("node_id")
        val role = raw.optString("role")
        val backend = raw.getString("backend")
        val modelId = raw.getString("model_id")
        val modelFingerprint = raw.getString("model_fingerprint")
        require(nodeId == expectedNodeId) { "P3 claim belongs to another node" }
        require(role == "worker") { "P3 claim role is not worker" }
        require(backend == profile.backend && modelId == profile.modelId &&
            modelFingerprint == profile.modelFingerprint
        ) { "P3 task model/backend identity does not match the loaded Android worker" }
        require(taskId.isNotBlank() && attemptId.isNotBlank() && leaseToken.isNotBlank())
        require(attemptNo >= 1 && deadline > 0.0 && timeout > 0)

        val payload = raw.getJSONObject("payload")
        val text = payload.getString("text")
        require(text.isNotBlank()) { "P3 task text is empty" }
        val textSha = sha256(text)
        val projectId = payload.optString("project_id")
        val referenceId = payload.getString("reference_id")
        val referenceAudioSha = payload.getString("reference_audio_sha256").lowercase(Locale.ROOT)
        val referenceTextSha = payload.getString("reference_text_sha256").lowercase(Locale.ROOT)
        require(projectId.isNotBlank() && referenceId.isNotBlank())
        require(isSha256(referenceAudioSha) && isSha256(referenceTextSha)) {
            "P3 reference identity is incomplete"
        }

        val config = payload.getJSONObject("generation_config")
        val segmentId = payload.optString("segment_id").ifBlank {
            config.optString("p3_speech_index")
        }
        val language = config.optString("language").ifBlank { "Chinese" }
        val languageId = config.optInt("language_id", languageIds[language.trim().lowercase(Locale.ROOT)] ?: -1)
        require(languageId in languageIds.values) { "Unsupported Android P3 language: $language" }

        val samplingProfile = config.getString("sampling_profile").uppercase(Locale.ROOT)
        val p = config.getJSONObject("sampling_parameters")
        val sampling = P3SamplingParameters(
            doSample = p.getBoolean("do_sample"),
            temperature = p.getDouble("temperature"),
            topK = p.getInt("top_k"),
            topP = p.getDouble("top_p"),
            repetitionPenalty = p.getDouble("repetition_penalty"),
            maxNewTokens = p.getInt("max_new_tokens"),
        )
        P3SamplingContract.validate(samplingProfile, sampling)
        require(sampling.maxNewTokens <= ANDROID_MAX_AUDIO_TOKENS) {
            "P3 max_new_tokens exceeds Android Native limit"
        }
        val samplingHash = P3SamplingContract.sha256(samplingProfile, sampling)
        require(config.optString("sampling_parameters_sha256") == samplingHash) {
            "P3 sampling parameter SHA256 mismatch"
        }

        val seeds = config.optJSONArray("attempt_seeds")
        val seed = if (seeds != null) {
            require(attemptNo - 1 < seeds.length()) {
                "P3 task is missing the coordinator-assigned seed for this attempt"
            }
            seeds.getLong(attemptNo - 1)
        } else {
            config.getLong("seed")
        }
        require(seed in 0L..2_147_483_647L) { "P3 assigned seed is outside Android Native range" }

        return P3ClaimedTask(
            taskId = taskId,
            attemptId = attemptId,
            attemptNo = attemptNo,
            leaseToken = leaseToken,
            deadlineEpochSeconds = deadline,
            timeoutSeconds = timeout,
            nodeId = nodeId,
            backend = backend,
            modelId = modelId,
            modelFingerprint = modelFingerprint,
            projectId = projectId,
            segmentId = segmentId,
            text = text,
            textSha256 = textSha,
            referenceId = referenceId,
            referenceAudioSha256 = referenceAudioSha,
            referenceTextSha256 = referenceTextSha,
            language = language,
            languageId = languageId,
            samplingProfile = samplingProfile,
            samplingParameters = sampling,
            samplingParametersSha256 = samplingHash,
            seed = seed,
            generationConfig = config,
        )
    }

    private fun sha256(value: String): String =
        MessageDigest.getInstance("SHA-256")
            .digest(value.toByteArray(StandardCharsets.UTF_8))
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }

    private fun isSha256(value: String): Boolean =
        value.matches(Regex("(?i)[0-9a-f]{64}"))

    const val ANDROID_MAX_AUDIO_TOKENS = 8192
}
