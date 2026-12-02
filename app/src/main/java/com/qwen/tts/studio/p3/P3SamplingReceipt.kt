package com.qwen.tts.studio.p3

import com.qwen.tts.studio.engine.QwenEngine
import org.json.JSONObject

/**
 * Diagnostic receipt from the parameters actually passed to JNI.
 * JNI arguments are not proof of runtime application. Keep unverified
 * properties explicit; never claim production qualification here.
 */
object P3SamplingReceipt {
    fun build(task: P3ClaimedTask, profile: P3SamplingProfile,
              submitted: QwenEngine.NativeParams, result: QwenEngine.NativeResult,
              termination: String): JSONObject {
        require(result.success && termination == "EOS") { "Synthesis did not finish with EOS" }
        val requested = task.payload.getJSONObject("generation_config")
            .getJSONObject("sampling_parameters")
        val expected = profile.paramsForTask(task)
        require(submitted.languageId == expected.languageId &&
            submitted.maxAudioTokens == expected.maxAudioTokens &&
            submitted.temperature == expected.temperature &&
            submitted.topP == expected.topP && submitted.topK == expected.topK &&
            submitted.repetitionPenalty == expected.repetitionPenalty &&
            submitted.seed == expected.seed) { "Submitted JNI parameters differ from task" }
        val jni = JSONObject()
            .put("temperature", submitted.temperature.toDouble())
            .put("top_k", submitted.topK)
            .put("top_p", submitted.topP.toDouble())
            .put("repetition_penalty", submitted.repetitionPenalty.toDouble())
            .put("max_audio_tokens", submitted.maxAudioTokens)
            .put("language_id", submitted.languageId)
            .put("seed", submitted.seed)
        return JSONObject()
            .put("sampling_profile", profile.id)
            .put("sampling_parameters_sha256", profile.canonicalHash)
            .put("sampling_parameters_requested", JSONObject(requested.toString()))
            .put("sampling_parameters_submitted_jni", jni)
            .put("sampling_parameters_applied", JSONObject())
            .put("sampling_parameters_unsupported", JSONObject()
                .put("do_sample", "No independent JNI argument")
                .put("max_new_tokens", "Distinct Android audio-frame budget"))
            .put("subtalker_policy", "backend_default_unmodified")
            .put("seed_requested", profile.seed)
            .put("seed_applied", false)
            .put("runtime_application_verified", false)
            .put("production_qualified", false)
            .put("termination", termination)
    }
}
