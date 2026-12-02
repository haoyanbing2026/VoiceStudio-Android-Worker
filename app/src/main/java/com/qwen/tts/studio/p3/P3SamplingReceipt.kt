package com.qwen.tts.studio.p3

import com.qwen.tts.studio.engine.QwenEngine
import org.json.JSONObject

/**
 * Diagnostic receipt compares JNI arguments with same-thread EOS generator evidence.
 * Backend equivalence and production qualification remain separate.
 */
object P3SamplingReceipt {
    fun build(task: P3ClaimedTask, profile: P3SamplingProfile,
              submitted: QwenEngine.NativeParams, result: QwenEngine.NativeResult,
              termination: String, nativeEvidence: String = "", production: Boolean = false): JSONObject {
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
        val applied = JSONObject()
        var verified = false
        val evidence = if (nativeEvidence.isBlank()) null else JSONObject(nativeEvidence)
        if (evidence != null) {
            fun floatMatches(key: String, value: Float): Boolean =
                evidence.getDouble(key).toFloat() == value
            require(floatMatches("temperature", submitted.temperature) &&
                floatMatches("top_p", submitted.topP) &&
                evidence.getInt("top_k") == submitted.topK &&
                floatMatches("repetition_penalty", submitted.repetitionPenalty) &&
                evidence.getInt("language_id") == submitted.languageId &&
                evidence.getInt("max_audio_frames") == submitted.maxAudioTokens &&
                evidence.getString("seed_requested").toLong() == submitted.seed &&
                evidence.getString("seed_resolved") == submitted.seed.toString() &&
                evidence.getBoolean("sampling_enabled") == profile.doSample &&
                !evidence.getBoolean("predictor_uses_shared_sampling")) { "Native generator evidence differs from submitted parameters" }
            for (key in listOf("top_k", "top_p", "repetition_penalty"))
                applied.put(key, requested.get(key))
            applied.put("temperature", if (profile.doSample) requested.getDouble("temperature") else 0.0)
                .put("do_sample", evidence.getBoolean("sampling_enabled"))
                .put("max_new_tokens", evidence.getInt("max_audio_frames"))
            verified = true
        }
        return JSONObject()
            .put("sampling_profile", profile.id)
            .put("sampling_parameters_sha256", profile.canonicalHash)
            .put("sampling_parameters_requested", JSONObject(requested.toString()))
            .put("sampling_parameters_submitted_jni", jni)
            .put("sampling_parameters_applied", applied)
            .put("native_sampling_evidence", evidence ?: JSONObject.NULL)
            .put("sampling_parameters_unsupported", JSONObject())
            .put("sampling_execution_contract", "qwen3-android-gguf-icl-v1")
            .put("sampling_execution_budget_unit", "audio_frames")
            .put("sampling_execution_predictor", if (evidence == null) JSONObject.NULL else JSONObject()
                .put("temperature", evidence.getDouble("predictor_temperature"))
                .put("top_k", evidence.getInt("predictor_top_k"))
                .put("top_p", evidence.getDouble("predictor_top_p")))
            .put("subtalker_policy", "backend_default_unmodified")
            .put("seed_requested", profile.seed)
            .put("seed_applied", verified)
            .put("seed", if (verified) profile.seed else JSONObject.NULL)
            .put("runtime_application_verified", verified)
            .put("subtalker_policy_native_equivalent", false)
            .put("production_qualified", production)
            .put("termination", termination)
    }
}
