package com.qwen.tts.studio.p3

import com.qwen.tts.studio.engine.QwenEngine
import org.json.JSONObject

/**
 * Canonical production profile parser. Keeps Manager token budget separate
 * from the Android audio-frame budget; does not claim backend equivalence.
 */
class P3SamplingProfile private constructor(
    val id: String,
    val canonicalHash: String,
    val temperature: Float,
    val repetitionPenalty: Float,
    val seed: Long,
) {
    val topK = 50
    val topP = 1.0f
    val requestedMaxNewTokens = 8192

    /** Frame budget must be supplied by the existing validated Android runtime policy. */
    fun nativeParams(languageId: Int, audioFrameBudget: Int): QwenEngine.NativeParams {
        require(audioFrameBudget > 0)
        return QwenEngine.NativeParams(
            languageId = languageId,
            maxAudioTokens = audioFrameBudget,
            temperature = temperature,
            topP = topP,
            topK = topK,
            repetitionPenalty = repetitionPenalty,
            seed = seed,
        )
    }

    companion object {
        fun fromTask(task: P3ClaimedTask): P3SamplingProfile {
            val cfg = task.payload.getJSONObject("generation_config")
            require(!cfg.has("variation_profile") || cfg.isNull("variation_profile")) {
                "Production profile cannot be combined with candidate variation"
            }
            val id = cfg.getString("sampling_profile")
            val (temperature, penalty, hash) = when (id) {
                "D1" -> Triple(1.10, 1.05, "4fce2499c98051616cf369ba4c71d8d18ad1175aa1c44bc7681aab43648c4562")
                "D4" -> Triple(1.05, 1.00, "5b2258170b742375286b3a6bba0bf73b89ffede2538c109fe6b2763054713860")
                else -> throw IllegalArgumentException("Unsupported production sampling profile")
            }
            val p = cfg.getJSONObject("sampling_parameters")
            require(p.length() == 6 &&
                p.opt("do_sample") == true &&
                number(p, "temperature") == temperature &&
                number(p, "top_k") == 50.0 &&
                number(p, "top_p") == 1.0 &&
                number(p, "repetition_penalty") == penalty &&
                number(p, "max_new_tokens") == 8192.0 &&
                cfg.getString("sampling_parameters_sha256") == hash) {
                "Non-canonical production sampling profile"
            }
            val seeds = cfg.optJSONArray("attempt_seeds")
            val index = task.attemptNo - 1
            require(index >= 0)
            val raw = if (seeds != null) {
                require(index < seeds.length()) { "Missing attempt seed" }
                seeds.get(index)
            } else {
                require(index == 0) { "Missing attempt seed" }
                cfg.get("seed")
            }
            require(raw is Int || raw is Long) { "Attempt seed must be an integer" }
            val seed = (raw as Number).toLong()
            require(seed >= 0) { "Invalid deterministic seed" }
            return P3SamplingProfile(id, hash, temperature.toFloat(), penalty.toFloat(), seed)
        }

        private fun number(p: JSONObject, key: String): Double {
            val v = p.get(key)
            require(v is Number) { "Invalid numeric sampling parameter" }
            return v.toDouble()
        }
    }
}
