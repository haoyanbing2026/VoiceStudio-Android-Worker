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
    val topK: Int,
    val topP: Float,
    val requestedMaxNewTokens: Int,
    val doSample: Boolean,
) {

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

    /** Mirrors the existing Studio frame-budget policy; no new decoder limit. */
    fun paramsForTask(task: P3ClaimedTask): QwenEngine.NativeParams {
        val text = task.payload.getString("text")
        require(text.isNotBlank()) { "Empty task text" }
        val cfg = task.payload.getJSONObject("generation_config")
        val language = cfg.getString("language").trim().lowercase(java.util.Locale.ROOT)
        val languageId = when (language) {
            "english" -> 2050
            "german" -> 2053
            "spanish" -> 2054
            "french" -> 2061
            "chinese" -> 2055
            "japanese" -> 2058
            "korean" -> 2064
            "russian" -> 2069
            else -> throw IllegalArgumentException("Unsupported task language")
        }
        require(doSample) { "Greedy native execution is not yet qualified" }
        val count = text.codePointCount(0, text.length)
        val safetyFrames = ((count.toLong() + 15L) * 12L).coerceIn(360L, 8192L).toInt()
        return nativeParams(languageId, minOf(requestedMaxNewTokens, safetyFrames))
    }

    companion object {
        fun fromTask(task: P3ClaimedTask): P3SamplingProfile {
            val cfg = task.payload.getJSONObject("generation_config")
            require(!cfg.has("variation_profile") || cfg.isNull("variation_profile")) {
                "Production profile cannot be combined with candidate variation"
            }
            require(cfg.getString("subtalker_policy") == "backend_default_unmodified") { "Unsupported subtalker policy" }
            val id = cfg.getString("sampling_profile").trim().uppercase(java.util.Locale.ROOT)
            val p = cfg.getJSONObject("sampling_parameters")
            val hash = canonicalHash(id, p)
            require(cfg.getString("sampling_parameters_sha256") == hash) { "Sampling parameter hash mismatch" }
            val temperature = number(p, "temperature")
            val penalty = number(p, "repetition_penalty")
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
            return P3SamplingProfile(id, hash, temperature.toFloat(), penalty.toFloat(), seed,
                p.getInt("top_k"), p.getDouble("top_p").toFloat(), p.getInt("max_new_tokens"), p.getBoolean("do_sample"))
        }

        /** Python json.dumps(sort_keys=True,separators=(",",":")) for the fixed schema.
         * Preserve integer versus floating-point JSON representation; never hash Float JNI values.
         */
        internal fun canonicalHash(id: String, p: JSONObject): String {
            require(id in setOf("D1", "D4", "CUSTOM"))
            val keys = listOf("do_sample", "max_new_tokens", "repetition_penalty", "temperature", "top_k", "top_p")
            require(p.length() == keys.size && keys.all { p.has(it) })
            require(p.get("do_sample") is Boolean)
            require(number(p, "temperature") > 0 && number(p, "temperature") <= 2)
            require(number(p, "top_p") > 0 && number(p, "top_p") <= 1)
            require(number(p, "repetition_penalty") in 0.5..2.0)
            for ((key, range) in listOf("top_k" to 0..500, "max_new_tokens" to 1..32768)) {
                val value = p.get(key)
                require((value is Int || value is Long) && (value as Number).toLong() in range.first.toLong()..range.last.toLong())
            }
            if (id != "CUSTOM") {
                require(p.getBoolean("do_sample") && p.getInt("top_k") == 50 &&
                    number(p, "top_p") == 1.0 && p.getInt("max_new_tokens") == 8192 &&
                    number(p, "temperature") == if (id == "D1") 1.10 else 1.05)
                require(number(p, "repetition_penalty") == if (id == "D1") 1.05 else 1.0)
            }
            val parameters = keys.joinToString(",", "{", "}") { key ->
                JSONObject.quote(key) + ":" + pythonScalar(p.get(key))
            }
            val canonical = "{\"parameters\":" + parameters + ",\"profile_id\":\"" + id +
                "\",\"schema\":\"voicestudio-qwen3-sampling-v1\",\"subtalker_policy\":\"backend_default_unmodified\"}"
            return java.security.MessageDigest.getInstance("SHA-256")
                .digest(canonical.toByteArray(Charsets.UTF_8))
                .joinToString("") { "%02x".format(it.toInt() and 255) }
        }

        private fun pythonScalar(v: Any): String {
            if (v is Boolean || v is Int || v is Long) return v.toString()
            require(v is Number)
            val d = v.toDouble()
            require(d.isFinite())
            // Find the shortest decimal that round-trips to the same binary64.
            val exact = java.math.BigDecimal(d)
            val decimal = (1..17).asSequence().map {
                exact.round(java.math.MathContext(it, java.math.RoundingMode.HALF_EVEN)).stripTrailingZeros()
            }.first { it.toDouble() == d }
            val exponent = decimal.precision() - decimal.scale() - 1
            if (exponent < -4 || exponent >= 16) {
                val mantissa = decimal.movePointLeft(exponent).stripTrailingZeros().toPlainString()
                return mantissa + "e" + (if (exponent < 0) "-" else "+") +
                    kotlin.math.abs(exponent).toString().padStart(2, '0')
            }
            val plain = decimal.toPlainString()
            return if (plain.contains('.')) plain else plain + ".0"
        }

        private fun number(p: JSONObject, key: String): Double {
            val v = p.get(key)
            require(v is Number && v.toDouble().isFinite()) { "Invalid numeric sampling parameter" }
            return v.toDouble()
        }
    }
}
