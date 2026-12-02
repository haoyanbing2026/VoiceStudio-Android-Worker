package com.qwen.tts.studio.p3

import java.math.BigDecimal
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.Locale

data class P3SamplingParameters(
    val doSample: Boolean,
    val temperature: Double,
    val topK: Int,
    val topP: Double,
    val repetitionPenalty: Double,
    val maxNewTokens: Int,
)

object P3SamplingContract {
    const val SCHEMA = "voicestudio-qwen3-sampling-v1"
    const val SUBTALKER_POLICY = "backend_default_unmodified"

    val D1 = P3SamplingParameters(
        doSample = true,
        temperature = 1.10,
        topK = 50,
        topP = 1.0,
        repetitionPenalty = 1.05,
        maxNewTokens = 8192,
    )

    val D4 = P3SamplingParameters(
        doSample = true,
        temperature = 1.05,
        topK = 50,
        topP = 1.0,
        repetitionPenalty = 1.00,
        maxNewTokens = 8192,
    )

    fun validate(profileId: String, parameters: P3SamplingParameters): P3SamplingParameters {
        val profile = profileId.trim().uppercase(Locale.ROOT)
        require(profile in setOf("D1", "D4", "CUSTOM")) { "Unknown P3 sampling profile: $profileId" }
        require(parameters.temperature.isFinite() && parameters.temperature > 0.0 && parameters.temperature <= 2.0) {
            "temperature must be finite, greater than 0 and at most 2"
        }
        require(parameters.topP.isFinite() && parameters.topP > 0.0 && parameters.topP <= 1.0) {
            "top_p must be finite, greater than 0 and at most 1"
        }
        require(parameters.repetitionPenalty.isFinite() &&
            parameters.repetitionPenalty >= 0.5 && parameters.repetitionPenalty <= 2.0
        ) { "repetition_penalty must be between 0.5 and 2" }
        require(parameters.topK in 0..500) { "top_k must be an integer between 0 and 500" }
        require(parameters.maxNewTokens in 1..32768) {
            "max_new_tokens must be an integer between 1 and 32768"
        }
        when (profile) {
            "D1" -> require(parameters == D1) { "D1 is fixed; use CUSTOM for edited parameters" }
            "D4" -> require(parameters == D4) { "D4 is fixed; use CUSTOM for edited parameters" }
        }
        return parameters
    }

    /**
     * Byte-for-byte compatible with Python json.dumps(..., sort_keys=True,
     * separators=(",", ":")) for the supported scalar fields.
     */
    fun canonicalJson(profileId: String, parameters: P3SamplingParameters): String {
        val profile = profileId.trim().uppercase(Locale.ROOT)
        val p = validate(profile, parameters)
        return buildString {
            append("{\"parameters\":{")
            append("\"do_sample\":").append(p.doSample)
            append(",\"max_new_tokens\":").append(p.maxNewTokens)
            append(",\"repetition_penalty\":").append(pythonFloat(p.repetitionPenalty))
            append(",\"temperature\":").append(pythonFloat(p.temperature))
            append(",\"top_k\":").append(p.topK)
            append(",\"top_p\":").append(pythonFloat(p.topP))
            append("},\"profile_id\":\"").append(profile)
            append("\",\"schema\":\"").append(SCHEMA)
            append("\",\"subtalker_policy\":\"").append(SUBTALKER_POLICY)
            append("\"}")
        }
    }

    fun sha256(profileId: String, parameters: P3SamplingParameters): String {
        val bytes = canonicalJson(profileId, parameters).toByteArray(StandardCharsets.UTF_8)
        return MessageDigest.getInstance("SHA-256")
            .digest(bytes)
            .joinToString("") { "%02x".format(it) }
    }

    /** Executes the archived P3 D1/D4/CUSTOM golden vectors on the device. */
    fun verifyGoldenVectors(): Boolean {
        check(sha256("D1", D1) ==
            "4fce2499c98051616cf369ba4c71d8d18ad1175aa1c44bc7681aab43648c4562") {
            "P3 D1 sampling golden vector mismatch"
        }
        check(sha256("D4", D4) ==
            "5b2258170b742375286b3a6bba0bf73b89ffede2538c109fe6b2763054713860") {
            "P3 D4 sampling golden vector mismatch"
        }
        check(sha256("CUSTOM", P3SamplingParameters(true, 1.15, 60, 0.95, 1.0, 4096)) ==
            "1d2b105e63e2962a2d7047b463cfd3f1f1e63f9f25b7b65c6e3fc2480282eb6c") {
            "P3 CUSTOM sampling golden vector mismatch"
        }
        check(sha256("CUSTOM", P3SamplingParameters(false, 1.0, 0, 1.0, 1.0, 2048)) ==
            "141a560d05a7bedc52e039a1626a6714567de46a0de47c442afced6684056760") {
            "P3 CUSTOM greedy golden vector mismatch"
        }
        return true
    }

    private fun pythonFloat(value: Double): String {
        require(value.isFinite())
        val absolute = kotlin.math.abs(value)
        val decimal = BigDecimal.valueOf(value).stripTrailingZeros()
        if (absolute == 0.0) return if (value < 0.0) "-0.0" else "0.0"
        if (absolute >= 1.0e-4 && absolute < 1.0e16) {
            val plain = decimal.toPlainString()
            return if (plain.contains('.')) plain else "$plain.0"
        }
        val digits = decimal.unscaledValue().abs().toString()
        val exponent = digits.length - decimal.scale() - 1
        val mantissa = if (digits.length == 1) digits else digits.substring(0, 1) + "." + digits.substring(1)
        val sign = if (value < 0.0) "-" else ""
        val exponentSign = if (exponent >= 0) "+" else "-"
        val exponentDigits = kotlin.math.abs(exponent).toString().padStart(2, '0')
        return "$sign$mantissa" + "e" + exponentSign + exponentDigits
    }
}
