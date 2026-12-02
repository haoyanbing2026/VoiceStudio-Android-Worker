package com.qwen.tts.studio.p3

import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.net.URLEncoder
import java.nio.charset.StandardCharsets
import java.util.Locale

/**
 * Android's transport-only P3 profile.
 *
 * The local synthesis engine remains independent. This client deliberately
 * implements only node lifecycle and task discovery in this first adapter
 * slice; task execution, reference transfer and result upload are added only
 * after the Android qualification and sampling contracts are approved.
 */
data class P3WorkerProfile(
    val backend: String,
    val modelId: String,
    val modelFingerprint: String,
    val platform: String = ANDROID_PLATFORM,
    val samplingContract: String = ANDROID_SAMPLING_CONTRACT,
    val workerVersion: String,
    val computeBackend: String = "unspecified",
) {
    fun validate() {
        require(backend.isNotBlank()) { "P3 backend is required" }
        require(modelId.isNotBlank()) { "P3 model_id is required" }
        require(modelFingerprint.matches(Regex("(?i)[0-9a-f]{64}"))) {
            "P3 model_fingerprint must be a SHA-256 hex digest"
        }
        require(platform == ANDROID_PLATFORM) { "Unsupported Android Worker platform: $platform" }
        require(samplingContract.isNotBlank()) { "P3 sampling_contract is required" }
        require(workerVersion.isNotBlank()) { "P3 worker_version is required" }
        require(computeBackend.isNotBlank()) { "P3 compute_backend is required" }
    }

    fun toJson(): JSONObject {
        validate()
        return JSONObject()
            .put("backend", backend)
            .put("model_id", modelId)
            .put("model_fingerprint", modelFingerprint.lowercase(Locale.ROOT))
            .put("platform", platform)
            .put("sampling_contract", samplingContract)
            .put("worker_version", workerVersion)
            .put("compute_backend", computeBackend)
    }

    companion object {
        const val ANDROID_BACKEND = "qwen3_tts_cpp"
        const val ANDROID_PLATFORM = "android-arm64"
        const val ANDROID_SAMPLING_CONTRACT = "voicestudio-qwen3-android-native-v1"
    }
}

data class P3NodeControl(
    val enabled: Boolean,
    val updateState: String,
    val updateVersion: String?,
    val raw: JSONObject,
)

internal object P3AndroidQualification {
    const val MANAGER_SIDE_ANDROID_QUALIFICATION_DEPLOYED = false
}

class P3HttpException(
    val statusCode: Int,
    val responseBody: String,
    message: String,
) : IllegalStateException(message)

/**
 * Minimal authenticated P3 HTTP client for the Android Worker lifecycle.
 *
 * Cleartext HTTP is accepted only for loopback laboratory endpoints. Remote
 * endpoints must use HTTPS. Android production registration is separately
 * gated until the Manager's Android qualification predicate is deployed.
 */
class P3WorkerClient(
    baseUrl: String,
    private val bearerToken: String,
    private val nodeId: String,
    private val profile: P3WorkerProfile,
    private val activeLimit: Int = 1,
    private val connectTimeoutMs: Int = DEFAULT_CONNECT_TIMEOUT_MS,
    private val readTimeoutMs: Int = DEFAULT_READ_TIMEOUT_MS,
) {
    private val baseUrl: String = normalizeBaseUrl(baseUrl)

    init {
        require(bearerToken.isNotBlank()) { "P3 bearer token is required" }
        require(nodeId.matches(Regex("[A-Za-z0-9_.-]{1,100}"))) { "Invalid P3 node_id" }
        require(activeLimit >= 1) { "P3 active_limit must be at least one" }
        require(connectTimeoutMs in 1..120_000) { "Invalid P3 connect timeout" }
        require(readTimeoutMs in 1..300_000) { "Invalid P3 read timeout" }
        profile.validate()
        check(isLoopback(baseUrl) || P3AndroidQualification.MANAGER_SIDE_ANDROID_QUALIFICATION_DEPLOYED) {
            "Remote Android P3 access is disabled until Manager-side Android qualification is deployed"
        }
    }

    fun health(): JSONObject {
        val response = requestJson("GET", "/api/p3/health")
        if (response.optString("status") != "ok" ||
            response.optString("service") != "voicestudio-p3" ||
            response.optInt("api_version", -1) != API_VERSION
        ) {
            throw IllegalStateException("P3 health response does not match API v$API_VERSION")
        }
        return response
    }

    fun register(): JSONObject {
        if (!isLoopback(baseUrl) && !P3AndroidQualification.MANAGER_SIDE_ANDROID_QUALIFICATION_DEPLOYED) {
            throw IllegalStateException(
                "Android production registration is disabled until Manager-side Android qualification is deployed"
            )
        }
        val body = JSONObject()
            .put("node_id", nodeId)
            .put("role", "worker")
            .put("active_limit", activeLimit)
            .put("profile", profile.toJson())
        return requestJson("POST", "/api/p3/register", body)
    }

    fun heartbeat(): JSONObject =
        requestJson("POST", "/api/p3/heartbeat", JSONObject().put("node_id", nodeId))

    /**
     * Re-register only after the Manager explicitly reports an unknown node.
     * Authentication, transport and unrelated server failures are propagated.
     */
    fun heartbeatOrRegister(): String {
        return try {
            heartbeat()
            "heartbeat"
        } catch (error: P3HttpException) {
            if (error.statusCode != 400 ||
                !error.message.orEmpty().contains("unknown node", ignoreCase = true)
            ) {
                throw error
            }
            register()
            heartbeat()
            "registered"
        }
    }

    fun nodeControl(): P3NodeControl {
        val encodedNodeId = URLEncoder.encode(nodeId, StandardCharsets.UTF_8.name())
        val response = requestJson("GET", "/api/p3/node/control?node_id=$encodedNodeId")
        if (!response.has("enabled") || !response.has("update_state")) {
            throw IllegalStateException("P3 node control response is incomplete")
        }
        val updateValue = response.opt("update_version")
        val updateVersion = if (updateValue == null || updateValue === JSONObject.NULL) {
            null
        } else {
            updateValue.toString().takeIf { it.isNotBlank() }
        }
        return P3NodeControl(
            enabled = response.optBoolean("enabled", false),
            updateState = response.optString("update_state", "unknown"),
            updateVersion = updateVersion,
            raw = response,
        )
    }

    /**
     * Returns null for {"task": null}; a non-null task remains opaque until
     * the Android task payload and sampling contracts are implemented.
     */
    fun claim(): JSONObject? {
        val response = requestJson("POST", "/api/p3/claim", JSONObject().put("node_id", nodeId))
        val task = response.opt("task")
        if (task == null || task === JSONObject.NULL) return null
        return task as? JSONObject
            ?: throw IllegalStateException("P3 claim response task is not an object")
    }

    private fun requestJson(method: String, path: String, body: JSONObject? = null): JSONObject {
        val raw = request(method, path, body?.toString()?.toByteArray(StandardCharsets.UTF_8))
        return try {
            JSONObject(raw)
        } catch (error: Exception) {
            throw IllegalStateException("P3 returned invalid JSON for $path", error)
        }
    }

    private fun request(method: String, path: String, body: ByteArray? = null): String {
        require(path.startsWith("/") && !path.startsWith("//") &&
            !path.contains('\r') && !path.contains('\n')
        ) { "Invalid P3 API path" }

        val connection = (URL(baseUrl + path).openConnection() as HttpURLConnection).apply {
            requestMethod = method
            connectTimeout = connectTimeoutMs
            readTimeout = readTimeoutMs
            useCaches = false
            instanceFollowRedirects = false
            setRequestProperty("Authorization", "Bearer $bearerToken")
            setRequestProperty("Accept", "application/json")
            if (body != null) {
                doOutput = true
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
                setFixedLengthStreamingMode(body.size)
            }
        }

        try {
            if (body != null) {
                connection.outputStream.use { it.write(body) }
            }
            val status = connection.responseCode
            val stream = if (status in 200..299) connection.inputStream else connection.errorStream
            val response = stream?.use { readBounded(it, MAX_JSON_RESPONSE_BYTES) }.orEmpty()
            if (status !in 200..299) {
                val detail = try {
                    val json = JSONObject(response)
                    json.optString("message").ifBlank { json.optString("error") }
                } catch (_: Exception) {
                    response.take(500)
                }
                throw P3HttpException(status, response, "P3 HTTP $status: $detail")
            }
            return response
        } finally {
            connection.disconnect()
        }
    }

    private fun readBounded(input: InputStream, limit: Int): String {
        val output = ByteArrayOutputStream()
        val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
        while (true) {
            val count = input.read(buffer)
            if (count < 0) break
            if (output.size() + count > limit) {
                throw IllegalStateException("P3 JSON response exceeds $limit bytes")
            }
            output.write(buffer, 0, count)
        }
        return output.toString(StandardCharsets.UTF_8.name())
    }

    companion object {
        const val API_VERSION = 1
        const val DEFAULT_CONNECT_TIMEOUT_MS = 10_000
        const val DEFAULT_READ_TIMEOUT_MS = 30_000
        const val MAX_JSON_RESPONSE_BYTES = 2 * 1024 * 1024

        internal fun normalizeBaseUrl(value: String): String {
            val uri = URI(value.trim())
            require(uri.isAbsolute && uri.host != null) { "P3 base URL must be an absolute HTTP(S) URL" }
            require(uri.rawUserInfo == null && uri.rawQuery == null && uri.rawFragment == null) {
                "P3 base URL must not contain credentials, query or fragment"
            }
            val scheme = uri.scheme.lowercase(Locale.ROOT)
            val host = uri.host.lowercase(Locale.ROOT)
            val loopback = host == "localhost" || host == "127.0.0.1" || host == "::1"
            require(scheme == "https" || (scheme == "http" && loopback)) {
                "P3 requires HTTPS; cleartext HTTP is permitted only on loopback"
            }
            val normalized = uri.toASCIIString().trimEnd('/')
            require(normalized.isNotBlank()) { "P3 base URL is empty" }
            return normalized
        }

        private fun isLoopback(value: String): Boolean {
            val host = URI(value).host?.lowercase(Locale.ROOT) ?: return false
            return host == "localhost" || host == "127.0.0.1" || host == "::1"
        }
    }
}
