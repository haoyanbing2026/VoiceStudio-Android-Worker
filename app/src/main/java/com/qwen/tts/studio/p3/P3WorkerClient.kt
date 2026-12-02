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

    fun claimTask(): P3ClaimedTask? =
        claim()?.let { P3TaskParser.parse(it, nodeId, profile) }

    /**
     * Downloads a reference asset to a temporary file, verifies both the
     * server's X-Content-SHA256 header and the bytes, then atomically publishes it.
     */
    fun downloadReference(
        referenceId: String,
        kind: String,
        audioSha256: String,
        textSha256: String,
        targetFile: java.io.File,
    ): java.io.File {
        require(referenceId.isNotBlank()) { "P3 reference_id is required" }
        require(kind == "audio" || kind == "text") { "P3 reference kind must be audio or text" }
        require(isSha256(audioSha256) && isSha256(textSha256)) { "Invalid P3 reference SHA256" }
        val expected = if (kind == "audio") audioSha256.lowercase(Locale.ROOT) else textSha256.lowercase(Locale.ROOT)
        if (targetFile.isFile && targetFile.length() > 0L &&
            sha256File(targetFile) == expected
        ) return targetFile

        val query = "reference_id=" + URLEncoder.encode(referenceId, StandardCharsets.UTF_8.name()) +
            "&kind=" + kind +
            "&audio_sha256=" + audioSha256.lowercase(Locale.ROOT) +
            "&text_sha256=" + textSha256.lowercase(Locale.ROOT)
        val connection = openConnection("GET", "/api/p3/reference?$query")
        val limit = if (kind == "audio") MAX_REFERENCE_AUDIO_BYTES else MAX_REFERENCE_TEXT_BYTES
        val temp = java.io.File(targetFile.parentFile ?: java.io.File("."), targetFile.name + ".part")
        try {
            val status = connection.responseCode
            if (status !in 200..299) throw httpError(connection, status)
            val headerHash = connection.getHeaderField("X-Content-SHA256")?.lowercase(Locale.ROOT)
            if (headerHash != expected) throw IllegalStateException("P3 reference response hash header mismatch")
            val contentLength = connection.contentLengthLong
            if (contentLength > limit) throw IllegalStateException("P3 reference asset exceeds $limit bytes")
            temp.parentFile?.mkdirs()
            val digest = java.security.MessageDigest.getInstance("SHA-256")
            var total = 0L
            connection.inputStream.use { input ->
                java.io.FileOutputStream(temp).use { output ->
                    val buffer = ByteArray(1024 * 1024)
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        total += count
                        if (total > limit) throw IllegalStateException("P3 reference asset exceeds $limit bytes")
                        digest.update(buffer, 0, count)
                        output.write(buffer, 0, count)
                    }
                    output.flush()
                    output.fd.sync()
                }
            }
            val actual = digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
            if (actual != expected || (contentLength >= 0L && total != contentLength)) {
                throw IllegalStateException("P3 reference asset integrity check failed")
            }
            try {
                java.nio.file.Files.move(
                    temp.toPath(), targetFile.toPath(),
                    java.nio.file.StandardCopyOption.REPLACE_EXISTING,
                    java.nio.file.StandardCopyOption.ATOMIC_MOVE,
                )
            } catch (_: java.nio.file.AtomicMoveNotSupportedException) {
                java.nio.file.Files.move(
                    temp.toPath(), targetFile.toPath(),
                    java.nio.file.StandardCopyOption.REPLACE_EXISTING,
                )
            }
            return targetFile
        } finally {
            connection.disconnect()
            temp.delete()
        }
    }

    /**
     * Streams a WAV to the P3 result receiver. The metadata envelope and audio
     * hash are checked locally before the lease-bearing upload is sent.
     */
    fun uploadResult(
        wavFile: java.io.File,
        taskId: String,
        attemptId: String,
        leaseToken: String,
        resultIdentity: JSONObject,
    ): JSONObject {
        require(wavFile.isFile && wavFile.length() in 1..MAX_RESULT_WAV_BYTES) {
            "P3 result WAV is missing, empty or exceeds the 100 MiB limit"
        }
        require(taskId.isNotBlank() && attemptId.isNotBlank() && leaseToken.isNotBlank()) {
            "P3 result lease identity is incomplete"
        }
        require(resultIdentity.optString("backend") == profile.backend) { "P3 result backend mismatch" }
        require(resultIdentity.optString("model_id") == profile.modelId) { "P3 result model_id mismatch" }
        require(resultIdentity.optString("model_fingerprint") == profile.modelFingerprint) {
            "P3 result model fingerprint mismatch"
        }
        require(isSha256(resultIdentity.optString("text_sha256"))) { "P3 result text SHA256 is invalid" }
        val actualAudioHash = sha256File(wavFile)
        require(resultIdentity.optString("audio_sha256") == actualAudioHash) {
            "P3 result audio SHA256 does not match the WAV"
        }
        val wavInfo = P3WavInspector.inspect(wavFile)
        require(resultIdentity.optInt("sample_rate", 0) == wavInfo.sampleRate &&
            resultIdentity.optInt("channels", 0) == wavInfo.channels &&
            resultIdentity.optLong("frames", 0L) == wavInfo.frames
        ) { "P3 result WAV metadata does not match the actual PCM file" }
        require(resultIdentity.optString("sampling_contract") == P3WorkerProfile.ANDROID_SAMPLING_CONTRACT) {
            "P3 Android sampling contract mismatch"
        }
        require(resultIdentity.optString("sampling_profile") in setOf("D1", "D4", "CUSTOM")) {
            "P3 sampling profile is invalid"
        }
        require(isSha256(resultIdentity.optString("sampling_parameters_sha256"))) {
            "P3 sampling parameter SHA256 is invalid"
        }
        require(resultIdentity.optString("subtalker_policy") == P3SamplingContract.SUBTALKER_POLICY) {
            "P3 subtalker policy mismatch"
        }
        val requested = resultIdentity.optJSONObject("sampling_parameters_requested")
            ?: throw IllegalArgumentException("P3 requested sampling parameters are missing")
        val applied = resultIdentity.optJSONObject("sampling_parameters_applied")
            ?: throw IllegalArgumentException("P3 applied sampling parameters are missing")
        val unsupported = resultIdentity.optJSONObject("sampling_parameters_unsupported")
            ?: throw IllegalArgumentException("P3 unsupported sampling parameters are missing")
        require(unsupported.length() == 0 && sameJsonScalars(requested, applied)) {
            "P3 Android sampling receipt is incomplete or differs from the request"
        }
        require(resultIdentity.optBoolean("seed_applied", false) &&
            resultIdentity.optLong("seed", Long.MIN_VALUE) == resultIdentity.optLong("seed_requested", Long.MAX_VALUE)
        ) { "P3 result does not certify the assigned seed" }

        val metadata = JSONObject()
            .put("node_id", nodeId)
            .put("task_id", taskId)
            .put("attempt_id", attemptId)
            .put("lease_token", leaseToken)
            .put("result_identity", resultIdentity)
        val connection = openConnection("POST", "/api/p3/result").apply {
            doOutput = true
            setRequestProperty("Content-Type", "audio/wav")
            setRequestProperty("X-P3-Metadata", metadata.toString())
            setFixedLengthStreamingMode(wavFile.length())
        }
        try {
            wavFile.inputStream().use { input ->
                connection.outputStream.use { output ->
                    val buffer = ByteArray(1024 * 1024)
                    var copied = 0L
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        copied += count
                        if (copied > wavFile.length()) throw IllegalStateException("WAV changed during P3 upload")
                        output.write(buffer, 0, count)
                    }
                    if (copied != wavFile.length()) throw IllegalStateException("WAV truncated during P3 upload")
                }
            }
            val status = connection.responseCode
            val body = if (status in 200..299) connection.inputStream else connection.errorStream
            val response = body?.use { readBounded(it, MAX_JSON_RESPONSE_BYTES) }.orEmpty()
            if (status !in 200..299) {
                val detail = try { JSONObject(response).optString("message").ifBlank { JSONObject(response).optString("error") } }
                    catch (_: Exception) { response.take(500) }
                throw P3HttpException(status, response, "P3 result upload HTTP $status: $detail")
            }
            return JSONObject(response)
        } finally {
            connection.disconnect()
        }
    }

    fun reportFailure(taskId: String, attemptId: String, leaseToken: String, errorType: String, message: String): JSONObject {
        require(taskId.isNotBlank() && attemptId.isNotBlank() && leaseToken.isNotBlank())
        require(errorType.isNotBlank())
        return requestJson(
            "POST",
            "/api/p3/fail",
            JSONObject()
                .put("node_id", nodeId)
                .put("task_id", taskId)
                .put("attempt_id", attemptId)
                .put("lease_token", leaseToken)
                .put("error_type", errorType)
                .put("message", message.take(2000)),
        )
    }

    fun reportSpeed(sampleChars: Int, durationSeconds: Double): JSONObject {
        require(sampleChars > 0 && durationSeconds.isFinite() && durationSeconds > 0.0)
        return requestJson(
            "POST",
            "/api/p3/metrics/speed",
            JSONObject()
                .put("node_id", nodeId)
                .put("sample_chars", sampleChars)
                .put("duration_seconds", durationSeconds)
                .put("seconds_per_100_chars", durationSeconds * 100.0 / sampleChars),
        )
    }

    private fun openConnection(method: String, path: String): HttpURLConnection {
        require(path.startsWith("/") && !path.startsWith("//") &&
            !path.contains('\r') && !path.contains('\n')
        ) { "Invalid P3 API path" }
        return (URL(baseUrl + path).openConnection() as HttpURLConnection).apply {
            requestMethod = method
            connectTimeout = connectTimeoutMs
            readTimeout = readTimeoutMs
            useCaches = false
            instanceFollowRedirects = false
            setRequestProperty("Authorization", "Bearer $bearerToken")
            setRequestProperty("Accept", "application/json")
        }
    }

    private fun httpError(connection: HttpURLConnection, status: Int): P3HttpException {
        val body = connection.errorStream?.use { readBounded(it, 64 * 1024) }.orEmpty()
        val detail = try {
            val json = JSONObject(body)
            json.optString("message").ifBlank { json.optString("error") }
        } catch (_: Exception) {
            body.take(500)
        }
        return P3HttpException(status, body, "P3 HTTP $status: $detail")
    }

    private fun sha256File(file: java.io.File): String {
        val digest = java.security.MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(1024 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }

    private fun sameJsonScalars(left: JSONObject, right: JSONObject): Boolean {
        if (left.length() != right.length()) return false
        val keys = left.keys()
        while (keys.hasNext()) {
            val key = keys.next()
            if (!right.has(key)) return false
            val a = left.opt(key)
            val b = right.opt(key)
            if (a == null || b == null || a === JSONObject.NULL || b === JSONObject.NULL) {
                if (a !== b) return false
            } else if (a.toString() != b.toString()) {
                return false
            }
        }
        return true
    }

    private fun isSha256(value: String): Boolean =
        value.matches(Regex("(?i)[0-9a-f]{64}"))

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
        const val MAX_REFERENCE_AUDIO_BYTES = 100L * 1024 * 1024
        const val MAX_REFERENCE_TEXT_BYTES = 1024L * 1024
        const val MAX_RESULT_WAV_BYTES = 100L * 1024 * 1024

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
