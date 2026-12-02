package com.qwen.tts.studio.p3

import android.os.Looper
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.nio.charset.StandardCharsets

/**
 * Isolated P3 HTTP transport. It never starts polling or invokes TTS by itself.
 * Call from a background thread. Production registration stays disabled until
 * the Manager has an explicit Android qualification and sampling validator.
 */
class P3WorkerClient(
    baseUrl: String,
    private val bearerToken: String,
    val nodeId: String,
    private val connectTimeoutMs: Int = 8_000,
    private val readTimeoutMs: Int = 30_000,
) {
    private val base = baseUrl.trim().trimEnd('/')

    init {
        val endpoint = try { URL(base) } catch (_: Exception) {
            throw IllegalArgumentException("Invalid P3 URL")
        }
        require(endpoint.protocol in setOf("http", "https") &&
            endpoint.host.isNotBlank() && endpoint.userInfo == null &&
            endpoint.query == null && endpoint.ref == null &&
            endpoint.path.isEmpty() && (endpoint.port == -1 || endpoint.port in 1..65535)) {
            "P3 URL must be a server origin without credentials, path or query"
        }
        if (endpoint.protocol == "http") {
            require(isPrivateIpv4Literal(endpoint.host)) {
                "Cleartext P3 coordinator must use a private IPv4 address; use HTTPS for public hosts"
            }
        }
        require(bearerToken.isNotBlank() && !bearerToken.contains('\n') && !bearerToken.contains('\r')) {
            "Invalid P3 bearer token"
        }
        require(nodeId.matches(Regex("[A-Za-z0-9_.-]{1,100}"))) { "Invalid P3 node_id" }
        require(connectTimeoutMs > 0 && readTimeoutMs > 0) { "Timeouts must be positive" }
    }

    fun health(): JSONObject {
        val result = request("GET", "/api/p3/health").json()
        if (result.optString("status") != "ok" ||
            result.optString("service") != "voicestudio-p3" ||
            result.optInt("api_version", -1) != 1
        ) throw P3WorkerException("Incompatible P3 health response")
        return result
    }

    fun requireAndroidCoordinator(production: Boolean = false) {
        if (production) {
            val capabilities = health().optJSONObject("android_production")
                ?: throw P3WorkerException("Coordinator does not advertise Android production")
            if (capabilities.opt("enabled") != true || capabilities.optString("execution_contract") != ANDROID_EXECUTION_CONTRACT)
                throw P3WorkerException("Coordinator Android production contract mismatch")
            return
        }
        val capabilities = health().optJSONObject("android_diagnostic")
            ?: throw P3WorkerException("Coordinator does not advertise Android diagnostics")
        if (capabilities.opt("enabled") != true ||
            capabilities.optString("execution_contract") != ANDROID_EXECUTION_CONTRACT ||
            capabilities.opt("production_qualified") != false) {
            throw P3WorkerException("Coordinator Android diagnostic contract mismatch")
        }
    }

    fun register(profile: P3NodeProfile, activeLimit: Int = 1): JSONObject {
        require(activeLimit == 1) { "Initial Android active_limit must be 1" }
        if (profile.backend == "android_gguf") requireAndroidCoordinator(profile.production)
        val body = JSONObject()
            .put("node_id", nodeId)
            .put("role", "worker")
            .put("active_limit", activeLimit)
            .put("profile", profile.toJson())
        return request("POST", "/api/p3/register", body).json()
    }

    fun heartbeat(): JSONObject =
        request("POST", "/api/p3/heartbeat", JSONObject().put("node_id", nodeId)).json()

    /** Re-register only after the coordinator explicitly reports unknown node. */
    fun heartbeatOrRegister(profile: P3NodeProfile): String {
        if (profile.backend == "android_gguf") requireAndroidCoordinator(profile.production)
        if (Thread.currentThread().isInterrupted) throw InterruptedException("Heartbeat stopped")
        try {
            heartbeat()
            return "heartbeat"
        } catch (error: P3WorkerException) {
            if (error.httpStatus != 400 || !error.responseBody.contains("unknown node", true)) throw error
        }
        if (Thread.currentThread().isInterrupted) throw InterruptedException("Heartbeat stopped")
        register(profile)
        if (Thread.currentThread().isInterrupted) throw InterruptedException("Heartbeat stopped")
        heartbeat()
        return "registered"
    }

    fun nodeControl(): JSONObject {
        val encoded = URLEncoder.encode(nodeId, StandardCharsets.UTF_8.name())
        return request("GET", "/api/p3/node/control?node_id=$encoded").json()
    }

    /** Null means no task is currently reserved for this node. */
    fun claim(): JSONObject? {
        val result = request("POST", "/api/p3/claim", JSONObject().put("node_id", nodeId)).json()
        return result.optJSONObject("task")
    }

    fun reportFailure(task: P3ClaimedTask, errorType: String, message: String): JSONObject {
        require(errorType.isNotBlank())
        val body = JSONObject()
            .put("node_id", nodeId)
            .put("task_id", task.taskId)
            .put("attempt_id", task.attemptId)
            .put("lease_token", task.leaseToken)
            .put("error_type", errorType.take(160))
            .put("message", message.take(1_000))
        return request("POST", "/api/p3/fail", body).json()
    }

    /** Uses the existing P3 binary reference protocol; unchanged files never download. */
    fun ensureReference(referenceId: String, audioSha256: String, textSha256: String,
                        cache: P3ReferenceCache, checkCurrent: () -> Unit = {}): P3ReferenceFiles {
        require(referenceId.isNotBlank())
        require(audioSha256.matches(Regex("[0-9a-f]{64}")) &&
            textSha256.matches(Regex("[0-9a-f]{64}")))
        fun get(kind: String, expected: String): java.io.File {
            checkCurrent()
            cache.find(expected, kind)?.let { checkCurrent(); return it }
            check(Looper.myLooper() != Looper.getMainLooper()) { "Reference download must run off main thread" }
            val query = listOf("reference_id" to referenceId, "kind" to kind,
                "audio_sha256" to audioSha256, "text_sha256" to textSha256)
                .joinToString("&") { (key, value) ->
                    key + "=" + URLEncoder.encode(value, StandardCharsets.UTF_8.name())
                }
            val connection = (URL(base + "/api/p3/reference?" + query).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = connectTimeoutMs
                readTimeout = 120_000
                useCaches = false
                instanceFollowRedirects = false
                setRequestProperty("Authorization", "Bearer " + bearerToken)
            }
            try {
                val status = connection.responseCode
                if (status !in 200..299) throw P3WorkerException("Reference download HTTP " + status, status)
                if (connection.getHeaderField("X-Content-SHA256") != expected)
                    throw P3WorkerException("Reference response hash mismatch")
                checkCurrent()
                return cache.store(expected, kind, checkCurrent) { connection.inputStream }
            } finally {
                connection.disconnect()
            }
        }
        return P3ReferenceFiles(get("audio", audioSha256), get("text", textSha256))
    }

    /**
     * Existing P3 result protocol. Caller must hold the current task slot.
     * No automatic replay of an ambiguous result POST; Manager owns retries.
     * Not invoked by the health-only service.
     */
    fun uploadResult(task: P3ClaimedTask, wavBytes: ByteArray, resultIdentity: JSONObject): JSONObject {
        check(Looper.myLooper() != Looper.getMainLooper()) { "Result upload must run off main thread" }
        require(wavBytes.size >= 44 &&
            String(wavBytes, 0, 4, StandardCharsets.US_ASCII) == "RIFF" &&
            String(wavBytes, 8, 4, StandardCharsets.US_ASCII) == "WAVE") { "Invalid WAV container" }
        val header = java.nio.ByteBuffer.wrap(wavBytes).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        fun tag(offset: Int) = String(wavBytes, offset, 4, StandardCharsets.US_ASCII)
        require(tag(12) == "fmt " && tag(36) == "data" && header.getInt(16) == 16 &&
            header.getShort(20).toInt() == 1 && header.getShort(22).toInt() == 1 &&
            header.getShort(32).toInt() == 2 && header.getShort(34).toInt() == 16 &&
            header.getInt(4) == wavBytes.size - 8 && header.getInt(40) == wavBytes.size - 44 &&
            wavBytes.size > 44 && (wavBytes.size - 44) % 2 == 0) { "Invalid PCM16 WAV structure" }
        val rate = header.getInt(24)
        require(rate in 1..192000 && header.getInt(28) == rate * 2 &&
            resultIdentity.getInt("sample_rate") == rate &&
            resultIdentity.getInt("frames") == (wavBytes.size - 44) / 2) { "WAV metadata mismatch" }
        require(resultIdentity.getString("task_id") == task.taskId &&
            resultIdentity.getString("attempt_id") == task.attemptId &&
            resultIdentity.getInt("attempt_no") == task.attemptNo &&
            resultIdentity.getString("backend") == task.backend &&
            resultIdentity.getString("model_id") == task.modelId &&
            resultIdentity.getString("model_fingerprint") == task.modelFingerprint) { "Result identity mismatch" }
        val hash = java.security.MessageDigest.getInstance("SHA-256").digest(wavBytes)
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
        val identity = JSONObject(resultIdentity.toString()).put("audio_sha256", hash)
        val metadata = JSONObject()
            .put("node_id", nodeId)
            .put("task_id", task.taskId)
            .put("attempt_id", task.attemptId)
            .put("lease_token", task.leaseToken)
            .put("result_identity", identity)
        val connection = (URL(base + "/api/p3/result").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = connectTimeoutMs
            readTimeout = maxOf(readTimeoutMs, 180_000)
            instanceFollowRedirects = false
            useCaches = false
            doOutput = true
            setFixedLengthStreamingMode(wavBytes.size)
            setRequestProperty("Authorization", "Bearer " + bearerToken)
            setRequestProperty("Content-Type", "audio/wav")
            setRequestProperty("Accept", "application/json")
            setRequestProperty("X-P3-Metadata", metadata.toString())
        }
        try {
            connection.outputStream.use { it.write(wavBytes) }
            val status = connection.responseCode
            if (status !in 200..299) throw P3WorkerException("Result upload HTTP " + status, status)
            val bytes = connection.inputStream.use { input ->
                val output = ByteArrayOutputStream()
                val buffer = ByteArray(8192)
                while (true) {
                    val count = input.read(buffer)
                    if (count < 0) break
                    output.write(buffer, 0, count)
                    if (output.size() > MAX_RESPONSE_BYTES) throw P3WorkerException("Result response exceeded size limit", status)
                }
                output.toByteArray()
            }
            val ack = Response(status, bytes.toString(StandardCharsets.UTF_8)).json()
            require(ack.optString("status") == "completed" &&
                ack.optString("task_id") == task.taskId &&
                ack.optString("attempt_id") == task.attemptId &&
                ack.optString("audio_sha256") == hash) { "Coordinator acknowledgement identity mismatch" }
            return ack
        } finally {
            connection.disconnect()
        }
    }

    private fun request(method: String, path: String, body: JSONObject? = null): Response {
        check(Looper.myLooper() != Looper.getMainLooper()) {
            "P3 network calls must run off the Android main thread"
        }
        val connection = (URL(base + path).openConnection() as HttpURLConnection).apply {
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
            }
        }
        try {
            if (body != null) {
                connection.outputStream.use { it.write(body.toString().toByteArray(StandardCharsets.UTF_8)) }
            }
            val status = connection.responseCode
            if (status in 300..399) throw P3WorkerException("P3 redirect rejected", status)
            val stream = if (status in 200..299) connection.inputStream else connection.errorStream
            val bytes = stream?.use { input ->
                val output = ByteArrayOutputStream()
                val buffer = ByteArray(8_192)
                while (true) {
                    val count = input.read(buffer)
                    if (count < 0) break
                    output.write(buffer, 0, count)
                    if (output.size() > MAX_RESPONSE_BYTES) {
                        throw P3WorkerException("P3 response exceeded size limit", status)
                    }
                }
                output.toByteArray()
            } ?: ByteArray(0)
            val text = bytes.toString(StandardCharsets.UTF_8)
            if (status !in 200..299) {
                throw P3WorkerException("P3 HTTP $status", status, text.take(4_096))
            }
            return Response(status, text)
        } catch (error: P3WorkerException) {
            throw error
        } catch (error: IOException) {
            throw P3WorkerException("P3 network I/O failed: ${error.javaClass.simpleName}", cause = error)
        } finally {
            connection.disconnect()
        }
    }

    private data class Response(val status: Int, val text: String) {
        fun json(): JSONObject = try {
            JSONObject(text)
        } catch (error: Exception) {
            throw P3WorkerException("P3 returned invalid JSON", status, text.take(512), error)
        }
    }

    companion object {
        const val ANDROID_EXECUTION_CONTRACT = "qwen3-android-gguf-icl-v1"
        private const val MAX_RESPONSE_BYTES = 2 * 1024 * 1024

        /** HTTP is limited to literal RFC1918/loopback IPv4 hosts; public coordinators require HTTPS. */
        private fun isPrivateIpv4Literal(host: String): Boolean {
            val parts = host.split('.')
            if (parts.size != 4) return false
            val octets = ArrayList<Int>(4)
            for (part in parts) {
                if (part.isEmpty() || part.length > 3 ||
                    (part.length > 1 && part.startsWith('0'))) return false
                val value = part.toIntOrNull() ?: return false
                if (value !in 0..255) return false
                octets += value
            }
            val first = octets[0]
            val second = octets[1]
            return first == 10 || first == 127 ||
                (first == 172 && second in 16..31) ||
                (first == 192 && second == 168)
        }
    }
}

data class P3NodeProfile(
    val backend: String,
    val modelId: String,
    val modelFingerprint: String,
    val platform: String,
    val samplingContract: String,
    val workerVersion: String,
    val production: Boolean = false,
) {
    init {
        require(backend.isNotBlank() && modelId.isNotBlank())
        require(modelFingerprint.matches(Regex("[0-9a-f]{64}"))) {
            "model_fingerprint must be lowercase SHA256"
        }
        require(platform.isNotBlank() && samplingContract.isNotBlank() && workerVersion.isNotBlank())
    }

    fun toJson(): JSONObject = JSONObject()
        .put("backend", backend)
        .put("model_id", modelId)
        .put("model_fingerprint", modelFingerprint)
        .put("platform", platform)
        .put("sampling_contract", samplingContract)
        .put("worker_version", workerVersion)
        .put("execution_mode", if (production) "production" else "diagnostic")
}

data class P3ClaimedTask(
    val taskId: String,
    val attemptId: String,
    val attemptNo: Int,
    val leaseToken: String,
    val deadlineEpochSeconds: Double,
    val timeoutSeconds: Int,
    val backend: String,
    val modelId: String,
    val modelFingerprint: String,
    val payload: JSONObject,
) {
    companion object {
        fun fromJson(value: JSONObject) = P3ClaimedTask(
            taskId = value.getString("task_id"),
            attemptId = value.getString("attempt_id"),
            attemptNo = value.getInt("attempt_no"),
            leaseToken = value.getString("lease_token"),
            deadlineEpochSeconds = value.getDouble("deadline"),
            timeoutSeconds = value.getInt("timeout_seconds"),
            backend = value.getString("backend"),
            modelId = value.getString("model_id"),
            modelFingerprint = value.getString("model_fingerprint"),
            payload = value.getJSONObject("payload"),
        )
    }
}

class P3WorkerException(
    message: String,
    val httpStatus: Int? = null,
    val responseBody: String = "",
    cause: Throwable? = null,
) : IOException(message, cause)

/** Verified files for one reference identity. */
data class P3ReferenceFiles(val audio: java.io.File, val text: java.io.File)
