package com.qwen.tts.studio.p3

import com.sun.net.httpserver.HttpServer
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import java.net.InetSocketAddress
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicInteger

class P3WorkerClientTest {
    private lateinit var server: HttpServer
    private lateinit var baseUrl: String
    private val registerCount = AtomicInteger()
    private val heartbeatCount = AtomicInteger()
    private val tokenSeen = mutableListOf<String>()
    private val requestBodies = mutableListOf<JSONObject>()

    @Before
    fun setUp() {
        server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/p3/health") { exchange ->
            tokenSeen += exchange.requestHeaders.getFirst("Authorization").orEmpty()
            respond(exchange, 200, """{"status":"ok","service":"voicestudio-p3","api_version":1}""")
        }
        server.createContext("/api/p3/register") { exchange ->
            registerCount.incrementAndGet()
            tokenSeen += exchange.requestHeaders.getFirst("Authorization").orEmpty()
            requestBodies += JSONObject(String(exchange.requestBody.readBytes(), StandardCharsets.UTF_8))
            respond(exchange, 200, """{"status":"registered"}""")
        }
        server.createContext("/api/p3/heartbeat") { exchange ->
            heartbeatCount.incrementAndGet()
            tokenSeen += exchange.requestHeaders.getFirst("Authorization").orEmpty()
            if (heartbeatCount.get() == 1 && exchange.requestURI.query == "unknown-once") {
                respond(exchange, 400, """{"error":"ControlError","message":"unknown node"}""")
            } else {
                respond(exchange, 200, """{"status":"ok"}""")
            }
        }
        server.createContext("/api/p3/node/control") { exchange ->
            respond(exchange, 200, """{"enabled":false,"update_state":"none","update_version":null}""")
        }
        server.createContext("/api/p3/claim") { exchange ->
            val body = JSONObject(String(exchange.requestBody.readBytes(), StandardCharsets.UTF_8))
            assertEquals("android-lab-01", body.getString("node_id"))
            respond(exchange, 200, """{"task":null}""")
        }
        server.start()
        baseUrl = "http://127.0.0.1:${server.address.port}"
    }

    @After
    fun tearDown() {
        server.stop(0)
    }

    private fun profile() = P3WorkerProfile(
        backend = P3WorkerProfile.ANDROID_BACKEND,
        modelId = "local-test-model",
        modelFingerprint = sha256("local-test-model"),
        workerVersion = "a2.31-lab",
    )

    private fun client() = P3WorkerClient(
        baseUrl = baseUrl,
        bearerToken = "test-token-not-production",
        nodeId = "android-lab-01",
        profile = profile(),
    )

    @Test
    fun healthRegisterHeartbeatControlAndClaimFollowV1Protocol() {
        val client = client()
        assertEquals(1, client.health().getInt("api_version"))
        assertEquals("registered", client.register().getString("status"))
        assertEquals("ok", client.heartbeat().getString("status"))
        val control = client.nodeControl()
        assertFalse(control.enabled)
        assertEquals("none", control.updateState)
        assertNull(control.updateVersion)
        assertNull(client.claim())
        assertEquals(1, registerCount.get())
        assertEquals(1, heartbeatCount.get())
        assertTrue(tokenSeen.all { it == "Bearer test-token-not-production" })

        val registered = requestBodies.single()
        assertEquals("android-lab-01", registered.getString("node_id"))
        assertEquals("worker", registered.getString("role"))
        assertEquals(1, registered.getInt("active_limit"))
        assertEquals("android-arm64", registered.getJSONObject("profile").getString("platform"))
        assertEquals("voicestudio-qwen3-android-native-v1",
            registered.getJSONObject("profile").getString("sampling_contract"))
    }

    @Test
    fun remoteAndroidRegistrationIsBlockedByDefault() {
        val client = P3WorkerClient(
            baseUrl = "https://manager.example.invalid",
            bearerToken = "test-token",
            nodeId = "android-lab-01",
            profile = profile(),
        )
        try {
            client.register()
            fail("Remote Android registration must remain gated")
        } catch (expected: IllegalStateException) {
            assertTrue(expected.message.orEmpty().contains("qualification"))
        }
        assertEquals(0, registerCount.get())
    }

    @Test
    fun heartbeatOrRegisterOnlyReRegistersOnExplicitUnknownNode() {
        val client = P3WorkerClient(
            baseUrl = baseUrl,
            bearerToken = "test-token",
            nodeId = "android-lab-01",
            profile = profile(),
        )
        // First heartbeat is configured below to return unknown-node once.
        server.stop(0)
        server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        val count = AtomicInteger()
        server.createContext("/api/p3/heartbeat") { exchange ->
            if (count.incrementAndGet() == 1) {
                respond(exchange, 400, """{"error":"ControlError","message":"unknown node"}""")
            } else respond(exchange, 200, """{"status":"ok"}""")
        }
        server.createContext("/api/p3/register") { exchange ->
            registerCount.incrementAndGet()
            respond(exchange, 200, """{"status":"registered"}""")
        }
        server.start()
        val retrying = P3WorkerClient(
            baseUrl = "http://127.0.0.1:${server.address.port}",
            bearerToken = "test-token",
            nodeId = "android-lab-01",
            profile = profile(),
        )
        assertEquals("registered", retrying.heartbeatOrRegister())
        assertEquals(1, registerCount.get())
        assertEquals(2, count.get())
    }

    @Test
    fun nonLoopbackCleartextIsRejected() {
        try {
            P3WorkerClient(
                baseUrl = "http://192.0.2.10:18763",
                bearerToken = "test-token",
                nodeId = "android-lab-01",
                profile = profile(),
            )
            fail("Remote cleartext must be rejected")
        } catch (expected: IllegalArgumentException) {
            assertTrue(expected.message.orEmpty().contains("HTTPS"))
        }
    }

    private fun respond(exchange: com.sun.net.httpserver.HttpExchange, status: Int, body: String) {
        val bytes = body.toByteArray(StandardCharsets.UTF_8)
        exchange.responseHeaders.add("Content-Type", "application/json; charset=utf-8")
        exchange.sendResponseHeaders(status, bytes.size.toLong())
        exchange.responseBody.use { it.write(bytes) }
    }

    private fun sha256(value: String): String =
        MessageDigest.getInstance("SHA-256")
            .digest(value.toByteArray(StandardCharsets.UTF_8))
            .joinToString("") { "%02x".format(it) }
}
