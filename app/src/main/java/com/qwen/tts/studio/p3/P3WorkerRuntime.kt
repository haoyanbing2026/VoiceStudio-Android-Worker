package com.qwen.tts.studio.p3

import org.json.JSONObject
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

sealed class P3WorkerTick {
    data class Disabled(val control: P3NodeControl) : P3WorkerTick()
    data class UpdatePending(val control: P3NodeControl) : P3WorkerTick()
    data object Idle : P3WorkerTick()
    data class Task(val result: P3TaskRunResult) : P3WorkerTick()
}

data class P3WorkerRegistration(
    val apiVersion: Int,
    val registrationStatus: String,
    val control: P3NodeControl,
    val health: JSONObject,
)

/**
 * Small synchronous lifecycle coordinator. A foreground service/coroutine
 * loop owns cadence; this class guarantees control is checked before claims.
 */
class P3WorkerRuntime(
    private val client: P3WorkerClient,
    private val taskRunner: P3WorkerTaskRunner,
) {
    fun initialize(): P3WorkerRegistration {
        val health = client.health()
        val registration = client.register()
        client.heartbeat()
        val control = client.nodeControl()
        return P3WorkerRegistration(
            apiVersion = health.optInt("api_version"),
            registrationStatus = registration.optString("status"),
            control = control,
            health = health,
        )
    }

    fun tick(): P3WorkerTick {
        client.heartbeatOrRegister()
        val control = client.nodeControl()
        if (!control.enabled) return P3WorkerTick.Disabled(control)
        if (control.updateState != "none") return P3WorkerTick.UpdatePending(control)
        return when (val result = taskRunner.runOnce()) {
            P3TaskRunResult.Idle -> P3WorkerTick.Idle
            else -> P3WorkerTick.Task(result)
        }
    }

    /**
     * Runs one task while a separate coroutine keeps the node online.
     * The manager's lease deadline is fixed; heartbeats maintain node presence
     * but do not extend an already-issued task lease.
     */
    suspend fun tickWithHeartbeat(intervalMs: Long = 15_000L): P3WorkerTick {
        require(intervalMs in 5_000L..60_000L)
        withContext(Dispatchers.IO) { client.heartbeatOrRegister() }
        val control = withContext(Dispatchers.IO) { client.nodeControl() }
        if (!control.enabled) return P3WorkerTick.Disabled(control)
        if (control.updateState != "none") return P3WorkerTick.UpdatePending(control)

        val result = coroutineScope {
            val heartbeatJob = launch(Dispatchers.IO) {
                while (isActive) {
                    delay(intervalMs)
                    runCatching { client.heartbeatOrRegister() }
                }
            }
            try {
                withContext(Dispatchers.IO) { taskRunner.runOnce() }
            } finally {
                heartbeatJob.cancelAndJoin()
            }
        }
        return when (result) {
            P3TaskRunResult.Idle -> P3WorkerTick.Idle
            else -> P3WorkerTick.Task(result)
        }
    }
}
