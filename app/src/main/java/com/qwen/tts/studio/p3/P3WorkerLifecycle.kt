package com.qwen.tts.studio.p3

import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit

/**
 * A2.31.2 isolated control-plane lifecycle. No register/claim in production
 * until Manager qualification is implemented. Default mode only probes health.
 * An isolated test coordinator may explicitly supply a registration profile.
 * A single executor serializes requests and prevents overlapping heartbeats.
 * No Activity, synthesis engine, or Android service is touched here.
 */
class P3WorkerLifecycle(
    private val client: P3WorkerClient,
    private val intervalMs: Long = 10_000L,
    private val isolatedTestProfile: P3NodeProfile? = null,
) : AutoCloseable {
    enum class Phase { STOPPED, CONNECTING, REACHABLE, REGISTERED, RETRYING, CLOSED }
    data class Snapshot(
        val phase: Phase,
        val consecutiveFailures: Int = 0,
        val lastSuccessEpochMs: Long? = null,
        val detail: String = "",
    )

    private val executor = Executors.newSingleThreadScheduledExecutor()
    private val lock = Any()
    private var scheduled: ScheduledFuture<*>? = null
    private var generation = 0L
    private var closed = false
    // Accessed only by the serial executor, never by Activity or Service.
    private var registeredEpoch = -1L
    @Volatile private var state = Snapshot(Phase.STOPPED)

    init { require(intervalMs in 1_000L..60_000L) }

    fun snapshot(): Snapshot = state

    /** Idempotent; only an explicit caller starts health polling. */
    fun start() = synchronized(lock) {
        check(!closed) { "Worker lifecycle closed" }
        if (scheduled != null) return@synchronized
        val epoch = ++generation
        state = Snapshot(Phase.CONNECTING)
        schedule(epoch, 0L)
    }

    fun stop() = synchronized(lock) {
        if (closed) return@synchronized
        ++generation
        scheduled?.cancel(true)
        scheduled = null
        state = Snapshot(Phase.STOPPED)
    }

    private fun schedule(epoch: Long, delayMs: Long) {
        scheduled = executor.schedule({ tick(epoch) }, delayMs, TimeUnit.MILLISECONDS)
    }

    private fun tick(epoch: Long) {
        synchronized(lock) {
            if (closed || generation != epoch) return
        }
        val failure = try {
            client.health()
            if (isolatedTestProfile != null) {
                if (Thread.currentThread().isInterrupted || synchronized(lock) { closed || generation != epoch }) return
                if (registeredEpoch != epoch) {
                    client.register(isolatedTestProfile)
                    if (Thread.currentThread().isInterrupted || synchronized(lock) { closed || generation != epoch }) return
                    client.heartbeat()
                    registeredEpoch = epoch
                } else {
                    client.heartbeatOrRegister(isolatedTestProfile)
                }
            }
            null
        } catch (e: Exception) {
            // Do not publish server response bodies, URLs, or credentials.
            e.javaClass.simpleName
        }
        synchronized(lock) {
            if (closed || generation != epoch) return
            val previous = state
            val failures = if (failure == null) 0 else (previous.consecutiveFailures + 1).coerceAtMost(30)
            state = if (failure == null) Snapshot(
                if (isolatedTestProfile == null) Phase.REACHABLE else Phase.REGISTERED,
                0, System.currentTimeMillis())
                else Snapshot(Phase.RETRYING, failures, previous.lastSuccessEpochMs, failure)
            val delay = if (failures == 0) intervalMs else
                (intervalMs * (1L shl failures.coerceAtMost(5))).coerceAtMost(60_000L)
            schedule(epoch, delay)
        }
    }

    override fun close() {
        synchronized(lock) {
            if (closed) return
            closed = true
            ++generation
            scheduled?.cancel(true)
            scheduled = null
            state = Snapshot(Phase.CLOSED)
            executor.shutdownNow()
        }
    }
}
