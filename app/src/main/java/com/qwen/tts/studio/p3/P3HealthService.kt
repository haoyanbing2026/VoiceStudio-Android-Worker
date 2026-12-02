package com.qwen.tts.studio.p3

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.Handler
import android.os.Looper

/**
 * Explicitly started diagnostic service; never registers or claims production
 * work. Start from a visible Activity only. No boot receiver or sticky restart.
 * Dedicated user-visible compute worker service, currently health-only.
 * specialUse does not guarantee survival under OS or vendor power management.
 */
class P3HealthService : Service() {
    private var lifecycle: P3WorkerLifecycle? = null
    private var resident: P3ResidentSession? = null
    private var stopping = false
    private var nodeId = ""
    private val handler = Handler(Looper.getMainLooper())
    private val refresh = object : Runnable {
        override fun run() {
            val snapshot = lifecycle?.snapshot() ?: return
            P3WorkerStatus.update(P3WorkerStatus.Snapshot(snapshot.phase, nodeId,
                snapshot.consecutiveFailures, snapshot.lastSuccessEpochMs))
            getSystemService(NotificationManager::class.java)
                .notify(NOTIFICATION_ID, notification(snapshot.phase.name))
            handler.postDelayed(this, 5_000L)
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            val session = resident
            if (session != null) {
                stopping = true
                session.requestStop()
                publishResident("STOPPING")
            } else stopSelf()
            return START_NOT_STICKY
        }
        if (intent?.action != ACTION_START && intent?.action != ACTION_ISOLATED_START && intent?.action != ACTION_PRODUCTION_START) {
            stopSelf()
            return START_NOT_STICKY
        }
        if (lifecycle != null || resident != null) return START_NOT_STICKY
        val client = try {
            P3WorkerClient(
                intent.getStringExtra(EXTRA_URL).orEmpty(),
                intent.getStringExtra(EXTRA_TOKEN).orEmpty(),
                intent.getStringExtra(EXTRA_NODE).orEmpty(),
            )
        } catch (_: IllegalArgumentException) {
            stopSelf()
            return START_NOT_STICKY
        }
        if (intent.action == ACTION_ISOLATED_START || intent.action == ACTION_PRODUCTION_START) {
            try {
                val profile = P3NodeProfile("android_gguf", "f16",
                    intent.getStringExtra(EXTRA_FINGERPRINT).orEmpty(), "android-arm64",
                    P3WorkerClient.ANDROID_EXECUTION_CONTRACT, com.qwen.tts.android.BuildConfig.VS_BUILD_COMMIT, intent.action == ACTION_PRODUCTION_START)
                startIsolatedSession(client, profile, java.io.File(filesDir, "qwen3-tts-models/f16"),
                    "qwen-talker-0.6b-base-F16.gguf", "qwen-tokenizer-12hz-F16.gguf") {
                    it.optString("status") == "completed"
                }
            } catch (e: Exception) {
                shutdown()
                stopSelf()
            }
            return START_NOT_STICKY
        }
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel(CHANNEL_ID, "VoiceStudio Worker", NotificationManager.IMPORTANCE_LOW)
        )
        startForeground(NOTIFICATION_ID, notification("CONNECTING"),
            if (android.os.Build.VERSION.SDK_INT >= 34) ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE else 0)
        nodeId = client.nodeId
        P3WorkerStatus.update(P3WorkerStatus.Snapshot(P3WorkerLifecycle.Phase.CONNECTING, nodeId))
        lifecycle = P3WorkerLifecycle(client).also { it.start() }
        handler.post(refresh)
        return START_NOT_STICKY
    }

    /**
     * Service-owned diagnostic execution entry. Invoked only by an explicit
     * isolated coordinator integration, never by the ordinary health button.
     * Caller must have verified model identity and isolated receipt semantics.
     */
    internal fun startIsolatedSession(
        client: P3WorkerClient,
        profile: P3NodeProfile,
        modelDir: java.io.File,
        talkerName: String,
        tokenizerName: String,
        acceptReceipt: (org.json.JSONObject) -> Boolean,
    ) {
        check(Looper.myLooper() == Looper.getMainLooper())
        check(lifecycle == null && resident == null && !stopping)
        check(!com.qwen.tts.android.ENABLE_STUDIO_DIAGNOSTICS) {
            "Resident session requires Worker-only build"
        }
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel(CHANNEL_ID, "VoiceStudio Worker", NotificationManager.IMPORTANCE_LOW)
        )
        startForeground(NOTIFICATION_ID, notification("CONNECTING"),
            if (android.os.Build.VERSION.SDK_INT >= 34) ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE else 0)
        nodeId = client.nodeId
        lateinit var session: P3ResidentSession
        session = P3ResidentSession(this, client, profile, modelDir, talkerName, tokenizerName,
            onEvent = { event -> handler.post {
                if (resident === session && !stopping) publishResident(event)
            } },
            onFinished = { handler.post {
                if (resident === session) {
                    resident = null
                    stopping = false
                    stopSelf()
                }
            } },
            acceptDiagnosticReceipt = acceptReceipt)
        resident = session
        publishResident("CONNECTING")
        try { session.start() } catch (e: Exception) {
            resident = null
            shutdown()
            stopSelf()
            throw e
        }
    }

    private fun publishResident(event: String) {
        val status = when {
            event.startsWith("attempt_failed") || event.startsWith("session_failed") ||
                event == "FAILED" -> "FAILED"
            event.startsWith("heartbeat_failed") || event.startsWith("claim_failed") -> "RETRYING"
            event == "diagnostic_result_acknowledged" || event == "ACKNOWLEDGED" -> "REGISTERED"
            else -> event
        }
        val phase = when (status) {
            "RETRYING" -> P3WorkerLifecycle.Phase.RETRYING
            "REGISTERED", "REFERENCE", "SYNTHESIZING", "UPLOADING", "STOPPING" -> P3WorkerLifecycle.Phase.REGISTERED
            else -> P3WorkerLifecycle.Phase.CONNECTING
        }
        P3WorkerStatus.update(P3WorkerStatus.Snapshot(phase, nodeId))
        getSystemService(NotificationManager::class.java).notify(NOTIFICATION_ID, notification(status))
    }

    private fun notification(status: String): Notification {
        val icon = when (status) {
            "REACHABLE", "REGISTERED" -> com.qwen.tts.android.R.drawable.ic_p3_online
            "RETRYING" -> com.qwen.tts.android.R.drawable.ic_p3_retry
            else -> com.qwen.tts.android.R.drawable.ic_p3_connecting
        }
        val description = when (status) {
            "REACHABLE" -> "Coordinator reachable · health check only"
            "REGISTERED" -> "Registered · diagnostic"
            "RETRYING" -> "Disconnected · reconnecting"
            "REFERENCE" -> "Preparing reference files"
            "SYNTHESIZING" -> "Synthesizing speech"
            "UPLOADING" -> "Returning WAV"
            "STOPPING" -> "Stopping after active task"
            "FAILED" -> "Diagnostic task failed"
            else -> "Connecting to coordinator"
        }
        val open = PendingIntent.getActivity(this, 2,
            Intent(this, com.qwen.tts.android.MainActivity::class.java)
                .addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        val stop = PendingIntent.getService(this, 1,
            Intent(this, P3HealthService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        return Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(icon)
            .setContentTitle("VoiceStudio Worker")
            .setContentText(description)
            .setContentIntent(open)
            .setOnlyAlertOnce(true)
            .setShowWhen(false)
            .setVisibility(Notification.VISIBILITY_PRIVATE)
            .setOngoing(true)
            .addAction(Notification.Action.Builder(null, "Stop", stop).build())
            .build()
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        shutdown()
        stopSelf()
    }

    private fun shutdown() {
        handler.removeCallbacks(refresh)
        lifecycle?.close()
        lifecycle = null
        resident?.requestStop()
        resident = null
        stopping = false
        nodeId = ""
        P3WorkerStatus.clear()
        stopForeground(STOP_FOREGROUND_REMOVE)
    }

    override fun onDestroy() {
        shutdown()
        super.onDestroy()
    }

    companion object {
        const val ACTION_PRODUCTION_START = "com.voicestudio.p3.PRODUCTION_START"
        const val ACTION_ISOLATED_START = "com.voicestudio.p3.ISOLATED_START"
        const val EXTRA_FINGERPRINT = "model_fingerprint"
        const val ACTION_START = "com.voicestudio.p3.HEALTH_START"
        const val ACTION_STOP = "com.voicestudio.p3.HEALTH_STOP"
        const val EXTRA_URL = "coordinator_url"
        const val EXTRA_TOKEN = "bearer_token"
        const val EXTRA_NODE = "node_id"
        private const val CHANNEL_ID = "p3_health"
        private const val NOTIFICATION_ID = 3131
    }
}
