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
            stopSelf()
            return START_NOT_STICKY
        }
        if (intent?.action != ACTION_START) {
            stopSelf()
            return START_NOT_STICKY
        }
        if (lifecycle != null) return START_NOT_STICKY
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
        nodeId = ""
        P3WorkerStatus.clear()
        stopForeground(STOP_FOREGROUND_REMOVE)
    }

    override fun onDestroy() {
        shutdown()
        super.onDestroy()
    }

    companion object {
        const val ACTION_START = "com.voicestudio.p3.HEALTH_START"
        const val ACTION_STOP = "com.voicestudio.p3.HEALTH_STOP"
        const val EXTRA_URL = "coordinator_url"
        const val EXTRA_TOKEN = "bearer_token"
        const val EXTRA_NODE = "node_id"
        private const val CHANNEL_ID = "p3_health"
        private const val NOTIFICATION_ID = 3131
    }
}
