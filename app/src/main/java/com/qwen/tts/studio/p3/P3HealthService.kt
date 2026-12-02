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
 * dataSync is time-limited on Android 15+; stop when the platform requests it.
 */
class P3HealthService : Service() {
    private var lifecycle: P3WorkerLifecycle? = null
    private val handler = Handler(Looper.getMainLooper())
    private val refresh = object : Runnable {
        override fun run() {
            val snapshot = lifecycle?.snapshot() ?: return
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
            ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        lifecycle = P3WorkerLifecycle(client).also { it.start() }
        handler.post(refresh)
        return START_NOT_STICKY
    }

    private fun notification(status: String): Notification {
        val stop = PendingIntent.getService(this, 1,
            Intent(this, P3HealthService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        return Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.stat_notify_sync)
            .setContentTitle("VoiceStudio P3 health diagnostic")
            .setContentText(status)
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
