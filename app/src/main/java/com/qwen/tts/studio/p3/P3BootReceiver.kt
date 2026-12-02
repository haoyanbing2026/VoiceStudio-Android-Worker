package com.qwen.tts.studio.p3

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import androidx.core.content.ContextCompat
import android.util.Log

/** Restores the user-enabled Worker after device reboot or app replacement. */
class P3BootReceiver : BroadcastReceiver() {
    companion object { private const val TAG = "P3BootReceiver" }

    override fun onReceive(context: Context, intent: Intent?) {
        val action = intent?.action ?: return
        if (action != Intent.ACTION_BOOT_COMPLETED && action != Intent.ACTION_MY_PACKAGE_REPLACED) return
        val config = P3WorkerSettings.load(context)
        if (!config.enabled || !config.autoStart || config.token.isBlank() ||
            !config.fingerprint.matches(Regex("[0-9a-f]{64}"))) return
        val service = Intent(context, P3HealthService::class.java)
            .setAction(P3HealthService.ACTION_PRODUCTION_START)
            .putExtra(P3HealthService.EXTRA_URL, config.url)
            .putExtra(P3HealthService.EXTRA_TOKEN, config.token)
            .putExtra(P3HealthService.EXTRA_NODE, config.nodeId)
            .putExtra(P3HealthService.EXTRA_FINGERPRINT, config.fingerprint)
        try {
            ContextCompat.startForegroundService(context, service)
            Log.i(TAG, "Boot restore requested for " + config.nodeId)
        } catch (e: Exception) {
            Log.e(TAG, "Boot restore could not start foreground service: " + e.javaClass.simpleName)
            context.getSharedPreferences("p3_worker_settings", Context.MODE_PRIVATE).edit()
                .putLong("last_boot_restore_epoch", System.currentTimeMillis())
                .putString("last_boot_restore_error", e.javaClass.simpleName)
                .apply()
        }
    }
}
