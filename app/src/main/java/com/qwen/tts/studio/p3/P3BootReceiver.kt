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
        val prefs = context.getSharedPreferences("p3_worker_settings", Context.MODE_PRIVATE)
        fun record(status: String, detail: String = "") {
            prefs.edit()
                .putLong("last_boot_restore_epoch", System.currentTimeMillis())
                .putString("last_boot_restore_status", status)
                .putString("last_boot_restore_detail", detail.take(160))
                .apply()
        }
        record("RECEIVED", action)
        val config = P3WorkerSettings.load(context)
        val skipReason = when {
            !config.enabled -> "worker_disabled"
            !config.autoStart -> "auto_start_disabled"
            config.token.isBlank() -> "token_unavailable"
            !config.fingerprint.matches(Regex("[0-9a-f]{64}")) -> "model_fingerprint_unavailable"
            else -> ""
        }
        if (skipReason.isNotEmpty()) {
            record("SKIPPED", skipReason)
            Log.w(TAG, "Boot restore skipped: " + skipReason)
            return
        }
        val service = Intent(context, P3HealthService::class.java)
            .setAction(P3HealthService.ACTION_PRODUCTION_START)
            .putExtra(P3HealthService.EXTRA_URL, config.url)
            .putExtra(P3HealthService.EXTRA_TOKEN, config.token)
            .putExtra(P3HealthService.EXTRA_NODE, config.nodeId)
            .putExtra(P3HealthService.EXTRA_FINGERPRINT, config.fingerprint)
            .putExtra(P3HealthService.EXTRA_BOOT_RESTORE, true)
        try {
            ContextCompat.startForegroundService(context, service)
            record("REQUESTED")
            Log.i(TAG, "Boot restore requested for " + config.nodeId)
        } catch (e: Exception) {
            record("START_FAILED", e.javaClass.simpleName)
            Log.e(TAG, "Boot restore could not start foreground service: " + e.javaClass.simpleName)
        }
    }
}
