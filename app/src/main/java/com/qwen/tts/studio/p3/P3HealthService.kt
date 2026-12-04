package com.qwen.tts.studio.p3

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.net.wifi.WifiManager
import androidx.core.content.ContextCompat
import com.qwen.tts.android.MainActivity
import com.qwen.tts.android.P3ResidentRuntime
import java.io.File

/** User-visible, persistent Android production Worker. */
class P3HealthService : Service() {
    private var resident: P3ResidentSession? = null
    private var stopping = false
    private var nodeId = ""
    private var detail = "CONNECTING"
    private var frames = 0
    private var budget = 0
    private var startedAt = 0L
    private var completed = 0
    private var failed = 0
    private var lastError = ""
    private var lastProgressPublish = 0L
    private var cpuLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var bootRestoreRequested = false
    private var production = true
    private var recoveryScheduled = false
    private var coldStartScheduled = false
    private var restartWakeLock: PowerManager.WakeLock? = null

    private fun releaseRestartWakeLock() {
        restartWakeLock?.let { if (it.isHeld) it.release() }
        restartWakeLock = null
    }

    private fun holdRestartWakeLock(delayMs: Long) {
        releaseRestartWakeLock()
        restartWakeLock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "VoiceStudio:PendingProcessRestart")
            .apply { setReferenceCounted(false); acquire(delayMs + 5000L) }
    }
    private val coldStartRestart = Runnable {
        coldStartScheduled = false
        if (!stopping && resident == null && coldStartRequired &&
            P3WorkerSettings.load(this).enabled) {
            recordRecovery("COLD_START_PROCESS_RESTART_REQUESTED")
            android.os.Process.killProcess(android.os.Process.myPid())
        }
        releaseRestartWakeLock()
    }
    private val recoveryRestart = Runnable {
        recoveryScheduled = false
        if (!stopping && resident == null && P3ResidentRuntime.requiresProcessRestart() &&
            P3WorkerSettings.load(this).enabled) {
            recordRecovery("PROCESS_RESTART_REQUESTED")
            // Keep the started sticky service registered with Android. Do not call
            // stopSelf: the system owns recreation of the dead service process.
            android.os.Process.killProcess(android.os.Process.myPid())
        }
        releaseRestartWakeLock()
    }
    private val handler = Handler(Looper.getMainLooper())
    private val tick = object : Runnable {
        override fun run() {
            if (resident == null) return
            renderResident()
            handler.postDelayed(this, 1000L)
        }
    }
    private val reconnect: Runnable = Runnable {
        if (P3ResidentRuntime.requiresProcessRestart() && !stopping) {
            quarantineResident()
        } else if (stopping || !P3WorkerSettings.load(this).enabled) {
            stopSelf()
        } else {
            runCatching { startProduction(P3WorkerSettings.load(this)) }
                .onFailure {
                    failed++
                    lastError = it.javaClass.simpleName
                    detail = "RETRYING"
                    renderResident()
                    handler.postDelayed(reconnect, retryDelay())
                }
        }
    }

    private var retryCount = 0
    private fun retryDelay(): Long {
        retryCount = (retryCount + 1).coerceAtMost(6)
        return (2_000L shl retryCount).coerceAtMost(60_000L)
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.getBooleanExtra(EXTRA_BOOT_RESTORE, false) == true) {
            bootRestoreRequested = true
            recordBootRestore("SERVICE_STARTED", "")
        }
        if (intent?.action == ACTION_STOP) {
            coldStartRequired = true
            handler.removeCallbacks(coldStartRestart)
            coldStartScheduled = false
            releaseRestartWakeLock()
            recordRecovery("WORKER_USER_STOP_REQUESTED")
            recordPowerSnapshot("POWER_AT_WORKER_STOP")
            P3WorkerSettings.setEnabled(this, false)
            stopping = true
            handler.removeCallbacks(recoveryRestart)
            recoveryScheduled = false
            handler.removeCallbacks(reconnect)
            resident?.requestStop()
            if (resident == null) stopSelf()
            else {
                detail = "STOPPING"
                renderResident()
            }
            return START_NOT_STICKY
        }

        val config = if (intent?.action == ACTION_PRODUCTION_START) {
            val url = intent.getStringExtra(EXTRA_URL).orEmpty()
            val token = intent.getStringExtra(EXTRA_TOKEN).orEmpty()
            val node = intent.getStringExtra(EXTRA_NODE).orEmpty()
            val fingerprint = intent.getStringExtra(EXTRA_FINGERPRINT).orEmpty()
            if (url.isNotBlank() && token.isNotBlank() && node.isNotBlank() && fingerprint.isNotBlank()) {
                P3WorkerSettings.saveConnection(this, url, node, token, fingerprint)
                P3WorkerSettings.setEnabled(this, true)
            }
            P3WorkerSettings.load(this)
        } else if (intent == null || intent.action == ACTION_RESTORE) {
            P3WorkerSettings.load(this)
        } else {
            stopSelf()
            return START_NOT_STICKY
        }

        if (!config.enabled || config.token.isBlank() ||
            !config.fingerprint.matches(Regex("[0-9a-f]{64}"))) {
            P3WorkerSettings.setEnabled(this, false)
            stopSelf()
            return START_NOT_STICKY
        }
        // A rapid stop/start must wait for the old session to drain first.
        if (stopping && resident != null) return START_STICKY
        stopping = false
        if (P3ResidentRuntime.requiresProcessRestart()) {
            ensureForeground()
            quarantineResident()
            return START_STICKY
        }
        if (resident == null && prepareColdStart()) return START_STICKY
        if (resident == null) {
            stopping = false
            runCatching { startProduction(config) }.onFailure {
                failed++
                lastError = it.javaClass.simpleName
                detail = "FAILED"
                renderResident()
                handler.postDelayed(reconnect, retryDelay())
            }
        }
        return START_STICKY
    }

    private fun startProduction(config: P3WorkerSettings.Config) {
        check(resident == null) { "Worker session already active" }
        val client = P3WorkerClient(config.url, config.token, config.nodeId)
        val profile = P3NodeProfile(
            backend = "android_gguf",
            modelId = "f16",
            modelFingerprint = config.fingerprint,
            platform = "android-arm64",
            samplingContract = P3WorkerClient.ANDROID_EXECUTION_CONTRACT,
            workerVersion = com.qwen.tts.android.BuildConfig.VS_BUILD_COMMIT,
            production = true,
        )
        startWorkerSession(
            client,
            profile,
            File(filesDir, "qwen3-tts-models/f16"),
            "qwen-talker-0.6b-base-F16.gguf",
            "qwen-tokenizer-12hz-F16.gguf",
        )
    }

    private fun startWorkerSession(
        client: P3WorkerClient,
        profile: P3NodeProfile,
        modelDir: File,
        talkerName: String,
        tokenizerName: String,
    ) {
        check(Looper.myLooper() == Looper.getMainLooper())
        check(resident == null && !stopping)
        ensureForeground()
        acquireCpuLock()
        acquireWifiLock()
        recordPowerSnapshot("POWER_AT_SESSION_START")
        nodeId = client.nodeId
        production = profile.production
        retryCount = 0
        frames = 0
        budget = 0
        startedAt = 0
        lastError = ""
        detail = "CONNECTING"

        lateinit var session: P3ResidentSession
        session = P3ResidentSession(
            this, client, profile, modelDir, talkerName, tokenizerName,
            onEvent = { event ->
                handler.post { if (resident === session) publishResident(event) }
            },
            onFinished = {
                handler.post {
                    if (resident === session) {
                        resident = null
                        if (!P3WorkerSettings.load(this).enabled) {
                            stopping = false
                            stopSelf()
                        } else if (stopping) {
                            // User re-enabled while graceful stop was in progress.
                            stopping = false
                            if (P3ResidentRuntime.requiresProcessRestart()) quarantineResident()
                            else if (!prepareColdStart()) handler.post(reconnect)
                        } else if (P3ResidentRuntime.requiresProcessRestart()) {
                            quarantineResident()
                        } else {
                            detail = "RETRYING"
                            lastError = if (lastError.isBlank()) "Worker loop restarted" else lastError
                            renderResident()
                            handler.removeCallbacks(reconnect)
                            handler.postDelayed(reconnect, retryDelay())
                        }
                    }
                }
            },
            acceptReceipt = { receipt ->
                receipt.optString("status") == "completed"
            },
        )
        resident = session
        publishResident("CONNECTING")
        handler.post(tick)
        try {
            session.start()
        } catch (e: Exception) {
            resident = null
            handler.removeCallbacks(tick)
            throw e
        }
    }

    /** Only explicit stop/start requests use this path; network retries do not. */
    private fun prepareColdStart(): Boolean {
        if (!coldStartRequired) return false
        if (!P3ResidentRuntime.hasUsedNativeEnvironment()) {
            coldStartRequired = false
            return false
        }
        if (coldStartScheduled || recoveryScheduled) return true
        check(resident == null)
        ensureForeground()
        handler.removeCallbacks(reconnect)
        coldStartScheduled = true
        detail = "COLD_START"
        startedAt = 0L
        recordRecovery("COLD_START_PROCESS_RESTART_SCHEDULED", 1000L)
        renderResident()
        holdRestartWakeLock(1000L)
        handler.postDelayed(coldStartRestart, 1000L)
        return true
    }

    private fun quarantineResident() {
        handler.removeCallbacks(coldStartRestart)
        if (coldStartScheduled) releaseRestartWakeLock()
        coldStartScheduled = false
        handler.removeCallbacks(reconnect)
        handler.removeCallbacks(tick)
        resident?.requestStop()
        startedAt = 0L
        detail = "RESTART_REQUIRED"
        recordPowerSnapshot("POWER_AT_QUARANTINE")
        lastError = "Vulkan DeviceLost; process restart required"
        cpuLock?.let { if (it.isHeld) it.release() }
        cpuLock = null
        wifiLock?.let { if (it.isHeld) it.release() }
        wifiLock = null
        renderResident()
        if (resident == null) scheduleProcessRecovery()
    }

    private fun recordPowerSnapshot(event: String) {
        // Android public APIs do not expose every OEM performance-mode setting.
        runCatching {
            val power = getSystemService(PowerManager::class.java)
            val battery = registerReceiver(null, android.content.IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            val record = org.json.JSONObject()
                .put("timestamp_epoch_ms", System.currentTimeMillis())
                .put("event", event)
                .put("process_id", android.os.Process.myPid())
                .put("power_save", power.isPowerSaveMode)
                .put("device_idle", power.isDeviceIdleMode)
                .put("interactive", power.isInteractive)
            if (android.os.Build.VERSION.SDK_INT >= 29)
                record.put("thermal_status", power.currentThermalStatus)
            battery?.let {
                val temperature = it.getIntExtra(android.os.BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
                if (temperature != Int.MIN_VALUE) record.put("battery_temperature_c", temperature / 10.0)
                record.put("charging_source", it.getIntExtra(android.os.BatteryManager.EXTRA_PLUGGED, 0))
            }
            P3DiagnosticJournal(File(filesDir, "p3-diagnostics")).append(record)
        }
    }

    private fun recordRecovery(event: String, delayMs: Long = 0L) {
        P3DiagnosticJournal(File(filesDir, "p3-diagnostics")).append(
            org.json.JSONObject().put("timestamp_epoch_ms", System.currentTimeMillis())
                .put("event", event).put("delay_ms", delayMs)
                .put("process_id", android.os.Process.myPid()))
    }

    private fun scheduleProcessRecovery() {
        if (recoveryScheduled || stopping || !P3WorkerSettings.load(this).enabled) return
        val prefs = getSharedPreferences("p3_worker_recovery", MODE_PRIVATE)
        val previous = prefs.getString("restart_history", "").orEmpty()
            .split(',').mapNotNull { it.toLongOrNull() }
        val decision = P3RecoveryPolicy.decide(System.currentTimeMillis(), previous)
        val delay = decision.delayMs
        if (delay == null || !prefs.edit().putString("restart_history",
                decision.timestamps.joinToString(",")).commit()) {
            recordRecovery("PROCESS_RESTART_BLOCKED")
            return
        }
        recoveryScheduled = true
        recordRecovery("PROCESS_RESTART_SCHEDULED", delay)
        detail = "RECOVERING_PROCESS"
        renderResident()
        holdRestartWakeLock(delay)
        handler.postDelayed(recoveryRestart, delay)
    }

    private fun ensureForeground() {
        val manager = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID, "VoiceStudio Worker", NotificationManager.IMPORTANCE_LOW
        )
        channel.description = "Persistent status for the VoiceStudio synthesis Worker"
        manager.createNotificationChannel(channel)
        startForeground(
            NOTIFICATION_ID,
            notification("CONNECTING"),
            if (android.os.Build.VERSION.SDK_INT >= 34) ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE else 0,
        )
    }

    private fun acquireWifiLock() {
        if (wifiLock?.isHeld == true) return
        val manager = getSystemService(WifiManager::class.java)
        wifiLock = manager.createWifiLock(WifiManager.WIFI_MODE_FULL, "VoiceStudio:CoordinatorWifi")
            .apply {
                setReferenceCounted(false)
                acquire()
            }
    }

    private fun recordBootRestore(status: String, detail: String) {
        getSharedPreferences("p3_worker_settings", MODE_PRIVATE).edit()
            .putLong("last_boot_restore_epoch", System.currentTimeMillis())
            .putString("last_boot_restore_status", status)
            .putString("last_boot_restore_detail", detail.take(160))
            .apply()
    }

    private fun acquireCpuLock() {
        if (cpuLock?.isHeld == true) return
        cpuLock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "VoiceStudio:ProductionWorker")
            .apply {
                setReferenceCounted(false)
                acquire()
            }
    }

    private fun publishResident(event: String) {
        if (bootRestoreRequested && (event.startsWith("heartbeat_failed") || event.startsWith("session_failed:"))) {
            recordBootRestore("RETRYING", event.substringAfter(':').take(120))
        }
        if (event.startsWith("progress:")) {
            val fields = event.split(":")
            frames = fields.getOrNull(1)?.toIntOrNull()?.coerceAtLeast(0) ?: return
            budget = fields.getOrNull(2)?.toIntOrNull()?.coerceAtLeast(0) ?: 0
            val now = android.os.SystemClock.elapsedRealtime()
            if (now - lastProgressPublish >= 1000L) {
                lastProgressPublish = now
                renderResident()
            }
            return
        }
        when {
            event == "REFERENCE" -> {
                recordPowerSnapshot("POWER_AT_TASK_START")
                startedAt = android.os.SystemClock.elapsedRealtime()
                frames = 0
                budget = 0
                lastError = ""
                detail = event
            }
            event == "worker_result_acknowledged" || event == "diagnostic_result_acknowledged" -> {
                completed++
                startedAt = 0
                detail = "REGISTERED"
                lastError = ""
            }
            event.startsWith("attempt_failed:") || event.startsWith("session_failed:") -> {
                failed++
                startedAt = 0
                lastError = event.substringAfter(':')
                detail = "FAILED"
            }
            event.startsWith("heartbeat_failed") || event.startsWith("claim_failed") -> {
                lastError = event.substringAfter(':')
                if (startedAt == 0L) detail = "RETRYING"
            }
            event == "REGISTERED" -> {
                if (startedAt == 0L) detail = event
                if (bootRestoreRequested) {
                    recordBootRestore("CONNECTED", "")
                    bootRestoreRequested = false
                }
            }
            event == "ACKNOWLEDGED" -> Unit
            else -> detail = event
        }
        renderResident()
    }

    private fun renderResident() {
        val status = if (stopping) "STOPPING" else detail
        val phase = when (status) {
            "RETRYING" -> P3WorkerLifecycle.Phase.RETRYING
            "REGISTERED", "REFERENCE", "SYNTHESIZING", "UPLOADING", "STOPPING" ->
                P3WorkerLifecycle.Phase.REGISTERED
            else -> P3WorkerLifecycle.Phase.CONNECTING
        }
        val elapsed = if (startedAt == 0L) 0L else
            (android.os.SystemClock.elapsedRealtime() - startedAt) / 1000L
        P3WorkerStatus.update(
            P3WorkerStatus.Snapshot(
                phase = phase,
                nodeId = nodeId,
                detail = status,
                production = production,
                frames = frames,
                frameBudget = budget,
                elapsedSeconds = elapsed,
                completed = completed,
                failed = failed,
                lastError = lastError,
            )
        )
        getSystemService(NotificationManager::class.java).notify(NOTIFICATION_ID, notification(status))
    }

    private fun notification(status: String): Notification {
        val icon = when (status) {
            "REGISTERED", "REFERENCE", "SYNTHESIZING", "UPLOADING", "STOPPING" ->
                com.qwen.tts.android.R.drawable.ic_p3_online
            "RETRYING" -> com.qwen.tts.android.R.drawable.ic_p3_retry
            else -> com.qwen.tts.android.R.drawable.ic_p3_connecting
        }
        val description = when (status) {
            "REGISTERED" -> "在线空闲 · 正式生产"
            "RETRYING" -> "断线重连 · 正在恢复"
            "REFERENCE" -> "正在准备参考语音"
            "SYNTHESIZING" -> "正在合成 · $frames 帧" + if (budget > 0) " / 上限 $budget" else ""
            "UPLOADING" -> "正在回传 WAV"
            "STOPPING" -> "正在停止"
            "FAILED" -> "任务异常 · $lastError"
            "RESTART_REQUIRED" -> "GPU设备异常 · 请重启应用进程"
            "RECOVERING_PROCESS" -> "GPU设备异常 · 正在恢复进程"
            "COLD_START" -> "正在刷新原生引擎环境"
            else -> "正在连接总控"
        }
        val open = PendingIntent.getActivity(
            this, 2,
            Intent(this, MainActivity::class.java)
                .addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val stop = PendingIntent.getService(
            this, 1,
            Intent(this, P3HealthService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        return Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(icon)
            .setContentTitle("VoiceStudio Worker")
            .setContentText(description)
            .setSubText("成功 $completed · 失败 $failed")
            .setContentIntent(open)
            .setOnlyAlertOnce(true)
            .setShowWhen(false)
            .setVisibility(Notification.VISIBILITY_PRIVATE)
            .setOngoing(true)
            .addAction(Notification.Action.Builder(null, "关闭 Worker", stop).build())
            .build()
    }

    private fun stopWorker() {
        handler.removeCallbacks(coldStartRestart)
        coldStartScheduled = false
        releaseRestartWakeLock()
        handler.removeCallbacks(recoveryRestart)
        recoveryScheduled = false
        stopping = true
        handler.removeCallbacks(reconnect)
        resident?.requestStop()
        if (resident == null) stopSelf()
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        P3WorkerSettings.setEnabled(this, false)
        stopWorker()
    }

    private fun shutdown() {
        handler.removeCallbacks(coldStartRestart)
        coldStartScheduled = false
        releaseRestartWakeLock()
        handler.removeCallbacks(recoveryRestart)
        recoveryScheduled = false
        handler.removeCallbacks(tick)
        handler.removeCallbacks(reconnect)
        resident?.requestStop()
        resident = null
        cpuLock?.let { if (it.isHeld) it.release() }
        cpuLock = null
        wifiLock?.let { if (it.isHeld) it.release() }
        wifiLock = null
        nodeId = ""
        P3WorkerStatus.clear()
        stopForeground(STOP_FOREGROUND_REMOVE)
    }

    override fun onDestroy() {
        shutdown()
        super.onDestroy()
    }

    companion object {
        // Process-local only: a new process is already a cold start.
        private var coldStartRequired = false
        const val ACTION_PRODUCTION_START = "com.voicestudio.p3.PRODUCTION_START"
        const val ACTION_RESTORE = "com.voicestudio.p3.RESTORE"
        const val ACTION_STOP = "com.voicestudio.p3.STOP"
        const val EXTRA_FINGERPRINT = "model_fingerprint"
        const val EXTRA_URL = "coordinator_url"
        const val EXTRA_TOKEN = "bearer_token"
        const val EXTRA_NODE = "node_id"
        const val EXTRA_BOOT_RESTORE = "boot_restore"
        private const val CHANNEL_ID = "p3_worker"
        private const val NOTIFICATION_ID = 3131
    }
}
