package com.qwen.tts.studio.p3

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import com.qwen.tts.android.BuildConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import androidx.compose.runtime.rememberCoroutineScope

/**
 * Transport-only P3 loopback lab. It does not claim tasks or invoke the TTS engine.
 * The bearer token is held only in Compose memory and is never persisted or logged.
 */
@Composable
fun P3LabPanel() {
    var endpoint by rememberSaveable { mutableStateOf("http://127.0.0.1:18763") }
    var nodeId by rememberSaveable { mutableStateOf("android-lab-01") }
    var token by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    var status by remember { mutableStateOf("Not connected") }
    var details by remember { mutableStateOf("Loopback laboratory only. Production Android registration remains disabled.") }
    val scope = rememberCoroutineScope()
    val samplingVectorsVerified = remember {
        runCatching { P3SamplingContract.verifyGoldenVectors() }.isSuccess
    }

    fun runConnection(register: Boolean) {
        if (busy) return
        busy = true
        status = if (register) "Connecting and registering..." else "Checking heartbeat..."
        details = ""
        scope.launch {
            try {
                val result = withContext(Dispatchers.IO) {
                    check(P3SamplingContract.verifyGoldenVectors()) { "P3 sampling golden vectors failed" }
                    val profile = P3WorkerProfile(
                        backend = "lab_transport",
                        modelId = "android-transport-lab",
                        modelFingerprint = "f88df76a74168bfbeff37a8ef3717e4296eb8db0e148a5e055e2660876d92014",
                        samplingContract = "transport-only-no-inference",
                        workerVersion = BuildConfig.VERSION_NAME,
                        computeBackend = "transport-only",
                    )
                    val client = P3WorkerClient(
                        baseUrl = endpoint,
                        bearerToken = token,
                        nodeId = nodeId,
                        profile = profile,
                        activeLimit = 1,
                    )
                    val health = client.health()
                    val registration = if (register) client.register().optString("status") else client.heartbeatOrRegister()
                    if (register) client.heartbeat()
                    val control = client.nodeControl()
                    Triple(health.optInt("api_version"), registration, control)
                }
                status = "P3 API connected"
                details = "API v" + result.first + " · " + result.second +
                    " · node enabled=" + result.third.enabled + " · update=" + result.third.updateState +
                    "\nNo task was claimed and no synthesis was started."
            } catch (error: Exception) {
                status = "Connection failed"
                details = error.message ?: error.javaClass.simpleName
            } finally {
                busy = false
            }
        }
    }

    ElevatedCard(Modifier.fillMaxWidth()) {
        Column(
            Modifier.fillMaxWidth().padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text("P3 Worker · Loopback Lab", style = MaterialTheme.typography.titleMedium)
            Text(
                "Sampling golden vectors: " + if (samplingVectorsVerified) "PASS" else "FAIL",
                color = if (samplingVectorsVerified) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.labelMedium,
            )
            Text(
                "仅用于隔离联调：验证 Health、Register、Heartbeat 和 Node Control。此页面不会认领任务、生成语音或连接生产 Manager。",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            OutlinedTextField(
                value = endpoint,
                onValueChange = { endpoint = it },
                modifier = Modifier.fillMaxWidth(),
                singleLine = true,
                label = { Text("Lab URL") },
                supportingText = { Text("示例：http://127.0.0.1:随机端口") },
            )
            OutlinedTextField(
                value = nodeId,
                onValueChange = { nodeId = it },
                modifier = Modifier.fillMaxWidth(),
                singleLine = true,
                label = { Text("Lab node ID") },
            )
            OutlinedTextField(
                value = token,
                onValueChange = { token = it },
                modifier = Modifier.fillMaxWidth(),
                singleLine = true,
                label = { Text("Temporary Bearer Token") },
                visualTransformation = PasswordVisualTransformation(),
                supportingText = { Text("令牌只保存在当前界面内存，不写入配置或日志。") },
            )
            Button(
                onClick = { runConnection(register = true) },
                enabled = !busy && token.isNotBlank() && nodeId.isNotBlank() && endpoint.isNotBlank(),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text(if (busy) "Working..." else "Health + Register + Heartbeat")
            }
            OutlinedButton(
                onClick = { runConnection(register = false) },
                enabled = !busy && token.isNotBlank() && nodeId.isNotBlank() && endpoint.isNotBlank(),
                modifier = Modifier.fillMaxWidth(),
            ) { Text("Heartbeat + Refresh Control") }
            Text(status, style = MaterialTheme.typography.titleSmall)
            if (details.isNotBlank()) {
                Text(details, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}
