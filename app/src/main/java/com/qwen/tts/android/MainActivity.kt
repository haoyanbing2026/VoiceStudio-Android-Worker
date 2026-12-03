package com.qwen.tts.android

import android.Manifest
import android.app.Application
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContentTransitionScope
import androidx.compose.animation.core.tween
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.VolumeUp
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.filled.GraphicEq
import androidx.compose.material.icons.filled.History
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.RecordVoiceOver
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExposedDropdownMenuBox
import androidx.compose.material3.ExposedDropdownMenuDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.qwen.tts.android.data.VoiceRecorder
import com.qwen.tts.android.data.db.GenerationEntity
import com.qwen.tts.android.data.db.QwenDatabase
import com.qwen.tts.android.data.db.VoiceProfileEntity
import com.qwen.tts.android.ui.theme.QwenTtsTheme
import com.qwen.tts.studio.engine.QwenEngine
import java.io.File
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private data class ModelFile(
    val name: String,
    val url: String?,
    val sizeBytes: Long,
)

private data class ModelVariant(
    val id: String,
    val label: String,
    val displayName: String,
    val files: List<ModelFile>,
    val talkerName: String,
) {
    val totalBytes: Long = files.sumOf { it.sizeBytes }
    val tokenizerName: String get() = files.single { it.name.startsWith("qwen-tokenizer-") }.name
}

private data class LanguageOption(val label: String, val id: Int)
private data class BackendOption(val id: String, val label: String, val preference: Int)
private data class GenerationTimeEstimate(val totalMillis: Long, val sampleSize: Int)

private val languageOptions = listOf(
    LanguageOption("English", 2050),
    LanguageOption("German", 2053),
    LanguageOption("Spanish", 2054),
    LanguageOption("French", 2061),
    LanguageOption("Chinese", 2055),
    LanguageOption("Japanese", 2058),
    LanguageOption("Korean", 2064),
    LanguageOption("Russian", 2069),
)

private val backendOptions = listOf(
    BackendOption("cpu", "CPU", QwenEngine.BACKEND_CPU),
    BackendOption("hybrid", "Hybrid (CPU + Vulkan)", QwenEngine.BACKEND_AUTO),
    BackendOption("gpu", "Vulkan GPU (experimental)", QwenEngine.BACKEND_GPU),
)

private val defaultBackendOption = backendOptions.first { it.id == "hybrid" }

// A2.30.5: validated FP16 Hybrid predictor profile (audits 40 and 42).
private val validatedPredictorFusions = setOf("CPU_QKV", "CPU_FFN")
private const val validatedPredictorThreads = 4

private object QwenModel {
    private const val repo = "Serveurperso/Qwen3-TTS-GGUF"
    private const val baseUrl = "https://huggingface.co/$repo/resolve/main"

    val defaultVariant: ModelVariant = variant(
        id = "q4_k_m",
        label = "Q4_K_M",
        displayName = "Qwen3-TTS 0.6B Q4_K_M",
        talkerName = "qwen-talker-0.6b-base-Q4_K_M.gguf",
        tokenizerName = "qwen-tokenizer-12hz-Q4_K_M.gguf",
        talkerSizeBytes = 628_905_056L,
        tokenizerSizeBytes = 254_974_752L,
    )

    val fp16Variant = variant(
        id = "f16",
        label = "FP16",
        displayName = "Qwen3-TTS 0.6B FP16",
        talkerName = "qwen-talker-0.6b-base-F16.gguf",
        tokenizerName = "qwen-tokenizer-12hz-F16.gguf",
        talkerSizeBytes = 1_841_716_288L,
        tokenizerSizeBytes = 358_980_384L,
        talkerUrl = "https://github.com/haoyanbing2026/VoiceStudio-Android-Worker/releases/download/fp16-models-v1/qwen-talker-0.6b-base-F16.gguf",
        tokenizerUrl = "https://github.com/haoyanbing2026/VoiceStudio-Android-Worker/releases/download/fp16-models-v1/qwen-tokenizer-12hz-F16.gguf",
    )
    val variants = listOf(defaultVariant, fp16Variant)
    val fp16Hashes = mapOf(
        "qwen-talker-0.6b-base-F16.gguf" to "bae084a424e9eb64982573d1bd6cc559b125e186442e0d8d0bd03f933a7d0b12",
        "qwen-tokenizer-12hz-F16.gguf" to "22b6114e83ca845ed3cfe43e7af155800f42c6c95c8a3366887d77354959992b",
    )

    val obsoleteFileNames = setOf(
        "qwen-talker-0.6b-base-Q8_0.gguf",
        "qwen-talker-0.6b-base-NVFP4.gguf",
        "qwen-tokenizer-12hz-Q8_0.gguf",
    )

    // Q8_0 and NVFP4 used to be available here. The Android app now intentionally
    // ships one supported path: Q4_K_M.

    fun variantById(id: String): ModelVariant =
        variants.firstOrNull { it.id == id } ?: defaultVariant

    private fun variant(
        id: String,
        label: String,
        displayName: String,
        talkerName: String,
        tokenizerName: String,
        talkerSizeBytes: Long,
        tokenizerSizeBytes: Long,
        talkerUrl: String? = "$baseUrl/$talkerName?download=true",
        tokenizerUrl: String? = "$baseUrl/$tokenizerName?download=true",
    ): ModelVariant =
        ModelVariant(
            id = id,
            label = label,
            displayName = displayName,
            talkerName = talkerName,
            files = listOf(
                ModelFile(tokenizerName, tokenizerUrl, tokenizerSizeBytes),
                ModelFile(talkerName, talkerUrl, talkerSizeBytes),
            ),
        )
}

data class QwenTtsUiState(
    val iclWav: String? = null,
    val iclText: String = "",
    val useIcl: Boolean = false,
    val samplingProfile: String = "D1",
    val temperatureText: String = "1.10",
    val topKText: String = "50",
    val topPText: String = "1.0",
    val repetitionText: String = "1.05",
    val seedText: String = "20261124",
    val audioTokensText: String = "8192",
    val text: String = "Hello World from Qwen3 TTS running on Android on-device!",
    val selectedModelId: String = QwenModel.defaultVariant.id,
    val selectedBackendId: String = defaultBackendOption.id,
    val selectedVoiceId: String? = null,
    val activeBackendName: String? = null,
    val modelReady: Boolean = false,
    val loaded: Boolean = false,
    val busy: Boolean = false,
    val downloading: Boolean = false,
    val downloadProgress: Float = 0f,
    val downloadBytes: Long = 0L,
    val downloadTotalBytes: Long = QwenModel.defaultVariant.totalBytes,
    val status: String = "Model not downloaded",
    val error: String? = null,
    val sampleRate: Int = 0,
    val sampleCount: Int = 0,
    val synthesisMillis: Long = 0,
    val playing: Boolean = false,
    val playingGenerationId: Long? = null,
    val operationElapsedMillis: Long = 0,
    val synthesisFrames: Int = 0,
    val maxAudioTokens: Int = 512,
    val cpuThreads: Int = 0,
    val selectedCpuThreads: Int = 0,
    val predictorFusions: Set<String> = validatedPredictorFusions,
    val generationThreads: Int = 0,
    val predictorThreads: Int = validatedPredictorThreads,
    val decoderThreads: Int = 0,
    val decoderTestState: String = "IDLE",
    val decoderTestName: String = "",
    val decoderTestStage: String = "",
    val decoderTestElapsedMillis: Long = 0,
    val decoderTestMessage: String = "",
    val decoderTestMetrics: String = "",
    val selectedLanguageId: Int = 2050,
    val tokenizeMillis: Long = 0,
    val encodeMillis: Long = 0,
    val generateMillis: Long = 0,
    val decodeMillis: Long = 0,
    val decodeFrames: Int = 0,
    val decodeSamples: Long = 0,
    val decodeGraphComputeMillis: Long = 0,
    val savedFileName: String? = null,
    val snackbarMessage: String? = null,
    val estimatedSynthesisMillis: Long? = null,
    val estimateSampleCount: Int = 0,
    val supportsCloning: Boolean? = null,
    val speakerEmbeddingDim: Int = 0,
)

class MainViewModel(application: Application) : AndroidViewModel(application) {
    private val modelRoot = File(application.filesDir, "qwen3-tts-models")
    private val modelDir: File get() = if (selectedVariant().id == "f16") File(modelRoot, "f16") else modelRoot
    private val voiceDir = File(application.filesDir, "voices")
    private val generationDir = File(application.filesDir, "generations")
    private val dao = QwenDatabase.getDatabase(application).qwenDao()
    private val recorder = VoiceRecorder()

    val voices = dao.observeVoices().stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), emptyList())
    val generations = dao.observeGenerations().stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), emptyList())
    val recorderState = recorder.state

    private val _uiState = MutableStateFlow(
        QwenTtsUiState(
            modelReady = isModelReady(QwenModel.defaultVariant),
            downloadTotalBytes = QwenModel.defaultVariant.totalBytes,
        ),
    )
    val uiState = _uiState.asStateFlow()

    private var engine: QwenEngine? = null
    @Volatile private var nativeDeviceLost = false
    private val p3EngineOwner = Any()
    private var p3NativeActive = false
    private var p3DeferredRelease = false

    // A2.30.6: do not destroy or call into a poisoned Vulkan context.
    // Native resources intentionally survive until the process is restarted.
    private fun releaseEngineSafely() {
        synchronized(p3EngineOwner) {
            if (p3NativeActive) {
                p3DeferredRelease = true
                return
            }
            if (!nativeDeviceLost) engine?.close()
            engine = null
        }
    }

    private var generatedAudio: FloatArray? = null
    private var playJob: Job? = null
    private var operationTickerJob: Job? = null
    private var activeTrack: AudioTrack? = null

    private val sessionPrefs = application.getSharedPreferences("voicestudio_session", android.content.Context.MODE_PRIVATE)

    private fun restoreSession(base: QwenTtsUiState): QwenTtsUiState {
        val p = sessionPrefs
        return base.copy(
            iclWav = p.getString("iclWav", null).takeIf { it != null && File(it).isFile },
            iclText = p.getString("iclText", base.iclText) ?: base.iclText,
            useIcl = p.getBoolean("useIcl", base.useIcl),
            samplingProfile = p.getString("samplingProfile", base.samplingProfile) ?: base.samplingProfile,
            temperatureText = p.getString("temperatureText", base.temperatureText) ?: base.temperatureText,
            topKText = p.getString("topKText", base.topKText) ?: base.topKText,
            topPText = p.getString("topPText", base.topPText) ?: base.topPText,
            repetitionText = p.getString("repetitionText", base.repetitionText) ?: base.repetitionText,
            seedText = p.getString("seedText", base.seedText) ?: base.seedText,
            audioTokensText = p.getString("audioTokensText", base.audioTokensText) ?: base.audioTokensText,
            text = p.getString("text", base.text) ?: base.text,
            selectedModelId = QwenModel.variantById(p.getString("selectedModelId", base.selectedModelId) ?: base.selectedModelId).id,
            selectedBackendId = backendOptionById(p.getString("selectedBackendId", base.selectedBackendId) ?: base.selectedBackendId).id,
            selectedVoiceId = p.getString("selectedVoiceId", null),
            selectedCpuThreads = p.getInt("selectedCpuThreads", base.selectedCpuThreads).coerceIn(0, Runtime.getRuntime().availableProcessors().coerceAtLeast(1)),
            selectedLanguageId = p.getInt("selectedLanguageId", base.selectedLanguageId).takeIf { id -> languageOptions.any { it.id == id } } ?: base.selectedLanguageId,
        )
    }

    private fun saveSession(state: QwenTtsUiState) {
        sessionPrefs.edit()
            .putString("iclWav", state.iclWav)
            .putString("iclText", state.iclText)
            .putBoolean("useIcl", state.useIcl)
            .putString("samplingProfile", state.samplingProfile)
            .putString("temperatureText", state.temperatureText)
            .putString("topKText", state.topKText)
            .putString("topPText", state.topPText)
            .putString("repetitionText", state.repetitionText)
            .putString("seedText", state.seedText)
            .putString("audioTokensText", state.audioTokensText)
            .putString("text", state.text)
            .putString("selectedModelId", state.selectedModelId)
            .putString("selectedBackendId", state.selectedBackendId)
            .putString("selectedVoiceId", state.selectedVoiceId)
            .putInt("selectedCpuThreads", state.selectedCpuThreads)
            .putInt("selectedLanguageId", state.selectedLanguageId)
            .apply()
    }

    private val decoderTestPrefs = application.getSharedPreferences("voicestudio_decoder_test", android.content.Context.MODE_PRIVATE)

    private fun saveDecoderTestState() {
        val state = _uiState.value
        decoderTestPrefs.edit().putString("state", state.decoderTestState)
            .putString("name", state.decoderTestName).putString("stage", state.decoderTestStage)
            .putLong("elapsed_ms", state.decoderTestElapsedMillis).putString("message", state.decoderTestMessage)
            .putString("metrics", state.decoderTestMetrics).commit()
    }

    init {
        val previousTest = decoderTestPrefs.getString("state", "IDLE") ?: "IDLE"
        _uiState.update { it.copy(decoderTestState = if (previousTest == "RUNNING") "INTERRUPTED" else previousTest,
            decoderTestName = decoderTestPrefs.getString("name", "") ?: "",
            decoderTestStage = decoderTestPrefs.getString("stage", "") ?: "",
            decoderTestElapsedMillis = decoderTestPrefs.getLong("elapsed_ms", 0),
            decoderTestMetrics = decoderTestPrefs.getString("metrics", "") ?: "",
            decoderTestMessage = if (previousTest == "RUNNING") "Previous test ended without a terminal result" else decoderTestPrefs.getString("message", "") ?: "") }
        if (previousTest == "RUNNING") saveDecoderTestState()
        val threads = preferredCpuThreadCount()
        _uiState.update { it.copy(selectedCpuThreads = threads, cpuThreads = threads) }
        _uiState.update { restoreSession(it) }
        refreshModelState()
        // Defer until all ViewModel properties (including AtomicFile) are initialized.
        viewModelScope.launch {
            kotlinx.coroutines.yield()
            val audit = readIclAudit() ?: return@launch
            val path = audit.optString("codec_checkpoint_path")
            if (path.isBlank() || !File(path).isFile || audit.optString("application_status") == "saved") return@launch
            _uiState.update { it.copy(status = "Interrupted audio available: open Settings to recover on CPU") }
            val lost = audit.optJSONObject("staged_gpu_gate")?.optBoolean("device_lost") == true ||
                audit.optString("error").contains("DeviceLost", true) ||
                audit.optString("error").contains("VK_ERROR_DEVICE_LOST", true)
            if (lost && !audit.optBoolean("auto_cpu_recovery_attempted") &&
                !_uiState.value.busy && !_uiState.value.downloading) {
                audit.put("auto_cpu_recovery_attempted", true)
                saveIclAudit(audit)
                runCodecRecovery(false)
            }
        }
        viewModelScope.launch {
            _uiState.map { state -> listOf(state.iclWav, state.iclText, state.useIcl, state.samplingProfile, state.temperatureText, state.topKText, state.topPText, state.repetitionText, state.seedText, state.audioTokensText, state.text, state.selectedModelId, state.selectedBackendId, state.selectedVoiceId, state.selectedCpuThreads, state.selectedLanguageId) }
                .distinctUntilChanged().collect { saveSession(_uiState.value) }
        }
    }

    fun importIclFile(uri: Uri, transcript: Boolean) {
        if (_uiState.value.busy) return
        startBusy(status = "Importing reference")
        viewModelScope.launch {
            val result = runCatching {
                withContext(Dispatchers.IO) {
                    val input = getApplication<Application>().contentResolver.openInputStream(uri)
                        ?: error("Cannot open selected file")
                    input.use { stream ->
                        if (transcript) {
                            val bytes = stream.readNBytes(65537)
                            require(bytes.size <= 65536) { "Reference text exceeds 64 KB" }
                            val value = bytes.toString(Charsets.UTF_8).removePrefix("\uFEFF").trim()
                            require(value.isNotBlank()) { "Empty reference transcript" }
                            value
                        } else {
                            val dir = File(getApplication<Application>().filesDir, "a1-reference").apply { mkdirs() }
                            val temp = File.createTempFile("ref-", ".wav", dir)
                            try {
                                temp.outputStream().use { out ->
                                    val buffer = ByteArray(65536)
                                    var total = 0L
                                    while (true) {
                                        val count = stream.read(buffer)
                                        if (count < 0) break
                                        total += count
                                        require(total <= 64L * 1024 * 1024) { "Reference WAV exceeds 64 MB" }
                                        out.write(buffer, 0, count)
                                    }
                                }
                                require(temp.length() >= 44) { "Invalid WAV" }
                                val header = temp.inputStream().use { it.readNBytes(12) }
                                require(String(header, 0, 4, Charsets.US_ASCII) == "RIFF" &&
                                    String(header, 8, 4, Charsets.US_ASCII) == "WAVE") { "Select a RIFF WAV file" }
                                temp.absolutePath
                            } catch (e: Throwable) { temp.delete(); throw e }
                        }
                    }
                }
            }
            stopBusyTicker()
            result.fold(onSuccess = { value ->
                if (!transcript) _uiState.value.iclWav?.let { File(it).delete() }
                _uiState.update { old ->
                    if (transcript) old.copy(iclText = value, busy = false, status = "Reference transcript imported", error = null)
                    else old.copy(iclWav = value, busy = false, status = "Reference WAV imported", error = null)
                }
            }, onFailure = { e -> _uiState.update { it.copy(busy = false, error = e.message, status = "Import failed") } })
        }
    }

    fun setIcl(enabled: Boolean) { if (!_uiState.value.busy) _uiState.update { it.copy(useIcl = enabled) } }
    fun setIclText(value: String) { if (!_uiState.value.busy) _uiState.update { it.copy(iclText = value) } }
    fun setProfile(value: String) {
        if (_uiState.value.busy) return
        _uiState.update {
            when (value) {
                "D1" -> it.copy(samplingProfile = value, temperatureText = "1.10", topKText = "50", topPText = "1.0", repetitionText = "1.05", audioTokensText = "8192")
                "D4" -> it.copy(samplingProfile = value, temperatureText = "1.05", topKText = "50", topPText = "1.0", repetitionText = "1.00", audioTokensText = "8192")
                else -> it.copy(samplingProfile = "CUSTOM")
            }
        }
    }
    fun setSampling(key: String, value: String) {
        if (_uiState.value.busy) return
        _uiState.update {
            when(key) {
                "temperature" -> it.copy(temperatureText = value, samplingProfile = "CUSTOM")
                "top_k" -> it.copy(topKText = value, samplingProfile = "CUSTOM")
                "top_p" -> it.copy(topPText = value, samplingProfile = "CUSTOM")
                "repetition_penalty" -> it.copy(repetitionText = value, samplingProfile = "CUSTOM")
                "seed" -> it.copy(seedText = value)
                "max_audio_tokens" -> it.copy(audioTokensText = value, samplingProfile = "CUSTOM")
                else -> it
            }
        }
    }

    private fun samplingParams(state: QwenTtsUiState): QwenEngine.NativeParams {
        val temperature = state.temperatureText.toFloatOrNull() ?: error("Invalid temperature")
        val topP = state.topPText.toFloatOrNull() ?: error("Invalid top_p")
        val topK = state.topKText.toIntOrNull() ?: error("Invalid top_k")
        val repetition = state.repetitionText.toFloatOrNull() ?: error("Invalid repetition penalty")
        val seed = state.seedText.toLongOrNull() ?: error("Invalid seed")
        val tokens = state.audioTokensText.toIntOrNull() ?: error("Invalid max_audio_tokens")
        require(temperature in 0f..2f && topP > 0f && topP <= 1f && topK in 0..2048 &&
            repetition in 0.1f..3f && seed in -1L..2147483647L && tokens in 1..8192) { "Sampling parameter outside supported test range" }
        return QwenEngine.NativeParams(languageId = state.selectedLanguageId, maxAudioTokens = tokens,
            temperature = temperature, topP = topP, topK = topK, repetitionPenalty = repetition, seed = seed)
    }

    private data class ModelHash(val size: Long, val modified: Long, val digest: ByteArray)
    private val modelHashes = mutableMapOf<String, ModelHash>()

    @Synchronized
    private fun modelSha256(file: File): ByteArray {
        val path = file.canonicalPath
        val size = file.length()
        val modified = file.lastModified()
        modelHashes[path]?.let {
            if (it.size == size && it.modified == modified) return it.digest
        }
        val digest = java.security.MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(1024 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        require(file.length() == size && file.lastModified() == modified) {
            "Model changed during verification: ${file.name}"
        }
        return digest.digest().also { modelHashes[path] = ModelHash(size, modified, it) }
    }

    // Read GGUF v2/v3 metadata only; never load or modify tensor payloads.
    private fun auditGguf(file: File): org.json.JSONObject {
        java.io.RandomAccessFile(file, "r").use { f ->
            fun u32(): Long = Integer.reverseBytes(f.readInt()).toLong() and 0xffffffffL
            fun u64(): Long = java.lang.Long.reverseBytes(f.readLong()).also { require(it >= 0) }
            fun skip(n: Long) {
                require(n >= 0 && n <= f.length() - f.filePointer)
                f.seek(f.filePointer + n)
            }
            fun str(): String {
                val n = u64()
                require(n <= 1048576 && n <= f.length() - f.filePointer)
                return ByteArray(n.toInt()).also { f.readFully(it) }.toString(Charsets.UTF_8)
            }
            fun skipValue(type: Long, depth: Int = 0) {
                require(depth <= 2)
                when (type) {
                    0L, 1L, 7L -> skip(1)
                    2L, 3L -> skip(2)
                    4L, 5L, 6L -> skip(4)
                    10L, 11L, 12L -> skip(8)
                    8L -> skip(u64())
                    9L -> {
                        val element = u32()
                        val count = u64()
                        require(count <= 10000000)
                        val width = when (element) {
                            0L, 1L, 7L -> 1L
                            2L, 3L -> 2L
                            4L, 5L, 6L -> 4L
                            10L, 11L, 12L -> 8L
                            else -> 0L
                        }
                        if (width > 0) skip(count * width)
                        else repeat(count.toInt()) { skipValue(element, depth + 1) }
                    }
                    else -> error("Unsupported GGUF metadata type: $type")
                }
            }
            require(f.readInt() == 0x47475546) { "Invalid GGUF magic" }
            val version = u32()
            require(version == 2L || version == 3L)
            val tensors = u64()
            val metadata = u64()
            require(tensors <= 100000 && metadata <= 100000)
            repeat(metadata.toInt()) { str(); skipValue(u32()) }
            val entries = org.json.JSONArray()
            val counts = mutableMapOf<Long, Int>()
            repeat(tensors.toInt()) {
                val name = str()
                val dims = u32()
                require(dims in 1L..4L)
                val shape = org.json.JSONArray()
                repeat(dims.toInt()) { shape.put(u64()) }
                val type = u32()
                u64() // payload offset
                counts[type] = (counts[type] ?: 0) + 1
                entries.put(org.json.JSONObject().put("name", name).put("shape", shape).put("ggml_type_id", type))
            }
            val histogram = org.json.JSONObject()
            counts.forEach { (type, count) -> histogram.put(type.toString(), count) }
            return org.json.JSONObject().put("file", file.name).put("bytes", file.length())
                .put("sha256", modelSha256(file).joinToString("") { "%02x".format(it.toInt() and 255) })
                .put("gguf_version", version).put("tensor_type_counts", histogram).put("tensors", entries)
        }
    }

    private val iclAuditFile = android.util.AtomicFile(File(getApplication<Application>().filesDir, "last-icl-audit.json"))
    @Volatile private var lastIclAudit: org.json.JSONObject? = null

    @Synchronized
    private fun updateIclFinal(audit: org.json.JSONObject, status: String, detail: String? = null) {
        runCatching {
            if (lastIclAudit !== audit) return
            audit.put("application_status", status)
            if (detail != null) audit.put("application_detail", detail)
            saveIclAudit(audit)
        }
    }

    @Synchronized
    private fun saveIclAudit(report: org.json.JSONObject) {
        lastIclAudit = report
        runCatching {
            val output = iclAuditFile.startWrite()
            try {
                output.write(report.toString().toByteArray(Charsets.UTF_8))
                iclAuditFile.finishWrite(output)
            } catch (e: Exception) {
                iclAuditFile.failWrite(output)
                throw e
            }
        }.onFailure { android.util.Log.w("VoiceStudioA2", "Diagnostic persistence failed", it) }
    }

    private fun readIclAudit(): org.json.JSONObject? =
        lastIclAudit ?: runCatching {
            org.json.JSONObject(iclAuditFile.readFully().toString(Charsets.UTF_8))
        }.getOrNull()

    private fun captureIclAudit(prompt: File, wav: File, params: QwenEngine.NativeParams): org.json.JSONObject {
        val data = org.json.JSONObject(prompt.readText())
        val embedding = data.getJSONArray("speaker_embedding")
        val codec = data.getJSONObject("reference_codes")
        val codes = codec.getJSONArray("codes")
        val frames = codec.getInt("frames")
        val books = codec.getInt("codebooks")
        var squares = 0.0
        for (i in 0 until embedding.length()) {
            val v = embedding.getDouble(i)
            require(v.isFinite())
            squares += v * v
        }
        val hash = java.security.MessageDigest.getInstance("SHA-256")
        wav.inputStream().use { input ->
            val buffer = ByteArray(65536)
            while (true) {
                val n = input.read(buffer)
                if (n < 0) break
                hash.update(buffer, 0, n)
            }
        }
        return org.json.JSONObject()
            .put("reference_sha256", hash.digest().joinToString("") { "%02x".format(it.toInt() and 255) })
            .put("reference_bytes", wav.length())
            .put("prompt_cache_key", prompt.nameWithoutExtension)
            .put("embedding_dimension", embedding.length())
            .put("embedding_l2_norm", kotlin.math.sqrt(squares))
            .put("speaker_embedding", embedding)
            .put("reference_codes", codec)
            .put("codec_shape_valid", frames > 0 && books > 0 && frames.toLong() * books == codes.length().toLong())
            .put("reference_token_ids", data.optJSONArray("reference_token_ids"))
            .put("language_id", params.languageId)
            .put("temperature", params.temperature.toDouble())
            .put("top_p", params.topP.toDouble())
            .put("top_k", params.topK)
            .put("repetition_penalty", params.repetitionPenalty.toDouble())
            .put("seed", params.seed)
            .put("effective_max_audio_tokens", params.maxAudioTokens)
            .put("captured_at_ms", System.currentTimeMillis())
    }

    // Explicit diagnostic: fresh reference encoding, without generating speech or replacing cached prompts.
    fun exportReferenceEncoding(uri: Uri) {
        val request = _uiState.value
        if (request.busy || request.downloading || !request.modelReady) return
        startBusy(status = "Diagnosing reference encoding")
        viewModelScope.launch {
            val result = runCatching {
                withContext(Dispatchers.IO) {
                    val wav = File(request.iclWav ?: error("Import reference WAV first"))
                    require(wav.isFile && request.iclText.isNotBlank()) { "Reference WAV and transcript required" }
                    val params = samplingParams(request)
                    val loadStart = SystemClock.elapsedRealtime()
                    val native = ensureEngineLoaded(QwenModel.variantById(request.selectedModelId))
                    val loadMs = SystemClock.elapsedRealtime() - loadStart
                    val temp = File.createTempFile("reference-diagnostic-", ".json", getApplication<Application>().cacheDir)
                    try {
                        val start = SystemClock.elapsedRealtime()
                        require(native.extractIclPrompt(wav.absolutePath, request.iclText.trim(), temp.absolutePath)) {
                            native.getLastError() ?: "Reference encoding failed"
                        }
                        val elapsed = SystemClock.elapsedRealtime() - start
                        val report = captureIclAudit(temp, wav, params)
                            .removeDiagnosticCacheKey()
                            .put("schema", "voicestudio-reference-encoding-v1")
                            .put("engine_load_ms", loadMs)
                            .put("reference_extract_ms", elapsed)
                            .put("cache_used", false)
                        val resolver = getApplication<Application>().contentResolver
                        (resolver.openOutputStream(uri, "wt") ?: error("Cannot open report destination")).use {
                            it.write(report.toString(2).toByteArray(Charsets.UTF_8))
                        }
                    } finally { temp.delete() }
                }
            }
            stopBusyTicker()
            _uiState.update { it.copy(busy = false, loaded = engine != null,
                status = if (result.isSuccess) "Reference diagnostic exported" else "Reference diagnostic failed",
                error = result.exceptionOrNull()?.message) }
        }
    }

    private fun org.json.JSONObject.removeDiagnosticCacheKey(): org.json.JSONObject {
        remove("prompt_cache_key")
        return this
    }

    fun recoverInterruptedAudio() = runCodecRecovery(false)
    fun probeInterruptedCodecVulkan() = runCodecRecovery(true)

    fun probeInterruptedCodecCpu() = runCodecRecovery(true, true)

    fun benchmarkDecoderCpu() = runCodecRecovery(true, true, true)
    fun benchmarkDecoderCpuMatmul() = runCodecRecovery(true, false, true, false, "MUL_MAT")
    fun benchmarkDecoderCpuIm2col() = runCodecRecovery(true, false, true, false, "IM2COL")
    fun benchmarkDecoderCpuTranspose() = runCodecRecovery(true, false, true, false, "CONV_TRANSPOSE_1D")
    fun benchmarkDecoderVulkan() = runCodecRecovery(true, false, true)
    fun profileDecoderVulkan() = runCodecRecovery(true, false, true, true)
    fun benchmarkDecoderSkipCopy() = runCodecRecovery(true, false, true, false, "", true)
    fun benchmarkDecoderMarkWeights() = runCodecRecovery(true, false, true, markWeights = true)
    fun benchmarkDecoderGraphHandoff() = runCodecRecovery(true, false, true, deepProfile = true, markWeights = true, graphHandoff = true)
    fun benchmarkDecoderGraphHandoffDeep() = runCodecRecovery(true, false, true, deepProfile = true, markWeights = true, graphHandoff = true, deepAudit = true)
    fun benchmarkDecoderConcatPrefix() = runCodecRecovery(true, false, true, deepProfile = true, markWeights = true, chunkDec0 = true, prefixOnly = true, concatPad = true)
    fun benchmarkDecoderPrefix() = runCodecRecovery(true, false, true, deepProfile = true, markWeights = true, chunkDec0 = true, prefixOnly = true)
    fun benchmarkDecoderChunkedDec0() = runCodecRecovery(true, false, true, deepProfile = true, markWeights = true, chunkDec0 = true)
    fun benchmarkDecoderGpuStaged() = runCodecRecovery(true, false, true, deepProfile = true, markWeights = true)

    private fun decoderEnvironmentSnapshot(): String {
        val app = getApplication<Application>()
        val thermal = runCatching {
            if (android.os.Build.VERSION.SDK_INT >= 29)
                (app.getSystemService(android.content.Context.POWER_SERVICE) as android.os.PowerManager).currentThermalStatus
            else -1
        }.getOrDefault(-1)
        val battery = runCatching {
            app.registerReceiver(null, android.content.IntentFilter(android.content.Intent.ACTION_BATTERY_CHANGED))
                ?.getIntExtra(android.os.BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1
        }.getOrDefault(-1)
        val mem = runCatching {
            val info = android.app.ActivityManager.MemoryInfo()
            (app.getSystemService(android.content.Context.ACTIVITY_SERVICE) as android.app.ActivityManager).getMemoryInfo(info)
            info
        }.getOrNull()
        return "thermal=$thermal battery_temp_tenths_c=$battery available_ram_bytes=${mem?.availMem ?: -1L} low_memory=${mem?.lowMemory ?: "unknown"} process_cpu_ms=${android.os.Process.getElapsedCpuTime()} elapsed_ms=${SystemClock.elapsedRealtime()}"
    }

    private fun runCodecRecovery(probe: Boolean, cpuProbe: Boolean = false,
                                 benchmark: Boolean = false, deepProfile: Boolean = false, cpuOp: String = "", skipCopy: Boolean = false, markWeights: Boolean = false, chunkDec0: Boolean = false, prefixOnly: Boolean = false, concatPad: Boolean = false, graphHandoff: Boolean = false, deepAudit: Boolean = false) {
        if (_uiState.value.busy || _uiState.value.downloading) return
        if (nativeDeviceLost) {
            _uiState.update { it.copy(status = "Vulkan device lost; force stop and restart app", error = "Restart required before another decoder test") }
            return
        }
        val testName = if (graphHandoff) (if (deepAudit) "GPU Graph A to B deep audit" else "GPU Graph A to B fast audit") else if (concatPad) "GPU DEC0 CONCAT diagnostic" else if (prefixOnly) "GPU DEC0 prefix diagnostic" else if (chunkDec0) "GPU chunked DEC0" else if (markWeights && deepProfile) "GPU staged execution" else if (markWeights) "GPU weight placement" else if (cpuProbe) "CPU decoder" else if (probe) "Vulkan decoder" else "CPU recovery"
        _uiState.update { it.copy(decoderTestName = testName, decoderTestState = "RUNNING", decoderTestStage = "Validating", decoderTestElapsedMillis = 0, decoderTestMessage = "", decoderTestMetrics = "") }
        val testId = java.util.UUID.randomUUID().toString()
        val testDir = File(getApplication<Application>().filesDir, "decoder-tests")
        testDir.mkdirs()
        val stageFile = File(testDir, "$testId.stages")
        decoderTestPrefs.edit().putString("id", testId).putLong("started_at", System.currentTimeMillis()).commit()
        saveDecoderTestState()
        val audit = readIclAudit() ?: run {
            _uiState.update { it.copy(decoderTestState = "FAILED", decoderTestMessage = "No previous task audit found", status = "Recovery unavailable", error = "No previous task audit found") }
            saveDecoderTestState()
            return
        }
        if (!probe && audit.optString("application_status") == "saved") {
            _uiState.update { it.copy(decoderTestState = "FAILED", decoderTestMessage = "Audio already saved; use Vulkan probe for testing", status = "Audio already saved; use Vulkan probe for testing") }
            saveDecoderTestState()
            return
        }
        val path = audit.optString("codec_checkpoint_path")
        val checkpoint = File(path)
        val text = audit.optString("recovery_text")
        val variant = QwenModel.variantById(audit.optString("recovery_model_id"))
        if (!checkpoint.isFile || text.isBlank() || audit.optString("recovery_model_id") != variant.id ||
            checkpoint.name != "hybrid-${audit.optString("attempt_id")}.codec") {
            _uiState.update { it.copy(decoderTestState = "FAILED", decoderTestMessage = "No matching interrupted codec checkpoint", error = "No matching interrupted codec checkpoint") }
            saveDecoderTestState()
            return
        }
        stopAudio()
        releaseEngineSafely()
        _uiState.update { it.copy(busy = true, loaded = false, status = if (cpuProbe) "Testing CPU reference decoder" else if (probe) "Testing Vulkan decoder" else "Recovering audio on CPU", error = null) }
        viewModelScope.launch {
            val started = SystemClock.elapsedRealtime()
            val logStart = runCatching { stageFile.appendText("TEST_BEGIN id=$testId checkpoint=${checkpoint.name}\n") }
            if (logStart.isFailure) {
                _uiState.update { it.copy(busy = false, decoderTestState = "FAILED", decoderTestMessage = "Cannot create test log: ${logStart.exceptionOrNull()?.message}") }
                saveDecoderTestState()
                return@launch
            }
            val initialLength = stageFile.length()
            val ticker = launch {
                while (true) {
                    val stage = withContext(Dispatchers.IO) {
                        runCatching {
                            if (stageFile.length() > initialLength)
                                stageFile.readLines().lastOrNull()?.substringAfter(" ") ?: "Validating"
                            else "Validating"
                        }.getOrDefault("Validating")
                    }
                    val seconds = (SystemClock.elapsedRealtime() - started) / 1000
                    _uiState.update { it.copy(decoderTestStage = stage, decoderTestElapsedMillis = SystemClock.elapsedRealtime() - started, status = "${if (cpuProbe) "CPU reference probe" else if (probe) "Vulkan probe" else "CPU recovery"}: $stage ($seconds s)") }
                    if (seconds % 5L == 0L) saveDecoderTestState()
                    kotlinx.coroutines.delay(1000)
                }
            }
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val tokenizer = File(if (variant.id == "f16") File(modelRoot, "f16") else modelRoot, variant.tokenizerName)
                    require(modelSha256(tokenizer).joinToString("") { "%02x".format(it.toInt() and 255) } == audit.optString("recovery_tokenizer_sha256")) { "Tokenizer identity mismatch" }
                    require(java.security.MessageDigest.getInstance("SHA-256").digest(text.toByteArray(Charsets.UTF_8)).joinToString("") { "%02x".format(it.toInt() and 255) } == audit.optString("text_sha256")) { "Text identity mismatch" }
                    val native = QwenEngine()
                    try {
                        check(native.setBackendPreference(if (probe && !cpuProbe) QwenEngine.BACKEND_GPU else QwenEngine.BACKEND_CPU))
                        native.setCpuThreads(selectedCpuThreadCount())
                        try {
                        android.system.Os.setenv("VOICESTUDIO_DECODER_THREADS", _uiState.value.decoderThreads.toString(), true)
                        android.system.Os.setenv("VOICESTUDIO_DECODER_DEEP_AUDIT", if (deepAudit) "1" else "0", true)
                        android.system.Os.setenv("VOICESTUDIO_DECODER_PROFILE", if (deepProfile) "1" else "0", true)
                        android.system.Os.setenv("VOICESTUDIO_DECODER_CPU_OP", cpuOp, true)
                        android.system.Os.setenv("VOICESTUDIO_DECODER_SKIP_LATENT_COPY", if (skipCopy) "1" else "0", true)
                        android.system.Os.setenv("VOICESTUDIO_DECODER_UPSAMPLE_ONLY", if (graphHandoff) "1" else "0", true)
                        android.system.Os.setenv("VOICESTUDIO_DECODER_GRAPH_B_HANDOFF", if (graphHandoff) "1" else "0", true)
                        android.system.Os.setenv("VOICESTUDIO_DEC0_CONCAT_PAD", if (concatPad) "1" else "0", true)
                        android.system.Os.setenv("VOICESTUDIO_DECODER_PREFIX_ONLY", if (prefixOnly) "1" else "0", true)
                        android.system.Os.setenv("VOICESTUDIO_DEC0_CHUNK", if (chunkDec0) "128" else "0", true)
                        android.system.Os.setenv("VOICESTUDIO_DECODER_MARK_WEIGHTS", if (markWeights) "1" else "0", true)
                        stageFile.appendText("\nA222_DECODER_POLICY mark_weights=$markWeights\n")
                        stageFile.appendText("A253_VULKAN_POLICY active=${VulkanPolicyApplication.activeMode}\n")
                        val vkFlags = listOf("GGML_VK_DISABLE_COOPMAT", "GGML_VK_DISABLE_COOPMAT2", "GGML_VK_DISABLE_ASYNC")
                        val actualFlags = vkFlags.filter { android.system.Os.getenv(it) != null }.toSet()
                        val expectedFlags = when (VulkanPolicyApplication.activeMode) {
                            "compatible" -> vkFlags.take(2).toSet()
                            "synchronous" -> setOf(vkFlags[2])
                            else -> emptySet()
                        }
                        stageFile.appendText("A253_VULKAN_ENV present=${actualFlags.sorted().joinToString(",")} expected=${expectedFlags.sorted().joinToString(",")} match=${actualFlags == expectedFlags}\n")
                        check(actualFlags == expectedFlags) { "Vulkan startup environment mismatch; restart required" }
                        stageFile.appendText("\nA221_DECODER_POLICY requested=${cpuOp.ifEmpty { "AUTO" }}\n")
                        android.system.Os.setenv("VOICESTUDIO_DECODER_TRACE", stageFile.absolutePath, true)
                            if (probe) {
                                stageFile.appendText("\nPROBE_BACKEND ${if (cpuProbe) "CPU" else "VULKAN"}\n")
                                if (!benchmark) android.system.Os.setenv("VOICESTUDIO_DECODER_NUMERIC_PROBE", "1", true)
                                else android.system.Os.unsetenv("VOICESTUDIO_DECODER_NUMERIC_PROBE")
                            }
                            if (benchmark) stageFile.appendText("\nA221_ENV_BEGIN ${decoderEnvironmentSnapshot()}\n")
                            val decodeStart = SystemClock.elapsedRealtime()
                            val recovered = native.recoverCodec(path, tokenizer.absolutePath)
                            if (graphHandoff) {
                                val lines = stageFile.readLines()
                                val required = listOf("A287_GRAPH_A_LIVE_OUTPUT", "A287_INDEPENDENT_SCHEDULER", "A287_DIRECT_GPU_BINDING", "A274_GRAPH_B_COMPUTE_COMPLETE", "A275_GRAPH_B_FEATURE_GATE status=PASS", "A274_GRAPH_B_HANDOFF_COMPLETE", "A2814_C_GPU_BINDING_OK", "A2814_C_FEATURE_GATE_PASS", "A2815_D_GPU_BINDING_OK", "A2815_D_FEATURE_GATE_PASS", "A2816_E_GPU_BINDING_OK", "A2816_E_FEATURE_GATE_PASS", "A2817_F_GPU_BINDING_OK", "A2817_F_FEATURE_GATE_PASS", "A2818_G_GPU_BINDING_OK", "A2818_G_AUDIO_GATE_PASS", "A2818_GPU_AUDIO_COMPLETE")
                                val placed = lines.any { it.startsWith("A275_GRAPH_B_PLACEMENT ") && Regex("""\bgpu_compute=([1-9][0-9]*)\b""").containsMatchIn(it) && Regex("""\bcpu_compute=0\b""").containsMatchIn(it) && Regex("""\bother_compute=0\b""").containsMatchIn(it) }
                                val lost = lines.any { it.contains("DeviceLost", true) || it.contains("VK_ERROR_DEVICE_LOST", true) }
                                check(recovered != null && recovered.isNotEmpty() && recovered.all { it.isFinite() }) { "GPU waveform missing or invalid" }
                                check(!lost && placed && required.all { marker -> lines.any { it.contains(marker) } }) {
                                    val exception = lines.lastOrNull { it.startsWith("A223_JNI_RECOVERY EXCEPTION ") || it.startsWith("A223_GRAPH_EXCEPTION ") }
                                    val completedBoundary = lines.lastOrNull { it.startsWith("A223_BOUNDARY_END ") }
                                    val startedBoundary = lines.lastOrNull { it.startsWith("A223_BOUNDARY_BEGIN ") }
                                    val missing = required.filterNot { marker -> lines.any { it.contains(marker) } }
                                    listOfNotNull(
                                        "Graph A/B/C/D/E/F/G handoff FAILED",
                                        exception?.take(180),
                                        startedBoundary?.take(100),
                                        completedBoundary?.take(100),
                                        if (missing.isNotEmpty()) "missing=" + missing.first() else null
                                    ).joinToString("; ").take(420)
                                }
                                stageFile.appendText("\nA2818_HANDOFF_RESULT status=PASS audio=present samples=${recovered!!.size}\n")
                                return@runCatching recovered!!
                            }
                            if (prefixOnly) {
                                val lines = stageFile.readLines()
                                val completed = lines.any { it.contains("A254_PREFIX_COMPUTE_COMPLETE") }
                                val chunkApplied = lines.any { it.startsWith("A224_DEC0_CHUNK applied=1 ") }
                                val lost = lines.any { it.contains("DeviceLost", true) || it.contains("VK_ERROR_DEVICE_LOST", true) }
                                val concatVerified = !concatPad || (lines.any { it.startsWith("A264_CONCAT_GATE status=PASS shape_valid=1 mismatches=0") } && lines.any { it.contains("A263_ZERO_VERIFIED_BYTES") } && lines.any { it.contains("A263_CONCAT_PRIMARY_ASSIGNED") })
                                if (completed && chunkApplied && concatVerified && !lost && recovered == null) {
                                    stageFile.appendText("\nA254_PREFIX_RESULT status=PASS audio=none\n")
                                    return@runCatching FloatArray(0)
                                }
                                check(recovered == null) { "Prefix diagnostic unexpectedly returned audio" }
                            }
                            val audio = recovered ?: run {
                                val detail = runCatching {
                                    val lines = stageFile.readLines()
                                    lines.lastOrNull { it.startsWith("A223_JNI_RECOVERY EXCEPTION ") || it.startsWith("A223_GRAPH_EXCEPTION ") }
                                        ?: lines.lastOrNull { it.contains("GRAPH_COMPUTE_FAILED") }
                                        ?: lines.lastOrNull { it.startsWith("GGML_LOG ") && it.contains("error", ignoreCase = true) }
                                }.getOrNull()
                                error(detail?.take(240) ?: "Codec decode failed; see stage log")
                            }
                            stageFile.appendText("\nTEST_AUDIO_RETURNED samples=${audio.size}\n")
                            require(audio.isNotEmpty() && audio.all { it.isFinite() }) { "Decoder returned empty or non-finite samples" }
                            if (!probe) {
                                val maxSeconds = maxOf(30L, text.codePointCount(0, text.length).toLong() + 15L)
                                require(audio.size.toLong() <= maxSeconds * 24000L) { "Recovered audio exceeds duration safety limit" }
                                require(audio.maxOf { kotlin.math.abs(it) } <= 1.001f &&
                                    audio.any { kotlin.math.abs(it) > 1e-6f }) { "Recovered waveform out of range or silent" }
                            }
                            if (chunkDec0) {
                                check(stageFile.useLines { lines -> lines.any { it.startsWith("A224_DEC0_CHUNK applied=1 ") } }) { "DEC0 chunk policy was not applied" }
                            }
                            if (markWeights) {
                                val peak = audio.maxOf { kotlin.math.abs(it) }
                                val rms = kotlin.math.sqrt(audio.sumOf { it.toDouble() * it.toDouble() } / audio.size)
                                stageFile.appendText("\nA222_WAVE_STATS samples=${audio.size} peak=$peak rms=$rms\n")
                                require(peak <= 1.001f && rms > 1e-6) { "Experimental decoder output out of range or silent" }
                            }
                            if (benchmark) {
                                val elapsed = SystemClock.elapsedRealtime() - decodeStart
                                stageFile.appendText("\nA221_ENV_END ${decoderEnvironmentSnapshot()}\n")
                                stageFile.appendText("\nA221_DECODER_BENCHMARK backend=${if (cpuProbe) "CPU" else "VULKAN"} threads=${_uiState.value.decoderThreads} deep=$deepProfile wall_ms=$elapsed samples=${audio.size}\n")
                            }
                            if (probe) {
                                val tag = if (cpuProbe) "cpu" else "vulkan"
                                val policy = if (benchmark) "bench-$tag-t${_uiState.value.decoderThreads}-${cpuOp.ifEmpty { "AUTO" }}-deep$deepProfile${if (skipCopy) "-skipcopy" else ""}${if (markWeights) "-markweights" else ""}${if (chunkDec0) "-dec0chunk128" else ""}" else tag
                                val modeSuffix = if (VulkanPolicyApplication.activeMode == "standard") "" else "-vk-${VulkanPolicyApplication.activeMode}"
                                val output = File(path + ".$policy$modeSuffix.f32")
                                val tmp = File(output.absolutePath + ".tmp")
                                val bytes = java.nio.ByteBuffer.allocate(audio.size * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                                bytes.asFloatBuffer().put(audio)
                                tmp.writeBytes(bytes.array())
                                check(tmp.renameTo(output)) { "Cannot save probe samples" }
                                val other = File(path + if (benchmark) ".bench-vulkan-t${_uiState.value.decoderThreads}-AUTO-deepfalse.f32" else if (cpuProbe) ".vulkan.f32" else ".cpu.f32")
                                if (other != output && other.isFile && other.length() == output.length()) {
                                    val ref = java.nio.ByteBuffer.wrap(other.readBytes()).order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                                    var aa = 0.0
                                    var bb = 0.0
                                    var ab = 0.0
                                    var dd = 0.0
                                    var peak = 0.0
                                    for (x in audio) {
                                        val y = ref.get().toDouble()
                                        val z = x.toDouble()
                                        aa += z*z; bb += y*y; ab += z*y
                                        val d = z-y
                                        dd += d*d
                                        peak = maxOf(peak, kotlin.math.abs(d))
                                    }
                                    val cosine = if (aa > 0 && bb > 0) ab / kotlin.math.sqrt(aa*bb) else 0.0
                                    val rmse = kotlin.math.sqrt(dd/audio.size)
                                    stageFile.appendText("\nPROBE_COMPARE candidate=$policy reference=${other.name} samples=${audio.size} cosine=$cosine rmse=$rmse max_abs=$peak\n")
                                    if (markWeights) {
                                        val relativeRmse = if (bb > 0) kotlin.math.sqrt(dd / bb) else Double.POSITIVE_INFINITY
                                        val passed = cosine.isFinite() && relativeRmse.isFinite() && cosine >= 0.995 && relativeRmse <= 0.10 && peak <= 0.10
                                        stageFile.appendText("\nA222_WAVE_GATE status=${if (passed) "PASS" else "FAIL"} relative_rmse=$relativeRmse cosine=$cosine max_abs=$peak\n")
                                        check(passed) { "Experimental waveform differs from baseline; samples retained for diagnosis" }
                                    }
                                } else if (benchmark && other != output) {
                                    stageFile.appendText("\nA221_COMPARE_UNAVAILABLE candidate=$policy reference=${other.name} reason=missing_or_length_mismatch\n")
                                    if (markWeights) {
                                        stageFile.appendText("\nA222_WAVE_GATE status=UNVERIFIED reason=missing_or_length_mismatch\n")
                                        error("Experimental waveform unverified: matching baseline required")
                                    }
                                }
                            }
                            audio
                        } finally {
                            android.system.Os.unsetenv("VOICESTUDIO_DECODER_NUMERIC_PROBE")
                            android.system.Os.unsetenv("VOICESTUDIO_DECODER_DEEP_AUDIT")
                            android.system.Os.unsetenv("VOICESTUDIO_DECODER_PROFILE")
                            android.system.Os.unsetenv("VOICESTUDIO_DECODER_CPU_OP")
                            android.system.Os.unsetenv("VOICESTUDIO_DECODER_SKIP_LATENT_COPY")
                            android.system.Os.unsetenv("VOICESTUDIO_DECODER_UPSAMPLE_ONLY")
                            android.system.Os.unsetenv("VOICESTUDIO_DECODER_GRAPH_B_HANDOFF")
                            android.system.Os.unsetenv("VOICESTUDIO_DEC0_CONCAT_PAD")
                        android.system.Os.unsetenv("VOICESTUDIO_DECODER_PREFIX_ONLY")
                            android.system.Os.unsetenv("VOICESTUDIO_DEC0_CHUNK")
                            android.system.Os.unsetenv("VOICESTUDIO_DECODER_MARK_WEIGHTS")
                            android.system.Os.unsetenv("VOICESTUDIO_DECODER_THREADS")
                            android.system.Os.unsetenv("VOICESTUDIO_DECODER_TRACE")
                        }
                    } catch (e: Throwable) {
                        val lost = e.message.orEmpty().contains("DeviceLost", true) ||
                            e.message.orEmpty().contains("VK_ERROR_DEVICE_LOST", true) ||
                            runCatching { stageFile.useLines { lines -> lines.any {
                                it.contains("DeviceLost", true) || it.contains("VK_ERROR_DEVICE_LOST", true)
                            } } }.getOrDefault(false)
                        if (lost) {
                            nativeDeviceLost = true
                            runCatching { stageFile.appendText("\nA224_DEVICE_LOST restart_required=1\n") }
                        }
                        throw e
                    } finally {
                        if (!nativeDeviceLost) native.close()
                    }
                }
            }
            ticker.cancel()
            val metrics = withContext(Dispatchers.IO) {
                runCatching { stageFile.readLines().filter { line -> listOf("A221_DECODER_GRAPH", "A221_DECODER_BENCHMARK", "A222_WAVE_STATS", "A222_WAVE_GATE").any { line.startsWith(it + " ") } }.joinToString("\n") }.getOrDefault("")
            }
            _uiState.update { it.copy(decoderTestMetrics = metrics) }
            runCatching { stageFile.appendText("\nTEST_NATIVE_RESULT success=${result.isSuccess} elapsed_ms=${SystemClock.elapsedRealtime() - started} error=${result.exceptionOrNull()?.message ?: ""}\n") }
            result.fold(onSuccess = { audio ->
                if (prefixOnly) {
                    _uiState.update { it.copy(busy = false, decoderTestState = "SUCCESS", decoderTestStage = "DEC0 completed", decoderTestElapsedMillis = SystemClock.elapsedRealtime() - started, decoderTestMessage = if (concatPad) "DEC0 CONCAT numerical gate PASS; no audio generated" else "DEC0 diagnostic PASS; no audio or waveform validation", status = "GPU prefix diagnostic completed") }
                    saveDecoderTestState()
                    return@fold
                }
                if (probe && !graphHandoff) {
                    _uiState.update { it.copy(busy = false, decoderTestState = "SUCCESS", decoderTestStage = "Completed", decoderTestElapsedMillis = SystemClock.elapsedRealtime() - started, decoderTestMessage = "${audio.size} samples; ${if (markWeights) "waveform gate PASS" else "checkpoint retained"}", status = "${if (cpuProbe) "CPU reference" else "Vulkan"} probe succeeded: ${audio.size} samples; checkpoint retained") }
                    saveDecoderTestState()
                    return@fold
                }
                lastIclAudit = audit
                generatedAudio = audio
                val elapsed = SystemClock.elapsedRealtime() - started
                _uiState.update { it.copy(status = "Recovered speech ready; saving history", sampleRate = 24000, sampleCount = audio.size, synthesisMillis = elapsed) }
                audit.put("recovery_backend", if (graphHandoff) "GPU" else "CPU")
                audit.put("recovery_samples", audio.size)
                updateIclFinal(audit, "recovery_save_pending")
                persistGeneratedAudio(text, audio, 24000, if (graphHandoff) "GPU Graph A-G" else "Recovered Full ICL", null, elapsed, audit).join()
                if (audit.optString("application_status") != "saved") {
                    _uiState.update { it.copy(busy = false, decoderTestState = "FAILED", decoderTestMessage = "Recovered audio could not be saved; checkpoint retained") }
                    saveDecoderTestState()
                    return@fold
                }
                _uiState.update { it.copy(busy = false, decoderTestState = "SUCCESS", decoderTestStage = "Completed", decoderTestElapsedMillis = SystemClock.elapsedRealtime() - started, decoderTestMessage = "Recovered ${audio.size} samples") }
                saveDecoderTestState()
                playAudio()
            }, onFailure = { e ->
                _uiState.update { it.copy(busy = false, decoderTestState = if (e is kotlinx.coroutines.CancellationException) "INTERRUPTED" else "FAILED", decoderTestElapsedMillis = SystemClock.elapsedRealtime() - started, decoderTestMessage = e.message ?: e.javaClass.simpleName, loaded = if (nativeDeviceLost) false else it.loaded, activeBackendName = if (nativeDeviceLost) null else it.activeBackendName, status = if (nativeDeviceLost) "Vulkan device lost; force stop and restart app" else "Recovery failed", error = e.message) }
                saveDecoderTestState()
            })
        }
    }

    fun backupSession(uri: Uri) = transferSession(uri, false)
    fun restoreSessionBackup(uri: Uri) = transferSession(uri, true)

    private fun transferSession(uri: Uri, restore: Boolean) {
        if (_uiState.value.busy || _uiState.value.downloading) return
        val snapshot = _uiState.value
        saveSession(snapshot)
        _uiState.update { it.copy(busy = true, error = null) }
        viewModelScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val resolver = getApplication<Application>().contentResolver
                    if (!restore) {
                        val json = org.json.JSONObject()
                        sessionPrefs.all.forEach { (key, value) -> json.put(key, value) }
                        json.remove("iclWav")
                        json.remove("selectedVoiceId")
                        java.util.zip.ZipOutputStream(resolver.openOutputStream(uri, "wt") ?: error("Cannot open backup")).use { zip ->
                            zip.putNextEntry(java.util.zip.ZipEntry("session.json"))
                            zip.write(json.toString().toByteArray(Charsets.UTF_8))
                            zip.closeEntry()
                            snapshot.iclWav?.let { path ->
                                zip.putNextEntry(java.util.zip.ZipEntry("reference.wav"))
                                File(path).inputStream().use { it.copyTo(zip) }
                                zip.closeEntry()
                            }
                        }
                        null
                    } else {
                        var json: org.json.JSONObject? = null
                        var wav: File? = null
                        try {
                            java.util.zip.ZipInputStream(resolver.openInputStream(uri) ?: error("Cannot open backup")).use { zip ->
                                while (true) {
                                    val entry = zip.nextEntry ?: break
                                    when (entry.name) {
                                        "session.json" -> {
                                            require(json == null)
                                            val bytes = zip.readNBytes(2 * 1024 * 1024 + 1)
                                            require(bytes.size <= 2 * 1024 * 1024)
                                            json = org.json.JSONObject(bytes.toString(Charsets.UTF_8))
                                        }
                                        "reference.wav" -> {
                                            require(wav == null)
                                            val dir = File(getApplication<Application>().filesDir, "a1-reference").apply { mkdirs() }
                                            val file = File.createTempFile("restored-", ".wav", dir)
                                            wav = file
                                            file.outputStream().use { out ->
                                                val buf = ByteArray(65536)
                                                var total = 0L
                                                while (true) {
                                                    val n = zip.read(buf)
                                                    if (n < 0) break
                                                    total += n
                                                    require(total <= 64L * 1024 * 1024)
                                                    out.write(buf, 0, n)
                                                }
                                            }
                                            val h = file.inputStream().use { it.readNBytes(12) }
                                            require(file.length() >= 44 && String(h, 0, 4, Charsets.US_ASCII) == "RIFF" && String(h, 8, 4, Charsets.US_ASCII) == "WAVE")
                                        }
                                        else -> error("Unknown session backup entry")
                                    }
                                    zip.closeEntry()
                                }
                            }
                            val data = json ?: error("Missing session settings")
                            val edit = sessionPrefs.edit().clear()
                            val keys = setOf("iclText","samplingProfile","temperatureText","topKText","topPText","repetitionText","seedText","audioTokensText","text","selectedModelId","selectedBackendId")
                            keys.forEach { key -> if (data.has(key)) edit.putString(key, data.getString(key)) }
                            listOf("selectedCpuThreads","selectedLanguageId").forEach { key -> if (data.has(key)) edit.putInt(key, data.getInt(key)) }
                            if (data.has("useIcl")) edit.putBoolean("useIcl", data.getBoolean("useIcl"))
                            edit.putString("iclWav", wav?.absolutePath)
                            check(edit.commit()) { "Cannot save restored settings" }
                            restoreSession(QwenTtsUiState())
                        } catch (e: Throwable) {
                            wav?.delete()
                            throw e
                        }
                    }
                }
            }
            result.onSuccess { restored ->
                if (restored != null) {
                    stopAudio()
                    releaseEngineSafely()
                    _uiState.value = restored
                    refreshModelState()
                }
            }
            _uiState.update { it.copy(busy = false, status = if (result.isSuccess) "Session backup operation complete" else "Session backup failed", error = result.exceptionOrNull()?.message) }
        }
    }

    fun backupModel(uri: Uri) = transferModelArchive(uri, false)
    fun restoreModel(uri: Uri) = transferModelArchive(uri, true)

    private fun transferModelArchive(uri: Uri, restore: Boolean) {
        if (_uiState.value.busy || _uiState.value.downloading) return
        val variant = selectedVariant()
        _uiState.update { it.copy(busy = true, status = if (restore) "Restoring models" else "Backing up models", error = null) }
        viewModelScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val resolver = getApplication<Application>().contentResolver
                    if (!restore) {
                        val manifest = org.json.JSONObject()
                        variant.files.forEach { spec ->
                            val file = File(modelDir, spec.name)
                            require(file.length() == spec.sizeBytes)
                            manifest.put(spec.name, auditGguf(file).getString("sha256"))
                        }
                        java.util.zip.ZipOutputStream(resolver.openOutputStream(uri, "wt") ?: error("Cannot open backup")).use { zip ->
                            zip.setLevel(0)
                            zip.putNextEntry(java.util.zip.ZipEntry("manifest.json"))
                            zip.write(manifest.toString().toByteArray(Charsets.UTF_8))
                            zip.closeEntry()
                            variant.files.forEach { spec ->
                                zip.putNextEntry(java.util.zip.ZipEntry(spec.name))
                                File(modelDir, spec.name).inputStream().use { it.copyTo(zip, 1024 * 1024) }
                                zip.closeEntry()
                            }
                        }
                    } else {
                        modelDir.mkdirs()
                        val stage = java.nio.file.Files.createTempDirectory(modelDir.toPath(), "restore-").toFile()
                        try {
                            val specs = variant.files.associateBy { it.name }
                            val seen = mutableSetOf<String>()
                            var manifest: org.json.JSONObject? = null
                            java.util.zip.ZipInputStream(resolver.openInputStream(uri) ?: error("Cannot open backup")).use { zip ->
                                while (true) {
                                    val entry = zip.nextEntry ?: break
                                    require(!entry.isDirectory && seen.add(entry.name))
                                    if (entry.name == "manifest.json") {
                                        val bytes = ByteArray(16385)
                                        var n = 0
                                        while (n < bytes.size) {
                                            val read = zip.read(bytes, n, bytes.size - n)
                                            if (read < 0) break
                                            n += read
                                        }
                                        require(n <= 16384)
                                        manifest = org.json.JSONObject(String(bytes, 0, n, Charsets.UTF_8))
                                    } else {
                                        val spec = specs[entry.name] ?: error("Unexpected archive entry")
                                        File(stage, spec.name).outputStream().use { output ->
                                            val buffer = ByteArray(1024 * 1024)
                                            var total = 0L
                                            while (true) {
                                                val n = zip.read(buffer)
                                                if (n < 0) break
                                                total += n
                                                require(total <= spec.sizeBytes)
                                                output.write(buffer, 0, n)
                                            }
                                            require(total == spec.sizeBytes)
                                        }
                                    }
                                    zip.closeEntry()
                                }
                            }
                            val hashes = manifest ?: error("Missing backup manifest")
                            variant.files.forEach { spec ->
                                val file = File(stage, spec.name)
                                require(file.isFile && file.length() == spec.sizeBytes)
                                val expected = QwenModel.fp16Hashes[spec.name] ?: hashes.getString(spec.name)
                                require(auditGguf(file).getString("sha256") == expected) { "Model checksum mismatch" }
                            }
                            // Restore missing models only; never overwrite an existing complete model.
                            variant.files.forEach { spec ->
                                val target = File(modelDir, spec.name)
                                if (target.exists()) {
                                    require(target.isFile && target.length() == spec.sizeBytes &&
                                        auditGguf(target).getString("sha256") == (QwenModel.fp16Hashes[spec.name] ?: hashes.getString(spec.name))) {
                                        "Existing model differs; restore refused to protect it"
                                    }
                                }
                            }
                            releaseEngineSafely()
                            _uiState.update { it.copy(loaded = false) }
                            variant.files.forEach { spec ->
                                val target = File(modelDir, spec.name)
                                if (!target.exists()) require(File(stage, spec.name).renameTo(target))
                            }
                        } finally {
                            stage.deleteRecursively()
                        }
                    }
                }
            }
            _uiState.update { it.copy(busy = false, modelReady = isModelReady(variant),
                status = if (result.isSuccess) "Model archive operation complete" else "Model archive operation failed",
                error = result.exceptionOrNull()?.message) }
        }
    }

    fun exportModelAudit(uri: Uri) {
        if (_uiState.value.busy || _uiState.value.downloading) return
        val variant = selectedVariant()
        _uiState.update { it.copy(busy = true, status = "Auditing GGUF models", error = null) }
        viewModelScope.launch {
            val result = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
                runCatching {
                    val models = org.json.JSONArray()
                    variant.files.forEach { models.put(auditGguf(File(modelDir, it.name))) }
                    val report = org.json.JSONObject().put("schema", "voicestudio-model-audit-v2").put("models", models)
                    report.put("apk_build_commit", BuildConfig.VS_BUILD_COMMIT)
                    report.put("apk_version_name", BuildConfig.VERSION_NAME)
                    report.put("last_icl_attempt", readIclAudit() ?: org.json.JSONObject.NULL)
                    val testId = decoderTestPrefs.getString("id", "") ?: ""
                    if (testId.isNotBlank()) {
                        val test = org.json.JSONObject()
                        decoderTestPrefs.all.forEach { (key, value) -> test.put(key, value) }
                        val trace = File(getApplication<Application>().filesDir, "decoder-tests/$testId.stages")
                        test.put("trace", if (trace.isFile) trace.readText() else "")
                        report.put("latest_decoder_test", test)
                    }
                    report.put("predictor_fusions_requested_current", org.json.JSONArray(_uiState.value.predictorFusions.toList()))
                    readIclAudit()?.optString("codec_checkpoint_path")?.takeIf { it.isNotBlank() }?.let { path ->
                        report.put("codec_checkpoint_bytes", File(path).length())
                        report.put("codec_checkpoint_stages", runCatching { File(path + ".stages").readText() }.getOrDefault(""))
                    }
                    readIclAudit()?.optString("native_trace_path")?.takeIf { it.isNotBlank() }?.let { path ->
                        report.put("native_transformer_stages", runCatching { File(path).readText() }.getOrDefault(""))
                    }
                    for (tag in listOf("cpu", "vulkan")) {
                        val probe = File(getApplication<Application>().filesDir, "a2-probes/$tag.stages")
                        if (probe.isFile) report.put("talker_probe_$tag", probe.readText())
                    }
                    report.put("inference_journal", runCatching { inferenceJournal.readText() }.getOrDefault(""))
                    if (android.os.Build.VERSION.SDK_INT >= 30) {
                        runCatching {
                            val am = getApplication<Application>().getSystemService(android.app.ActivityManager::class.java)
                            val exits = org.json.JSONArray()
                            am.getHistoricalProcessExitReasons(null, 0, 5).forEach { exit ->
                                exits.put(org.json.JSONObject().put("timestamp", exit.timestamp)
                                    .put("reason", exit.reason).put("status", exit.status)
                                    .put("description", exit.description).put("pss_kb", exit.pss).put("rss_kb", exit.rss)
                                    .put("native_trace_base64", if (exit.reason == android.app.ApplicationExitInfo.REASON_CRASH_NATIVE) {
                                        runCatching { exit.traceInputStream?.use { input ->
                                            val bytes = ByteArray(262144)
                                            var used = 0
                                            while (used < bytes.size) {
                                                val n = input.read(bytes, used, bytes.size - used)
                                                if (n <= 0) break
                                                used += n
                                            }
                                            android.util.Base64.encodeToString(bytes, 0, used, android.util.Base64.NO_WRAP)
                                        } }.getOrNull() ?: ""
                                    } else ""))
                            }
                            report.put("process_exit_history", exits)
                        }
                    }
                    val resolver = getApplication<Application>().contentResolver
                    (resolver.openOutputStream(uri, "wt") ?: error("Cannot open report destination")).use {
                        it.write(report.toString(2).toByteArray(Charsets.UTF_8))
                    }
                }
            }
            _uiState.update { it.copy(busy = false, status = if (result.isSuccess) "Model audit exported" else "Model audit failed", error = result.exceptionOrNull()?.message) }
        }
    }

    private fun iclPrompt(native: QwenEngine, state: QwenTtsUiState, variant: ModelVariant, metrics: org.json.JSONObject): File {
        val keyStart = SystemClock.elapsedRealtime()
        val wav = File(state.iclWav ?: error("Import reference WAV first"))
        require(wav.isFile && state.iclText.isNotBlank()) { "ICL requires reference WAV and matching transcript" }
        val digest = java.security.MessageDigest.getInstance("SHA-256")
        wav.inputStream().use { input ->
            val buffer = ByteArray(65536)
            while (true) { val count = input.read(buffer); if (count < 0) break; digest.update(buffer, 0, count) }
        }
        digest.update(0.toByte())
        digest.update(state.iclText.trim().toByteArray(Charsets.UTF_8))
        digest.update(0.toByte())
        digest.update("4562731:icl-cache-v5-restored-speaker".toByteArray(Charsets.UTF_8))
        for (model in variant.files) {
            val file = File(modelDir, model.name)
            require(file.isFile) { "Missing model: ${model.name}" }
            digest.update(0.toByte())
            digest.update(model.name.toByteArray(Charsets.UTF_8))
            digest.update(0.toByte())
            digest.update(modelSha256(file))
        }
        val key = digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
        val dir = File(getApplication<Application>().filesDir, "a1-prompts").apply { mkdirs() }
        val prompt = File(dir, "$key.json")
        metrics.put("cache_key_ms", SystemClock.elapsedRealtime() - keyStart)
        val hit = prompt.isFile && prompt.length() > 0
        metrics.put("cache_hit", hit)
        if (hit) return prompt
        val temp = File(dir, "$key.tmp.json")
        try {
            val extractStart = SystemClock.elapsedRealtime()
            if (!native.extractIclPrompt(wav.absolutePath, state.iclText.trim(), temp.absolutePath))
                error(native.getLastError() ?: "ICL extraction failed")
            metrics.put("reference_extract_ms", SystemClock.elapsedRealtime() - extractStart)
            require(temp.isFile && temp.length() > 0 && temp.renameTo(prompt)) { "Could not save ICL prompt" }
            return prompt
        } finally { temp.delete() }
    }

    fun updateText(value: String) {
        _uiState.update { it.copy(text = value) }
    }

    fun selectBackend(id: String) {
        if (_uiState.value.busy || _uiState.value.downloading || _uiState.value.selectedBackendId == id) return
        val option = backendOptions.firstOrNull { it.id == id } ?: return
        stopAudio()
        releaseEngineSafely()
        _uiState.update { it.copy(selectedBackendId = option.id, loaded = false,
            activeBackendName = null, error = null, status = "Selected ${option.label}; load model") }
    }

    fun togglePredictorFusion(key: String) {
        val state = _uiState.value
        if (state.busy || state.downloading || key !in setOf("QKV", "FFN", "SOFTMAX", "CPU_QKV", "CPU_FFN", "GRAPH_REUSE", "CPU_VIEW_ELISION", "NUMERIC_AUDIT")) return
        stopAudio()
        releaseEngineSafely()
        val next = if (key in state.predictorFusions) state.predictorFusions - key else state.predictorFusions + key
        _uiState.update { it.copy(predictorFusions = next, loaded = false,
            activeBackendName = null, error = null, status = "Predictor options changed; load model") }
    }

    fun restoreValidatedPredictorProfile() {
        val state = _uiState.value
        if (state.busy || state.downloading) return
        stopAudio()
        releaseEngineSafely()
        _uiState.update { it.copy(predictorFusions = validatedPredictorFusions,
            predictorThreads = validatedPredictorThreads, generationThreads = 0, decoderThreads = 0,
            loaded = false, activeBackendName = null, error = null,
            status = "Validated Predictor profile restored; load model") }
    }

    fun updatePredictorThreads(value: Int) {
        if (_uiState.value.busy || _uiState.value.downloading || value !in 0..8) return
        _uiState.update { it.copy(predictorThreads = value) }
    }

    fun updatePhaseThreads(generation: Int, decoder: Int) {
        if (_uiState.value.busy || _uiState.value.downloading) return
        if (generation !in 0..8 || decoder !in 0..8) return
        _uiState.update { it.copy(generationThreads = generation, decoderThreads = decoder) }
    }

    fun updateCpuThreads(value: Int) {
        if (_uiState.value.busy) return
        _uiState.update { it.copy(selectedCpuThreads = value, cpuThreads = value) }
        if (!nativeDeviceLost) engine?.setCpuThreads(value)
    }

    fun updateLanguage(languageId: Int) {
        if (_uiState.value.busy) return
        _uiState.update { it.copy(selectedLanguageId = languageId) }
    }

    fun selectVoice(voiceId: String?) {
        _uiState.update { it.copy(selectedVoiceId = voiceId) }
    }

    fun clearSnackbarMessage() {
        _uiState.update { it.copy(snackbarMessage = null) }
    }

    fun selectModel(modelId: String) {
        if (_uiState.value.busy || _uiState.value.selectedModelId == modelId) return
        val variant = QwenModel.variantById(modelId)
        stopAudio()
        releaseEngineSafely()
        generatedAudio = null
        val ready = isModelReady(variant)
        _uiState.update {
            it.copy(
                selectedModelId = variant.id,
                activeBackendName = null,
                modelReady = ready,
                loaded = false,
                status = if (ready) "Model ready" else "Model not downloaded",
                error = null,
                downloadProgress = 0f,
                downloadBytes = 0L,
                downloadTotalBytes = variant.totalBytes,
                sampleRate = 0,
                sampleCount = 0,
                synthesisMillis = 0,
                synthesisFrames = 0,
                tokenizeMillis = 0,
                encodeMillis = 0,
                generateMillis = 0,
                decodeMillis = 0,
                decodeFrames = 0,
                decodeSamples = 0,
                decodeGraphComputeMillis = 0,
                savedFileName = null,
                estimatedSynthesisMillis = null,
                estimateSampleCount = 0,
                supportsCloning = null,
                speakerEmbeddingDim = 0,
            )
        }
    }

    fun downloadModel() {
        if (_uiState.value.downloading || _uiState.value.busy) return
        viewModelScope.launch {
            val variant = selectedVariant()
            startBusy(status = "Preparing model download", downloading = true)
            _uiState.update {
                it.copy(downloadProgress = 0f, downloadBytes = 0L, downloadTotalBytes = variant.totalBytes)
            }

            val result = runCatching {
                withContext(Dispatchers.IO) {
                    modelDir.mkdirs()
                    downloadFiles(variant)
                }
            }

            result.fold(
                onSuccess = {
                    stopBusyTicker()
                    refreshModelState("Model ready")
                },
                onFailure = { throwable ->
                    stopBusyTicker()
                    _uiState.update {
                        it.copy(
                            busy = false,
                            downloading = false,
                            status = "Download failed",
                            error = throwable.message ?: "Download failed",
                        )
                    }
                },
            )
        }
    }

    fun loadModel() {
        if (!_uiState.value.modelReady || _uiState.value.loaded || _uiState.value.busy) return
        viewModelScope.launch {
            startBusy(status = "Loading native model")
            val result = runCatching {
                withContext(Dispatchers.IO) {
                    val native = ensureEngineLoaded(selectedVariant())
                    native.getActiveBackendName().orEmpty() to native.getCpuThreads()
                }
            }

            result.fold(
                onSuccess = { (backend, threads) ->
                    stopBusyTicker()
                    val caps = engine?.getModelCapabilities()
                    _uiState.update {
                        it.copy(
                            busy = false,
                            loaded = true,
                            status = if (backend.isBlank()) "Model loaded" else "Model loaded on $backend",
                            activeBackendName = backend.ifBlank { null },
                            cpuThreads = threads,
                            supportsCloning = caps?.supportsCloning,
                            speakerEmbeddingDim = caps?.speakerEmbeddingDim ?: 0,
                        )
                    }
                },
                onFailure = { throwable ->
                    stopBusyTicker()
                    _uiState.update {
                        it.copy(
                            busy = false,
                            loaded = false,
                            status = "Load failed",
                            error = throwable.message ?: "Load failed",
                        )
                    }
                },
            )
        }
    }

    private val inferenceJournal get() = File(getApplication<Application>().filesDir, "inference-journal.txt")

    @Synchronized
    private fun journalInference(stage: String) {
        runCatching {
            val f = inferenceJournal
            if (f.length() > 512 * 1024) {
                val old = File(f.parentFile, "inference-journal.previous.txt")
                old.delete()
                f.renameTo(old)
            }
            java.io.FileOutputStream(f, true).use { out ->
                out.write(("${System.currentTimeMillis()} $stage\n").toByteArray(Charsets.UTF_8))
                out.fd.sync()
            }
        }
    }

    fun runTalkerProbe() {
        val request = _uiState.value
        val text = request.text.trim()
        if (request.busy || request.downloading || !request.useIcl || text.isBlank()) {
            _uiState.update { it.copy(error = "Select Full ICL and enter the original text first") }
            return
        }
        val variant = selectedVariant()
        val backend = selectedBackendOption()
        val tag = if (backend.preference == QwenEngine.BACKEND_CPU) "cpu" else "vulkan"
        if (backend.preference != QwenEngine.BACKEND_CPU && backend.preference != QwenEngine.BACKEND_GPU) {
            _uiState.update { it.copy(error = "Select CPU or GPU explicitly") }
            return
        }
        stopAudio()
        startBusy("Running short $tag transformer probe")
        viewModelScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val native = ensureEngineLoaded(variant)
                    val dir = File(getApplication<Application>().filesDir, "a2-probes").apply { mkdirs() }
                    val trace = File(dir, "$tag.stages")
                    val requested = samplingParams(request)
                    val params = QwenEngine.NativeParams(
                        languageId = requested.languageId, instruction = requested.instruction,
                        speaker = requested.speaker, maxAudioTokens = 3,
                        temperature = requested.temperature, topP = requested.topP,
                        topK = requested.topK, repetitionPenalty = requested.repetitionPenalty,
                        seed = requested.seed)
                    val prompt = iclPrompt(native, request, variant, org.json.JSONObject())
                    trace.writeText("PROBE backend=${native.getActiveBackendName()} model=${variant.id} seed=${params.seed} limit=3\n")
                    android.system.Os.setenv("VOICESTUDIO_DECODER_TRACE", trace.absolutePath, true)
                    try {
                        android.system.Os.setenv("VOICESTUDIO_TALKER_LAYER_PROBE", "1", true)
                        val outcome = native.synthesizeIcl(text, prompt.absolutePath, params)
                        trace.appendText("\nPROBE_END success=${outcome.success} error=${outcome.errorMsg}\n")
                        check(outcome.success) { outcome.errorMsg ?: "Native probe failed; export diagnostics" }
                    } finally {
                        android.system.Os.unsetenv("VOICESTUDIO_TALKER_LAYER_PROBE")
                        android.system.Os.unsetenv("VOICESTUDIO_DECODER_TRACE")
                    }
                }
            }
            stopBusyTicker()
            result.onFailure { e ->
                if (e.message.orEmpty().contains("DeviceLost", true) || e.message.orEmpty().contains("VK_ERROR_DEVICE_LOST", true)) nativeDeviceLost = true
            }
            _uiState.update { it.copy(busy = false, status = if (result.isSuccess) "$tag probe finished; export diagnostics" else "$tag probe failed", error = result.exceptionOrNull()?.message) }
        }
    }

    fun synthesize() {
        val request = _uiState.value
        val text = request.text.trim()
        if (text.isEmpty() || request.busy) return
        viewModelScope.launch {
            val variant = selectedVariant()
            val selectedVoice = _uiState.value.selectedVoiceId?.let { id -> voices.value.firstOrNull { it.voiceId == id } }
            val estimate = estimateSynthesisMillis(text)
            startBusy(status = "Synthesizing speech", resetSynthesis = true, synthesisEstimate = estimate)

            val result = runCatching {
                withContext(Dispatchers.IO) {
                    journalInference("START model=${variant.id} chars=${text.length} icl=${request.useIcl}")
                    val native = ensureEngineLoaded(variant)
                    journalInference("LOADED backend=${native.getActiveBackendName()}")
                    var lastJournalFrame = -25
                    native.setProgressCallback { frames, maxTokens ->
                        if (maxTokens == 0) {
                            journalInference("DECODE_PHASE frames=$frames")
                        } else if (frames - lastJournalFrame >= 25) {
                            lastJournalFrame = frames
                            journalInference("FRAMES $frames / $maxTokens")
                        }
                        _uiState.update {
                            it.copy(
                                loaded = true,
                                status = if (maxTokens == 0) "Decoding audio (speech codes complete)" else "Generating speech codes",
                                synthesisFrames = frames,
                                maxAudioTokens = if (maxTokens == 0) it.maxAudioTokens else maxTokens,
                            )
                        }
                    }
                    try {
                        val requestedParams = samplingParams(request)
                        // 12 Hz codec: generous 1 second per Unicode code point + 15 seconds.
                        // The user ceiling remains authoritative; this is a separate safety ceiling.
                        val characterCount = text.codePointCount(0, text.length)
                        val safetyFrames = ((characterCount.toLong() + 15L) * 12L)
                            .coerceIn(360L, 8192L).toInt()
                        val params = QwenEngine.NativeParams(
                            languageId = requestedParams.languageId,
                            instruction = requestedParams.instruction,
                            speaker = requestedParams.speaker,
                            maxAudioTokens = minOf(requestedParams.maxAudioTokens, safetyFrames),
                            temperature = requestedParams.temperature,
                            topP = requestedParams.topP,
                            topK = requestedParams.topK,
                            repetitionPenalty = requestedParams.repetitionPenalty,
                            seed = requestedParams.seed,
                        )
                        android.util.Log.i("VoiceStudioA2",
                            "languageId=${params.languageId} chars=$characterCount requestedFrames=${requestedParams.maxAudioTokens} effectiveFrames=${params.maxAudioTokens}")
                        if (request.useIcl) {
                            _uiState.update { it.copy(status = "Preparing full ICL prompt") }
                            val preparation = org.json.JSONObject()
                            val prepStart = SystemClock.elapsedRealtime()
                            journalInference("REFERENCE_BEGIN")
                            val prompt = iclPrompt(native, request, variant, preparation)
                            journalInference("REFERENCE_END")
                            preparation.put("prompt_prepare_ms", SystemClock.elapsedRealtime() - prepStart)
                            val auditStart = SystemClock.elapsedRealtime()
                            val audit = runCatching {
                                captureIclAudit(prompt, File(request.iclWav!!), params)
                            }.getOrElse {
                                org.json.JSONObject().put("capture_error", it.message ?: "Unknown diagnostic error")
                            }
                            audit.put("prompt_preparation", preparation)
                            if ("NUMERIC_AUDIT" in request.predictorFusions) {
                                audit.put("audit_build_commit", BuildConfig.VS_BUILD_COMMIT)
                                audit.put("audit_model_id", variant.id)
                                audit.put("audit_model_hashes", org.json.JSONObject().apply {
                                    variant.files.forEach { spec ->
                                        put(spec.name, modelSha256(File(modelDir, spec.name)).joinToString("") { "%02x".format(it.toInt() and 255) })
                                    }
                                })
                                audit.put("audit_prompt_sha256", java.security.MessageDigest.getInstance("SHA-256")
                                    .digest(prompt.readBytes()).joinToString("") { "%02x".format(it.toInt() and 255) })
                            }
                            audit.put("runtime_cpu", org.json.JSONObject()
                                .put("available_processors", Runtime.getRuntime().availableProcessors())
                                .put("requested_threads", selectedCpuThreadCount())
                                .put("generation_threads_requested", _uiState.value.generationThreads)
                                .put("predictor_threads_requested", _uiState.value.predictorThreads)
                                .put("predictor_options", org.json.JSONArray(_uiState.value.predictorFusions.toList().sorted()))
                                .put("decoder_threads_requested", _uiState.value.decoderThreads)
                                .put("native_threads", native.getCpuThreads())
                                .put("backend", native.getActiveBackendName() ?: "unknown")
                                .put("compiled_backend_mask", native.getCompiledBackendMask()))
                            audit.put("audit_capture_ms", SystemClock.elapsedRealtime() - auditStart)
                            audit.put("attempt_id", java.util.UUID.randomUUID().toString())
                            audit.put("status", "running")
                            audit.put("text_sha256", java.security.MessageDigest.getInstance("SHA-256")
                                .digest(text.toByteArray(Charsets.UTF_8)).joinToString("") { "%02x".format(it.toInt() and 255) })
                            saveIclAudit(audit)
                            try {
                                val nativeStart = SystemClock.elapsedRealtime()
                                journalInference("NATIVE_BEGIN language=${params.languageId} limit=${params.maxAudioTokens}")
                                val checkpoint = File(prompt.parentFile, "hybrid-${audit.getString("attempt_id")}.codec")
                                val nativeTrace = File(checkpoint.absolutePath + ".stages")
                                audit.put("native_trace_path", nativeTrace.absolutePath)
                                saveIclAudit(audit)
                                android.system.Os.setenv("VOICESTUDIO_DECODER_TRACE", nativeTrace.absolutePath, true)
                                run {
                                    audit.put("codec_checkpoint_path", checkpoint.absolutePath)
                                    audit.put("recovery_text", text)
                                    audit.put("recovery_model_id", variant.id)
                                    audit.put("recovery_tokenizer_sha256", modelSha256(File(modelDir, variant.tokenizerName)).joinToString("") { "%02x".format(it.toInt() and 255) })
                                    saveIclAudit(audit)
                                    android.system.Os.setenv("VOICESTUDIO_CODEC_CHECKPOINT", checkpoint.absolutePath, true)
                                    audit.put("native_trace_path", checkpoint.absolutePath + ".stages")
                                    saveIclAudit(audit)
                                    android.system.Os.setenv("VOICESTUDIO_DECODER_TRACE", checkpoint.absolutePath + ".stages", true)
                                }
                                // Hybrid keeps the existing generation backend; only the decoder is staged.
                                val stagedGpu = request.selectedBackendId == "hybrid"
                                val decoderPolicy = stagedDecoderPolicy()
                                val previousPolicy = decoderPolicy.keys.associateWith { android.system.Os.getenv(it) }
                                val outcome = try {
                                    audit.put("decoder_policy", if (stagedGpu) "staged_gpu_fast" else "legacy")
                                    saveIclAudit(audit)
                                    if (stagedGpu) {
                                        decoderPolicy.forEach { (key, value) -> android.system.Os.setenv(key, value, true) }
                                    }
                                    native.synthesizeIcl(text, prompt.absolutePath, params)
                                } finally {
                                    try {
                                        if (stagedGpu) previousPolicy.forEach { (key, value) ->
                                            if (value == null) android.system.Os.unsetenv(key)
                                            else android.system.Os.setenv(key, value, true)
                                        }
                                    } finally {
                                        android.system.Os.unsetenv("VOICESTUDIO_CODEC_CHECKPOINT")
                                        android.system.Os.unsetenv("VOICESTUDIO_DECODER_TRACE")
                                    }
                                }
                                if (stagedGpu) {
                                    val trace = nativeTrace
                                    val lines = if (trace.isFile) trace.readLines() else emptyList()
                                    val lost = lines.any { it.contains("DeviceLost", true) || it.contains("VK_ERROR_DEVICE_LOST", true) } ||
                                        outcome.errorMsg.orEmpty().contains("DeviceLost", true) ||
                                        outcome.errorMsg.orEmpty().contains("VK_ERROR_DEVICE_LOST", true)
                                    if (lost) nativeDeviceLost = true
                                    val required = listOf("A2824_VQ_NUMERIC_GATE_PASS", "A275_GRAPH_B_FEATURE_GATE status=PASS",
                                        "A2814_C_FEATURE_GATE_PASS", "A2815_D_FEATURE_GATE_PASS", "A2816_E_FEATURE_GATE_PASS",
                                        "A2817_F_FEATURE_GATE_PASS", "A2818_G_AUDIO_GATE_PASS", "A2818_GPU_AUDIO_COMPLETE")
                                    val missing = required.filterNot { marker -> lines.any { it.contains(marker) } }
                                    val rebindCount = lines.count { it.contains("A2824_VQ_REBIND ") && it.contains("status=PASS") }
                                    val lookupCount = lines.count { it.contains("A2824_VQ_LOOKUP_GATE_PASS") }
                                    val numericCount = lines.count { it.contains("A2824_VQ_NUMERIC_GATE_PASS") }
                                    val passed = !lost && missing.isEmpty() && rebindCount == 16 && lookupCount == 16 && numericCount == 2
                                    audit.put("staged_gpu_gate", org.json.JSONObject()
                                        .put("passed", passed).put("device_lost", lost)
                                        .put("rebind_count", rebindCount).put("lookup_count", lookupCount)
                                        .put("numeric_count", numericCount).put("missing", org.json.JSONArray(missing)))
                                    saveIclAudit(audit)
                                    check(!lost) { "Vulkan DeviceLost; restart app before further inference" }
                                    if (outcome.success) check(passed) { "Staged GPU execution verification failed: " + missing.joinToString(",") }
                                }
                                journalInference("NATIVE_END success=${outcome.success} error=${outcome.errorMsg}")
                                audit.put("native_wall_ms", SystemClock.elapsedRealtime() - nativeStart)
                                audit.put("tokenize_ms", outcome.tokenizeMs)
                                audit.put("encode_ms", outcome.encodeMs)
                                audit.put("generate_ms", outcome.generateMs)
                                audit.put("eos_trace", native.getEosTrace())
                                val stages = native.getTransformerStageMs()
                                if (outcome.success && stages.size == 4) {
                                    audit.put("transformer_stages_ms", org.json.JSONObject()
                                        .put("prefill_build", stages[0])
                                        .put("prefill_forward", stages[1])
                                        .put("code_predictor", stages[2])
                                        .put("talker_forward", stages[3]))
                                }
                                runCatching {
                                    audit.put("status", if (outcome.success && outcome.audio != null) "native_success" else "native_failure")
                                    audit.put("error", outcome.errorMsg ?: org.json.JSONObject.NULL)
                                    audit.put("sample_rate", outcome.sampleRate)
                                    audit.put("sample_count", outcome.audio?.size ?: 0)
                                    audit.put("time_ms", outcome.timeMs)
                                    audit.put("decode_ms", outcome.decodeMs)
                                    val audioSeconds = if (outcome.sampleRate > 0) (outcome.audio?.size ?: 0).toDouble() / outcome.sampleRate else 0.0
                                    val wallMs = audit.optLong("native_wall_ms")
                                    audit.put("performance", org.json.JSONObject()
                                        .put("audio_seconds", audioSeconds)
                                        .put("native_wall_ms", wallMs)
                                        .put("generation_ms", outcome.generateMs)
                                        .put("decode_ms", outcome.decodeMs)
                                        .put("native_rtf", if (audioSeconds > 0) wallMs / 1000.0 / audioSeconds else org.json.JSONObject.NULL)
                                        .put("decode_rtf", if (audioSeconds > 0) outcome.decodeMs / 1000.0 / audioSeconds else org.json.JSONObject.NULL))

                                    audit.put("decode_frames", outcome.decodeFrames)
                                    audit.put("decode_samples", outcome.decodeSamples)
                                    audit.put("decode_graph_compute_ms", outcome.decodeGraphComputeMs)
                                    audit.put("decode_metrics_status", when {
                                        !outcome.success -> "not_applicable_native_failure"
                                        outcome.decodeFrames > 0 && outcome.decodeSamples > 0 -> "valid"
                                        else -> "missing_from_native_result"
                                    })
                                    audit.put("eos_status", native.getIclTermination())
                                    saveIclAudit(audit)
                                }
                                outcome
                            } catch (e: Throwable) {
                                if (e.message.orEmpty().contains("DeviceLost", ignoreCase = true) || e.message.orEmpty().contains("VK_ERROR_DEVICE_LOST", ignoreCase = true)) nativeDeviceLost = true
                                runCatching {
                                    audit.put("status", "exception").put("error", e.message ?: "Unknown error")
                                    saveIclAudit(audit)
                                }
                                throw e
                            }
                        } else {
                            native.synthesize(text = text, speakerEmbeddingPath = selectedVoice?.speakerEmbeddingPath, params = params)
                        }
                    } finally {
                        _uiState.update {
                            it.copy(activeBackendName = if (nativeDeviceLost) null else native.getActiveBackendName()?.takeIf { name -> name.isNotBlank() })
                        }
                        if (!nativeDeviceLost) native.setProgressCallback(null)
                    }
                }
            }

            result.fold(
                onSuccess = { nativeResult ->
                    stopBusyTicker()
                    val attempt = if (request.useIcl) lastIclAudit else null
                    if (!nativeResult.success || nativeResult.audio == null) {
                        attempt?.let { updateIclFinal(it, "native_rejected") }
                        _uiState.update {
                            it.copy(
                                busy = false,
                                loaded = !nativeDeviceLost,
                                activeBackendName = if (nativeDeviceLost) null else it.activeBackendName,
                                status = if (nativeDeviceLost) "Vulkan device lost; restart app to recover checkpoint" else "Synthesis failed",
                                error = nativeResult.errorMsg ?: "Native synthesis failed",
                            )
                        }
                        return@fold
                    }

                    val sampleRate = nativeResult.sampleRate.takeIf { it > 0 } ?: 24_000
                    val maxSeconds = maxOf(30L, text.codePointCount(0, text.length).toLong() + 15L)
                    if (nativeResult.audio.size.toLong() > maxSeconds * sampleRate.toLong()) {
                        attempt?.let { updateIclFinal(it, "duration_rejected") }
                        _uiState.update { it.copy(busy = false, status = "Synthesis failed",
                            error = "A2: generated audio exceeds duration safety limit") }
                        return@fold
                    }
                    generatedAudio = nativeResult.audio
                    val voiceName = if (request.useIcl) "Full ICL / " + request.samplingProfile else selectedVoice?.name ?: "Default Voice"
                    attempt?.let { updateIclFinal(it, "duration_passed_save_pending") }
                    persistGeneratedAudio(text, nativeResult.audio, sampleRate, voiceName, selectedVoice?.voiceId, nativeResult.timeMs, attempt)
                    _uiState.update {
                        it.copy(
                            busy = false,
                            loaded = true,
                            status = "Speech ready",
                            sampleRate = sampleRate,
                            sampleCount = nativeResult.audio.size,
                            synthesisMillis = nativeResult.timeMs,
                            tokenizeMillis = nativeResult.tokenizeMs,
                            encodeMillis = nativeResult.encodeMs,
                            generateMillis = nativeResult.generateMs,
                            decodeMillis = nativeResult.decodeMs,
                            decodeFrames = nativeResult.decodeFrames,
                            decodeSamples = nativeResult.decodeSamples,
                            decodeGraphComputeMillis = nativeResult.decodeGraphComputeMs,
                            estimatedSynthesisMillis = null,
                            estimateSampleCount = 0,
                            error = null,
                        )
                    }
                    playAudio()
                },
                onFailure = { throwable ->
                    stopBusyTicker()
                    _uiState.update {
                        it.copy(
                            busy = false,
                            loaded = if (nativeDeviceLost) false else it.loaded,
                            activeBackendName = if (nativeDeviceLost) null else it.activeBackendName,
                            status = if (nativeDeviceLost) "Vulkan device lost; restart app to recover checkpoint" else "Synthesis failed",
                            error = throwable.message ?: "Synthesis failed",
                        )
                    }
                },
            )
        }
    }

    fun startVoiceRecording() {
        if (_uiState.value.busy || recorderState.value.isRecording) return
        val file = File(voiceDir, "pending-${System.currentTimeMillis()}.wav")
        if (!recorder.start(file)) {
            _uiState.update { it.copy(error = "Could not start microphone recording") }
        }
    }

    fun stopVoiceRecordingAndCreate(name: String) {
        val trimmedName = name.trim().ifBlank { "Voice ${voices.value.size + 1}" }
        val result = recorder.stop() ?: return
        viewModelScope.launch {
            startBusy(status = "Creating voice embedding")
            val created = runCatching {
                withContext(Dispatchers.IO) {
                    val native = ensureEngineLoaded(selectedVariant())
                    val caps = native.getModelCapabilities()
                    if (caps?.supportsCloning == false) {
                        error("The loaded model does not expose a speaker encoder.")
                    }

                    val voiceId = "voice-${System.currentTimeMillis()}"
                    val targetDir = File(voiceDir, voiceId).apply { mkdirs() }
                    val reference = File(targetDir, "reference.wav")
                    result.file.copyTo(reference, overwrite = true)
                    runCatching { result.file.delete() }

                    val embedding = File(targetDir, "speaker.json")
                    if (!native.extractSpeakerEmbedding(reference.absolutePath, embedding.absolutePath)) {
                        error(native.getLastError() ?: "Speaker embedding extraction failed")
                    }

                    VoiceProfileEntity(
                        voiceId = voiceId,
                        name = makeUniqueVoiceName(trimmedName),
                        referenceWavPath = reference.absolutePath,
                        speakerEmbeddingPath = embedding.absolutePath,
                        durationMillis = result.durationMillis,
                    )
                }
            }

            created.fold(
                onSuccess = { voice ->
                    dao.insertVoice(voice)
                    stopBusyTicker()
                    _uiState.update {
                        it.copy(
                            busy = false,
                            selectedVoiceId = voice.voiceId,
                            status = "Voice created",
                            error = null,
                        )
                    }
                },
                onFailure = { throwable ->
                    stopBusyTicker()
                    _uiState.update {
                        it.copy(
                            busy = false,
                            status = "Voice creation failed",
                            error = throwable.message ?: "Voice creation failed",
                        )
                    }
                },
            )
        }
    }

    fun cancelVoiceRecording() {
        recorder.cancel()
    }

    fun deleteVoice(voice: VoiceProfileEntity) {
        viewModelScope.launch(Dispatchers.IO) {
            dao.deleteVoice(voice)
            runCatching { File(voice.referenceWavPath).parentFile?.deleteRecursively() }
            if (_uiState.value.selectedVoiceId == voice.voiceId) {
                _uiState.update { it.copy(selectedVoiceId = null) }
            }
        }
    }

    fun playGeneration(generationId: Long) {
        if (_uiState.value.playing && _uiState.value.playingGenerationId == generationId) {
            stopAudio()
            return
        }
        viewModelScope.launch {
            val generation = withContext(Dispatchers.IO) { dao.getGeneration(generationId) } ?: return@launch
            val loaded = runCatching { withContext(Dispatchers.IO) { readWav(generation.wavPath) } }
            loaded.onSuccess { wav ->
                stopAudio()
                generatedAudio = wav.samples
                _uiState.update {
                    it.copy(
                        sampleRate = wav.sampleRate,
                        sampleCount = wav.samples.size,
                        status = "Speech ready",
                        error = null,
                    )
                }
                playAudio(generationId)
            }.onFailure { throwable ->
                _uiState.update { it.copy(error = throwable.message ?: "Could not play history item") }
            }
        }
    }

    fun deleteGeneration(generation: GenerationEntity) {
        viewModelScope.launch(Dispatchers.IO) {
            dao.deleteGeneration(generation)
            runCatching { File(generation.wavPath).delete() }
        }
    }

    fun playAudio(historyGenerationId: Long? = null) {
        val samples = generatedAudio ?: return
        val sampleRate = _uiState.value.sampleRate.takeIf { it > 0 } ?: 24_000
        playSamples(samples, sampleRate, historyGenerationId)
    }

    private fun playSamples(samples: FloatArray, sampleRate: Int, historyGenerationId: Long? = null) {
        stopAudio()
        playJob = viewModelScope.launch(Dispatchers.IO) {
            val track = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build(),
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                        .setSampleRate(sampleRate)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .build(),
                )
                .setBufferSizeInBytes(samples.size * 4)
                .setTransferMode(AudioTrack.MODE_STATIC)
                .build()

            activeTrack = track
            _uiState.update { it.copy(playing = true, playingGenerationId = historyGenerationId) }
            track.write(samples, 0, samples.size, AudioTrack.WRITE_BLOCKING)
            track.play()
            val durationMillis = (samples.size.toDouble() / sampleRate.toDouble() * 1000.0).toLong()
            kotlinx.coroutines.delay(durationMillis.coerceAtLeast(200L))
            track.release()
            if (activeTrack == track) activeTrack = null
            _uiState.update { it.copy(playing = false, playingGenerationId = null) }
        }
    }

    fun playCodecProbe(cpu: Boolean) {
        if (_uiState.value.busy || _uiState.value.downloading) return
        val audit = readIclAudit() ?: return
        val path = audit.optString("codec_checkpoint_path")
        val checkpoint = File(path)
        if (!checkpoint.isFile || checkpoint.name != "hybrid-${audit.optString("attempt_id")}.codec") return
        viewModelScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val file = File(path + if (cpu) ".cpu.f32" else ".vulkan.f32")
                    require(file.isFile && file.length() in 4L..(24000L * 4 * 1200) && file.length() % 4 == 0L) { "Run the matching decoder probe first" }
                    val buf = java.nio.ByteBuffer.wrap(file.readBytes()).order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                    FloatArray(buf.remaining()).also { buf.get(it); require(it.all { x -> x.isFinite() }) }
                }
            }
            result.onSuccess { if (!_uiState.value.busy) playSamples(it, 24000) }
                .onFailure { e -> _uiState.update { it.copy(error = e.message) } }
        }
    }

    fun stopAudio() {
        playJob?.cancel()
        playJob = null
        activeTrack?.let { track ->
            runCatching { track.stop() }
            runCatching { track.release() }
        }
        activeTrack = null
        _uiState.update { it.copy(playing = false, playingGenerationId = null) }
    }

    fun suggestedExportFileName(generation: GenerationEntity): String {
        val formatter = DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss", Locale.US)
        return "qwen3-tts-export-${LocalDateTime.now().format(formatter)}-${generation.generationId}.wav"
    }

    fun exportGenerationToUri(generation: GenerationEntity, uri: Uri) {
        viewModelScope.launch {
            val result = runCatching {
                withContext(Dispatchers.IO) {
                    val resolver = getApplication<Application>().contentResolver
                    resolver.openOutputStream(uri)?.use { output ->
                        File(generation.wavPath).inputStream().use { input ->
                            input.copyTo(output)
                        }
                    } ?: error("Could not open media output")
                }
            }
            result.fold(
                onSuccess = {
                    _uiState.update {
                        it.copy(
                            savedFileName = null,
                            snackbarMessage = "Export complete",
                            status = "Exported WAV",
                            error = null,
                        )
                    }
                },
                onFailure = { throwable ->
                    _uiState.update {
                        it.copy(
                            snackbarMessage = throwable.message ?: "Could not export WAV",
                            error = null,
                        )
                    }
                },
            )
        }
    }

    /**
     * Isolated diagnostic adapter. Call only from the owning ViewModel on Main;
     * the busy state excludes ordinary Studio operations while JNI runs on IO.
     * Never called by the foreground health service or a production claim loop.
     */
    suspend fun runP3Diagnostic(
        client: com.qwen.tts.studio.p3.P3WorkerClient,
        task: com.qwen.tts.studio.p3.P3ClaimedTask,
        profile: com.qwen.tts.studio.p3.P3NodeProfile,
    ): com.qwen.tts.studio.p3.P3TaskRunner.DiagnosticResult =
        withContext(Dispatchers.Main.immediate) {
            check(!_uiState.value.busy && !_uiState.value.downloading && !nativeDeviceLost)
            val state = _uiState.value
            check(state.selectedBackendId == "hybrid" &&
                state.predictorThreads == validatedPredictorThreads &&
                state.predictorFusions == validatedPredictorFusions &&
                state.generationThreads == 0 && state.decoderThreads == 0) {
                "Select the validated Hybrid profile before Worker diagnostic"
            }
            val variant = selectedVariant()
            check(isModelReady(variant) && profile.modelId == variant.id) {
                "Diagnostic model does not match selected Studio model"
            }
            synchronized(p3EngineOwner) {
                check(!p3NativeActive)
                p3NativeActive = true
            }
            startBusy("P3 isolated diagnostic", resetSynthesis = true)
            try {
                withContext(Dispatchers.IO) {
                    val cache = com.qwen.tts.studio.p3.P3ReferenceCache(
                        File(getApplication<Application>().filesDir, "p3-reference-cache"))
                    val runner = com.qwen.tts.studio.p3.P3TaskRunner(
                        client, cache, com.qwen.tts.studio.p3.P3TaskSlot(profile),
                        object : com.qwen.tts.studio.p3.P3TaskRunner.Runtime {
                            override fun synthesize(request: com.qwen.tts.studio.p3.P3TaskRunner.Request):
                                com.qwen.tts.studio.p3.P3TaskRunner.Output {
                                val native = ensureEngineLoaded(variant)
                                val prompt = iclPrompt(native, state.copy(
                                    iclWav = request.reference.audio.absolutePath,
                                    iclText = request.reference.text.readText(Charsets.UTF_8),
                                    useIcl = true), variant, org.json.JSONObject())
                                val trace = File.createTempFile("p3-", ".stages", cacheDirForP3())
                                val policy = stagedDecoderPolicy() + mapOf(
                                    "VOICESTUDIO_DECODER_TRACE" to trace.absolutePath)
                                val previous = policy.keys.associateWith { android.system.Os.getenv(it) }
                                try {
                                    policy.forEach { (key, value) -> android.system.Os.setenv(key, value, true) }
                                    val outcome = native.synthesizeIcl(request.text, prompt.absolutePath, request.params)
                                    val lost = outcome.errorMsg.orEmpty().contains("DeviceLost", true) ||
                                        outcome.errorMsg.orEmpty().contains("VK_ERROR_DEVICE_LOST", true) ||
                                        trace.useLines { lines -> lines.any { it.contains("DeviceLost", true) ||
                                            it.contains("VK_ERROR_DEVICE_LOST", true) } }
                                    if (lost) {
                                        nativeDeviceLost = true
                                        error("Vulkan DeviceLost; restart app")
                                    }
                                    return com.qwen.tts.studio.p3.P3TaskRunner.Output(outcome, native.getIclTermination(), native.getP3SamplingEvidence())
                                } catch (e: Exception) {
                                    if (e.message.orEmpty().contains("DeviceLost", true) ||
                                        e.message.orEmpty().contains("VK_ERROR_DEVICE_LOST", true)) nativeDeviceLost = true
                                    throw e
                                } finally {
                                    previous.forEach { (key, value) ->
                                        if (value == null) android.system.Os.unsetenv(key)
                                        else android.system.Os.setenv(key, value, true)
                                    }
                                }
                            }
                        })
                    runner.executeDiagnostic(task)
                }
            } finally {
                synchronized(p3EngineOwner) {
                    p3NativeActive = false
                    if (p3DeferredRelease) {
                        p3DeferredRelease = false
                        releaseEngineSafely()
                    }
                }
                stopBusyTicker()
                _uiState.update { it.copy(busy = false,
                    loaded = if (nativeDeviceLost || engine == null) false else it.loaded,
                    activeBackendName = if (nativeDeviceLost) null else it.activeBackendName,
                    status = if (nativeDeviceLost) "Vulkan device lost; restart app" else "P3 diagnostic ended") }
            }
        }

    private fun cacheDirForP3(): File =
        File(getApplication<Application>().filesDir, "p3-diagnostics").apply { mkdirs() }


    private fun ensureEngineLoaded(variant: ModelVariant): QwenEngine {
        check(!nativeDeviceLost) { "Vulkan device lost; restart app before further inference" }

        val native = engine ?: QwenEngine().also { engine = it }
        val backend = selectedBackendOption()
        if (!native.setBackendPreference(backend.preference)) {
            error("Could not switch backend to ${backend.label}")
        }
        val threads = selectedCpuThreadCount()
        native.setCpuThreads(threads)
        android.system.Os.setenv("VOICESTUDIO_GENERATION_THREADS", _uiState.value.generationThreads.toString(), true)
        android.system.Os.setenv("VOICESTUDIO_PREDICTOR_THREADS", _uiState.value.predictorThreads.toString(), true)
        for (key in listOf("CPU_QKV", "CPU_FFN", "GRAPH_REUSE", "CPU_VIEW_ELISION", "NUMERIC_AUDIT")) {
            android.system.Os.setenv("VOICESTUDIO_PREDICTOR_" + key,
                if (key in _uiState.value.predictorFusions) "1" else "0", true)
        }
        android.system.Os.setenv("VOICESTUDIO_DECODER_THREADS", _uiState.value.decoderThreads.toString(), true)
        if (!_uiState.value.loaded) {
            for (key in listOf("QKV", "FFN", "SOFTMAX")) {
                android.system.Os.setenv("VOICESTUDIO_PREDICTOR_FUSED_" + key,
                    if (key in _uiState.value.predictorFusions) "1" else "0", true)
            }
            if (!native.loadModels(modelDir.absolutePath, variant.talkerName)) {
                error(native.getLastError() ?: "Native model load failed")
            }
            val caps = native.getModelCapabilities()
            _uiState.update {
                it.copy(
                    loaded = true,
                    cpuThreads = native.getCpuThreads(),
                    activeBackendName = native.getActiveBackendName()?.takeIf { name -> name.isNotBlank() },
                    supportsCloning = caps?.supportsCloning,
                    speakerEmbeddingDim = caps?.speakerEmbeddingDim ?: 0,
                )
            }
        }
        return native
    }

    private fun preferredCpuThreadCount(): Int {
        val available = Runtime.getRuntime().availableProcessors()
        return when {
            available >= 8 -> 6
            available >= 4 -> 4
            else -> available.coerceAtLeast(1)
        }
    }

    private fun selectedCpuThreadCount(): Int =
        _uiState.value.selectedCpuThreads.takeIf { it > 0 } ?: preferredCpuThreadCount()

    private fun selectedBackendOption(): BackendOption =
        backendOptionById(_uiState.value.selectedBackendId)

    private fun startBusy(
        status: String,
        downloading: Boolean = false,
        resetSynthesis: Boolean = false,
        synthesisEstimate: GenerationTimeEstimate? = null,
    ) {
        operationTickerJob?.cancel()
        val start = SystemClock.elapsedRealtime()
        _uiState.update {
            it.copy(
                busy = true,
                downloading = downloading,
                error = null,
                status = status,
                operationElapsedMillis = 0L,
                synthesisFrames = if (resetSynthesis) 0 else it.synthesisFrames,
                sampleCount = if (resetSynthesis) 0 else it.sampleCount,
                synthesisMillis = if (resetSynthesis) 0 else it.synthesisMillis,
                tokenizeMillis = if (resetSynthesis) 0 else it.tokenizeMillis,
                encodeMillis = if (resetSynthesis) 0 else it.encodeMillis,
                generateMillis = if (resetSynthesis) 0 else it.generateMillis,
                decodeMillis = if (resetSynthesis) 0 else it.decodeMillis,
                decodeFrames = if (resetSynthesis) 0 else it.decodeFrames,
                decodeSamples = if (resetSynthesis) 0 else it.decodeSamples,
                decodeGraphComputeMillis = if (resetSynthesis) 0 else it.decodeGraphComputeMillis,
                savedFileName = if (resetSynthesis) null else it.savedFileName,
                estimatedSynthesisMillis = synthesisEstimate?.totalMillis ?: if (resetSynthesis) null else it.estimatedSynthesisMillis,
                estimateSampleCount = synthesisEstimate?.sampleSize ?: if (resetSynthesis) 0 else it.estimateSampleCount,
            )
        }
        operationTickerJob = viewModelScope.launch {
            while (true) {
                kotlinx.coroutines.delay(250L)
                val elapsed = SystemClock.elapsedRealtime() - start
                _uiState.update { current ->
                    if (current.busy) current.copy(operationElapsedMillis = elapsed) else current
                }
            }
        }
    }

    private fun stopBusyTicker() {
        operationTickerJob?.cancel()
        operationTickerJob = null
    }

    private fun estimateSynthesisMillis(text: String): GenerationTimeEstimate? {
        val ratios = generations.value
            .asSequence()
            .filter { it.synthesisMillis > 0L && it.text.isNotBlank() }
            .take(20)
            .map { generation ->
                generation.synthesisMillis.toDouble() / generation.text.length.coerceAtLeast(1).toDouble()
            }
            .filter { it.isFinite() && it > 0.0 }
            .sorted()
            .toList()

        if (ratios.size < 3) return null

        val trimmed = if (ratios.size >= 5) {
            ratios.drop(1).dropLast(1)
        } else {
            ratios
        }
        val millisPerCharacter = trimmed.average()
        val estimate = (millisPerCharacter * text.length.coerceAtLeast(1)).toLong()
            .coerceAtLeast(1_000L)
        return GenerationTimeEstimate(estimate, ratios.size)
    }

    private fun refreshModelState(status: String? = null) {
        val variant = selectedVariant()
        val ready = isModelReady(variant)
        stopBusyTicker()
        _uiState.update {
            it.copy(
                modelReady = ready,
                busy = false,
                downloading = false,
                downloadTotalBytes = variant.totalBytes,
                status = status ?: if (ready) "Model ready" else "Model not downloaded",
            )
        }
    }

    private fun selectedVariant(): ModelVariant =
        QwenModel.variantById(_uiState.value.selectedModelId)

    private fun isModelReady(variant: ModelVariant): Boolean =
        variant.files.all { file ->
            val local = File(if (variant.id == "f16") File(modelRoot, "f16") else modelRoot, file.name)
            local.isFile && local.length() == file.sizeBytes
        }

    private fun downloadFiles(variant: ModelVariant) {
        var completedBytes = 0L
        variant.files.forEachIndexed { index, file ->
            val target = File(modelDir, file.name)
            val expected = QwenModel.fp16Hashes[file.name]
            fun valid(f: File): Boolean {
                if (!f.isFile || f.length() != file.sizeBytes) return false
                if (expected == null) return true
                val digest = java.security.MessageDigest.getInstance("SHA-256")
                f.inputStream().use { input ->
                    val buffer = ByteArray(1024 * 1024)
                    while (true) {
                        val n = input.read(buffer)
                        if (n < 0) break
                        digest.update(buffer, 0, n)
                    }
                }
                return digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) } == expected
            }
            if (valid(target)) {
                completedBytes += file.sizeBytes
                return@forEachIndexed
            }
            val url = file.url ?: error("No download URL for ${file.name}")
            val temp = File(modelDir, "${file.name}.download")
            var lastError: Exception? = null
            for (attempt in 1..4) {
                try {
                    if (temp.length() > file.sizeBytes) temp.delete()
                    if (temp.length() < file.sizeBytes) {
                        val offset = temp.length()
                        val connection = (URL(url).openConnection() as HttpURLConnection).apply {
                            instanceFollowRedirects = true
                            connectTimeout = 30_000
                            readTimeout = 30_000
                            setRequestProperty("Accept-Encoding", "identity")
                            if (offset > 0) setRequestProperty("Range", "bytes=$offset-")
                        }
                        try {
                            val code = connection.responseCode
                            val append = code == 206 && offset > 0
                            if (code != 200 && !append) error("HTTP $code")
                            if (append) {
                                val range = connection.getHeaderField("Content-Range") ?: ""
                                require(range.startsWith("bytes $offset-") && range.endsWith("/${file.sizeBytes}")) { "Invalid resume range" }
                            }
                            var bytes = if (append) offset else 0L
                            connection.inputStream.use { input ->
                                java.io.FileOutputStream(temp, append).use { output ->
                                    val buffer = ByteArray(256 * 1024)
                                    var lastUpdate = 0L
                                    while (true) {
                                        val n = input.read(buffer)
                                        if (n < 0) break
                                        require(bytes + n <= file.sizeBytes) { "Unexpected model size" }
                                        output.write(buffer, 0, n)
                                        bytes += n
                                        val now = System.currentTimeMillis()
                                        if (now - lastUpdate > 250L) {
                                            lastUpdate = now
                                            val total = completedBytes + bytes
                                            _uiState.update { it.copy(downloadBytes = total, downloadProgress = total.toFloat() / variant.totalBytes.toFloat(), status = "Downloading ${index + 1}/${variant.files.size}: ${file.name}") }
                                        }
                                    }
                                }
                            }
                        } finally { connection.disconnect() }
                    }
                    if (temp.length() != file.sizeBytes) error("Incomplete model; resume required")
                    _uiState.update { it.copy(status = "Verifying ${file.name}") }
                    if (!valid(temp)) {
                        temp.delete()
                        error("Model SHA256 mismatch")
                    }
                    if (target.exists() && !target.delete()) error("Cannot replace invalid model")
                    if (!temp.renameTo(target)) error("Cannot save verified model")
                    lastError = null
                    break
                } catch (e: Exception) {
                    if (e is kotlinx.coroutines.CancellationException) throw e
                    lastError = e
                    _uiState.update { it.copy(status = "Download retry $attempt/4: ${file.name}") }
                    if (attempt < 4) Thread.sleep(1500L * attempt)
                }
            }
            lastError?.let { throw it }
            completedBytes += file.sizeBytes
            _uiState.update { it.copy(downloadBytes = completedBytes, downloadProgress = completedBytes.toFloat() / variant.totalBytes.toFloat()) }
        }
    }

    private fun persistGeneratedAudio(
        text: String,
        samples: FloatArray,
        sampleRate: Int,
        voiceName: String,
        voiceId: String?,
        synthesisMillis: Long,
        audit: org.json.JSONObject? = null,
    ): Job {
        return viewModelScope.launch(Dispatchers.IO) {
            try {
            generationDir.mkdirs()
            val file = File(generationDir, "generation-${System.currentTimeMillis()}.wav")
            file.outputStream().use { writeWav(it, samples, sampleRate) }
            dao.insertGeneration(
                GenerationEntity(
                    text = text,
                    voiceId = voiceId,
                    voiceName = voiceName,
                    wavPath = file.absolutePath,
                    sampleRate = sampleRate,
                    sampleCount = samples.size,
                    synthesisMillis = synthesisMillis,
                ),
            )
            audit?.let {
                updateIclFinal(it, "saved", file.name)
                it.optString("codec_checkpoint_path").takeIf { path -> path.isNotBlank() }?.let { path ->
                    val retained = File(path)
                    if (retained.isFile) {
                        retained.parentFile?.listFiles()?.filter { old ->
                            old.isFile && old.name.matches(Regex("hybrid-[0-9a-fA-F-]{36}\\\\.codec")) &&
                                old.absolutePath != retained.absolutePath
                        }?.forEach { old ->
                            if (old.delete()) File(old.absolutePath + ".stages").delete()
                        }
                    }
                }
                if (voiceName == "Recovered Full ICL") _uiState.update { state -> state.copy(status = "Recovered audio saved to history") }
            }
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: Exception) {
                audit?.let { updateIclFinal(it, "save_failed", e.message) }
                _uiState.update { it.copy(error = "Audio history save failed: ${e.message}") }
            }
        }
    }

    private fun makeUniqueVoiceName(name: String): String {
        val existing = voices.value.map { it.name }.toSet()
        if (name !in existing) return name
        var index = 2
        while ("$name $index" in existing) index += 1
        return "$name $index"
    }

    private fun writeWav(output: OutputStream, samples: FloatArray, sampleRate: Int) {
        val dataBytes = samples.size * 2
        output.writeAscii("RIFF")
        output.writeIntLe(36 + dataBytes)
        output.writeAscii("WAVE")
        output.writeAscii("fmt ")
        output.writeIntLe(16)
        output.writeShortLe(1)
        output.writeShortLe(1)
        output.writeIntLe(sampleRate)
        output.writeIntLe(sampleRate * 2)
        output.writeShortLe(2)
        output.writeShortLe(16)
        output.writeAscii("data")
        output.writeIntLe(dataBytes)
        samples.forEach { sample ->
            val clamped = sample.coerceIn(-1f, 1f)
            output.writeShortLe((clamped * 32767f).toInt())
        }
    }

    override fun onCleared() {
        recorder.cancel()
        stopAudio()
        stopBusyTicker()
        releaseEngineSafely()
        super.onCleared()
    }
}

class VulkanPolicyApplication : Application() {
    override fun onCreate() {
        super.onCreate()
        val requested = getSharedPreferences("voicestudio_vulkan_policy", MODE_PRIVATE)
            .getString("next_mode", "standard")
        activeMode = if (requested == "compatible" || requested == "synchronous") requested else "standard"
        for (key in listOf("GGML_VK_DISABLE_COOPMAT", "GGML_VK_DISABLE_COOPMAT2", "GGML_VK_DISABLE_ASYNC")) {
            android.system.Os.unsetenv(key)
        }
        if (activeMode == "compatible") {
            android.system.Os.setenv("GGML_VK_DISABLE_COOPMAT", "1", true)
            android.system.Os.setenv("GGML_VK_DISABLE_COOPMAT2", "1", true)
        } else if (activeMode == "synchronous") {
            android.system.Os.setenv("GGML_VK_DISABLE_ASYNC", "1", true)
        }
    }
    companion object {
        var activeMode: String = "standard"
            private set
    }
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        enableEdgeToEdge()
        setContent {
            QwenTtsTheme {
                Surface(modifier = Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
                    // Studio is retained for engineering diagnostics, not exposed in Worker mode.
                    if (ENABLE_STUDIO_DIAGNOSTICS) QwenTtsApp()
                    else WorkerOnlyApp()
                }
            }
        }
    }
}

// Explicit build-time unlock: re-enable only for a dedicated Studio test build.
internal const val ENABLE_STUDIO_DIAGNOSTICS = false

internal fun stagedDecoderPolicy() = mapOf(
        "VOICESTUDIO_DECODER_GRAPH_B_HANDOFF" to "1",
        "VOICESTUDIO_DECODER_FINAL_TILED" to "1",
        "VOICESTUDIO_DECODER_F_SPLIT" to "1",
        "VOICESTUDIO_DECODER_F_TIME_TILED" to "1",
        "VOICESTUDIO_DECODER_UPSAMPLE_ONLY" to "1",
        "VOICESTUDIO_DECODER_MARK_WEIGHTS" to "1",
        "VOICESTUDIO_DECODER_PROFILE" to "1",
        "VOICESTUDIO_DECODER_DEEP_AUDIT" to "0",
        "VOICESTUDIO_DECODER_SKIP_LATENT_COPY" to "0",
        "VOICESTUDIO_DECODER_CPU_OP" to "",
        "VOICESTUDIO_DECODER_PREFIX_ONLY" to "0",
        "VOICESTUDIO_DEC0_CONCAT_PAD" to "0",
        "VOICESTUDIO_DEC0_CHUNK" to "0",
    )

@Composable
private fun WorkerOnlyApp() {
    val context = LocalContext.current
    val scope = androidx.compose.runtime.rememberCoroutineScope()
    var diagnosticsMessage by remember { mutableStateOf("") }
    val diagnosticsExportLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("application/zip")
    ) { uri ->
        if (uri != null) {
            scope.launch {
                diagnosticsMessage = "正在整理诊断记录…"
                val result = runCatching {
                    withContext(Dispatchers.IO) {
                        com.qwen.tts.studio.p3.P3DiagnosticsExporter.export(context, uri)
                    }
                }
                diagnosticsMessage = result.fold(
                    onSuccess = { "诊断包已保存。包含 $it 项记录；未导出参考录音、声纹或连接凭据。" },
                    onFailure = { "导出失败：" + (it.message ?: it.javaClass.simpleName) },
                )
            }
        }
    }
    Scaffold { padding ->
        Column(
            modifier = Modifier.fillMaxSize().padding(padding)
                .verticalScroll(rememberScrollState()).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text("VoiceStudio Worker", style = MaterialTheme.typography.headlineSmall)
            Text("Android · P3", style = MaterialTheme.typography.bodyMedium)
            ElevatedCard(Modifier.fillMaxWidth()) {
                Column(
                    Modifier.fillMaxWidth().padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text("Diagnostics & Maintenance", style = MaterialTheme.typography.titleMedium)
                    Text(
                        "导出最近成功与失败任务、参考语音格式和 SHA-256、Worker 状态及原生阶段日志。" +
                            "不会包含参考录音、参考文本、声纹嵌入、模型文件或总控凭据。",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    OutlinedButton(
                        onClick = {
                            val stamp = java.text.SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US)
                                .format(java.util.Date())
                            diagnosticsExportLauncher.launch("VoiceStudio-Worker-Diagnostics-$stamp.zip")
                        },
                        modifier = Modifier.fillMaxWidth(),
                    ) { Text("导出诊断包（ZIP）") }
                    if (diagnosticsMessage.isNotBlank()) {
                        Text(diagnosticsMessage, style = MaterialTheme.typography.bodySmall)
                    }
                }
            }
            P3WorkerPanel()
        }
    }
}

private sealed class AppDestination(
    val route: String,
    val label: String,
    val icon: @Composable () -> Unit,
) {
    object Studio : AppDestination("studio", "Studio", { Icon(Icons.AutoMirrored.Filled.VolumeUp, contentDescription = null) })
    object Voices : AppDestination("voices", "Voices", { Icon(Icons.Default.RecordVoiceOver, contentDescription = null) })
    object History : AppDestination("history", "History", { Icon(Icons.Default.History, contentDescription = null) })
    object Settings : AppDestination("settings", "Settings", { Icon(Icons.Default.Settings, contentDescription = null) })
}

private val appDestinations = listOf(
    AppDestination.Studio,
    AppDestination.Voices,
    AppDestination.History,
    AppDestination.Settings,
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun QwenTtsApp(viewModel: MainViewModel = viewModel()) {
    val navController = rememberNavController()
    val backStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = backStackEntry?.destination?.route ?: AppDestination.Studio.route
    val state by viewModel.uiState.collectAsState()
    val snackbarHostState = remember { SnackbarHostState() }

    LaunchedEffect(state.snackbarMessage) {
        val message = state.snackbarMessage ?: return@LaunchedEffect
        snackbarHostState.showSnackbar(message)
        viewModel.clearSnackbarMessage()
    }

    Scaffold(
        snackbarHost = { SnackbarHost(snackbarHostState) },
        bottomBar = {
            NavigationBar {
                appDestinations.forEach { destination ->
                    NavigationBarItem(
                        selected = currentRoute == destination.route,
                        onClick = {
                            navController.navigate(destination.route) {
                                launchSingleTop = true
                                restoreState = true
                                popUpTo(AppDestination.Studio.route) { saveState = true }
                            }
                        },
                        icon = destination.icon,
                        label = { Text(destination.label) },
                    )
                }
            }
        },
    ) { padding ->
        NavHost(
            navController = navController,
            startDestination = AppDestination.Studio.route,
            modifier = Modifier.padding(padding),
            enterTransition = {
                val direction = if (destinationIndex(targetState.destination.route) >= destinationIndex(initialState.destination.route)) {
                    AnimatedContentTransitionScope.SlideDirection.Start
                } else {
                    AnimatedContentTransitionScope.SlideDirection.End
                }
                slideIntoContainer(direction, animationSpec = tween(260))
            },
            exitTransition = {
                val direction = if (destinationIndex(targetState.destination.route) >= destinationIndex(initialState.destination.route)) {
                    AnimatedContentTransitionScope.SlideDirection.Start
                } else {
                    AnimatedContentTransitionScope.SlideDirection.End
                }
                slideOutOfContainer(direction, animationSpec = tween(260))
            },
            popEnterTransition = {
                slideIntoContainer(AnimatedContentTransitionScope.SlideDirection.End, animationSpec = tween(260))
            },
            popExitTransition = {
                slideOutOfContainer(AnimatedContentTransitionScope.SlideDirection.End, animationSpec = tween(260))
            },
        ) {
            composable(AppDestination.Studio.route) {
                StudioScreen(viewModel)
            }
            composable(AppDestination.Voices.route) {
                VoicesScreen(viewModel)
            }
            composable(AppDestination.History.route) {
                HistoryScreen(viewModel)
            }
            composable(AppDestination.Settings.route) {
                SettingsScreen(viewModel)
            }
        }
    }
}

private fun destinationIndex(route: String?): Int =
    appDestinations.indexOfFirst { it.route == route }.takeIf { it >= 0 } ?: 0

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun StudioScreen(viewModel: MainViewModel) {
    val state by viewModel.uiState.collectAsState()
    val voices by viewModel.voices.collectAsState()
    var showVoicePicker by remember { mutableStateOf(false) }
    val wavPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri -> uri?.let { viewModel.importIclFile(it, false) } }
    val txtPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri -> uri?.let { viewModel.importIclFile(it, true) } }
    val selectedVoiceName = voices.firstOrNull { it.voiceId == state.selectedVoiceId }?.name ?: "Default Voice"

    if (showVoicePicker) {
        VoicePickerSheet(
            voices = voices,
            selectedVoiceId = state.selectedVoiceId,
            onDismiss = { showVoicePicker = false },
            onVoiceSelected = { voiceId ->
                viewModel.selectVoice(voiceId)
                showVoicePicker = false
            },
        )
    }

    Box(Modifier.fillMaxSize()) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(16.dp)
                .padding(bottom = 88.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Text("Text to speech", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold)
            state.error?.let { error ->
                Text(error, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodyMedium)
            }
            ComposerPanel(
                state = state,
                selectedVoiceName = selectedVoiceName,
                onTextChange = viewModel::updateText,
                onVoicePickerClick = { if (!state.busy) showVoicePicker = true },
                onLanguageChange = viewModel::updateLanguage,
            )
            ElevatedCard {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("VoiceStudio A1 / Full ICL", style = MaterialTheme.typography.titleMedium)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        FilterChip(selected = !state.useIcl, onClick = { viewModel.setIcl(false) }, enabled = !state.busy, label = { Text("Default / embedding") })
                        FilterChip(selected = state.useIcl, onClick = { viewModel.setIcl(true) }, enabled = !state.busy, label = { Text("Full ICL") })
                    }
                    if (state.useIcl) {
                        OutlinedButton(onClick = { wavPicker.launch(arrayOf("audio/*", "application/octet-stream")) }, enabled = !state.busy) { Text(if (state.iclWav == null) "Import WAV" else "Replace WAV (imported)") }
                        OutlinedButton(onClick = { txtPicker.launch(arrayOf("text/*", "application/octet-stream")) }, enabled = !state.busy) { Text("Import reference TXT") }
                        OutlinedTextField(value = state.iclText, onValueChange = viewModel::setIclText, enabled = !state.busy, modifier = Modifier.fillMaxWidth(), label = { Text("Exact reference transcript") })
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf("D1", "D4", "CUSTOM").forEach { profile ->
                            FilterChip(selected = state.samplingProfile == profile, onClick = { viewModel.setProfile(profile) }, enabled = !state.busy, label = { Text(profile) })
                        }
                    }
                    listOf("temperature" to state.temperatureText, "top_k" to state.topKText,
                        "top_p" to state.topPText, "repetition_penalty" to state.repetitionText,
                        "seed" to state.seedText, "max_audio_tokens" to state.audioTokensText).forEach { (key, value) ->
                        OutlinedTextField(value = value, onValueChange = { viewModel.setSampling(key, it) }, enabled = !state.busy,
                            modifier = Modifier.fillMaxWidth(), singleLine = true, label = { Text(key) })
                    }
                    Text("Buffered C++ synthesis. Temperature 0 = greedy. Audio token limit is not PyTorch max_new_tokens. Presets are experimental mappings.")
                }
            }
            if ((state.busy && !state.downloading) || state.sampleCount > 0) {
                ResultPanel(
                    state = state,
                    onPlay = viewModel::playAudio,
                    onStop = viewModel::stopAudio,
                )
            }
        }

        Surface(
            tonalElevation = 4.dp,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth(),
        ) {
            Button(
                onClick = viewModel::synthesize,
                enabled = state.modelReady && state.text.isNotBlank() && !state.busy,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp)
                    .height(52.dp),
            ) {
                Icon(Icons.AutoMirrored.Filled.VolumeUp, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(8.dp))
                Text(if (state.busy && !state.downloading) "Generating..." else "Generate")
            }
        }
    }
}

@Composable
private fun VoicesScreen(viewModel: MainViewModel) {
    val state by viewModel.uiState.collectAsState()
    val voices by viewModel.voices.collectAsState()
    val recorderState by viewModel.recorderState.collectAsState()
    val context = LocalContext.current
    var voiceName by remember { mutableStateOf("") }
    var hasPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED,
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        hasPermission = granted
        if (granted) viewModel.startVoiceRecording()
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        ElevatedCard(colors = CardDefaults.elevatedCardColors(containerColor = MaterialTheme.colorScheme.surface)) {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Icon(Icons.Default.Mic, contentDescription = null)
                    Text("New Voice", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                }
                OutlinedTextField(
                    value = voiceName,
                    onValueChange = { voiceName = it },
                    modifier = Modifier.fillMaxWidth(),
                    singleLine = true,
                    label = { Text("Name") },
                )
                if (recorderState.isRecording) {
                    LinearProgressIndicator(
                        progress = { recorderState.level.coerceIn(0f, 1f) },
                        modifier = Modifier.fillMaxWidth(),
                    )
                    Text("Recording ${formatDuration(recorderState.elapsedMillis)}", style = MaterialTheme.typography.bodySmall)
                }
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Button(
                        onClick = {
                            if (recorderState.isRecording) {
                                viewModel.stopVoiceRecordingAndCreate(voiceName)
                                voiceName = ""
                            } else if (hasPermission) {
                                viewModel.startVoiceRecording()
                            } else {
                                permissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
                            }
                        },
                        enabled = !state.busy || recorderState.isRecording,
                        modifier = Modifier.weight(1f),
                    ) {
                        Icon(if (recorderState.isRecording) Icons.Default.Stop else Icons.Default.Mic, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(8.dp))
                        Text(if (recorderState.isRecording) "Stop & Create" else "Record")
                    }
                    OutlinedButton(
                        onClick = viewModel::cancelVoiceRecording,
                        enabled = recorderState.isRecording,
                        modifier = Modifier.weight(1f),
                    ) {
                        Text("Cancel")
                    }
                }
                if (state.supportsCloning == false) {
                    Text(
                        "The current model does not expose voice cloning capabilities.",
                        color = MaterialTheme.colorScheme.error,
                        style = MaterialTheme.typography.bodyMedium,
                    )
                }
            }
        }

        ElevatedCard(colors = CardDefaults.elevatedCardColors(containerColor = MaterialTheme.colorScheme.surface)) {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("Voices", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                if (voices.isEmpty()) {
                    Text("No saved voices yet.", color = MaterialTheme.colorScheme.onSurfaceVariant)
                } else {
                    voices.forEach { voice ->
                        VoiceRow(
                            voice = voice,
                            selected = state.selectedVoiceId == voice.voiceId,
                            onSelect = { viewModel.selectVoice(voice.voiceId) },
                            onDelete = { viewModel.deleteVoice(voice) },
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun HistoryScreen(viewModel: MainViewModel) {
    val state by viewModel.uiState.collectAsState()
    val generations by viewModel.generations.collectAsState()
    var pendingExport by remember { mutableStateOf<GenerationEntity?>(null) }
    val exportLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("audio/wav"),
    ) { uri ->
        val generation = pendingExport
        pendingExport = null
        if (uri != null && generation != null) {
            viewModel.exportGenerationToUri(generation, uri)
        }
    }
    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        if (generations.isEmpty()) {
            item {
                Text("No generated audio yet.", color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        items(generations, key = { it.generationId }) { generation ->
            val isPlayingThis = state.playing && state.playingGenerationId == generation.generationId
            var menuExpanded by remember(generation.generationId) { mutableStateOf(false) }
            ElevatedCard(colors = CardDefaults.elevatedCardColors(containerColor = MaterialTheme.colorScheme.surface)) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(14.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text(generation.text, maxLines = 2, overflow = TextOverflow.Ellipsis)
                        Text(
                            "${generation.voiceName} · ${formatSeconds(generation.sampleCount.toDouble() / generation.sampleRate.coerceAtLeast(1))} · ${formatDate(generation.createdAt)}",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Button(
                        onClick = {
                            if (isPlayingThis) {
                                viewModel.stopAudio()
                            } else {
                                viewModel.playGeneration(generation.generationId)
                            }
                        },
                    ) {
                        Icon(
                            if (isPlayingThis) Icons.Default.Stop else Icons.Default.PlayArrow,
                            contentDescription = null,
                            modifier = Modifier.size(18.dp),
                        )
                        Spacer(Modifier.width(6.dp))
                        Text(if (isPlayingThis) "Stop" else "Play")
                    }
                    Box {
                        IconButton(onClick = { menuExpanded = true }) {
                            Icon(Icons.Default.MoreVert, contentDescription = "More")
                        }
                        DropdownMenu(expanded = menuExpanded, onDismissRequest = { menuExpanded = false }) {
                            DropdownMenuItem(
                                text = { Text("Export") },
                                leadingIcon = { Icon(Icons.Default.Download, contentDescription = null) },
                                onClick = {
                                    menuExpanded = false
                                    pendingExport = generation
                                    exportLauncher.launch(viewModel.suggestedExportFileName(generation))
                                },
                            )
                            DropdownMenuItem(
                                text = { Text("Delete") },
                                leadingIcon = { Icon(Icons.Default.Delete, contentDescription = null) },
                                onClick = {
                                    menuExpanded = false
                                    viewModel.deleteGeneration(generation)
                                },
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun SettingsScreen(viewModel: MainViewModel) {
    val state by viewModel.uiState.collectAsState()
    val backupLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) {
        uri -> if (uri != null) viewModel.backupModel(uri)
    }
    val restoreLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        uri -> if (uri != null) viewModel.restoreModel(uri)
    }
    val sessionBackupLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) {
        uri -> if (uri != null) viewModel.backupSession(uri)
    }
    val sessionRestoreLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        uri -> if (uri != null) viewModel.restoreSessionBackup(uri)
    }
    val referenceAuditLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/json")) {
        uri -> if (uri != null) viewModel.exportReferenceEncoding(uri)
    }
    val auditLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/json")) {
        uri -> if (uri != null) viewModel.exportModelAudit(uri)
    }
    val policyContext = LocalContext.current.applicationContext
    val policyPrefs = remember(policyContext) {
        policyContext.getSharedPreferences("voicestudio_vulkan_policy", android.content.Context.MODE_PRIVATE)
    }
    var nextGpuMode by remember { mutableStateOf(policyPrefs.getString("next_mode", "standard") ?: "standard") }
    var policySaveError by remember { mutableStateOf(false) }
    var section by androidx.compose.runtime.saveable.rememberSaveable { mutableStateOf("Performance") }
    var advanced by androidx.compose.runtime.saveable.rememberSaveable { mutableStateOf(false) }
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            for (tab in listOf("Models", "Performance", "Maintenance", "Worker")) {
                FilterChip(selected = section == tab, onClick = { section = tab }, label = { Text(tab) })
            }
        }
        when (section) {
            "Worker" -> P3WorkerPanel()
            "Models" -> {
        ModelPanel(
            state = state,
            onDownload = viewModel::downloadModel,
            onModelChange = viewModel::selectModel,
            onLoad = viewModel::loadModel,
        )
        RuntimePanel(
            state = state,
            onCpuThreadsChange = viewModel::updateCpuThreads,
            onBackendChange = viewModel::selectBackend,
        )
            }
            "Performance" -> {
                ElevatedCard(Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("Latest decoder test", style = MaterialTheme.typography.titleMedium)
                        Text(state.decoderTestName.ifBlank { "No test yet" })
                        val statusLabel = when (state.decoderTestState) {
                            "RUNNING" -> "RUNNING · 正在测试"
                            "SUCCESS" -> "SUCCESS · 测试成功"
                            "FAILED" -> "FAILED · 测试失败"
                            "INTERRUPTED" -> "INTERRUPTED · 测试中断"
                            else -> "IDLE · 等待测试"
                        }
                        val statusColor = when (state.decoderTestState) {
                            "FAILED", "INTERRUPTED" -> MaterialTheme.colorScheme.error
                            "SUCCESS", "RUNNING" -> MaterialTheme.colorScheme.primary
                            else -> MaterialTheme.colorScheme.onSurfaceVariant
                        }
                        Text(statusLabel, color = statusColor, style = MaterialTheme.typography.headlineSmall)
                        val seconds = state.decoderTestElapsedMillis / 1000
                        Text("Elapsed / 耗时: %02d:%02d".format(seconds / 60, seconds % 60))
                        if (state.decoderTestState == "RUNNING") {
                            val stage = state.decoderTestStage
                            Text(when {
                                stage.contains("GRAPH_COMPUTE_BEGIN") -> "GPU/CPU graph executing · 计算图执行中"
                                stage.contains("GRAPH_COMPUTE_END") -> "Graph returned · 计算图已返回"
                                stage.contains("ALLOC") -> "Allocating buffers · 分配缓冲区"
                                stage.contains("UPLOAD") -> "Uploading inputs · 上传输入"
                                else -> "Preparing / processing · 准备或处理中"
                            })
                            LinearProgressIndicator(Modifier.fillMaxWidth())
                        }
                        if (state.decoderTestMessage.isNotBlank()) Text(state.decoderTestMessage)
                        if (state.decoderTestState != "IDLE" && state.decoderTestState != "RUNNING") {
                            val lines = state.decoderTestMetrics.lines()
                            val bench = lines.lastOrNull { it.startsWith("A221_DECODER_BENCHMARK ") }.orEmpty()
                            val gate = lines.lastOrNull { it.startsWith("A222_WAVE_GATE ") }.orEmpty()
                            val graph = lines.lastOrNull { it.startsWith("A221_DECODER_GRAPH ") }.orEmpty()
                            fun metric(line: String, key: String): String? = line.split(' ').firstOrNull { it.startsWith("$key=") }?.substringAfter('=')
                            val millis = metric(bench, "wall_ms")?.toLongOrNull()
                            Text("Decoder / 解码耗时: " + (millis?.let { "%.3f s".format(it / 1000.0) } ?: "Unconfirmed"))
                            Text("Samples / 采样数: " + (metric(bench, "samples") ?: "Unconfirmed"))
                            Text("Waveform / 波形检查: " + (metric(gate, "status") ?: "Not verified"))
                            if (graph.isNotBlank() && advanced) Text(graph, style = MaterialTheme.typography.bodySmall)
                        }
                    }
                }
        ElevatedCard(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("Vulkan mode / GPU 模式", style = MaterialTheme.typography.titleMedium)
                Text("Active / 当前: ${VulkanPolicyApplication.activeMode}")
                Text("Next launch / 下次启动: $nextGpuMode")
                for ((mode, label) in listOf("standard" to "Standard GPU", "compatible" to "Compatible GPU (no COOPMAT)", "synchronous" to "Synchronous GPU")) {
                    FilterChip(selected = nextGpuMode == mode,
                        enabled = !state.busy && !state.downloading,
                        onClick = {
                            policySaveError = !policyPrefs.edit().putString("next_mode", mode).commit()
                            if (!policySaveError) nextGpuMode = mode
                        }, label = { Text(label) })
                }
                if (policySaveError) Text("Could not save GPU mode", color = MaterialTheme.colorScheme.error)
                if (nextGpuMode != VulkanPolicyApplication.activeMode)
                    Text("Force stop app in Android Settings, then reopen / 请在系统设置中强行停止应用后重新打开", color = MaterialTheme.colorScheme.primary)
            }
        }
        Text("Build: ${BuildConfig.VERSION_NAME}", style = MaterialTheme.typography.bodySmall)
        OutlinedButton(onClick = viewModel::benchmarkDecoderGraphHandoff,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Experimental GPU Graph A to B") }
        OutlinedButton(onClick = viewModel::benchmarkDecoderGraphHandoffDeep,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Experimental GPU Graph A to B - Deep Audit") }
        OutlinedButton(onClick = viewModel::benchmarkDecoderConcatPrefix,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Experimental GPU DEC0 CONCAT") }
        OutlinedButton(onClick = viewModel::benchmarkDecoderPrefix,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Experimental GPU DEC0 prefix only") }
        OutlinedButton(onClick = viewModel::benchmarkDecoderChunkedDec0,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Experimental GPU chunked DEC0") }
        OutlinedButton(onClick = viewModel::benchmarkDecoderGpuStaged,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Experimental GPU staged execution") }
        OutlinedButton(onClick = viewModel::benchmarkDecoderMarkWeights,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Experimental GPU weight placement") }
        OutlinedButton(
            onClick = { auditLauncher.launch("voicestudio-model-audit.json") },
            enabled = state.modelReady && !state.busy && !state.downloading,
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Export model + voice diagnostics") }
        OutlinedButton(onClick = viewModel::benchmarkDecoderCpu,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Benchmark Decoder CPU") }
        OutlinedButton(onClick = viewModel::benchmarkDecoderVulkan,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Benchmark Decoder Vulkan") }
        Text("A2.21 CPU phase threads (0 = Auto)")
        OutlinedButton(
            onClick = { viewModel.updatePhaseThreads((state.generationThreads + 1) % 9, state.decoderThreads) },
            enabled = !state.busy && !state.downloading,
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Generation Threads: " + if (state.generationThreads == 0) "Auto" else state.generationThreads.toString()) }
        OutlinedButton(
            onClick = { viewModel.updatePhaseThreads(state.generationThreads, (state.decoderThreads + 1) % 9) },
            enabled = !state.busy && !state.downloading,
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Decoder Threads: " + if (state.decoderThreads == 0) "Auto" else state.decoderThreads.toString()) }
        OutlinedButton(onClick = { viewModel.updatePhaseThreads(2, 6) },
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Experimental 2 + 6") }
        OutlinedButton(onClick = { viewModel.updatePhaseThreads(0, 0) },
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Restore Auto") }
                OutlinedButton(onClick = { advanced = !advanced }, modifier = Modifier.fillMaxWidth()) {
                    Text(if (advanced) "Hide advanced diagnostics" else "Show advanced diagnostics")
                }
                if (advanced) {
        Text("A2.30.5 Predictor profile and experimental optimizations")
         OutlinedButton(onClick = viewModel::restoreValidatedPredictorProfile,
             enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Restore validated Predictor profile") }
        OutlinedButton(
            onClick = { viewModel.updatePredictorThreads((state.predictorThreads + 1) % 9) },
            enabled = !state.busy && !state.downloading,
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Predictor Threads: " + if (state.predictorThreads == 0) "Auto" else state.predictorThreads.toString()) }
        for (key in listOf("QKV", "FFN", "SOFTMAX", "CPU_QKV", "CPU_FFN", "GRAPH_REUSE", "CPU_VIEW_ELISION", "NUMERIC_AUDIT")) {
            OutlinedButton(
                onClick = { viewModel.togglePredictorFusion(key) },
                enabled = !state.busy && !state.downloading,
                modifier = Modifier.fillMaxWidth(),
            ) { Text("$key: " + if (key in state.predictorFusions) "ON" else "OFF") }
        }
        Text("Changing an option unloads the model. Load again before generating.")
        OutlinedButton(
            onClick = { referenceAuditLauncher.launch("voicestudio-reference-encoding.json") },
            enabled = state.modelReady && !state.busy && !state.downloading && state.iclWav != null && state.iclText.isNotBlank(),
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Export independent reference encoding") }
        val referenceAuditBlocked = when {
            state.downloading -> "Model download in progress"
            state.busy -> "Engine is busy"
            !state.modelReady -> "Load the model first"
            state.iclWav == null -> "Select reference audio first"
            state.iclText.isBlank() -> "Enter the reference transcript first"
            else -> null
        }
        referenceAuditBlocked?.let { Text(it) }
        OutlinedButton(onClick = viewModel::runTalkerProbe,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Run 3-frame transformer probe (selected backend)") }
        OutlinedButton(onClick = viewModel::benchmarkDecoderCpuMatmul,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Experimental CPU MUL_MAT") }
        OutlinedButton(onClick = viewModel::benchmarkDecoderCpuIm2col,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Experimental CPU IM2COL") }
        OutlinedButton(onClick = viewModel::benchmarkDecoderCpuTranspose,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Experimental CPU CONV_TRANSPOSE_1D") }
        OutlinedButton(onClick = viewModel::benchmarkDecoderSkipCopy,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Experimental skip latent copy") }
        OutlinedButton(onClick = viewModel::profileDecoderVulkan,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Profile Decoder Vulkan (deep)") }
        OutlinedButton(onClick = viewModel::probeInterruptedCodecCpu,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Test saved codec on CPU (reference)") }
        OutlinedButton(onClick = viewModel::probeInterruptedCodecVulkan,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Test saved codec on Vulkan (experimental)") }
        OutlinedButton(onClick = { viewModel.playCodecProbe(true) },
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Listen to CPU probe") }
        OutlinedButton(onClick = { viewModel.playCodecProbe(false) },
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Listen to Vulkan probe") }
        OutlinedButton(onClick = viewModel::stopAudio,
            enabled = state.playing, modifier = Modifier.fillMaxWidth()) { Text("Stop playback") }
                }
            }
            else -> {
        OutlinedButton(
            onClick = { backupLauncher.launch("voicestudio-model-backup.zip") },
            enabled = state.modelReady && !state.busy && !state.downloading,
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Back up models locally") }
        OutlinedButton(
            onClick = { restoreLauncher.launch(arrayOf("application/zip", "application/octet-stream")) },
            enabled = !state.busy && !state.downloading,
            modifier = Modifier.fillMaxWidth(),
        ) { Text("Restore models from backup") }
        OutlinedButton(onClick = viewModel::recoverInterruptedAudio,
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Recover interrupted audio on CPU") }
        OutlinedButton(onClick = { sessionBackupLauncher.launch("voicestudio-session.zip") },
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Back up settings + reference audio") }
        OutlinedButton(onClick = { sessionRestoreLauncher.launch(arrayOf("application/zip", "application/octet-stream")) },
            enabled = !state.busy && !state.downloading, modifier = Modifier.fillMaxWidth()) { Text("Restore settings + reference audio") }
            }
        }
        if (state.busy && state.decoderTestState != "RUNNING") Text(state.status)
        if (state.decoderTestState != "FAILED") state.error?.let { Text(it) }
    }
}

@Composable
private fun ComposerPanel(
    state: QwenTtsUiState,
    selectedVoiceName: String,
    onTextChange: (String) -> Unit,
    onVoicePickerClick: () -> Unit,
    onLanguageChange: (Int) -> Unit,
) {
    ElevatedCard(colors = CardDefaults.elevatedCardColors(containerColor = MaterialTheme.colorScheme.surface)) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            OutlinedTextField(
                value = state.text,
                onValueChange = onTextChange,
                modifier = Modifier.fillMaxWidth(),
                minLines = 6,
                maxLines = 10,
                keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Sentences),
                label = { Text("Text") },
            )
            OutlinedButton(
                onClick = onVoicePickerClick,
                enabled = !state.busy,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Icon(Icons.Default.RecordVoiceOver, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(8.dp))
                Column(Modifier.weight(1f), horizontalAlignment = Alignment.Start) {
                    Text("Voice", style = MaterialTheme.typography.labelMedium)
                    Text(selectedVoiceName, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
            }
            LanguageDropdown(
                selectedLanguageId = state.selectedLanguageId,
                enabled = !state.busy,
                onLanguageChange = onLanguageChange,
            )
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun VoicePickerSheet(
    voices: List<VoiceProfileEntity>,
    selectedVoiceId: String?,
    onDismiss: () -> Unit,
    onVoiceSelected: (String?) -> Unit,
) {
    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 20.dp)
                .padding(bottom = 28.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text("Choose voice", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
            VoicePickerItem(
                title = "Default Voice",
                subtitle = "Use the built-in speaker",
                selected = selectedVoiceId == null,
                onClick = { onVoiceSelected(null) },
            )
            voices.forEach { voice ->
                VoicePickerItem(
                    title = voice.name,
                    subtitle = "${formatDuration(voice.durationMillis)} reference",
                    selected = selectedVoiceId == voice.voiceId,
                    onClick = { onVoiceSelected(voice.voiceId) },
                )
            }
        }
    }
}

@Composable
private fun VoicePickerItem(
    title: String,
    subtitle: String,
    selected: Boolean,
    onClick: () -> Unit,
) {
    OutlinedButton(onClick = onClick, modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.weight(1f), horizontalAlignment = Alignment.Start) {
            Text(title, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text(subtitle, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        if (selected) {
            Icon(Icons.Default.RecordVoiceOver, contentDescription = "Selected", modifier = Modifier.size(18.dp))
        }
    }
}

@Composable
private fun VoiceRow(
    voice: VoiceProfileEntity,
    selected: Boolean,
    onSelect: () -> Unit,
    onDelete: () -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        FilterChip(selected = selected, onClick = onSelect, label = { Text(if (selected) "Active" else "Use") })
        Column(Modifier.weight(1f)) {
            Text(voice.name, fontWeight = FontWeight.Medium, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text(
                "${formatDuration(voice.durationMillis)} reference · ${formatDate(voice.createdAt)}",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        IconButton(onClick = onDelete) {
            Icon(Icons.Default.Delete, contentDescription = "Delete")
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun LanguageDropdown(
    selectedLanguageId: Int,
    enabled: Boolean,
    onLanguageChange: (Int) -> Unit,
) {
    var expanded by remember { mutableStateOf(false) }
    val selected = languageOptions.firstOrNull { it.id == selectedLanguageId } ?: languageOptions.first()

    ExposedDropdownMenuBox(expanded = expanded, onExpandedChange = { if (enabled) expanded = it }) {
        OutlinedTextField(
            value = selected.label,
            onValueChange = {},
            readOnly = true,
            enabled = enabled,
            modifier = Modifier
                .menuAnchor()
                .fillMaxWidth(),
            label = { Text("Language") },
            trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = expanded) },
        )
        ExposedDropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            languageOptions.forEach { option ->
                DropdownMenuItem(
                    text = { Text(option.label) },
                    onClick = {
                        expanded = false
                        onLanguageChange(option.id)
                    },
                )
            }
        }
    }
}

@Composable
private fun ModelPanel(
    state: QwenTtsUiState,
    onModelChange: (String) -> Unit,
    onDownload: () -> Unit,
    onLoad: () -> Unit,
) {
    val selectedVariant = QwenModel.variantById(state.selectedModelId)
    ElevatedCard(colors = CardDefaults.elevatedCardColors(containerColor = MaterialTheme.colorScheme.surface)) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Default.GraphicEq, contentDescription = null)
                Spacer(Modifier.width(10.dp))
                Column(Modifier.weight(1f)) {
                    Text(selectedVariant.displayName, style = MaterialTheme.typography.titleMedium)
                    Text(
                        "${formatBytes(selectedVariant.totalBytes)} model package",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                AssistChip(onClick = {}, label = { Text(if (state.modelReady) "Ready" else "Missing") })
            }

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                QwenModel.variants.forEach { variant ->
                    FilterChip(selected = state.selectedModelId == variant.id,
                        onClick = { onModelChange(variant.id) },
                        enabled = !state.busy && !state.downloading,
                        label = { Text(variant.label) })
                }
            }
            if (selectedVariant.id == "f16" && !state.modelReady) {
                Text("Download FP16 directly; interrupted downloads can be resumed. ZIP import remains available.")
            }
            if (state.downloading) {
                LinearProgressIndicator(progress = { state.downloadProgress.coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())
                Text("${formatBytes(state.downloadBytes)} / ${formatBytes(state.downloadTotalBytes)}", style = MaterialTheme.typography.bodySmall)
            }

            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                Button(
                    onClick = onDownload,
                    enabled = !state.busy && !state.modelReady,
                    modifier = Modifier.weight(1f),
                ) {
                    Icon(Icons.Default.Download, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(8.dp))
                    Text(if (state.modelReady) "Model ready" else "Download / resume")
                }
                OutlinedButton(
                    onClick = onLoad,
                    enabled = state.modelReady && !state.loaded && !state.busy,
                    modifier = Modifier.weight(1f),
                ) {
                    Text(if (state.loaded) "Loaded" else "Load")
                }
            }
        }
    }
}

@Composable
private fun RuntimePanel(
    state: QwenTtsUiState,
    onCpuThreadsChange: (Int) -> Unit,
    onBackendChange: (String) -> Unit,
) {
    ElevatedCard(colors = CardDefaults.elevatedCardColors(containerColor = MaterialTheme.colorScheme.surface)) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                Icon(Icons.Default.Tune, contentDescription = null)
                Text("Performance", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            }
            Text(
                "Active backend: " + (state.activeBackendName ?: "Not loaded"),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                backendOptions.forEach { option ->
                    FilterChip(selected = state.selectedBackendId == option.id,
                        onClick = { onBackendChange(option.id) },
                        enabled = !state.busy && !state.downloading,
                        label = { Text(option.label) })
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(4, 6).forEach { threads ->
                    FilterChip(
                        selected = state.selectedCpuThreads == threads,
                        onClick = { onCpuThreadsChange(threads) },
                        enabled = !state.busy,
                        label = { Text("$threads threads") },
                    )
                }
            }
        }
    }
}

@Composable
private fun ResultPanel(state: QwenTtsUiState, onPlay: () -> Unit, onStop: () -> Unit) {
    ElevatedCard(colors = CardDefaults.elevatedCardColors(containerColor = MaterialTheme.colorScheme.surface)) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            if (state.busy && !state.downloading) {
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                GenerationStats(state)
            } else {
                if (state.sampleCount > 0 && state.sampleRate > 0) {
                    Text(
                        "Audio ${formatSeconds(state.sampleCount.toDouble() / state.sampleRate.toDouble())} · generated in ${formatDuration(state.synthesisMillis)}",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Button(
                    onClick = { if (state.playing) onStop() else onPlay() },
                    enabled = state.sampleCount > 0,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(52.dp),
                ) {
                    Icon(
                        if (state.playing) Icons.Default.Stop else Icons.Default.PlayArrow,
                        contentDescription = null,
                        modifier = Modifier.size(18.dp),
                    )
                    Spacer(Modifier.width(8.dp))
                    Text(if (state.playing) "Stop" else "Play")
                }
            }
        }
    }
}

@Composable
private fun GenerationStats(state: QwenTtsUiState) {
    val generatedAudioSeconds = state.synthesisFrames * 0.08
    val remainingMillis = state.estimatedSynthesisMillis
        ?.minus(state.operationElapsedMillis)
        ?.coerceAtLeast(0L)

    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(
            "Elapsed ${formatDuration(state.operationElapsedMillis)}",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        if (state.synthesisFrames > 0) {
            Text(
                "Audio so far ~${formatSeconds(generatedAudioSeconds)}",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        if (remainingMillis != null && state.estimateSampleCount >= 3) {
            Text(
                "Estimated remaining ${formatDuration(remainingMillis)}",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

private data class WavData(val samples: FloatArray, val sampleRate: Int)

private fun readWav(path: String): WavData {
    val bytes = File(path).readBytes()
    require(bytes.size > 44) { "WAV file is empty" }
    fun intLe(offset: Int): Int =
        (bytes[offset].toInt() and 0xff) or
            ((bytes[offset + 1].toInt() and 0xff) shl 8) or
            ((bytes[offset + 2].toInt() and 0xff) shl 16) or
            ((bytes[offset + 3].toInt() and 0xff) shl 24)
    fun shortLe(offset: Int): Int =
        (bytes[offset].toInt() and 0xff) or ((bytes[offset + 1].toInt() and 0xff) shl 8)

    var cursor = 12
    var sampleRate = 24_000
    var channels = 1
    var bits = 16
    var dataOffset = -1
    var dataSize = 0
    while (cursor + 8 <= bytes.size) {
        val id = String(bytes, cursor, 4, Charsets.US_ASCII)
        val size = intLe(cursor + 4)
        val payload = cursor + 8
        when (id) {
            "fmt " -> {
                channels = shortLe(payload + 2).coerceAtLeast(1)
                sampleRate = intLe(payload + 4)
                bits = shortLe(payload + 14)
            }
            "data" -> {
                dataOffset = payload
                dataSize = size
                break
            }
        }
        cursor = payload + size
    }
    require(dataOffset >= 0 && bits == 16) { "Only PCM16 WAV history items are supported" }
    val frameBytes = channels * 2
    val frameCount = dataSize / frameBytes
    val samples = FloatArray(frameCount)
    var offset = dataOffset
    for (i in 0 until frameCount) {
        var sum = 0f
        for (channel in 0 until channels) {
            val value = ((bytes[offset + 1].toInt() shl 8) or (bytes[offset].toInt() and 0xff)).toShort()
            sum += value / 32768f
            offset += 2
        }
        samples[i] = sum / channels
    }
    return WavData(samples, sampleRate)
}

private fun formatBytes(bytes: Long): String {
    if (bytes < 1024L) return "$bytes B"
    val units = arrayOf("KB", "MB", "GB", "TB")
    var value = bytes.toDouble() / 1024.0
    var unitIndex = 0
    while (value >= 1024.0 && unitIndex < units.lastIndex) {
        value /= 1024.0
        unitIndex += 1
    }
    return "%.1f %s".format(value, units[unitIndex])
}

private fun formatDuration(milliseconds: Long): String {
    val totalSeconds = (milliseconds / 1000L).coerceAtLeast(0L)
    val minutes = totalSeconds / 60L
    val seconds = totalSeconds % 60L
    return if (minutes > 0L) "%d:%02d".format(Locale.US, minutes, seconds) else "%ds".format(Locale.US, seconds)
}

private fun formatSeconds(seconds: Double): String =
    "%.1fs".format(Locale.US, seconds.coerceAtLeast(0.0))

private fun formatDate(epochMillis: Long): String {
    val date = java.text.SimpleDateFormat("dd.MM. HH:mm", Locale.getDefault())
    return date.format(java.util.Date(epochMillis))
}

private fun backendOptionById(id: String): BackendOption =
    backendOptions.firstOrNull { it.id == id } ?: defaultBackendOption

private fun OutputStream.writeAscii(value: String) {
    write(value.toByteArray(Charsets.US_ASCII))
}

private fun OutputStream.writeIntLe(value: Int) {
    write(value and 0xff)
    write((value shr 8) and 0xff)
    write((value shr 16) and 0xff)
    write((value shr 24) and 0xff)
}

private fun OutputStream.writeShortLe(value: Int) {
    write(value and 0xff)
    write((value shr 8) and 0xff)
}

/** Compact, persistent Worker controls. Connection credentials are saved encrypted. */
@Composable
private fun P3WorkerPanel() {
    val context = LocalContext.current
    val saved = remember(context) { com.qwen.tts.studio.p3.P3WorkerSettings.load(context) }
    var url by remember { mutableStateOf(saved.url) }
    var tokenInput by remember { mutableStateOf("") }
    var enabled by remember { mutableStateOf(saved.enabled) }
    var autoStart by remember { mutableStateOf(saved.autoStart) }
    var showSettings by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf("") }
    val live by com.qwen.tts.studio.p3.P3WorkerStatus.state.collectAsState()
    var bootRestoreInfo by remember { mutableStateOf("") }
    LaunchedEffect(Unit) {
        val prefs = context.getSharedPreferences("p3_worker_settings", android.content.Context.MODE_PRIVATE)
        val status = prefs.getString("last_boot_restore_status", "").orEmpty()
        val detail = prefs.getString("last_boot_restore_detail", "").orEmpty()
        val epoch = prefs.getLong("last_boot_restore_epoch", 0L)
        if (epoch > 0L) {
            bootRestoreInfo = "上次开机恢复：$status" + if (detail.isNotBlank()) "（$detail）" else ""
        }
    }
    val scope = androidx.compose.runtime.rememberCoroutineScope()
    val service = com.qwen.tts.studio.p3.P3HealthService::class.java
    val actions = com.qwen.tts.studio.p3.P3HealthService.Companion

    val startWorker: () -> Unit = {
        scope.launch {
            try {
                val current = com.qwen.tts.studio.p3.P3WorkerSettings.load(context)
                require(current.token.isNotBlank()) { "请先在连接设置中保存总控 Token" }
                val fingerprint = if (current.fingerprint.matches(Regex("[0-9a-f]{64}"))) {
                    current.fingerprint
                } else {
                    withContext(Dispatchers.IO) {
                        com.qwen.tts.studio.p3.P3ModelFingerprint.calculate(context)
                    }
                }
                com.qwen.tts.studio.p3.P3WorkerSettings.saveConnection(
                    context, current.url, current.nodeId, current.token, fingerprint
                )
                com.qwen.tts.studio.p3.P3WorkerSettings.setEnabled(context, true)
                enabled = true
                val intent = android.content.Intent(context, service)
                    .setAction(actions.ACTION_PRODUCTION_START)
                    .putExtra(actions.EXTRA_URL, current.url)
                    .putExtra(actions.EXTRA_TOKEN, current.token)
                    .putExtra(actions.EXTRA_NODE, current.nodeId)
                    .putExtra(actions.EXTRA_FINGERPRINT, fingerprint)
                ContextCompat.startForegroundService(context, intent)
                message = "Worker 已启动，正在连接总控。"
            } catch (e: Exception) {
                enabled = false
                message = "启动失败：" + (e.message ?: e.javaClass.simpleName)
            }
        }
    }

    val batteryOptimizationLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) {
        val power = context.getSystemService(android.os.PowerManager::class.java)
        if (!power.isIgnoringBatteryOptimizations(context.packageName)) {
            message = "系统电池优化仍开启；将尝试启动，但息屏后台运行可能受限。"
        }
        startWorker()
    }

    val continueStart: () -> Unit = {
        val power = context.getSystemService(android.os.PowerManager::class.java)
        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.M &&
            !power.isIgnoringBatteryOptimizations(context.packageName)) {
            try {
                batteryOptimizationLauncher.launch(
                    android.content.Intent(android.provider.Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS)
                        .setData(Uri.parse("package:${context.packageName}"))
                )
            } catch (e: Exception) {
                message = "无法打开电池优化设置，请在系统设置中将 VoiceStudio Worker 设为不优化。"
                startWorker()
            }
        } else startWorker()
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (!granted) message = "通知权限未允许，状态栏图标可能无法显示。"
        continueStart()
    }

    fun requestStart() {
        val current = com.qwen.tts.studio.p3.P3WorkerSettings.load(context)
        if (current.token.isBlank()) {
            showSettings = true
            message = "首次使用，请保存一次总控 Token。"
            return
        }
        if (android.os.Build.VERSION.SDK_INT >= 33 &&
            ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED) {
            permissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        } else {
            continueStart()
        }
    }

    LaunchedEffect(Unit) {
        val current = com.qwen.tts.studio.p3.P3WorkerSettings.load(context)
        if (current.enabled && current.autoStart && current.token.isNotBlank()) {
            if (android.os.Build.VERSION.SDK_INT < 33 ||
                ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) ==
                PackageManager.PERMISSION_GRANTED) {
                continueStart()
            } else {
                message = "请允许通知权限，以显示后台驻留状态。"
                continueStart()
            }
        }
    }

    val statusText = when (live.detail) {
        "REGISTERED" -> "在线空闲 · 正式生产"
        "REFERENCE" -> "正在准备参考语音"
        "SYNTHESIZING" -> "正在合成"
        "UPLOADING" -> "正在回传 WAV"
        "RETRYING" -> "断线重连 · 自动恢复中"
        "FAILED" -> "任务异常"
        "CONNECTING" -> if (enabled) "正在连接总控" else "已停止"
        else -> if (enabled) "正在恢复驻留" else "已停止"
    }

    ElevatedCard(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("VoiceStudio Worker", style = MaterialTheme.typography.titleLarge)
                    Text(statusText, style = MaterialTheme.typography.titleMedium)
                    Text(com.qwen.tts.studio.p3.P3WorkerSettings.DEFAULT_NODE_ID,
                        style = MaterialTheme.typography.bodySmall)
                }
                IconButton(onClick = { showSettings = true }) {
                    Icon(Icons.Default.Settings, contentDescription = "连接设置")
                }
            }
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Worker 运行", fontWeight = FontWeight.SemiBold)
                    Text("连接总控并自动领取合成任务", style = MaterialTheme.typography.bodySmall)
                }
                androidx.compose.material3.Switch(
                    checked = enabled,
                    onCheckedChange = { checked ->
                        if (checked) requestStart()
                        else {
                            enabled = false
                            com.qwen.tts.studio.p3.P3WorkerSettings.setEnabled(context, false)
                            context.startService(android.content.Intent(context, service).setAction(actions.ACTION_STOP))
                            message = "Worker 已停止。"
                        }
                    }
                )
            }
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("开机自动恢复", fontWeight = FontWeight.SemiBold)
                    Text("手机重启后自动恢复驻留", style = MaterialTheme.typography.bodySmall)
                }
                androidx.compose.material3.Switch(
                    checked = autoStart,
                    onCheckedChange = {
                        autoStart = it
                        com.qwen.tts.studio.p3.P3WorkerSettings.setAutoStart(context, it)
                    }
                )
            }
            if (live.detail in listOf("REFERENCE", "SYNTHESIZING", "UPLOADING", "STOPPING")) {
                Text("当前任务耗时：${live.elapsedSeconds} 秒")
                if (live.frames > 0) Text("已生成帧数：${live.frames}")
            }
            Text("本次运行：成功 ${live.completed} · 失败 ${live.failed}",
                style = MaterialTheme.typography.bodySmall)
            if (live.lastError.isNotBlank()) {
                Text("最近状态：${live.lastError}", style = MaterialTheme.typography.bodySmall)
            }
            val manufacturer = android.os.Build.MANUFACTURER
            val brand = android.os.Build.BRAND
            if (manufacturer.contains("HONOR", ignoreCase = true) || brand.contains("HONOR", ignoreCase = true)) {
                Text(
                    "荣耀后台保护：应用启动管理中开启自启动、关联启动和后台活动；在最近任务中锁定应用，并开启休眠时保持网络连接。",
                    style = MaterialTheme.typography.bodySmall
                )
            } else if (manufacturer.contains("HUAWEI", ignoreCase = true) || brand.contains("HUAWEI", ignoreCase = true)) {
                Text(
                    "华为后台保护：应用启动管理中开启自启动、关联启动和后台活动；在最近任务中锁定应用，并开启休眠时保持网络连接。",
                    style = MaterialTheme.typography.bodySmall
                )
            }
            if (bootRestoreInfo.isNotBlank()) Text(bootRestoreInfo, style = MaterialTheme.typography.bodySmall)
            if (message.isNotBlank()) Text(message, style = MaterialTheme.typography.bodySmall)
        }
    }

    if (showSettings) {
        androidx.compose.material3.AlertDialog(
            onDismissRequest = { showSettings = false },
            title = { Text("连接设置") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedTextField(
                        value = url, onValueChange = { url = it },
                        label = { Text("总控地址") }, singleLine = true,
                        modifier = Modifier.fillMaxWidth()
                    )
                    Text("终端：${com.qwen.tts.studio.p3.P3WorkerSettings.DEFAULT_NODE_ID}",
                        style = MaterialTheme.typography.bodySmall)
                    OutlinedTextField(
                        value = tokenInput, onValueChange = { tokenInput = it },
                        label = { Text("总控 Token") },
                        placeholder = { Text("留空则保留已加密保存的 Token") },
                        singleLine = true,
                        visualTransformation = androidx.compose.ui.text.input.PasswordVisualTransformation(),
                        modifier = Modifier.fillMaxWidth()
                    )
                    Text(
                        if (com.qwen.tts.studio.p3.P3WorkerSettings.load(context).token.isNotBlank())
                            "Token 已使用 Android Keystore 加密保存。"
                        else "首次配置需要输入一次 Token。",
                        style = MaterialTheme.typography.bodySmall
                    )
                }
            },
            confirmButton = {
                androidx.compose.material3.TextButton(onClick = {
                    try {
                        com.qwen.tts.studio.p3.P3WorkerSettings.saveConnection(
                            context, url, com.qwen.tts.studio.p3.P3WorkerSettings.DEFAULT_NODE_ID,
                            tokenInput.takeIf { it.isNotBlank() }
                        )
                        tokenInput = ""
                        showSettings = false
                        message = "连接设置已保存。"
                        if (enabled) {
                            com.qwen.tts.studio.p3.P3WorkerSettings.setEnabled(context, false)
                            context.startService(android.content.Intent(context, service).setAction(actions.ACTION_STOP))
                            enabled = false
                        }
                    } catch (e: Exception) {
                        message = "保存失败：" + (e.message ?: e.javaClass.simpleName)
                    }
                }) { Text("保存") }
            },
            dismissButton = {
                androidx.compose.material3.TextButton(onClick = { showSettings = false }) {
                    Text("取消")
                }
            }
        )
    }
}
