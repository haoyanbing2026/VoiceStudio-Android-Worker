package com.qwen.tts.studio.p3

import android.content.Context
import android.net.Uri
import android.os.Build
import com.qwen.tts.android.BuildConfig
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/** Privacy-safe, bounded diagnostic bundle; never exports voice biometrics or credentials. */
object P3DiagnosticsExporter {
    private const val MAX_FILE_BYTES = 2L * 1024L * 1024L
    private const val MAX_TOTAL_BYTES = 12L * 1024L * 1024L
    private const val MAX_STAGE_FILES = 6

    fun export(context: Context, destination: Uri): Int {
        val app = context.applicationContext
        val root = app.filesDir
        val included = JSONArray()
        val skipped = JSONArray()
        var total = 0L
        val output = app.contentResolver.openOutputStream(destination, "w")
            ?: error("Cannot open selected export destination")
        ZipOutputStream(output.buffered()).use { zip ->
            fun addText(name: String, value: String) {
                val bytes = value.toByteArray(Charsets.UTF_8)
                if (bytes.isEmpty() || bytes.size.toLong() > MAX_FILE_BYTES || total + bytes.size > MAX_TOTAL_BYTES) {
                    skipped.put(JSONObject().put("file", name).put("reason", "size_limit_or_empty"))
                    return
                }
                zip.putNextEntry(ZipEntry(name))
                zip.write(bytes)
                zip.closeEntry()
                total += bytes.size
                included.put(JSONObject().put("file", name).put("bytes", bytes.size))
            }
            addText("summary.json", buildSummary(app, root).toString(2))
            addText("README.txt", """VoiceStudio Android Worker diagnostics

Included: build/device metadata, credential-free task journal, recent native stage traces,
decoder stage traces, and cached reference WAV technical metadata.

Excluded: task text, reference transcript/audio, speaker embeddings, cached ICL prompt JSON,
model files, coordinator URL/token, and private app preferences.

Share this archive only with the VoiceStudio developer supporting this installation.
""".trimIndent())

            val p3 = File(root, "p3-diagnostics")
            listOf("tasks.previous.jsonl", "tasks.jsonl").forEach { name ->
                val file = File(p3, name)
                if (file.isFile) total += addSanitizedFile(zip, "p3-diagnostics/$name", file, included, skipped, total)
            }
            p3.listFiles()?.filter { it.isFile && it.extension == "stages" }
                ?.sortedByDescending { it.lastModified() }?.take(MAX_STAGE_FILES)?.forEach { file ->
                    total += addSanitizedFile(zip, "p3-diagnostics/${file.name}", file, included, skipped, total)
                }
            File(root, "decoder-tests").listFiles()
                ?.filter { it.isFile && it.extension == "stages" }
                ?.sortedByDescending { it.lastModified() }?.take(3)?.forEach { file ->
                    total += addSanitizedFile(zip, "decoder-tests/${file.name}", file, included, skipped, total)
                }
            addText("export-index.json", JSONObject()
                .put("included", included).put("skipped", skipped).put("payload_bytes", total).toString(2))
        }
        return included.length()
    }

    @Suppress("DEPRECATION")
    private fun buildSummary(app: Context, root: File): JSONObject {
        val info = app.packageManager.getPackageInfo(app.packageName, 0)
        val versionCode = if (Build.VERSION.SDK_INT >= 28) info.longVersionCode else info.versionCode.toLong()
        val worker = P3WorkerStatus.state.value
        val prefs = app.getSharedPreferences("p3_worker_settings", Context.MODE_PRIVATE)
        val records = readRecords(File(root, "p3-diagnostics/tasks.previous.jsonl")) +
            readRecords(File(root, "p3-diagnostics/tasks.jsonl"))
        val recent = JSONArray()
        records.takeLast(200).forEach { recent.put(it) }
        val references = JSONArray()
        records.map { it.optString("reference_audio_sha256") }
            .filter { it.matches(Regex("[0-9a-f]{64}")) }.distinct().take(12).forEach { hash ->
                references.put(referenceMetadata(File(root, "p3-reference-cache/$hash.wav"), hash))
            }
        return JSONObject()
            .put("schema", "voicestudio-android-worker-diagnostics-v1")
            .put("exported_at_epoch_ms", System.currentTimeMillis())
            .put("application", JSONObject().put("package_name", app.packageName)
                .put("version_name", info.versionName ?: "").put("version_code", versionCode)
                .put("build_commit", BuildConfig.VS_BUILD_COMMIT))
            .put("device", JSONObject().put("manufacturer", Build.MANUFACTURER)
                .put("brand", Build.BRAND).put("model", Build.MODEL).put("device", Build.DEVICE)
                .put("android_release", Build.VERSION.RELEASE).put("sdk_int", Build.VERSION.SDK_INT)
                .put("supported_abis", JSONArray(Build.SUPPORTED_ABIS.toList())))
            .put("worker", JSONObject().put("phase", worker.phase.name).put("detail", worker.detail)
                .put("production", worker.production).put("completed", worker.completed)
                .put("failed", worker.failed).put("last_error", sanitize(worker.lastError))
                .put("elapsed_seconds", worker.elapsedSeconds).put("frames", worker.frames)
                .put("frame_budget", worker.frameBudget)
                .put("boot_restore_status", prefs.getString("last_boot_restore_status", ""))
                .put("boot_restore_detail", sanitize(prefs.getString("last_boot_restore_detail", "").orEmpty()))
                .put("boot_restore_epoch_ms", prefs.getLong("last_boot_restore_epoch", 0L)))
            .put("recent_task_records", recent)
            .put("reference_assets", references)
            .put("privacy", JSONObject().put("task_text_included", false)
                .put("reference_audio_or_transcript_included", false)
                .put("speaker_embedding_or_prompt_cache_included", false)
                .put("credentials_or_tokens_included", false))
    }

    private fun readRecords(file: File): List<JSONObject> {
        if (!file.isFile) return emptyList()
        return runCatching {
            file.readLines(Charsets.UTF_8).takeLast(100).mapNotNull { line ->
                runCatching { JSONObject(line) }.getOrNull()?.apply {
                    if (has("error_message")) put("error_message", sanitize(optString("error_message")))
                }
            }
        }.getOrDefault(emptyList())
    }

    private fun referenceMetadata(file: File, expected: String): JSONObject {
        val result = JSONObject().put("expected_sha256", expected).put("cache_present", file.isFile)
        if (!file.isFile) return result
        result.put("bytes", file.length()).put("actual_sha256", sha256(file))
            .put("last_modified_epoch_ms", file.lastModified())
        runCatching { readWavMetadata(file) }.onSuccess { result.put("wav", it) }
            .onFailure { result.put("wav_metadata_error", it.javaClass.simpleName) }
        return result
    }

    private fun readWavMetadata(file: File): JSONObject {
        java.io.RandomAccessFile(file, "r").use { wav ->
            require(wav.length() >= 44L)
            val riff = ByteArray(12)
            wav.readFully(riff)
            require(String(riff, 0, 4, Charsets.US_ASCII) == "RIFF" &&
                String(riff, 8, 4, Charsets.US_ASCII) == "WAVE")
            var format = 0
            var channels = 0
            var rate = 0L
            var bits = 0
            var data = 0L
            while (wav.filePointer + 8L <= wav.length()) {
                val idBytes = ByteArray(4)
                wav.readFully(idBytes)
                val id = String(idBytes, Charsets.US_ASCII)
                val size = readU32(wav)
                val start = wav.filePointer
                when (id) {
                    "fmt " -> if (size >= 16L) {
                        format = readU16(wav); channels = readU16(wav); rate = readU32(wav)
                        readU32(wav); readU16(wav); bits = readU16(wav)
                    }
                    "data" -> data = size
                }
                val next = start + size + (size and 1L)
                if (next <= start || next > wav.length()) break
                wav.seek(next)
                if (data > 0L && format > 0) break
            }
            return JSONObject().put("format_code", format).put("channels", channels)
                .put("sample_rate_hz", rate).put("bits_per_sample", bits).put("data_bytes", data)
                .put("duration_seconds", if (rate > 0 && channels > 0 && bits > 0)
                    data.toDouble() / (rate * channels * bits / 8.0) else JSONObject.NULL)
        }
    }

    private fun readU16(file: java.io.RandomAccessFile): Int {
        val a = file.read(); val b = file.read()
        require(a >= 0 && b >= 0)
        return a or (b shl 8)
    }

    private fun readU32(file: java.io.RandomAccessFile): Long {
        val a = file.read(); val b = file.read(); val c = file.read(); val d = file.read()
        require(a >= 0 && b >= 0 && c >= 0 && d >= 0)
        return a.toLong() or (b.toLong() shl 8) or (c.toLong() shl 16) or (d.toLong() shl 24)
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val n = input.read(buffer)
                if (n < 0) break
                if (n > 0) digest.update(buffer, 0, n)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }

    private fun addSanitizedFile(
        zip: ZipOutputStream, name: String, file: File, included: JSONArray,
        skipped: JSONArray, total: Long,
    ): Long {
        if (!file.isFile || file.length() <= 0L || total >= MAX_TOTAL_BYTES) {
            skipped.put(JSONObject().put("file", name).put("reason", "empty_or_total_limit"))
            return 0L
        }
        val readLimit = (MAX_FILE_BYTES - 4096L).toInt()
        val originalBytes = file.length()
        val truncated = originalBytes > readLimit
        if (truncated && total + readLimit > MAX_TOTAL_BYTES) {
            skipped.put(JSONObject().put("file", name).put("reason", "total_limit"))
            return 0L
        }
        val text = runCatching {
            java.io.RandomAccessFile(file, "r").use { input ->
                val start = if (truncated) (originalBytes - readLimit).coerceAtLeast(0L) else 0L
                input.seek(start)
                val bytes = ByteArray((originalBytes - start).toInt())
                input.readFully(bytes)
                var value = String(bytes, Charsets.UTF_8)
                if (truncated) {
                    val firstLine = value.indexOf('\\n')
                    value = if (firstLine >= 0) value.substring(firstLine + 1) else value
                    "[TRUNCATED: exported tail of $originalBytes original bytes; earlier lines omitted]\\n" + value
                }
                value
            }
        }.getOrNull()
        if (text == null) {
            skipped.put(JSONObject().put("file", name).put("reason", "not_readable_text"))
            return 0L
        }
        val bytes = sanitize(text).toByteArray(Charsets.UTF_8)
        if (bytes.isEmpty() || bytes.size.toLong() > MAX_FILE_BYTES || total + bytes.size > MAX_TOTAL_BYTES) {
            skipped.put(JSONObject().put("file", name).put("reason", "sanitized_size_limit"))
            return 0L
        }
        zip.putNextEntry(ZipEntry(name)); zip.write(bytes); zip.closeEntry()
        included.put(JSONObject().put("file", name).put("bytes", bytes.size)
            .put("original_bytes", originalBytes).put("truncated", truncated)
            .put("selection", if (truncated) "tail" else "full"))
        return bytes.size.toLong()
    }

    private fun sanitize(value: String): String = value
        .replace(Regex("(?i)bearer\\s+[^\\s,;]+"), "Bearer [REDACTED]")
        .replace(Regex("(?i)(token|authorization|password|secret)(\\s*[=:]\\s*)[^\\s,;]+"), "$1$2[REDACTED]")
        .replace(Regex("https?://[^\\s]+"), "[URL REDACTED]")
}
