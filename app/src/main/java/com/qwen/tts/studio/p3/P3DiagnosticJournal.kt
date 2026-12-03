package com.qwen.tts.studio.p3

import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream

/**
 * Bounded, credential-free task journal for field diagnostics.
 * Deliberately excludes task text, reference transcript/audio, prompt embeddings,
 * lease tokens, and coordinator credentials.
 */
internal class P3DiagnosticJournal(private val root: File) {
    private val lock = Any()
    private val current = File(root, "tasks.jsonl")
    private val previous = File(root, "tasks.previous.jsonl")

    fun append(record: JSONObject) = appendJson(record.toString())

    internal fun appendJson(serializedRecord: String) {
        synchronized(lock) {
            if (!root.isDirectory && !root.mkdirs()) return
            val bytes = serializedRecord.toByteArray(Charsets.UTF_8)
            if (bytes.size.toLong() + 1L > MAX_CURRENT_BYTES) return
            runCatching {
                if (current.length() + bytes.size + 1L > MAX_CURRENT_BYTES) {
                    previous.delete()
                    current.renameTo(previous)
                }
                FileOutputStream(current, true).use { output ->
                    output.write(bytes)
                    output.write('\n'.code)
                    output.fd.sync()
                }
            }
        }
    }

    companion object {
        private const val MAX_CURRENT_BYTES = 2L * 1024L * 1024L
    }
}
