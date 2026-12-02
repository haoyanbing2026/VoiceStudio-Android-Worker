package com.qwen.tts.studio.p3

import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.security.MessageDigest

/**
 * Content-addressed reference WAV cache. The caller supplies the SHA-256 from
 * the verified Manager contract, not a filename from a remote payload.
 * A failed or interrupted transfer never publishes a cache entry.
 */
class P3ReferenceCache(private val root: File) {
    init {
        require(root.isDirectory || root.mkdirs()) { "Cannot create reference cache" }
        // Only abandoned partial files are removed; valid content-addressed entries survive.
        val cutoff = System.currentTimeMillis() - 24L * 60L * 60L * 1000L
        root.listFiles()?.filter { it.isFile && it.name.startsWith("reference-") &&
            it.name.endsWith(".partial") && it.lastModified() < cutoff }?.forEach { it.delete() }
    }

    @Synchronized
    fun find(sha256: String, kind: String = "audio"): File? {
        val target = target(sha256, kind)
        if (!target.isFile) return null
        if (target.length() in 1L..MAX_REFERENCE_BYTES && digest(target) == sha256) return target
        if (!target.delete()) throw IllegalStateException("Cannot remove invalid cached reference")
        return null
    }

    @Synchronized
    fun store(sha256: String, kind: String = "audio", checkCurrent: () -> Unit = {}, openStream: () -> InputStream): File {
        checkCurrent()
        find(sha256, kind)?.let { checkCurrent(); return it }
        val target = target(sha256, kind)
        val temp = File.createTempFile("reference-", ".partial", root)
        try {
            val hash = MessageDigest.getInstance("SHA-256")
            var size = 0L
            openStream().use { input ->
                FileOutputStream(temp).use { output ->
                    val buffer = ByteArray(64 * 1024)
                    while (true) {
                        if (Thread.currentThread().isInterrupted) throw java.io.InterruptedIOException("Reference transfer interrupted")
                        checkCurrent()
                        val count = input.read(buffer)
                        if (count < 0) break
                        if (count == 0) continue
                        size += count
                        require(size <= MAX_REFERENCE_BYTES) { "Reference exceeds cache transfer limit" }
                        hash.update(buffer, 0, count)
                        output.write(buffer, 0, count)
                    }
                    output.fd.sync()
                }
            }
            checkCurrent()
            require(size > 0 && hex(hash.digest()) == sha256) { "Reference SHA-256 mismatch" }
            check(temp.renameTo(target)) { "Cannot publish reference cache entry" }
            return target
        } finally {
            temp.delete()
        }
    }

    private fun target(sha256: String, kind: String): File {
        require(sha256.matches(Regex("[0-9a-f]{64}"))) { "Invalid reference SHA-256" }
        require(kind == "audio" || kind == "text") { "Invalid reference kind" }
        return File(root, sha256 + if (kind == "audio") ".wav" else ".txt")
    }

    private fun digest(file: File): String {
        val hash = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                if (count > 0) hash.update(buffer, 0, count)
            }
        }
        return hex(hash.digest())
    }

    private fun hex(bytes: ByteArray): String =
        bytes.joinToString("") { "%02x".format(it.toInt() and 0xff) }

    companion object {
        private const val MAX_REFERENCE_BYTES = 64L * 1024L * 1024L
    }
}
