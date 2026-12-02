package com.qwen.tts.studio.p3

import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption

object P3WavWriter {
    fun writePcm16Mono24k(target: File, samples: FloatArray): P3WavInfo {
        require(samples.isNotEmpty()) { "Cannot write an empty P3 audio result" }
        require(samples.size.toLong() * 2L + 44L <= P3WorkerClient.MAX_RESULT_WAV_BYTES) {
            "P3 audio result exceeds the 100 MiB upload limit"
        }
        val parent = target.parentFile ?: File(".")
        require(parent.mkdirs() || parent.isDirectory) { "Cannot create P3 result directory" }
        val temp = File(parent, target.name + ".part")
        try {
            FileOutputStream(temp).use { output ->
                output.writeAscii("RIFF")
                output.writeIntLe(36 + samples.size * 2)
                output.writeAscii("WAVE")
                output.writeAscii("fmt ")
                output.writeIntLe(16)
                output.writeShortLe(1)
                output.writeShortLe(1)
                output.writeIntLe(24000)
                output.writeIntLe(48000)
                output.writeShortLe(2)
                output.writeShortLe(16)
                output.writeAscii("data")
                output.writeIntLe(samples.size * 2)
                for (sample in samples) {
                    require(sample.isFinite()) { "P3 audio contains a non-finite sample" }
                    val clamped = sample.coerceIn(-1.0f, 1.0f)
                    output.writeShortLe((clamped * 32767.0f).toInt())
                }
                output.flush()
                output.fd.sync()
            }
            try {
                Files.move(temp.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
            } catch (_: java.nio.file.AtomicMoveNotSupportedException) {
                Files.move(temp.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
            return P3WavInspector.inspect(target)
        } finally {
            temp.delete()
        }
    }

    private fun FileOutputStream.writeAscii(value: String) {
        write(value.toByteArray(Charsets.US_ASCII))
    }

    private fun FileOutputStream.writeIntLe(value: Int) {
        write(value and 0xff)
        write((value ushr 8) and 0xff)
        write((value ushr 16) and 0xff)
        write((value ushr 24) and 0xff)
    }

    private fun FileOutputStream.writeShortLe(value: Int) {
        write(value and 0xff)
        write((value ushr 8) and 0xff)
    }
}
