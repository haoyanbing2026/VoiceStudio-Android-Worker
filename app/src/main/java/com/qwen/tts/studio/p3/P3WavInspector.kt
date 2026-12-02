package com.qwen.tts.studio.p3

import java.io.File
import java.io.RandomAccessFile

data class P3WavInfo(
    val sampleRate: Int,
    val channels: Int,
    val bitsPerSample: Int,
    val frames: Long,
    val dataBytes: Long,
)

/** Strict PCM WAV inspection used before any P3 result upload. */
object P3WavInspector {
    fun inspect(file: File): P3WavInfo {
        require(file.isFile && file.length() >= 44L) { "WAV file is missing or too short" }
        RandomAccessFile(file, "r").use { input ->
            val riff = ByteArray(4).also(input::readFully).toString(Charsets.US_ASCII)
            val riffSize = readU32(input)
            val wave = ByteArray(4).also(input::readFully).toString(Charsets.US_ASCII)
            require(riff == "RIFF" && wave == "WAVE") { "Invalid RIFF/WAVE header" }
            require(riffSize + 8L <= file.length()) { "WAV RIFF size exceeds file length" }

            var format: Int? = null
            var channels: Int? = null
            var sampleRate: Long? = null
            var bitsPerSample: Int? = null
            var blockAlign: Int? = null
            var dataBytes: Long? = null

            while (input.filePointer + 8L <= file.length()) {
                val chunkId = ByteArray(4).also(input::readFully).toString(Charsets.US_ASCII)
                val chunkSize = readU32(input)
                val chunkStart = input.filePointer
                val chunkEnd = chunkStart + chunkSize
                require(chunkEnd <= file.length() && chunkEnd <= riffSize + 8L) {
                    "WAV chunk exceeds declared container size"
                }
                when (chunkId) {
                    "fmt " -> {
                        require(chunkSize >= 16L) { "WAV fmt chunk is too short" }
                        format = readU16(input)
                        channels = readU16(input)
                        sampleRate = readU32(input)
                        readU32(input) // byte rate
                        blockAlign = readU16(input)
                        bitsPerSample = readU16(input)
                    }
                    "data" -> dataBytes = chunkSize
                }
                input.seek(chunkEnd + (chunkSize and 1L))
                if (format != null && dataBytes != null) break
            }

            val fmt = format ?: throw IllegalArgumentException("WAV fmt chunk is missing")
            val channelCount = channels ?: throw IllegalArgumentException("WAV channel count is missing")
            val rate = sampleRate ?: throw IllegalArgumentException("WAV sample rate is missing")
            val bits = bitsPerSample ?: throw IllegalArgumentException("WAV bit depth is missing")
            val align = blockAlign ?: throw IllegalArgumentException("WAV block alignment is missing")
            val bytes = dataBytes ?: throw IllegalArgumentException("WAV data chunk is missing")
            require(fmt == 1) { "P3 accepts uncompressed PCM WAV only" }
            require(channelCount == 1 && rate == 24000L && bits == 16 && align == 2) {
                "P3 Android output must be 24 kHz mono PCM16"
            }
            require(bytes > 0L && bytes % align.toLong() == 0L) { "Invalid WAV PCM data length" }
            return P3WavInfo(rate.toInt(), channelCount, bits, bytes / align, bytes)
        }
    }

    private fun readU16(input: RandomAccessFile): Int {
        val a = input.read()
        val b = input.read()
        require(a >= 0 && b >= 0) { "Unexpected end of WAV file" }
        return a or (b shl 8)
    }

    private fun readU32(input: RandomAccessFile): Long {
        val a = input.read()
        val b = input.read()
        val c = input.read()
        val d = input.read()
        require(a >= 0 && b >= 0 && c >= 0 && d >= 0) { "Unexpected end of WAV file" }
        return (a.toLong() and 0xff) or
            ((b.toLong() and 0xff) shl 8) or
            ((c.toLong() and 0xff) shl 16) or
            ((d.toLong() and 0xff) shl 24)
    }
}
