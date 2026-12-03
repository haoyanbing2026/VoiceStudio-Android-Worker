package com.qwen.tts.android

import java.io.BufferedOutputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import kotlin.math.round

/**
 * Adapts 24-bit PCM reference WAVs to the PCM16 format accepted by the bundled
 * Qwen audio_io loader. The source file is never modified; its original hash
 * remains the identity used by the P3 task and prompt cache.
 */
internal object P3ReferenceWavNormalizer {
    private data class WavInfo(
        val format: Int,
        val channels: Int,
        val sampleRate: Long,
        val bitsPerSample: Int,
        val validBitsPerSample: Int,
        val blockAlign: Int,
        val dataOffset: Long,
        val dataSize: Long,
    )

    /**
     * Returns a temporary mono PCM16 WAV only for 24-bit PCM input.
     * Returns null for formats already supported by the native reader.
     */
    fun normalizeIfRequired(source: File, tempDirectory: File): File? {
        val info = inspect(source)
        if (info.format != PCM_FORMAT || info.bitsPerSample != 24) return null
        require(source.length() <= MAX_REFERENCE_BYTES) {
            "24-bit reference WAV exceeds normalization limit: ${source.length()} bytes"
        }

        require(info.validBitsPerSample == 24) {
            "Unsupported 24-bit PCM valid-bits setting: ${info.validBitsPerSample}"
        }
        require(info.channels in 1..8) { "Unsupported reference WAV channel count: ${info.channels}" }
        require(info.sampleRate in MIN_SAMPLE_RATE..MAX_SAMPLE_RATE) {
            "Unsupported reference WAV sample rate: ${info.sampleRate}"
        }
        require(info.blockAlign == info.channels * 3) {
            "Invalid 24-bit PCM block alignment: ${info.blockAlign}"
        }
        require(info.dataSize > 0 && info.dataSize % info.blockAlign == 0L) {
            "Invalid 24-bit PCM data chunk size: ${info.dataSize}"
        }
        require(info.dataSize <= MAX_REFERENCE_BYTES) {
            "Reference WAV exceeds normalization limit: ${info.dataSize} bytes"
        }

        val frames = info.dataSize / info.blockAlign
        val outputDataSize = Math.multiplyExact(frames, 2L)
        require(outputDataSize <= MAX_RIFF_CHUNK_BYTES - 36L) {
            "Normalized reference WAV is too large"
        }
        require(tempDirectory.isDirectory || tempDirectory.mkdirs()) {
            "Cannot create reference normalization directory"
        }

        val output = File.createTempFile("p3-reference-pcm16-", ".wav", tempDirectory)
        try {
            RandomAccessFile(source, "r").use { input ->
                input.seek(info.dataOffset)
                DataOutputStream(BufferedOutputStream(FileOutputStream(output))).use { out ->
                    writeAscii(out, "RIFF")
                    writeU32(out, 36L + outputDataSize)
                    writeAscii(out, "WAVE")
                    writeAscii(out, "fmt ")
                    writeU32(out, 16L)
                    writeU16(out, PCM_FORMAT)
                    writeU16(out, 1) // mono
                    writeU32(out, info.sampleRate)
                    writeU32(out, info.sampleRate * 2L)
                    writeU16(out, 2) // block align
                    writeU16(out, 16)
                    writeAscii(out, "data")
                    writeU32(out, outputDataSize)

                    val frame = ByteArray(info.blockAlign)
                    repeat(frames.toInt()) {
                        input.readFully(frame)
                        var sum = 0.0
                        for (channel in 0 until info.channels) {
                            val offset = channel * 3
                            var sample = (frame[offset].toInt() and 0xff) or
                                ((frame[offset + 1].toInt() and 0xff) shl 8) or
                                ((frame[offset + 2].toInt() and 0xff) shl 16)
                            if ((sample and 0x800000) != 0) sample = sample or -0x1000000
                            sum += sample / 8388608.0
                        }
                        val mono = sum / info.channels
                        val pcm16 = round(mono * 32768.0).toInt().coerceIn(-32768, 32767)
                        writeU16(out, pcm16 and 0xffff)
                    }
                }
            }
            return output
        } catch (error: Exception) {
            output.delete()
            throw IllegalArgumentException(
                "Could not normalize 24-bit reference WAV: ${error.message ?: error.javaClass.simpleName}",
                error
            )
        }
    }

    private fun inspect(source: File): WavInfo {
        // Do not impose the PCM24 conversion limit on formats passed through
        // unchanged; native-supported reference WAVs may legitimately be larger.
        require(source.isFile && source.length() >= 44L) {
            "Reference WAV is missing or empty"
        }
        RandomAccessFile(source, "r").use { input ->
            require(readAscii(input, 4) == "RIFF") { "Reference audio is not a RIFF WAV file" }
            readU32(input) // RIFF size
            require(readAscii(input, 4) == "WAVE") { "Reference audio is not a WAVE file" }

            var format = -1
            var channels = 0
            var sampleRate = 0L
            var bitsPerSample = 0
            var validBitsPerSample = 0
            var blockAlign = 0
            var dataOffset = -1L
            var dataSize = 0L

            while (input.filePointer + 8L <= input.length()) {
                val chunkId = readAscii(input, 4)
                val chunkSize = readU32(input)
                val chunkStart = input.filePointer
                val chunkEnd = Math.addExact(chunkStart, chunkSize)
                require(chunkEnd <= input.length()) { "Truncated WAV chunk: $chunkId" }

                when (chunkId) {
                    "fmt " -> {
                        require(chunkSize >= 16L) { "Invalid WAV fmt chunk" }
                        format = readU16(input)
                        channels = readU16(input)
                        sampleRate = readU32(input)
                        readU32(input) // byte rate
                        blockAlign = readU16(input)
                        bitsPerSample = readU16(input)
                        validBitsPerSample = bitsPerSample

                        // WAVE_FORMAT_EXTENSIBLE stores the effective subtype GUID
                        // after cbSize and the valid-bits/channel-mask fields.
                        // Recognize only the canonical PCM subtype; other extensible
                        // codecs remain untouched for the native loader to handle.
                        if (format == WAVE_FORMAT_EXTENSIBLE) {
                            require(chunkSize >= 40L) { "Invalid extensible WAV fmt chunk" }
                            val extensionSize = readU16(input)
                            require(extensionSize >= 22 && extensionSize.toLong() <= chunkSize - 18L) {
                                "Invalid extensible WAV format extension"
                            }
                            validBitsPerSample = readU16(input)
                            input.seek(chunkStart + 24L)
                            val subFormat = ByteArray(16)
                            input.readFully(subFormat)
                            if (subFormat.contentEquals(PCM_SUBFORMAT_GUID)) {
                                format = PCM_FORMAT
                            }
                        }
                    }
                    "data" -> {
                        dataOffset = chunkStart
                        dataSize = chunkSize
                    }
                }

                val next = chunkEnd + (chunkSize and 1L)
                require(next <= input.length() || chunkEnd == input.length()) {
                    "Truncated WAV chunk padding: $chunkId"
                }
                input.seek(minOf(next, input.length()))
            }

            require(format >= 0 && dataOffset >= 0L) { "Reference WAV is missing fmt or data chunk" }
            return WavInfo(
                format, channels, sampleRate, bitsPerSample, validBitsPerSample,
                blockAlign, dataOffset, dataSize
            )
        }
    }

    private fun readAscii(input: RandomAccessFile, count: Int): String {
        val bytes = ByteArray(count)
        input.readFully(bytes)
        return String(bytes, Charsets.US_ASCII)
    }

    private fun readU16(input: RandomAccessFile): Int {
        val a = input.read()
        val b = input.read()
        require(a >= 0 && b >= 0) { "Unexpected end of WAV header" }
        return a or (b shl 8)
    }

    private fun readU32(input: RandomAccessFile): Long {
        val a = input.read()
        val b = input.read()
        val c = input.read()
        val d = input.read()
        require(a >= 0 && b >= 0 && c >= 0 && d >= 0) { "Unexpected end of WAV header" }
        return (a.toLong() and 0xffL) or
            ((b.toLong() and 0xffL) shl 8) or
            ((c.toLong() and 0xffL) shl 16) or
            ((d.toLong() and 0xffL) shl 24)
    }

    private fun writeAscii(out: DataOutputStream, value: String) {
        out.write(value.toByteArray(Charsets.US_ASCII))
    }

    private fun writeU16(out: DataOutputStream, value: Int) {
        out.write(value and 0xff)
        out.write((value ushr 8) and 0xff)
    }

    private fun writeU32(out: DataOutputStream, value: Long) {
        out.write((value and 0xffL).toInt())
        out.write(((value ushr 8) and 0xffL).toInt())
        out.write(((value ushr 16) and 0xffL).toInt())
        out.write(((value ushr 24) and 0xffL).toInt())
    }

    private const val PCM_FORMAT = 1
    private const val WAVE_FORMAT_EXTENSIBLE = 0xfffe
    private val PCM_SUBFORMAT_GUID = byteArrayOf(
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
        0x80.toByte(), 0x00, 0x00, 0xaa.toByte(), 0x00, 0x38, 0x9b.toByte(), 0x71
    )
    private const val MIN_SAMPLE_RATE = 8000L
    private const val MAX_SAMPLE_RATE = 192000L
    private const val MAX_REFERENCE_BYTES = 64L * 1024L * 1024L
    private const val MAX_RIFF_CHUNK_BYTES = 0xffffffffL
}
