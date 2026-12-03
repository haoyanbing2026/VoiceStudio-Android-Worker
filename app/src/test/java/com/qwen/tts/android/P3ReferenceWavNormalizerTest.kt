package com.qwen.tts.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.file.Files
import java.security.MessageDigest

class P3ReferenceWavNormalizerTest {
    @Test
    fun convertsStereoPcm24ToMonoPcm16WithoutChangingSampleRateOrDuration() {
        val directory = Files.createTempDirectory("p3-pcm24-test-").toFile()
        try {
            val source = File(directory, "reference-24bit.wav")
            writePcm24Wav(
                source = source,
                sampleRate = 48000,
                channels = 2,
                frames = listOf(
                    intArrayOf(0x7fffff, 0x7fffff),
                    intArrayOf(-0x800000, -0x800000),
                    intArrayOf(0x400000, -0x400000),
                ),
            )

            val sourceHashBefore = sha256(source)
            val normalized = requireNotNull(
                P3ReferenceWavNormalizer.normalizeIfRequired(source, directory)
            )
            // Normalization is an adapter for native ICL only: the Manager-verified
            // reference asset must remain byte-for-byte identical.
            assertEquals(sourceHashBefore, sha256(source))
            RandomAccessFile(normalized, "r").use { wav ->
                wav.seek(22)
                assertEquals(1, readU16(wav))
                assertEquals(48000L, readU32(wav))
                wav.seek(34)
                assertEquals(16, readU16(wav))
                wav.seek(40)
                assertEquals(6L, readU32(wav))
                assertEquals(32767, readU16(wav).toShort().toInt())
                assertEquals(-32768, readU16(wav).toShort().toInt())
                assertEquals(0, readU16(wav).toShort().toInt())
            }
            normalized.delete()
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun convertsExtensiblePcm24ReferenceToMonoPcm16() {
        val directory = Files.createTempDirectory("p3-extensible-pcm24-test-").toFile()
        try {
            val source = File(directory, "reference-extensible-24bit.wav")
            writeExtensiblePcm24Wav(source)
            val normalized = requireNotNull(
                P3ReferenceWavNormalizer.normalizeIfRequired(source, directory)
            )
            RandomAccessFile(normalized, "r").use { wav ->
                wav.seek(22)
                assertEquals(1, readU16(wav))
                assertEquals(48000L, readU32(wav))
                wav.seek(34)
                assertEquals(16, readU16(wav))
                wav.seek(40)
                assertEquals(2L, readU32(wav))
                assertEquals(16384, readU16(wav).toShort().toInt())
            }
            normalized.delete()
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun doesNotApplyPcm24ConversionSizeLimitToNativeSupportedPcm16() {
        val directory = Files.createTempDirectory("p3-large-pcm16-test-").toFile()
        try {
            val source = File(directory, "large-reference-16bit.wav")
            val dataSize = 64L * 1024L * 1024L + 2L
            RandomAccessFile(source, "rw").use { wav ->
                wav.write("RIFF".toByteArray(Charsets.US_ASCII))
                writeU32(wav, 36L + dataSize)
                wav.write("WAVEfmt ".toByteArray(Charsets.US_ASCII))
                writeU32(wav, 16L)
                writeU16(wav, 1)
                writeU16(wav, 1)
                writeU32(wav, 24000L)
                writeU32(wav, 48000L)
                writeU16(wav, 2)
                writeU16(wav, 16)
                wav.write("data".toByteArray(Charsets.US_ASCII))
                writeU32(wav, dataSize)
                wav.setLength(44L + dataSize)
            }
            assertNull(P3ReferenceWavNormalizer.normalizeIfRequired(source, directory))
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test
    fun leavesNativeSupportedPcm16ReferenceUnchanged() {
        val directory = Files.createTempDirectory("p3-pcm16-test-").toFile()
        try {
            val source = File(directory, "reference-16bit.wav")
            writePcm16Wav(source)
            assertNull(P3ReferenceWavNormalizer.normalizeIfRequired(source, directory))
        } finally {
            directory.deleteRecursively()
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(8192)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }

    private fun writePcm24Wav(
        source: File,
        sampleRate: Int,
        channels: Int,
        frames: List<IntArray>,
    ) {
        val blockAlign = channels * 3
        val dataSize = frames.size * blockAlign
        DataOutputStream(FileOutputStream(source)).use { out ->
            ascii(out, "RIFF")
            u32(out, 36L + dataSize)
            ascii(out, "WAVEfmt ")
            u32(out, 16)
            u16(out, 1)
            u16(out, channels)
            u32(out, sampleRate.toLong())
            u32(out, sampleRate.toLong() * blockAlign)
            u16(out, blockAlign)
            u16(out, 24)
            ascii(out, "data")
            u32(out, dataSize.toLong())
            frames.forEach { frame -> frame.forEach { sample -> u24(out, sample) } }
        }
    }

    private fun writeExtensiblePcm24Wav(source: File) {
        val dataSize = 6
        DataOutputStream(FileOutputStream(source)).use { out ->
            ascii(out, "RIFF")
            u32(out, 60L + dataSize)
            ascii(out, "WAVEfmt ")
            u32(out, 40)
            u16(out, 0xfffe)
            u16(out, 2)
            u32(out, 48000)
            u32(out, 48000L * 6L)
            u16(out, 6)
            u16(out, 24)
            u16(out, 22) // extension size
            u16(out, 24) // valid bits per sample
            u32(out, 3) // front-left + front-right channel mask
            out.write(byteArrayOf(
                0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
                0x80.toByte(), 0x00, 0x00, 0xaa.toByte(), 0x00, 0x38, 0x9b.toByte(), 0x71
            ))
            ascii(out, "data")
            u32(out, dataSize.toLong())
            u24(out, 0x400000)
            u24(out, 0x400000)
        }
    }

    private fun writePcm16Wav(source: File) {
        DataOutputStream(FileOutputStream(source)).use { out ->
            ascii(out, "RIFF")
            u32(out, 40)
            ascii(out, "WAVEfmt ")
            u32(out, 16)
            u16(out, 1)
            u16(out, 1)
            u32(out, 24000)
            u32(out, 48000)
            u16(out, 2)
            u16(out, 16)
            ascii(out, "data")
            u32(out, 4)
            u16(out, 0)
            u16(out, 0x1000)
        }
    }

    private fun ascii(out: DataOutputStream, value: String) {
        out.write(value.toByteArray(Charsets.US_ASCII))
    }

    private fun u16(out: DataOutputStream, value: Int) {
        out.write(value and 0xff)
        out.write((value ushr 8) and 0xff)
    }

    private fun u24(out: DataOutputStream, value: Int) {
        out.write(value and 0xff)
        out.write((value ushr 8) and 0xff)
        out.write((value ushr 16) and 0xff)
    }

    private fun u32(out: DataOutputStream, value: Long) {
        out.write((value and 0xffL).toInt())
        out.write(((value ushr 8) and 0xffL).toInt())
        out.write(((value ushr 16) and 0xffL).toInt())
        out.write(((value ushr 24) and 0xffL).toInt())
    }

    private fun writeU16(out: RandomAccessFile, value: Int) {
        out.write(value and 0xff)
        out.write((value ushr 8) and 0xff)
    }

    private fun writeU32(out: RandomAccessFile, value: Long) {
        out.write((value and 0xffL).toInt())
        out.write(((value ushr 8) and 0xffL).toInt())
        out.write(((value ushr 16) and 0xffL).toInt())
        out.write(((value ushr 24) and 0xffL).toInt())
    }

    private fun readU16(input: RandomAccessFile): Int {
        val a = input.read()
        val b = input.read()
        return a or (b shl 8)
    }

    private fun readU32(input: RandomAccessFile): Long {
        val a = input.read()
        val b = input.read()
        val c = input.read()
        val d = input.read()
        return (a.toLong() and 0xffL) or
            ((b.toLong() and 0xffL) shl 8) or
            ((c.toLong() and 0xffL) shl 16) or
            ((d.toLong() and 0xffL) shl 24)
    }
}
